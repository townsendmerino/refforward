// Gated DeltaNet linear-attention operator for C8 hybrid decoders
// (Qwen3NextGatedDeltaNet, Qwen3_5GatedDeltaNet, Qwen3_5MoeGatedDeltaNet, and
// OlmoHybridGatedDeltaNet in HF).
//
// The recurrence is implemented as a plain sequential float64 pass over
// positions (matching HF's torch_recurrent_gated_delta_rule with
// use_qk_l2norm_in_kernel=True), reusing causalDepthwiseConv1d, rmsNorm,
// softplus, sigmoid, and silu from the shared decoder primitives. Checkpoint
// tensor loaders live in forward/deltanet_load.go.

package forward

import (
	"math"

	"github.com/townsendmerino/refforward/config"
	"github.com/townsendmerino/refforward/internal/fmath"
)

// gatedDeltaNetLayer holds one Gated DeltaNet linear-attention layer's weight
// views and 1D parameters in a uniform layout across DeltaNet families.
type gatedDeltaNetLayer struct {
	qProj          weightMatrix // [keyDim, hidden]
	kProj          weightMatrix // [keyDim, hidden]
	vProj          weightMatrix // [valueDim, hidden]
	zProj          weightMatrix // [valueDim, hidden]
	bProj          weightMatrix // [numVHeads, hidden]
	aProj          weightMatrix // [numVHeads, hidden]
	convWeight     []float64    // [convDim * convKernel] depthwise causal conv1d weights
	dtBias         []float64    // [numVHeads]
	aLog           []float64    // [numVHeads]
	normWeight     []float64    // [headVDim] (plain RMSNormGated weight, not add-one)
	outProj        weightMatrix // [hidden, valueDim]
	numKHeads      int
	numVHeads      int
	headKDim       int
	headVDim       int
	convKernel     int
	allowNegEigval bool
	normEps        float64
}

// evalGatedDeltaNet runs one Gated DeltaNet layer over the full sequence h
// ([seqLen][hiddenSize]):
//
//  1. Project h -> q, k, v (concatenated as mixedQKV), z, b, a.
//  2. Apply depthwise causal conv1d + activation (SiLU) to mixedQKV.
//  3. Run the sequential gated delta-rule recurrence per value head (with
//     grouped Q/K head expansion, L2-normalized Q/K, 1/sqrt(headKDim) query
//     scaling, sigmoid write gate beta, and exp(-exp(A_log)*softplus(a+dt_bias))
//     state decay).
//  4. Apply per-head gated RMSNorm: rmsNorm(out, normWeight, normEps) * silu(z).
//  5. Project [seqLen][valueDim] -> [seqLen][hiddenSize] via out_proj.
func evalGatedDeltaNet(dn *gatedDeltaNetLayer, h [][]float64, hiddenSize int, act config.Activation) [][]float64 {
	mixedQKV, z, b, a := projectDeltaNetInputs(dn, h, hiddenSize)
	return evalGatedDeltaNetFromProjected(dn, mixedQKV, z, b, a, hiddenSize, act)
}

// evalGatedDeltaNetFromProjected runs steps 2-5 of Gated DeltaNet starting from
// already-projected mixedQKV, z, b, and a sequences.
func evalGatedDeltaNetFromProjected(dn *gatedDeltaNetLayer, mixedQKV, z, b, a [][]float64, hiddenSize int, act config.Activation) [][]float64 {
	convDim := 2*dn.numKHeads*dn.headKDim + dn.numVHeads*dn.headVDim
	convOut := causalDepthwiseConv1d(mixedQKV, dn.convWeight, nil, convDim, dn.convKernel)
	applyActInPlace(convOut, act)

	coreOut := evalGatedDeltaRule(
		convOut, b, a,
		dn.dtBias, dn.aLog,
		dn.numKHeads, dn.numVHeads, dn.headKDim, dn.headVDim,
		dn.allowNegEigval,
	)
	applyGatedRMSNorm(coreOut, z, dn.normWeight, dn.numVHeads, dn.headVDim, dn.normEps)
	return linearBatch(coreOut, dn.outProj, nil, hiddenSize, dn.numVHeads*dn.headVDim)
}

// projectDeltaNetInputs projects h into concatenated [Q || K || V] and the
// output gate z, write-gate pre-activation b, and decay pre-activation a.
func projectDeltaNetInputs(dn *gatedDeltaNetLayer, h [][]float64, hiddenSize int) (mixedQKV, z, b, a [][]float64) {
	keyDim := dn.numKHeads * dn.headKDim
	valueDim := dn.numVHeads * dn.headVDim
	convDim := 2*keyDim + valueDim

	qs := linearBatch(h, dn.qProj, nil, keyDim, hiddenSize)
	ks := linearBatch(h, dn.kProj, nil, keyDim, hiddenSize)
	vs := linearBatch(h, dn.vProj, nil, valueDim, hiddenSize)
	z = linearBatch(h, dn.zProj, nil, valueDim, hiddenSize)
	b = linearBatch(h, dn.bProj, nil, dn.numVHeads, hiddenSize)
	a = linearBatch(h, dn.aProj, nil, dn.numVHeads, hiddenSize)

	mixedQKV = make([][]float64, len(h))
	for pos := range h {
		row := make([]float64, convDim)
		copy(row[:keyDim], qs[pos])
		copy(row[keyDim:2*keyDim], ks[pos])
		copy(row[2*keyDim:], vs[pos])
		mixedQKV[pos] = row
	}
	return mixedQKV, z, b, a
}

// applyActInPlace applies the configured elementwise activation to every entry
// of xs in place.
func applyActInPlace(xs [][]float64, act config.Activation) {
	for pos := range xs {
		row := xs[pos]
		for i, v := range row {
			row[i] = applyAct(v, act)
		}
	}
}

// l2NormHead normalizes a single head vector by 1 / sqrt(sum(x^2) + eps),
// matching HF's l2norm (sum of squares, not mean of squares, with eps=1e-6).
func l2NormHead(x []float64, eps float64) []float64 {
	var sumSq float64
	for _, v := range x {
		sumSq += float64(v * v)
	}
	invNorm := 1.0 / math.Sqrt(sumSq+eps)
	y := make([]float64, len(x))
	for i, v := range x {
		y[i] = v * invNorm
	}
	return y
}

// evalGatedDeltaRule runs the sequential Gated Delta Rule recurrence over all
// positions for every value head, matching HF's torch_recurrent_gated_delta_rule
// with use_qk_l2norm_in_kernel=True:
//
//	for each value head vh (sharing Q/K head kh = vh / (numVHeads / numKHeads)):
//	    S = zeros(headKDim, headVDim)
//	    for t = 0..seqLen-1:
//	        q_t = l2norm(q[t, kh], 1e-6) / sqrt(headKDim)
//	        k_t = l2norm(k[t, kh], 1e-6)
//	        beta_t = sigmoid(b[t, vh]) * (2 if allowNegEigval else 1)
//	        g_t = -exp(A_log[vh]) * softplus(a[t, vh] + dt_bias[vh])
//	        S = S * exp(g_t)
//	        kv_mem = k_t^T S
//	        delta = (v[t, vh] - kv_mem) * beta_t
//	        S = S + outer(k_t, delta)
//	        out[t, vh] = q_t^T S
func evalGatedDeltaRule(
	convQKV, b, a [][]float64,
	dtBias, aLog []float64,
	numKHeads, numVHeads, headKDim, headVDim int,
	allowNegEigval bool,
) [][]float64 {
	const l2Eps = 1e-6
	seqLen := len(convQKV)
	keyDim := numKHeads * headKDim
	valueDim := numVHeads * headVDim
	vPerK := numVHeads / numKHeads
	qScale := 1.0 / math.Sqrt(float64(headKDim))

	// Pre-normalize Q and K heads once per key head before repeating across
	// value-head groups.
	qNormed := make([][][]float64, seqLen)
	kNormed := make([][][]float64, seqLen)
	for pos := range seqLen {
		qNormed[pos] = make([][]float64, numKHeads)
		kNormed[pos] = make([][]float64, numKHeads)
		row := convQKV[pos]
		for kh := range numKHeads {
			qLo := kh * headKDim
			kLo := keyDim + kh*headKDim
			qn := l2NormHead(row[qLo:qLo+headKDim], l2Eps)
			for i := range qn {
				qn[i] *= qScale
			}
			qNormed[pos][kh] = qn
			kNormed[pos][kh] = l2NormHead(row[kLo:kLo+headKDim], l2Eps)
		}
	}

	out := make([][]float64, seqLen)
	for pos := range seqLen {
		out[pos] = make([]float64, valueDim)
	}

	state := make([]float64, headKDim*headVDim)
	kvMem := make([]float64, headVDim)
	delta := make([]float64, headVDim)

	for vh := range numVHeads {
		clear(state)
		kh := vh / vPerK
		negExpA := -fmath.Exp(aLog[vh])
		dtB := dtBias[vh]
		vOff := 2*keyDim + vh*headVDim
		outOff := vh * headVDim

		for pos := range seqLen {
			q := qNormed[pos][kh]
			k := kNormed[pos][kh]
			v := convQKV[pos][vOff : vOff+headVDim]

			beta := sigmoid(b[pos][vh])
			if allowNegEigval {
				beta *= 2.0
			}
			g := negExpA * softplus(a[pos][vh]+dtB)
			decay := fmath.Exp(g)

			for idx := range state {
				state[idx] *= decay
			}

			for j := range headVDim {
				var sum float64
				for i := range headKDim {
					sum += float64(state[i*headVDim+j] * k[i])
				}
				kvMem[j] = sum
			}
			for j := range headVDim {
				delta[j] = (v[j] - kvMem[j]) * beta
			}
			for i := range headKDim {
				ki := k[i]
				rowOff := i * headVDim
				for j := range headVDim {
					state[rowOff+j] += float64(ki * delta[j])
				}
			}

			dst := out[pos][outOff : outOff+headVDim]
			for j := range headVDim {
				var sum float64
				for i := range headKDim {
					sum += float64(state[i*headVDim+j] * q[i])
				}
				dst[j] = sum
			}
		}
	}
	return out
}

// applyGatedRMSNorm applies per-head plain RMSNorm (weight * x / rms, never
// add-one) followed by elementwise SiLU gating with z, in place on coreOut.
func applyGatedRMSNorm(coreOut, z [][]float64, w []float64, numVHeads, headVDim int, eps float64) {
	for pos := range coreOut {
		row := coreOut[pos]
		zRow := z[pos]
		for vh := range numVHeads {
			lo := vh * headVDim
			normed := rmsNorm(row[lo:lo+headVDim], w, eps)
			for d := range headVDim {
				row[lo+d] = normed[d] * silu(zRow[lo+d])
			}
		}
	}
}
