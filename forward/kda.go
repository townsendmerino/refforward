// Kimi Delta Attention (KDA) loading and forward pass for bailing_hybrid
// decoders (BailingMoeV3KimiDeltaAttention, backed by fla-org's
// naive_kda_lowerbound_gate and naive_recurrent_kda recurrence).
//
// Each step mirrors the reference recurrence and surrounding ops:
//   1. Separate Q/K/V linear projections followed by per-stream depthwise
//      causal conv1d (reusing causalDepthwiseConv1d) and SiLU.
//   2. Per-head L2 normalization (sum of squares + 1e-6) on Q and K.
//   3. Per-key-channel log-space decay gate g via lower-bound sigmoid
//      (lower_bound * sigmoid(exp(A_log) * (f_proj(h) + dt_bias))) and
//      per-head sigmoid write gate beta = sigmoid(b_proj(h)).
//   4. Sequential delta-rule recurrence with state S[hv, k, v], decaying along
//      the key axis (broadcast across V), updating S += (beta * k) (x) (v - S^T k),
//      and reading out o = (scale * q)^T S where scale = head_k_dim^(-0.5).
//   5. Sigmoid-gated per-head RMSNorm (rmsnorm(o, o_norm) * sigmoid(g_proj(h)))
//      and output projection o_proj.

package forward

import (
	"math"

	"github.com/townsendmerino/refforward/config"
	"github.com/townsendmerino/refforward/internal/fmath"
	"github.com/townsendmerino/refforward/safetensors"
)

// kdaL2NormEps matches fla's l2norm(x, eps=1e-6) applied to Q and K before the
// KDA recurrence.
const kdaL2NormEps = 1e-6

// kdaLayer holds the weights and hyperparameters for one Kimi Delta Attention
// decoder layer.
type kdaLayer struct {
	qWeight        weightMatrix // [proj, hiddenSize]
	kWeight        weightMatrix // [proj, hiddenSize]
	vWeight        weightMatrix // [proj, hiddenSize]
	qConvWeight    []float64    // [proj, 1, convKernelSize] flattened as [c*K + k]
	kConvWeight    []float64    // [proj, 1, convKernelSize]
	vConvWeight    []float64    // [proj, 1, convKernelSize]
	aLog           []float64    // [numHeads]
	fWeight        weightMatrix // [proj, hiddenSize]
	dtBias         []float64    // [proj]
	bWeight        weightMatrix // [numHeads, hiddenSize]
	gWeight        weightMatrix // [proj, hiddenSize]
	oNorm          []float64    // [headDim]
	oWeight        weightMatrix // [hiddenSize, proj]
	numHeads       int
	headDim        int
	convKernelSize int
	lowerBound     float64
}

// loadKDAAttention loads one KDA layer's projections, per-stream depthwise
// convolution kernels, decay/write/output gate weights, and gated RMSNorm
// weight under attnPfx (e.g. "model.layers.0.attention.").
func loadKDAAttention(cfg config.Llama, store *safetensors.Store, attnPfx string) (*kdaLayer, error) {
	hSize := cfg.HiddenSize
	nHeads := cfg.NumAttentionHeads
	headDim := cfg.KDA.HeadDim
	proj := nHeads * headDim
	kSize := cfg.KDA.ConvKernelSize

	qv, err := viewTensor(store, attnPfx+"q_proj.weight", proj, hSize)
	if err != nil {
		return nil, err
	}
	kv, err := viewTensor(store, attnPfx+"k_proj.weight", proj, hSize)
	if err != nil {
		return nil, err
	}
	vv, err := viewTensor(store, attnPfx+"v_proj.weight", proj, hSize)
	if err != nil {
		return nil, err
	}
	qConv, err := readTensor(store, attnPfx+"q_conv1d.weight", proj, 1, kSize)
	if err != nil {
		return nil, err
	}
	kConv, err := readTensor(store, attnPfx+"k_conv1d.weight", proj, 1, kSize)
	if err != nil {
		return nil, err
	}
	vConv, err := readTensor(store, attnPfx+"v_conv1d.weight", proj, 1, kSize)
	if err != nil {
		return nil, err
	}
	aLog, err := readTensor(store, attnPfx+"A_log", nHeads)
	if err != nil {
		return nil, err
	}
	fv, err := viewTensor(store, attnPfx+"f_proj.weight", proj, hSize)
	if err != nil {
		return nil, err
	}
	dtBias, err := readTensor(store, attnPfx+"dt_bias", proj)
	if err != nil {
		return nil, err
	}
	bv, err := viewTensor(store, attnPfx+"b_proj.weight", nHeads, hSize)
	if err != nil {
		return nil, err
	}
	gv, err := viewTensor(store, attnPfx+"g_proj.weight", proj, hSize)
	if err != nil {
		return nil, err
	}
	oNorm, err := readTensor(store, attnPfx+"o_norm.weight", headDim)
	if err != nil {
		return nil, err
	}
	ov, err := viewTensor(store, attnPfx+"o_proj.weight", hSize, proj)
	if err != nil {
		return nil, err
	}

	return &kdaLayer{
		qWeight:        contigMatrix(qv),
		kWeight:        contigMatrix(kv),
		vWeight:        contigMatrix(vv),
		qConvWeight:    qConv,
		kConvWeight:    kConv,
		vConvWeight:    vConv,
		aLog:           aLog,
		fWeight:        contigMatrix(fv),
		dtBias:         dtBias,
		bWeight:        contigMatrix(bv),
		gWeight:        contigMatrix(gv),
		oNorm:          oNorm,
		oWeight:        contigMatrix(ov),
		numHeads:       nHeads,
		headDim:        headDim,
		convKernelSize: kSize,
		lowerBound:     cfg.KDA.LowerBound,
	}, nil
}

// evalKDA evaluates one Kimi Delta Attention layer over the full sequence h
// ([seqLen][hiddenSize]) and returns the output projection [seqLen][hiddenSize].
func evalKDA(kda *kdaLayer, h [][]float64, hiddenSize int, normEps float64) [][]float64 {
	nHeads := kda.numHeads
	headDim := kda.headDim
	proj := nHeads * headDim

	q := kdaConvSiLU(linearBatch(h, kda.qWeight, nil, proj, hiddenSize), kda.qConvWeight, proj, kda.convKernelSize)
	k := kdaConvSiLU(linearBatch(h, kda.kWeight, nil, proj, hiddenSize), kda.kConvWeight, proj, kda.convKernelSize)
	v := kdaConvSiLU(linearBatch(h, kda.vWeight, nil, proj, hiddenSize), kda.vConvWeight, proj, kda.convKernelSize)

	kdaL2NormHeads(q, nHeads, headDim, kdaL2NormEps)
	kdaL2NormHeads(k, nHeads, headDim, kdaL2NormEps)

	rawGate := linearBatch(h, kda.fWeight, nil, proj, hiddenSize)
	g := kdaLowerboundGate(rawGate, kda.aLog, kda.dtBias, nHeads, headDim, kda.lowerBound)

	betaLogits := linearBatch(h, kda.bWeight, nil, nHeads, hiddenSize)
	beta := make([][]float64, len(betaLogits))
	for pos, row := range betaLogits {
		bRow := make([]float64, nHeads)
		for hd := range nHeads {
			bRow[hd] = sigmoid(row[hd])
		}
		beta[pos] = bRow
	}

	o, _ := kdaRecurrent(q, k, v, g, beta, nHeads, nHeads, headDim, headDim, nil)

	gOut := linearBatch(h, kda.gWeight, nil, proj, hiddenSize)
	kdaGatedRMSNorm(o, gOut, kda.oNorm, nHeads, headDim, normEps)
	return linearBatch(o, kda.oWeight, nil, hiddenSize, proj)
}

// kdaConvSiLU applies a bias-free depthwise causal 1D convolution followed by
// elementwise SiLU, matching fla's ShortConvolution(activation="silu").
func kdaConvSiLU(x [][]float64, weight []float64, channels, kernelSize int) [][]float64 {
	y := causalDepthwiseConv1d(x, weight, nil, channels, kernelSize)
	for pos := range y {
		for c := range channels {
			y[pos][c] = silu(y[pos][c])
		}
	}
	return y
}

// kdaL2NormHeads divides each [headDim] head slice of x in place by
// sqrt(sum(v^2) + eps), matching fla's l2norm.
func kdaL2NormHeads(x [][]float64, nHeads, headDim int, eps float64) {
	for pos := range x {
		for hd := range nHeads {
			head := x[pos][hd*headDim : (hd+1)*headDim]
			var sumSq float64
			for _, v := range head {
				sumSq += float64(v * v)
			}
			invNorm := 1.0 / math.Sqrt(sumSq+eps)
			for d := range head {
				head[d] *= invNorm
			}
		}
	}
}

// kdaLowerboundGate computes KDA's per-channel log-space decay gate, matching
// fla's naive_kda_lowerbound_gate:
//
//	g[pos, hd, d] = lowerBound * sigmoid(exp(aLog[hd]) * (rawGate[pos, hd, d] + dtBias[hd, d]))
//
// Either aLog or dtBias may be nil to omit that term.
func kdaLowerboundGate(rawGate [][]float64, aLog, dtBias []float64, nHeads, headDim int, lowerBound float64) [][]float64 {
	var expA []float64
	if aLog != nil {
		expA = make([]float64, nHeads)
		for hd := range nHeads {
			expA[hd] = fmath.Exp(aLog[hd])
		}
	}
	proj := nHeads * headDim
	out := make([][]float64, len(rawGate))
	for pos, row := range rawGate {
		gRow := make([]float64, proj)
		for hd := range nHeads {
			base := hd * headDim
			for d := range headDim {
				val := row[base+d]
				if dtBias != nil {
					val += dtBias[base+d]
				}
				if expA != nil {
					val *= expA[hd]
				}
				gRow[base+d] = lowerBound * sigmoid(val)
			}
		}
		out[pos] = gRow
	}
	return out
}

// kdaRecurrent evaluates the sequential Kimi Delta Attention recurrence over
// seqLen timesteps, matching fla's naive_recurrent_kda:
//   - q, k: [seqLen][nQKHeads * headK]
//   - v:    [seqLen][nVHeads * headV]  (nVHeads is a multiple of nQKHeads)
//   - g:    [seqLen][nVHeads * headK]  (log-space per-key-channel decay)
//   - beta: [seqLen][nVHeads]          (post-sigmoid write gate)
//   - initialState: optional [nVHeads][headK * headV] initial state S_0
//
// State S[hv] has shape [headK, headV] stored row-major. At each step t:
//  1. S[hv, ki, vi] *= exp(g[t, hv, ki])               (decay along key axis)
//  2. err[vi] = v[t, hv, vi] - sum_ki k[t, qk, ki] * S[hv, ki, vi]
//  3. S[hv, ki, vi] += (beta[t, hv] * k[t, qk, ki]) * err[vi]
//  4. o[t, hv, vi] = sum_ki (q[t, qk, ki] * headK^-0.5) * S[hv, ki, vi]
func kdaRecurrent(
	q, k, v, g, beta [][]float64,
	nQKHeads, nVHeads, headK, headV int,
	initialState [][]float64,
) (out [][]float64, finalState [][]float64) {
	seqLen := len(v)
	groupSize := nVHeads / nQKHeads
	scale := 1.0 / math.Sqrt(float64(headK))

	state := make([][]float64, nVHeads)
	for hv := range nVHeads {
		s := make([]float64, headK*headV)
		if initialState != nil {
			copy(s, initialState[hv])
		}
		state[hv] = s
	}

	out = make([][]float64, seqLen)
	errBuf := make([]float64, headV)
	qScaled := make([]float64, headK)

	for pos := range seqLen {
		oRow := make([]float64, nVHeads*headV)
		for hv := range nVHeads {
			qkHead := hv / groupSize
			qHead := q[pos][qkHead*headK : (qkHead+1)*headK]
			kHead := k[pos][qkHead*headK : (qkHead+1)*headK]
			vHead := v[pos][hv*headV : (hv+1)*headV]
			gHead := g[pos][hv*headK : (hv+1)*headK]
			b := beta[pos][hv]
			s := state[hv]

			// 1. Per-key-channel exponential decay broadcast across value columns.
			for ki := range headK {
				decay := fmath.Exp(gHead[ki])
				row := s[ki*headV : (ki+1)*headV]
				for vi := range headV {
					row[vi] *= decay
				}
			}

			// 2. Delta-rule prediction error: err = v - S^T k.
			for vi := range headV {
				var kv float64
				for ki := range headK {
					kv += float64(kHead[ki] * s[ki*headV+vi])
				}
				errBuf[vi] = vHead[vi] - kv
			}

			// 3. Rank-1 state update: S += (beta * k) (x) err.
			for ki := range headK {
				bk := float64(b * kHead[ki])
				row := s[ki*headV : (ki+1)*headV]
				for vi := range headV {
					row[vi] += float64(bk * errBuf[vi])
				}
			}

			// 4. Output readout: o = (scale * q)^T S.
			for ki := range headK {
				qScaled[ki] = qHead[ki] * scale
			}
			oHead := oRow[hv*headV : (hv+1)*headV]
			for vi := range headV {
				var acc float64
				for ki := range headK {
					acc += float64(qScaled[ki] * s[ki*headV+vi])
				}
				oHead[vi] = acc
			}
		}
		out[pos] = oRow
	}
	return out, state
}

// kdaGatedRMSNorm applies per-head RMSNorm with shared weight oNorm and
// elementwise sigmoid gating from gOut in place on o, matching fla's
// FusedRMSNormGated(activation="sigmoid"): rmsnorm(o) * oNorm * sigmoid(gOut).
func kdaGatedRMSNorm(o, gOut [][]float64, oNorm []float64, nHeads, headDim int, eps float64) {
	for pos := range o {
		for hd := range nHeads {
			lo := hd * headDim
			hi := lo + headDim
			normed := rmsNorm(o[pos][lo:hi], oNorm, eps)
			gate := gOut[pos][lo:hi]
			dst := o[pos][lo:hi]
			for d := range headDim {
				dst[d] = normed[d] * sigmoid(gate[d])
			}
		}
	}
}
