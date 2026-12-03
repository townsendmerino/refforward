// Named attention sub-steps shared across causal decoder families:
// QK-norm (per-head, whole-vector, and Llama 4 parameter-free L2), position-
// dependent query scaling (Ministral 3 and Llama 4 NoPE temperature tuning),
// sliding-window and chunked causal ranges, softmax with learned attention
// sinks (Flint), and per-head / per-element attention output gating (Spark 2.5,
// Laguna).

package forward

import (
	"math"

	"github.com/townsendmerino/refforward/config"
	"github.com/townsendmerino/refforward/internal/fmath"
)

// applyQKNorm applies RMSNorm to projected Q or K vectors before RoPE:
//   - QKNormPerHead (Qwen3, Qwen3-VL, Qwen3-MoE, GLM-4-MoE, Flint, Laguna):
//     each head of width headDim is normalized independently using the shared
//     [headDim] weight w.
//   - QKNormWhole (Olmo 3): the entire projected vector across all heads is
//     normalized once using the [nHeads*headDim] weight w.
//   - QKNormNone / QKNormL2: leaves vecs unchanged (QKNormL2 runs after RoPE
//     via applyL2QKNorm).
func applyQKNorm(vecs [][]float64, w []float64, kind config.QKNormKind, normKind config.NormKind, nHeads, headDim int, eps float64) {
	normFn := rmsNorm
	if normKind == config.NormRMSAddOne {
		normFn = rmsNormAddOne
	}
	switch kind {
	case config.QKNormPerHead:
		for pos := range vecs {
			for h := range nHeads {
				lo := h * headDim
				copy(vecs[pos][lo:lo+headDim], normFn(vecs[pos][lo:lo+headDim], w, eps))
			}
		}
	case config.QKNormWhole:
		for pos := range vecs {
			vecs[pos] = normFn(vecs[pos], w, eps)
		}
	}
}

// applyVNorm applies Gemma 4's weightless per-head RMSNorm (Gemma4RMSNorm with
// with_scale=False) to projected value vectors.
func applyVNorm(vecs [][]float64, nKV, headDim int, eps float64) {
	for pos := range vecs {
		for h := range nKV {
			lo := h * headDim
			copy(vecs[pos][lo:lo+headDim], rmsNormNoScale(vecs[pos][lo:lo+headDim], eps))
		}
	}
}

// applyL2QKNorm applies Llama 4's parameter-free per-head L2/RMS normalization
// (x_i / sqrt(mean(x^2) + eps)) after RoPE on rotary layers (Llama4TextL2Norm).
func applyL2QKNorm(vecs [][]float64, nHeads, headDim int, eps float64) {
	invN := 1.0 / float64(headDim)
	for pos := range vecs {
		for h := range nHeads {
			head := vecs[pos][h*headDim : (h+1)*headDim]
			var sumSq float64
			for _, v := range head {
				sumSq += float64(v * v)
			}
			invRMS := 1.0 / math.Sqrt(float64(sumSq*invN)+eps)
			for i := range head {
				head[i] *= invRMS
			}
		}
	}
}

// scaleQueriesByPosition applies Ministral 3's Llama-4-style query temperature
// scaling after RoPE: each query vector at position pos is multiplied by
// 1 + beta*ln(1 + floor(pos/origMaxPos)), matching HF's get_llama_4_attn_scale.
// Positions below origMaxPos receive a factor of 1.0; beta == 0 is a no-op.
func scaleQueriesByPosition(qs [][]float64, beta float64, origMaxPos int) {
	if beta == 0 {
		return
	}
	denom := float64(origMaxPos)
	for pos := range qs {
		scale := 1.0 + float64(beta*fmath.Log(1.0+math.Floor(float64(pos)/denom)))
		if scale == 1.0 {
			continue
		}
		for i := range qs[pos] {
			qs[pos][i] *= scale
		}
	}
}

// scaleNoPEQueries applies Llama 4's NoPE-layer attention temperature tuning:
// each query vector at position pos is multiplied by
// 1 + attnScale * log1p(floor((pos + 1) / floorScale)), matching
// Llama4TextAttention.forward.
func scaleNoPEQueries(qs [][]float64, floorScale int, attnScale float64) {
	if attnScale == 0 {
		return
	}
	denom := float64(floorScale)
	for pos := range qs {
		scale := 1.0 + float64(attnScale*fmath.Log1p(math.Floor(float64(pos+1)/denom)))
		if scale == 1.0 {
			continue
		}
		for i := range qs[pos] {
			qs[pos][i] *= scale
		}
	}
}

// causalWindowStart returns the earliest key position visible to query position
// pos under a causal sliding window of width window, or 0 when window == 0
// (full causal attention). Matches HF's sliding_window_overlay:
// kv_idx > q_idx - sliding_window, i.e. kv_idx >= max(0, pos - window + 1).
func causalWindowStart(pos, window int) int {
	if window <= 0 || pos < window {
		return 0
	}
	return pos - window + 1
}

// attnWindowStart returns the earliest key position visible to query position
// pos under either a chunked causal mask (Llama 4: kv_idx/chunk == pos/chunk)
// or a sliding-window causal mask, or 0 for full causal attention.
func attnWindowStart(pos, window, chunkSize int) int {
	if chunkSize > 0 {
		return (pos / chunkSize) * chunkSize
	}
	return causalWindowStart(pos, window)
}

// softmaxWithSinkInPlace replaces x with the first len(x) entries of
// softmax([x..., sink]), matching Flint's learned per-head attention sink
// (an extra softmax logit attending to a zero value vector).
func softmaxWithSinkInPlace(x []float64, sink float64) {
	m := sink
	for _, v := range x {
		m = max(m, v)
	}
	sum := fmath.Exp(sink - m)
	for i, v := range x {
		e := fmath.Exp(v - m)
		x[i] = e
		sum += e
	}
	for i := range x {
		x[i] /= sum
	}
}

// softplus computes ln(1 + exp(x)) with PyTorch's F.softplus(beta=1, threshold=20)
// linear tail for numerical stability.
func softplus(x float64) float64 {
	if x > 20.0 {
		return x
	}
	return fmath.Log1p(fmath.Exp(x))
}

// applyAttnOutputGate multiplies attention outputs (after softmax(Q·K^T)*V and
// before o_proj) by a gate projected from the post-input_layernorm input h:
//   - AttnGateSigmoid, per-head (Spark 2.5): sigmoid(g_proj(h))[hd] broadcast over headDim
//   - AttnGateSigmoid, per-element (Qwen3-Next): sigmoid(q_gate(h))[hd*headDim + d]
//   - AttnGateSoftplus, per-head (Laguna XS.2/XS-2.1): softplus(g_proj(h))[hd] broadcast over headDim
//   - AttnGateSoftplus, per-element (Laguna M.1): softplus(g_proj(h))[hd*headDim + d]
func applyAttnOutputGate(attnOuts, h [][]float64, gateWeight weightMatrix, gateBias []float64, act config.AttnGateAct, perElement bool, nHeads, headDim, hiddenSize int) {
	outDim := nHeads
	if perElement {
		outDim = nHeads * headDim
	}
	gateScores := linearBatch(h, gateWeight, gateBias, outDim, hiddenSize)
	evalGate := sigmoid
	if act == config.AttnGateSoftplus {
		evalGate = softplus
	}
	for pos := range attnOuts {
		if perElement {
			for i := range outDim {
				attnOuts[pos][i] *= evalGate(gateScores[pos][i])
			}
		} else {
			for hd := range nHeads {
				g := evalGate(gateScores[pos][hd])
				outHead := attnOuts[pos][hd*headDim : (hd+1)*headDim]
				for d := range headDim {
					outHead[d] *= g
				}
			}
		}
	}
}

// attnSpec describes how attendHeads scores and masks keys.
type attnSpec struct {
	nHeads, nKV, headDim int
	vHeadDim             int       // value/output head width (0 means equal to headDim)
	scale                float64   // multiplies q.k before softcap and softmax
	softcap              float64   // > 0 applies cap*tanh(score/cap) (Gemma 2)
	sinks                []float64 // optional learned per-head sink logits (Flint)
	// keyRange returns the half-open range of key positions visible to query pos.
	keyRange func(pos int) (start, end int)
}

// attendHeads runs grouped-query scaled dot-product attention over prepared
// [seqLen][heads*headDim] query/key projections and [seqLen][nKV*vHeadDim]
// value projections, returning the concatenated [seqLen][nHeads*vHeadDim]
// head outputs before the output projection.
func attendHeads(qs, ks, vs [][]float64, spec attnSpec) [][]float64 {
	groupSize := spec.nHeads / spec.nKV
	headDim := spec.headDim
	vHeadDim := spec.vHeadDim
	if vHeadDim == 0 {
		vHeadDim = headDim
	}
	out := make([][]float64, len(qs))
	for pos := range qs {
		attnOut := make([]float64, spec.nHeads*vHeadDim)
		start, end := spec.keyRange(pos)
		scores := make([]float64, end-start)
		for hd := range spec.nHeads {
			kvIdx := hd / groupSize
			kLo := kvIdx * headDim
			vLo := kvIdx * vHeadDim
			qHead := qs[pos][hd*headDim : (hd+1)*headDim]
			for k := range scores {
				scores[k] = dot(qHead, ks[start+k][kLo:kLo+headDim]) * spec.scale
			}
			if spec.softcap > 0 {
				softcapInPlace(scores, spec.softcap)
			}
			if spec.sinks != nil {
				softmaxWithSinkInPlace(scores, spec.sinks[hd])
			} else {
				softmaxInPlace(scores)
			}
			outHead := attnOut[hd*vHeadDim : (hd+1)*vHeadDim]
			for k, w := range scores {
				vHead := vs[start+k][vLo : vLo+vHeadDim]
				for d := range vHeadDim {
					outHead[d] += float64(w * vHead[d])
				}
			}
		}
		out[pos] = attnOut
	}
	return out
}
