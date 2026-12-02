// Sparse Mixture-of-Experts FFN for Nomic-BERT (nomic-embed-text-v2-moe):
// packed expert MLPs matching NomicRouter / NomicExperts / NomicExpertMLP in
// modeling_hf_nomic_bert.py, sharing routing and expert dispatch with the
// causal decoder via forward/moe.go.

package forward

import (
	"fmt"

	"github.com/townsendmerino/refforward/config"
	"github.com/townsendmerino/refforward/safetensors"
)

// encoderMoELayer holds one Nomic-MoE layer's router and zero-copy per-expert
// weight views.
//
// In NomicExpertMLP, both w1 and w2 have stored shape [num_experts*ffn, hidden]:
//   - expertW1[e] is [ffn, hidden], applied as x @ w1[e]^T
//   - expertW2[e] is [ffn, hidden], applied as act(x1) @ w2[e] (NO transpose)
type encoderMoELayer struct {
	routerWeight weightMatrix
	expertW1     []weightMatrix
	expertW2     []weightMatrix
	bias         []float64
}

func loadNomicMoELayer(cfg config.Encoder, store *safetensors.Store, pfx string) (*encoderMoELayer, error) {
	hSize := cfg.HiddenSize
	interSize := cfg.IntermediateSize
	nExp := cfg.NumExperts

	rv, err := viewTensor(store, pfx+"mlp.router.layer.weight", nExp, hSize)
	if err != nil {
		return nil, err
	}
	w1All, err := viewTensor(store, pfx+"mlp.experts.mlp.w1", nExp*interSize, hSize)
	if err != nil {
		return nil, err
	}
	w2All, err := viewTensor(store, pfx+"mlp.experts.mlp.w2", nExp*interSize, hSize)
	if err != nil {
		return nil, err
	}
	bias, err := readTensor(store, pfx+"mlp.experts.bias", hSize)
	if err != nil {
		return nil, err
	}

	expW1 := make([]weightMatrix, nExp)
	expW2 := make([]weightMatrix, nExp)
	for e := range nExp {
		lo := e * interSize
		hi := lo + interSize
		v1, err := w1All.SliceRows(lo, hi)
		if err != nil {
			return nil, fmt.Errorf("slice expert %d w1: %w", e, err)
		}
		v2, err := w2All.SliceRows(lo, hi)
		if err != nil {
			return nil, fmt.Errorf("slice expert %d w2: %w", e, err)
		}
		expW1[e] = contigMatrix(v1)
		expW2[e] = contigMatrix(v2)
	}

	return &encoderMoELayer{
		routerWeight: contigMatrix(rv),
		expertW1:     expW1,
		expertW2:     expW2,
		bias:         bias,
	}, nil
}

// linearBatchTransposed computes ys[pos] = xs[pos] @ W where W is stored
// row-major as [inDim, outDim] (no transpose), matching NomicExpertMLP's
// act_out.matmul(expert_w2). Each row r of W is decoded once and accumulated
// in ascending row order r = 0..inDim-1 so results are bit-deterministic.
func linearBatchTransposed(xs [][]float64, w weightMatrix, inDim, outDim int) [][]float64 {
	seqLen := len(xs)
	ys := make([][]float64, seqLen)
	for pos := range seqLen {
		ys[pos] = make([]float64, outDim)
	}
	if seqLen == 0 || inDim == 0 || outDim == 0 {
		return ys
	}

	rowBuf := make([]float64, outDim)
	for r := range inDim {
		if err := w.decodeRow(rowBuf, r, outDim); err != nil {
			panic(err)
		}
		for pos, x := range xs {
			xr := x[r]
			if xr == 0 {
				continue
			}
			y := ys[pos]
			for c := range outDim {
				y[c] += float64(xr * rowBuf[c])
			}
		}
	}
	return ys
}

// moeMLP evaluates NomicMoELayer on token hidden states h [seqLen, hiddenSize]:
//
//	probs                    = softmax(h @ W_router^T)
//	top_weights, top_experts = topk(probs, k)   (optional Lp norm if configured)
//	out[pos]                 = sum_{e in top_experts[pos]} top_w * (act(h[pos] @ w1[e]^T) @ w2[e]) + bias
func (e *Encoder) moeMLP(moe *encoderMoELayer, h [][]float64) [][]float64 {
	hSize := e.cfg.HiddenSize
	interSize := e.cfg.IntermediateSize
	nExp := e.cfg.NumExperts

	routerLogits := linearBatch(h, moe.routerWeight, nil, nExp, hSize)
	topWeights, topExperts := routeTokens(routerLogits, moeRouterSpec{
		router:              config.RouterSoftmax,
		topK:                e.cfg.MoETopK,
		normP:               e.cfg.MoENormalizeExpertWeights,
		routedScalingFactor: 1.0,
	})

	out := dispatchMoEExperts(h, nExp, topWeights, topExperts, false, func(expertIdx int, expIn [][]float64) [][]float64 {
		x1 := linearBatch(expIn, moe.expertW1[expertIdx], nil, interSize, hSize)
		for i := range x1 {
			for j := range interSize {
				x1[i][j] = applyEncoderAct(x1[i][j], e.cfg.HiddenAct)
			}
		}
		return linearBatchTransposed(x1, moe.expertW2[expertIdx], interSize, hSize)
	})

	for pos := range out {
		dst := out[pos]
		for d := range hSize {
			dst[d] += moe.bias[d]
		}
	}
	return out
}
