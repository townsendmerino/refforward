// Shared Mixture-of-Experts routing and expert-dispatch math used by both the
// bidirectional encoder (Nomic-MoE) and sparse MoE causal decoders (Mixtral,
// Qwen2-MoE, Qwen3-MoE, GLM-4-MoE, Flint, Llama 4, and Laguna).

package forward

import (
	"math"

	"github.com/townsendmerino/refforward/config"
	"github.com/townsendmerino/refforward/internal/fmath"
)

// moeRouterSpec configures how token router logits are turned into top-k expert
// indices and routing weights.
type moeRouterSpec struct {
	router               config.RouterKind
	topK                 int
	normP                float64   // > 0 divides top-k weights by their Lp norm (1.0 for sum renormalization)
	normEps              float64   // added to denominator during normalization (1e-20 for glm4_moe)
	topKBeforeActivation bool      // run top-k on raw logits then apply sigmoid (Llama 4)
	routedScalingFactor  float64   // multiplies selected weights (1.0 when unused)
	logitSoftcap         float64   // > 0 applies cap*tanh(logit/cap) before scoring (Laguna)
	correctionBias       []float64 // optional e_score_correction_bias added for selection only
	perExpertScale       []float64 // optional per-expert multiplier applied after top-k normalization (Gemma 4 MoE)
	numGroups            int       // > 1 enables group-limited top-k (GLM-4-MoE, DeepSeek V2/V3, Kimi K2)
	topKGroup            int       // number of groups kept when numGroups > 1
	groupTopK            int       // experts summed per group to score groups (1 = max for DeepSeek V2; <= 0 or 2 = top-2 sum)
}

// selectTopK picks the k largest entries in scores in descending order,
// breaking exact ties by choosing the lower index first (matching PyTorch's
// CPU torch.topk). When normalizeP > 0, topVals is divided by its Lp norm.
func selectTopK(scores []float64, k int, normalizeP float64) (topVals []float64, topIdx []int) {
	topVals = make([]float64, k)
	topIdx = make([]int, k)
	chosen := make([]bool, len(scores))

	for slot := range k {
		bestIdx := -1
		bestVal := math.Inf(-1)
		for i, v := range scores {
			if chosen[i] {
				continue
			}
			// Strictly greater ensures ties resolve to the lower index.
			if bestIdx < 0 || v > bestVal {
				bestIdx = i
				bestVal = v
			}
		}
		chosen[bestIdx] = true
		topIdx[slot] = bestIdx
		topVals[slot] = bestVal
	}
	normalizeTopKWeights(topVals, normalizeP, 0)
	return topVals, topIdx
}

// normalizeTopKWeights divides topWeights in place by ||topWeights||_p + eps
// when p > 0.
func normalizeTopKWeights(topWeights []float64, p, eps float64) {
	if p <= 0 {
		return
	}
	var norm float64
	switch p {
	case 1.0:
		for _, w := range topWeights {
			norm += math.Abs(w)
		}
	case 2.0:
		var sumSq float64
		for _, w := range topWeights {
			sumSq += float64(w * w)
		}
		norm = math.Sqrt(sumSq)
	default:
		var sumP float64
		for _, w := range topWeights {
			sumP += fmath.Pow(math.Abs(w), p)
		}
		norm = fmath.Pow(sumP, 1.0/p)
	}
	denom := norm + eps
	if denom > 0 {
		for i := range topWeights {
			topWeights[i] /= denom
		}
	}
}

// applyGroupMask implements DeepSeek/GLM-4-MoE group-limited routing:
// experts are partitioned into nGroups contiguous groups, each group is scored
// by the sum of its top groupTopK selection scores (1 = max for DeepSeek V2;
// 2 = top-2 sum for GLM-4-MoE / DeepSeek V3 / Kimi K2), the top topKGroup
// groups are kept, and experts outside those groups are masked to -Inf.
func applyGroupMask(selScores []float64, nGroups, topKGroup, groupTopK int) []float64 {
	if groupTopK <= 0 {
		groupTopK = 2
	}
	groupSize := len(selScores) / nGroups
	groupScores := make([]float64, nGroups)
	for g := range nGroups {
		topG, _ := selectTopK(selScores[g*groupSize:(g+1)*groupSize], groupTopK, 0)
		sum := topG[0]
		for _, v := range topG[1:] {
			sum += v
		}
		groupScores[g] = sum
	}
	_, chosenGroups := selectTopK(groupScores, topKGroup, 0)
	keepGroup := make([]bool, nGroups)
	for _, g := range chosenGroups {
		keepGroup[g] = true
	}
	masked := make([]float64, len(selScores))
	for i, v := range selScores {
		if keepGroup[i/groupSize] {
			masked[i] = v
		} else {
			masked[i] = math.Inf(-1)
		}
	}
	return masked
}

// routeTokens converts raw per-token router logits [seqLen, numExperts] into
// per-token top-k routing weights and expert indices according to spec.
func routeTokens(routerLogits [][]float64, spec moeRouterSpec) (topWeights [][]float64, topExperts [][]int) {
	seqLen := len(routerLogits)
	topWeights = make([][]float64, seqLen)
	topExperts = make([][]int, seqLen)

	for pos := range seqLen {
		raw := routerLogits[pos]
		nExp := len(raw)
		logits := make([]float64, nExp)
		copy(logits, raw)
		if spec.logitSoftcap > 0 {
			for i, v := range logits {
				logits[i] = fmath.Tanh(v/spec.logitSoftcap) * spec.logitSoftcap
			}
		}

		if spec.topKBeforeActivation {
			// Select top-k on raw logits, then apply router activation (sigmoid for
			// Llama 4, softmax for GraniteMoeHybrid).
			vals, idx := selectTopK(logits, spec.topK, 0)
			switch spec.router {
			case config.RouterSoftmax:
				softmaxInPlace(vals)
			case config.RouterSigmoid:
				for s, v := range vals {
					vals[s] = sigmoid(v)
				}
			}
			topWeights[pos] = vals
			topExperts[pos] = idx
			continue
		}

		scores := make([]float64, nExp)
		switch spec.router {
		case config.RouterSoftmax:
			copy(scores, logits)
			softmaxInPlace(scores)
		case config.RouterSigmoid:
			for i, v := range logits {
				scores[i] = sigmoid(v)
			}
		}

		selScores := scores
		if spec.correctionBias != nil {
			selScores = make([]float64, nExp)
			for i, v := range scores {
				selScores[i] = v + spec.correctionBias[i]
			}
		}
		if spec.numGroups > 1 {
			selScores = applyGroupMask(selScores, spec.numGroups, spec.topKGroup, spec.groupTopK)
		}

		_, idx := selectTopK(selScores, spec.topK, 0)
		vals := make([]float64, spec.topK)
		for s, e := range idx {
			// Always gather unbiased scores even when correctionBias shifted selection.
			vals[s] = scores[e]
		}
		normalizeTopKWeights(vals, spec.normP, spec.normEps)
		if spec.routedScalingFactor != 0 && spec.routedScalingFactor != 1.0 {
			for s := range vals {
				vals[s] *= spec.routedScalingFactor
			}
		}
		if spec.perExpertScale != nil {
			for s, e := range idx {
				vals[s] *= spec.perExpertScale[e]
			}
		}
		topWeights[pos] = vals
		topExperts[pos] = idx
	}
	return topWeights, topExperts
}

// dispatchMoEExperts evaluates routed experts in ascending expert-index order
// (matching HF's `for expert_idx in expert_hit:` loop) and accumulates each
// expert's weighted outputs into [seqLen, hiddenSize].
//
// When weightOnInput is true (Llama 4), each routed token's input vector is
// scaled by its router weight before entering the expert MLP and the expert
// output is summed unweighted; otherwise the expert runs on the unscaled input
// and its output is scaled by the router weight before accumulation.
func dispatchMoEExperts(
	h [][]float64,
	nExp int,
	topWeights [][]float64,
	topExperts [][]int,
	weightOnInput bool,
	evalExpert func(expertIdx int, inputs [][]float64) [][]float64,
) [][]float64 {
	seqLen := len(h)
	if seqLen == 0 {
		return nil
	}
	hSize := len(h[0])
	out := make([][]float64, seqLen)
	for pos := range seqLen {
		out[pos] = make([]float64, hSize)
	}

	for expertIdx := range nExp {
		var tokPositions []int
		var tokWeights []float64
		for pos := range seqLen {
			for slot, e := range topExperts[pos] {
				if e == expertIdx {
					tokPositions = append(tokPositions, pos)
					tokWeights = append(tokWeights, topWeights[pos][slot])
				}
			}
		}
		if len(tokPositions) == 0 {
			continue
		}

		expIn := make([][]float64, len(tokPositions))
		for i, pos := range tokPositions {
			if weightOnInput {
				w := tokWeights[i]
				scaled := make([]float64, hSize)
				for d := range hSize {
					scaled[d] = h[pos][d] * w
				}
				expIn[i] = scaled
			} else {
				expIn[i] = h[pos]
			}
		}

		expOut := evalExpert(expertIdx, expIn)
		for i, pos := range tokPositions {
			dst := out[pos]
			src := expOut[i]
			if weightOnInput {
				for d := range hSize {
					dst[d] += src[d]
				}
			} else {
				w := tokWeights[i]
				for d := range hSize {
					dst[d] += float64(src[d] * w)
				}
			}
		}
	}
	return out
}
