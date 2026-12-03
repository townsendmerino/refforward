// Decoder sparse Mixture-of-Experts loading and forward pass for Mixtral,
// Qwen2-MoE, Qwen3-MoE, GLM-4-MoE, Flint, Llama 4, and Laguna.
//
// Routing and expert-major dispatch are shared with the encoder in forward/moe.go.

package forward

import (
	"fmt"

	"github.com/townsendmerino/refforward/config"
	"github.com/townsendmerino/refforward/safetensors"
)

type decoderExpert struct {
	gateWeight weightMatrix
	upWeight   weightMatrix
	downWeight weightMatrix
}

// decoderMoELayer holds one sparse MoE FFN layer's router, optional correction
// bias, routed experts, and optional (ungated or sigmoid-gated) shared expert.
type decoderMoELayer struct {
	routerWeight     weightMatrix
	correctionBias   []float64 // optional e_score_correction_bias (GLM-4-MoE, Laguna)
	experts          []decoderExpert
	hasSharedExpert  bool
	sharedGateWeight weightMatrix
	sharedUpWeight   weightMatrix
	sharedDownWeight weightMatrix
	hasSharedGate    bool         // sigmoid gate on shared expert (Qwen2-MoE)
	sharedGateProj   weightMatrix // [1, hiddenSize]
}

// loadDecoderMoELayer loads one sparse MoE FFN layer from store using zero-copy
// weight views for both per-expert and 3D-stacked expert layouts.
func loadDecoderMoELayer(cfg config.Llama, store *safetensors.Store, pfx string) (*decoderMoELayer, error) {
	hSize := cfg.HiddenSize
	moeCfg := cfg.MoE
	nExp := moeCfg.NumExperts
	inter := moeCfg.IntermediateSize

	moe := &decoderMoELayer{
		experts: make([]decoderExpert, nExp),
	}

	switch cfg.ModelType {
	case "mixtral":
		if store.Has(pfx + "block_sparse_moe.gate.weight") {
			rv, err := viewTensor(store, pfx+"block_sparse_moe.gate.weight", nExp, hSize)
			if err != nil {
				return nil, err
			}
			moe.routerWeight = contigMatrix(rv)
			for e := range nExp {
				ep := fmt.Sprintf("%sblock_sparse_moe.experts.%d.", pfx, e)
				w1, err := viewTensor(store, ep+"w1.weight", inter, hSize)
				if err != nil {
					return nil, err
				}
				w3, err := viewTensor(store, ep+"w3.weight", inter, hSize)
				if err != nil {
					return nil, err
				}
				w2, err := viewTensor(store, ep+"w2.weight", hSize, inter)
				if err != nil {
					return nil, err
				}
				moe.experts[e] = decoderExpert{
					gateWeight: contigMatrix(w1),
					upWeight:   contigMatrix(w3),
					downWeight: contigMatrix(w2),
				}
			}
		} else {
			rv, err := viewTensor(store, pfx+"mlp.gate.weight", nExp, hSize)
			if err != nil {
				return nil, err
			}
			moe.routerWeight = contigMatrix(rv)
			if err := loadStackedExperts(store, pfx+"mlp.experts.", nExp, hSize, inter, moe.experts); err != nil {
				return nil, err
			}
		}

	case "llama4":
		rv, err := viewTensor(store, pfx+"feed_forward.router.weight", nExp, hSize)
		if err != nil {
			return nil, err
		}
		moe.routerWeight = contigMatrix(rv)
		if err := loadLlama4TransposedExperts(store, pfx+"feed_forward.experts.", nExp, hSize, inter, moe.experts); err != nil {
			return nil, err
		}
		if err := loadSharedExpert(store, pfx+"feed_forward.shared_expert.", hSize, moeCfg.SharedExpertIntermediate, moe); err != nil {
			return nil, err
		}

	default:
		// qwen2_moe, qwen3_moe, glm4_moe, flint, laguna.
		rv, err := viewTensor(store, pfx+"mlp.gate.weight", nExp, hSize)
		if err != nil {
			return nil, err
		}
		moe.routerWeight = contigMatrix(rv)

		if moeCfg.HasCorrectionBias {
			biasName := pfx + "mlp.gate.e_score_correction_bias"
			if cfg.ModelType == "bailing_hybrid" {
				biasName = pfx + "mlp.gate.expert_bias"
			} else if !store.Has(biasName) && store.Has(pfx+"mlp.experts.e_score_correction_bias") {
				biasName = pfx + "mlp.experts.e_score_correction_bias"
			}
			moe.correctionBias, err = readTensor(store, biasName, nExp)
			if err != nil {
				return nil, err
			}
		}

		if store.Has(pfx + "mlp.experts.gate_up_proj") {
			if err := loadStackedExperts(store, pfx+"mlp.experts.", nExp, hSize, inter, moe.experts); err != nil {
				return nil, err
			}
		} else {
			for e := range nExp {
				ep := fmt.Sprintf("%smlp.experts.%d.", pfx, e)
				gw, err := viewTensor(store, ep+"gate_proj.weight", inter, hSize)
				if err != nil {
					return nil, err
				}
				uw, err := viewTensor(store, ep+"up_proj.weight", inter, hSize)
				if err != nil {
					return nil, err
				}
				dw, err := viewTensor(store, ep+"down_proj.weight", hSize, inter)
				if err != nil {
					return nil, err
				}
				moe.experts[e] = decoderExpert{
					gateWeight: contigMatrix(gw),
					upWeight:   contigMatrix(uw),
					downWeight: contigMatrix(dw),
				}
			}
		}

		if moeCfg.SharedExpertIntermediate > 0 {
			sp := pfx + "mlp.shared_expert."
			if !store.Has(sp+"gate_proj.weight") && store.Has(pfx+"mlp.shared_experts.gate_proj.weight") {
				sp = pfx + "mlp.shared_experts."
			}
			if err := loadSharedExpert(store, sp, hSize, moeCfg.SharedExpertIntermediate, moe); err != nil {
				return nil, err
			}
			if moeCfg.SharedExpertGated {
				gv, err := viewTensor(store, pfx+"mlp.shared_expert_gate.weight", 1, hSize)
				if err != nil {
					return nil, err
				}
				moe.sharedGateProj = contigMatrix(gv)
				moe.hasSharedGate = true
			}
		}
	}

	return moe, nil
}

// loadStackedExperts slices HF transformers v5 3D expert tensors
// gate_up_proj [nExp, 2*inter, hSize] and down_proj [nExp, hSize, inter] into
// zero-copy per-expert weight views.
func loadStackedExperts(store *safetensors.Store, pfx string, nExp, hSize, inter int, dst []decoderExpert) error {
	guAll, err := viewTensor(store, pfx+"gate_up_proj", nExp, 2*inter, hSize)
	if err != nil {
		return err
	}
	dAll, err := viewTensor(store, pfx+"down_proj", nExp, hSize, inter)
	if err != nil {
		return err
	}
	for e := range nExp {
		guExp, err := guAll.SliceRows(e, e+1)
		if err != nil {
			return fmt.Errorf("slice expert %d gate_up_proj: %w", e, err)
		}
		guExp.Shape = guExp.Shape[1:] // [2*inter, hSize]
		gView, err := guExp.SliceRows(0, inter)
		if err != nil {
			return fmt.Errorf("slice expert %d gate_proj: %w", e, err)
		}
		uView, err := guExp.SliceRows(inter, 2*inter)
		if err != nil {
			return fmt.Errorf("slice expert %d up_proj: %w", e, err)
		}
		dExp, err := dAll.SliceRows(e, e+1)
		if err != nil {
			return fmt.Errorf("slice expert %d down_proj: %w", e, err)
		}
		dExp.Shape = dExp.Shape[1:] // [hSize, inter]
		dst[e] = decoderExpert{
			gateWeight: contigMatrix(gView),
			upWeight:   contigMatrix(uView),
			downWeight: contigMatrix(dExp),
		}
	}
	return nil
}

// loadLlama4TransposedExperts slices Llama 4's batched [nExp, in, out] expert
// tensors (gate_up_proj [nExp, hSize, 2*inter], down_proj [nExp, inter, hSize])
// into zero-copy transposedMatrix views without copying or transposing in memory.
func loadLlama4TransposedExperts(store *safetensors.Store, pfx string, nExp, hSize, inter int, dst []decoderExpert) error {
	guAll, err := viewTensor(store, pfx+"gate_up_proj", nExp, hSize, 2*inter)
	if err != nil {
		return err
	}
	dAll, err := viewTensor(store, pfx+"down_proj", nExp, inter, hSize)
	if err != nil {
		return err
	}
	for e := range nExp {
		guExp, err := guAll.SliceRows(e, e+1)
		if err != nil {
			return fmt.Errorf("slice llama4 expert %d gate_up_proj: %w", e, err)
		}
		guExp.Shape = guExp.Shape[1:] // [hSize, 2*inter]
		dExp, err := dAll.SliceRows(e, e+1)
		if err != nil {
			return fmt.Errorf("slice llama4 expert %d down_proj: %w", e, err)
		}
		dExp.Shape = dExp.Shape[1:] // [inter, hSize]
		dst[e] = decoderExpert{
			gateWeight: transposedMatrix(guExp, 2*inter, 0),
			upWeight:   transposedMatrix(guExp, 2*inter, inter),
			downWeight: transposedMatrix(dExp, hSize, 0),
		}
	}
	return nil
}

func loadSharedExpert(store *safetensors.Store, pfx string, hSize, inter int, moe *decoderMoELayer) error {
	gw, err := viewTensor(store, pfx+"gate_proj.weight", inter, hSize)
	if err != nil {
		return err
	}
	uw, err := viewTensor(store, pfx+"up_proj.weight", inter, hSize)
	if err != nil {
		return err
	}
	dw, err := viewTensor(store, pfx+"down_proj.weight", hSize, inter)
	if err != nil {
		return err
	}
	moe.sharedGateWeight = contigMatrix(gw)
	moe.sharedUpWeight = contigMatrix(uw)
	moe.sharedDownWeight = contigMatrix(dw)
	moe.hasSharedExpert = true
	return nil
}

// evalGatedMLP computes down(act(gate(h)) * up(h)) over every token in h.
func evalGatedMLP(h [][]float64, gateW, upW, downW weightMatrix, hSize, inter int, act config.Activation) [][]float64 {
	gates := linearBatch(h, gateW, nil, inter, hSize)
	ups := linearBatch(h, upW, nil, inter, hSize)
	mids := make([][]float64, len(h))
	for pos := range h {
		mid := make([]float64, inter)
		for i := range inter {
			mid[i] = applyAct(gates[pos][i], act) * ups[pos][i]
		}
		mids[pos] = mid
	}
	return linearBatch(mids, downW, nil, hSize, inter)
}

// moeMLP evaluates one sparse MoE decoder FFN layer:
//  1. Route tokens via the shared router in forward/moe.go (softmax or sigmoid,
//     optional logit softcap, optional correction bias, optional group-limited
//     top-k, optional top-k renormalization, optional routed scaling factor).
//  2. Dispatch routed tokens to their top-k SwiGLU experts in ascending expert
//     order, scaling either the expert input (Llama 4) or expert output.
//  3. Add the optional shared expert (ungated for GLM-4-MoE/Flint/Llama 4/Laguna,
//     or sigmoid-gated via shared_expert_gate for Qwen2-MoE).
func (m *Model) moeMLP(moe *decoderMoELayer, h [][]float64) [][]float64 {
	hSize := m.cfg.HiddenSize
	moeCfg := m.cfg.MoE
	nExp := moeCfg.NumExperts

	routerLogits := linearBatch(h, moe.routerWeight, nil, nExp, hSize)
	var normP float64
	if moeCfg.NormTopKProb {
		normP = 1.0
	}
	topWeights, topExperts := routeTokens(routerLogits, moeRouterSpec{
		router:               moeCfg.Router,
		topK:                 moeCfg.NumExpertsPerTok,
		normP:                normP,
		normEps:              moeCfg.NormTopKEps,
		topKBeforeActivation: moeCfg.TopKBeforeActivation,
		routedScalingFactor:  moeCfg.RoutedScalingFactor,
		logitSoftcap:         moeCfg.RouterLogitSoftcap,
		correctionBias:       moe.correctionBias,
		numGroups:            moeCfg.NumGroups,
		topKGroup:            moeCfg.TopKGroup,
		groupTopK:            moeCfg.GroupTopK,
	})

	out := dispatchMoEExperts(h, nExp, topWeights, topExperts, moeCfg.RouterWeightOnInput, func(expertIdx int, expIn [][]float64) [][]float64 {
		exp := moe.experts[expertIdx]
		return evalGatedMLP(expIn, exp.gateWeight, exp.upWeight, exp.downWeight, hSize, moeCfg.IntermediateSize, m.cfg.HiddenAct)
	})

	if moe.hasSharedExpert {
		sharedOut := evalGatedMLP(h, moe.sharedGateWeight, moe.sharedUpWeight, moe.sharedDownWeight, hSize, moeCfg.SharedExpertIntermediate, m.cfg.HiddenAct)
		if moe.hasSharedGate {
			gateScores := linearBatch(h, moe.sharedGateProj, nil, 1, hSize)
			for pos := range sharedOut {
				g := sigmoid(gateScores[pos][0])
				for d := range hSize {
					sharedOut[pos][d] *= g
				}
			}
		}
		for pos := range out {
			for d := range hSize {
				out[pos][d] += sharedOut[pos][d]
			}
		}
	}
	return out
}
