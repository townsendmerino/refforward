// Nemotron-H single-op-per-block decoder loader (NemotronHBlock,
// NemotronHMamba2Mixer, NemotronHAttention, NemotronHMLP, NemotronHMoE in HF
// modeling_nemotron_h.py).
//
// Mamba-2 blocks reuse loadMamba2Layer / evalMamba2 (with grouped gated RMSNorm
// across n_groups), attention blocks reuse loadStandardAttentionAt / Model.attention,
// dense MLP blocks reuse Model.mlp / evalNonGatedMLP, and MoE blocks reuse
// Model.moeMLP / routeTokens / dispatchMoEExperts.

package forward

import (
	"fmt"

	"github.com/townsendmerino/refforward/config"
	"github.com/townsendmerino/refforward/safetensors"
)

// loadNemotronHLayer loads one single-op NemotronHBlock: pre-RMSNorm
// (norm.weight) and one mixer (Mamba-2, NoPE attention, non-gated relu^2 MLP,
// or sigmoid-routed non-gated relu^2 MoE).
func loadNemotronHLayer(cfg config.Llama, lc config.LayerConfig, store *safetensors.Store, pfx string, l *llamaLayer) error {
	hSize := cfg.HiddenSize
	var err error

	if l.attnPreNorm, err = readTensor(store, pfx+"norm.weight", hSize); err != nil {
		return err
	}
	mixerPfx := pfx + "mixer."

	switch {
	case lc.IsMamba2:
		l.mamba2, err = loadMamba2Layer(cfg, store, mixerPfx)
		return err
	case lc.IsMoE:
		l.moe, err = loadNemotronHMoE(cfg, store, mixerPfx)
		return err
	case lc.IsMLPOnly:
		l.isMLPOnly = true
		inter := l.intermediateSize
		uv, err := viewTensor(store, mixerPfx+"up_proj.weight", inter, hSize)
		if err != nil {
			return err
		}
		dv, err := viewTensor(store, mixerPfx+"down_proj.weight", hSize, inter)
		if err != nil {
			return err
		}
		l.upWeight = contigMatrix(uv)
		l.downWeight = contigMatrix(dv)
		if cfg.MLPBias {
			if l.upBias, err = readTensor(store, mixerPfx+"up_proj.bias", inter); err != nil {
				return err
			}
			if l.downBias, err = readTensor(store, mixerPfx+"down_proj.bias", hSize); err != nil {
				return err
			}
		}
		return nil
	default:
		return loadStandardAttentionAt(cfg, store, mixerPfx, l)
	}
}

// loadNemotronHMoE loads one NemotronHMoE block (sigmoid router with
// e_score_correction_bias, optional fc1/fc2 latent projections, non-gated
// per-expert or 3D-stacked relu^2 experts, and non-gated relu^2 shared_experts).
func loadNemotronHMoE(cfg config.Llama, store *safetensors.Store, mixerPfx string) (*decoderMoELayer, error) {
	hSize := cfg.HiddenSize
	moeCfg := cfg.MoE
	nExp := moeCfg.NumExperts
	inter := moeCfg.IntermediateSize
	expDim := hSize
	if moeCfg.LatentSize > 0 {
		expDim = moeCfg.LatentSize
	}

	moe := &decoderMoELayer{
		experts: make([]decoderExpert, nExp),
	}

	rv, err := viewTensor(store, mixerPfx+"gate.weight", nExp, hSize)
	if err != nil {
		return nil, err
	}
	moe.routerWeight = contigMatrix(rv)
	if moe.correctionBias, err = readTensor(store, mixerPfx+"gate.e_score_correction_bias", nExp); err != nil {
		return nil, err
	}

	if moeCfg.LatentSize > 0 {
		fc1, err := viewTensor(store, mixerPfx+"fc1_latent_proj.weight", expDim, hSize)
		if err != nil {
			return nil, err
		}
		fc2, err := viewTensor(store, mixerPfx+"fc2_latent_proj.weight", hSize, expDim)
		if err != nil {
			return nil, err
		}
		moe.fc1LatentWeight = contigMatrix(fc1)
		moe.fc2LatentWeight = contigMatrix(fc2)
		moe.hasLatent = true
		if cfg.MLPBias {
			if moe.fc1LatentBias, err = readTensor(store, mixerPfx+"fc1_latent_proj.bias", expDim); err != nil {
				return nil, err
			}
			if moe.fc2LatentBias, err = readTensor(store, mixerPfx+"fc2_latent_proj.bias", hSize); err != nil {
				return nil, err
			}
		}
	}

	if store.Has(mixerPfx + "experts.up_proj") {
		if err := loadStackedNonGatedExperts(store, mixerPfx+"experts.", nExp, expDim, inter, moe.experts); err != nil {
			return nil, err
		}
	} else {
		for e := range nExp {
			ep := fmt.Sprintf("%sexperts.%d.", mixerPfx, e)
			uw, err := viewTensor(store, ep+"up_proj.weight", inter, expDim)
			if err != nil {
				return nil, err
			}
			dw, err := viewTensor(store, ep+"down_proj.weight", expDim, inter)
			if err != nil {
				return nil, err
			}
			moe.experts[e] = decoderExpert{
				upWeight:   contigMatrix(uw),
				downWeight: contigMatrix(dw),
			}
		}
	}

	sp := mixerPfx + "shared_experts."
	suw, err := viewTensor(store, sp+"up_proj.weight", moeCfg.SharedExpertIntermediate, hSize)
	if err != nil {
		return nil, err
	}
	sdw, err := viewTensor(store, sp+"down_proj.weight", hSize, moeCfg.SharedExpertIntermediate)
	if err != nil {
		return nil, err
	}
	moe.sharedUpWeight = contigMatrix(suw)
	moe.sharedDownWeight = contigMatrix(sdw)
	moe.hasSharedExpert = true
	if cfg.MLPBias {
		if moe.sharedUpBias, err = readTensor(store, sp+"up_proj.bias", moeCfg.SharedExpertIntermediate); err != nil {
			return nil, err
		}
		if moe.sharedDownBias, err = readTensor(store, sp+"down_proj.bias", hSize); err != nil {
			return nil, err
		}
	}
	return moe, nil
}

// loadStackedNonGatedExperts slices transformers 5.16+ 3D non-gated expert
// tensors up_proj [nExp, inter, expDim] and down_proj [nExp, expDim, inter]
// into zero-copy per-expert views.
func loadStackedNonGatedExperts(store *safetensors.Store, pfx string, nExp, expDim, inter int, dst []decoderExpert) error {
	uAll, err := viewTensor(store, pfx+"up_proj", nExp, inter, expDim)
	if err != nil {
		return err
	}
	dAll, err := viewTensor(store, pfx+"down_proj", nExp, expDim, inter)
	if err != nil {
		return err
	}
	for e := range nExp {
		uExp, err := uAll.SliceRows(e, e+1)
		if err != nil {
			return fmt.Errorf("slice expert %d up_proj: %w", e, err)
		}
		uExp.Shape = uExp.Shape[1:] // [inter, expDim]
		dExp, err := dAll.SliceRows(e, e+1)
		if err != nil {
			return fmt.Errorf("slice expert %d down_proj: %w", e, err)
		}
		dExp.Shape = dExp.Shape[1:] // [expDim, inter]
		dst[e] = decoderExpert{
			upWeight:   contigMatrix(uExp),
			downWeight: contigMatrix(dExp),
		}
	}
	return nil
}
