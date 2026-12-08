// Config resolution and validation for C8 LFM2 / LFM2.5 short-convolution +
// attention hybrid decoders (model_type "lfm2").

package config

import (
	"fmt"
	"math"
)

// ShortConvConfig holds the resolved short-convolution hyperparameters for
// LFM2 hybrid decoders (zero value for attention-only decoders).
type ShortConvConfig struct {
	KernelSize int  // depthwise causal conv1d width (conv_L_cache, >= 1)
	Bias       bool // conv_bias on conv.in_proj, conv.conv, and conv.out_proj
}

// resolveLFM2Fields validates LFM2-specific fields and normalizes LFM2 legacy
// aliases (block_ff_dim -> intermediate_size, tie_embedding ->
// tie_word_embeddings). Non-LFM2 families reject any LFM2-only option by name.
func resolveLFM2Fields(raw *rawLlamaConfig) (ShortConvConfig, error) {
	if raw.ModelType == "lfm3" {
		// LFM3 shares norm_eps, conv_bias, conv_L_cache and tie_embedding;
		// normalizeLFM3Raw has already refused LFM2's other keys.
		return resolveLFM3ShortConv(raw)
	}
	if raw.ModelType != "lfm2" {
		return ShortConvConfig{}, rejectLFM2OnlyFields(raw)
	}

	if raw.BlockFFDim != nil {
		if raw.IntermediateSize != 0 && raw.IntermediateSize != *raw.BlockFFDim {
			return ShortConvConfig{}, fmt.Errorf("conflicting block_ff_dim (%d) and intermediate_size (%d)", *raw.BlockFFDim, raw.IntermediateSize)
		}
		raw.IntermediateSize = *raw.BlockFFDim
	}
	if raw.TieEmbedding != nil {
		if raw.TieWordEmbeddings != nil && *raw.TieWordEmbeddings != *raw.TieEmbedding {
			return ShortConvConfig{}, fmt.Errorf("conflicting tie_embedding (%v) and tie_word_embeddings (%v)", *raw.TieEmbedding, *raw.TieWordEmbeddings)
		}
		raw.TieWordEmbeddings = raw.TieEmbedding
	}

	kernelSize := optInt(raw.ConvLCache, 3)
	if kernelSize <= 0 {
		return ShortConvConfig{}, fmt.Errorf("conv_L_cache must be positive, got %d", kernelSize)
	}
	convBias := raw.ConvBias != nil && *raw.ConvBias

	if raw.BlockMultipleOf != nil && *raw.BlockMultipleOf <= 0 {
		return ShortConvConfig{}, fmt.Errorf("block_multiple_of must be positive, got %d", *raw.BlockMultipleOf)
	}
	if raw.BlockFFNDimMultiplier.Set && raw.BlockFFNDimMultiplier.Val != nil {
		m := *raw.BlockFFNDimMultiplier.Val
		if math.IsNaN(m) || math.IsInf(m, 0) || m <= 0 {
			return ShortConvConfig{}, fmt.Errorf("block_ffn_dim_multiplier must be a positive finite number, got %g", m)
		}
	}

	return ShortConvConfig{
		KernelSize: kernelSize,
		Bias:       convBias,
	}, nil
}

// resolveLFM2IntermediateSize computes Lfm2MLP's effective intermediate width
// from intermediate_size and the block_auto_adjust_ff_dim /
// block_ffn_dim_multiplier / block_multiple_of fields, matching HF's
// Lfm2MLP.__init__:
//   - when block_auto_adjust_ff_dim is false: intermediate_size verbatim.
//   - when true (HF default): int(2 * intermediate_size / 3), then (unless
//     block_ffn_dim_multiplier is explicitly null) multiply by
//     block_ffn_dim_multiplier (default 1.0) and round up to a multiple of
//     block_multiple_of (default 256).
func resolveLFM2IntermediateSize(raw *rawLlamaConfig) (int, error) {
	autoAdjust := true
	if raw.BlockAutoAdjustFFDim != nil {
		autoAdjust = *raw.BlockAutoAdjustFFDim
	}
	inter := raw.IntermediateSize
	if !autoAdjust {
		return inter, nil
	}
	inter = int(float64(2*inter) / 3.0)
	hasMult := !raw.BlockFFNDimMultiplier.Set || raw.BlockFFNDimMultiplier.Val != nil
	if hasMult {
		mult := 1.0
		if raw.BlockFFNDimMultiplier.Val != nil {
			mult = *raw.BlockFFNDimMultiplier.Val
		}
		inter = int(mult * float64(inter))
		multOf := optInt(raw.BlockMultipleOf, 256)
		inter = multOf * ((inter + multOf - 1) / multOf)
	}
	if inter <= 0 {
		return 0, fmt.Errorf("auto-adjusted intermediate_size must be positive, got %d", inter)
	}
	return inter, nil
}

// resolveLFM2LayerTypes resolves per-layer operator types ("conv" or
// "full_attention") from layer_types or the older full_attn_idxs field,
// matching HF's Lfm2Config.__post_init__:
//   - if layer_types is present, use it (and check agreement if full_attn_idxs
//     is also non-null);
//   - else if full_attn_idxs is non-null (including an empty array []), mark
//     listed indices as "full_attention" and the rest as "conv";
//   - else default every layer to "full_attention".
func resolveLFM2LayerTypes(raw *rawLlamaConfig) ([]string, error) {
	n := raw.NumHiddenLayers
	if raw.SlidingWindow != nil && *raw.SlidingWindow > 0 {
		return nil, fmt.Errorf("sliding_window=%d is not implemented for lfm2", *raw.SlidingWindow)
	}

	if raw.FullAttnIdxs != nil {
		for _, idx := range raw.FullAttnIdxs {
			if idx < 0 || idx >= n {
				return nil, fmt.Errorf("full_attn_idxs contains out-of-range layer %d (num_hidden_layers=%d)", idx, n)
			}
		}
	}

	layerTypes := make([]string, n)
	if raw.LayerTypes != nil {
		if len(raw.LayerTypes) != n {
			return nil, fmt.Errorf("layer_types length (%d) != num_hidden_layers (%d)", len(raw.LayerTypes), n)
		}
		copy(layerTypes, raw.LayerTypes)
		if raw.FullAttnIdxs != nil {
			isAttn := make([]bool, n)
			for _, idx := range raw.FullAttnIdxs {
				isAttn[idx] = true
			}
			for i, lt := range layerTypes {
				if (lt == "full_attention") != isAttn[i] {
					return nil, fmt.Errorf("conflicting layer_types[%d]=%q and full_attn_idxs=%v", i, lt, raw.FullAttnIdxs)
				}
			}
		}
		return layerTypes, nil
	}

	if raw.FullAttnIdxs != nil {
		for i := range n {
			layerTypes[i] = "conv"
		}
		for _, idx := range raw.FullAttnIdxs {
			layerTypes[idx] = "full_attention"
		}
		return layerTypes, nil
	}

	for i := range n {
		layerTypes[i] = "full_attention"
	}
	return layerTypes, nil
}

func rejectLFM2OnlyFields(raw *rawLlamaConfig) error {
	switch {
	case raw.NormEps != nil:
		return fmt.Errorf("norm_eps is only implemented for lfm2 and lfm3, not %q", raw.ModelType)
	case raw.ConvBias != nil:
		return fmt.Errorf("conv_bias is only implemented for lfm2 and lfm3, not %q", raw.ModelType)
	case raw.ConvLCache != nil:
		return fmt.Errorf("conv_L_cache is only implemented for lfm2 and lfm3, not %q", raw.ModelType)
	case raw.BlockMultipleOf != nil:
		return fmt.Errorf("block_multiple_of is only implemented for lfm2, not %q", raw.ModelType)
	case raw.BlockFFNDimMultiplier.Set:
		return fmt.Errorf("block_ffn_dim_multiplier is only implemented for lfm2, not %q", raw.ModelType)
	case raw.BlockAutoAdjustFFDim != nil:
		return fmt.Errorf("block_auto_adjust_ff_dim is only implemented for lfm2, not %q", raw.ModelType)
	case raw.FullAttnIdxs != nil:
		return fmt.Errorf("full_attn_idxs is only implemented for lfm2, not %q", raw.ModelType)
	case raw.BlockFFDim != nil:
		return fmt.Errorf("block_ff_dim is only implemented for lfm2, not %q", raw.ModelType)
	case raw.TieEmbedding != nil:
		return fmt.Errorf("tie_embedding is only implemented for lfm2 and lfm3, not %q", raw.ModelType)
	default:
		return nil
	}
}
