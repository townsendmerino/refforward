// C12: dense causal decoders whose blocks are built from mechanisms the earlier
// clusters already have (GQA, RoPE in half-split or pairwise form, RMSNorm or
// LayerNorm, gated or non-gated MLP), under family-specific config keys and
// tensor names: arcee, seed_oss, ernie4_5, helium, glm, glm4, stablelm, olmo,
// olmo2, exaone4, hunyuan_v1_dense, starcoder2, gpt_bigcode, qwen (Qwen 1), and
// aion_instruct.
//
// This file maps each family's own config keys onto the common raw fields that
// Parse resolves and rejects, by name, the options the forward does not
// implement. Class defaults quoted here are the Hugging Face config classes'.

package config

import (
	"bytes"
	"encoding/json"
	"fmt"
)

// c12Fields carries what normalizeC12Raw resolves that has no common raw field.
type c12Fields struct {
	// mlpBias reports biases on the non-gated MLP's two projections (StarCoder2 use_bias).
	mlpBias bool
	// ntkSeqLen is Qwen 1's seq_length when use_dynamic_ntk or use_logn_attn is
	// on: past it the reference switches to an NTK-scaled RoPE base and log-n
	// query scaling, which are not implemented. 0 when both are off.
	ntkSeqLen int
}

// topLevelKey reports whether data, a JSON object, has key and whether its
// value is null. Hugging Face gives some keys a non-null class default, so an
// absent key and an explicit null resolve differently (EXAONE 4 and Aion
// sliding_window).
func topLevelKey(data []byte, key string) (present, null bool) {
	var obj map[string]json.RawMessage
	if err := json.Unmarshal(data, &obj); err != nil {
		return false, false
	}
	v, ok := obj[key]
	if !ok {
		return false, false
	}
	return true, bytes.Equal(bytes.TrimSpace(v), []byte("null"))
}

// normalizeC12Raw resolves the C12 families' alias keys onto raw's common
// fields and rejects their unimplemented options. It is a no-op for every other
// family, and runs before the per-cluster validators so that a key it has
// consumed is not then rejected as belonging to another family.
func normalizeC12Raw(data []byte, raw *rawLlamaConfig) (c12Fields, error) {
	var out c12Fields
	switch raw.ModelType {
	case "ernie4_5":
		// Ernie4_5Config.use_bias puts a bias on every Linear layer of the block.
		if raw.UseBias != nil && *raw.UseBias {
			return out, fmt.Errorf("use_bias=true is not implemented for ernie4_5")
		}
		raw.UseBias = nil

	case "stablelm":
		if raw.QKLayerNorm != nil && *raw.QKLayerNorm {
			return out, fmt.Errorf("qk_layernorm=true is not implemented for stablelm")
		}
		if raw.UseParallelResidual != nil && *raw.UseParallelResidual {
			return out, fmt.Errorf("use_parallel_residual=true is not implemented for stablelm")
		}
		// StableLmAttention derives head_dim from hidden_size and ignores config.head_dim.
		if raw.HeadDim != 0 && raw.NumAttentionHeads > 0 && raw.HeadDim != raw.HiddenSize/raw.NumAttentionHeads {
			return out, fmt.Errorf("custom head_dim (%d) is not implemented for stablelm", raw.HeadDim)
		}
		qkvBias := raw.UseQKVBias != nil && *raw.UseQKVBias
		if raw.AttentionBias != nil && *raw.AttentionBias != qkvBias {
			return out, fmt.Errorf("conflicting attention_bias (%v) and use_qkv_bias (%v) for stablelm", *raw.AttentionBias, qkvBias)
		}
		raw.AttentionBias = &qkvBias

	case "olmo":
		if raw.ClipQKV.Val != nil {
			return out, fmt.Errorf("clip_qkv=%g is not implemented for olmo", *raw.ClipQKV.Val)
		}

	case "starcoder2":
		// Starcoder2Config.use_bias (default true) covers Q/K/V/O and both MLP projections.
		useBias := raw.UseBias == nil || *raw.UseBias
		if raw.AttentionBias != nil && *raw.AttentionBias != useBias {
			return out, fmt.Errorf("conflicting attention_bias (%v) and use_bias (%v) for starcoder2", *raw.AttentionBias, useBias)
		}
		raw.AttentionBias = &useBias
		raw.UseBias = nil
		out.mlpBias = useBias

	case "gpt_bigcode":
		// multi_query (default true) shares one key/value head across all query
		// heads. With it off, c_attn interleaves Q, K and V per head instead.
		if raw.MultiQuery != nil && !*raw.MultiQuery {
			return out, fmt.Errorf("multi_query=false is not implemented for gpt_bigcode")
		}
		kv := 1
		if raw.NumKeyValueHeads.Val != nil && *raw.NumKeyValueHeads.Val != kv {
			return out, fmt.Errorf("num_key_value_heads (%d) conflicts with multi_query=true for gpt_bigcode", *raw.NumKeyValueHeads.Val)
		}
		raw.NumKeyValueHeads = optNullableInt{Set: true, Val: &kv}

	case "qwen":
		if err := normalizeQwen1Raw(raw, &out); err != nil {
			return out, err
		}

	case "exaone4", "aion_instruct":
		// sliding_window has a non-null class default: an absent key takes it, an
		// explicit null means no sliding layers at all.
		def := 4096
		if raw.ModelType == "aion_instruct" {
			def = 2048
		}
		if present, _ := topLevelKey(data, "sliding_window"); !present {
			raw.SlidingWindow = &def
		}
	}

	if raw.ModelType != "starcoder2" && raw.NormEpsilon != nil {
		return out, fmt.Errorf("norm_epsilon is only implemented for starcoder2, not %q", raw.ModelType)
	}
	if raw.ModelType != "stablelm" {
		switch {
		case raw.UseQKVBias != nil:
			return out, fmt.Errorf("use_qkv_bias is only implemented for stablelm, not %q", raw.ModelType)
		case raw.QKLayerNorm != nil:
			return out, fmt.Errorf("qk_layernorm is only implemented for stablelm, not %q", raw.ModelType)
		case raw.UseParallelResidual != nil:
			return out, fmt.Errorf("use_parallel_residual is only implemented for stablelm, not %q", raw.ModelType)
		}
	}
	if raw.ModelType != "gpt_bigcode" && raw.MultiQuery != nil {
		return out, fmt.Errorf("multi_query is only implemented for gpt_bigcode, not %q", raw.ModelType)
	}
	if raw.ModelType != "qwen" {
		switch {
		case raw.KVChannels != nil && raw.ModelType != "nanbeige":
			return out, fmt.Errorf("kv_channels is only implemented for qwen, not %q", raw.ModelType)
		case raw.RotaryEmbBase != nil:
			return out, fmt.Errorf("rotary_emb_base is only implemented for qwen, not %q", raw.ModelType)
		case raw.RotaryPct != nil:
			return out, fmt.Errorf("rotary_pct is only implemented for qwen, not %q", raw.ModelType)
		case raw.NoBias != nil:
			return out, fmt.Errorf("no_bias is only implemented for qwen, not %q", raw.ModelType)
		case raw.UseDynamicNTK != nil:
			return out, fmt.Errorf("use_dynamic_ntk is only implemented for qwen, not %q", raw.ModelType)
		case raw.UseLognAttn != nil:
			return out, fmt.Errorf("use_logn_attn is only implemented for qwen, not %q", raw.ModelType)
		}
	}
	return out, nil
}

// normalizeQwen1Raw maps QWenConfig's keys (the remote-code Qwen 1 family) onto
// the common fields.
//
//	kv_channels         -> head_dim
//	layer_norm_epsilon  -> rms_norm_eps (ln_1, ln_2 and ln_f are RMSNorm)
//	rotary_emb_base     -> rope_theta
//	rotary_pct          -> partial_rotary_factor
//	intermediate_size/2 -> the SwiGLU width: w1 and w2 are each [intermediate_size/2, hidden]
func normalizeQwen1Raw(raw *rawLlamaConfig, out *c12Fields) error {
	if raw.NoBias != nil && !*raw.NoBias {
		return fmt.Errorf("no_bias=false is not implemented for qwen")
	}
	if raw.ScaleAttnWeights != nil && !*raw.ScaleAttnWeights {
		return fmt.Errorf("scale_attn_weights=false is not implemented for qwen")
	}
	raw.ScaleAttnWeights = nil

	if raw.RMSNormEps != nil {
		return fmt.Errorf("rms_norm_eps is not used by qwen (use layer_norm_epsilon)")
	}
	raw.RMSNormEps, raw.LayerNormEpsilon = raw.LayerNormEpsilon, nil

	if raw.KVChannels != nil {
		if raw.HeadDim != 0 && raw.HeadDim != *raw.KVChannels {
			return fmt.Errorf("conflicting kv_channels (%d) and head_dim (%d)", *raw.KVChannels, raw.HeadDim)
		}
		raw.HeadDim = *raw.KVChannels
	}
	if raw.RotaryEmbBase != nil {
		if raw.RopeTheta != nil && *raw.RopeTheta != *raw.RotaryEmbBase {
			return fmt.Errorf("conflicting rotary_emb_base (%g) and rope_theta (%g)", *raw.RotaryEmbBase, *raw.RopeTheta)
		}
		raw.RopeTheta = raw.RotaryEmbBase
	}
	if raw.RotaryPct != nil {
		if raw.PartialRotaryFactor != nil && *raw.PartialRotaryFactor != *raw.RotaryPct {
			return fmt.Errorf("conflicting rotary_pct (%g) and partial_rotary_factor (%g)", *raw.RotaryPct, *raw.PartialRotaryFactor)
		}
		raw.PartialRotaryFactor = raw.RotaryPct
	}

	if raw.IntermediateSize <= 0 || raw.IntermediateSize%2 != 0 {
		return fmt.Errorf("intermediate_size must be a positive even integer for qwen, got %d", raw.IntermediateSize)
	}
	raw.IntermediateSize /= 2

	// QWenConfig has no default for seq_length and the modeling code reads it
	// unconditionally. use_dynamic_ntk and use_logn_attn both default to true;
	// with both off, seq_length changes nothing.
	if raw.SeqLength == nil {
		return fmt.Errorf("qwen needs seq_length")
	}
	if *raw.SeqLength <= 0 {
		return fmt.Errorf("seq_length must be positive for qwen, got %d", *raw.SeqLength)
	}
	dynamicNTK := raw.UseDynamicNTK == nil || *raw.UseDynamicNTK
	lognAttn := raw.UseLognAttn == nil || *raw.UseLognAttn
	if dynamicNTK || lognAttn {
		out.ntkSeqLen = *raw.SeqLength
	}
	return nil
}

// resolveC12LayerTypes returns the per-layer attention types and windows for
// EXAONE 4 and Aion Instruct, and whether RoPE is applied on each layer.
//
// EXAONE 4 (Exaone4Config.__post_init__, Exaone4Attention.forward): when
// layer_types is omitted, layer i is sliding unless (i+1) is a multiple of
// sliding_window_pattern; with a sliding window configured, only sliding layers
// are rotated and full-attention layers carry no positional signal. A null
// sliding_window rotates every layer and needs layer_types spelled out.
//
// Aion Instruct: layer_types defaults to all full attention, and every layer is
// rotated with its own layer type's RoPE parameters.
func resolveC12LayerTypes(raw *rawLlamaConfig) (layerTypes []string, windows []int, useRoPE []bool, err error) {
	n := raw.NumHiddenLayers
	layerTypes = make([]string, n)
	windows = make([]int, n)
	useRoPE = make([]bool, n)
	sw := 0
	if raw.SlidingWindow != nil {
		sw = *raw.SlidingWindow
	}

	switch {
	case len(raw.LayerTypes) > 0:
		copy(layerTypes, raw.LayerTypes)
	case raw.ModelType == "exaone4" && sw > 0:
		pattern, err := raw.SlidingWindowPattern.intOr("sliding_window_pattern without layer_types", 4)
		if err != nil {
			return nil, nil, nil, err
		}
		if pattern <= 0 {
			return nil, nil, nil, fmt.Errorf("sliding_window_pattern must be positive, got %d", pattern)
		}
		for i := range n {
			if (i+1)%pattern != 0 {
				layerTypes[i] = "sliding_attention"
			} else {
				layerTypes[i] = "full_attention"
			}
		}
	case raw.ModelType == "exaone4":
		// Exaone4Config itself fails here (it takes i modulo a pattern it has just set to 0).
		return nil, nil, nil, fmt.Errorf("exaone4 with a null sliding_window needs explicit layer_types")
	default:
		for i := range n {
			layerTypes[i] = "full_attention"
		}
	}

	for i, lt := range layerTypes {
		if lt == "sliding_attention" {
			if sw <= 0 {
				return nil, nil, nil, fmt.Errorf("%s layer %d is sliding_attention but sliding_window is null", raw.ModelType, i)
			}
			windows[i] = sw
		}
		useRoPE[i] = raw.ModelType != "exaone4" || sw == 0 || lt == "sliding_attention"
	}
	return layerTypes, windows, useRoPE, nil
}
