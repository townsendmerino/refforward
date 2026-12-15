// Per-layer attention, gating, head-count, and temperature-tuning resolution
// for C3 sparse MoE decoders (Mixtral, Qwen2-MoE, Qwen3-MoE, GLM-4-MoE, Flint,
// Llama 4, and Laguna).

package config

import (
	"bytes"
	"encoding/json"
	"fmt"
	"math"
)

// resolveLagunaGating parses Laguna's gating field (bool or string: "per-head"
// / "per-element", default true) and optional gating_types list.
func resolveLagunaGating(raw *rawLlamaConfig) (AttnGateAct, error) {
	if len(raw.GatingTypes) > 0 {
		if len(raw.GatingTypes) != raw.NumHiddenLayers {
			return AttnGateNone, fmt.Errorf("gating_types length (%d) != num_hidden_layers (%d)", len(raw.GatingTypes), raw.NumHiddenLayers)
		}
		for i, gt := range raw.GatingTypes {
			switch gt {
			case "per_head", "per-head", "per_element", "per-element":
			default:
				return AttnGateNone, fmt.Errorf("gating_types[%d] = %q is not implemented", i, gt)
			}
		}
	}

	if !hasJSONValue(raw.Gating) {
		return AttnGateSoftplus, nil
	}
	trimmed := bytes.TrimSpace(raw.Gating)
	var b bool
	if err := json.Unmarshal(trimmed, &b); err == nil {
		if !b {
			return AttnGateNone, nil
		}
		return AttnGateSoftplus, nil
	}
	var s string
	if err := json.Unmarshal(trimmed, &s); err == nil {
		switch s {
		case "per-head", "per_head", "per-element", "per_element":
			return AttnGateSoftplus, nil
		case "none", "":
			return AttnGateNone, nil
		default:
			return AttnGateNone, fmt.Errorf("gating=%q is not implemented for laguna", s)
		}
	}
	return AttnGateNone, fmt.Errorf("parse laguna gating: unexpected JSON %s", string(trimmed))
}

// resolveLlama4TempTuning resolves Llama 4's NoPE query temperature tuning
// parameters (attn_temperature_tuning, floor_scale, attn_scale).
func resolveLlama4TempTuning(raw *rawLlamaConfig) (enabled bool, floorScale int, attnScale float64, err error) {
	if raw.ModelType != "llama4" {
		return false, 0, 0, nil
	}
	enabled = true
	if raw.AttnTemperatureTuning != nil {
		enabled = *raw.AttnTemperatureTuning
	}
	if !enabled {
		return false, 0, 0, nil
	}
	floorScale = optInt(raw.FloorScale, 8192)
	if floorScale <= 0 {
		return false, 0, 0, fmt.Errorf("floor_scale must be positive, got %d", floorScale)
	}
	attnScale = 0.1
	if raw.AttnScale != nil {
		attnScale = *raw.AttnScale
	}
	if math.IsNaN(attnScale) || math.IsInf(attnScale, 0) || attnScale < 0 {
		return false, 0, 0, fmt.Errorf("attn_scale must be finite and non-negative, got %g", attnScale)
	}
	return true, floorScale, attnScale, nil
}

// resolveLayerHeads returns the per-layer query head count, supporting Laguna's
// num_attention_heads_per_layer override while enforcing GQA divisibility.
func resolveLayerHeads(raw *rawLlamaConfig, kvHeads int) ([]int, error) {
	n := raw.NumHiddenLayers
	heads := make([]int, n)
	if len(raw.NumAttentionHeadsPerLayer) == 0 {
		for i := range n {
			heads[i] = raw.NumAttentionHeads
		}
		return heads, nil
	}
	if len(raw.NumAttentionHeadsPerLayer) != n {
		return nil, fmt.Errorf("num_attention_heads_per_layer length (%d) != num_hidden_layers (%d)", len(raw.NumAttentionHeadsPerLayer), n)
	}
	for i, h := range raw.NumAttentionHeadsPerLayer {
		if h <= 0 || h%kvHeads != 0 {
			return nil, fmt.Errorf("num_attention_heads_per_layer[%d] (%d) must be a positive multiple of num_key_value_heads (%d)", i, h, kvHeads)
		}
		heads[i] = h
	}
	return heads, nil
}

// resolveMoELayerTypesAndWindows resolves per-layer attention types, sliding
// window widths, chunk sizes (Llama 4), and Flint's NoPE mask for C3 families.
func resolveMoELayerTypesAndWindows(raw *rawLlamaConfig, useRoPE []bool) (layerTypes []string, windows, chunks []int, err error) {
	n := raw.NumHiddenLayers
	layerTypes = make([]string, n)
	windows = make([]int, n)
	chunks = make([]int, n)

	switch raw.ModelType {
	case "mixtral":
		sw := optInt(raw.SlidingWindow, 0)
		for i := range n {
			if sw > 0 {
				layerTypes[i] = "sliding_attention"
				windows[i] = sw
			} else {
				layerTypes[i] = "full_attention"
			}
		}

	case "qwen3_moe", "qwen3_vl_moe":
		useSW := raw.UseSlidingWindow != nil && *raw.UseSlidingWindow
		sw := optInt(raw.SlidingWindow, 0)
		for i := range n {
			if useSW && sw > 0 {
				layerTypes[i] = "sliding_attention"
				windows[i] = sw
			} else {
				layerTypes[i] = "full_attention"
			}
		}

	case "qwen2_moe":
		useSW := raw.UseSlidingWindow != nil && *raw.UseSlidingWindow
		if len(raw.LayerTypes) > 0 {
			copy(layerTypes, raw.LayerTypes)
		} else {
			maxWL := optInt(raw.MaxWindowLayers, 28)
			for i := range n {
				if useSW && raw.SlidingWindow != nil && *raw.SlidingWindow > 0 && (i+1)%2 != 0 && i < maxWL {
					layerTypes[i] = "sliding_attention"
				} else {
					layerTypes[i] = "full_attention"
				}
			}
		}
		for i, lt := range layerTypes {
			if lt == "sliding_attention" {
				if !useSW || raw.SlidingWindow == nil || *raw.SlidingWindow <= 0 {
					return nil, nil, nil, fmt.Errorf("qwen2_moe layer %d is sliding_attention but use_sliding_window/sliding_window is not enabled", i)
				}
				windows[i] = *raw.SlidingWindow
			}
		}

	case "granitemoe", "olmoe", "dots1", "hunyuan_v1_moe":
		lt, win, err := resolveC13LayerTypes(raw)
		if err != nil {
			return nil, nil, nil, err
		}
		copy(layerTypes, lt)
		copy(windows, win)

	case "glm4_moe", "minicpm5_moe", "deepseek_v2", "deepseek_v3", "kimi_k2":
		if raw.SlidingWindow != nil && *raw.SlidingWindow > 0 {
			return nil, nil, nil, fmt.Errorf("sliding_window=%d is not implemented for %s", *raw.SlidingWindow, raw.ModelType)
		}
		for i := range n {
			layerTypes[i] = "full_attention"
		}

	case "bailing_hybrid":
		if raw.SlidingWindow != nil && *raw.SlidingWindow > 0 {
			return nil, nil, nil, fmt.Errorf("sliding_window=%d is not implemented for bailing_hybrid", *raw.SlidingWindow)
		}
		group := optInt(raw.LayerGroupSize, 4)
		tailStart := (n / group) * group
		for i := range n {
			if (i+1)%group == 0 || i >= tailStart {
				layerTypes[i] = "full_attention"
			} else {
				layerTypes[i] = "kda"
			}
		}

	case "flint":
		if len(raw.LayerTypes) > 0 {
			copy(layerTypes, raw.LayerTypes)
		} else {
			for i := range n {
				if i < 2 || i%4 == 1 || i == n-1 {
					layerTypes[i] = "full_attention"
				} else {
					layerTypes[i] = "sliding_attention"
				}
			}
		}
		sw := optInt(raw.SlidingWindow, 513)
		for i, lt := range layerTypes {
			if lt == "sliding_attention" {
				if raw.UseSlidingWindow != nil && !*raw.UseSlidingWindow {
					return nil, nil, nil, fmt.Errorf("flint layer %d is sliding_attention but use_sliding_window=false", i)
				}
				if sw <= 0 {
					return nil, nil, nil, fmt.Errorf("flint layer %d is sliding_attention but sliding_window=%d", i, sw)
				}
				windows[i] = sw
			}
			// FlintAttention applies RoPE only on sliding_attention layers;
			// full_attention layers are NoPE.
			useRoPE[i] = lt == "sliding_attention"
		}
		if len(raw.NoRopeLayerIndices) > 0 {
			noRope := make([]bool, n)
			for _, idx := range raw.NoRopeLayerIndices {
				if idx < 0 || idx >= n {
					return nil, nil, nil, fmt.Errorf("no_rope_layer_indices contains out-of-range layer %d (num_hidden_layers=%d)", idx, n)
				}
				noRope[idx] = true
			}
			for i := range n {
				if noRope[i] == useRoPE[i] {
					return nil, nil, nil, fmt.Errorf("flint layer %d: no_rope_layer_indices disagrees with layer_types[%d]=%q", i, i, layerTypes[i])
				}
			}
		}

	case "llama4":
		if raw.SlidingWindow != nil && *raw.SlidingWindow > 0 {
			return nil, nil, nil, fmt.Errorf("sliding_window=%d is not implemented for llama4", *raw.SlidingWindow)
		}
		if len(raw.LayerTypes) > 0 {
			copy(layerTypes, raw.LayerTypes)
		} else {
			for i := range n {
				if useRoPE[i] {
					layerTypes[i] = "chunked_attention"
				} else {
					layerTypes[i] = "full_attention"
				}
			}
		}
		chunkSize := optInt(raw.AttentionChunkSize, 8192)
		for i, lt := range layerTypes {
			if lt == "chunked_attention" {
				if chunkSize <= 0 {
					return nil, nil, nil, fmt.Errorf("llama4 layer %d is chunked_attention but attention_chunk_size=%d", i, chunkSize)
				}
				chunks[i] = chunkSize
			}
		}

	case "qwen3_next", "qwen3_5_moe":
		lt, err := resolveDeltaNetLayerTypes(raw)
		if err != nil {
			return nil, nil, nil, err
		}
		copy(layerTypes, lt)

	case "laguna":
		if len(raw.LayerTypes) > 0 {
			copy(layerTypes, raw.LayerTypes)
		} else {
			for i := range n {
				layerTypes[i] = "full_attention"
			}
		}
		sw := optInt(raw.SlidingWindow, 512)
		for i, lt := range layerTypes {
			if lt == "sliding_attention" {
				if sw <= 0 {
					return nil, nil, nil, fmt.Errorf("laguna layer %d is sliding_attention but sliding_window=%d", i, sw)
				}
				windows[i] = sw
			}
		}

	case "granitemoehybrid":
		lt, err := resolveGraniteMoeHybridLayerTypes(raw)
		if err != nil {
			return nil, nil, nil, err
		}
		copy(layerTypes, lt)
		wantRoPE := raw.PositionEmbeddingType != nil && *raw.PositionEmbeddingType == "rope"
		for i, t := range layerTypes {
			useRoPE[i] = wantRoPE && t == "full_attention"
		}

	case "nemotron_h":
		lt, err := resolveNemotronHBlockTypes(raw)
		if err != nil {
			return nil, nil, nil, err
		}
		copy(layerTypes, lt)
		for i := range useRoPE {
			useRoPE[i] = false
		}
	}

	return layerTypes, windows, chunks, nil
}
