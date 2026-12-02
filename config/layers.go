// Per-layer resolution: which layers use RoPE, which use a sliding window, and
// each layer's rotary settings.

package config

import (
	"fmt"
)

// resolveLayers builds the per-layer sliding window, NoPE, and RoPE settings,
// along with Ministral 3's query-scaling parameters.
func resolveLayers(raw *rawLlamaConfig, headDim int) ([]LayerConfig, RoPE, float64, int, error) {
	if raw.SlidingWindow != nil && *raw.SlidingWindow <= 0 {
		return nil, RoPE{}, 0, 0, fmt.Errorf("sliding_window must be positive, got %d", *raw.SlidingWindow)
	}

	useRoPE, err := resolveUseRoPE(raw)
	if err != nil {
		return nil, RoPE{}, 0, 0, err
	}
	layerTypes, windows, err := resolveLayerTypesAndWindows(raw, useRoPE)
	if err != nil {
		return nil, RoPE{}, 0, 0, err
	}
	if raw.ModelType == "cohere2" {
		// Cohere2Attention applies RoPE only when self.sliding_window is not None
		// (i.e. on sliding_attention layers); global full_attention layers are NoPE.
		for i, lt := range layerTypes {
			useRoPE[i] = lt == "sliding_attention"
		}
	}

	layers := make([]LayerConfig, raw.NumHiddenLayers)
	if raw.ModelType == "gpt2" {
		// GPT-2 uses learned absolute position embeddings (wpe), not RoPE.
		for i := range layers {
			layers[i] = LayerConfig{
				SlidingWindow: windows[i],
				UseRoPE:       false,
			}
		}
		return layers, RoPE{}, 0, 0, nil
	}

	flatParams, byLayerParams, topTruncate, err := parseRopeParameters(raw.ModelType, raw.RopeParameters)
	if err != nil {
		return nil, RoPE{}, 0, 0, err
	}

	if raw.ModelType == "olmo3" || raw.ModelType == "spark2_5" {
		// Olmo 3 and Spark 2.5 assign RoPE per layer type (full_attention vs
		// sliding_attention). On Olmo 3, legacy top-level rope_scaling applies
		// to full_attention only; on Spark 2.5, rope_parameters specifies
		// per-layer-type theta and partial_rotary_factor.
		ropeByType, err := resolvePerLayerRoPE(raw, flatParams, byLayerParams, topTruncate, headDim)
		if err != nil {
			return nil, RoPE{}, 0, 0, err
		}
		for i := range layers {
			layers[i] = LayerConfig{
				SlidingWindow: windows[i],
				UseRoPE:       useRoPE[i],
				RoPE:          ropeByType[layerTypes[i]],
			}
		}
		summary := ropeByType["full_attention"]
		if summary.Type == "" {
			summary = ropeByType["sliding_attention"]
		}
		return layers, summary, 0, 0, nil
	}

	rope, queryBeta, queryOrigPos, err := resolveUniformRoPE(raw, flatParams, headDim)
	if err != nil {
		return nil, RoPE{}, 0, 0, err
	}
	if raw.ModelType == "cohere" || raw.ModelType == "cohere2" {
		// Cohere and Cohere2 use GPT-J interleaved RoPE, pairing adjacent
		// elements (2i, 2i+1). Reuse MRoPEPairwise with zero MRoPESection so
		// applyRoPE rotates adjacent pairs using scalar position stream 0.
		rope.MRoPELayout = MRoPEPairwise
	}
	for i := range layers {
		layers[i] = LayerConfig{
			SlidingWindow: windows[i],
			UseRoPE:       useRoPE[i],
			RoPE:          rope,
		}
	}
	return layers, rope, queryBeta, queryOrigPos, nil
}

// resolveUseRoPE returns whether each layer applies RoPE. Only smollm3 supports
// per-layer NoPE: in HF's SmolLM3Config, no_rope_layers[i] == 1 means RoPE is
// applied and 0 means NoPE (opposite of the field name). When no_rope_layers is
// omitted on smollm3, every no_rope_layer_interval-th layer (default 4) is NoPE.
func resolveUseRoPE(raw *rawLlamaConfig) ([]bool, error) {
	n := raw.NumHiddenLayers
	if raw.ModelType != "smollm3" {
		if len(raw.NoRopeLayers) > 0 {
			return nil, fmt.Errorf("no_rope_layers is only implemented for smollm3, not %q", raw.ModelType)
		}
		if raw.NoRopeLayerInterval != nil {
			return nil, fmt.Errorf("no_rope_layer_interval is only implemented for smollm3, not %q", raw.ModelType)
		}
		use := make([]bool, n)
		for i := range use {
			use[i] = true
		}
		return use, nil
	}

	use := make([]bool, n)
	if raw.NoRopeLayers != nil {
		if len(raw.NoRopeLayers) != n {
			return nil, fmt.Errorf("no_rope_layers length (%d) != num_hidden_layers (%d)", len(raw.NoRopeLayers), n)
		}
		for i, v := range raw.NoRopeLayers {
			if v != 0 && v != 1 {
				return nil, fmt.Errorf("no_rope_layers[%d] must be 0 or 1, got %d", i, v)
			}
			use[i] = v == 1
		}
		return use, nil
	}

	interval := 4
	if raw.NoRopeLayerInterval != nil {
		interval = *raw.NoRopeLayerInterval
	}
	if interval <= 0 {
		return nil, fmt.Errorf("no_rope_layer_interval must be positive, got %d", interval)
	}
	for i := range n {
		use[i] = (i+1)%interval != 0
	}
	return use, nil
}

// resolveLayerTypesAndWindows validates layer_types and sliding_window per family
// and returns the resolved layer type string and sliding window width (0 = full)
// for every layer.
func resolveLayerTypesAndWindows(raw *rawLlamaConfig, useRoPE []bool) ([]string, []int, error) {
	n := raw.NumHiddenLayers
	if len(raw.LayerTypes) > 0 {
		switch raw.ModelType {
		case "olmo3", "smollm3", "qwen3", "spark2_5", "qwen2_5_vl", "cohere2":
		default:
			return nil, nil, fmt.Errorf("layer_types is not implemented for %q", raw.ModelType)
		}
		if len(raw.LayerTypes) != n {
			return nil, nil, fmt.Errorf("layer_types length (%d) != num_hidden_layers (%d)", len(raw.LayerTypes), n)
		}
		for i, lt := range raw.LayerTypes {
			if lt != "full_attention" && lt != "sliding_attention" {
				return nil, nil, fmt.Errorf("layer_types[%d] = %q is not implemented", i, lt)
			}
		}
	}

	layerTypes := make([]string, n)
	windows := make([]int, n)

	switch raw.ModelType {
	case "mistral", "ministral3":
		sw := 0
		if raw.SlidingWindow != nil {
			sw = *raw.SlidingWindow
		}
		for i := range n {
			if sw > 0 {
				layerTypes[i] = "sliding_attention"
				windows[i] = sw
			} else {
				layerTypes[i] = "full_attention"
			}
		}

	case "olmo3":
		if len(raw.LayerTypes) > 0 {
			copy(layerTypes, raw.LayerTypes)
		} else {
			// Olmo3Config defaults to 3 sliding layers followed by 1 full layer.
			for i := range n {
				if (i+1)%4 != 0 {
					layerTypes[i] = "sliding_attention"
				} else {
					layerTypes[i] = "full_attention"
				}
			}
		}
		sw := 0
		if raw.SlidingWindow != nil {
			sw = *raw.SlidingWindow
		}
		for i, lt := range layerTypes {
			if lt == "sliding_attention" {
				if sw <= 0 {
					return nil, nil, fmt.Errorf("olmo3 layer %d is sliding_attention but sliding_window is not set", i)
				}
				windows[i] = sw
			}
		}

	case "smollm3":
		useSW := raw.UseSlidingWindow != nil && *raw.UseSlidingWindow
		if len(raw.LayerTypes) > 0 {
			copy(layerTypes, raw.LayerTypes)
		} else {
			// SmolLM3Config assigns sliding_attention to NoPE layers when use_sliding_window is set.
			for i := range n {
				if useSW && raw.SlidingWindow != nil && !useRoPE[i] {
					layerTypes[i] = "sliding_attention"
				} else {
					layerTypes[i] = "full_attention"
				}
			}
		}
		for i, lt := range layerTypes {
			if lt == "sliding_attention" {
				if !useSW || raw.SlidingWindow == nil {
					return nil, nil, fmt.Errorf("smollm3 layer %d is sliding_attention but use_sliding_window/sliding_window is not enabled", i)
				}
				windows[i] = *raw.SlidingWindow
			}
		}

	case "qwen3", "qwen2_5_vl":
		useSW := raw.UseSlidingWindow != nil && *raw.UseSlidingWindow
		if len(raw.LayerTypes) > 0 {
			copy(layerTypes, raw.LayerTypes)
		} else {
			maxWL := 28
			if raw.ModelType == "qwen2_5_vl" {
				maxWL = 80
			}
			if raw.MaxWindowLayers != nil {
				maxWL = *raw.MaxWindowLayers
			}
			for i := range n {
				if useSW && raw.SlidingWindow != nil && i >= maxWL {
					layerTypes[i] = "sliding_attention"
				} else {
					layerTypes[i] = "full_attention"
				}
			}
		}
		for i, lt := range layerTypes {
			if lt == "sliding_attention" {
				if !useSW || raw.SlidingWindow == nil {
					return nil, nil, fmt.Errorf("%s layer %d is sliding_attention but use_sliding_window/sliding_window is not enabled", raw.ModelType, i)
				}
				windows[i] = *raw.SlidingWindow
			}
		}

	case "spark2_5":
		if len(raw.LayerTypes) > 0 {
			copy(layerTypes, raw.LayerTypes)
		} else {
			for i := range n {
				layerTypes[i] = "full_attention"
			}
		}
		sw := 0
		if raw.SlidingWindow != nil {
			sw = *raw.SlidingWindow
		}
		for i, lt := range layerTypes {
			if lt == "sliding_attention" {
				if sw <= 0 {
					return nil, nil, fmt.Errorf("spark2_5 layer %d is sliding_attention but sliding_window is not set", i)
				}
				windows[i] = sw
			}
		}

	case "cohere2":
		if len(raw.LayerTypes) > 0 {
			copy(layerTypes, raw.LayerTypes)
		} else {
			// Cohere2Config defaults sliding_window_pattern to 4:
			// (i+1)%pattern != 0 -> sliding_attention, else full_attention.
			pattern := 4
			if raw.SlidingWindowPattern != nil {
				pattern = *raw.SlidingWindowPattern
			}
			if pattern <= 0 {
				return nil, nil, fmt.Errorf("sliding_window_pattern must be positive, got %d", pattern)
			}
			for i := range n {
				if (i+1)%pattern != 0 {
					layerTypes[i] = "sliding_attention"
				} else {
					layerTypes[i] = "full_attention"
				}
			}
		}
		// Cohere2Config defaults sliding_window to 4096.
		sw := 4096
		if raw.SlidingWindow != nil {
			sw = *raw.SlidingWindow
		}
		for i, lt := range layerTypes {
			if lt == "sliding_attention" {
				windows[i] = sw
			}
		}

	case "qwen2":
		// Qwen2 configs carry sliding_window even when it is off; HF applies it only when
		// use_sliding_window is true (default false).
		if raw.SlidingWindow != nil && *raw.SlidingWindow > 0 && raw.UseSlidingWindow != nil && *raw.UseSlidingWindow {
			return nil, nil, fmt.Errorf("sliding_window=%d is not implemented for qwen2", *raw.SlidingWindow)
		}
		for i := range n {
			layerTypes[i] = "full_attention"
		}

	default:
		if raw.SlidingWindow != nil && *raw.SlidingWindow > 0 {
			return nil, nil, fmt.Errorf("sliding_window=%d is not implemented for %s", *raw.SlidingWindow, raw.ModelType)
		}
		for i := range n {
			layerTypes[i] = "full_attention"
		}
	}

	return layerTypes, windows, nil
}
