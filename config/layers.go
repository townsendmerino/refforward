// Per-layer resolution: which layers use RoPE, which use a sliding window, and
// each layer's rotary settings.

package config

import (
	"fmt"
)

// resolveLayers builds the per-layer head counts, KV head counts, head dims,
// intermediate sizes, sliding window, chunk size, NoPE, MoE mask, and RoPE
// settings, along with Ministral 3's query-scaling parameters.
func resolveLayers(raw *rawLlamaConfig, headDim, kvHeads, denseInter int, layerHeads []int, isMoE []bool) ([]LayerConfig, RoPE, float64, int, error) {
	if raw.SlidingWindow != nil && *raw.SlidingWindow < 0 {
		return nil, RoPE{}, 0, 0, fmt.Errorf("sliding_window must be non-negative, got %d", *raw.SlidingWindow)
	}
	if raw.SlidingWindow != nil && *raw.SlidingWindow == 0 && raw.ModelType != "laguna" {
		return nil, RoPE{}, 0, 0, fmt.Errorf("sliding_window must be positive, got %d", *raw.SlidingWindow)
	}

	useRoPE, err := resolveUseRoPE(raw)
	if err != nil {
		return nil, RoPE{}, 0, 0, err
	}
	layerTypes, windows, chunks, err := resolveLayerTypesAndWindows(raw, useRoPE)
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
	if raw.ModelType == "muse_glimmer" {
		if len(raw.LayerRoPETheta) > 0 {
			if len(raw.LayerRoPETheta) != raw.NumHiddenLayers {
				return nil, RoPE{}, 0, 0, fmt.Errorf("layer_rope_theta has %d entries, want num_hidden_layers=%d", len(raw.LayerRoPETheta), raw.NumHiddenLayers)
			}
			for i, th := range raw.LayerRoPETheta {
				useRoPE[i] = th != 0
			}
		} else {
			for i, lt := range layerTypes {
				useRoPE[i] = lt == "sliding_attention"
			}
		}
	}
	if raw.ModelType == "lfm2" || raw.ModelType == "bailing_hybrid" {
		// LFM2 and bailing_hybrid apply RoPE only on full_attention (GQA/MLA)
		// layers; conv and KDA layers do not use RoPE.
		for i, lt := range layerTypes {
			useRoPE[i] = lt == "full_attention"
		}
	}
	if isDeltaNetModelType(raw.ModelType) {
		// Gated DeltaNet hybrids apply RoPE only on full_attention layers.
		for i, lt := range layerTypes {
			useRoPE[i] = lt == "full_attention"
		}
	}
	if raw.ModelType == "exaone4" || raw.ModelType == "aion_instruct" {
		_, _, c12RoPE, err := resolveC12LayerTypes(raw)
		if err != nil {
			return nil, RoPE{}, 0, 0, err
		}
		copy(useRoPE, c12RoPE)
	}

	layers := make([]LayerConfig, raw.NumHiddenLayers)
	for i := range layers {
		layers[i] = LayerConfig{
			NumAttentionHeads: layerHeads[i],
			NumKeyValueHeads:  kvHeads,
			HeadDim:           headDim,
			IntermediateSize:  denseInter,
			SlidingWindow:     windows[i],
			ChunkSize:         chunks[i],
			UseRoPE:           useRoPE[i],
			IsMoE:             isMoE[i],
			IsShortConv:       layerTypes[i] == "conv",
			IsMamba2:          layerTypes[i] == "linear_attention" && (raw.ModelType == "granitemoehybrid" || raw.ModelType == "nemotron_h"),
			IsMLPOnly:         layerTypes[i] == "mlp",
			IsDeltaNet:        layerTypes[i] == "linear_attention" && isDeltaNetModelType(raw.ModelType),
			IsKDA:             layerTypes[i] == "kda",
		}
	}
	if raw.ModelType == "gpt2" || raw.ModelType == "gpt_bigcode" || raw.ModelType == "nemotron_h" || raw.ModelType == "olmicro" {
		// GPT-2 and GPTBigCode use learned absolute position embeddings (wpe);
		// Nemotron-H and Olmicro use NoPE attention (no rotary embeddings).
		for i := range layers {
			layers[i].UseRoPE = false
		}
		return layers, RoPE{}, 0, 0, nil
	}
	if raw.ModelType == "olmo_hybrid" {
		nope, err := olmoHybridNoPE(raw)
		if err != nil {
			return nil, RoPE{}, 0, 0, err
		}
		if nope {
			if raw.PartialRotaryFactor != nil && *raw.PartialRotaryFactor != 1.0 {
				return nil, RoPE{}, 0, 0, fmt.Errorf("partial_rotary_factor=%g is not implemented for %q", *raw.PartialRotaryFactor, raw.ModelType)
			}
			for i := range layers {
				layers[i].UseRoPE = false
			}
			return layers, RoPE{}, 0, 0, nil
		}
	}
	if raw.ModelType == "gemma4" {
		if err := resolveGemma4LayerGeometry(raw, headDim, kvHeads, layerTypes, layers); err != nil {
			return nil, RoPE{}, 0, 0, err
		}
	}

	if raw.ModelType == "lfm3" {
		// LFM3 keys rope_parameters by attention layer type and rotates a
		// zero-tail prefix of the head (lfm3.go).
		summary, err := resolveLFM3RoPE(raw, headDim, layerTypes, layers)
		if err != nil {
			return nil, RoPE{}, 0, 0, err
		}
		return layers, summary, 0, 0, nil
	}

	flatParams, byLayerParams, topTruncate, err := parseRopeParameters(raw.ModelType, raw.RopeParameters)
	if err != nil {
		return nil, RoPE{}, 0, 0, err
	}

	if raw.ModelType == "gemma3" || raw.ModelType == "gemma4" {
		summary, err := resolveGemmaPerLayerRoPE(raw, flatParams, byLayerParams, topTruncate, layerTypes, layers)
		if err != nil {
			return nil, RoPE{}, 0, 0, err
		}
		return layers, summary, 0, 0, nil
	}

	if raw.ModelType == "olmo3" || raw.ModelType == "spark2_5" || raw.ModelType == "laguna" || raw.ModelType == "aion_instruct" {
		// Olmo 3, Spark 2.5, Laguna, and Aion Instruct assign RoPE per layer type
		// (full_attention vs sliding_attention).
		ropeByType, err := resolvePerLayerRoPE(raw, flatParams, byLayerParams, topTruncate, headDim)
		if err != nil {
			return nil, RoPE{}, 0, 0, err
		}
		for i := range layers {
			layers[i].RoPE = ropeByType[layerTypes[i]]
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
	if raw.ModelType == "cohere" || raw.ModelType == "cohere2" || raw.ModelType == "llama4" || raw.ModelType == "deepseek_v2" ||
		raw.ModelType == "helium" || raw.ModelType == "ernie4_5" || raw.ModelType == "glm" || raw.ModelType == "glm4" {
		// Cohere, Cohere2, Llama 4, DeepSeek V2, Helium, ERNIE 4.5, GLM, and GLM-4 use interleaved/complex RoPE,
		// pairing adjacent elements (2i, 2i+1). Reuse MRoPEPairwise with zero
		// MRoPESection so applyRoPE rotates adjacent pairs using scalar position
		// stream 0.
		rope.MRoPELayout = MRoPEPairwise
	}
	for i := range layers {
		layers[i].RoPE = rope
	}
	return layers, rope, queryBeta, queryOrigPos, nil
}

// resolveUseRoPE returns whether each layer applies RoPE. SmolLM3 and Llama 4
// use no_rope_layers (1 = RoPE, 0 = NoPE, opposite of the field name); when
// omitted, every no_rope_layer_interval-th layer (default 4) is NoPE.
func resolveUseRoPE(raw *rawLlamaConfig) ([]bool, error) {
	n := raw.NumHiddenLayers
	if raw.ModelType != "smollm3" && raw.ModelType != "llama4" {
		if len(raw.NoRopeLayers) > 0 {
			return nil, fmt.Errorf("no_rope_layers is only implemented for smollm3 and llama4, not %q", raw.ModelType)
		}
		if raw.NoRopeLayerInterval != nil {
			return nil, fmt.Errorf("no_rope_layer_interval is only implemented for smollm3 and llama4, not %q", raw.ModelType)
		}
		use := make([]bool, n)
		for i := range use {
			use[i] = true
		}
		return use, nil
	}

	use := make([]bool, n)
	if len(raw.NoRopeLayers) > 0 {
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
// and returns the resolved layer type string, sliding window width (0 = none),
// and chunk size (0 = none) for every layer.
func resolveLayerTypesAndWindows(raw *rawLlamaConfig, useRoPE []bool) ([]string, []int, []int, error) {
	n := raw.NumHiddenLayers
	if len(raw.LayerTypes) > 0 {
		switch raw.ModelType {
		case "olmo3", "smollm3", "qwen3", "qwen3_asr", "spark2_5", "qwen2_5_vl", "cohere2",
			"qwen2_moe", "flint", "llama4", "laguna",
			"gemma2", "gemma3", "gemma4", "lfm2", "granitemoehybrid", "nemotron_h", "qwen3_next", "qwen3_5", "qwen3_5_moe", "sensenova_loop", "olmo_hybrid",
			"exaone4", "aion_instruct", "dots1", "lfm3", "olmicro", "muse_glimmer":
		default:
			return nil, nil, nil, fmt.Errorf("layer_types is not implemented for %q", raw.ModelType)
		}
		if len(raw.LayerTypes) != n {
			return nil, nil, nil, fmt.Errorf("layer_types length (%d) != num_hidden_layers (%d)", len(raw.LayerTypes), n)
		}
		for i, lt := range raw.LayerTypes {
			if lt == "chunked_attention" && raw.ModelType == "llama4" {
				continue
			}
			if raw.ModelType == "lfm2" {
				if lt == "conv" || lt == "full_attention" {
					continue
				}
				return nil, nil, nil, fmt.Errorf("layer_types[%d] = %q is not implemented for lfm2", i, lt)
			}
			if raw.ModelType == "lfm3" {
				if isLFM3LayerType(lt) {
					continue
				}
				return nil, nil, nil, fmt.Errorf("layer_types[%d] = %q is not implemented for lfm3", i, lt)
			}
			if raw.ModelType == "granitemoehybrid" {
				if lt == "mamba" || lt == "linear_attention" || lt == "attention" || lt == "full_attention" {
					continue
				}
				return nil, nil, nil, fmt.Errorf("layer_types[%d] = %q is not implemented for granitemoehybrid", i, lt)
			}
			if raw.ModelType == "nemotron_h" {
				if lt == "mamba" || lt == "linear_attention" || lt == "attention" || lt == "full_attention" || lt == "mlp" || lt == "moe" {
					continue
				}
				return nil, nil, nil, fmt.Errorf("layer_types[%d] = %q is not implemented for nemotron_h", i, lt)
			}
			if isDeltaNetModelType(raw.ModelType) {
				if lt == "linear_attention" || lt == "full_attention" {
					continue
				}
				return nil, nil, nil, fmt.Errorf("layer_types[%d] = %q is not implemented for %s", i, lt, raw.ModelType)
			}
			if lt != "full_attention" && lt != "sliding_attention" {
				return nil, nil, nil, fmt.Errorf("layer_types[%d] = %q is not implemented", i, lt)
			}
		}
	}

	if isMoEModelType(raw.ModelType) {
		return resolveMoELayerTypesAndWindows(raw, useRoPE)
	}

	layerTypes := make([]string, n)
	windows := make([]int, n)
	chunks := make([]int, n)

	switch raw.ModelType {
	case "exaone4", "aion_instruct":
		lt, win, _, err := resolveC12LayerTypes(raw)
		if err != nil {
			return nil, nil, nil, err
		}
		copy(layerTypes, lt)
		copy(windows, win)

	case "mistral", "ministral3", "phi3", "starcoder2":
		// One window for every layer when sliding_window is set (Starcoder2Model
		// builds a single sliding-window causal mask for the whole stack).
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

	case "olmo3", "muse_glimmer":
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
					return nil, nil, nil, fmt.Errorf("olmo3 layer %d is sliding_attention but sliding_window is not set", i)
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
					return nil, nil, nil, fmt.Errorf("smollm3 layer %d is sliding_attention but use_sliding_window/sliding_window is not enabled", i)
				}
				windows[i] = *raw.SlidingWindow
			}
		}

	case "qwen3", "qwen3_asr", "qwen2_5_vl":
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
					return nil, nil, nil, fmt.Errorf("%s layer %d is sliding_attention but use_sliding_window/sliding_window is not enabled", raw.ModelType, i)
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
					return nil, nil, nil, fmt.Errorf("spark2_5 layer %d is sliding_attention but sliding_window is not set", i)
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
			pattern, err := raw.SlidingWindowPattern.intOr("sliding_window_pattern", 4)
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

	case "gemma2":
		if len(raw.LayerTypes) > 0 {
			copy(layerTypes, raw.LayerTypes)
		} else {
			// Gemma2Config alternates sliding_attention (even layers) and full_attention (odd layers).
			for i := range n {
				if (i+1)%2 != 0 {
					layerTypes[i] = "sliding_attention"
				} else {
					layerTypes[i] = "full_attention"
				}
			}
		}
		sw := optInt(raw.SlidingWindow, 4096)
		for i, lt := range layerTypes {
			if lt == "sliding_attention" {
				if sw <= 0 {
					return nil, nil, nil, fmt.Errorf("gemma2 layer %d is sliding_attention but sliding_window=%d", i, sw)
				}
				windows[i] = sw
			}
		}

	case "gemma3":
		if len(raw.LayerTypes) > 0 {
			copy(layerTypes, raw.LayerTypes)
		} else {
			legacy := 6
			if raw.SlidingWindowPatternLegacy != nil {
				legacy = *raw.SlidingWindowPatternLegacy
			}
			pattern, err := raw.SlidingWindowPattern.intOr("sliding_window_pattern", legacy)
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
		}
		sw := optInt(raw.SlidingWindow, 4096)
		for i, lt := range layerTypes {
			if lt == "sliding_attention" {
				if sw <= 0 {
					return nil, nil, nil, fmt.Errorf("gemma3 layer %d is sliding_attention but sliding_window=%d", i, sw)
				}
				windows[i] = sw
			}
		}

	case "gemma4":
		if len(raw.LayerTypes) > 0 {
			copy(layerTypes, raw.LayerTypes)
		} else {
			for i := range n {
				if (i+1)%6 != 0 {
					layerTypes[i] = "sliding_attention"
				} else {
					layerTypes[i] = "full_attention"
				}
			}
		}
		if n > 0 && layerTypes[n-1] != "full_attention" {
			// Gemma4TextConfig.__post_init__ forces the final layer to full_attention.
			layerTypes[n-1] = "full_attention"
		}
		sw := optInt(raw.SlidingWindow, 512)
		for i, lt := range layerTypes {
			if lt == "sliding_attention" {
				if sw <= 0 {
					return nil, nil, nil, fmt.Errorf("gemma4 layer %d is sliding_attention but sliding_window=%d", i, sw)
				}
				windows[i] = sw
			}
		}

	case "lfm2":
		lt, err := resolveLFM2LayerTypes(raw)
		if err != nil {
			return nil, nil, nil, err
		}
		copy(layerTypes, lt)

	case "lfm3":
		lt, win, err := resolveLFM3LayerTypes(raw)
		if err != nil {
			return nil, nil, nil, err
		}
		copy(layerTypes, lt)
		copy(windows, win)

	case "qwen3_5", "sensenova_loop":
		lt, err := resolveDeltaNetLayerTypes(raw)
		if err != nil {
			return nil, nil, nil, err
		}
		copy(layerTypes, lt)

	case "olmo_hybrid":
		lt, err := resolveOlmoHybridLayerTypes(raw)
		if err != nil {
			return nil, nil, nil, err
		}
		copy(layerTypes, lt)

	case "olmicro":
		lt, err := resolveOlmicroLayerTypes(raw)
		if err != nil {
			return nil, nil, nil, err
		}
		copy(layerTypes, lt)

	case "qwen2":
		// Qwen2 configs carry sliding_window even when it is off; HF applies it only when
		// use_sliding_window is true (default false).
		if raw.SlidingWindow != nil && *raw.SlidingWindow > 0 && raw.UseSlidingWindow != nil && *raw.UseSlidingWindow {
			return nil, nil, nil, fmt.Errorf("sliding_window=%d is not implemented for qwen2", *raw.SlidingWindow)
		}
		for i := range n {
			layerTypes[i] = "full_attention"
		}

	default:
		if raw.SlidingWindow != nil && *raw.SlidingWindow > 0 {
			return nil, nil, nil, fmt.Errorf("sliding_window=%d is not implemented for %s", *raw.SlidingWindow, raw.ModelType)
		}
		for i := range n {
			layerTypes[i] = "full_attention"
		}
	}

	return layerTypes, windows, chunks, nil
}
