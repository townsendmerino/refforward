// Package config parses Hugging Face config.json files for architectures
// supported by refforward.
package config

import (
	"bytes"
	"cmp"
	"encoding/json"
	"fmt"
	"math"
	"os"
)

// NormPlacement describes where each decoder layer's RMSNorm sits relative to
// the attention and MLP sublayers.
type NormPlacement int

const (
	// NormPre normalizes the input to attention and MLP (Llama and most decoders).
	NormPre NormPlacement = iota
	// NormPostOnly feeds the raw residual stream into attention and MLP and
	// normalizes each sublayer's output before adding it back (Olmo 3).
	NormPostOnly
)

// QKNormKind describes whether and how RMSNorm is applied to projected queries
// and keys before RoPE.
type QKNormKind int

const (
	// QKNormNone disables QK-RMSNorm.
	QKNormNone QKNormKind = iota
	// QKNormPerHead normalizes each head independently with a [head_dim] weight (Qwen3).
	QKNormPerHead
	// QKNormWhole normalizes the entire projected Q/K vector across all heads with
	// a [num_heads*head_dim] / [num_kv_heads*head_dim] weight (Olmo 3).
	QKNormWhole
)

// RoPE holds the resolved rotary position embedding settings for a layer.
type RoPE struct {
	Type  string // "default", "dynamic", or "yarn"
	Theta float64

	// YaRN parameters (populated when Type == "yarn").
	Factor          float64
	OrigMaxPos      int
	BetaFast        float64
	BetaSlow        float64
	AttentionFactor float64 // > 0 overrides the mscale/factor formula
	MScale          float64 // 0 when unset
	MScaleAllDim    float64 // 0 when unset
	Truncate        bool    // floor/ceil YaRN correction bounds (HF default true)
}

// LayerConfig holds the per-layer attention and RoPE settings resolved from config.json.
type LayerConfig struct {
	// SlidingWindow restricts attention at position pos to max(0, pos-SlidingWindow+1)..pos.
	// Zero means full causal attention (0..pos).
	SlidingWindow int
	// UseRoPE reports whether RoPE is applied on this layer (false on SmolLM3 NoPE layers).
	UseRoPE bool
	// RoPE is the rotary configuration used when UseRoPE is true.
	RoPE RoPE
}

// Llama holds the resolved hyperparameters for a Llama-family dense GQA causal
// decoder (llama, qwen2, qwen3, mistral, phi3, internlm2, internlm3, dense
// granite, smollm3, ministral3, or olmo3).
type Llama struct {
	ModelType             string
	VocabSize             int
	HiddenSize            int
	NumHiddenLayers       int
	NumAttentionHeads     int
	NumKeyValueHeads      int
	HeadDim               int
	IntermediateSize      int
	MaxPositionEmbeddings int
	RMSNormEps            float64
	RopeTheta             float64
	RopeType              string
	TieWordEmbeddings     bool
	AttentionBias         bool

	// The forward applies all four scalars unconditionally. Every family but granite
	// gets the identity values (1.0, and the standard 1/sqrt(HeadDim) attention
	// scale), and multiplying or dividing by exactly 1.0 does not change a float64,
	// so the other families need no special case.
	EmbeddingMultiplier float64 // scales token embeddings before the first layer
	AttentionScale      float64 // multiplies q·k before the softmax
	ResidualMultiplier  float64 // scales each attention and MLP output before its residual add
	LogitsScaling       float64 // divides the final logits

	NormPlacement    NormPlacement
	QKNorm           QKNormKind
	AttnQueryBeta    float64 // Ministral 3 llama_4_scaling_beta (0 when unused)
	AttnQueryOrigPos int     // Ministral 3 original_max_position_embeddings for query scale
	Layers           []LayerConfig
}

// rawLlamaConfig mirrors config.json. Pointer fields distinguish "absent" from a zero
// value where the HF default differs from Go's zero.
type rawLlamaConfig struct {
	ModelType             string          `json:"model_type"`
	VocabSize             int             `json:"vocab_size"`
	HiddenSize            int             `json:"hidden_size"`
	NumHiddenLayers       int             `json:"num_hidden_layers"`
	NumAttentionHeads     int             `json:"num_attention_heads"`
	NumKeyValueHeads      int             `json:"num_key_value_heads"`
	HeadDim               int             `json:"head_dim"`
	IntermediateSize      int             `json:"intermediate_size"`
	MaxPositionEmbeddings int             `json:"max_position_embeddings"`
	RMSNormEps            *float64        `json:"rms_norm_eps"`
	RopeTheta             *float64        `json:"rope_theta"`
	RopeScaling           *rawRopeCfg     `json:"rope_scaling"`
	RopeParameters        json.RawMessage `json:"rope_parameters"`
	PartialRotaryFactor   *float64        `json:"partial_rotary_factor"`
	TieWordEmbeddings     *bool           `json:"tie_word_embeddings"`
	AttentionBias         *bool           `json:"attention_bias"`
	Bias                  *bool           `json:"bias"`
	MLPBias               bool            `json:"mlp_bias"`
	HiddenAct             string          `json:"hidden_act"`
	SlidingWindow         *int            `json:"sliding_window"`
	UseSlidingWindow      *bool           `json:"use_sliding_window"`
	MaxWindowLayers       *int            `json:"max_window_layers"`
	LayerTypes            []string        `json:"layer_types"`
	NoRopeLayers          []int           `json:"no_rope_layers"`
	NoRopeLayerInterval   *int            `json:"no_rope_layer_interval"`
	EmbeddingMultiplier   *float64        `json:"embedding_multiplier"`
	AttentionMultiplier   *float64        `json:"attention_multiplier"`
	ResidualMultiplier    *float64        `json:"residual_multiplier"`
	LogitsScaling         *float64        `json:"logits_scaling"`
}

// rawRopeCfg is a single rope_scaling / rope_parameters object.
type rawRopeCfg struct {
	RopeType                      string    `json:"rope_type"`
	Type                          string    `json:"type"`
	RopeTheta                     *float64  `json:"rope_theta"`
	PartialRotaryFactor           *float64  `json:"partial_rotary_factor"`
	Factor                        *float64  `json:"factor"`
	OriginalMaxPositionEmbeddings *int      `json:"original_max_position_embeddings"`
	BetaFast                      *float64  `json:"beta_fast"`
	BetaSlow                      *float64  `json:"beta_slow"`
	AttentionFactor               *float64  `json:"attention_factor"`
	MScale                        *float64  `json:"mscale"`
	MScaleAllDim                  *float64  `json:"mscale_all_dim"`
	Truncate                      *bool     `json:"truncate"`
	Llama4ScalingBeta             *float64  `json:"llama_4_scaling_beta"`
	ShortFactor                   []float64 `json:"short_factor"`
	LongFactor                    []float64 `json:"long_factor"`
}

// LoadFile reads and parses a Hugging Face config.json from disk.
func LoadFile(path string) (Llama, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return Llama{}, fmt.Errorf("read config %s: %w", path, err)
	}
	cfg, err := Parse(data)
	if err != nil {
		return Llama{}, fmt.Errorf("%s: %w", path, err)
	}
	return cfg, nil
}

// Parse decodes and validates a Hugging Face config.json for supported decoder families.
func Parse(data []byte) (Llama, error) {
	var raw rawLlamaConfig
	if err := json.Unmarshal(data, &raw); err != nil {
		return Llama{}, fmt.Errorf("parse config JSON: %w", err)
	}

	switch raw.ModelType {
	case "llama", "qwen2", "qwen3", "mistral", "phi3", "internlm2", "internlm3", "granite", "smollm3", "ministral3", "olmo3":
	default:
		return Llama{}, fmt.Errorf("unsupported model_type %q (supported: llama, qwen2, qwen3, mistral, phi3, internlm2, internlm3, granite, smollm3, ministral3, olmo3)", raw.ModelType)
	}

	if raw.HiddenAct != "" && raw.HiddenAct != "silu" {
		return Llama{}, fmt.Errorf("unsupported hidden_act %q (only silu is implemented)", raw.HiddenAct)
	}
	if raw.MLPBias {
		return Llama{}, fmt.Errorf("mlp_bias=true is not implemented")
	}
	if raw.Bias != nil && *raw.Bias {
		return Llama{}, fmt.Errorf("bias=true is not implemented")
	}

	if raw.VocabSize <= 0 {
		return Llama{}, fmt.Errorf("vocab_size must be positive, got %d", raw.VocabSize)
	}
	if raw.HiddenSize <= 0 {
		return Llama{}, fmt.Errorf("hidden_size must be positive, got %d", raw.HiddenSize)
	}
	if raw.NumHiddenLayers <= 0 {
		return Llama{}, fmt.Errorf("num_hidden_layers must be positive, got %d", raw.NumHiddenLayers)
	}
	if raw.NumAttentionHeads <= 0 {
		return Llama{}, fmt.Errorf("num_attention_heads must be positive, got %d", raw.NumAttentionHeads)
	}
	if raw.IntermediateSize <= 0 {
		return Llama{}, fmt.Errorf("intermediate_size must be positive, got %d", raw.IntermediateSize)
	}

	kvHeads := raw.NumKeyValueHeads
	if kvHeads == 0 {
		kvHeads = raw.NumAttentionHeads
	}
	if kvHeads < 0 || raw.NumAttentionHeads%kvHeads != 0 {
		return Llama{}, fmt.Errorf("num_attention_heads (%d) must be a positive multiple of num_key_value_heads (%d)", raw.NumAttentionHeads, kvHeads)
	}

	headDim := raw.HeadDim
	if headDim == 0 {
		if raw.HiddenSize%raw.NumAttentionHeads != 0 {
			return Llama{}, fmt.Errorf("hidden_size (%d) not divisible by num_attention_heads (%d) and head_dim omitted", raw.HiddenSize, raw.NumAttentionHeads)
		}
		headDim = raw.HiddenSize / raw.NumAttentionHeads
	}
	if headDim <= 0 || headDim%2 != 0 {
		return Llama{}, fmt.Errorf("head_dim must be a positive even integer, got %d", headDim)
	}

	eps := defaultRMSNormEps(raw.ModelType)
	if raw.RMSNormEps != nil {
		eps = *raw.RMSNormEps
	}
	if math.IsNaN(eps) || math.IsInf(eps, 0) || eps <= 0 {
		return Llama{}, fmt.Errorf("rms_norm_eps must be positive, got %g", eps)
	}

	// Hugging Face defaults: qwen2 carries QKV bias unless disabled; the other
	// families default to false. Fused-QKV families (phi3, internlm2) and HF's
	// bias-free mistral/ministral3 do not implement attention_bias.
	attnBias := raw.ModelType == "qwen2"
	if raw.AttentionBias != nil {
		attnBias = *raw.AttentionBias
	}
	if attnBias && (raw.ModelType == "phi3" || raw.ModelType == "internlm2" || raw.ModelType == "mistral" || raw.ModelType == "ministral3") {
		return Llama{}, fmt.Errorf("attention_bias=true is not implemented for %s", raw.ModelType)
	}

	// SmolLM3Config defaults tie_word_embeddings to true; every other supported
	// family's HF config class defaults it to false.
	tieEmbed := raw.ModelType == "smollm3"
	if raw.TieWordEmbeddings != nil {
		tieEmbed = *raw.TieWordEmbeddings
	}

	embMul, attnScale, residMul, logitsScale, err := resolveGraniteScalars(&raw)
	if err != nil {
		return Llama{}, err
	}
	if attnScale == 0 {
		attnScale = 1.0 / math.Sqrt(float64(headDim))
	}

	layers, summaryRoPE, queryBeta, queryOrigPos, err := resolveLayers(&raw)
	if err != nil {
		return Llama{}, err
	}

	normPlacement := NormPre
	if raw.ModelType == "olmo3" {
		normPlacement = NormPostOnly
	}
	qkNorm := QKNormNone
	switch raw.ModelType {
	case "qwen3":
		qkNorm = QKNormPerHead
	case "olmo3":
		qkNorm = QKNormWhole
	}

	return Llama{
		ModelType:             raw.ModelType,
		VocabSize:             raw.VocabSize,
		HiddenSize:            raw.HiddenSize,
		NumHiddenLayers:       raw.NumHiddenLayers,
		NumAttentionHeads:     raw.NumAttentionHeads,
		NumKeyValueHeads:      kvHeads,
		HeadDim:               headDim,
		IntermediateSize:      raw.IntermediateSize,
		MaxPositionEmbeddings: raw.MaxPositionEmbeddings,
		RMSNormEps:            eps,
		RopeTheta:             summaryRoPE.Theta,
		RopeType:              summaryRoPE.Type,
		TieWordEmbeddings:     tieEmbed,
		AttentionBias:         attnBias,
		EmbeddingMultiplier:   embMul,
		AttentionScale:        attnScale,
		ResidualMultiplier:    residMul,
		LogitsScaling:         logitsScale,
		NormPlacement:         normPlacement,
		QKNorm:                qkNorm,
		AttnQueryBeta:         queryBeta,
		AttnQueryOrigPos:      queryOrigPos,
		Layers:                layers,
	}, nil
}

func defaultRMSNormEps(modelType string) float64 {
	switch modelType {
	case "ministral3", "olmo3":
		return 1e-5
	default:
		return 1e-6
	}
}

func defaultRopeTheta(modelType string) float64 {
	switch modelType {
	case "smollm3":
		return 2000000.0
	case "olmo3":
		return 500000.0
	case "ministral3":
		return 1000000.0
	default:
		return 10000.0
	}
}

// resolveGraniteScalars returns granite's four multipliers, defaulting each to 1.0 as
// HF's GraniteConfig does (so granite's default attention scale is 1.0, not
// 1/sqrt(head_dim)). For other families it returns attnScale 0, which Parse replaces
// with the standard scale, and rejects any multiplier the config sets.
func resolveGraniteScalars(raw *rawLlamaConfig) (embMul, attnScale, residMul, logitsScale float64, err error) {
	if raw.ModelType != "granite" {
		if raw.EmbeddingMultiplier != nil {
			return 0, 0, 0, 0, fmt.Errorf("embedding_multiplier is only implemented for granite, not %q", raw.ModelType)
		}
		if raw.AttentionMultiplier != nil {
			return 0, 0, 0, 0, fmt.Errorf("attention_multiplier is only implemented for granite, not %q", raw.ModelType)
		}
		if raw.ResidualMultiplier != nil {
			return 0, 0, 0, 0, fmt.Errorf("residual_multiplier is only implemented for granite, not %q", raw.ModelType)
		}
		if raw.LogitsScaling != nil {
			return 0, 0, 0, 0, fmt.Errorf("logits_scaling is only implemented for granite, not %q", raw.ModelType)
		}
		return 1.0, 0, 1.0, 1.0, nil
	}

	embMul = 1.0
	if raw.EmbeddingMultiplier != nil {
		embMul = *raw.EmbeddingMultiplier
	}
	attnScale = 1.0
	if raw.AttentionMultiplier != nil {
		attnScale = *raw.AttentionMultiplier
	}
	residMul = 1.0
	if raw.ResidualMultiplier != nil {
		residMul = *raw.ResidualMultiplier
	}
	logitsScale = 1.0
	if raw.LogitsScaling != nil {
		logitsScale = *raw.LogitsScaling
	}

	for _, sc := range []struct {
		name string
		val  float64
	}{
		{"embedding_multiplier", embMul},
		{"attention_multiplier", attnScale},
		{"residual_multiplier", residMul},
		{"logits_scaling", logitsScale},
	} {
		if math.IsNaN(sc.val) || math.IsInf(sc.val, 0) || sc.val <= 0 {
			return 0, 0, 0, 0, fmt.Errorf("%s must be a positive finite number, got %g", sc.name, sc.val)
		}
	}
	return embMul, attnScale, residMul, logitsScale, nil
}

// resolveLayers builds the per-layer sliding window, NoPE, and RoPE settings,
// along with Ministral 3's query-scaling parameters.
func resolveLayers(raw *rawLlamaConfig) ([]LayerConfig, RoPE, float64, int, error) {
	if raw.PartialRotaryFactor != nil && *raw.PartialRotaryFactor != 1.0 {
		return nil, RoPE{}, 0, 0, fmt.Errorf("partial_rotary_factor=%g is not implemented", *raw.PartialRotaryFactor)
	}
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

	flatParams, byLayerParams, topTruncate, err := parseRopeParameters(raw.ModelType, raw.RopeParameters)
	if err != nil {
		return nil, RoPE{}, 0, 0, err
	}

	layers := make([]LayerConfig, raw.NumHiddenLayers)
	if raw.ModelType == "olmo3" {
		// Olmo 3 assigns RoPE per layer type: transformers 5.x stores nested
		// rope_parameters.{full_attention, sliding_attention}, while older configs
		// put YaRN in top-level rope_scaling (which HF applies to full_attention only,
		// keeping sliding_attention on default RoPE).
		ropeByType, err := resolveOlmo3RoPE(raw, flatParams, byLayerParams, topTruncate)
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

	rope, queryBeta, queryOrigPos, err := resolveUniformRoPE(raw, flatParams)
	if err != nil {
		return nil, RoPE{}, 0, 0, err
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
		case "olmo3", "smollm3", "qwen3":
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

	case "qwen3":
		useSW := raw.UseSlidingWindow != nil && *raw.UseSlidingWindow
		if len(raw.LayerTypes) > 0 {
			copy(layerTypes, raw.LayerTypes)
		} else {
			maxWL := 28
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
					return nil, nil, fmt.Errorf("qwen3 layer %d is sliding_attention but use_sliding_window/sliding_window is not enabled", i)
				}
				windows[i] = *raw.SlidingWindow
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

// parseRopeParameters decodes rope_parameters, which is either a single flat
// rope object (most families) or a map keyed by layer type (olmo3).
func parseRopeParameters(modelType string, rawJSON json.RawMessage) (flat *rawRopeCfg, byLayer map[string]*rawRopeCfg, topTruncate *bool, err error) {
	trimmed := bytes.TrimSpace(rawJSON)
	if len(trimmed) == 0 || bytes.Equal(trimmed, []byte("null")) {
		return nil, nil, nil, nil
	}

	var entries map[string]json.RawMessage
	if err := json.Unmarshal(trimmed, &entries); err != nil {
		return nil, nil, nil, fmt.Errorf("parse rope_parameters: %w", err)
	}

	nested := false
	for k, v := range entries {
		tv := bytes.TrimSpace(v)
		if (len(tv) > 0 && tv[0] == '{') || k == "full_attention" || k == "sliding_attention" {
			nested = true
			break
		}
	}
	if !nested {
		var rc rawRopeCfg
		if err := json.Unmarshal(trimmed, &rc); err != nil {
			return nil, nil, nil, fmt.Errorf("parse rope_parameters: %w", err)
		}
		return &rc, nil, nil, nil
	}

	if modelType != "olmo3" {
		return nil, nil, nil, fmt.Errorf("per-layer-type rope_parameters is not implemented for %q", modelType)
	}

	byLayer = make(map[string]*rawRopeCfg, len(entries))
	for k, v := range entries {
		tv := bytes.TrimSpace(v)
		switch k {
		case "full_attention", "sliding_attention":
			if bytes.Equal(tv, []byte("null")) {
				continue
			}
			var rc rawRopeCfg
			if err := json.Unmarshal(tv, &rc); err != nil {
				return nil, nil, nil, fmt.Errorf("parse rope_parameters.%s: %w", k, err)
			}
			byLayer[k] = &rc
		case "truncate":
			var b bool
			if err := json.Unmarshal(tv, &b); err != nil {
				return nil, nil, nil, fmt.Errorf("parse rope_parameters.truncate: %w", err)
			}
			topTruncate = &b
		default:
			return nil, nil, nil, fmt.Errorf("rope_parameters key %q is not implemented", k)
		}
	}
	return nil, byLayer, topTruncate, nil
}

// resolveOlmo3RoPE resolves Olmo 3's separate RoPE configurations for
// full_attention and sliding_attention layers.
func resolveOlmo3RoPE(raw *rawLlamaConfig, flat *rawRopeCfg, byLayer map[string]*rawRopeCfg, topTruncate *bool) (map[string]RoPE, error) {
	if (flat != nil || byLayer != nil) && raw.RopeScaling != nil {
		return nil, fmt.Errorf("olmo3 config sets both rope_parameters and rope_scaling")
	}
	fullRaw := byLayer["full_attention"]
	slidingRaw := byLayer["sliding_attention"]
	if fullRaw == nil {
		if raw.RopeScaling != nil {
			fullRaw = raw.RopeScaling
		} else if flat != nil {
			fullRaw = flat
		}
	}

	fullRoPE, _, _, err := buildRoPE(raw.ModelType, "rope_parameters.full_attention", fullRaw, nil, raw.RopeTheta, raw.MaxPositionEmbeddings, topTruncate)
	if err != nil {
		return nil, err
	}
	slidingRoPE, _, _, err := buildRoPE(raw.ModelType, "rope_parameters.sliding_attention", slidingRaw, nil, raw.RopeTheta, raw.MaxPositionEmbeddings, topTruncate)
	if err != nil {
		return nil, err
	}
	return map[string]RoPE{
		"full_attention":    fullRoPE,
		"sliding_attention": slidingRoPE,
	}, nil
}

// resolveUniformRoPE resolves the shared RoPE config (and Ministral 3's optional
// query scaling) for families whose RoPE layers all share one parameter set.
func resolveUniformRoPE(raw *rawLlamaConfig, flatParams *rawRopeCfg) (RoPE, float64, int, error) {
	if raw.ModelType == "ministral3" && flatParams == nil && raw.RopeScaling == nil {
		// HF's Ministral3Config.__post_init__ populates these defaults when
		// rope_parameters is omitted.
		theta := defaultRopeTheta("ministral3")
		if raw.RopeTheta != nil {
			theta = *raw.RopeTheta
		}
		if math.IsNaN(theta) || math.IsInf(theta, 0) || theta <= 0 {
			return RoPE{}, 0, 0, fmt.Errorf("rope_theta must be positive, got %g", theta)
		}
		r := RoPE{
			Type:         "yarn",
			Theta:        theta,
			Factor:       16.0,
			OrigMaxPos:   16384,
			BetaFast:     32.0,
			BetaSlow:     1.0,
			MScale:       1.0,
			MScaleAllDim: 1.0,
			Truncate:     true,
		}
		return r, 0.1, 16384, nil
	}
	return buildRoPE(raw.ModelType, "rope_parameters", flatParams, raw.RopeScaling, raw.RopeTheta, raw.MaxPositionEmbeddings, nil)
}

// buildRoPE validates and merges a primary rope_parameters object and an optional
// legacy rope_scaling object into a resolved RoPE config. Values that disagree
// between sources are an error rather than a silent choice.
func buildRoPE(modelType, primaryField string, primary, legacy *rawRopeCfg, topTheta *float64, maxPos int, topTruncate *bool) (RoPE, float64, int, error) {
	if err := checkRopeFields(primaryField, modelType, primary); err != nil {
		return RoPE{}, 0, 0, err
	}
	if err := checkRopeFields("rope_scaling", modelType, legacy); err != nil {
		return RoPE{}, 0, 0, err
	}

	kindPrimary := ropeKindOf(primary)
	kindLegacy := ropeKindOf(legacy)
	if kindPrimary != "" && kindLegacy != "" && kindPrimary != kindLegacy {
		return RoPE{}, 0, 0, fmt.Errorf("conflicting rope_scaling kind %q and %s kind %q", kindLegacy, primaryField, kindPrimary)
	}
	kind := cmp.Or(kindPrimary, kindLegacy, "default")

	theta, err := resolveTheta(modelType, primaryField, primary, legacy, topTheta)
	if err != nil {
		return RoPE{}, 0, 0, err
	}

	src := primary
	srcField := primaryField
	if src == nil || (kindPrimary == "" && kindLegacy != "") {
		src = legacy
		srcField = "rope_scaling"
	}

	queryBeta, err := resolveLlama4ScalingBeta(primary, legacy)
	if err != nil {
		return RoPE{}, 0, 0, err
	}
	var queryOrigPos int
	if src != nil && src.OriginalMaxPositionEmbeddings != nil {
		queryOrigPos = *src.OriginalMaxPositionEmbeddings
	}
	if queryBeta > 0 && queryOrigPos <= 0 {
		return RoPE{}, 0, 0, fmt.Errorf("llama_4_scaling_beta=%g requires positive original_max_position_embeddings", queryBeta)
	}

	switch kind {
	case "default":
		return RoPE{Type: "default", Theta: theta}, queryBeta, queryOrigPos, nil

	case "dynamic":
		if maxPos <= 0 {
			return RoPE{}, 0, 0, fmt.Errorf("%s kind %q requires positive max_position_embeddings, got %d", srcField, kind, maxPos)
		}
		if src == nil || src.Factor == nil || math.IsNaN(*src.Factor) || math.IsInf(*src.Factor, 0) || *src.Factor <= 0 {
			return RoPE{}, 0, 0, fmt.Errorf("%s kind %q requires positive factor", srcField, kind)
		}
		return RoPE{Type: "dynamic", Theta: theta, Factor: *src.Factor}, queryBeta, queryOrigPos, nil

	case "yarn":
		r, err := buildYaRN(srcField, src, theta, maxPos, topTruncate)
		if err != nil {
			return RoPE{}, 0, 0, err
		}
		return r, queryBeta, r.OrigMaxPos, nil

	default:
		return RoPE{}, 0, 0, fmt.Errorf("%s kind %q is not implemented", srcField, kind)
	}
}

func ropeKindOf(rc *rawRopeCfg) string {
	if rc == nil {
		return ""
	}
	return cmp.Or(rc.RopeType, rc.Type)
}

func checkRopeFields(field, modelType string, rc *rawRopeCfg) error {
	if rc == nil {
		return nil
	}
	if rc.PartialRotaryFactor != nil && *rc.PartialRotaryFactor != 1.0 {
		return fmt.Errorf("%s.partial_rotary_factor=%g is not implemented", field, *rc.PartialRotaryFactor)
	}
	if len(rc.ShortFactor) > 0 || len(rc.LongFactor) > 0 {
		return fmt.Errorf("%s longrope short_factor/long_factor is not implemented", field)
	}
	if rc.Llama4ScalingBeta != nil {
		if modelType != "ministral3" {
			return fmt.Errorf("llama_4_scaling_beta is only implemented for ministral3, not %q", modelType)
		}
		b := *rc.Llama4ScalingBeta
		if math.IsNaN(b) || math.IsInf(b, 0) || b < 0 {
			return fmt.Errorf("%s.llama_4_scaling_beta must be finite and non-negative, got %g", field, b)
		}
	}
	return nil
}

func resolveTheta(modelType, primaryField string, primary, legacy *rawRopeCfg, topTheta *float64) (float64, error) {
	theta := defaultRopeTheta(modelType)
	if topTheta != nil {
		theta = *topTheta
	}
	if primary != nil && primary.RopeTheta != nil {
		if topTheta != nil && *topTheta != *primary.RopeTheta {
			return 0, fmt.Errorf("conflicting rope_theta (%g) and %s.rope_theta (%g)", *topTheta, primaryField, *primary.RopeTheta)
		}
		theta = *primary.RopeTheta
	}
	if legacy != nil && legacy.RopeTheta != nil {
		if (topTheta != nil && *topTheta != *legacy.RopeTheta) ||
			(primary != nil && primary.RopeTheta != nil && *primary.RopeTheta != *legacy.RopeTheta) {
			return 0, fmt.Errorf("conflicting rope_theta (%g) and rope_scaling.rope_theta (%g)", theta, *legacy.RopeTheta)
		}
		theta = *legacy.RopeTheta
	}
	if math.IsNaN(theta) || math.IsInf(theta, 0) || theta <= 0 {
		return 0, fmt.Errorf("rope_theta must be positive, got %g", theta)
	}
	return theta, nil
}

func resolveLlama4ScalingBeta(primary, legacy *rawRopeCfg) (float64, error) {
	var beta float64
	hasPrimary := primary != nil && primary.Llama4ScalingBeta != nil
	hasLegacy := legacy != nil && legacy.Llama4ScalingBeta != nil
	if hasPrimary && hasLegacy && *primary.Llama4ScalingBeta != *legacy.Llama4ScalingBeta {
		return 0, fmt.Errorf("conflicting llama_4_scaling_beta (%g vs %g)", *primary.Llama4ScalingBeta, *legacy.Llama4ScalingBeta)
	}
	if hasPrimary {
		beta = *primary.Llama4ScalingBeta
	} else if hasLegacy {
		beta = *legacy.Llama4ScalingBeta
	}
	return beta, nil
}

func buildYaRN(field string, rc *rawRopeCfg, theta float64, maxPos int, topTruncate *bool) (RoPE, error) {
	if rc == nil || rc.OriginalMaxPositionEmbeddings == nil || *rc.OriginalMaxPositionEmbeddings <= 0 {
		return RoPE{}, fmt.Errorf("%s kind \"yarn\" requires positive original_max_position_embeddings", field)
	}
	origMaxPos := *rc.OriginalMaxPositionEmbeddings

	var factor float64
	if rc.Factor != nil {
		factor = *rc.Factor
	} else if maxPos > 0 {
		factor = float64(maxPos) / float64(origMaxPos)
	} else {
		return RoPE{}, fmt.Errorf("%s kind \"yarn\" requires positive factor or max_position_embeddings", field)
	}
	if math.IsNaN(factor) || math.IsInf(factor, 0) || factor <= 0 {
		return RoPE{}, fmt.Errorf("%s.factor must be positive, got %g", field, factor)
	}

	// HF's _compute_yarn_parameters treats missing or 0 beta_fast/beta_slow as 32/1.
	betaFast := 32.0
	if rc.BetaFast != nil && *rc.BetaFast != 0 {
		betaFast = *rc.BetaFast
	}
	if math.IsNaN(betaFast) || math.IsInf(betaFast, 0) || betaFast <= 0 {
		return RoPE{}, fmt.Errorf("%s.beta_fast must be positive, got %g", field, betaFast)
	}
	betaSlow := 1.0
	if rc.BetaSlow != nil && *rc.BetaSlow != 0 {
		betaSlow = *rc.BetaSlow
	}
	if math.IsNaN(betaSlow) || math.IsInf(betaSlow, 0) || betaSlow <= 0 {
		return RoPE{}, fmt.Errorf("%s.beta_slow must be positive, got %g", field, betaSlow)
	}

	var attnFactor float64
	if rc.AttentionFactor != nil {
		attnFactor = *rc.AttentionFactor
		if math.IsNaN(attnFactor) || math.IsInf(attnFactor, 0) || attnFactor <= 0 {
			return RoPE{}, fmt.Errorf("%s.attention_factor must be positive, got %g", field, attnFactor)
		}
	}
	var mscale float64
	if rc.MScale != nil {
		mscale = *rc.MScale
		if math.IsNaN(mscale) || math.IsInf(mscale, 0) || mscale < 0 {
			return RoPE{}, fmt.Errorf("%s.mscale must be finite and non-negative, got %g", field, mscale)
		}
	}
	var mscaleAllDim float64
	if rc.MScaleAllDim != nil {
		mscaleAllDim = *rc.MScaleAllDim
		if math.IsNaN(mscaleAllDim) || math.IsInf(mscaleAllDim, 0) || mscaleAllDim < 0 {
			return RoPE{}, fmt.Errorf("%s.mscale_all_dim must be finite and non-negative, got %g", field, mscaleAllDim)
		}
	}

	truncate := true
	if rc.Truncate != nil {
		truncate = *rc.Truncate
	} else if topTruncate != nil {
		truncate = *topTruncate
	}

	return RoPE{
		Type:            "yarn",
		Theta:           theta,
		Factor:          factor,
		OrigMaxPos:      origMaxPos,
		BetaFast:        betaFast,
		BetaSlow:        betaSlow,
		AttentionFactor: attnFactor,
		MScale:          mscale,
		MScaleAllDim:    mscaleAllDim,
		Truncate:        truncate,
	}, nil
}
