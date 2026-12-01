// Package config parses Hugging Face config.json files for architectures
// supported by refforward.
package config

import (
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
