// Package config parses Hugging Face config.json files for architectures
// supported by refforward.
//
// Any floating-point product feeding an addition or subtraction is wrapped in
// float64(...) and non-exact math calls go through internal/fmath so outputs
// are bit-identical across architectures (see docs/plan.md).
package config

import (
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
	// NormSandwich normalizes both the input and the output of attention and MLP
	// (4 RMSNorms per layer: input_layernorm, post_self_attn_layernorm,
	// post_attention_layernorm, post_mlp_layernorm — GLM-OCR).
	NormSandwich
	// NormParallel applies one shared input_layernorm and feeds its output to
	// attention and MLP in parallel, summing both into the residual (Cohere, Cohere2).
	NormParallel
)

// NormKind identifies the normalization formula used by decoder layers and the
// final norm.
type NormKind int

const (
	// NormRMS is RMSNorm without mean subtraction or bias (Llama and most decoders).
	NormRMS NormKind = iota
	// NormLayer is standard LayerNorm with mean subtraction and bias (GPT-2).
	NormLayer
	// NormLayerNoBias is bias-free LayerNorm with mean subtraction and weight only (Cohere, Cohere2).
	NormLayerNoBias
)

// Activation identifies the activation used in the MLP.
type Activation int

const (
	// ActSiLU is SwiGLU: silu(gate) * up.
	ActSiLU Activation = iota
	// ActGELU is exact-erf GELU: 0.5*x*(1 + erf(x/sqrt(2))) (Spark 2.5 GeGLU, optional GPT-2).
	ActGELU
	// ActGELUNew is the OpenAI/Hendrycks tanh GELU approximation:
	// 0.5*x*(1 + tanh(sqrt(2/pi)*(x + 0.044715*x^3))) (GPT-2 gelu_new).
	ActGELUNew
)

// MRoPELayout describes how a multimodal decoder maps rotary frequency indices
// onto the three position streams (temporal, height, width) and which channel
// pairs are rotated together.
type MRoPELayout int

const (
	// MRoPENone is standard 1D RoPE (NeoX half-split pairing, scalar position).
	MRoPENone MRoPELayout = iota
	// MRoPEChunked assigns contiguous frequency bands [0..s0), [s0..s0+s1),
	// [s0+s1..half) to (T, H, W) and rotates NeoX pairs (i, i+half) (Qwen2.5-VL).
	MRoPEChunked
	// MRoPEInterleaved assigns frequency indices in [T, H, W, T, H, W, ..., T]
	// order (H at 1,4,..., W at 2,5,..., rest T) and rotates NeoX pairs (Qwen3-VL).
	MRoPEInterleaved
	// MRoPEPairwise assigns contiguous frequency bands [0..s0), [s0..s0+s1),
	// [s0+s1..half) to (T, H, W) and rotates adjacent pairs (2i, 2i+1) (GLM-OCR).
	MRoPEPairwise
)

// QKNormKind describes whether and how RMSNorm is applied to projected queries
// and keys before RoPE.
type QKNormKind int

const (
	// QKNormNone disables QK-RMSNorm.
	QKNormNone QKNormKind = iota
	// QKNormPerHead normalizes each head independently with a [head_dim] weight
	// before RoPE (Qwen3, Qwen3-VL, Qwen3-MoE, GLM-4-MoE, Flint, Laguna).
	QKNormPerHead
	// QKNormWhole normalizes the entire projected Q/K vector across all heads with
	// a [num_heads*head_dim] / [num_kv_heads*head_dim] weight before RoPE (Olmo 3).
	QKNormWhole
	// QKNormL2 applies parameter-free per-head L2/RMS normalization after RoPE on
	// rotary layers (Llama 4).
	QKNormL2
)

// RoPE holds the resolved rotary position embedding settings for a layer.
type RoPE struct {
	Type      string // "default", "dynamic", or "yarn"
	Theta     float64
	RotaryDim int // leading channels of head_dim rotated (== HeadDim when full)

	// M-RoPE settings (populated when MRoPELayout != MRoPENone).
	MRoPELayout  MRoPELayout
	MRoPESection [3]int // frequency pair counts for (T, H, W), summing to RotaryDim/2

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

// LayerConfig holds the per-layer attention, RoPE, and MoE settings resolved from config.json.
type LayerConfig struct {
	// NumAttentionHeads is this layer's query head count (equals Llama.NumAttentionHeads
	// except on Laguna models using num_attention_heads_per_layer).
	NumAttentionHeads int
	// SlidingWindow restricts attention at position pos to max(0, pos-SlidingWindow+1)..pos.
	// Zero means no sliding-window restriction.
	SlidingWindow int
	// ChunkSize restricts attention at position pos to (pos/ChunkSize)*ChunkSize..pos
	// (Llama 4 chunked_attention). Zero means no chunking.
	ChunkSize int
	// UseRoPE reports whether RoPE is applied on this layer.
	UseRoPE bool
	// RoPE is the rotary configuration used when UseRoPE is true.
	RoPE RoPE
	// IsMoE reports whether this layer uses a sparse MoE FFN instead of a dense MLP.
	IsMoE bool
}

// Llama holds the resolved hyperparameters for a causal decoder (llama, qwen2,
// qwen3, mistral, phi3, internlm2, internlm3, dense granite, smollm3,
// ministral3, olmo3, spark2_5, the text decoders of glm_ocr, qwen2_5_vl, and
// qwen3_vl, cohere, cohere2, gpt2, plus sparse MoE decoders mixtral, qwen2_moe,
// qwen3_moe, glm4_moe, flint, llama4, and laguna).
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
	NormKind              NormKind
	RMSNormEps            float64
	LayerNormEps          float64
	RopeTheta             float64
	RopeType              string
	TieWordEmbeddings     bool
	AttentionBias         bool
	HiddenAct             Activation
	AttnOutputGate        bool        // attention output gate (Spark 2.5 sigmoid, Laguna softplus)
	AttnGateAct           AttnGateAct // activation for g_proj (AttnGateNone when AttnOutputGate is false)
	AttentionSinks        bool        // per-head learned softmax sink logits (Flint)
	LearnedPosEmbed       bool        // learned absolute position embeddings added to token embeddings (GPT-2 wpe)
	NonGatedMLP           bool        // 2-matrix dense MLP down(act(up(x))) instead of gated GLU (GPT-2)

	// The forward applies these scalars uniformly. Non-granite families get 1.0
	// (and 1/sqrt(HeadDim) attention scale); non-cohere families get LogitScale 1.0.
	EmbeddingMultiplier float64 // scales token embeddings before the first layer
	AttentionScale      float64 // multiplies q·k before the softmax
	ResidualMultiplier  float64 // scales each attention and MLP output before its residual add
	LogitsScaling       float64 // divides the final logits (Granite)
	LogitScale          float64 // multiplies the final logits (Cohere, Cohere2)

	NormPlacement      NormPlacement
	QKNorm             QKNormKind
	AttnQueryBeta      float64 // Ministral 3 llama_4_scaling_beta (0 when unused)
	AttnQueryOrigPos   int     // Ministral 3 original_max_position_embeddings for query scale
	AttnTempTuning     bool    // Llama 4 NoPE query temperature tuning
	AttnTempFloorScale int     // Llama 4 floor_scale
	AttnTempScale      float64 // Llama 4 attn_scale
	MoE                MoEConfig
	Layers             []LayerConfig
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
	raw, err := parseRawConfig(data)
	if err != nil {
		return Llama{}, err
	}

	switch raw.ModelType {
	case "llama", "qwen2", "qwen3", "mistral", "phi3", "internlm2", "internlm3",
		"granite", "smollm3", "ministral3", "olmo3",
		"spark2_5", "glm_ocr", "qwen2_5_vl", "qwen3_vl",
		"cohere", "cohere2", "gpt2",
		"mixtral", "qwen2_moe", "qwen3_moe", "glm4_moe", "flint", "llama4", "laguna":
	default:
		return Llama{}, fmt.Errorf("unsupported model_type %q (supported: llama, qwen2, qwen3, mistral, phi3, internlm2, internlm3, granite, smollm3, ministral3, olmo3, spark2_5, glm_ocr, qwen2_5_vl, qwen3_vl, cohere, cohere2, gpt2, mixtral, qwen2_moe, qwen3_moe, glm4_moe, flint, llama4, laguna)", raw.ModelType)
	}

	logitScale, err := resolveC5Fields(&raw)
	if err != nil {
		return Llama{}, err
	}
	hiddenAct, err := resolveHiddenAct(&raw)
	if err != nil {
		return Llama{}, err
	}
	attnOutputGate, attnGateAct, err := resolveAttnOutputGate(&raw)
	if err != nil {
		return Llama{}, err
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
	layerHeads, err := resolveLayerHeads(&raw, kvHeads)
	if err != nil {
		return Llama{}, err
	}

	headDim := raw.HeadDim
	if headDim == 0 {
		if raw.HiddenSize%raw.NumAttentionHeads != 0 {
			return Llama{}, fmt.Errorf("hidden_size (%d) not divisible by num_attention_heads (%d) and head_dim omitted", raw.HiddenSize, raw.NumAttentionHeads)
		}
		headDim = raw.HiddenSize / raw.NumAttentionHeads
	}
	if headDim <= 0 || (raw.ModelType != "gpt2" && headDim%2 != 0) {
		return Llama{}, fmt.Errorf("head_dim must be a positive even integer, got %d", headDim)
	}

	normKind, normEps, err := resolveNormKindAndEps(&raw)
	if err != nil {
		return Llama{}, err
	}
	var rmsEps, lnEps float64
	if normKind == NormRMS {
		rmsEps = normEps
	} else {
		lnEps = normEps
	}

	// Hugging Face defaults: qwen2, qwen2_5_vl, qwen2_moe, and gpt2 carry attention biases;
	// the other families default to false.
	attnBias := raw.ModelType == "qwen2" || raw.ModelType == "qwen2_5_vl" || raw.ModelType == "qwen2_moe" || raw.ModelType == "gpt2"
	if raw.ModelType == "qwen2_moe" {
		if raw.QKVBias != nil {
			attnBias = *raw.QKVBias
		}
		if raw.AttentionBias != nil && *raw.AttentionBias != attnBias {
			return Llama{}, fmt.Errorf("conflicting attention_bias (%v) and qkv_bias (%v) for qwen2_moe", *raw.AttentionBias, attnBias)
		}
	} else {
		if raw.ModelType == "laguna" && raw.QKVBias != nil && *raw.QKVBias {
			return Llama{}, fmt.Errorf("qkv_bias=true is not implemented for laguna")
		}
		if raw.AttentionBias != nil {
			attnBias = *raw.AttentionBias
		}
	}
	if attnBias && (raw.ModelType == "phi3" || raw.ModelType == "internlm2" || raw.ModelType == "mistral" || raw.ModelType == "ministral3" || raw.ModelType == "spark2_5" || raw.ModelType == "glm_ocr" || raw.ModelType == "mixtral") {
		return Llama{}, fmt.Errorf("attention_bias=true is not implemented for %s", raw.ModelType)
	}
	if !attnBias && (raw.ModelType == "qwen2_5_vl" || raw.ModelType == "gpt2") {
		return Llama{}, fmt.Errorf("attention_bias=false is not implemented for %s", raw.ModelType)
	}

	// SmolLM3Config, CohereConfig, Cohere2Config, and GPT2Config default
	// tie_word_embeddings to true; every other supported family defaults to false.
	tieEmbed := raw.ModelType == "smollm3" || raw.ModelType == "cohere" || raw.ModelType == "cohere2" || raw.ModelType == "gpt2"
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

	moeCfg, isMoE, err := resolveMoEConfig(&raw)
	if err != nil {
		return Llama{}, err
	}
	denseInter := raw.IntermediateSize
	if raw.ModelType == "llama4" {
		denseInter = optInt(raw.IntermediateSizeMLP, 16384)
		if denseInter <= 0 {
			return Llama{}, fmt.Errorf("intermediate_size_mlp must be positive, got %d", denseInter)
		}
	}

	layers, summaryRoPE, queryBeta, queryOrigPos, err := resolveLayers(&raw, headDim, layerHeads, isMoE)
	if err != nil {
		return Llama{}, err
	}

	tempTuning, tempFloor, tempScale, err := resolveLlama4TempTuning(&raw)
	if err != nil {
		return Llama{}, err
	}

	normPlacement := NormPre
	switch raw.ModelType {
	case "olmo3":
		normPlacement = NormPostOnly
	case "glm_ocr":
		normPlacement = NormSandwich
	case "cohere", "cohere2":
		normPlacement = NormParallel
	}
	qkNorm := QKNormNone
	switch raw.ModelType {
	case "qwen3", "qwen3_vl", "qwen3_moe", "flint", "laguna":
		qkNorm = QKNormPerHead
	case "olmo3":
		qkNorm = QKNormWhole
	case "glm4_moe":
		if raw.UseQKNorm != nil && *raw.UseQKNorm {
			qkNorm = QKNormPerHead
		}
	case "llama4":
		if raw.UseQKNorm == nil || *raw.UseQKNorm {
			qkNorm = QKNormL2
		}
	}

	return Llama{
		ModelType:             raw.ModelType,
		VocabSize:             raw.VocabSize,
		HiddenSize:            raw.HiddenSize,
		NumHiddenLayers:       raw.NumHiddenLayers,
		NumAttentionHeads:     raw.NumAttentionHeads,
		NumKeyValueHeads:      kvHeads,
		HeadDim:               headDim,
		IntermediateSize:      denseInter,
		MaxPositionEmbeddings: raw.MaxPositionEmbeddings,
		NormKind:              normKind,
		RMSNormEps:            rmsEps,
		LayerNormEps:          lnEps,
		RopeTheta:             summaryRoPE.Theta,
		RopeType:              summaryRoPE.Type,
		TieWordEmbeddings:     tieEmbed,
		AttentionBias:         attnBias,
		HiddenAct:             hiddenAct,
		AttnOutputGate:        attnOutputGate,
		AttnGateAct:           attnGateAct,
		AttentionSinks:        raw.ModelType == "flint",
		LearnedPosEmbed:       raw.ModelType == "gpt2",
		NonGatedMLP:           raw.ModelType == "gpt2",
		EmbeddingMultiplier:   embMul,
		AttentionScale:        attnScale,
		ResidualMultiplier:    residMul,
		LogitsScaling:         logitsScale,
		LogitScale:            logitScale,
		NormPlacement:         normPlacement,
		QKNorm:                qkNorm,
		AttnQueryBeta:         queryBeta,
		AttnQueryOrigPos:      queryOrigPos,
		AttnTempTuning:        tempTuning,
		AttnTempFloorScale:    tempFloor,
		AttnTempScale:         tempScale,
		MoE:                   moeCfg,
		Layers:                layers,
	}, nil
}
