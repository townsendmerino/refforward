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
	// (4 RMSNorms per layer: GLM-OCR and Gemma 2/3/4).
	NormSandwich
	// NormParallel applies one shared input_layernorm and feeds its output to
	// attention and MLP in parallel, summing both into the residual (Cohere, Cohere2).
	NormParallel
)

// NormKind identifies the normalization formula used by decoder layers and the
// final norm.
type NormKind int

const (
	// NormRMS is RMSNorm without mean subtraction or bias (Llama, Gemma 4, and most decoders).
	NormRMS NormKind = iota
	// NormRMSAddOne is Gemma 1/2/3 RMSNorm multiplying by (1 + weight) instead of weight.
	NormRMSAddOne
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
	// ActReLU2 is squared ReLU: max(0, x)^2 (Nemotron-H MLP and MoE experts).
	ActReLU2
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
	// QKNormPerHeadPostRoPE normalizes each head independently with a [head_dim]
	// weight after RoPE (Hunyuan V1 query_layernorm / key_layernorm).
	QKNormPerHeadPostRoPE
)

// RoPE holds the resolved rotary position embedding settings for a layer.
type RoPE struct {
	Type      string // "default", "linear", "dynamic", "yarn", or "proportional" (zero-tail partial rotation: gemma4, lfm3)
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

	// NTKSeqLen > 0 is the longest sequence this RoPE is implemented for: past it
	// Qwen 1 rescales the base (dynamic NTK) and the queries (log-n attention).
	NTKSeqLen int
}

// LayerConfig holds the per-layer attention, RoPE, and MoE settings resolved from config.json.
type LayerConfig struct {
	// NumAttentionHeads is this layer's query head count (equals Llama.NumAttentionHeads
	// except on Laguna models using num_attention_heads_per_layer).
	NumAttentionHeads int
	// NumKeyValueHeads is this layer's KV head count (equals Llama.NumKeyValueHeads
	// except on Gemma 4 global layers using num_global_key_value_heads / per_layer_config).
	NumKeyValueHeads int
	// HeadDim is this layer's per-head width (equals Llama.HeadDim except on
	// Gemma 4 global layers using global_head_dim / per_layer_config).
	HeadDim int
	// IntermediateSize is this layer's dense MLP width (equals Llama.IntermediateSize
	// except on Gemma 4 KV-shared layers with use_double_wide_mlp=true).
	IntermediateSize int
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
	// VFromK indicates Gemma 4 attention_k_eq_v on full_attention layers: no v_proj,
	// value states are computed from the pre-norm/pre-RoPE k_proj output via v_norm.
	VFromK bool
	// IsKVShared indicates Gemma 4 cross-layer KV sharing: this layer has no k/v
	// projections and reuses post-RoPE K and post-v_norm V from layer KVShareSource.
	IsKVShared    bool
	KVShareSource int
	// IsShortConv reports whether this layer uses LFM2's depthwise causal short
	// convolution instead of self-attention.
	IsShortConv bool
	// IsMamba2 reports whether this layer uses a Mamba-2 SSM mixer instead of
	// self-attention.
	IsMamba2 bool
	// IsMLPOnly reports whether this single-op layer is a dense MLP block
	// (Nemotron-H "mlp").
	IsMLPOnly bool
	// IsDeltaNet reports whether this layer uses Gated DeltaNet linear attention
	// instead of full self-attention.
	IsDeltaNet bool
	// NormPlacement is this layer's RMSNorm/LayerNorm placement (equals
	// Llama.NormPlacement except on olmo_hybrid, where linear_attention layers
	// use NormPre and full_attention layers use NormPostOnly).
	NormPlacement NormPlacement
	// IsKDA reports whether this layer uses Kimi Delta Attention instead of
	// Multi-head Latent Attention (bailing_hybrid).
	IsKDA bool
}

// Llama holds the resolved hyperparameters for a causal decoder (llama, qwen2,
// qwen3, mistral, phi3, internlm2, internlm3, dense granite, smollm3,
// ministral3, olmo3, spark2_5, the text decoders of glm_ocr, qwen2_5_vl, and
// qwen3_vl, cohere, cohere2, gpt2, gemma, gemma2, gemma3, gemma4, sparse MoE
// decoders mixtral, qwen2_moe, qwen3_moe, glm4_moe, flint, llama4, laguna,
// MLA decoders deepseek_v2, deepseek_v3, kimi_k2, hybrid short-convolution
// decoder lfm2, Mamba-2 hybrids granitemoehybrid and nemotron_h, Gated DeltaNet hybrids, bailing_hybrid,
// the C12 dense decoders listed in c12.go, the C13 sparse MoE decoders listed in c13.go,
// the short-convolution / full / sliding attention hybrid lfm3 in lfm3.go,
// the C14 NoPE DeltaNet hybrid olmicro in olmicro.go,
// and the Native Sparse Attention decoder llama-nsa of nsa.go),
// and for qwen4_moe (hyper-connection streams, indexed attention, n-gram PLE; qwen4.go).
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
	PostNormEps           float64            // optional epsilon for post-attention / post-MLP norms (muse_glimmer); 0 = RMSNormEps
	NumLoops              int                // > 1 repeats the physical layer stack (nanbeige)
	SkipLoopFinalNorm     bool               // nanbeige: when false, apply final norm between loops as well as at the end
	LoopPlan              []int              // sensenova_loop: physical layer execution schedule; nil = 0..NumHiddenLayers-1
	MHC                   SenseNovaMHCConfig // sensenova_loop: multi-stream Manifold-Constrained Hyper-Connections
	LayerNormEps          float64
	RopeTheta             float64
	RopeType              string
	TieWordEmbeddings     bool
	AttentionBias         bool
	HiddenAct             Activation
	AttnOutputGate        bool        // attention output gate (Spark 2.5 sigmoid, Laguna softplus, Qwen3-Next fused sigmoid, olmicro per-element sigmoid)
	AttnGateAct           AttnGateAct // activation for attention output gate (AttnGateNone when AttnOutputGate is false)
	AttnGateFusedInQ      bool        // per-element sigmoid gate interleaved with Q inside q_proj ([2*qDim, hidden])
	AttentionSinks        bool        // per-head learned softmax sink logits (Flint)
	LearnedPosEmbed       bool        // learned absolute position embeddings added to token embeddings (GPT-2, GPTBigCode wpe)
	NonGatedMLP           bool        // 2-matrix MLP down(act(up(x))) instead of gated GLU (GPT-2, GPTBigCode, Nemotron-H, Arcee, StarCoder2)
	MLPBias               bool        // biases on MLP / latent projections (Nemotron-H, StarCoder2)
	SingleOpLayers        bool        // one norm + one op (mamba/attn/mlp/moe) + residual per layer (Nemotron-H)

	// The forward applies these scalars uniformly. Non-granite families get 1.0
	// (and 1/sqrt(HeadDim) attention scale); non-cohere families get LogitScale 1.0.
	EmbeddingMultiplier float64 // scales token embeddings before the first layer
	EmbedNorm           bool    // RMSNorm on the scaled token embeddings (olmicro embed_norm)
	EmbedNormEps        float64 // its epsilon (embedding_norm_eps); 0 when EmbedNorm is false
	AttentionScale      float64 // multiplies q·k before the softmax
	ResidualMultiplier  float64 // scales each attention and MLP output before its residual add
	LogitsScaling       float64 // divides the final logits (Granite)
	LogitScale          float64 // multiplies the final logits (Cohere, Cohere2)

	AttnLogitSoftcap        float64 // > 0 applies cap*tanh(score/cap) before causal mask (Gemma 2)
	FinalLogitSoftcap       float64 // > 0 applies cap*tanh(logit/cap) on LM head output (Gemma 2/3/4)
	VNorm                   bool    // weightless per-head RMSNorm on V (Gemma 4)
	HasLayerScalar          bool    // per-layer scalar multiplier after FFN/PLE (Gemma 4)
	ParallelMoEDense        bool    // parallel dense GeGLU + routed MoE FFN with extra norms (Gemma 4 MoE)
	HiddenSizePerLayerInput int     // > 0 enables Gemma 4 per-layer embeddings (PLE)
	VocabSizePerLayerInput  int     // PLE token embedding table vocab size (Gemma 4)
	BidirectionalVision     bool    // image-feature spans attend bidirectionally (Gemma 3, Gemma 4 use_bidirectional_attention="vision")

	NormPlacement      NormPlacement
	QKNorm             QKNormKind
	AttnQueryBeta      float64 // Ministral 3 llama_4_scaling_beta (0 when unused)
	AttnQueryOrigPos   int     // Ministral 3 original_max_position_embeddings for query scale
	AttnTempTuning     bool    // Llama 4 NoPE query temperature tuning
	AttnTempFloorScale int     // Llama 4 floor_scale
	AttnTempScale      float64 // Llama 4 attn_scale
	MLA                MLAConfig
	MoE                MoEConfig
	ShortConv          ShortConvConfig
	Mamba2             Mamba2Config
	DeltaNet           DeltaNetConfig
	KDA                KDAConfig
	NSA                NSAConfig // Native Sparse Attention (llama-nsa); zero when unused
	Qwen4              Qwen4Config
	Inkling2Loop       Inkling2LoopConfig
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
		"spark2_5", "glm_ocr", "qwen2_5_vl", "qwen3_vl", "qwen3_vl_moe",
		"cohere", "cohere2", "gpt2",
		"mixtral", "qwen2_moe", "qwen3_moe", "glm4_moe", "minicpm5_moe", "muse_glimmer", "nanbeige", "flint", "llama4", "laguna",
		"gemma", "gemma2", "gemma3", "gemma4",
		"deepseek_v2", "deepseek_v3", "kimi_k2",
		"lfm2", "granitemoehybrid", "nemotron_h", "qwen3_next", "qwen3_5", "qwen3_5_moe", "sensenova_loop", "olmo_hybrid", "bailing_hybrid",
		"qwen3_asr", "voxtral",
		"arcee", "seed_oss", "ernie4_5", "helium", "glm", "glm4", "stablelm", "olmo", "olmo2",
		"exaone4", "hunyuan_v1_dense", "starcoder2", "gpt_bigcode", "qwen", "aion_instruct",
		"granitemoe", "olmoe", "dots1", "hunyuan_v1_moe",
		"lfm3", "olmicro", "llama-nsa", "qwen4_moe", "inkling2_loop":
	default:
		return Llama{}, fmt.Errorf("unsupported model_type %q (supported: llama, qwen2, qwen3, mistral, phi3, internlm2, internlm3, granite, smollm3, ministral3, olmo3, spark2_5, glm_ocr, qwen2_5_vl, qwen3_vl, cohere, cohere2, gpt2, mixtral, qwen2_moe, qwen3_moe, glm4_moe, flint, llama4, laguna, gemma, gemma2, gemma3, gemma4, deepseek_v2, deepseek_v3, kimi_k2, lfm2, granitemoehybrid, nemotron_h, qwen3_next, qwen3_5, qwen3_5_moe, olmo_hybrid, bailing_hybrid, qwen3_asr, voxtral, arcee, seed_oss, ernie4_5, helium, glm, glm4, stablelm, olmo, olmo2, exaone4, hunyuan_v1_dense, starcoder2, gpt_bigcode, qwen, aion_instruct, granitemoe, olmoe, dots1, hunyuan_v1_moe, lfm3, olmicro, llama-nsa, qwen4_moe, inkling2_loop)", raw.ModelType)
	}

	if raw.ModelType == "qwen4_moe" {
		return parseQwen4Moe(data)
	}
	if err := rejectQwen4OnlyKeys(data, raw.ModelType); err != nil {
		return Llama{}, err
	}
	if raw.ModelType == "inkling2_loop" {
		return parseInkling2Loop(data)
	}
	if err := rejectInkling2LoopOnlyKeys(data, raw.ModelType); err != nil {
		return Llama{}, err
	}

	c12, err := normalizeC12Raw(data, &raw)
	if err != nil {
		return Llama{}, err
	}
	if err := normalizeC13Raw(data, &raw); err != nil {
		return Llama{}, err
	}
	lfm3, err := normalizeLFM3Raw(data, &raw)
	if err != nil {
		return Llama{}, err
	}
	olmicro, err := resolveOlmicroFields(data, &raw)
	if err != nil {
		return Llama{}, err
	}
	nsaCfg, err := resolveNSAFields(data, &raw)
	if err != nil {
		return Llama{}, err
	}
	if err := dropBailingHybridUnusedFields(&raw); err != nil {
		return Llama{}, err
	}

	dropNemotronHUnusedFields(&raw)
	if err := dropLagunaUnusedFields(&raw); err != nil {
		return Llama{}, err
	}

	logitScale, err := resolveC5Fields(&raw)
	if err != nil {
		return Llama{}, err
	}
	gemmaRes, err := resolveGemmaFields(&raw)
	if err != nil {
		return Llama{}, err
	}
	mlaCfg, err := resolveMLAFields(&raw)
	if err != nil {
		return Llama{}, err
	}
	shortConvCfg, err := resolveLFM2Fields(&raw)
	if err != nil {
		return Llama{}, err
	}
	if err := normalizeGraniteMoeHybridRaw(&raw); err != nil {
		return Llama{}, err
	}
	kdaCfg, err := resolveBailingHybridFields(&raw)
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
	if raw.ModelType == "olmicro" && olmicro.attnGate {
		// OlmicroAttention: sigmoid(attn_gate(x)) per element of the head outputs.
		attnOutputGate, attnGateAct = true, AttnGateSigmoid
	}
	if raw.MLPBias && raw.ModelType != "nemotron_h" {
		return Llama{}, fmt.Errorf("mlp_bias=true is not implemented")
	}
	mlpBias := raw.MLPBias || c12.mlpBias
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
	if raw.IntermediateSize <= 0 && raw.ModelType != "qwen3_next" && raw.ModelType != "qwen3_5_moe" {
		return Llama{}, fmt.Errorf("intermediate_size must be positive, got %d", raw.IntermediateSize)
	}

	var kvHeads int
	switch {
	case raw.NumKeyValueHeads.Val != nil:
		kvHeads = *raw.NumKeyValueHeads.Val
	case raw.NumKeyValueHeads.Set:
		// Explicit JSON null falls back to num_attention_heads (matching HF).
		kvHeads = raw.NumAttentionHeads
	default:
		switch raw.ModelType {
		case "qwen3_next", "qwen3_5_moe":
			kvHeads = 2
		case "qwen3_5", "sensenova_loop":
			kvHeads = 4
		case "nemotron_h", "seed_oss", "aion_instruct":
			kvHeads = 8
		case "ernie4_5", "glm", "glm4", "starcoder2":
			kvHeads = 2
		case "helium":
			kvHeads = 20
		case "stablelm", "exaone4", "dots1":
			kvHeads = 32
		default:
			kvHeads = raw.NumAttentionHeads
		}
	}
	if kvHeads <= 0 || raw.NumAttentionHeads%kvHeads != 0 {
		return Llama{}, fmt.Errorf("num_attention_heads (%d) must be a positive multiple of num_key_value_heads (%d)", raw.NumAttentionHeads, kvHeads)
	}
	layerHeads, err := resolveLayerHeads(&raw, kvHeads)
	if err != nil {
		return Llama{}, err
	}

	headDim := raw.HeadDim
	if mlaCfg.Enabled() {
		// DeepseekV2Config and DeepseekV3Config set head_dim = qk_rope_head_dim
		// and decouple query/key/value widths from hidden_size / num_attention_heads.
		headDim = mlaCfg.QKRopeHeadDim
	} else if headDim == 0 {
		switch raw.ModelType {
		case "qwen3_next", "qwen3_5", "qwen3_5_moe", "sensenova_loop":
			headDim = 256
		case "seed_oss", "ernie4_5", "helium", "glm", "glm4", "aion_instruct":
			headDim = 128
		default:
			if raw.HiddenSize%raw.NumAttentionHeads != 0 {
				return Llama{}, fmt.Errorf("hidden_size (%d) not divisible by num_attention_heads (%d) and head_dim omitted", raw.HiddenSize, raw.NumAttentionHeads)
			}
			headDim = raw.HiddenSize / raw.NumAttentionHeads
		}
	}
	if headDim <= 0 || (raw.ModelType != "gpt2" && raw.ModelType != "gpt_bigcode" && headDim%2 != 0) {
		return Llama{}, fmt.Errorf("head_dim must be a positive even integer, got %d", headDim)
	}

	normKind, normEps, err := resolveNormKindAndEps(&raw)
	if err != nil {
		return Llama{}, err
	}
	var rmsEps, lnEps float64
	if normKind == NormRMS || normKind == NormRMSAddOne {
		rmsEps = normEps
	} else {
		lnEps = normEps
	}
	mamba2Cfg, err := resolveMamba2Config(&raw, rmsEps)
	if err != nil {
		return Llama{}, err
	}
	deltaNetCfg, err := resolveDeltaNetFields(&raw, rmsEps)
	if err != nil {
		return Llama{}, err
	}

	// Hugging Face defaults: qwen2, qwen2_5_vl, qwen2_moe, gpt2, gpt_bigcode, qwen, seed_oss,
	// glm, and glm4 carry attention biases; the other families default to false.
	attnBias := raw.ModelType == "qwen2" || raw.ModelType == "qwen2_5_vl" || raw.ModelType == "qwen2_moe" || raw.ModelType == "gpt2"
	switch raw.ModelType {
	case "gpt_bigcode", "qwen", "seed_oss", "glm", "glm4":
		attnBias = true
	}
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
	if attnBias && (raw.ModelType == "phi3" || raw.ModelType == "internlm2" || raw.ModelType == "mistral" || raw.ModelType == "ministral3" || raw.ModelType == "spark2_5" || raw.ModelType == "glm_ocr" || raw.ModelType == "mixtral" || isGemmaModelType(raw.ModelType) || raw.ModelType == "lfm2" || raw.ModelType == "nemotron_h" || raw.ModelType == "bailing_hybrid") {
		return Llama{}, fmt.Errorf("attention_bias=true is not implemented for %s", raw.ModelType)
	}
	if !attnBias && (raw.ModelType == "qwen2_5_vl" || raw.ModelType == "gpt2" || raw.ModelType == "gpt_bigcode" || raw.ModelType == "qwen") {
		return Llama{}, fmt.Errorf("attention_bias=false is not implemented for %s", raw.ModelType)
	}

	// SmolLM3Config, CohereConfig, Cohere2Config, GPT2Config, Gemma 1-4, Lfm2Config,
	// Ernie4_5Config, Starcoder2Config, GPTBigCodeConfig, and AionInstructConfig
	// default tie_word_embeddings to true; every other supported family defaults
	// to false.
	tieEmbed := raw.ModelType == "smollm3" || raw.ModelType == "cohere" || raw.ModelType == "cohere2" || raw.ModelType == "gpt2" || isGemmaModelType(raw.ModelType) || raw.ModelType == "lfm2"
	switch raw.ModelType {
	case "ernie4_5", "starcoder2", "gpt_bigcode", "aion_instruct":
		tieEmbed = true
	}
	if raw.TieWordEmbeddings != nil {
		tieEmbed = *raw.TieWordEmbeddings
	}

	embMul, attnScale, residMul, logitsScale, err := resolveGraniteScalars(&raw)
	if err != nil {
		return Llama{}, err
	}
	if isGemmaModelType(raw.ModelType) {
		embMul = math.Sqrt(float64(raw.HiddenSize))
		if gemmaRes.attnScale != 0 {
			attnScale = gemmaRes.attnScale
		}
	}
	if raw.ModelType == "olmicro" {
		embMul = olmicro.embedScale
	}
	if attnScale == 0 {
		attnScale = 1.0 / math.Sqrt(float64(headDim))
	}
	var postNormEps float64
	if raw.ModelType == "muse_glimmer" {
		if raw.QKScaleFactor != nil {
			attnScale = *raw.QKScaleFactor / math.Sqrt(float64(headDim))
		}
		if raw.OutputMultiplier != nil {
			logitScale = *raw.OutputMultiplier
		}
		if raw.FinalLogitSoftcapping.Set && raw.FinalLogitSoftcapping.Val != nil {
			gemmaRes.finalLogitSoftcap = *raw.FinalLogitSoftcapping.Val
		}
		if raw.PostNormEps != nil {
			postNormEps = *raw.PostNormEps
		}
	}

	moeCfg, isMoE, err := resolveMoEConfig(&raw)
	if err != nil {
		return Llama{}, err
	}
	if raw.ModelType == "qwen3_next" && raw.IntermediateSize <= 0 {
		for _, m := range isMoE {
			if !m {
				return Llama{}, fmt.Errorf("intermediate_size must be positive when dense layers exist, got %d", raw.IntermediateSize)
			}
		}
	}
	denseInter := raw.IntermediateSize
	if raw.ModelType == "llama4" {
		denseInter = optInt(raw.IntermediateSizeMLP, 16384)
		if denseInter <= 0 {
			return Llama{}, fmt.Errorf("intermediate_size_mlp must be positive, got %d", denseInter)
		}
	} else if raw.ModelType == "lfm2" {
		denseInter, err = resolveLFM2IntermediateSize(&raw)
		if err != nil {
			return Llama{}, err
		}
	} else if raw.ModelType == "granitemoehybrid" && moeCfg.NumExperts == 0 {
		denseInter = moeCfg.SharedExpertIntermediate
	}

	layers, summaryRoPE, queryBeta, queryOrigPos, err := resolveLayers(&raw, headDim, kvHeads, denseInter, layerHeads, isMoE)
	if err != nil {
		return Llama{}, err
	}
	for i := range layers {
		layers[i].RoPE.NTKSeqLen = c12.ntkSeqLen
	}
	if mlaCfg.Enabled() {
		attnScale = mlaAttentionScale(mlaCfg.QKHeadDim(), summaryRoPE)
	}

	tempTuning, tempFloor, tempScale, err := resolveLlama4TempTuning(&raw)
	if err != nil {
		return Llama{}, err
	}

	normPlacement := NormPre
	switch raw.ModelType {
	case "olmo3", "olmo2", "exaone4":
		normPlacement = NormPostOnly
	case "glm_ocr", "glm4", "gemma2", "gemma3", "gemma4", "olmicro", "muse_glimmer":
		normPlacement = NormSandwich
	case "cohere", "cohere2":
		normPlacement = NormParallel
	case "lfm3":
		if lfm3.sandwichNorm {
			normPlacement = NormSandwich
		}
	}
	for i := range layers {
		if raw.ModelType == "olmo_hybrid" && !layers[i].IsDeltaNet {
			layers[i].NormPlacement = NormPostOnly
		} else {
			layers[i].NormPlacement = normPlacement
		}
	}
	qkNorm := QKNormNone
	switch raw.ModelType {
	case "qwen3", "qwen3_vl", "qwen3_vl_moe", "qwen3_moe", "flint", "laguna", "gemma3", "gemma4", "lfm2", "qwen3_next", "qwen3_5", "qwen3_5_moe", "sensenova_loop", "qwen3_asr",
		"exaone4", "aion_instruct", "dots1", "lfm3", "olmicro", "muse_glimmer":
		qkNorm = QKNormPerHead
	case "olmo3", "olmo_hybrid", "olmo2", "olmoe":
		qkNorm = QKNormWhole
	case "hunyuan_v1_dense", "hunyuan_v1_moe":
		qkNorm = QKNormPerHeadPostRoPE
	case "glm4_moe":
		if raw.UseQKNorm != nil && *raw.UseQKNorm {
			qkNorm = QKNormPerHead
		}
	case "llama4":
		if raw.UseQKNorm == nil || *raw.UseQKNorm {
			qkNorm = QKNormL2
		}
	}

	var loopPlan []int
	var mhcCfg SenseNovaMHCConfig
	if raw.ModelType == "sensenova_loop" {
		var err error
		loopPlan, mhcCfg, err = parseSenseNovaLoop(data, raw.NumHiddenLayers)
		if err != nil {
			return Llama{}, err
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
		PostNormEps:           postNormEps,
		NumLoops: func() int {
			if raw.ModelType == "nanbeige" && raw.NumLoops != nil && *raw.NumLoops > 1 {
				return *raw.NumLoops
			}
			return 1
		}(),
		SkipLoopFinalNorm:   raw.ModelType == "nanbeige" && raw.SkipLoopFinalNorm != nil && *raw.SkipLoopFinalNorm,
		LoopPlan:            loopPlan,
		MHC:                 mhcCfg,
		LayerNormEps:        lnEps,
		RopeTheta:           summaryRoPE.Theta,
		RopeType:            summaryRoPE.Type,
		TieWordEmbeddings:   tieEmbed,
		AttentionBias:       attnBias,
		HiddenAct:           hiddenAct,
		AttnOutputGate:      attnOutputGate,
		AttnGateAct:         attnGateAct,
		AttnGateFusedInQ:    raw.ModelType == "qwen3_next" || raw.ModelType == "qwen3_5" || raw.ModelType == "qwen3_5_moe" || raw.ModelType == "sensenova_loop" || raw.ModelType == "minicpm5_moe",
		AttentionSinks:      raw.ModelType == "flint",
		LearnedPosEmbed:     raw.ModelType == "gpt2" || raw.ModelType == "gpt_bigcode",
		NonGatedMLP:         raw.ModelType == "gpt2" || raw.ModelType == "nemotron_h" || raw.ModelType == "gpt_bigcode" || raw.ModelType == "arcee" || raw.ModelType == "starcoder2",
		MLPBias:             mlpBias,
		SingleOpLayers:      raw.ModelType == "nemotron_h",
		EmbeddingMultiplier: embMul,
		EmbedNorm:           raw.ModelType == "olmicro" || raw.ModelType == "muse_glimmer",
		EmbedNormEps: func() float64 {
			if raw.ModelType == "muse_glimmer" {
				return rmsEps
			}
			return olmicro.embedNormEps
		}(),
		AttentionScale:          attnScale,
		ResidualMultiplier:      residMul,
		LogitsScaling:           logitsScale,
		LogitScale:              logitScale,
		AttnLogitSoftcap:        gemmaRes.attnLogitSoftcap,
		FinalLogitSoftcap:       gemmaRes.finalLogitSoftcap,
		VNorm:                   gemmaRes.vNorm,
		HasLayerScalar:          gemmaRes.hasLayerScalar,
		ParallelMoEDense:        gemmaRes.parallelMoEDense,
		HiddenSizePerLayerInput: gemmaRes.hiddenSizePerLayerInput,
		VocabSizePerLayerInput:  gemmaRes.vocabSizePerLayerInput,
		BidirectionalVision:     gemmaRes.bidirectionalVision,
		NormPlacement:           normPlacement,
		QKNorm:                  qkNorm,
		AttnQueryBeta:           queryBeta,
		AttnQueryOrigPos:        queryOrigPos,
		AttnTempTuning:          tempTuning,
		AttnTempFloorScale:      tempFloor,
		AttnTempScale:           tempScale,
		MLA:                     mlaCfg,
		MoE:                     moeCfg,
		ShortConv:               shortConvCfg,
		Mamba2:                  mamba2Cfg,
		DeltaNet:                deltaNetCfg,
		KDA:                     kdaCfg,
		NSA:                     nsaCfg,
		Layers:                  layers,
	}, nil
}
