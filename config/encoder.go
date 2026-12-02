// Hugging Face config.json and sentence-transformers module/pooling parsing for
// bidirectional text encoders (bert, roberta, xlm-roberta, nomic_bert, gte).

package config

import (
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"os"
	"path/filepath"
)

// EncoderPosType identifies how an encoder injects token positions.
type EncoderPosType int

const (
	// EncPosAbsolute adds learned absolute position embeddings before layer 0
	// (BERT, RoBERTa, XLM-R, and absolute-position Nomic/GTE configs).
	EncPosAbsolute EncoderPosType = iota
	// EncPosRoPE rotates Q and K per layer using Rotary Position Embeddings
	// (nomic_bert with rotary_emb_fraction > 0, gte with position_embedding_type="rope").
	EncPosRoPE
)

// EncoderMLPType identifies whether a dense encoder layer uses a plain 2-layer
// MLP or a gated GLU MLP.
type EncoderMLPType int

const (
	// EncMLPDense computes out(act(inter(x))) (BERT, RoBERTa, XLM-R, Nomic dense GELU).
	EncMLPDense EncoderMLPType = iota
	// EncMLPGated computes down(act(gate(x)) * up(x)) (Nomic SwiGLU/GeGLU, GTE GeGLU).
	EncMLPGated
)

// EncoderLayerNormType identifies the normalization layer used in an encoder.
type EncoderLayerNormType int

const (
	// EncNormLayerNorm is standard nn.LayerNorm with weight and bias.
	EncNormLayerNorm EncoderLayerNormType = iota
	// EncNormRMSNorm is RMSNorm without mean subtraction or bias.
	EncNormRMSNorm
)

// PoolingMode identifies how a sentence-transformers encoder reduces per-token
// hidden states (or MLM logits for SPLADE) into a single representation.
type PoolingMode int

const (
	// PoolNone indicates no sentence-transformers pooling module is configured.
	PoolNone PoolingMode = iota
	// PoolMean averages last_hidden_state across all non-padded tokens.
	PoolMean
	// PoolCLS selects the first token's hidden state (index 0) directly.
	PoolCLS
	// PoolSpladeMax applies log(1 + ReLU(mlm_logits)) and max-pools over tokens.
	PoolSpladeMax
)

// String returns a human-readable name for m.
func (m PoolingMode) String() string {
	switch m {
	case PoolNone:
		return "none"
	case PoolMean:
		return "mean"
	case PoolCLS:
		return "cls"
	case PoolSpladeMax:
		return "splade_max"
	default:
		return fmt.Sprintf("PoolingMode(%d)", int(m))
	}
}

// Encoder holds the resolved hyperparameters for a bidirectional encoder
// (bert, roberta, xlm-roberta, nomic_bert, gte) and any sentence-transformers
// pooling / normalization modules declared alongside config.json.
type Encoder struct {
	ModelType     string
	Architectures []string
	VocabSize     int
	HiddenSize    int
	// EmbeddingDim is the projected output width when the backbone ends with a
	// linear output projection (EmbeddingGemma 2); 0 means OutputDim() == HiddenSize.
	EmbeddingDim          int
	NumHiddenLayers       int
	NumAttentionHeads     int
	HeadDim               int
	IntermediateSize      int
	MaxPositionEmbeddings int
	TypeVocabSize         int
	LayerNormEps          float64
	LayerNormType         EncoderLayerNormType
	PreNorm               bool
	HiddenAct             Activation
	PadTokenID            int
	// PositionOffset is 0 for bert/nomic_bert/gte (position IDs 0..L-1) and
	// PadTokenID+1 for roberta / xlm-roberta (where non-pad tokens start at
	// pad_token_id+1).
	PositionOffset    int
	PosType           EncoderPosType
	RopeTheta         float64
	RotaryDim         int     // leading channels of head_dim rotated when PosType == EncPosRoPE
	RopeInterleaved   bool    // GPT-J adjacent pairs (2i,2i+1) when true; NeoX half-split when false
	RopeScalingFactor float64 // Nomic Dynamic NTK scaling factor (0 when unused)
	MaxTrainedPos     int     // Nomic max_trained_positions threshold for Dynamic NTK

	PackQKV     bool // fused Wqkv (nomic_bert) or packed qkv_proj (gte)
	QKVProjBias bool // whether Q/K/V and O projections carry biases
	MLPType     EncoderMLPType
	MLPFC1Bias  bool // whether fc1/fc11/fc12/intermediate carry bias
	MLPFC2Bias  bool // whether fc2/down_proj/output carry bias

	// Sparse MoE settings (nomic-embed-text-v2-moe: layer i is MoE iff
	// MoEEveryNLayers > 0 && i%MoEEveryNLayers == 1).
	NumExperts                int
	MoETopK                   int
	MoEEveryNLayers           int
	MoENormalizeExpertWeights float64 // 0 disables top-k renormalization; p > 0 divides by Lp norm

	TieWordEmbeddings bool
	NumLabels         int
	Pooling           PoolingMode
	Normalize         bool

	// EmbeddingGemma 2 per-layer-input projection width (0 when unused) and
	// per-layer heterogeneous attention/RoPE geometry.
	HiddenSizePerLayerInput int
	Layers                  []EncoderLayerConfig
}

// OutputDim returns the per-token output width of the encoder's last_hidden_state
// (EmbeddingDim when an output projection is present, else HiddenSize).
func (e Encoder) OutputDim() int {
	if e.EmbeddingDim > 0 {
		return e.EmbeddingDim
	}
	return e.HiddenSize
}

// IsMoELayer reports whether layer index layerIdx uses an MoE FFN instead of
// a dense MLP (matching NomicBertEncoder: i % moe_every_n_layers == 1).
func (e Encoder) IsMoELayer(layerIdx int) bool {
	return e.MoEEveryNLayers > 0 && layerIdx%e.MoEEveryNLayers == 1
}

type rawEncoderConfig struct {
	ModelType             string            `json:"model_type"`
	Architectures         []string          `json:"architectures"`
	VocabSize             int               `json:"vocab_size"`
	HiddenSize            int               `json:"hidden_size"`
	NumHiddenLayers       int               `json:"num_hidden_layers"`
	NumAttentionHeads     int               `json:"num_attention_heads"`
	IntermediateSize      int               `json:"intermediate_size"`
	MaxPositionEmbeddings int               `json:"max_position_embeddings"`
	TypeVocabSize         *int              `json:"type_vocab_size"`
	LayerNormEps          *float64          `json:"layer_norm_eps"`
	HiddenAct             string            `json:"hidden_act"`
	PadTokenID            *int              `json:"pad_token_id"`
	PositionEmbeddingType string            `json:"position_embedding_type"`
	IsDecoder             *bool             `json:"is_decoder"`
	AddCrossAttention     *bool             `json:"add_cross_attention"`
	TieWordEmbeddings     *bool             `json:"tie_word_embeddings"`
	NumLabels             *int              `json:"num_labels"`
	ID2Label              map[string]string `json:"id2label"`
}

// LoadEncoderFile reads and parses a Hugging Face encoder config.json from disk.
func LoadEncoderFile(path string) (Encoder, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return Encoder{}, fmt.Errorf("read encoder config %s: %w", path, err)
	}
	cfg, err := ParseEncoder(data)
	if err != nil {
		return Encoder{}, fmt.Errorf("%s: %w", path, err)
	}
	return cfg, nil
}

// LoadEncoderDir loads config.json from dir and, when modules.json is present,
// resolves the sentence-transformers pooling and normalization configuration
// (e.g. 1_Pooling/config.json, 2_Normalize, 1_SpladePooling).
func LoadEncoderDir(dir string) (Encoder, error) {
	cfg, err := LoadEncoderFile(filepath.Join(dir, "config.json"))
	if err != nil {
		return Encoder{}, err
	}
	modulesPath := filepath.Join(dir, "modules.json")
	rawModules, err := os.ReadFile(modulesPath)
	if err != nil {
		if errors.Is(err, os.ErrNotExist) {
			return cfg, nil
		}
		return Encoder{}, fmt.Errorf("read %s: %w", modulesPath, err)
	}
	pooling, normalize, err := parseModulesDir(dir, rawModules, cfg.OutputDim())
	if err != nil {
		return Encoder{}, fmt.Errorf("%s: %w", modulesPath, err)
	}
	cfg.Pooling = pooling
	cfg.Normalize = normalize
	return cfg, nil
}

// ParseEncoder decodes and validates a Hugging Face config.json for supported
// bidirectional encoder families (bert, roberta, xlm-roberta, nomic_bert, gte).
func ParseEncoder(data []byte) (Encoder, error) {
	var head struct {
		ModelType string `json:"model_type"`
	}
	if err := json.Unmarshal(data, &head); err != nil {
		return Encoder{}, fmt.Errorf("parse encoder config JSON: %w", err)
	}

	switch head.ModelType {
	case "bert", "roberta", "xlm-roberta":
		return parseBertFamilyEncoder(data)
	case "nomic_bert":
		return parseNomicBertEncoder(data)
	case "gte":
		return parseGTEEncoder(data)
	case "embedding_gemma2", "embedding_gemma2_text":
		return parseEmbeddingGemma2Encoder(data)
	default:
		return Encoder{}, fmt.Errorf("unsupported encoder model_type %q (supported: bert, roberta, xlm-roberta, nomic_bert, gte, embedding_gemma2)", head.ModelType)
	}
}

func parseBertFamilyEncoder(data []byte) (Encoder, error) {
	var raw rawEncoderConfig
	if err := json.Unmarshal(data, &raw); err != nil {
		return Encoder{}, fmt.Errorf("parse encoder config JSON: %w", err)
	}

	if raw.IsDecoder != nil && *raw.IsDecoder {
		return Encoder{}, fmt.Errorf("is_decoder=true is not implemented for encoder %q", raw.ModelType)
	}
	if raw.AddCrossAttention != nil && *raw.AddCrossAttention {
		return Encoder{}, fmt.Errorf("add_cross_attention=true is not implemented for encoder %q", raw.ModelType)
	}
	if raw.PositionEmbeddingType != "" && raw.PositionEmbeddingType != "absolute" {
		return Encoder{}, fmt.Errorf("position_embedding_type=%q is not implemented (only absolute)", raw.PositionEmbeddingType)
	}
	if raw.HiddenAct != "" && raw.HiddenAct != "gelu" {
		return Encoder{}, fmt.Errorf("hidden_act=%q is not implemented for encoder %q (only gelu)", raw.HiddenAct, raw.ModelType)
	}

	if raw.VocabSize <= 0 {
		return Encoder{}, fmt.Errorf("vocab_size must be positive, got %d", raw.VocabSize)
	}
	if raw.HiddenSize <= 0 {
		return Encoder{}, fmt.Errorf("hidden_size must be positive, got %d", raw.HiddenSize)
	}
	if raw.NumHiddenLayers <= 0 {
		return Encoder{}, fmt.Errorf("num_hidden_layers must be positive, got %d", raw.NumHiddenLayers)
	}
	if raw.NumAttentionHeads <= 0 {
		return Encoder{}, fmt.Errorf("num_attention_heads must be positive, got %d", raw.NumAttentionHeads)
	}
	if raw.HiddenSize%raw.NumAttentionHeads != 0 {
		return Encoder{}, fmt.Errorf("hidden_size (%d) must be divisible by num_attention_heads (%d)", raw.HiddenSize, raw.NumAttentionHeads)
	}
	headDim := raw.HiddenSize / raw.NumAttentionHeads

	if raw.IntermediateSize <= 0 {
		return Encoder{}, fmt.Errorf("intermediate_size must be positive, got %d", raw.IntermediateSize)
	}
	if raw.MaxPositionEmbeddings <= 0 {
		return Encoder{}, fmt.Errorf("max_position_embeddings must be positive, got %d", raw.MaxPositionEmbeddings)
	}

	// HF's BertConfig, RobertaConfig, and XLMRobertaConfig all default
	// type_vocab_size to 2 and layer_norm_eps to 1e-12.
	typeVocabSize := 2
	if raw.TypeVocabSize != nil {
		typeVocabSize = *raw.TypeVocabSize
	}
	if typeVocabSize <= 0 {
		return Encoder{}, fmt.Errorf("type_vocab_size must be positive, got %d", typeVocabSize)
	}

	eps := 1e-12
	if raw.LayerNormEps != nil {
		eps = *raw.LayerNormEps
	}
	if math.IsNaN(eps) || math.IsInf(eps, 0) || eps <= 0 {
		return Encoder{}, fmt.Errorf("layer_norm_eps must be positive, got %g", eps)
	}

	// HF defaults: pad_token_id=0 for BERT; pad_token_id=1 for RoBERTa/XLM-R.
	// RoBERTa and XLM-R offset non-padding position IDs by pad_token_id + 1
	// (matching RobertaEmbeddings.create_position_ids_from_input_ids).
	padTokenID := 0
	if raw.ModelType == "roberta" || raw.ModelType == "xlm-roberta" {
		padTokenID = 1
	}
	if raw.PadTokenID != nil {
		padTokenID = *raw.PadTokenID
	}
	if padTokenID < 0 {
		return Encoder{}, fmt.Errorf("pad_token_id must be non-negative, got %d", padTokenID)
	}
	posOffset := 0
	if raw.ModelType == "roberta" || raw.ModelType == "xlm-roberta" {
		posOffset = padTokenID + 1
		if posOffset >= raw.MaxPositionEmbeddings {
			return Encoder{}, fmt.Errorf("position offset (%d) >= max_position_embeddings (%d)", posOffset, raw.MaxPositionEmbeddings)
		}
	}

	tieEmbed := true
	if raw.TieWordEmbeddings != nil {
		tieEmbed = *raw.TieWordEmbeddings
	}

	// HF PreTrainedConfig derives num_labels from len(id2label) when omitted,
	// falling back to 2.
	numLabels := 2
	if len(raw.ID2Label) > 0 {
		numLabels = len(raw.ID2Label)
	}
	if raw.NumLabels != nil {
		numLabels = *raw.NumLabels
	}
	if numLabels <= 0 {
		return Encoder{}, fmt.Errorf("num_labels must be positive, got %d", numLabels)
	}

	return Encoder{
		ModelType:             raw.ModelType,
		Architectures:         raw.Architectures,
		VocabSize:             raw.VocabSize,
		HiddenSize:            raw.HiddenSize,
		NumHiddenLayers:       raw.NumHiddenLayers,
		NumAttentionHeads:     raw.NumAttentionHeads,
		HeadDim:               headDim,
		IntermediateSize:      raw.IntermediateSize,
		MaxPositionEmbeddings: raw.MaxPositionEmbeddings,
		TypeVocabSize:         typeVocabSize,
		LayerNormEps:          eps,
		LayerNormType:         EncNormLayerNorm,
		HiddenAct:             ActGELU,
		PadTokenID:            padTokenID,
		PositionOffset:        posOffset,
		PosType:               EncPosAbsolute,
		QKVProjBias:           true,
		MLPType:               EncMLPDense,
		MLPFC1Bias:            true,
		MLPFC2Bias:            true,
		TieWordEmbeddings:     tieEmbed,
		NumLabels:             numLabels,
	}, nil
}
