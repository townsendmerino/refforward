// Whisper encoder-decoder ASR model (WhisperConfig, WhisperEncoder,
// WhisperDecoder, WhisperForConditionalGeneration in HF modeling_whisper.py).

package audio

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"slices"

	"github.com/townsendmerino/refforward/safetensors"
)

// WhisperConfig holds the resolved hyperparameters for a Whisper checkpoint.
type WhisperConfig struct {
	VocabSize             int
	NumMelBins            int
	DModel                int
	EncoderLayers         int
	EncoderAttentionHeads int
	EncoderFFNDim         int
	DecoderLayers         int
	DecoderAttentionHeads int
	DecoderFFNDim         int
	MaxSourcePositions    int
	MaxTargetPositions    int
	ActivationFunction    string
	DecoderStartTokenID   int
	TieWordEmbeddings     bool
}

type rawWhisperConfig struct {
	ModelType             string `json:"model_type"`
	VocabSize             *int   `json:"vocab_size"`
	NumMelBins            *int   `json:"num_mel_bins"`
	DModel                *int   `json:"d_model"`
	EncoderLayers         *int   `json:"encoder_layers"`
	EncoderAttentionHeads *int   `json:"encoder_attention_heads"`
	EncoderFFNDim         *int   `json:"encoder_ffn_dim"`
	DecoderLayers         *int   `json:"decoder_layers"`
	DecoderAttentionHeads *int   `json:"decoder_attention_heads"`
	DecoderFFNDim         *int   `json:"decoder_ffn_dim"`
	MaxSourcePositions    *int   `json:"max_source_positions"`
	MaxTargetPositions    *int   `json:"max_target_positions"`
	ActivationFunction    string `json:"activation_function"`
	DecoderStartTokenID   *int   `json:"decoder_start_token_id"`
	TieWordEmbeddings     *bool  `json:"tie_word_embeddings"`
	UseWeightedLayerSum   bool   `json:"use_weighted_layer_sum"`
}

func optInt(p *int, def int) int {
	if p == nil {
		return def
	}
	return *p
}

// ParseWhisperConfig parses and validates a Whisper config.json.
func ParseWhisperConfig(data []byte) (WhisperConfig, error) {
	var raw rawWhisperConfig
	if err := json.Unmarshal(data, &raw); err != nil {
		return WhisperConfig{}, fmt.Errorf("parse whisper config.json: %w", err)
	}
	if raw.ModelType != "whisper" {
		return WhisperConfig{}, fmt.Errorf("unsupported model_type %q (want \"whisper\")", raw.ModelType)
	}
	if raw.UseWeightedLayerSum {
		return WhisperConfig{}, fmt.Errorf("use_weighted_layer_sum=true (WhisperForAudioClassification) is not implemented")
	}

	act := raw.ActivationFunction
	if act == "" {
		act = "gelu"
	}
	if err := validateActivation(act); err != nil {
		return WhisperConfig{}, err
	}

	tie := true
	if raw.TieWordEmbeddings != nil {
		tie = *raw.TieWordEmbeddings
	}

	cfg := WhisperConfig{
		VocabSize:             optInt(raw.VocabSize, 51865),
		NumMelBins:            optInt(raw.NumMelBins, 80),
		DModel:                optInt(raw.DModel, 384),
		EncoderLayers:         optInt(raw.EncoderLayers, 4),
		EncoderAttentionHeads: optInt(raw.EncoderAttentionHeads, 6),
		EncoderFFNDim:         optInt(raw.EncoderFFNDim, 1536),
		DecoderLayers:         optInt(raw.DecoderLayers, 4),
		DecoderAttentionHeads: optInt(raw.DecoderAttentionHeads, 6),
		DecoderFFNDim:         optInt(raw.DecoderFFNDim, 1536),
		MaxSourcePositions:    optInt(raw.MaxSourcePositions, 1500),
		MaxTargetPositions:    optInt(raw.MaxTargetPositions, 448),
		ActivationFunction:    act,
		DecoderStartTokenID:   optInt(raw.DecoderStartTokenID, 50257),
		TieWordEmbeddings:     tie,
	}

	if err := cfg.validate(); err != nil {
		return WhisperConfig{}, err
	}
	return cfg, nil
}

func (c WhisperConfig) validate() error {
	switch {
	case c.VocabSize <= 0:
		return fmt.Errorf("vocab_size must be positive, got %d", c.VocabSize)
	case c.NumMelBins <= 0:
		return fmt.Errorf("num_mel_bins must be positive, got %d", c.NumMelBins)
	case c.DModel <= 0:
		return fmt.Errorf("d_model must be positive, got %d", c.DModel)
	case c.EncoderLayers <= 0:
		return fmt.Errorf("encoder_layers must be positive, got %d", c.EncoderLayers)
	case c.EncoderAttentionHeads <= 0 || c.DModel%c.EncoderAttentionHeads != 0:
		return fmt.Errorf("d_model (%d) must be divisible by positive encoder_attention_heads (%d)", c.DModel, c.EncoderAttentionHeads)
	case c.EncoderFFNDim <= 0:
		return fmt.Errorf("encoder_ffn_dim must be positive, got %d", c.EncoderFFNDim)
	case c.DecoderLayers < 0:
		return fmt.Errorf("decoder_layers must be non-negative, got %d", c.DecoderLayers)
	case c.DecoderLayers > 0 && (c.DecoderAttentionHeads <= 0 || c.DModel%c.DecoderAttentionHeads != 0):
		return fmt.Errorf("d_model (%d) must be divisible by positive decoder_attention_heads (%d)", c.DModel, c.DecoderAttentionHeads)
	case c.DecoderLayers > 0 && c.DecoderFFNDim <= 0:
		return fmt.Errorf("decoder_ffn_dim must be positive, got %d", c.DecoderFFNDim)
	case c.MaxSourcePositions <= 0:
		return fmt.Errorf("max_source_positions must be positive, got %d", c.MaxSourcePositions)
	case c.MaxTargetPositions <= 0:
		return fmt.Errorf("max_target_positions must be positive, got %d", c.MaxTargetPositions)
	case c.DecoderStartTokenID < 0 || c.DecoderStartTokenID >= c.VocabSize:
		return fmt.Errorf("decoder_start_token_id %d out of range [0, %d)", c.DecoderStartTokenID, c.VocabSize)
	default:
		return nil
	}
}

type whisperDecoderLayer struct {
	selfAttnLNWeight []float64
	selfAttnLNBias   []float64
	selfAttn         mhaWeights
	encAttnLNWeight  []float64
	encAttnLNBias    []float64
	encAttn          mhaWeights
	finalLNWeight    []float64
	finalLNBias      []float64
	fc1Weight        weightMatrix
	fc1Bias          []float64
	fc2Weight        weightMatrix
	fc2Bias          []float64
}

// WhisperModel holds a loaded Whisper encoder-decoder checkpoint backed by a
// memory-mapped safetensors.Store. Call Close when done.
type WhisperModel struct {
	cfg           WhisperConfig
	store         *safetensors.Store
	encoder       *conv1dEncoder
	embedTokens   safetensors.View
	decEmbedPos   [][]float64
	decoderLayers []whisperDecoderLayer
	decLayerNormW []float64
	decLayerNormB []float64
	projOutWeight weightMatrix
	hasDecoder    bool
}

// LoadWhisper loads a Whisper checkpoint directory containing config.json and
// safetensors weights.
func LoadWhisper(dir string) (*WhisperModel, error) {
	cfgRaw, err := os.ReadFile(filepath.Join(dir, "config.json"))
	if err != nil {
		return nil, fmt.Errorf("read config.json: %w", err)
	}
	cfg, err := ParseWhisperConfig(cfgRaw)
	if err != nil {
		return nil, err
	}
	store, err := safetensors.OpenDir(dir)
	if err != nil {
		return nil, fmt.Errorf("open safetensors: %w", err)
	}
	ok := false
	defer func() {
		if !ok {
			_ = store.Close()
		}
	}()

	pfx := ""
	if store.Has("model.encoder.conv1.weight") {
		pfx = "model."
	}

	enc, err := loadConv1dEncoder(store, pfx+"encoder.", conv1dEncoderSpec{
		numMelBins:         cfg.NumMelBins,
		embedDim:           cfg.DModel,
		numLayers:          cfg.EncoderLayers,
		numHeads:           cfg.EncoderAttentionHeads,
		ffnDim:             cfg.EncoderFFNDim,
		maxSourcePositions: cfg.MaxSourcePositions,
		activation:         cfg.ActivationFunction,
	})
	if err != nil {
		return nil, err
	}

	m := &WhisperModel{
		cfg:     cfg,
		store:   store,
		encoder: enc,
	}

	if cfg.DecoderLayers > 0 && store.Has(pfx+"decoder.embed_tokens.weight") {
		if err := m.loadDecoder(store, pfx); err != nil {
			return nil, err
		}
		m.hasDecoder = true
	}

	ok = true
	return m, nil
}

func (m *WhisperModel) loadDecoder(store *safetensors.Store, pfx string) error {
	c := m.cfg
	dpfx := pfx + "decoder."
	var err error

	if m.embedTokens, err = viewTensor(store, dpfx+"embed_tokens.weight", c.VocabSize, c.DModel); err != nil {
		return err
	}
	if m.decEmbedPos, err = readMatrix2D(store, dpfx+"embed_positions.weight", c.MaxTargetPositions, c.DModel); err != nil {
		return err
	}

	m.decoderLayers = make([]whisperDecoderLayer, c.DecoderLayers)
	for i := range c.DecoderLayers {
		lpfx := fmt.Sprintf("%slayers.%d.", dpfx, i)
		dl := &m.decoderLayers[i]
		if dl.selfAttnLNWeight, err = readTensor(store, lpfx+"self_attn_layer_norm.weight", c.DModel); err != nil {
			return err
		}
		if dl.selfAttnLNBias, err = readTensor(store, lpfx+"self_attn_layer_norm.bias", c.DModel); err != nil {
			return err
		}
		if dl.selfAttn, err = loadMHAWeights(store, lpfx+"self_attn.", c.DModel, c.DecoderAttentionHeads, false, true); err != nil {
			return err
		}
		if dl.encAttnLNWeight, err = readTensor(store, lpfx+"encoder_attn_layer_norm.weight", c.DModel); err != nil {
			return err
		}
		if dl.encAttnLNBias, err = readTensor(store, lpfx+"encoder_attn_layer_norm.bias", c.DModel); err != nil {
			return err
		}
		if dl.encAttn, err = loadMHAWeights(store, lpfx+"encoder_attn.", c.DModel, c.DecoderAttentionHeads, false, true); err != nil {
			return err
		}
		if dl.finalLNWeight, err = readTensor(store, lpfx+"final_layer_norm.weight", c.DModel); err != nil {
			return err
		}
		if dl.finalLNBias, err = readTensor(store, lpfx+"final_layer_norm.bias", c.DModel); err != nil {
			return err
		}
		v, err := viewTensor(store, lpfx+"fc1.weight", c.DecoderFFNDim, c.DModel)
		if err != nil {
			return err
		}
		dl.fc1Weight = contigMatrix(v)
		if dl.fc1Bias, err = readTensor(store, lpfx+"fc1.bias", c.DecoderFFNDim); err != nil {
			return err
		}
		if v, err = viewTensor(store, lpfx+"fc2.weight", c.DModel, c.DecoderFFNDim); err != nil {
			return err
		}
		dl.fc2Weight = contigMatrix(v)
		if dl.fc2Bias, err = readTensor(store, lpfx+"fc2.bias", c.DModel); err != nil {
			return err
		}
	}

	if m.decLayerNormW, err = readTensor(store, dpfx+"layer_norm.weight", c.DModel); err != nil {
		return err
	}
	if m.decLayerNormB, err = readTensor(store, dpfx+"layer_norm.bias", c.DModel); err != nil {
		return err
	}

	if c.TieWordEmbeddings && !store.Has("proj_out.weight") {
		m.projOutWeight = contigMatrix(m.embedTokens)
	} else {
		v, err := viewTensor(store, "proj_out.weight", c.VocabSize, c.DModel)
		if err != nil {
			return err
		}
		m.projOutWeight = contigMatrix(v)
	}
	return nil
}

// Config returns the resolved WhisperConfig.
func (m *WhisperModel) Config() WhisperConfig {
	return m.cfg
}

// Close releases the underlying safetensors memory mappings.
func (m *WhisperModel) Close() error {
	if m == nil || m.store == nil {
		return nil
	}
	return m.store.Close()
}

// Encode runs WhisperEncoder on log-mel features of shape
// [num_mel_bins][2*max_source_positions], returning encoder hidden states of
// shape [max_source_positions][d_model].
func (m *WhisperModel) Encode(features [][]float64) ([][]float64, error) {
	return m.encoder.encode(features)
}

// DecodeHidden runs WhisperDecoder on decoderInputIDs conditioned on
// encoderStates ([encLen][d_model]), returning the post-layer_norm hidden
// states of shape [len(decoderInputIDs)][d_model].
func (m *WhisperModel) DecodeHidden(decoderInputIDs []int, encoderStates [][]float64) ([][]float64, error) {
	if !m.hasDecoder {
		return nil, fmt.Errorf("whisper model has no decoder weights")
	}
	c := m.cfg
	seqLen := len(decoderInputIDs)
	if seqLen == 0 {
		return nil, fmt.Errorf("decoderInputIDs must be non-empty")
	}
	if seqLen > c.MaxTargetPositions {
		return nil, fmt.Errorf("decoderInputIDs length %d exceeds max_target_positions %d", seqLen, c.MaxTargetPositions)
	}
	if len(encoderStates) == 0 {
		return nil, fmt.Errorf("encoderStates must be non-empty")
	}
	for i, row := range encoderStates {
		if len(row) != c.DModel {
			return nil, fmt.Errorf("encoderStates[%d] width = %d, want %d", i, len(row), c.DModel)
		}
	}

	h := make([][]float64, seqLen)
	for pos, id := range decoderInputIDs {
		if id < 0 || id >= c.VocabSize {
			return nil, fmt.Errorf("decoderInputIDs[%d] = %d out of range [0, %d)", pos, id, c.VocabSize)
		}
		row := make([]float64, c.DModel)
		if err := m.embedTokens.DecodeFloat64(row, id*c.DModel); err != nil {
			return nil, fmt.Errorf("embed token %d: %w", id, err)
		}
		posEmb := m.decEmbedPos[pos]
		for d := range c.DModel {
			row[d] += posEmb[d]
		}
		h[pos] = row
	}

	causalRange := func(pos int) (int, int) { return 0, pos + 1 }
	encRange := func(int) (int, int) { return 0, len(encoderStates) }

	for i := range m.decoderLayers {
		dl := &m.decoderLayers[i]

		normed := layerNormBatch(h, dl.selfAttnLNWeight, dl.selfAttnLNBias, defaultLayerNormEps)
		selfOut := evalMHA(normed, normed, &dl.selfAttn, causalRange)
		h = addResidual(h, selfOut)

		normed = layerNormBatch(h, dl.encAttnLNWeight, dl.encAttnLNBias, defaultLayerNormEps)
		crossOut := evalMHA(normed, encoderStates, &dl.encAttn, encRange)
		h = addResidual(h, crossOut)

		normed = layerNormBatch(h, dl.finalLNWeight, dl.finalLNBias, defaultLayerNormEps)
		ffnOut := evalFFN(normed, dl.fc1Weight, dl.fc1Bias, dl.fc2Weight, dl.fc2Bias, c.DModel, c.DecoderFFNDim, c.ActivationFunction)
		h = addResidual(h, ffnOut)
	}

	return layerNormBatch(h, m.decLayerNormW, m.decLayerNormB, defaultLayerNormEps), nil
}

// DecodeLogits runs WhisperDecoder followed by proj_out, returning
// [len(decoderInputIDs)][vocab_size] logits.
func (m *WhisperModel) DecodeLogits(decoderInputIDs []int, encoderStates [][]float64) ([][]float64, error) {
	h, err := m.DecodeHidden(decoderInputIDs, encoderStates)
	if err != nil {
		return nil, err
	}
	return linearBatch(h, m.projOutWeight, nil, m.cfg.VocabSize, m.cfg.DModel), nil
}

// GreedyContinue runs nNew unconstrained greedy decoding steps starting from
// promptIDs (defaulting to [cfg.DecoderStartTokenID] when promptIDs is empty),
// returning the nNew generated token IDs.
func (m *WhisperModel) GreedyContinue(promptIDs []int, encoderStates [][]float64, nNew int) ([]int, error) {
	if nNew < 0 {
		return nil, fmt.Errorf("nNew must be non-negative, got %d", nNew)
	}
	ids := slices.Clone(promptIDs)
	if len(ids) == 0 {
		ids = []int{m.cfg.DecoderStartTokenID}
	}
	gen := make([]int, 0, nNew)
	for range nNew {
		logits, err := m.DecodeLogits(ids, encoderStates)
		if err != nil {
			return nil, err
		}
		nextID := Argmax(logits[len(logits)-1])
		ids = append(ids, nextID)
		gen = append(gen, nextID)
	}
	return gen, nil
}
