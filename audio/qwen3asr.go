// Qwen3-ASR audio encoder and multimodal projector (Qwen3ASREncoderConfig,
// Qwen3ASREncoder, Qwen3ASRMultiModalProjector in HF modeling_qwen3_asr.py).
// Encoder transformer layers reuse encoderLayer / evalEncoderLayer.

package audio

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"

	"github.com/townsendmerino/refforward/safetensors"
)

// Qwen3ASRConfig holds the resolved hyperparameters for Qwen3-ASR's audio
// tower and multimodal projector.
type Qwen3ASRConfig struct {
	NumMelBins            int
	EncoderLayers         int
	EncoderAttentionHeads int
	EncoderFFNDim         int
	DModel                int
	ActivationFunction    string
	NWindow               int
	NWindowInfer          int
	DownsampleHiddenSize  int
	MaxPositionEmbeddings int
	OutputDim             int
}

type rawQwen3ASREncoderConfig struct {
	ModelType             string `json:"model_type"`
	NumMelBins            *int   `json:"num_mel_bins"`
	EncoderLayers         *int   `json:"encoder_layers"`
	EncoderAttentionHeads *int   `json:"encoder_attention_heads"`
	EncoderFFNDim         *int   `json:"encoder_ffn_dim"`
	DModel                *int   `json:"d_model"`
	ActivationFunction    string `json:"activation_function"`
	NWindow               *int   `json:"n_window"`
	NWindowInfer          *int   `json:"n_window_infer"`
	DownsampleHiddenSize  *int   `json:"downsample_hidden_size"`
	MaxPositionEmbeddings *int   `json:"max_position_embeddings"`
	OutputDim             *int   `json:"output_dim"`
}

type rawQwen3ASRThinkerConfig struct {
	AudioConfig *rawQwen3ASREncoderConfig `json:"audio_config"`
}

type rawQwen3ASRConfig struct {
	ModelType     string                    `json:"model_type"`
	AudioConfig   *rawQwen3ASREncoderConfig `json:"audio_config"`
	ThinkerConfig *rawQwen3ASRThinkerConfig `json:"thinker_config"`
}

// ParseQwen3ASRConfig parses and validates the audio-tower fields of a
// Qwen3-ASR config.json, accepting both the released nested thinker_config
// layout and HF's top-level audio_config layout.
func ParseQwen3ASRConfig(data []byte) (Qwen3ASRConfig, error) {
	var raw rawQwen3ASRConfig
	if err := json.Unmarshal(data, &raw); err != nil {
		return Qwen3ASRConfig{}, fmt.Errorf("parse qwen3_asr config.json: %w", err)
	}
	if raw.ModelType != "qwen3_asr" && raw.ModelType != "qwen3_asr_thinker" && raw.ModelType != "qwen3_asr_encoder" {
		return Qwen3ASRConfig{}, fmt.Errorf("unsupported model_type %q (want \"qwen3_asr\")", raw.ModelType)
	}

	var ac *rawQwen3ASREncoderConfig
	switch {
	case raw.ModelType == "qwen3_asr_encoder":
		var encOnly rawQwen3ASREncoderConfig
		if err := json.Unmarshal(data, &encOnly); err != nil {
			return Qwen3ASRConfig{}, fmt.Errorf("parse qwen3_asr_encoder config.json: %w", err)
		}
		ac = &encOnly
	case raw.ThinkerConfig != nil && raw.ThinkerConfig.AudioConfig != nil:
		ac = raw.ThinkerConfig.AudioConfig
	case raw.AudioConfig != nil:
		ac = raw.AudioConfig
	default:
		ac = &rawQwen3ASREncoderConfig{}
	}
	if ac.ModelType != "" && ac.ModelType != "qwen3_asr_encoder" {
		return Qwen3ASRConfig{}, fmt.Errorf("unsupported audio_config.model_type %q (want \"qwen3_asr_encoder\")", ac.ModelType)
	}

	act := ac.ActivationFunction
	if act == "" {
		act = "gelu"
	}
	if err := validateActivation(act); err != nil {
		return Qwen3ASRConfig{}, err
	}

	cfg := Qwen3ASRConfig{
		NumMelBins:            optInt(ac.NumMelBins, 128),
		EncoderLayers:         optInt(ac.EncoderLayers, 24),
		EncoderAttentionHeads: optInt(ac.EncoderAttentionHeads, 16),
		EncoderFFNDim:         optInt(ac.EncoderFFNDim, 4096),
		DModel:                optInt(ac.DModel, 1024),
		ActivationFunction:    act,
		NWindow:               optInt(ac.NWindow, 50),
		NWindowInfer:          optInt(ac.NWindowInfer, 800),
		DownsampleHiddenSize:  optInt(ac.DownsampleHiddenSize, 480),
		MaxPositionEmbeddings: optInt(ac.MaxPositionEmbeddings, 13),
		OutputDim:             optInt(ac.OutputDim, 3584),
	}
	if err := cfg.validate(); err != nil {
		return Qwen3ASRConfig{}, err
	}
	return cfg, nil
}

func (c Qwen3ASRConfig) validate() error {
	chunkLen := c.NWindow * 2
	switch {
	case c.NumMelBins <= 0:
		return fmt.Errorf("num_mel_bins must be positive, got %d", c.NumMelBins)
	case c.EncoderLayers <= 0:
		return fmt.Errorf("encoder_layers must be positive, got %d", c.EncoderLayers)
	case c.DModel <= 0 || c.DModel%2 != 0 || c.DModel < 4:
		return fmt.Errorf("d_model must be an even integer >= 4 for sinusoidal positions, got %d", c.DModel)
	case c.EncoderAttentionHeads <= 0 || c.DModel%c.EncoderAttentionHeads != 0:
		return fmt.Errorf("d_model (%d) must be divisible by positive encoder_attention_heads (%d)", c.DModel, c.EncoderAttentionHeads)
	case c.EncoderFFNDim <= 0:
		return fmt.Errorf("encoder_ffn_dim must be positive, got %d", c.EncoderFFNDim)
	case c.NWindow <= 0:
		return fmt.Errorf("n_window must be positive, got %d", c.NWindow)
	case c.NWindowInfer <= 0 || c.NWindowInfer%chunkLen != 0:
		return fmt.Errorf("n_window_infer (%d) must be a positive multiple of 2*n_window (%d)", c.NWindowInfer, chunkLen)
	case c.DownsampleHiddenSize <= 0:
		return fmt.Errorf("downsample_hidden_size must be positive, got %d", c.DownsampleHiddenSize)
	case c.MaxPositionEmbeddings < qwen3PostCNNLen(chunkLen):
		return fmt.Errorf("max_position_embeddings (%d) < post-CNN chunk length (%d)", c.MaxPositionEmbeddings, qwen3PostCNNLen(chunkLen))
	case c.OutputDim <= 0:
		return fmt.Errorf("output_dim must be positive, got %d", c.OutputDim)
	default:
		return nil
	}
}

// qwen3PostCNNLen returns the output length after three (k=3, s=2, p=1)
// convolutions, matching HF Qwen3ASREncoder._post_cnn_length: zero stays zero.
func qwen3PostCNNLen(n int) int {
	for range 3 {
		if n <= 0 {
			return 0
		}
		n = (n-1)/2 + 1
	}
	return n
}

// Qwen3ASRAudioModel holds the loaded Qwen3-ASR audio tower and multimodal
// projector backed by a memory-mapped safetensors.Store. Call Close when done.
type Qwen3ASRAudioModel struct {
	cfg       Qwen3ASRConfig
	store     *safetensors.Store
	conv2d1W  []float64 // [dsHid, 1, 3, 3]
	conv2d1B  []float64 // [dsHid]
	conv2d2W  []float64 // [dsHid, dsHid, 3, 3]
	conv2d2B  []float64 // [dsHid]
	conv2d3W  []float64 // [dsHid, dsHid, 3, 3]
	conv2d3B  []float64 // [dsHid]
	convOutW  weightMatrix
	convOutIn int
	posEmb    [][]float64 // [maxPos][dModel]
	layers    []encoderLayer
	lnPostW   []float64
	lnPostB   []float64
	proj1W    weightMatrix
	proj1B    []float64
	proj2W    weightMatrix
	proj2B    []float64
	hasProj   bool
}

// LoadQwen3ASRAudio loads Qwen3-ASR's audio tower (and projector when present)
// from a checkpoint directory. Both the released thinker.audio_tower.{*,proj1,proj2}
// layout and HF's model.audio_tower.* + model.multi_modal_projector.linear_{1,2}.*
// layout are supported.
func LoadQwen3ASRAudio(dir string) (*Qwen3ASRAudioModel, error) {
	cfgRaw, err := os.ReadFile(filepath.Join(dir, "config.json"))
	if err != nil {
		return nil, fmt.Errorf("read config.json: %w", err)
	}
	cfg, err := ParseQwen3ASRConfig(cfgRaw)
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

	var towerPfx string
	switch {
	case store.Has("thinker.audio_tower.conv2d1.weight"):
		towerPfx = "thinker.audio_tower."
	case store.Has("model.audio_tower.conv2d1.weight"):
		towerPfx = "model.audio_tower."
	case store.Has("audio_tower.conv2d1.weight"):
		towerPfx = "audio_tower."
	default:
		towerPfx = ""
	}

	ds := cfg.DownsampleHiddenSize
	freqAfter := qwen3PostCNNLen(cfg.NumMelBins)
	convOutIn := ds * freqAfter

	m := &Qwen3ASRAudioModel{
		cfg:       cfg,
		store:     store,
		convOutIn: convOutIn,
	}

	if m.conv2d1W, err = readTensor(store, towerPfx+"conv2d1.weight", ds, 1, 3, 3); err != nil {
		return nil, err
	}
	if m.conv2d1B, err = readTensor(store, towerPfx+"conv2d1.bias", ds); err != nil {
		return nil, err
	}
	if m.conv2d2W, err = readTensor(store, towerPfx+"conv2d2.weight", ds, ds, 3, 3); err != nil {
		return nil, err
	}
	if m.conv2d2B, err = readTensor(store, towerPfx+"conv2d2.bias", ds); err != nil {
		return nil, err
	}
	if m.conv2d3W, err = readTensor(store, towerPfx+"conv2d3.weight", ds, ds, 3, 3); err != nil {
		return nil, err
	}
	if m.conv2d3B, err = readTensor(store, towerPfx+"conv2d3.bias", ds); err != nil {
		return nil, err
	}
	v, err := viewTensor(store, towerPfx+"conv_out.weight", cfg.DModel, convOutIn)
	if err != nil {
		return nil, err
	}
	m.convOutW = contigMatrix(v)

	if m.posEmb, err = Sinusoids(cfg.MaxPositionEmbeddings, cfg.DModel, 10000); err != nil {
		return nil, err
	}

	m.layers = make([]encoderLayer, cfg.EncoderLayers)
	for i := range cfg.EncoderLayers {
		lpfx := fmt.Sprintf("%slayers.%d.", towerPfx, i)
		m.layers[i], err = loadEncoderLayer(store, lpfx, cfg.DModel, cfg.EncoderAttentionHeads, cfg.EncoderFFNDim, true, false, cfg.ActivationFunction)
		if err != nil {
			return nil, err
		}
	}

	if m.lnPostW, err = readTensor(store, towerPfx+"ln_post.weight", cfg.DModel); err != nil {
		return nil, err
	}
	if m.lnPostB, err = readTensor(store, towerPfx+"ln_post.bias", cfg.DModel); err != nil {
		return nil, err
	}

	var p1Pfx, p2Pfx string
	switch {
	case store.Has(towerPfx + "proj1.weight"):
		p1Pfx, p2Pfx = towerPfx+"proj1.", towerPfx+"proj2."
	case store.Has("model.multi_modal_projector.linear_1.weight"):
		p1Pfx, p2Pfx = "model.multi_modal_projector.linear_1.", "model.multi_modal_projector.linear_2."
	case store.Has("multi_modal_projector.linear_1.weight"):
		p1Pfx, p2Pfx = "multi_modal_projector.linear_1.", "multi_modal_projector.linear_2."
	}
	if p1Pfx != "" {
		if v, err = viewTensor(store, p1Pfx+"weight", cfg.DModel, cfg.DModel); err != nil {
			return nil, err
		}
		m.proj1W = contigMatrix(v)
		if m.proj1B, err = readTensor(store, p1Pfx+"bias", cfg.DModel); err != nil {
			return nil, err
		}
		if v, err = viewTensor(store, p2Pfx+"weight", cfg.OutputDim, cfg.DModel); err != nil {
			return nil, err
		}
		m.proj2W = contigMatrix(v)
		if m.proj2B, err = readTensor(store, p2Pfx+"bias", cfg.OutputDim); err != nil {
			return nil, err
		}
		m.hasProj = true
	}

	ok = true
	return m, nil
}

// Config returns the resolved Qwen3ASRConfig.
func (m *Qwen3ASRAudioModel) Config() Qwen3ASRConfig {
	return m.cfg
}

// Close releases the underlying safetensors memory mappings.
func (m *Qwen3ASRAudioModel) Close() error {
	if m == nil || m.store == nil {
		return nil
	}
	return m.store.Close()
}

// Encode runs Qwen3ASREncoder on log-mel features ([num_mel_bins][paddedLen])
// and optional right-padded boolean mask (len == paddedLen; nil means all
// frames are valid). Returns packed encoder hidden states [tokens][d_model].
func (m *Qwen3ASRAudioModel) Encode(features [][]float64, mask []bool) ([][]float64, error) {
	c := m.cfg
	if len(features) != c.NumMelBins {
		return nil, fmt.Errorf("input_features mel bins = %d, want %d", len(features), c.NumMelBins)
	}
	paddedLen := len(features[0])
	chunkLen := c.NWindow * 2
	if paddedLen == 0 || paddedLen%chunkLen != 0 {
		return nil, fmt.Errorf("padded_feature_length (%d) must be a positive multiple of 2*n_window (%d)", paddedLen, chunkLen)
	}
	for b, row := range features {
		if len(row) != paddedLen {
			return nil, fmt.Errorf("input_features[%d] length = %d, want %d", b, len(row), paddedLen)
		}
	}
	if mask != nil && len(mask) != paddedLen {
		return nil, fmt.Errorf("input_features_mask length = %d, want %d", len(mask), paddedLen)
	}

	numChunks := paddedLen / chunkLen
	chunkValidLens := make([]int, numChunks)
	totalValid := 0
	seenPad := false
	for ck := range numChunks {
		base := ck * chunkLen
		valid := 0
		for t := range chunkLen {
			isValid := mask == nil || mask[base+t]
			if !isValid {
				seenPad = true
			} else {
				if seenPad {
					return nil, fmt.Errorf("input_features_mask must be right-padded (found valid frame at %d after padding)", base+t)
				}
				valid++
			}
		}
		chunkValidLens[ck] = valid
		totalValid += valid
	}
	if totalValid == 0 {
		return nil, fmt.Errorf("input_features_mask has 0 valid frames")
	}

	chunkPostLens := make([]int, numChunks)
	maxPostLen := 0
	totalTokens := 0
	for ck, v := range chunkValidLens {
		pl := qwen3PostCNNLen(v)
		chunkPostLens[ck] = pl
		maxPostLen = max(maxPostLen, pl)
		totalTokens += pl
	}

	// Process each chunk independently through the 3x Conv2d(k=3,s=2,p=1)+GELU
	// stack, conv_out linear projection, and per-chunk sinusoidal positions,
	// then pack only valid post-CNN positions.
	ds := c.DownsampleHiddenSize
	hidden := make([][]float64, 0, totalTokens)
	for ck := range numChunks {
		if chunkPostLens[ck] == 0 {
			continue
		}
		chunk := make([][]float64, c.NumMelBins)
		colStart := ck * chunkLen
		for b := range c.NumMelBins {
			chunk[b] = features[b][colStart : colStart+chunkLen]
		}
		c1 := conv2d([][][]float64{chunk}, m.conv2d1W, m.conv2d1B, ds, 1, 3, 3, 2, 2, 1, 1)
		applyGELU3D(c1)
		c2 := conv2d(c1, m.conv2d2W, m.conv2d2B, ds, ds, 3, 3, 2, 2, 1, 1)
		applyGELU3D(c2)
		c3 := conv2d(c2, m.conv2d3W, m.conv2d3B, ds, ds, 3, 3, 2, 2, 1, 1)
		applyGELU3D(c3)

		freqBins := len(c3[0])
		timeSteps := len(c3[0][0])
		// Permute [ds][freqBins][timeSteps] -> [timeSteps][ds*freqBins].
		flatChunk := make([][]float64, timeSteps)
		for t := range timeSteps {
			row := make([]float64, ds*freqBins)
			for ch := range ds {
				plane := c3[ch]
				chOff := ch * freqBins
				for f := range freqBins {
					row[chOff+f] = plane[f][t]
				}
			}
			flatChunk[t] = row
		}
		projected := linearBatch(flatChunk, m.convOutW, nil, c.DModel, m.convOutIn)
		for t := range chunkPostLens[ck] {
			row := projected[t]
			pe := m.posEmb[t]
			for d := range c.DModel {
				row[d] += pe[d]
			}
			hidden = append(hidden, row)
		}
	}

	// Build windowed block-diagonal attention ranges from cu_seqlens.
	nWindowRatio := c.NWindowInfer / chunkLen
	windowAfterCNN := maxPostLen * nWindowRatio
	winStart := make([]int, totalTokens)
	winEnd := make([]int, totalTokens)
	for pos := 0; pos < totalTokens; pos += windowAfterCNN {
		end := min(pos+windowAfterCNN, totalTokens)
		for i := pos; i < end; i++ {
			winStart[i] = pos
			winEnd[i] = end
		}
	}
	keyRange := func(pos int) (int, int) { return winStart[pos], winEnd[pos] }

	for i := range m.layers {
		hidden = evalEncoderLayer(hidden, &m.layers[i], keyRange)
	}
	return layerNormBatch(hidden, m.lnPostW, m.lnPostB, defaultLayerNormEps), nil
}

// Project runs Qwen3ASRMultiModalProjector (proj1/linear_1 -> act ->
// proj2/linear_2) on encoder hidden states of shape [tokens][d_model],
// returning [tokens][output_dim].
func (m *Qwen3ASRAudioModel) Project(towerStates [][]float64) ([][]float64, error) {
	if !m.hasProj {
		return nil, fmt.Errorf("qwen3_asr model has no multimodal projector weights")
	}
	c := m.cfg
	for i, row := range towerStates {
		if len(row) != c.DModel {
			return nil, fmt.Errorf("towerStates[%d] width = %d, want %d", i, len(row), c.DModel)
		}
	}
	mid := linearBatch(towerStates, m.proj1W, m.proj1B, c.DModel, c.DModel)
	for pos := range mid {
		row := mid[pos]
		for i, v := range row {
			row[i] = applyAct(v, c.ActivationFunction)
		}
	}
	return linearBatch(mid, m.proj2W, m.proj2B, c.OutputDim, c.DModel), nil
}

// EncodeAndProject runs Encode followed by Project, returning both the encoder
// hidden states ([tokens][d_model]) and projected audio embeddings
// ([tokens][output_dim]).
func (m *Qwen3ASRAudioModel) EncodeAndProject(features [][]float64, mask []bool) (tower, projected [][]float64, err error) {
	tower, err = m.Encode(features, mask)
	if err != nil {
		return nil, nil, err
	}
	projected, err = m.Project(tower)
	if err != nil {
		return nil, nil, err
	}
	return tower, projected, nil
}

func applyGELU3D(x [][][]float64) {
	for ch := range x {
		for h := range x[ch] {
			row := x[ch][h]
			for w, v := range row {
				row[w] = gelu(v)
			}
		}
	}
}
