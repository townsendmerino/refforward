// GLM-OCR vision encoder (GlmOcrVisionConfig, GlmOcrVisionModel, per-head
// QK-RMSNorm, 2D axial RoPE, Conv2d downsample, and GlmOcrVisionPatchMerger
// in HF modeling_glm_ocr.py).

package vision

import (
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"

	"github.com/townsendmerino/refforward/safetensors"
)

const glmOcrMergerLayerNormEps = 1e-5

// GlmOcrConfig holds the resolved hyperparameters of a GlmOcrVisionModel.
type GlmOcrConfig struct {
	Depth             int
	HiddenSize        int
	IntermediateSize  int
	OutHiddenSize     int
	MergerContextDim  int // OutHiddenSize * InChannels
	NumHeads          int
	HeadDim           int
	InChannels        int
	PatchSize         int
	TemporalPatchSize int
	PatchInputDim     int // InChannels * TemporalPatchSize * PatchSize * PatchSize
	SpatialMergeSize  int
	RMSNormEps        float64
	AttentionBias     bool
	HiddenAct         Activation
	RopeTheta         float64
}

type rawGlmOcrRoPE struct {
	RopeType  string   `json:"rope_type"`
	RopeTheta *float64 `json:"rope_theta"`
}

type rawGlmOcrConfig struct {
	ModelType         string          `json:"model_type"`
	VisionConfig      json.RawMessage `json:"vision_config"`
	Depth             *int            `json:"depth"`
	HiddenSize        *int            `json:"hidden_size"`
	IntermediateSize  *int            `json:"intermediate_size"`
	OutHiddenSize     *int            `json:"out_hidden_size"`
	NumHeads          *int            `json:"num_heads"`
	InChannels        *int            `json:"in_channels"`
	PatchSize         json.RawMessage `json:"patch_size"`
	TemporalPatchSize *int            `json:"temporal_patch_size"`
	SpatialMergeSize  *int            `json:"spatial_merge_size"`
	RMSNormEps        *float64        `json:"rms_norm_eps"`
	AttentionBias     *bool           `json:"attention_bias"`
	HiddenAct         *string         `json:"hidden_act"`
	RopeParameters    *rawGlmOcrRoPE  `json:"rope_parameters"`
}

// ParseGlmOcrConfig parses a GlmOcrVisionConfig JSON document. Both standalone
// "glm_ocr_vision" configs and composite "glm_ocr" configs carrying a
// vision_config sub-object are accepted.
func ParseGlmOcrConfig(raw []byte) (GlmOcrConfig, error) {
	var top rawGlmOcrConfig
	if err := json.Unmarshal(raw, &top); err != nil {
		return GlmOcrConfig{}, fmt.Errorf("parse glm_ocr config: %w", err)
	}
	src := top
	if len(top.VisionConfig) > 0 && string(top.VisionConfig) != "null" {
		var sub rawGlmOcrConfig
		if err := json.Unmarshal(top.VisionConfig, &sub); err != nil {
			return GlmOcrConfig{}, fmt.Errorf("parse glm_ocr vision_config: %w", err)
		}
		src = sub
	}
	if src.ModelType != "" && src.ModelType != "glm_ocr_vision" {
		return GlmOcrConfig{}, fmt.Errorf("glm_ocr: unsupported model_type %q (want glm_ocr_vision)", src.ModelType)
	}

	depth := optInt(src.Depth, 24)
	hidden := optInt(src.HiddenSize, 1024)
	inter := optInt(src.IntermediateSize, 4096)
	outHidden := optInt(src.OutHiddenSize, 1536)
	nHeads := optInt(src.NumHeads, 16)
	inChannels := optInt(src.InChannels, 3)
	patchSize, err := parseSquareSize(src.PatchSize, 14, "patch_size")
	if err != nil {
		return GlmOcrConfig{}, fmt.Errorf("glm_ocr: %w", err)
	}
	tempPatch := optInt(src.TemporalPatchSize, 2)
	mergeSize := optInt(src.SpatialMergeSize, 2)
	rmsEps := optFloat(src.RMSNormEps, 1e-5)
	attnBias := true
	if src.AttentionBias != nil {
		attnBias = *src.AttentionBias
	}
	act, err := parseActivation(optStr(src.HiddenAct, "silu"))
	if err != nil {
		return GlmOcrConfig{}, fmt.Errorf("glm_ocr hidden_act: %w", err)
	}

	ropeTheta := 10000.0
	if src.RopeParameters != nil {
		switch src.RopeParameters.RopeType {
		case "", "axial", "default":
		default:
			return GlmOcrConfig{}, fmt.Errorf("glm_ocr: unsupported rope_type %q (want axial or default)", src.RopeParameters.RopeType)
		}
		if src.RopeParameters.RopeTheta != nil {
			ropeTheta = *src.RopeParameters.RopeTheta
		}
	}

	if depth <= 0 || hidden <= 0 || inter <= 0 || outHidden <= 0 || nHeads <= 0 || inChannels <= 0 || patchSize <= 0 || tempPatch <= 0 || mergeSize <= 0 {
		return GlmOcrConfig{}, fmt.Errorf("glm_ocr: dimensions must be positive (depth=%d hidden=%d inter=%d out=%d heads=%d chans=%d patch=%d temp=%d merge=%d)",
			depth, hidden, inter, outHidden, nHeads, inChannels, patchSize, tempPatch, mergeSize)
	}
	if hidden%nHeads != 0 {
		return GlmOcrConfig{}, fmt.Errorf("glm_ocr: hidden_size (%d) not divisible by num_heads (%d)", hidden, nHeads)
	}
	headDim := hidden / nHeads
	if headDim%4 != 0 {
		return GlmOcrConfig{}, fmt.Errorf("glm_ocr: head_dim (%d) must be divisible by 4 for 2D RoPE", headDim)
	}
	if rmsEps <= 0 || math.IsNaN(rmsEps) || math.IsInf(rmsEps, 0) {
		return GlmOcrConfig{}, fmt.Errorf("glm_ocr: rms_norm_eps must be positive finite, got %g", rmsEps)
	}
	if ropeTheta <= 0 || math.IsNaN(ropeTheta) || math.IsInf(ropeTheta, 0) {
		return GlmOcrConfig{}, fmt.Errorf("glm_ocr: rope_theta must be positive finite, got %g", ropeTheta)
	}

	return GlmOcrConfig{
		Depth:             depth,
		HiddenSize:        hidden,
		IntermediateSize:  inter,
		OutHiddenSize:     outHidden,
		MergerContextDim:  outHidden * inChannels,
		NumHeads:          nHeads,
		HeadDim:           headDim,
		InChannels:        inChannels,
		PatchSize:         patchSize,
		TemporalPatchSize: tempPatch,
		PatchInputDim:     inChannels * tempPatch * patchSize * patchSize,
		SpatialMergeSize:  mergeSize,
		RMSNormEps:        rmsEps,
		AttentionBias:     attnBias,
		HiddenAct:         act,
		RopeTheta:         ropeTheta,
	}, nil
}

// GlmOcrOutput holds the stage outputs of GlmOcrModel.Forward.
type GlmOcrOutput struct {
	PatchEmbed      [][]float64 // [totalPatches][hiddenSize] after patch_embed
	PostLayerNorm   [][]float64 // [totalPatches][hiddenSize] after blocks + post_layernorm
	LastHiddenState [][]float64 // [totalMerged][outHiddenSize] after Conv2d downsample
	PoolerOutput    [][]float64 // [totalMerged][outHiddenSize] after patch merger
	PosIDs          [][2]int    // block-major (row, col) patch coordinates used for 2D RoPE
}

type glmOcrBlock struct {
	norm1W     []float64
	qW, kW, vW weightMatrix
	qB, kB, vB []float64
	qNormW     []float64
	kNormW     []float64
	projW      weightMatrix
	projB      []float64
	norm2W     []float64
	mlp        gatedMLPWeights
}

type glmOcrMerger struct {
	projW     weightMatrix
	postNormW []float64
	postNormB []float64
	mlp       gatedMLPWeights
}

// GlmOcrModel holds loaded weights for a GlmOcrVisionModel. Call Close when
// done to unmap the underlying safetensors store.
type GlmOcrModel struct {
	cfg           GlmOcrConfig
	store         *safetensors.Store
	patchW        weightMatrix
	patchB        []float64
	blocks        []glmOcrBlock
	postLayerNorm []float64
	downsampleW   weightMatrix // [outHidden, hidden, merge, merge]
	downsampleB   []float64    // [outHidden]
	merger        glmOcrMerger
	invFreq       []float64 // [headDim/4]
}

// Config returns the resolved GLM-OCR vision configuration.
func (m *GlmOcrModel) Config() GlmOcrConfig { return m.cfg }

// Close releases the underlying safetensors mapping.
func (m *GlmOcrModel) Close() error {
	if m == nil || m.store == nil {
		return nil
	}
	return m.store.Close()
}

// LoadGlmOcr opens a GLM-OCR vision checkpoint directory (config.json +
// safetensors) and validates all tensor shapes.
func LoadGlmOcr(dir string) (*GlmOcrModel, error) {
	rawCfg, err := os.ReadFile(filepath.Join(dir, "config.json"))
	if err != nil {
		return nil, fmt.Errorf("read config.json: %w", err)
	}
	cfg, err := ParseGlmOcrConfig(rawCfg)
	if err != nil {
		return nil, err
	}
	store, err := safetensors.OpenDir(dir)
	if err != nil {
		return nil, err
	}
	ok := false
	defer func() {
		if !ok {
			_ = store.Close()
		}
	}()

	pfx, err := detectPrefix(store, "patch_embed.proj.weight", "", "visual.", "model.visual.")
	if err != nil {
		return nil, fmt.Errorf("glm_ocr: %w", err)
	}

	h := cfg.HiddenSize
	inter := cfg.IntermediateSize
	outH := cfg.OutHiddenSize
	ctxDim := cfg.MergerContextDim

	patchView, err := viewTensor(store, pfx+"patch_embed.proj.weight",
		h, cfg.InChannels, cfg.TemporalPatchSize, cfg.PatchSize, cfg.PatchSize)
	if err != nil {
		return nil, err
	}
	patchB, err := readTensor(store, pfx+"patch_embed.proj.bias", h)
	if err != nil {
		return nil, err
	}

	blocks := make([]glmOcrBlock, cfg.Depth)
	for i := range cfg.Depth {
		bp := fmt.Sprintf("%sblocks.%d.", pfx, i)
		var b glmOcrBlock
		if b.norm1W, err = readTensor(store, bp+"norm1.weight", h); err != nil {
			return nil, err
		}
		if b.qW, b.kW, b.vW, b.qB, b.kB, b.vB, err = loadFusedQKV(store, bp+"attn.qkv.weight", bp+"attn.qkv.bias", h, cfg.AttentionBias); err != nil {
			return nil, err
		}
		if b.qNormW, err = readTensor(store, bp+"attn.q_norm.weight", cfg.HeadDim); err != nil {
			return nil, err
		}
		if b.kNormW, err = readTensor(store, bp+"attn.k_norm.weight", cfg.HeadDim); err != nil {
			return nil, err
		}
		var v safetensors.View
		if v, err = viewTensor(store, bp+"attn.proj.weight", h, h); err != nil {
			return nil, err
		}
		b.projW = matrixFromView(v)
		if cfg.AttentionBias {
			if b.projB, err = readTensor(store, bp+"attn.proj.bias", h); err != nil {
				return nil, err
			}
		}
		if b.norm2W, err = readTensor(store, bp+"norm2.weight", h); err != nil {
			return nil, err
		}
		b.mlp = gatedMLPWeights{hiddenDim: h, interDim: inter, act: cfg.HiddenAct}
		if v, err = viewTensor(store, bp+"mlp.gate_proj.weight", inter, h); err != nil {
			return nil, err
		}
		b.mlp.gateWeight = matrixFromView(v)
		if v, err = viewTensor(store, bp+"mlp.up_proj.weight", inter, h); err != nil {
			return nil, err
		}
		b.mlp.upWeight = matrixFromView(v)
		if v, err = viewTensor(store, bp+"mlp.down_proj.weight", h, inter); err != nil {
			return nil, err
		}
		b.mlp.downWeight = matrixFromView(v)
		if cfg.AttentionBias {
			if b.mlp.gateBias, err = readTensor(store, bp+"mlp.gate_proj.bias", inter); err != nil {
				return nil, err
			}
			if b.mlp.upBias, err = readTensor(store, bp+"mlp.up_proj.bias", inter); err != nil {
				return nil, err
			}
			if b.mlp.downBias, err = readTensor(store, bp+"mlp.down_proj.bias", h); err != nil {
				return nil, err
			}
		}
		blocks[i] = b
	}

	postLN, err := readTensor(store, pfx+"post_layernorm.weight", h)
	if err != nil {
		return nil, err
	}
	dsView, err := viewTensor(store, pfx+"downsample.weight", outH, h, cfg.SpatialMergeSize, cfg.SpatialMergeSize)
	if err != nil {
		return nil, err
	}
	dsBias, err := readTensor(store, pfx+"downsample.bias", outH)
	if err != nil {
		return nil, err
	}

	var merger glmOcrMerger
	v, err := viewTensor(store, pfx+"merger.proj.weight", outH, outH)
	if err != nil {
		return nil, err
	}
	merger.projW = matrixFromView(v)
	if merger.postNormW, err = readTensor(store, pfx+"merger.post_projection_norm.weight", outH); err != nil {
		return nil, err
	}
	if merger.postNormB, err = readTensor(store, pfx+"merger.post_projection_norm.bias", outH); err != nil {
		return nil, err
	}
	merger.mlp = gatedMLPWeights{hiddenDim: outH, interDim: ctxDim, act: cfg.HiddenAct}
	if v, err = viewTensor(store, pfx+"merger.gate_proj.weight", ctxDim, outH); err != nil {
		return nil, err
	}
	merger.mlp.gateWeight = matrixFromView(v)
	if v, err = viewTensor(store, pfx+"merger.up_proj.weight", ctxDim, outH); err != nil {
		return nil, err
	}
	merger.mlp.upWeight = matrixFromView(v)
	if v, err = viewTensor(store, pfx+"merger.down_proj.weight", outH, ctxDim); err != nil {
		return nil, err
	}
	merger.mlp.downWeight = matrixFromView(v)

	ok = true
	return &GlmOcrModel{
		cfg:           cfg,
		store:         store,
		patchW:        matrixFromView(patchView),
		patchB:        patchB,
		blocks:        blocks,
		postLayerNorm: postLN,
		downsampleW:   matrixFromView(dsView),
		downsampleB:   dsBias,
		merger:        merger,
		invFreq:       vision2DRoPEInvFreq(cfg.HeadDim/2, cfg.RopeTheta),
	}, nil
}

// Forward runs GlmOcrVisionModel over pre-flattened patch pixel values
// [totalPatches][patchInputDim] and per-image/video grids gridTHW [numItems][3]
// = (t, h, w).
func (m *GlmOcrModel) Forward(pixelValues [][]float64, gridTHW [][3]int) (*GlmOcrOutput, error) {
	cfg := m.cfg
	totalPatches, err := validateGridTHW("glm_ocr", gridTHW, cfg.SpatialMergeSize)
	if err != nil {
		return nil, err
	}
	if len(pixelValues) != totalPatches {
		return nil, fmt.Errorf("glm_ocr: pixel_values rows %d != grid_thw total patches %d", len(pixelValues), totalPatches)
	}
	for i, row := range pixelValues {
		if len(row) != cfg.PatchInputDim {
			return nil, fmt.Errorf("glm_ocr: pixel_values[%d] len %d != %d", i, len(row), cfg.PatchInputDim)
		}
	}

	h := cfg.HiddenSize
	outH := cfg.OutHiddenSize
	mergeUnit := cfg.SpatialMergeSize * cfg.SpatialMergeSize
	nMerged := totalPatches / mergeUnit

	hidden := linearBatch(pixelValues, m.patchW, m.patchB, h, cfg.PatchInputDim)
	s1 := clone2D(hidden)

	posIDs := visionPositionIDs(gridTHW, cfg.SpatialMergeSize)
	cosTable, sinTable := vision2DRoPECosSin(posIDs, m.invFreq)
	cuSeqlens := visionCuSeqlens(gridTHW)
	keyRange := cuSeqlensKeyRange(cuSeqlens, totalPatches)
	scale := 1.0 / math.Sqrt(float64(cfg.HeadDim))

	for i := range m.blocks {
		b := &m.blocks[i]
		norm1 := make([][]float64, totalPatches)
		for pos := range totalPatches {
			norm1[pos] = rmsNorm(hidden[pos], b.norm1W, cfg.RMSNormEps)
		}
		qs := linearBatch(norm1, b.qW, b.qB, h, h)
		ks := linearBatch(norm1, b.kW, b.kB, h, h)
		vs := linearBatch(norm1, b.vW, b.vB, h, h)

		// Per-head Q/K RMSNorm before 2D axial RoPE.
		applyPerHeadRMSNorm(qs, b.qNormW, cfg.NumHeads, cfg.HeadDim, cfg.RMSNormEps)
		applyPerHeadRMSNorm(ks, b.kNormW, cfg.NumHeads, cfg.HeadDim, cfg.RMSNormEps)

		applyPixtral2DRoPE(qs, cosTable, sinTable, cfg.NumHeads, cfg.HeadDim)
		applyPixtral2DRoPE(ks, cosTable, sinTable, cfg.NumHeads, cfg.HeadDim)

		ctx := attendHeads(qs, ks, vs, attnSpec{
			nHeads:   cfg.NumHeads,
			headDim:  cfg.HeadDim,
			scale:    scale,
			keyRange: keyRange,
		})
		attnOut := linearBatch(ctx, b.projW, b.projB, h, h)
		addResidual(hidden, attnOut)

		norm2 := make([][]float64, totalPatches)
		for pos := range totalPatches {
			norm2[pos] = rmsNorm(hidden[pos], b.norm2W, cfg.RMSNormEps)
		}
		mlpOut := evalGatedMLP(norm2, &b.mlp)
		addResidual(hidden, mlpOut)
	}

	for pos := range totalPatches {
		hidden[pos] = rmsNorm(hidden[pos], m.postLayerNorm, cfg.RMSNormEps)
	}
	s2 := clone2D(hidden)

	// Conv2d downsample: view [nMerged, merge, merge, h] -> permute [nMerged, h, merge, merge],
	// then Conv2d(kernel=merge, stride=merge) = linear projection over flattened [h*mergeUnit].
	dsDim := h * mergeUnit
	dsIn := make([][]float64, nMerged)
	for mIdx := range nMerged {
		row := make([]float64, dsDim)
		for c := range h {
			for u := range mergeUnit {
				row[c*mergeUnit+u] = hidden[mIdx*mergeUnit+u][c]
			}
		}
		dsIn[mIdx] = row
	}
	s3 := linearBatch(dsIn, m.downsampleW, m.downsampleB, outH, dsDim)

	// Merger: proj -> LayerNorm(eps=1e-5) -> exact GELU -> gated MLP.
	mProj := linearBatch(s3, m.merger.projW, nil, outH, outH)
	for pos := range mProj {
		normed := layerNorm(mProj[pos], m.merger.postNormW, m.merger.postNormB, glmOcrMergerLayerNormEps)
		for d, v := range normed {
			normed[d] = applyAct(v, ActGELU)
		}
		mProj[pos] = normed
	}
	s4 := evalGatedMLP(mProj, &m.merger.mlp)

	return &GlmOcrOutput{
		PatchEmbed:      s1,
		PostLayerNorm:   s2,
		LastHiddenState: s3,
		PoolerOutput:    s4,
		PosIDs:          posIDs,
	}, nil
}

// applyPerHeadRMSNorm normalizes each [headDim] slice of vecs [seqLen][nHeads*headDim]
// in place with weight w [headDim] and epsilon eps.
func applyPerHeadRMSNorm(vecs [][]float64, w []float64, nHeads, headDim int, eps float64) {
	for _, row := range vecs {
		for hd := range nHeads {
			head := row[hd*headDim : (hd+1)*headDim]
			copy(head, rmsNorm(head, w, eps))
		}
	}
}
