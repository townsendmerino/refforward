// Qwen3-VL and Qwen3.5 vision encoder (Qwen3VLVisionConfig / Qwen3_5VisionConfig,
// Qwen3VLVisionModel / Qwen3_5VisionModel, bilinear-interpolated position
// embeddings, 2D axial RoPE, spatial patch merger, and optional DeepStack taps
// in HF modeling_qwen3_vl.py and modeling_qwen3_5.py).

package vision

import (
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"

	"github.com/townsendmerino/refforward/safetensors"
)

const (
	qwen3VLLayerNormEps = 1e-6
	qwen3VLRoPETheta    = 10000.0
)

// Qwen3VLConfig holds the resolved hyperparameters of a Qwen3VLVisionModel or
// Qwen3_5VisionModel.
type Qwen3VLConfig struct {
	Depth                  int
	HiddenSize             int
	IntermediateSize       int
	OutHiddenSize          int
	NumHeads               int
	HeadDim                int
	InChannels             int
	PatchSize              int
	TemporalPatchSize      int
	PatchInputDim          int // InChannels * TemporalPatchSize * PatchSize * PatchSize
	SpatialMergeSize       int
	NumPositionEmbeddings  int
	NumGridPerSide         int // sqrt(NumPositionEmbeddings)
	DeepstackVisualIndexes []int
	HiddenAct              Activation
}

type rawQwen3VLConfig struct {
	ModelType              string          `json:"model_type"`
	VisionConfig           json.RawMessage `json:"vision_config"`
	Depth                  *int            `json:"depth"`
	HiddenSize             *int            `json:"hidden_size"`
	IntermediateSize       *int            `json:"intermediate_size"`
	OutHiddenSize          *int            `json:"out_hidden_size"`
	NumHeads               *int            `json:"num_heads"`
	InChannels             *int            `json:"in_channels"`
	InChans                *int            `json:"in_chans"`
	PatchSize              json.RawMessage `json:"patch_size"`
	TemporalPatchSize      *int            `json:"temporal_patch_size"`
	SpatialMergeSize       *int            `json:"spatial_merge_size"`
	NumPositionEmbeddings  *int            `json:"num_position_embeddings"`
	DeepstackVisualIndexes json.RawMessage `json:"deepstack_visual_indexes"`
	HiddenAct              *string         `json:"hidden_act"`
}

// ParseQwen3VLConfig parses a Qwen3VLVisionConfig or Qwen3_5VisionConfig JSON
// document, either standalone or nested under vision_config in a composite
// qwen3_vl / qwen3_vl_moe / qwen3_5 / qwen3_5_moe config.
func ParseQwen3VLConfig(raw []byte) (Qwen3VLConfig, error) {
	var top rawQwen3VLConfig
	if err := json.Unmarshal(raw, &top); err != nil {
		return Qwen3VLConfig{}, fmt.Errorf("parse qwen3_vl config: %w", err)
	}
	topType := top.ModelType
	src := top
	if len(top.VisionConfig) > 0 && string(top.VisionConfig) != "null" {
		var sub rawQwen3VLConfig
		if err := json.Unmarshal(top.VisionConfig, &sub); err != nil {
			return Qwen3VLConfig{}, fmt.Errorf("parse qwen3_vl vision_config: %w", err)
		}
		src = sub
	}
	effType := src.ModelType
	if effType == "" {
		effType = topType
	}
	isQwen35 := false
	switch effType {
	case "", "qwen3_vl_vision", "qwen3_vl", "qwen3_vl_moe":
	case "qwen3_5_vision", "qwen3_5", "qwen3_5_moe":
		isQwen35 = true
	default:
		return Qwen3VLConfig{}, fmt.Errorf("qwen3_vl: unsupported model_type %q", effType)
	}

	inChannels := 3
	if src.InChannels != nil && src.InChans != nil && *src.InChannels != *src.InChans {
		return Qwen3VLConfig{}, fmt.Errorf("qwen3_vl: conflicting in_channels (%d) and in_chans (%d)", *src.InChannels, *src.InChans)
	}
	if src.InChannels != nil {
		inChannels = *src.InChannels
	} else if src.InChans != nil {
		inChannels = *src.InChans
	}

	depth := optInt(src.Depth, 27)
	hidden := optInt(src.HiddenSize, 1152)
	inter := optInt(src.IntermediateSize, 4304)
	outHidden := optInt(src.OutHiddenSize, 3584)
	nHeads := optInt(src.NumHeads, 16)
	patchSize, err := parseSquareSize(src.PatchSize, 16, "patch_size")
	if err != nil {
		return Qwen3VLConfig{}, fmt.Errorf("qwen3_vl: %w", err)
	}
	tempPatch := optInt(src.TemporalPatchSize, 2)
	mergeSize := optInt(src.SpatialMergeSize, 2)
	numPos := optInt(src.NumPositionEmbeddings, 2304)
	act, err := parseActivation(optStr(src.HiddenAct, "gelu_pytorch_tanh"))
	if err != nil {
		return Qwen3VLConfig{}, fmt.Errorf("qwen3_vl hidden_act: %w", err)
	}

	var deepstack []int
	if len(src.DeepstackVisualIndexes) > 0 && string(src.DeepstackVisualIndexes) != "null" {
		if err := json.Unmarshal(src.DeepstackVisualIndexes, &deepstack); err != nil {
			return Qwen3VLConfig{}, fmt.Errorf("qwen3_vl: invalid deepstack_visual_indexes: %w", err)
		}
	} else if !isQwen35 {
		deepstack = []int{8, 16, 24}
	}
	seenDS := make(map[int]bool, len(deepstack))
	for _, idx := range deepstack {
		if idx < 0 {
			return Qwen3VLConfig{}, fmt.Errorf("qwen3_vl: negative deepstack_visual_indexes entry %d", idx)
		}
		if seenDS[idx] {
			return Qwen3VLConfig{}, fmt.Errorf("qwen3_vl: duplicate deepstack_visual_indexes entry %d", idx)
		}
		seenDS[idx] = true
	}

	if depth <= 0 || hidden <= 0 || inter <= 0 || outHidden <= 0 || nHeads <= 0 || inChannels <= 0 || patchSize <= 0 || tempPatch <= 0 || mergeSize <= 0 {
		return Qwen3VLConfig{}, fmt.Errorf("qwen3_vl: dimensions must be positive (depth=%d hidden=%d inter=%d out=%d heads=%d chans=%d patch=%d temp=%d merge=%d)",
			depth, hidden, inter, outHidden, nHeads, inChannels, patchSize, tempPatch, mergeSize)
	}
	if hidden%nHeads != 0 {
		return Qwen3VLConfig{}, fmt.Errorf("qwen3_vl: hidden_size (%d) not divisible by num_heads (%d)", hidden, nHeads)
	}
	headDim := hidden / nHeads
	if headDim%4 != 0 {
		return Qwen3VLConfig{}, fmt.Errorf("qwen3_vl: head_dim (%d) must be divisible by 4 for 2D RoPE", headDim)
	}
	if numPos <= 0 {
		return Qwen3VLConfig{}, fmt.Errorf("qwen3_vl: num_position_embeddings must be positive, got %d", numPos)
	}
	side := int(math.Sqrt(float64(numPos)))
	if side*side != numPos {
		return Qwen3VLConfig{}, fmt.Errorf("qwen3_vl: num_position_embeddings (%d) must be a perfect square", numPos)
	}

	return Qwen3VLConfig{
		Depth:                  depth,
		HiddenSize:             hidden,
		IntermediateSize:       inter,
		OutHiddenSize:          outHidden,
		NumHeads:               nHeads,
		HeadDim:                headDim,
		InChannels:             inChannels,
		PatchSize:              patchSize,
		TemporalPatchSize:      tempPatch,
		PatchInputDim:          inChannels * tempPatch * patchSize * patchSize,
		SpatialMergeSize:       mergeSize,
		NumPositionEmbeddings:  numPos,
		NumGridPerSide:         side,
		DeepstackVisualIndexes: deepstack,
		HiddenAct:              act,
	}, nil
}

// Qwen3VLOutput holds the stage outputs of Qwen3VLModel.Forward.
type Qwen3VLOutput struct {
	// Embeddings is [totalPatches][hiddenSize] after patch_embed + interpolated pos_embed.
	Embeddings [][]float64
	// LastHiddenState is [totalPatches][hiddenSize] after the final encoder block.
	LastHiddenState [][]float64
	// PoolerOutput is [totalMerged][outHiddenSize] after the final patch merger.
	PoolerOutput [][]float64
	// DeepstackFeatures holds one [totalMerged][outHiddenSize] feature set per
	// layer index in DeepstackVisualIndexes (empty for Qwen3.5).
	DeepstackFeatures [][][]float64
	// InterpIndices and InterpWeights hold the 4-tap bilinear position-embedding
	// gather indices and weights for every patch in spatial-merge-block order.
	InterpIndices [][4]int
	InterpWeights [][4]float64
	// PosIDs holds the block-major (row, col) patch coordinates used for 2D RoPE.
	PosIDs [][2]int
}

type qwen3VLBlock struct {
	norm1W, norm1B []float64
	qW, kW, vW     weightMatrix
	qB, kB, vB     []float64
	projW          weightMatrix
	projB          []float64
	norm2W, norm2B []float64
	mlp            mlpWeights
}

type qwen3VLMerger struct {
	postShuffleNorm bool
	normW, normB    []float64
	fc1W            weightMatrix
	fc1B            []float64
	fc2W            weightMatrix
	fc2B            []float64
}

// Qwen3VLModel holds loaded weights for Qwen3VLVisionModel or Qwen3_5VisionModel.
// Call Close when done to unmap the underlying safetensors store.
type Qwen3VLModel struct {
	cfg              Qwen3VLConfig
	store            *safetensors.Store
	patchW           weightMatrix
	patchB           []float64
	posEmbed         []float64 // [numPositionEmbeddings * hiddenSize]
	blocks           []qwen3VLBlock
	merger           qwen3VLMerger
	deepstackIndex   map[int]int // layerNum -> index into deepstackMergers
	deepstackMergers []qwen3VLMerger
	invFreq          []float64 // [headDim/4]
}

// Config returns the resolved Qwen3-VL / Qwen3.5 vision configuration.
func (m *Qwen3VLModel) Config() Qwen3VLConfig { return m.cfg }

// Close releases the underlying safetensors mapping.
func (m *Qwen3VLModel) Close() error {
	if m == nil || m.store == nil {
		return nil
	}
	return m.store.Close()
}

// LoadQwen3VL opens a Qwen3-VL or Qwen3.5 vision checkpoint directory
// (config.json + safetensors) and validates all tensor shapes.
func LoadQwen3VL(dir string) (*Qwen3VLModel, error) {
	rawCfg, err := os.ReadFile(filepath.Join(dir, "config.json"))
	if err != nil {
		return nil, fmt.Errorf("read config.json: %w", err)
	}
	cfg, err := ParseQwen3VLConfig(rawCfg)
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
		return nil, fmt.Errorf("qwen3_vl: %w", err)
	}

	h := cfg.HiddenSize
	inter := cfg.IntermediateSize
	mergeDim := h * cfg.SpatialMergeSize * cfg.SpatialMergeSize

	patchView, err := viewTensor(store, pfx+"patch_embed.proj.weight",
		h, cfg.InChannels, cfg.TemporalPatchSize, cfg.PatchSize, cfg.PatchSize)
	if err != nil {
		return nil, err
	}
	patchB, err := readTensor(store, pfx+"patch_embed.proj.bias", h)
	if err != nil {
		return nil, err
	}
	posEmbed, err := readTensor(store, pfx+"pos_embed.weight", cfg.NumPositionEmbeddings, h)
	if err != nil {
		return nil, err
	}

	blocks := make([]qwen3VLBlock, cfg.Depth)
	for i := range cfg.Depth {
		bp := fmt.Sprintf("%sblocks.%d.", pfx, i)
		var b qwen3VLBlock
		if b.norm1W, err = readTensor(store, bp+"norm1.weight", h); err != nil {
			return nil, err
		}
		if b.norm1B, err = readTensor(store, bp+"norm1.bias", h); err != nil {
			return nil, err
		}
		if b.qW, b.kW, b.vW, b.qB, b.kB, b.vB, err = loadFusedQKV(store, bp+"attn.qkv.weight", bp+"attn.qkv.bias", h, true); err != nil {
			return nil, err
		}
		var v safetensors.View
		if v, err = viewTensor(store, bp+"attn.proj.weight", h, h); err != nil {
			return nil, err
		}
		b.projW = matrixFromView(v)
		if b.projB, err = readTensor(store, bp+"attn.proj.bias", h); err != nil {
			return nil, err
		}
		if b.norm2W, err = readTensor(store, bp+"norm2.weight", h); err != nil {
			return nil, err
		}
		if b.norm2B, err = readTensor(store, bp+"norm2.bias", h); err != nil {
			return nil, err
		}
		b.mlp = mlpWeights{hiddenDim: h, interDim: inter, act: cfg.HiddenAct}
		if v, err = viewTensor(store, bp+"mlp.linear_fc1.weight", inter, h); err != nil {
			return nil, err
		}
		b.mlp.fc1Weight = matrixFromView(v)
		if b.mlp.fc1Bias, err = readTensor(store, bp+"mlp.linear_fc1.bias", inter); err != nil {
			return nil, err
		}
		if v, err = viewTensor(store, bp+"mlp.linear_fc2.weight", h, inter); err != nil {
			return nil, err
		}
		b.mlp.fc2Weight = matrixFromView(v)
		if b.mlp.fc2Bias, err = readTensor(store, bp+"mlp.linear_fc2.bias", h); err != nil {
			return nil, err
		}
		blocks[i] = b
	}

	merger, err := loadQwen3VLMerger(store, pfx+"merger.", h, mergeDim, cfg.OutHiddenSize, false)
	if err != nil {
		return nil, err
	}

	dsIndex := make(map[int]int, len(cfg.DeepstackVisualIndexes))
	dsMergers := make([]qwen3VLMerger, len(cfg.DeepstackVisualIndexes))
	for i, layerNum := range cfg.DeepstackVisualIndexes {
		dsIndex[layerNum] = i
		mp := fmt.Sprintf("%sdeepstack_merger_list.%d.", pfx, i)
		dsMergers[i], err = loadQwen3VLMerger(store, mp, h, mergeDim, cfg.OutHiddenSize, true)
		if err != nil {
			return nil, err
		}
	}

	ok = true
	return &Qwen3VLModel{
		cfg:              cfg,
		store:            store,
		patchW:           matrixFromView(patchView),
		patchB:           patchB,
		posEmbed:         posEmbed,
		blocks:           blocks,
		merger:           merger,
		deepstackIndex:   dsIndex,
		deepstackMergers: dsMergers,
		invFreq:          vision2DRoPEInvFreq(cfg.HeadDim/2, qwen3VLRoPETheta),
	}, nil
}

func loadQwen3VLMerger(store *safetensors.Store, pfx string, h, mergeDim, outHidden int, postShuffleNorm bool) (qwen3VLMerger, error) {
	normDim := h
	if postShuffleNorm {
		normDim = mergeDim
	}
	normW, err := readTensor(store, pfx+"norm.weight", normDim)
	if err != nil {
		return qwen3VLMerger{}, err
	}
	normB, err := readTensor(store, pfx+"norm.bias", normDim)
	if err != nil {
		return qwen3VLMerger{}, err
	}
	fc1W, err := viewTensor(store, pfx+"linear_fc1.weight", mergeDim, mergeDim)
	if err != nil {
		return qwen3VLMerger{}, err
	}
	fc1B, err := readTensor(store, pfx+"linear_fc1.bias", mergeDim)
	if err != nil {
		return qwen3VLMerger{}, err
	}
	fc2W, err := viewTensor(store, pfx+"linear_fc2.weight", outHidden, mergeDim)
	if err != nil {
		return qwen3VLMerger{}, err
	}
	fc2B, err := readTensor(store, pfx+"linear_fc2.bias", outHidden)
	if err != nil {
		return qwen3VLMerger{}, err
	}
	return qwen3VLMerger{
		postShuffleNorm: postShuffleNorm,
		normW:           normW,
		normB:           normB,
		fc1W:            matrixFromView(fc1W),
		fc1B:            fc1B,
		fc2W:            matrixFromView(fc2W),
		fc2B:            fc2B,
	}, nil
}

// Forward runs Qwen3VLVisionModel / Qwen3_5VisionModel over pre-flattened
// patch pixel values [totalPatches][patchInputDim] and per-image/video grids
// gridTHW [numItems][3] = (t, h, w).
func (m *Qwen3VLModel) Forward(pixelValues [][]float64, gridTHW [][3]int) (*Qwen3VLOutput, error) {
	cfg := m.cfg
	totalPatches, err := validateGridTHW("qwen3_vl", gridTHW, cfg.SpatialMergeSize)
	if err != nil {
		return nil, err
	}
	if len(pixelValues) != totalPatches {
		return nil, fmt.Errorf("qwen3_vl: pixel_values rows %d != grid_thw total patches %d", len(pixelValues), totalPatches)
	}
	for i, row := range pixelValues {
		if len(row) != cfg.PatchInputDim {
			return nil, fmt.Errorf("qwen3_vl: pixel_values[%d] len %d != %d", i, len(row), cfg.PatchInputDim)
		}
	}

	h := cfg.HiddenSize
	mergeUnit := cfg.SpatialMergeSize * cfg.SpatialMergeSize

	// Patch embedding + bilinear-interpolated position embeddings.
	hidden := linearBatch(pixelValues, m.patchW, m.patchB, h, cfg.PatchInputDim)
	interpIdx, interpWts := bilinearAlignCornersTaps(gridTHW, cfg.NumGridPerSide, cfg.SpatialMergeSize)
	for pos := range totalPatches {
		row := hidden[pos]
		for tap := range 4 {
			w := interpWts[pos][tap]
			if w == 0 {
				continue
			}
			src := m.posEmbed[interpIdx[pos][tap]*h : (interpIdx[pos][tap]+1)*h]
			for d := range h {
				row[d] += float64(w * src[d])
			}
		}
	}
	s1 := clone2D(hidden)

	posIDs := visionPositionIDs(gridTHW, cfg.SpatialMergeSize)
	cosTable, sinTable := vision2DRoPECosSin(posIDs, m.invFreq)
	cuSeqlens := visionCuSeqlens(gridTHW)
	keyRange := cuSeqlensKeyRange(cuSeqlens, totalPatches)
	scale := 1.0 / math.Sqrt(float64(cfg.HeadDim))

	var deepstack [][][]float64
	for layerNum := range m.blocks {
		b := &m.blocks[layerNum]

		norm1 := make([][]float64, totalPatches)
		for pos := range totalPatches {
			norm1[pos] = layerNorm(hidden[pos], b.norm1W, b.norm1B, qwen3VLLayerNormEps)
		}
		qs := linearBatch(norm1, b.qW, b.qB, h, h)
		ks := linearBatch(norm1, b.kW, b.kB, h, h)
		vs := linearBatch(norm1, b.vW, b.vB, h, h)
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
			norm2[pos] = layerNorm(hidden[pos], b.norm2W, b.norm2B, qwen3VLLayerNormEps)
		}
		mlpOut := evalMLP(norm2, &b.mlp)
		addResidual(hidden, mlpOut)

		if dsIdx, ok := m.deepstackIndex[layerNum]; ok {
			dsFeat := evalQwen3VLMerger(hidden, &m.deepstackMergers[dsIdx], h, mergeUnit, cfg.OutHiddenSize)
			deepstack = append(deepstack, dsFeat)
		}
	}

	pooler := evalQwen3VLMerger(hidden, &m.merger, h, mergeUnit, cfg.OutHiddenSize)
	return &Qwen3VLOutput{
		Embeddings:        s1,
		LastHiddenState:   hidden,
		PoolerOutput:      pooler,
		DeepstackFeatures: deepstack,
		InterpIndices:     interpIdx,
		InterpWeights:     interpWts,
		PosIDs:            posIDs,
	}, nil
}

func evalQwen3VLMerger(hidden [][]float64, mg *qwen3VLMerger, h, mergeUnit, outHidden int) [][]float64 {
	nMerged := len(hidden) / mergeUnit
	mergeDim := h * mergeUnit
	mergedIn := make([][]float64, nMerged)
	for mIdx := range nMerged {
		row := make([]float64, mergeDim)
		if mg.postShuffleNorm {
			for u := range mergeUnit {
				copy(row[u*h:(u+1)*h], hidden[mIdx*mergeUnit+u])
			}
			row = layerNorm(row, mg.normW, mg.normB, qwen3VLLayerNormEps)
		} else {
			for u := range mergeUnit {
				normed := layerNorm(hidden[mIdx*mergeUnit+u], mg.normW, mg.normB, qwen3VLLayerNormEps)
				copy(row[u*h:(u+1)*h], normed)
			}
		}
		mergedIn[mIdx] = row
	}
	mid := linearBatch(mergedIn, mg.fc1W, mg.fc1B, mergeDim, mergeDim)
	for i := range mid {
		for j, v := range mid[i] {
			mid[i][j] = applyAct(v, ActGELU)
		}
	}
	return linearBatch(mid, mg.fc2W, mg.fc2B, outHidden, mergeDim)
}

// bilinearAlignCornersTaps computes the 4-tap bilinear (align_corners=True,
// padding="border") gather indices and weights over a square [side, side]
// position-embedding table for every patch in spatial-merge-block order,
// matching HF get_vision_interpolation_indices_and_weights.
func bilinearAlignCornersTaps(gridTHW [][3]int, side, mergeSize int) (indices [][4]int, weights [][4]float64) {
	total := 0
	for _, g := range gridTHW {
		total += g[0] * g[1] * g[2]
	}
	indices = make([][4]int, 0, total)
	weights = make([][4]float64, 0, total)

	axisTap := func(idx, size int) (t0, t1 int, w0, w1 float64) {
		denom := max(size-1, 1)
		src := float64(idx*(side-1)) / float64(denom)
		fl := math.Floor(src)
		flInt := int(fl)
		t0 = min(max(flInt, 0), side-1)
		t1 = min(max(flInt+1, 0), side-1)
		d0 := math.Abs(src - fl)
		d1 := math.Abs(src - fl - 1.0)
		w0 = max(0.0, 1.0-d0)
		w1 = max(0.0, 1.0-d1)
		return t0, t1, w0, w1
	}

	for _, g := range gridTHW {
		t, gh, gw := g[0], g[1], g[2]
		bh := gh / mergeSize
		bw := gw / mergeSize
		for range t {
			for by := range bh {
				for bx := range bw {
					for dy := range mergeSize {
						r := by*mergeSize + dy
						hr0, hr1, hw0, hw1 := axisTap(r, gh)
						for dx := range mergeSize {
							c := bx*mergeSize + dx
							wc0, wc1, ww0, ww1 := axisTap(c, gw)
							indices = append(indices, [4]int{
								hr0*side + wc0,
								hr0*side + wc1,
								hr1*side + wc0,
								hr1*side + wc1,
							})
							weights = append(weights, [4]float64{
								hw0 * ww0,
								hw0 * ww1,
								hw1 * ww0,
								hw1 * ww1,
							})
						}
					}
				}
			}
		}
	}
	return indices, weights
}
