// Qwen2.5-VL vision encoder (Qwen2_5_VLVisionConfig,
// Qwen2_5_VisionTransformerPretrainedModel, windowed/full 2D-RoPE attention,
// and Qwen2_5_VLPatchMerger in HF modeling_qwen2_5_vl.py).

package vision

import (
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"slices"

	"github.com/townsendmerino/refforward/internal/fmath"
	"github.com/townsendmerino/refforward/safetensors"
)

const (
	qwen25VLRMSNormEps = 1e-6
	qwen25VLRoPETheta  = 10000.0
)

// Qwen25VLConfig holds the resolved hyperparameters of a
// Qwen2_5_VisionTransformerPretrainedModel.
type Qwen25VLConfig struct {
	Depth               int
	HiddenSize          int
	IntermediateSize    int
	OutHiddenSize       int
	NumHeads            int
	HeadDim             int
	InChannels          int
	PatchSize           int
	TemporalPatchSize   int
	PatchInputDim       int // InChannels * TemporalPatchSize * PatchSize * PatchSize
	SpatialMergeSize    int
	WindowSize          int
	FullAttBlockIndexes []int
	HiddenAct           Activation
}

type rawQwen25VLConfig struct {
	ModelType           string          `json:"model_type"`
	VisionConfig        json.RawMessage `json:"vision_config"`
	Depth               *int            `json:"depth"`
	HiddenSize          *int            `json:"hidden_size"`
	IntermediateSize    *int            `json:"intermediate_size"`
	OutHiddenSize       *int            `json:"out_hidden_size"`
	NumHeads            *int            `json:"num_heads"`
	InChannels          *int            `json:"in_channels"`
	InChans             *int            `json:"in_chans"`
	PatchSize           json.RawMessage `json:"patch_size"`
	TemporalPatchSize   *int            `json:"temporal_patch_size"`
	SpatialMergeSize    *int            `json:"spatial_merge_size"`
	WindowSize          *int            `json:"window_size"`
	FullAttBlockIndexes json.RawMessage `json:"fullatt_block_indexes"`
	HiddenAct           *string         `json:"hidden_act"`
}

// ParseQwen25VLConfig parses a Qwen2_5_VLVisionConfig JSON document. Both
// standalone "qwen2_5_vl_vision" configs and composite "qwen2_5_vl" configs
// carrying a vision_config sub-object are accepted.
func ParseQwen25VLConfig(raw []byte) (Qwen25VLConfig, error) {
	var top rawQwen25VLConfig
	if err := json.Unmarshal(raw, &top); err != nil {
		return Qwen25VLConfig{}, fmt.Errorf("parse qwen2_5_vl config: %w", err)
	}
	src := top
	if len(top.VisionConfig) > 0 && string(top.VisionConfig) != "null" {
		var sub rawQwen25VLConfig
		if err := json.Unmarshal(top.VisionConfig, &sub); err != nil {
			return Qwen25VLConfig{}, fmt.Errorf("parse qwen2_5_vl vision_config: %w", err)
		}
		src = sub
	}
	if src.ModelType != "" && src.ModelType != "qwen2_5_vl_vision" {
		return Qwen25VLConfig{}, fmt.Errorf("qwen2_5_vl: unsupported model_type %q (want qwen2_5_vl_vision)", src.ModelType)
	}

	inChannels := 3
	if src.InChannels != nil && src.InChans != nil && *src.InChannels != *src.InChans {
		return Qwen25VLConfig{}, fmt.Errorf("qwen2_5_vl: conflicting in_channels (%d) and in_chans (%d)", *src.InChannels, *src.InChans)
	}
	if src.InChannels != nil {
		inChannels = *src.InChannels
	} else if src.InChans != nil {
		inChannels = *src.InChans
	}

	depth := optInt(src.Depth, 32)
	hidden := optInt(src.HiddenSize, 3584)
	inter := optInt(src.IntermediateSize, 3420)
	outHidden := optInt(src.OutHiddenSize, 3584)
	nHeads := optInt(src.NumHeads, 16)
	patchSize, err := parseSquareSize(src.PatchSize, 14, "patch_size")
	if err != nil {
		return Qwen25VLConfig{}, fmt.Errorf("qwen2_5_vl: %w", err)
	}
	tempPatch := optInt(src.TemporalPatchSize, 2)
	mergeSize := optInt(src.SpatialMergeSize, 2)
	windowSize := optInt(src.WindowSize, 112)
	act, err := parseActivation(optStr(src.HiddenAct, "silu"))
	if err != nil {
		return Qwen25VLConfig{}, fmt.Errorf("qwen2_5_vl hidden_act: %w", err)
	}

	fullAtt := []int{7, 15, 23, 31}
	if len(src.FullAttBlockIndexes) > 0 && string(src.FullAttBlockIndexes) != "null" {
		var idxs []int
		if err := json.Unmarshal(src.FullAttBlockIndexes, &idxs); err != nil {
			return Qwen25VLConfig{}, fmt.Errorf("qwen2_5_vl: invalid fullatt_block_indexes: %w", err)
		}
		fullAtt = idxs
	}

	if depth <= 0 || hidden <= 0 || inter <= 0 || outHidden <= 0 || nHeads <= 0 || inChannels <= 0 || patchSize <= 0 || tempPatch <= 0 || mergeSize <= 0 || windowSize <= 0 {
		return Qwen25VLConfig{}, fmt.Errorf("qwen2_5_vl: dimensions must be positive (depth=%d hidden=%d inter=%d out=%d heads=%d chans=%d patch=%d temp=%d merge=%d window=%d)",
			depth, hidden, inter, outHidden, nHeads, inChannels, patchSize, tempPatch, mergeSize, windowSize)
	}
	if hidden%nHeads != 0 {
		return Qwen25VLConfig{}, fmt.Errorf("qwen2_5_vl: hidden_size (%d) not divisible by num_heads (%d)", hidden, nHeads)
	}
	headDim := hidden / nHeads
	if headDim%4 != 0 {
		return Qwen25VLConfig{}, fmt.Errorf("qwen2_5_vl: head_dim (%d) must be divisible by 4 for 2D RoPE", headDim)
	}
	if windowSize/mergeSize/patchSize <= 0 {
		return Qwen25VLConfig{}, fmt.Errorf("qwen2_5_vl: window_size (%d) smaller than spatial_merge_size*patch_size (%d)", windowSize, mergeSize*patchSize)
	}

	return Qwen25VLConfig{
		Depth:               depth,
		HiddenSize:          hidden,
		IntermediateSize:    inter,
		OutHiddenSize:       outHidden,
		NumHeads:            nHeads,
		HeadDim:             headDim,
		InChannels:          inChannels,
		PatchSize:           patchSize,
		TemporalPatchSize:   tempPatch,
		PatchInputDim:       inChannels * tempPatch * patchSize * patchSize,
		SpatialMergeSize:    mergeSize,
		WindowSize:          windowSize,
		FullAttBlockIndexes: fullAtt,
		HiddenAct:           act,
	}, nil
}

// Qwen25VLOutput holds the outputs of Qwen25VLModel.Forward.
type Qwen25VLOutput struct {
	// LastHiddenState is [totalPatches][hiddenSize] in windowed block order,
	// matching HF Qwen2_5_VisionTransformerPretrainedModel.forward last_hidden_state.
	LastHiddenState [][]float64
	// PoolerOutput is [totalMerged][outHiddenSize] restored to original spatial
	// order after patch merging, matching HF pooler_output.
	PoolerOutput [][]float64
}

type qwen25VLBlock struct {
	norm1W     []float64
	qW, kW, vW weightMatrix
	qB, kB, vB []float64
	projW      weightMatrix
	projB      []float64
	norm2W     []float64
	mlp        gatedMLPWeights
}

type qwen25VLMerger struct {
	lnQW  []float64
	mlp0W weightMatrix
	mlp0B []float64
	mlp2W weightMatrix
	mlp2B []float64
}

// Qwen25VLModel holds loaded weights for Qwen2_5_VisionTransformerPretrainedModel.
// Call Close when done to unmap the underlying safetensors store.
type Qwen25VLModel struct {
	cfg     Qwen25VLConfig
	store   *safetensors.Store
	patchW  weightMatrix // [hiddenSize, inChannels, temporalPatchSize, patchSize, patchSize]
	blocks  []qwen25VLBlock
	merger  qwen25VLMerger
	invFreq []float64 // [headDim/4]
	fullAtt map[int]bool
}

// Config returns the resolved Qwen2.5-VL vision configuration.
func (m *Qwen25VLModel) Config() Qwen25VLConfig { return m.cfg }

// Close releases the underlying safetensors mapping.
func (m *Qwen25VLModel) Close() error {
	if m == nil || m.store == nil {
		return nil
	}
	return m.store.Close()
}

// LoadQwen25VL opens a Qwen2.5-VL vision checkpoint directory (config.json +
// safetensors) and validates all tensor shapes.
func LoadQwen25VL(dir string) (*Qwen25VLModel, error) {
	rawCfg, err := os.ReadFile(filepath.Join(dir, "config.json"))
	if err != nil {
		return nil, fmt.Errorf("read config.json: %w", err)
	}
	cfg, err := ParseQwen25VLConfig(rawCfg)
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
		return nil, fmt.Errorf("qwen2_5_vl: %w", err)
	}

	h := cfg.HiddenSize
	inter := cfg.IntermediateSize
	mergeDim := h * cfg.SpatialMergeSize * cfg.SpatialMergeSize

	patchView, err := viewTensor(store, pfx+"patch_embed.proj.weight",
		h, cfg.InChannels, cfg.TemporalPatchSize, cfg.PatchSize, cfg.PatchSize)
	if err != nil {
		return nil, err
	}

	blocks := make([]qwen25VLBlock, cfg.Depth)
	for i := range cfg.Depth {
		bp := fmt.Sprintf("%sblocks.%d.", pfx, i)
		var b qwen25VLBlock
		if b.norm1W, err = readTensor(store, bp+"norm1.weight", h); err != nil {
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
		b.mlp = gatedMLPWeights{hiddenDim: h, interDim: inter, act: cfg.HiddenAct}
		if v, err = viewTensor(store, bp+"mlp.gate_proj.weight", inter, h); err != nil {
			return nil, err
		}
		b.mlp.gateWeight = matrixFromView(v)
		if b.mlp.gateBias, err = readTensor(store, bp+"mlp.gate_proj.bias", inter); err != nil {
			return nil, err
		}
		if v, err = viewTensor(store, bp+"mlp.up_proj.weight", inter, h); err != nil {
			return nil, err
		}
		b.mlp.upWeight = matrixFromView(v)
		if b.mlp.upBias, err = readTensor(store, bp+"mlp.up_proj.bias", inter); err != nil {
			return nil, err
		}
		if v, err = viewTensor(store, bp+"mlp.down_proj.weight", h, inter); err != nil {
			return nil, err
		}
		b.mlp.downWeight = matrixFromView(v)
		if b.mlp.downBias, err = readTensor(store, bp+"mlp.down_proj.bias", h); err != nil {
			return nil, err
		}
		blocks[i] = b
	}

	var merger qwen25VLMerger
	if merger.lnQW, err = readTensor(store, pfx+"merger.ln_q.weight", h); err != nil {
		return nil, err
	}
	m0W, err := viewTensor(store, pfx+"merger.mlp.0.weight", mergeDim, mergeDim)
	if err != nil {
		return nil, err
	}
	merger.mlp0W = matrixFromView(m0W)
	if merger.mlp0B, err = readTensor(store, pfx+"merger.mlp.0.bias", mergeDim); err != nil {
		return nil, err
	}
	m2W, err := viewTensor(store, pfx+"merger.mlp.2.weight", cfg.OutHiddenSize, mergeDim)
	if err != nil {
		return nil, err
	}
	merger.mlp2W = matrixFromView(m2W)
	if merger.mlp2B, err = readTensor(store, pfx+"merger.mlp.2.bias", cfg.OutHiddenSize); err != nil {
		return nil, err
	}

	fullAtt := make(map[int]bool, len(cfg.FullAttBlockIndexes))
	for _, idx := range cfg.FullAttBlockIndexes {
		fullAtt[idx] = true
	}

	ok = true
	return &Qwen25VLModel{
		cfg:     cfg,
		store:   store,
		patchW:  matrixFromView(patchView),
		blocks:  blocks,
		merger:  merger,
		invFreq: vision2DRoPEInvFreq(cfg.HeadDim/2, qwen25VLRoPETheta),
		fullAtt: fullAtt,
	}, nil
}

// Forward runs Qwen2_5_VisionTransformerPretrainedModel over pre-flattened
// patch pixel values [totalPatches][patchInputDim] and per-image/video grids
// gridTHW [numItems][3] = (t, h, w).
func (m *Qwen25VLModel) Forward(pixelValues [][]float64, gridTHW [][3]int) (*Qwen25VLOutput, error) {
	cfg := m.cfg
	totalPatches, err := validateGridTHW("qwen2_5_vl", gridTHW, cfg.SpatialMergeSize)
	if err != nil {
		return nil, err
	}
	if len(pixelValues) != totalPatches {
		return nil, fmt.Errorf("qwen2_5_vl: pixel_values rows %d != grid_thw total patches %d", len(pixelValues), totalPatches)
	}
	for i, row := range pixelValues {
		if len(row) != cfg.PatchInputDim {
			return nil, fmt.Errorf("qwen2_5_vl: pixel_values[%d] len %d != %d", i, len(row), cfg.PatchInputDim)
		}
	}

	h := cfg.HiddenSize
	mergeUnit := cfg.SpatialMergeSize * cfg.SpatialMergeSize
	nMerged := totalPatches / mergeUnit

	// Patch embedding: Conv3d with kernel==stride on pre-flattened patches is a linear projection.
	hidden := linearBatch(pixelValues, m.patchW, nil, h, cfg.PatchInputDim)

	// Window reordering and attention segment boundaries.
	windowIndex, cuWindowSeqlens := qwen25VLWindowIndex(gridTHW, cfg.SpatialMergeSize, cfg.WindowSize, cfg.PatchSize)
	cuSeqlens := visionCuSeqlens(gridTHW)

	// Reorder patch tokens into window order in units of spatial_merge_unit.
	reordered := make([][]float64, totalPatches)
	for dstM, srcM := range windowIndex {
		for u := range mergeUnit {
			reordered[dstM*mergeUnit+u] = hidden[srcM*mergeUnit+u]
		}
	}
	hidden = reordered

	// 2D rotary embeddings computed in original patch order, then window-reordered.
	posIDs := visionPositionIDs(gridTHW, cfg.SpatialMergeSize)
	reorderedPos := make([][2]int, totalPatches)
	for dstM, srcM := range windowIndex {
		for u := range mergeUnit {
			reorderedPos[dstM*mergeUnit+u] = posIDs[srcM*mergeUnit+u]
		}
	}
	cosTable, sinTable := vision2DRoPECosSin(reorderedPos, m.invFreq)

	fullRange := cuSeqlensKeyRange(cuSeqlens, totalPatches)
	winRange := cuSeqlensKeyRange(cuWindowSeqlens, totalPatches)
	scale := 1.0 / math.Sqrt(float64(cfg.HeadDim))

	for layerNum := range m.blocks {
		b := &m.blocks[layerNum]
		keyRange := winRange
		if m.fullAtt[layerNum] {
			keyRange = fullRange
		}

		norm1 := make([][]float64, totalPatches)
		for pos := range totalPatches {
			norm1[pos] = rmsNorm(hidden[pos], b.norm1W, qwen25VLRMSNormEps)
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
			norm2[pos] = rmsNorm(hidden[pos], b.norm2W, qwen25VLRMSNormEps)
		}
		mlpOut := evalGatedMLP(norm2, &b.mlp)
		addResidual(hidden, mlpOut)
	}

	// Patch merger: ln_q per patch token, reshape to [nMerged, h*mergeUnit],
	// then Linear -> exact GELU -> Linear, then undo window permutation.
	mergeDim := h * mergeUnit
	mergedIn := make([][]float64, nMerged)
	for mIdx := range nMerged {
		row := make([]float64, mergeDim)
		for u := range mergeUnit {
			normed := rmsNorm(hidden[mIdx*mergeUnit+u], m.merger.lnQW, qwen25VLRMSNormEps)
			copy(row[u*h:(u+1)*h], normed)
		}
		mergedIn[mIdx] = row
	}
	mMid := linearBatch(mergedIn, m.merger.mlp0W, m.merger.mlp0B, mergeDim, mergeDim)
	for i := range mMid {
		for j, v := range mMid[i] {
			mMid[i][j] = applyAct(v, ActGELU)
		}
	}
	mergedWin := linearBatch(mMid, m.merger.mlp2W, m.merger.mlp2B, cfg.OutHiddenSize, mergeDim)

	// Restore original merged-token ordering (merged_hidden_states[argsort(window_index)]).
	pooler := make([][]float64, nMerged)
	for dstM, srcM := range windowIndex {
		pooler[srcM] = mergedWin[dstM]
	}

	return &Qwen25VLOutput{
		LastHiddenState: hidden,
		PoolerOutput:    pooler,
	}, nil
}

// loadFusedQKV loads a fused [3*h, h] QKV projection (layout [3, numHeads, headDim])
// and optional [3*h] bias into separate Q, K, V views and bias slices.
func loadFusedQKV(store *safetensors.Store, weightName, biasName string, h int, hasBias bool) (
	qW, kW, vW weightMatrix, qB, kB, vB []float64, err error,
) {
	qkvView, err := viewTensor(store, weightName, 3*h, h)
	if err != nil {
		return weightMatrix{}, weightMatrix{}, weightMatrix{}, nil, nil, nil, err
	}
	qv, err := qkvView.SliceRows(0, h)
	if err != nil {
		return weightMatrix{}, weightMatrix{}, weightMatrix{}, nil, nil, nil, err
	}
	kv, err := qkvView.SliceRows(h, 2*h)
	if err != nil {
		return weightMatrix{}, weightMatrix{}, weightMatrix{}, nil, nil, nil, err
	}
	vv, err := qkvView.SliceRows(2*h, 3*h)
	if err != nil {
		return weightMatrix{}, weightMatrix{}, weightMatrix{}, nil, nil, nil, err
	}
	if hasBias {
		b, err := readTensor(store, biasName, 3*h)
		if err != nil {
			return weightMatrix{}, weightMatrix{}, weightMatrix{}, nil, nil, nil, err
		}
		qB, kB, vB = b[:h], b[h:2*h], b[2*h:3*h]
	}
	return matrixFromView(qv), matrixFromView(kv), matrixFromView(vv), qB, kB, vB, nil
}

// validateGridTHW checks grid_thw entries are positive and divisible by mergeSize,
// returning the total number of patches across all entries.
func validateGridTHW(family string, gridTHW [][3]int, mergeSize int) (int, error) {
	if len(gridTHW) == 0 {
		return 0, fmt.Errorf("%s: grid_thw must be non-empty", family)
	}
	total := 0
	for i, g := range gridTHW {
		t, gh, gw := g[0], g[1], g[2]
		if t <= 0 || gh <= 0 || gw <= 0 {
			return 0, fmt.Errorf("%s: grid_thw[%d] = %v must be positive", family, i, g)
		}
		if gh%mergeSize != 0 || gw%mergeSize != 0 {
			return 0, fmt.Errorf("%s: grid_thw[%d] spatial dims (%d, %d) not divisible by spatial_merge_size %d", family, i, gh, gw, mergeSize)
		}
		total += t * gh * gw
	}
	return total, nil
}

// visionPositionIDs computes block-major (row, col) patch coordinates matching
// HF transformers.vision_utils.get_vision_position_ids (include_temporal=False).
func visionPositionIDs(gridTHW [][3]int, mergeSize int) [][2]int {
	total := 0
	for _, g := range gridTHW {
		total += g[0] * g[1] * g[2]
	}
	coords := make([][2]int, 0, total)
	for _, g := range gridTHW {
		t, gh, gw := g[0], g[1], g[2]
		bh := gh / mergeSize
		bw := gw / mergeSize
		for range t {
			for by := range bh {
				for bx := range bw {
					for dy := range mergeSize {
						for dx := range mergeSize {
							coords = append(coords, [2]int{by*mergeSize + dy, bx*mergeSize + dx})
						}
					}
				}
			}
		}
	}
	return coords
}

// visionCuSeqlens computes per-frame cumulative sequence lengths matching
// HF transformers.vision_utils.get_vision_cu_seqlens(merge_temporal=False).
func visionCuSeqlens(gridTHW [][3]int) []int {
	cu := []int{0}
	for _, g := range gridTHW {
		t, gh, gw := g[0], g[1], g[2]
		frameLen := gh * gw
		for range t {
			cu = append(cu, cu[len(cu)-1]+frameLen)
		}
	}
	return cu
}

// cuSeqlensKeyRange turns cumulative segment boundaries [0, s1, s2, ..., total]
// into a keyRange lookup function for attendHeads.
func cuSeqlensKeyRange(cuSeqlens []int, total int) func(int) (int, int) {
	starts := make([]int, total)
	ends := make([]int, total)
	for seg := range len(cuSeqlens) - 1 {
		lo, hi := cuSeqlens[seg], cuSeqlens[seg+1]
		for pos := lo; pos < hi; pos++ {
			starts[pos] = lo
			ends[pos] = hi
		}
	}
	return func(pos int) (int, int) { return starts[pos], ends[pos] }
}

// vision2DRoPEInvFreq computes 1 / theta^(2k / dim) for k = 0 .. dim/2-1,
// matching Qwen2_5_VisionRotaryEmbedding / Qwen3VLVisionRotaryEmbedding / GlmOcrVisionRotaryEmbedding.
func vision2DRoPEInvFreq(dim int, theta float64) []float64 {
	n := dim / 2
	invFreq := make([]float64, n)
	for k := range n {
		invFreq[k] = 1.0 / fmath.Pow(theta, float64(2*k)/float64(dim))
	}
	return invFreq
}

// vision2DRoPECosSin builds per-token [2*len(invFreq)] cos and sin tables by
// concatenating row*invFreq and col*invFreq, matching HF's
// (position_ids.unsqueeze(-1) * inv_freq).flatten(1) followed by cat(emb, emb).
func vision2DRoPECosSin(coords [][2]int, invFreq []float64) (cosTable, sinTable [][]float64) {
	nFreq := len(invFreq)
	half := 2 * nFreq
	cosTable = make([][]float64, len(coords))
	sinTable = make([][]float64, len(coords))
	for pos, rc := range coords {
		r := float64(rc[0])
		c := float64(rc[1])
		cs := make([]float64, half)
		sn := make([]float64, half)
		for k := range nFreq {
			angR := r * invFreq[k]
			cs[k] = fmath.Cos(angR)
			sn[k] = fmath.Sin(angR)
			angC := c * invFreq[k]
			cs[nFreq+k] = fmath.Cos(angC)
			sn[nFreq+k] = fmath.Sin(angC)
		}
		cosTable[pos] = cs
		sinTable[pos] = sn
	}
	return cosTable, sinTable
}

// qwen25VLWindowIndex computes window_index (merged-token permutation) and
// cu_window_seqlens (patch-token cumulative boundaries), matching HF
// transformers.vision_utils.get_vision_window_index.
func qwen25VLWindowIndex(gridTHW [][3]int, mergeSize, windowSize, patchSize int) ([]int, []int) {
	vitWin := windowSize / mergeSize / patchSize
	mergeUnit := mergeSize * mergeSize
	var windowIndex []int
	cuWindow := []int{0}
	indexOffset := 0

	for _, g := range gridTHW {
		gridT, gridH, gridW := g[0], g[1], g[2]
		llmH := gridH / mergeSize
		llmW := gridW / mergeSize
		padH := vitWin - llmH%vitWin
		padW := vitWin - llmW%vitWin
		nWinH := (llmH + padH) / vitWin
		nWinW := (llmW + padW) / vitWin

		for t := range gridT {
			for wh := range nWinH {
				for ww := range nWinW {
					cnt := 0
					for dy := range vitWin {
						r := wh*vitWin + dy
						if r >= llmH {
							continue
						}
						for dx := range vitWin {
							c := ww*vitWin + dx
							if c >= llmW {
								continue
							}
							idx := (t*llmH+r)*llmW + c
							windowIndex = append(windowIndex, indexOffset+idx)
							cnt++
						}
					}
					if cnt > 0 {
						cuWindow = append(cuWindow, cuWindow[len(cuWindow)-1]+cnt*mergeUnit)
					}
				}
			}
		}
		indexOffset += gridT * llmH * llmW
	}
	return windowIndex, slices.Compact(cuWindow)
}
