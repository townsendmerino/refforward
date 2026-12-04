// Shared non-causal block-drafter trunk for DFlash and DSpark speculative
// drafters. Both families fuse captured target hidden states via
// hidden_norm(fc(concat(taps))), run N pre-RMSNorm transformer layers with
// non-causal cross-attention over [fused_context || normed_block] and split
// absolute RoPE (K at [offset, offset+ctx+block), Q at [offset+ctx, offset+ctx+block)),
// and finish with a final RMSNorm.

package heads

import (
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"slices"

	"github.com/townsendmerino/refforward/safetensors"
)

// BlockDraftConfig holds the resolved hyperparameters shared by DFlash and
// DSpark drafter checkpoints.
type BlockDraftConfig struct {
	ModelType        string
	HiddenSize       int
	IntermediateSize int
	NumHiddenLayers  int
	NumAttnHeads     int
	NumKVHeads       int
	HeadDim          int
	VocabSize        int
	RMSNormEps       float64
	RoPETheta        float64
	AttentionBias    bool
	BlockSize        int
	MaskTokenID      int
	TargetLayerIDs   []int
	HasQKNorm        bool
}

type rawBlockDraftRoPE struct {
	RoPEType            string   `json:"rope_type"`
	Type                string   `json:"type"`
	RoPETheta           *float64 `json:"rope_theta"`
	Factor              *float64 `json:"factor"`
	PartialRotaryFactor *float64 `json:"partial_rotary_factor"`
}

type rawBlockDraftConfig struct {
	ModelType            string             `json:"model_type"`
	Architectures        []string           `json:"architectures"`
	HiddenSize           int                `json:"hidden_size"`
	IntermediateSize     int                `json:"intermediate_size"`
	NumHiddenLayers      int                `json:"num_hidden_layers"`
	NumAttnHeads         int                `json:"num_attention_heads"`
	NumKVHeads           int                `json:"num_key_value_heads"`
	HeadDim              int                `json:"head_dim"`
	VocabSize            int                `json:"vocab_size"`
	RMSNormEps           *float64           `json:"rms_norm_eps"`
	HiddenAct            string             `json:"hidden_act"`
	AttentionBias        bool               `json:"attention_bias"`
	RoPETheta            *float64           `json:"rope_theta"`
	RoPEParameters       *rawBlockDraftRoPE `json:"rope_parameters"`
	RoPEScaling          *rawBlockDraftRoPE `json:"rope_scaling"`
	PartialRotaryFactor  *float64           `json:"partial_rotary_factor"`
	LayerTypes           []string           `json:"layer_types"`
	SlidingWindow        *int               `json:"sliding_window"`
	UseSlidingWindow     *bool              `json:"use_sliding_window"`
	BlockSize            int                `json:"block_size"`
	MaskTokenID          *int               `json:"mask_token_id"`
	TargetLayerIDs       []int              `json:"target_layer_ids"`
	AuxHiddenStateLayers []int              `json:"aux_hidden_state_layer_ids"`
	DFlashConfig         *struct {
		BlockSize            int   `json:"block_size"`
		MaskTokenID          *int  `json:"mask_token_id"`
		TargetLayerIDs       []int `json:"target_layer_ids"`
		AuxHiddenStateLayers []int `json:"aux_hidden_state_layer_ids"`
	} `json:"dflash_config"`

	// DSpark-specific fields (parsed by LoadDSpark, rejected if misused).
	MarkovRank               int      `json:"markov_rank"`
	MarkovHeadType           string   `json:"markov_head_type"`
	EnableConfidenceHead     *bool    `json:"enable_confidence_head"`
	ConfidenceHeadAlpha      *float64 `json:"confidence_head_alpha"`
	ConfidenceHeadWithMarkov *bool    `json:"confidence_head_with_markov"`
}

func parseRawBlockDraftConfig(dir string) (rawBlockDraftConfig, BlockDraftConfig, error) {
	rawBytes, err := os.ReadFile(filepath.Join(dir, "config.json"))
	if err != nil {
		return rawBlockDraftConfig{}, BlockDraftConfig{}, fmt.Errorf("read config.json: %w", err)
	}
	var raw rawBlockDraftConfig
	if err := json.Unmarshal(rawBytes, &raw); err != nil {
		return rawBlockDraftConfig{}, BlockDraftConfig{}, fmt.Errorf("parse config.json: %w", err)
	}
	cfg, err := resolveBlockDraftConfig(&raw)
	if err != nil {
		return rawBlockDraftConfig{}, BlockDraftConfig{}, err
	}
	return raw, cfg, nil
}

func resolveBlockDraftConfig(raw *rawBlockDraftConfig) (BlockDraftConfig, error) {
	if raw.HiddenSize <= 0 || raw.IntermediateSize <= 0 || raw.NumHiddenLayers <= 0 || raw.NumAttnHeads <= 0 {
		return BlockDraftConfig{}, fmt.Errorf("invalid block-drafter dimensions: hidden=%d inter=%d layers=%d heads=%d",
			raw.HiddenSize, raw.IntermediateSize, raw.NumHiddenLayers, raw.NumAttnHeads)
	}
	nKV := raw.NumKVHeads
	if nKV == 0 {
		nKV = raw.NumAttnHeads
	}
	if nKV <= 0 || raw.NumAttnHeads%nKV != 0 {
		return BlockDraftConfig{}, fmt.Errorf("num_attention_heads (%d) must be divisible by num_key_value_heads (%d)", raw.NumAttnHeads, nKV)
	}
	headDim := raw.HeadDim
	if headDim == 0 {
		if raw.HiddenSize%raw.NumAttnHeads != 0 {
			return BlockDraftConfig{}, fmt.Errorf("hidden_size (%d) not divisible by num_attention_heads (%d) with head_dim omitted", raw.HiddenSize, raw.NumAttnHeads)
		}
		headDim = raw.HiddenSize / raw.NumAttnHeads
	}
	if headDim <= 0 || headDim%2 != 0 {
		return BlockDraftConfig{}, fmt.Errorf("head_dim must be positive and even, got %d", headDim)
	}
	if raw.HiddenAct != "" && raw.HiddenAct != "silu" {
		return BlockDraftConfig{}, fmt.Errorf("hidden_act %q is not implemented for block drafters (want silu)", raw.HiddenAct)
	}

	eps := 1e-6
	if raw.RMSNormEps != nil {
		eps = *raw.RMSNormEps
	}
	if eps <= 0 || math.IsNaN(eps) || math.IsInf(eps, 0) {
		return BlockDraftConfig{}, fmt.Errorf("rms_norm_eps must be positive and finite, got %g", eps)
	}

	if raw.PartialRotaryFactor != nil && *raw.PartialRotaryFactor != 1.0 {
		return BlockDraftConfig{}, fmt.Errorf("partial_rotary_factor=%g is not implemented for block drafters", *raw.PartialRotaryFactor)
	}
	if len(raw.LayerTypes) > 0 {
		if len(raw.LayerTypes) != raw.NumHiddenLayers {
			return BlockDraftConfig{}, fmt.Errorf("layer_types length (%d) != num_hidden_layers (%d)", len(raw.LayerTypes), raw.NumHiddenLayers)
		}
		for i, lt := range raw.LayerTypes {
			if lt != "full_attention" {
				return BlockDraftConfig{}, fmt.Errorf("layer_types[%d]=%q is not implemented for block drafters (only full_attention)", i, lt)
			}
		}
	}
	if raw.UseSlidingWindow != nil && *raw.UseSlidingWindow {
		return BlockDraftConfig{}, fmt.Errorf("use_sliding_window=true is not implemented for block drafters")
	}
	if raw.SlidingWindow != nil {
		if *raw.SlidingWindow <= 0 {
			return BlockDraftConfig{}, fmt.Errorf("sliding_window must be positive, got %d", *raw.SlidingWindow)
		}
		if raw.UseSlidingWindow == nil || *raw.UseSlidingWindow {
			return BlockDraftConfig{}, fmt.Errorf("sliding_window=%d is not implemented for block drafters", *raw.SlidingWindow)
		}
	}

	// RoPE theta may appear top-level, under rope_parameters, or under legacy rope_scaling.
	var theta float64
	checkRoPE := func(field string, rc *rawBlockDraftRoPE) error {
		if rc == nil {
			return nil
		}
		rt := rc.RoPEType
		if rt == "" {
			rt = rc.Type
		} else if rc.Type != "" && rc.Type != rt {
			return fmt.Errorf("%s: conflicting rope_type %q and type %q", field, rt, rc.Type)
		}
		if rt != "" && rt != "default" {
			return fmt.Errorf("%s rope_type %q is not implemented for block drafters (want default)", field, rt)
		}
		if rc.Factor != nil && *rc.Factor != 1.0 {
			return fmt.Errorf("%s factor=%g is not implemented for block drafters", field, *rc.Factor)
		}
		if rc.PartialRotaryFactor != nil && *rc.PartialRotaryFactor != 1.0 {
			return fmt.Errorf("%s partial_rotary_factor=%g is not implemented for block drafters", field, *rc.PartialRotaryFactor)
		}
		if rc.RoPETheta != nil {
			if theta != 0 && theta != *rc.RoPETheta {
				return fmt.Errorf("conflicting rope_theta (%g) and %s.rope_theta (%g)", theta, field, *rc.RoPETheta)
			}
			theta = *rc.RoPETheta
		}
		return nil
	}
	if err := checkRoPE("rope_parameters", raw.RoPEParameters); err != nil {
		return BlockDraftConfig{}, err
	}
	if err := checkRoPE("rope_scaling", raw.RoPEScaling); err != nil {
		return BlockDraftConfig{}, err
	}
	if raw.RoPETheta != nil {
		if theta != 0 && theta != *raw.RoPETheta {
			return BlockDraftConfig{}, fmt.Errorf("conflicting rope_theta (%g) and nested rope_theta (%g)", *raw.RoPETheta, theta)
		}
		theta = *raw.RoPETheta
	}
	if theta == 0 {
		theta = 10000.0
	}
	if theta <= 0 || math.IsNaN(theta) || math.IsInf(theta, 0) {
		return BlockDraftConfig{}, fmt.Errorf("rope_theta must be positive and finite, got %g", theta)
	}

	// block_size, mask_token_id, and target_layer_ids may appear top-level or
	// nested inside dflash_config.
	blockSize := raw.BlockSize
	maskTokenID := -1
	if raw.MaskTokenID != nil {
		maskTokenID = *raw.MaskTokenID
	}
	targetLayers := raw.TargetLayerIDs
	if len(targetLayers) == 0 {
		targetLayers = raw.AuxHiddenStateLayers
	}
	if raw.DFlashConfig != nil {
		if raw.DFlashConfig.BlockSize != 0 {
			if blockSize != 0 && blockSize != raw.DFlashConfig.BlockSize {
				return BlockDraftConfig{}, fmt.Errorf("conflicting block_size (%d) and dflash_config.block_size (%d)", blockSize, raw.DFlashConfig.BlockSize)
			}
			blockSize = raw.DFlashConfig.BlockSize
		}
		if raw.DFlashConfig.MaskTokenID != nil {
			if maskTokenID >= 0 && maskTokenID != *raw.DFlashConfig.MaskTokenID {
				return BlockDraftConfig{}, fmt.Errorf("conflicting mask_token_id (%d) and dflash_config.mask_token_id (%d)", maskTokenID, *raw.DFlashConfig.MaskTokenID)
			}
			maskTokenID = *raw.DFlashConfig.MaskTokenID
		}
		nestedLayers := raw.DFlashConfig.TargetLayerIDs
		if len(nestedLayers) == 0 {
			nestedLayers = raw.DFlashConfig.AuxHiddenStateLayers
		}
		if len(nestedLayers) > 0 {
			if len(targetLayers) > 0 && !slices.Equal(targetLayers, nestedLayers) {
				return BlockDraftConfig{}, fmt.Errorf("conflicting target_layer_ids (%v) and dflash_config.target_layer_ids (%v)", targetLayers, nestedLayers)
			}
			targetLayers = nestedLayers
		}
	}
	if blockSize <= 0 {
		return BlockDraftConfig{}, fmt.Errorf("block_size must be positive, got %d", blockSize)
	}
	if len(targetLayers) == 0 {
		return BlockDraftConfig{}, fmt.Errorf("target_layer_ids must be non-empty")
	}

	return BlockDraftConfig{
		ModelType:        raw.ModelType,
		HiddenSize:       raw.HiddenSize,
		IntermediateSize: raw.IntermediateSize,
		NumHiddenLayers:  raw.NumHiddenLayers,
		NumAttnHeads:     raw.NumAttnHeads,
		NumKVHeads:       nKV,
		HeadDim:          headDim,
		VocabSize:        raw.VocabSize,
		RMSNormEps:       eps,
		RoPETheta:        theta,
		AttentionBias:    raw.AttentionBias,
		BlockSize:        blockSize,
		MaskTokenID:      maskTokenID,
		TargetLayerIDs:   slices.Clone(targetLayers),
	}, nil
}

type blockTrunkLayer struct {
	inputNorm    []float64
	postAttnNorm []float64

	qWeight safetensors.View
	kWeight safetensors.View
	vWeight safetensors.View
	oWeight safetensors.View
	qBias   []float64
	kBias   []float64
	vBias   []float64
	oBias   []float64
	qNorm   []float64
	kNorm   []float64

	gateWeight safetensors.View
	upWeight   safetensors.View
	downWeight safetensors.View
}

// blockTrunk holds the shared context-fusion and non-causal transformer trunk
// used by both DFlash and DSpark.
type blockTrunk struct {
	cfg        BlockDraftConfig
	fcWeight   safetensors.View // [hidden, len(TargetLayerIDs)*hidden]
	fcBias     []float64        // optional [hidden]
	hiddenNorm []float64        // [hidden]
	layers     []blockTrunkLayer
	finalNorm  []float64 // [hidden]
	invFreq    []float64 // [headDim/2]
}

func loadBlockTrunk(cfg *BlockDraftConfig, store *safetensors.Store) (*blockTrunk, error) {
	prefix := ""
	if !store.Has("fc.weight") && store.Has("model.fc.weight") {
		prefix = "model."
	}

	hSize := cfg.HiddenSize
	inter := cfg.IntermediateSize
	qDim := cfg.NumAttnHeads * cfg.HeadDim
	kvDim := cfg.NumKVHeads * cfg.HeadDim
	fcIn := len(cfg.TargetLayerIDs) * hSize

	fcWeight, err := viewTensor(store, prefix+"fc.weight", hSize, fcIn)
	if err != nil {
		return nil, err
	}
	var fcBias []float64
	if store.Has(prefix + "fc.bias") {
		if fcBias, err = readTensor(store, prefix+"fc.bias", hSize); err != nil {
			return nil, err
		}
	}
	hiddenNorm, err := readTensor(store, prefix+"hidden_norm.weight", hSize)
	if err != nil {
		return nil, err
	}
	finalNorm, err := readTensor(store, prefix+"norm.weight", hSize)
	if err != nil {
		return nil, err
	}

	layers := make([]blockTrunkLayer, cfg.NumHiddenLayers)
	hasQKNorm := false
	for i := range cfg.NumHiddenLayers {
		pfx := fmt.Sprintf("%slayers.%d.", prefix, i)
		l := &layers[i]

		if l.inputNorm, err = readTensor(store, pfx+"input_layernorm.weight", hSize); err != nil {
			return nil, err
		}
		if l.postAttnNorm, err = readTensor(store, pfx+"post_attention_layernorm.weight", hSize); err != nil {
			return nil, err
		}
		if l.qWeight, err = viewTensor(store, pfx+"self_attn.q_proj.weight", qDim, hSize); err != nil {
			return nil, err
		}
		if l.kWeight, err = viewTensor(store, pfx+"self_attn.k_proj.weight", kvDim, hSize); err != nil {
			return nil, err
		}
		if l.vWeight, err = viewTensor(store, pfx+"self_attn.v_proj.weight", kvDim, hSize); err != nil {
			return nil, err
		}
		if l.oWeight, err = viewTensor(store, pfx+"self_attn.o_proj.weight", hSize, qDim); err != nil {
			return nil, err
		}
		if cfg.AttentionBias {
			if l.qBias, err = readTensor(store, pfx+"self_attn.q_proj.bias", qDim); err != nil {
				return nil, err
			}
			if l.kBias, err = readTensor(store, pfx+"self_attn.k_proj.bias", kvDim); err != nil {
				return nil, err
			}
			if l.vBias, err = readTensor(store, pfx+"self_attn.v_proj.bias", kvDim); err != nil {
				return nil, err
			}
			if store.Has(pfx + "self_attn.o_proj.bias") {
				if l.oBias, err = readTensor(store, pfx+"self_attn.o_proj.bias", hSize); err != nil {
					return nil, err
				}
			}
		}

		qNormName := pfx + "self_attn.q_norm.weight"
		kNormName := pfx + "self_attn.k_norm.weight"
		hasQ, hasK := store.Has(qNormName), store.Has(kNormName)
		if hasQ != hasK {
			return nil, fmt.Errorf("layer %d: mismatched q_norm (%v) and k_norm (%v)", i, hasQ, hasK)
		}
		if i == 0 {
			hasQKNorm = hasQ
		} else if hasQ != hasQKNorm {
			return nil, fmt.Errorf("layer %d: inconsistent QK-norm presence (%v vs layer 0 %v)", i, hasQ, hasQKNorm)
		}
		if hasQ {
			if l.qNorm, err = readTensor(store, qNormName, cfg.HeadDim); err != nil {
				return nil, err
			}
			if l.kNorm, err = readTensor(store, kNormName, cfg.HeadDim); err != nil {
				return nil, err
			}
		}

		if l.gateWeight, err = viewTensor(store, pfx+"mlp.gate_proj.weight", inter, hSize); err != nil {
			return nil, err
		}
		if l.upWeight, err = viewTensor(store, pfx+"mlp.up_proj.weight", inter, hSize); err != nil {
			return nil, err
		}
		if l.downWeight, err = viewTensor(store, pfx+"mlp.down_proj.weight", hSize, inter); err != nil {
			return nil, err
		}
	}
	cfg.HasQKNorm = hasQKNorm

	return &blockTrunk{
		cfg:        *cfg,
		fcWeight:   fcWeight,
		fcBias:     fcBias,
		hiddenNorm: hiddenNorm,
		layers:     layers,
		finalNorm:  finalNorm,
		invFreq:    ropeInvFreq(cfg.HeadDim, cfg.RoPETheta),
	}, nil
}

// fuseContext concatenates len(TargetLayerIDs) captured target hidden-state
// tensors (each [ctxLen][hiddenSize]) along the channel dimension, projects
// them with fc, and applies hidden_norm.
func (t *blockTrunk) fuseContext(taps [][][]float64) ([][]float64, error) {
	wantTaps := len(t.cfg.TargetLayerIDs)
	if len(taps) != wantTaps {
		return nil, fmt.Errorf("fuseContext: got %d layer taps, want %d", len(taps), wantTaps)
	}
	ctxLen := len(taps[0])
	hSize := t.cfg.HiddenSize
	catDim := wantTaps * hSize

	concat := make([][]float64, ctxLen)
	for pos := range ctxLen {
		row := make([]float64, catDim)
		for k, tap := range taps {
			if len(tap) != ctxLen {
				return nil, fmt.Errorf("fuseContext: tap %d has length %d, want %d", k, len(tap), ctxLen)
			}
			if len(tap[pos]) != hSize {
				return nil, fmt.Errorf("fuseContext: tap %d pos %d width %d, want %d", k, pos, len(tap[pos]), hSize)
			}
			copy(row[k*hSize:(k+1)*hSize], tap[pos])
		}
		concat[pos] = row
	}
	projected := linearBatch(concat, t.fcWeight, t.fcBias, hSize, catDim)
	fused := make([][]float64, ctxLen)
	for pos := range ctxLen {
		fused[pos] = rmsNorm(projected[pos], t.hiddenNorm, t.cfg.RMSNormEps)
	}
	return fused, nil
}

// forwardTrunk runs all trunk layers and the final RMSNorm over blockIn
// ([blockLen][hidden]) attending non-causally to [fusedCtx || normedBlock].
// Position IDs start at ctxOffset (0 for the initial drafting round).
// It returns each layer's residual output and the final normed trunk output.
func (t *blockTrunk) forwardTrunk(fusedCtx, blockIn [][]float64, ctxOffset int) (layerOuts [][][]float64, trunkOut [][]float64, err error) {
	hSize := t.cfg.HiddenSize
	if len(blockIn) == 0 {
		return nil, nil, fmt.Errorf("forwardTrunk: empty blockIn")
	}
	if ctxOffset < 0 {
		return nil, nil, fmt.Errorf("forwardTrunk: negative ctxOffset %d", ctxOffset)
	}
	for i, row := range fusedCtx {
		if len(row) != hSize {
			return nil, nil, fmt.Errorf("forwardTrunk: fusedCtx[%d] width %d, want %d", i, len(row), hSize)
		}
	}
	for i, row := range blockIn {
		if len(row) != hSize {
			return nil, nil, fmt.Errorf("forwardTrunk: blockIn[%d] width %d, want %d", i, len(row), hSize)
		}
	}

	x := cloneRows(blockIn)
	layerOuts = make([][][]float64, len(t.layers))
	for i := range t.layers {
		x = t.runLayer(&t.layers[i], fusedCtx, x, ctxOffset)
		layerOuts[i] = cloneRows(x)
	}

	trunkOut = make([][]float64, len(x))
	for pos := range x {
		trunkOut[pos] = rmsNorm(x[pos], t.finalNorm, t.cfg.RMSNormEps)
	}
	return layerOuts, trunkOut, nil
}

func (t *blockTrunk) runLayer(l *blockTrunkLayer, fusedCtx, block [][]float64, ctxOffset int) [][]float64 {
	cfg := &t.cfg
	hSize := cfg.HiddenSize
	headDim := cfg.HeadDim
	nHeads := cfg.NumAttnHeads
	nKV := cfg.NumKVHeads
	qDim := nHeads * headDim
	kvDim := nKV * headDim
	ctxLen := len(fusedCtx)
	blockLen := len(block)

	// Normalize only the block input; fusedCtx is already normalized by hidden_norm.
	h := make([][]float64, blockLen)
	for pos := range blockLen {
		h[pos] = rmsNorm(block[pos], l.inputNorm, cfg.RMSNormEps)
	}

	qs := linearBatch(h, l.qWeight, l.qBias, qDim, hSize)

	kBlk := linearBatch(h, l.kWeight, l.kBias, kvDim, hSize)
	vBlk := linearBatch(h, l.vWeight, l.vBias, kvDim, hSize)
	var ks, vs [][]float64
	if ctxLen > 0 {
		kCtx := linearBatch(fusedCtx, l.kWeight, l.kBias, kvDim, hSize)
		vCtx := linearBatch(fusedCtx, l.vWeight, l.vBias, kvDim, hSize)
		ks = make([][]float64, ctxLen+blockLen)
		vs = make([][]float64, ctxLen+blockLen)
		copy(ks[:ctxLen], kCtx)
		copy(ks[ctxLen:], kBlk)
		copy(vs[:ctxLen], vCtx)
		copy(vs[ctxLen:], vBlk)
	} else {
		ks = kBlk
		vs = vBlk
	}

	if l.qNorm != nil {
		for pos := range blockLen {
			for hd := range nHeads {
				lo := hd * headDim
				copy(qs[pos][lo:lo+headDim], rmsNorm(qs[pos][lo:lo+headDim], l.qNorm, cfg.RMSNormEps))
			}
		}
		for pos := range len(ks) {
			for hd := range nKV {
				lo := hd * headDim
				copy(ks[pos][lo:lo+headDim], rmsNorm(ks[pos][lo:lo+headDim], l.kNorm, cfg.RMSNormEps))
			}
		}
	}

	// Split RoPE: Q uses suffix positions [ctxOffset+ctxLen, ctxOffset+ctxLen+blockLen),
	// while K spans [ctxOffset, ctxOffset+ctxLen+blockLen).
	for pos := range blockLen {
		applyRoPEAt(qs[pos], nHeads, headDim, ctxOffset+ctxLen+pos, t.invFreq)
	}
	for pos := range len(ks) {
		applyRoPEAt(ks[pos], nKV, headDim, ctxOffset+pos, t.invFreq)
	}

	attnOut := attendNonCausal(qs, ks, vs, nHeads, nKV, headDim)
	oOut := linearBatch(attnOut, l.oWeight, l.oBias, hSize, qDim)

	x := make([][]float64, blockLen)
	for pos := range blockLen {
		row := make([]float64, hSize)
		for d := range hSize {
			row[d] = block[pos][d] + oOut[pos][d]
		}
		x[pos] = row
	}

	mh := make([][]float64, blockLen)
	for pos := range blockLen {
		mh[pos] = rmsNorm(x[pos], l.postAttnNorm, cfg.RMSNormEps)
	}
	gate := linearBatch(mh, l.gateWeight, nil, cfg.IntermediateSize, hSize)
	up := linearBatch(mh, l.upWeight, nil, cfg.IntermediateSize, hSize)
	mid := make([][]float64, blockLen)
	for pos := range blockLen {
		row := make([]float64, cfg.IntermediateSize)
		for i := range cfg.IntermediateSize {
			row[i] = silu(gate[pos][i]) * up[pos][i]
		}
		mid[pos] = row
	}
	mlpOut := linearBatch(mid, l.downWeight, nil, hSize, cfg.IntermediateSize)
	for pos := range blockLen {
		for d := range hSize {
			x[pos][d] += mlpOut[pos][d]
		}
	}
	return x
}

// DFlash is a block-diffusion speculative drafter whose embedding and LM head
// are borrowed from its paired target model.
type DFlash struct {
	store *safetensors.Store
	trunk *blockTrunk
}

// LoadDFlash loads a DFlash drafter checkpoint directory containing config.json
// and safetensors weights. Call Close when finished.
func LoadDFlash(dir string) (*DFlash, error) {
	_, cfg, err := parseRawBlockDraftConfig(dir)
	if err != nil {
		return nil, err
	}
	store, err := safetensors.OpenDir(dir)
	if err != nil {
		return nil, fmt.Errorf("open weights in %s: %w", dir, err)
	}
	trunk, err := loadBlockTrunk(&cfg, store)
	if err != nil {
		_ = store.Close()
		return nil, err
	}
	return &DFlash{store: store, trunk: trunk}, nil
}

// Close releases the underlying safetensors memory mappings.
func (d *DFlash) Close() error {
	if d == nil || d.store == nil {
		return nil
	}
	return d.store.Close()
}

// Config returns the resolved DFlash configuration.
func (d *DFlash) Config() BlockDraftConfig {
	return d.trunk.cfg
}

// FuseContext projects and normalizes the captured target layer hidden states.
func (d *DFlash) FuseContext(taps [][][]float64) ([][]float64, error) {
	return d.trunk.fuseContext(taps)
}

// ForwardTrunk runs the DFlash denoiser trunk over fusedCtx ([ctxLen][hidden])
// and blockIn ([blockLen][hidden]) at position offset ctxOffset, returning each
// layer's output and the final normed trunk output.
func (d *DFlash) ForwardTrunk(fusedCtx, blockIn [][]float64, ctxOffset int) (layerOuts [][][]float64, trunkOut [][]float64, err error) {
	return d.trunk.forwardTrunk(fusedCtx, blockIn, ctxOffset)
}

// ProjectDraftLogits projects trunkOut[1:] (slots 1..B-1; slot 0 is the anchor)
// through a borrowed target lm_head weight of shape [vocabSize, hiddenSize].
func (d *DFlash) ProjectDraftLogits(trunkOut [][]float64, lmHead safetensors.View) ([][]float64, error) {
	if len(trunkOut) < 2 {
		return nil, fmt.Errorf("ProjectDraftLogits: trunkOut length %d < 2", len(trunkOut))
	}
	if len(lmHead.Shape) != 2 || lmHead.Shape[1] != d.trunk.cfg.HiddenSize {
		return nil, fmt.Errorf("ProjectDraftLogits: lmHead shape %v, want [vocab, %d]", lmHead.Shape, d.trunk.cfg.HiddenSize)
	}
	return linearBatch(trunkOut[1:], lmHead, nil, lmHead.Shape[0], d.trunk.cfg.HiddenSize), nil
}
