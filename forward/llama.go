// Package forward runs naive float64 reference forward passes over Hugging Face
// checkpoints loaded through refforward's own config and safetensors packages.
package forward

import (
	"fmt"
	"math"
	"path/filepath"
	"slices"
	"time"

	"github.com/townsendmerino/refforward/config"
	"github.com/townsendmerino/refforward/safetensors"
)

// ProgressKind identifies the granularity of a Progress event.
type ProgressKind int

const (
	// ProgressLayer is emitted after each transformer layer completes.
	ProgressLayer ProgressKind = iota
	// ProgressStep is emitted after each full-sequence forward pass completes.
	ProgressStep
)

// Progress describes forward-pass progress reported to an optional callback.
type Progress struct {
	Kind        ProgressKind
	Step        int           // 1-based forward pass index
	TotalSteps  int           // total forward passes in this call
	Layer       int           // 1-based layer index
	TotalLayers int           // total layers in the model
	SeqLen      int           // sequence length of the current forward pass
	Elapsed     time.Duration // elapsed time since the call began
}

// ProgressFunc is an optional callback invoked as forward passes progress.
type ProgressFunc func(Progress)

type llamaLayer struct {
	inputNorm    []float64
	qWeight      weightMatrix
	qBias        []float64
	kWeight      weightMatrix
	kBias        []float64
	vWeight      weightMatrix
	vBias        []float64
	oWeight      weightMatrix
	oBias        []float64
	postAttnNorm []float64
	gateWeight   weightMatrix
	upWeight     weightMatrix
	downWeight   weightMatrix
}

// Model holds a loaded Llama-cluster checkpoint with weight matrices backed by
// raw safetensors views and small 1D vectors (norms, biases) decoded to float64.
type Model struct {
	cfg         config.Llama
	store       *safetensors.Store
	embedTokens safetensors.View
	layers      []llamaLayer
	finalNorm   []float64
	lmHead      weightMatrix
	invFreq     []float64
	closed      bool // weight views point into unmapped memory once set
}

// Load reads config.json and opens safetensors weights from dir.
// Call Close when done to release memory mappings.
func Load(dir string) (*Model, error) {
	cfg, err := config.LoadFile(filepath.Join(dir, "config.json"))
	if err != nil {
		return nil, err
	}
	store, err := safetensors.OpenDir(dir)
	if err != nil {
		return nil, err
	}
	m, err := loadFromStore(cfg, store)
	if err != nil {
		_ = store.Close()
		return nil, err
	}
	return m, nil
}

// Close releases the underlying safetensors store and any memory mappings.
func (m *Model) Close() error {
	if m == nil || m.store == nil {
		return nil
	}
	m.closed = true
	return m.store.Close()
}

func loadFromStore(cfg config.Llama, store *safetensors.Store) (*Model, error) {
	embedName := "model.embed_tokens.weight"
	lmHeadName := "lm_head.weight"
	if cfg.ModelType == "internlm2" {
		embedName = "model.tok_embeddings.weight"
		lmHeadName = "output.weight"
	}

	embed, err := viewTensor(store, embedName, cfg.VocabSize, cfg.HiddenSize)
	if err != nil {
		return nil, err
	}

	layers := make([]llamaLayer, cfg.NumHiddenLayers)
	for i := range cfg.NumHiddenLayers {
		pfx := fmt.Sprintf("model.layers.%d.", i)
		switch cfg.ModelType {
		case "phi3":
			err = loadPhi3Layer(cfg, store, pfx, &layers[i])
		case "internlm2":
			err = loadInternLM2Layer(cfg, store, pfx, &layers[i])
		default:
			err = loadStandardLayer(cfg, store, pfx, &layers[i])
		}
		if err != nil {
			return nil, err
		}
	}

	finalNorm, err := readTensor(store, "model.norm.weight", cfg.HiddenSize)
	if err != nil {
		return nil, err
	}

	lmHead := contigMatrix(embed)
	if !cfg.TieWordEmbeddings {
		v, err := viewTensor(store, lmHeadName, cfg.VocabSize, cfg.HiddenSize)
		if err != nil {
			return nil, err
		}
		lmHead = contigMatrix(v)
	}

	return &Model{
		cfg:         cfg,
		store:       store,
		embedTokens: embed,
		layers:      layers,
		finalNorm:   finalNorm,
		lmHead:      lmHead,
		invFreq:     ropeInvFreq(cfg.HeadDim, cfg.RopeTheta),
	}, nil
}

func loadStandardLayer(cfg config.Llama, store *safetensors.Store, pfx string, l *llamaLayer) error {
	qDim := cfg.NumAttentionHeads * cfg.HeadDim
	kvDim := cfg.NumKeyValueHeads * cfg.HeadDim
	var err error

	if l.inputNorm, err = readTensor(store, pfx+"input_layernorm.weight", cfg.HiddenSize); err != nil {
		return err
	}
	v, err := viewTensor(store, pfx+"self_attn.q_proj.weight", qDim, cfg.HiddenSize)
	if err != nil {
		return err
	}
	l.qWeight = contigMatrix(v)
	if v, err = viewTensor(store, pfx+"self_attn.k_proj.weight", kvDim, cfg.HiddenSize); err != nil {
		return err
	}
	l.kWeight = contigMatrix(v)
	if v, err = viewTensor(store, pfx+"self_attn.v_proj.weight", kvDim, cfg.HiddenSize); err != nil {
		return err
	}
	l.vWeight = contigMatrix(v)
	if v, err = viewTensor(store, pfx+"self_attn.o_proj.weight", cfg.HiddenSize, qDim); err != nil {
		return err
	}
	l.oWeight = contigMatrix(v)

	if cfg.AttentionBias {
		if l.qBias, err = readTensor(store, pfx+"self_attn.q_proj.bias", qDim); err != nil {
			return err
		}
		if l.kBias, err = readTensor(store, pfx+"self_attn.k_proj.bias", kvDim); err != nil {
			return err
		}
		if l.vBias, err = readTensor(store, pfx+"self_attn.v_proj.bias", kvDim); err != nil {
			return err
		}
		// Qwen2 omits o_proj.bias even when QKV biases are present; Llama includes it.
		if store.Has(pfx + "self_attn.o_proj.bias") {
			if l.oBias, err = readTensor(store, pfx+"self_attn.o_proj.bias", cfg.HiddenSize); err != nil {
				return err
			}
		}
	}

	if l.postAttnNorm, err = readTensor(store, pfx+"post_attention_layernorm.weight", cfg.HiddenSize); err != nil {
		return err
	}
	if v, err = viewTensor(store, pfx+"mlp.gate_proj.weight", cfg.IntermediateSize, cfg.HiddenSize); err != nil {
		return err
	}
	l.gateWeight = contigMatrix(v)
	if v, err = viewTensor(store, pfx+"mlp.up_proj.weight", cfg.IntermediateSize, cfg.HiddenSize); err != nil {
		return err
	}
	l.upWeight = contigMatrix(v)
	if v, err = viewTensor(store, pfx+"mlp.down_proj.weight", cfg.HiddenSize, cfg.IntermediateSize); err != nil {
		return err
	}
	l.downWeight = contigMatrix(v)
	return nil
}

// loadPhi3Layer splits Phi-3's fused self_attn.qkv_proj ([Q || K || V]) and
// mlp.gate_up_proj ([gate || up]) into zero-copy row-range views.
func loadPhi3Layer(cfg config.Llama, store *safetensors.Store, pfx string, l *llamaLayer) error {
	qDim := cfg.NumAttentionHeads * cfg.HeadDim
	kvDim := cfg.NumKeyValueHeads * cfg.HeadDim
	var err error

	if l.inputNorm, err = readTensor(store, pfx+"input_layernorm.weight", cfg.HiddenSize); err != nil {
		return err
	}
	qkv, err := viewTensor(store, pfx+"self_attn.qkv_proj.weight", qDim+2*kvDim, cfg.HiddenSize)
	if err != nil {
		return err
	}
	qView, err := qkv.SliceRows(0, qDim)
	if err != nil {
		return err
	}
	kView, err := qkv.SliceRows(qDim, qDim+kvDim)
	if err != nil {
		return err
	}
	vView, err := qkv.SliceRows(qDim+kvDim, qDim+2*kvDim)
	if err != nil {
		return err
	}
	l.qWeight = contigMatrix(qView)
	l.kWeight = contigMatrix(kView)
	l.vWeight = contigMatrix(vView)

	oView, err := viewTensor(store, pfx+"self_attn.o_proj.weight", cfg.HiddenSize, qDim)
	if err != nil {
		return err
	}
	l.oWeight = contigMatrix(oView)

	if l.postAttnNorm, err = readTensor(store, pfx+"post_attention_layernorm.weight", cfg.HiddenSize); err != nil {
		return err
	}
	gateUp, err := viewTensor(store, pfx+"mlp.gate_up_proj.weight", 2*cfg.IntermediateSize, cfg.HiddenSize)
	if err != nil {
		return err
	}
	gateView, err := gateUp.SliceRows(0, cfg.IntermediateSize)
	if err != nil {
		return err
	}
	upView, err := gateUp.SliceRows(cfg.IntermediateSize, 2*cfg.IntermediateSize)
	if err != nil {
		return err
	}
	l.gateWeight = contigMatrix(gateView)
	l.upWeight = contigMatrix(upView)

	downView, err := viewTensor(store, pfx+"mlp.down_proj.weight", cfg.HiddenSize, cfg.IntermediateSize)
	if err != nil {
		return err
	}
	l.downWeight = contigMatrix(downView)
	return nil
}

// loadInternLM2Layer maps InternLM2's grouped-interleaved attention.wqkv.weight
// ([Q_g0..Q_g0 K_g0 V_g0 | Q_g1..Q_g1 K_g1 V_g1 | ...]) into zero-copy strided
// per-matrix views over the single fused tensor.
func loadInternLM2Layer(cfg config.Llama, store *safetensors.Store, pfx string, l *llamaLayer) error {
	qDim := cfg.NumAttentionHeads * cfg.HeadDim
	kvDim := cfg.NumKeyValueHeads * cfg.HeadDim
	groupSize := cfg.NumAttentionHeads / cfg.NumKeyValueHeads
	qBlock := groupSize * cfg.HeadDim
	kvBlock := cfg.HeadDim
	groupStride := (groupSize + 2) * cfg.HeadDim
	var err error

	if l.inputNorm, err = readTensor(store, pfx+"attention_norm.weight", cfg.HiddenSize); err != nil {
		return err
	}
	wqkv, err := viewTensor(store, pfx+"attention.wqkv.weight", qDim+2*kvDim, cfg.HiddenSize)
	if err != nil {
		return err
	}
	l.qWeight = groupedMatrix(wqkv, qBlock, groupStride, 0)
	l.kWeight = groupedMatrix(wqkv, kvBlock, groupStride, qBlock)
	l.vWeight = groupedMatrix(wqkv, kvBlock, groupStride, qBlock+kvBlock)

	wo, err := viewTensor(store, pfx+"attention.wo.weight", cfg.HiddenSize, qDim)
	if err != nil {
		return err
	}
	l.oWeight = contigMatrix(wo)

	if l.postAttnNorm, err = readTensor(store, pfx+"ffn_norm.weight", cfg.HiddenSize); err != nil {
		return err
	}
	w1, err := viewTensor(store, pfx+"feed_forward.w1.weight", cfg.IntermediateSize, cfg.HiddenSize)
	if err != nil {
		return err
	}
	l.gateWeight = contigMatrix(w1)
	w3, err := viewTensor(store, pfx+"feed_forward.w3.weight", cfg.IntermediateSize, cfg.HiddenSize)
	if err != nil {
		return err
	}
	l.upWeight = contigMatrix(w3)
	w2, err := viewTensor(store, pfx+"feed_forward.w2.weight", cfg.HiddenSize, cfg.IntermediateSize)
	if err != nil {
		return err
	}
	l.downWeight = contigMatrix(w2)
	return nil
}

func viewTensor(store *safetensors.Store, name string, wantShape ...int) (safetensors.View, error) {
	v, err := store.View(name)
	if err != nil {
		return safetensors.View{}, err
	}
	switch v.DType {
	case "F32", "BF16", "F16":
	default:
		return safetensors.View{}, fmt.Errorf("tensor %q: unsupported dtype %q (want F32, BF16, or F16)", name, v.DType)
	}
	if !slices.Equal(v.Shape, wantShape) {
		return safetensors.View{}, fmt.Errorf("tensor %q: shape %v != expected %v", name, v.Shape, wantShape)
	}
	return v, nil
}

func readTensor(store *safetensors.Store, name string, wantShape ...int) ([]float64, error) {
	t, err := store.Read(name)
	if err != nil {
		return nil, err
	}
	if !slices.Equal(t.Shape, wantShape) {
		return nil, fmt.Errorf("tensor %q: shape %v != expected %v", name, t.Shape, wantShape)
	}
	return t.Data, nil
}

// Config returns the resolved model configuration.
func (m *Model) Config() config.Llama {
	return m.cfg
}

// LastLogits runs a full-sequence causal forward pass on inputIDs and returns
// the last position's vocabulary logits.
func (m *Model) LastLogits(inputIDs []int) ([]float64, error) {
	return m.LastLogitsWithProgress(inputIDs, nil)
}

// LastLogitsWithProgress is like LastLogits, invoking onProgress (if non-nil)
// after each layer and once the forward pass completes.
func (m *Model) LastLogitsWithProgress(inputIDs []int, onProgress ProgressFunc) ([]float64, error) {
	return m.lastLogits(inputIDs, 1, 1, time.Now(), onProgress)
}

func (m *Model) lastLogits(inputIDs []int, step, totalSteps int, start time.Time, onProgress ProgressFunc) ([]float64, error) {
	if m.closed {
		return nil, fmt.Errorf("model is closed")
	}
	if len(inputIDs) == 0 {
		return nil, fmt.Errorf("inputIDs must be non-empty")
	}
	seqLen := len(inputIDs)
	if m.cfg.RopeType == "dynamic" && seqLen > m.cfg.MaxPositionEmbeddings {
		return nil, fmt.Errorf("dynamic NTK RoPE for seq_len=%d > max_position_embeddings=%d is not implemented", seqLen, m.cfg.MaxPositionEmbeddings)
	}
	hSize := m.cfg.HiddenSize
	nHeads := m.cfg.NumAttentionHeads
	nKV := m.cfg.NumKeyValueHeads
	headDim := m.cfg.HeadDim
	qDim := nHeads * headDim
	kvDim := nKV * headDim
	groupSize := nHeads / nKV
	inter := m.cfg.IntermediateSize
	scale := 1.0 / math.Sqrt(float64(headDim))
	if m.cfg.AttentionScale > 0 {
		scale = m.cfg.AttentionScale
	}

	// Embedding lookup: convert only the rows for the tokens used.
	x := make([][]float64, seqLen)
	for pos, id := range inputIDs {
		if id < 0 || id >= m.cfg.VocabSize {
			return nil, fmt.Errorf("token id %d at pos %d out of vocab range [0, %d)", id, pos, m.cfg.VocabSize)
		}
		row := make([]float64, hSize)
		if err := m.embedTokens.DecodeFloat64(row, id*hSize); err != nil {
			return nil, fmt.Errorf("decode embedding row %d: %w", id, err)
		}
		if s := m.cfg.EmbeddingMultiplier; s != 0 && s != 1.0 {
			for i := range row {
				row[i] *= s
			}
		}
		x[pos] = row
	}

	totalLayers := len(m.layers)
	for l := range m.layers {
		layer := &m.layers[l]

		// Pre-attention norm, QKV projections, and RoPE.
		normed := make([][]float64, seqLen)
		for pos := range seqLen {
			normed[pos] = rmsNorm(x[pos], layer.inputNorm, m.cfg.RMSNormEps)
		}
		qs := linearBatch(normed, layer.qWeight, layer.qBias, qDim, hSize)
		ks := linearBatch(normed, layer.kWeight, layer.kBias, kvDim, hSize)
		vs := linearBatch(normed, layer.vWeight, layer.vBias, kvDim, hSize)
		for pos := range seqLen {
			applyRoPE(qs[pos], nHeads, headDim, pos, m.invFreq)
			applyRoPE(ks[pos], nKV, headDim, pos, m.invFreq)
		}

		// Causal grouped-query attention, output projection, and residual add.
		attnOuts := make([][]float64, seqLen)
		for pos := range seqLen {
			attnOut := make([]float64, qDim)
			scores := make([]float64, pos+1)
			for h := range nHeads {
				kvHead := h / groupSize
				qHead := qs[pos][h*headDim : (h+1)*headDim]
				for t := range pos + 1 {
					kHead := ks[t][kvHead*headDim : (kvHead+1)*headDim]
					scores[t] = dot(qHead, kHead) * scale
				}
				softmaxInPlace(scores)
				outHead := attnOut[h*headDim : (h+1)*headDim]
				for t := range pos + 1 {
					w := scores[t]
					vHead := vs[t][kvHead*headDim : (kvHead+1)*headDim]
					for d := range headDim {
						outHead[d] += w * vHead[d]
					}
				}
			}
			attnOuts[pos] = attnOut
		}
		projs := linearBatch(attnOuts, layer.oWeight, layer.oBias, hSize, qDim)
		if s := m.cfg.ResidualMultiplier; s != 0 && s != 1.0 {
			for pos := range seqLen {
				for i := range hSize {
					x[pos][i] += projs[pos][i] * s
				}
			}
		} else {
			for pos := range seqLen {
				for i := range hSize {
					x[pos][i] += projs[pos][i]
				}
			}
		}

		// Post-attention norm, SwiGLU MLP, and residual add.
		for pos := range seqLen {
			normed[pos] = rmsNorm(x[pos], layer.postAttnNorm, m.cfg.RMSNormEps)
		}
		gates := linearBatch(normed, layer.gateWeight, nil, inter, hSize)
		ups := linearBatch(normed, layer.upWeight, nil, inter, hSize)
		mids := make([][]float64, seqLen)
		for pos := range seqLen {
			mid := make([]float64, inter)
			for i := range inter {
				mid[i] = silu(gates[pos][i]) * ups[pos][i]
			}
			mids[pos] = mid
		}
		downs := linearBatch(mids, layer.downWeight, nil, hSize, inter)
		if s := m.cfg.ResidualMultiplier; s != 0 && s != 1.0 {
			for pos := range seqLen {
				for i := range hSize {
					x[pos][i] += downs[pos][i] * s
				}
			}
		} else {
			for pos := range seqLen {
				for i := range hSize {
					x[pos][i] += downs[pos][i]
				}
			}
		}

		if onProgress != nil {
			onProgress(Progress{
				Kind:        ProgressLayer,
				Step:        step,
				TotalSteps:  totalSteps,
				Layer:       l + 1,
				TotalLayers: totalLayers,
				SeqLen:      seqLen,
				Elapsed:     time.Since(start),
			})
		}
	}

	finalHidden := rmsNorm(x[seqLen-1], m.finalNorm, m.cfg.RMSNormEps)
	logits := linear(finalHidden, m.lmHead, nil, m.cfg.VocabSize, hSize)
	if s := m.cfg.LogitsScaling; s != 0 && s != 1.0 {
		for i := range logits {
			logits[i] /= s
		}
	}
	if onProgress != nil {
		onProgress(Progress{
			Kind:        ProgressStep,
			Step:        step,
			TotalSteps:  totalSteps,
			Layer:       totalLayers,
			TotalLayers: totalLayers,
			SeqLen:      seqLen,
			Elapsed:     time.Since(start),
		})
	}
	return logits, nil
}

// GreedyContinue computes promptIDs' last-position logits and then generates
// nNew greedy tokens by re-running the full-sequence forward at each step.
func (m *Model) GreedyContinue(promptIDs []int, nNew int) ([]float64, []int, error) {
	return m.GreedyContinueWithProgress(promptIDs, nNew, nil)
}

// GreedyContinueWithProgress is like GreedyContinue, invoking onProgress
// (if non-nil) after each layer and each forward pass.
func (m *Model) GreedyContinueWithProgress(promptIDs []int, nNew int, onProgress ProgressFunc) ([]float64, []int, error) {
	if nNew < 0 {
		return nil, nil, fmt.Errorf("nNew must be non-negative, got %d", nNew)
	}
	start := time.Now()
	totalSteps := max(1, nNew)

	lastLogits, err := m.lastLogits(promptIDs, 1, totalSteps, start, onProgress)
	if err != nil {
		return nil, nil, err
	}
	cont := make([]int, 0, nNew)
	if nNew == 0 {
		return lastLogits, cont, nil
	}

	cur := slices.Clone(promptIDs)
	next := Argmax(lastLogits)
	cont = append(cont, next)
	cur = append(cur, next)

	for step := 2; step <= nNew; step++ {
		logits, err := m.lastLogits(cur, step, totalSteps, start, onProgress)
		if err != nil {
			return nil, nil, err
		}
		next = Argmax(logits)
		cont = append(cont, next)
		cur = append(cur, next)
	}
	return lastLogits, cont, nil
}
