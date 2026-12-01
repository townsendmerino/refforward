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
	qWeight      safetensors.View
	qBias        []float64
	kWeight      safetensors.View
	kBias        []float64
	vWeight      safetensors.View
	vBias        []float64
	oWeight      safetensors.View
	oBias        []float64
	postAttnNorm []float64
	gateWeight   safetensors.View
	upWeight     safetensors.View
	downWeight   safetensors.View
}

// Model holds a loaded Llama-cluster checkpoint with weight matrices backed by
// raw safetensors views and small 1D vectors (norms, biases) decoded to float64.
type Model struct {
	cfg         config.Llama
	store       *safetensors.Store
	embedTokens safetensors.View
	layers      []llamaLayer
	finalNorm   []float64
	lmHead      safetensors.View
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
	embed, err := viewTensor(store, "model.embed_tokens.weight", cfg.VocabSize, cfg.HiddenSize)
	if err != nil {
		return nil, err
	}

	qDim := cfg.NumAttentionHeads * cfg.HeadDim
	kvDim := cfg.NumKeyValueHeads * cfg.HeadDim

	layers := make([]llamaLayer, cfg.NumHiddenLayers)
	for i := range cfg.NumHiddenLayers {
		pfx := fmt.Sprintf("model.layers.%d.", i)
		l := &layers[i]

		if l.inputNorm, err = readTensor(store, pfx+"input_layernorm.weight", cfg.HiddenSize); err != nil {
			return nil, err
		}
		if l.qWeight, err = viewTensor(store, pfx+"self_attn.q_proj.weight", qDim, cfg.HiddenSize); err != nil {
			return nil, err
		}
		if l.kWeight, err = viewTensor(store, pfx+"self_attn.k_proj.weight", kvDim, cfg.HiddenSize); err != nil {
			return nil, err
		}
		if l.vWeight, err = viewTensor(store, pfx+"self_attn.v_proj.weight", kvDim, cfg.HiddenSize); err != nil {
			return nil, err
		}
		if l.oWeight, err = viewTensor(store, pfx+"self_attn.o_proj.weight", cfg.HiddenSize, qDim); err != nil {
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
			// Qwen2 omits o_proj.bias even when QKV biases are present; Llama includes it.
			if store.Has(pfx + "self_attn.o_proj.bias") {
				if l.oBias, err = readTensor(store, pfx+"self_attn.o_proj.bias", cfg.HiddenSize); err != nil {
					return nil, err
				}
			}
		}

		if l.postAttnNorm, err = readTensor(store, pfx+"post_attention_layernorm.weight", cfg.HiddenSize); err != nil {
			return nil, err
		}
		if l.gateWeight, err = viewTensor(store, pfx+"mlp.gate_proj.weight", cfg.IntermediateSize, cfg.HiddenSize); err != nil {
			return nil, err
		}
		if l.upWeight, err = viewTensor(store, pfx+"mlp.up_proj.weight", cfg.IntermediateSize, cfg.HiddenSize); err != nil {
			return nil, err
		}
		if l.downWeight, err = viewTensor(store, pfx+"mlp.down_proj.weight", cfg.HiddenSize, cfg.IntermediateSize); err != nil {
			return nil, err
		}
	}

	finalNorm, err := readTensor(store, "model.norm.weight", cfg.HiddenSize)
	if err != nil {
		return nil, err
	}

	lmHead := embed
	if !cfg.TieWordEmbeddings {
		lmHead, err = viewTensor(store, "lm_head.weight", cfg.VocabSize, cfg.HiddenSize)
		if err != nil {
			return nil, err
		}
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
	hSize := m.cfg.HiddenSize
	nHeads := m.cfg.NumAttentionHeads
	nKV := m.cfg.NumKeyValueHeads
	headDim := m.cfg.HeadDim
	qDim := nHeads * headDim
	kvDim := nKV * headDim
	groupSize := nHeads / nKV
	inter := m.cfg.IntermediateSize
	scale := 1.0 / math.Sqrt(float64(headDim))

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
		for pos := range seqLen {
			for i := range hSize {
				x[pos][i] += projs[pos][i]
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
		for pos := range seqLen {
			for i := range hSize {
				x[pos][i] += downs[pos][i]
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
