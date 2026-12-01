// Package forward runs naive float64 reference forward passes over Hugging Face
// checkpoints loaded through refforward's own config and safetensors packages.
package forward

import (
	"fmt"
	"math"
	"path/filepath"
	"slices"

	"github.com/townsendmerino/refforward/config"
	"github.com/townsendmerino/refforward/safetensors"
)

type llamaLayer struct {
	inputNorm    []float64
	qWeight      []float64
	qBias        []float64
	kWeight      []float64
	kBias        []float64
	vWeight      []float64
	vBias        []float64
	oWeight      []float64
	oBias        []float64
	postAttnNorm []float64
	gateWeight   []float64
	upWeight     []float64
	downWeight   []float64
}

// Model holds a loaded Llama-cluster checkpoint in float64.
type Model struct {
	cfg         config.Llama
	embedTokens []float64
	layers      []llamaLayer
	finalNorm   []float64
	lmHead      []float64
	invFreq     []float64
}

// Load reads config.json and safetensors weights from dir into float64.
func Load(dir string) (*Model, error) {
	cfg, err := config.LoadFile(filepath.Join(dir, "config.json"))
	if err != nil {
		return nil, err
	}
	store, err := safetensors.OpenDir(dir)
	if err != nil {
		return nil, err
	}
	return loadFromStore(cfg, store)
}

func loadFromStore(cfg config.Llama, store *safetensors.Store) (*Model, error) {
	embed, err := readTensor(store, "model.embed_tokens.weight", cfg.VocabSize, cfg.HiddenSize)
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
		if l.qWeight, err = readTensor(store, pfx+"self_attn.q_proj.weight", qDim, cfg.HiddenSize); err != nil {
			return nil, err
		}
		if l.kWeight, err = readTensor(store, pfx+"self_attn.k_proj.weight", kvDim, cfg.HiddenSize); err != nil {
			return nil, err
		}
		if l.vWeight, err = readTensor(store, pfx+"self_attn.v_proj.weight", kvDim, cfg.HiddenSize); err != nil {
			return nil, err
		}
		if l.oWeight, err = readTensor(store, pfx+"self_attn.o_proj.weight", cfg.HiddenSize, qDim); err != nil {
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
		if l.gateWeight, err = readTensor(store, pfx+"mlp.gate_proj.weight", cfg.IntermediateSize, cfg.HiddenSize); err != nil {
			return nil, err
		}
		if l.upWeight, err = readTensor(store, pfx+"mlp.up_proj.weight", cfg.IntermediateSize, cfg.HiddenSize); err != nil {
			return nil, err
		}
		if l.downWeight, err = readTensor(store, pfx+"mlp.down_proj.weight", cfg.HiddenSize, cfg.IntermediateSize); err != nil {
			return nil, err
		}
	}

	finalNorm, err := readTensor(store, "model.norm.weight", cfg.HiddenSize)
	if err != nil {
		return nil, err
	}

	lmHead := embed
	if !cfg.TieWordEmbeddings {
		lmHead, err = readTensor(store, "lm_head.weight", cfg.VocabSize, cfg.HiddenSize)
		if err != nil {
			return nil, err
		}
	}

	return &Model{
		cfg:         cfg,
		embedTokens: embed,
		layers:      layers,
		finalNorm:   finalNorm,
		lmHead:      lmHead,
		invFreq:     ropeInvFreq(cfg.HeadDim, cfg.RopeTheta),
	}, nil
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

	// Embedding lookup: x[pos] has length HiddenSize.
	x := make([][]float64, seqLen)
	for pos, id := range inputIDs {
		if id < 0 || id >= m.cfg.VocabSize {
			return nil, fmt.Errorf("token id %d at pos %d out of vocab range [0, %d)", id, pos, m.cfg.VocabSize)
		}
		x[pos] = slices.Clone(m.embedTokens[id*hSize : (id+1)*hSize])
	}

	qs := make([][]float64, seqLen)
	ks := make([][]float64, seqLen)
	vs := make([][]float64, seqLen)

	for l := range m.layers {
		layer := &m.layers[l]

		// Pre-attention norm, QKV projections, and RoPE.
		for pos := range seqLen {
			normed := rmsNorm(x[pos], layer.inputNorm, m.cfg.RMSNormEps)
			q := linear(normed, layer.qWeight, layer.qBias, qDim, hSize)
			k := linear(normed, layer.kWeight, layer.kBias, kvDim, hSize)
			v := linear(normed, layer.vWeight, layer.vBias, kvDim, hSize)
			applyRoPE(q, nHeads, headDim, pos, m.invFreq)
			applyRoPE(k, nKV, headDim, pos, m.invFreq)
			qs[pos] = q
			ks[pos] = k
			vs[pos] = v
		}

		// Causal grouped-query attention, output projection, and residual add.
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
			proj := linear(attnOut, layer.oWeight, layer.oBias, hSize, qDim)
			for i := range hSize {
				x[pos][i] += proj[i]
			}
		}

		// Post-attention norm, SwiGLU MLP, and residual add.
		for pos := range seqLen {
			normed := rmsNorm(x[pos], layer.postAttnNorm, m.cfg.RMSNormEps)
			gate := linear(normed, layer.gateWeight, nil, inter, hSize)
			up := linear(normed, layer.upWeight, nil, inter, hSize)
			mid := make([]float64, inter)
			for i := range inter {
				mid[i] = silu(gate[i]) * up[i]
			}
			down := linear(mid, layer.downWeight, nil, hSize, inter)
			for i := range hSize {
				x[pos][i] += down[i]
			}
		}
	}

	finalHidden := rmsNorm(x[seqLen-1], m.finalNorm, m.cfg.RMSNormEps)
	return linear(finalHidden, m.lmHead, nil, m.cfg.VocabSize, hSize), nil
}

// GreedyContinue computes promptIDs' last-position logits and then generates
// nNew greedy tokens by re-running the full-sequence forward at each step.
func (m *Model) GreedyContinue(promptIDs []int, nNew int) ([]float64, []int, error) {
	if nNew < 0 {
		return nil, nil, fmt.Errorf("nNew must be non-negative, got %d", nNew)
	}
	lastLogits, err := m.LastLogits(promptIDs)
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

	for range nNew - 1 {
		logits, err := m.LastLogits(cur)
		if err != nil {
			return nil, nil, err
		}
		next = Argmax(logits)
		cont = append(cont, next)
		cur = append(cur, next)
	}
	return lastLogits, cont, nil
}
