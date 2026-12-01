// Package forward is a reference implementation of the Llama-family decoder
// forward pass, in float64 and plain loops, over Hugging Face checkpoints.
//
// It exists to be trusted, not to be fast: each step is written the way a paper or
// the Hugging Face modeling code states it, so a reader can check it line by line,
// and it shares no code with any engine it is used to check. Weights stay in their
// stored dtype (F32, BF16 or F16) and are converted to float64 a row at a time, which
// is exact, so the only rounding is float64 arithmetic.
//
// Supported families are llama, qwen2, qwen3, mistral (full and sliding window),
// phi3, internlm2, internlm3, dense granite, smollm3, ministral3, and olmo3.
// Family differences map onto shared, named mechanisms on llamaLayer: fused or
// grouped QKV/MLP views (phi3, internlm2), per-layer sliding-window causal masks
// (mistral, ministral3, olmo3, smollm3, qwen3), per-layer RoPE on/off (smollm3
// NoPE), YaRN inverse frequencies and attention scaling (ministral3, olmo3),
// per-head (qwen3) and whole-vector (olmo3) QK-RMSNorm, post-only norm placement
// (olmo3), position-dependent query scaling (ministral3), and scalar multipliers
// (granite).
package forward

import (
	"fmt"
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

// llamaLayer holds one decoder layer's weights and per-layer attention/RoPE
// settings in the common Llama shape. Optional norms and biases are nil when
// unused. Matrices are views into the checkpoint, never copies.
type llamaLayer struct {
	attnPreNorm  []float64 // pre-attention RMSNorm (NormPre)
	attnPostNorm []float64 // post-attention RMSNorm before residual add (NormPostOnly)
	qWeight      weightMatrix
	qBias        []float64
	kWeight      weightMatrix
	kBias        []float64
	vWeight      weightMatrix
	vBias        []float64
	oWeight      weightMatrix
	oBias        []float64
	qNorm        []float64 // optional QK-RMSNorm on Q ([head_dim] or [qDim])
	kNorm        []float64 // optional QK-RMSNorm on K ([head_dim] or [kvDim])
	mlpPreNorm   []float64 // pre-MLP RMSNorm (NormPre)
	mlpPostNorm  []float64 // post-MLP RMSNorm before residual add (NormPostOnly)
	gateWeight   weightMatrix
	upWeight     weightMatrix
	downWeight   weightMatrix

	slidingWindow  int       // 0 means full causal attention (0..pos)
	useRoPE        bool      // false skips RoPE on this layer (SmolLM3 NoPE)
	invFreq        []float64 // per-layer RoPE inverse frequencies (nil when !useRoPE)
	ropeAttnFactor float64   // cos/sin multiplier (1.0 except YaRN)
}

// Model holds a loaded decoder checkpoint with weight matrices backed by raw
// safetensors views and small 1D vectors (norms, biases) decoded to float64.
type Model struct {
	cfg         config.Llama
	store       *safetensors.Store
	embedTokens safetensors.View
	layers      []llamaLayer
	finalNorm   []float64
	lmHead      weightMatrix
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

// loadFromStore builds a Model from an open store, checking every tensor's shape
// against cfg. On error the caller still owns store and must close it.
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
		lc := cfg.Layers[i]
		layers[i].slidingWindow = lc.SlidingWindow
		layers[i].useRoPE = lc.UseRoPE
		if lc.UseRoPE {
			switch lc.RoPE.Type {
			case "yarn":
				layers[i].invFreq, layers[i].ropeAttnFactor = yarnInvFreq(cfg.HeadDim, lc.RoPE)
			default:
				layers[i].invFreq = ropeInvFreq(cfg.HeadDim, lc.RoPE.Theta)
				layers[i].ropeAttnFactor = 1.0
			}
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
	}, nil
}

// loadStandardLayer reads a layer stored with Llama's separate projection and MLP
// names (q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj), plus
// family-specific norm placement (NormPre vs NormPostOnly) and optional QK-norm
// weights (QKNormPerHead on qwen3, QKNormWhole on olmo3).
func loadStandardLayer(cfg config.Llama, store *safetensors.Store, pfx string, l *llamaLayer) error {
	qDim := cfg.NumAttentionHeads * cfg.HeadDim
	kvDim := cfg.NumKeyValueHeads * cfg.HeadDim
	var err error

	switch cfg.NormPlacement {
	case config.NormPre:
		if l.attnPreNorm, err = readTensor(store, pfx+"input_layernorm.weight", cfg.HiddenSize); err != nil {
			return err
		}
		if l.mlpPreNorm, err = readTensor(store, pfx+"post_attention_layernorm.weight", cfg.HiddenSize); err != nil {
			return err
		}
	case config.NormPostOnly:
		if l.attnPostNorm, err = readTensor(store, pfx+"post_attention_layernorm.weight", cfg.HiddenSize); err != nil {
			return err
		}
		if l.mlpPostNorm, err = readTensor(store, pfx+"post_feedforward_layernorm.weight", cfg.HiddenSize); err != nil {
			return err
		}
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
		// Qwen2 omits o_proj.bias even when QKV biases are present; other bias-enabled families include it.
		if store.Has(pfx + "self_attn.o_proj.bias") {
			if l.oBias, err = readTensor(store, pfx+"self_attn.o_proj.bias", cfg.HiddenSize); err != nil {
				return err
			}
		}
	}

	switch cfg.QKNorm {
	case config.QKNormPerHead:
		if l.qNorm, err = readTensor(store, pfx+"self_attn.q_norm.weight", cfg.HeadDim); err != nil {
			return err
		}
		if l.kNorm, err = readTensor(store, pfx+"self_attn.k_norm.weight", cfg.HeadDim); err != nil {
			return err
		}
	case config.QKNormWhole:
		if l.qNorm, err = readTensor(store, pfx+"self_attn.q_norm.weight", qDim); err != nil {
			return err
		}
		if l.kNorm, err = readTensor(store, pfx+"self_attn.k_norm.weight", kvDim); err != nil {
			return err
		}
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

	if l.attnPreNorm, err = readTensor(store, pfx+"input_layernorm.weight", cfg.HiddenSize); err != nil {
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

	if l.mlpPreNorm, err = readTensor(store, pfx+"post_attention_layernorm.weight", cfg.HiddenSize); err != nil {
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

// loadInternLM2Layer reads InternLM2's layout. Its fused attention.wqkv.weight is
// not [all Q | all K | all V]: rows come in one block per key/value head, each
// holding that group's groupSize query heads, then its key head, then its value
// head ([Q_g0... K_g0 V_g0 | Q_g1... K_g1 V_g1 | ...]). Q, K and V are therefore
// strided views over the fused tensor (see groupedMatrix). The other tensors only
// differ from Llama's by name: wo, w1 (gate), w3 (up), w2 (down).
func loadInternLM2Layer(cfg config.Llama, store *safetensors.Store, pfx string, l *llamaLayer) error {
	qDim := cfg.NumAttentionHeads * cfg.HeadDim
	kvDim := cfg.NumKeyValueHeads * cfg.HeadDim
	groupSize := cfg.NumAttentionHeads / cfg.NumKeyValueHeads
	qBlock := groupSize * cfg.HeadDim
	kvBlock := cfg.HeadDim
	groupStride := (groupSize + 2) * cfg.HeadDim
	var err error

	if l.attnPreNorm, err = readTensor(store, pfx+"attention_norm.weight", cfg.HiddenSize); err != nil {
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

	if l.mlpPreNorm, err = readTensor(store, pfx+"ffn_norm.weight", cfg.HiddenSize); err != nil {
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

// viewTensor returns a zero-copy view of a weight matrix, failing unless it is a
// float dtype with exactly wantShape.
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

// readTensor decodes a small tensor (a norm weight or a bias) to float64 once at
// load, failing unless it has exactly wantShape.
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

// lastLogits runs one full-sequence forward pass and returns the logits for the
// token that would follow the last input. step and totalSteps only label progress
// events; start is when the enclosing call began, for their Elapsed field.
//
// The pass runs one layer at a time over the whole sequence. Each layer applies
// either pre-norm (Llama et al.: attnPreNorm/mlpPreNorm set, post norms nil) or
// post-only norm (Olmo 3: pre norms nil, attnPostNorm/mlpPostNorm set):
//
//	x = embed(ids) * EmbeddingMultiplier
//	for each layer:
//	    x += ResidualMultiplier * normIf(attention(normIf(x, attnPreNorm)), attnPostNorm)
//	    x += ResidualMultiplier * normIf(mlp(normIf(x, mlpPreNorm)), mlpPostNorm)
//	logits = lmHead(rmsNorm(x[last])) / LogitsScaling
//
// The scalars are 1.0 for every family except granite (see config.Llama).
func (m *Model) lastLogits(inputIDs []int, step, totalSteps int, start time.Time, onProgress ProgressFunc) ([]float64, error) {
	if m.closed {
		return nil, fmt.Errorf("model is closed")
	}
	if len(inputIDs) == 0 {
		return nil, fmt.Errorf("inputIDs must be non-empty")
	}
	seqLen := len(inputIDs)
	// Dynamic NTK scaling only changes the RoPE base once the sequence outgrows the
	// trained context, so inside that window it is plain RoPE. Past it, refuse rather
	// than silently produce unscaled positions.
	for _, lc := range m.cfg.Layers {
		if lc.UseRoPE && lc.RoPE.Type == "dynamic" && seqLen > m.cfg.MaxPositionEmbeddings {
			return nil, fmt.Errorf("dynamic NTK RoPE for seq_len=%d > max_position_embeddings=%d is not implemented", seqLen, m.cfg.MaxPositionEmbeddings)
		}
	}
	emit := func(kind ProgressKind, layer int) {
		if onProgress != nil {
			onProgress(Progress{
				Kind: kind, Step: step, TotalSteps: totalSteps,
				Layer: layer, TotalLayers: len(m.layers),
				SeqLen: seqLen, Elapsed: time.Since(start),
			})
		}
	}

	x, err := m.embed(inputIDs)
	if err != nil {
		return nil, err
	}
	for l := range m.layers {
		layer := &m.layers[l]
		attnOut := m.attention(layer, m.normIf(x, layer.attnPreNorm))
		addScaled(x, m.normIf(attnOut, layer.attnPostNorm), m.cfg.ResidualMultiplier)
		mlpOut := m.mlp(layer, m.normIf(x, layer.mlpPreNorm))
		addScaled(x, m.normIf(mlpOut, layer.mlpPostNorm), m.cfg.ResidualMultiplier)
		emit(ProgressLayer, l+1)
	}

	// Only the last position's logits are needed, so the final norm and the LM head
	// (the largest matrix in a small model) run on one vector.
	finalHidden := rmsNorm(x[seqLen-1], m.finalNorm, m.cfg.RMSNormEps)
	logits := linear(finalHidden, m.lmHead, nil, m.cfg.VocabSize, m.cfg.HiddenSize)
	for i := range logits {
		logits[i] /= m.cfg.LogitsScaling
	}
	emit(ProgressStep, len(m.layers))
	return logits, nil
}

// embed looks up each token's embedding row, decoding only the rows used, and
// applies EmbeddingMultiplier.
func (m *Model) embed(inputIDs []int) ([][]float64, error) {
	hSize := m.cfg.HiddenSize
	x := make([][]float64, len(inputIDs))
	for pos, id := range inputIDs {
		if id < 0 || id >= m.cfg.VocabSize {
			return nil, fmt.Errorf("token id %d at pos %d out of vocab range [0, %d)", id, pos, m.cfg.VocabSize)
		}
		row := make([]float64, hSize)
		if err := m.embedTokens.DecodeFloat64(row, id*hSize); err != nil {
			return nil, fmt.Errorf("decode embedding row %d: %w", id, err)
		}
		for i := range row {
			row[i] *= m.cfg.EmbeddingMultiplier
		}
		x[pos] = row
	}
	return x, nil
}

// normIf applies RMSNorm with weight w to every position when w is non-nil, or
// returns x unchanged when this norm slot is absent for the model's NormPlacement.
func (m *Model) normIf(x [][]float64, w []float64) [][]float64 {
	if w == nil {
		return x
	}
	out := make([][]float64, len(x))
	for pos := range x {
		out[pos] = rmsNorm(x[pos], w, m.cfg.RMSNormEps)
	}
	return out
}

// attention is causal grouped-query self-attention over h, returning the output
// projection for every position.
//
// Query head hd reads key/value head hd/groupSize, so groups of consecutive query
// heads share one K/V head (groupSize 1 is ordinary multi-head attention). After
// projecting Q, K and V, the block applies optional QK-RMSNorm (per-head on Qwen3,
// whole-vector on Olmo 3), optional per-layer RoPE (standard or YaRN; skipped on
// SmolLM3 NoPE layers), and optional post-RoPE query scaling (Ministral 3).
// Position pos attends to causalWindowStart(pos, slidingWindow)..pos inclusive.
func (m *Model) attention(layer *llamaLayer, h [][]float64) [][]float64 {
	seqLen := len(h)
	hSize := m.cfg.HiddenSize
	nHeads := m.cfg.NumAttentionHeads
	nKV := m.cfg.NumKeyValueHeads
	headDim := m.cfg.HeadDim
	qDim := nHeads * headDim
	kvDim := nKV * headDim
	groupSize := nHeads / nKV

	qs := linearBatch(h, layer.qWeight, layer.qBias, qDim, hSize)
	ks := linearBatch(h, layer.kWeight, layer.kBias, kvDim, hSize)
	vs := linearBatch(h, layer.vWeight, layer.vBias, kvDim, hSize)

	applyQKNorm(qs, layer.qNorm, m.cfg.QKNorm, nHeads, headDim, m.cfg.RMSNormEps)
	applyQKNorm(ks, layer.kNorm, m.cfg.QKNorm, nKV, headDim, m.cfg.RMSNormEps)

	if layer.useRoPE {
		for pos := range seqLen {
			applyRoPE(qs[pos], nHeads, headDim, pos, layer.invFreq, layer.ropeAttnFactor)
			applyRoPE(ks[pos], nKV, headDim, pos, layer.invFreq, layer.ropeAttnFactor)
		}
	}
	scaleQueriesByPosition(qs, m.cfg.AttnQueryBeta, m.cfg.AttnQueryOrigPos)

	attnOuts := make([][]float64, seqLen)
	for pos := range seqLen {
		attnOut := make([]float64, qDim)
		start := causalWindowStart(pos, layer.slidingWindow)
		nKeys := pos - start + 1
		scores := make([]float64, nKeys)
		for hd := range nHeads {
			kvHead := hd / groupSize
			qHead := qs[pos][hd*headDim : (hd+1)*headDim]
			for k := range nKeys {
				t := start + k
				kHead := ks[t][kvHead*headDim : (kvHead+1)*headDim]
				scores[k] = dot(qHead, kHead) * m.cfg.AttentionScale
			}
			softmaxInPlace(scores)
			outHead := attnOut[hd*headDim : (hd+1)*headDim]
			for k := range nKeys {
				w := scores[k]
				t := start + k
				vHead := vs[t][kvHead*headDim : (kvHead+1)*headDim]
				for d := range headDim {
					outHead[d] += w * vHead[d]
				}
			}
		}
		attnOuts[pos] = attnOut
	}
	return linearBatch(attnOuts, layer.oWeight, layer.oBias, hSize, qDim)
}

// mlp is the SwiGLU feed-forward block: down(silu(gate(h)) * up(h)).
func (m *Model) mlp(layer *llamaLayer, h [][]float64) [][]float64 {
	inter := m.cfg.IntermediateSize
	gates := linearBatch(h, layer.gateWeight, nil, inter, m.cfg.HiddenSize)
	ups := linearBatch(h, layer.upWeight, nil, inter, m.cfg.HiddenSize)
	mids := make([][]float64, len(h))
	for pos := range h {
		mid := make([]float64, inter)
		for i := range inter {
			mid[i] = silu(gates[pos][i]) * ups[pos][i]
		}
		mids[pos] = mid
	}
	return linearBatch(mids, layer.downWeight, nil, m.cfg.HiddenSize, inter)
}

// addScaled adds s*delta to x in place at every position: a residual connection.
func addScaled(x, delta [][]float64, s float64) {
	for pos := range x {
		for i := range x[pos] {
			x[pos][i] += delta[pos][i] * s
		}
	}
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
