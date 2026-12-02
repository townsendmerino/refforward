// Bidirectional BERT-style encoder forward pass (bert, roberta, xlm-roberta),
// sentence-transformers pooling (mean, CLS, optional L2 normalization),
// BERT sequence classification head (cross-encoder), and BERT MLM / SPLADE head.

package forward

import (
	"fmt"
	"math"
	"slices"

	"github.com/townsendmerino/refforward/config"
	"github.com/townsendmerino/refforward/internal/fmath"
	"github.com/townsendmerino/refforward/safetensors"
)

// encoderLayer holds one post-LayerNorm BERT/RoBERTa/XLM-R encoder block's
// weights. Matrices are views into the checkpoint, never copies.
type encoderLayer struct {
	qWeight    weightMatrix
	qBias      []float64
	kWeight    weightMatrix
	kBias      []float64
	vWeight    weightMatrix
	vBias      []float64
	oWeight    weightMatrix
	oBias      []float64
	attnLN     []float64
	attnLNBias []float64

	interWeight weightMatrix
	interBias   []float64
	outWeight   weightMatrix
	outBias     []float64
	outLN       []float64
	outLNBias   []float64
}

// Encoder holds a loaded bidirectional BERT-style encoder checkpoint (bert,
// roberta, xlm-roberta) and any optional head weights present in the checkpoint
// (pooler + sequence classifier for cross-encoders, or BERT MLM head for SPLADE).
type Encoder struct {
	cfg   config.Encoder
	store *safetensors.Store

	wordEmbeddings      safetensors.View
	positionEmbeddings  safetensors.View
	tokenTypeEmbeddings safetensors.View
	embedLN             []float64
	embedLNBias         []float64

	layers []encoderLayer

	// Optional BertPooler (dense + tanh on token 0) and classification head
	// (BertForSequenceClassification).
	hasPooler        bool
	poolerWeight     weightMatrix
	poolerBias       []float64
	hasClassifier    bool
	classifierWeight weightMatrix
	classifierBias   []float64

	// Optional BERT masked-LM head (BertForMaskedLM / SPLADE).
	hasMLMHead         bool
	mlmTransformWeight weightMatrix
	mlmTransformBias   []float64
	mlmTransformLN     []float64
	mlmTransformLNBias []float64
	mlmDecoderWeight   weightMatrix
	mlmDecoderBias     []float64

	closed bool // weight views point into unmapped memory once set
}

// Config returns the resolved encoder configuration.
func (e *Encoder) Config() config.Encoder {
	return e.cfg
}

// HiddenStates runs the bidirectional encoder forward pass on inputIDs with
// all-zero token_type_ids, returning last_hidden_state of shape [len(inputIDs), hidden_size].
func (e *Encoder) HiddenStates(inputIDs []int) ([][]float64, error) {
	return e.HiddenStatesWithTokenTypes(inputIDs, nil)
}

// HiddenStatesWithTokenTypes runs the bidirectional post-LayerNorm encoder stack
// on inputIDs and optional tokenTypeIDs (nil means all zeros), returning
// last_hidden_state of shape [len(inputIDs), hidden_size].
//
// The pass matches HF's BertModel / RobertaModel / XLMRobertaModel line by line:
//
//	embeddings:
//	    pos_ids = [0..L-1]                                               (bert)
//	    pos_ids = cumsum(id != pad) * (id != pad) + pad                  (roberta, xlm-roberta)
//	    x[t]    = LayerNorm((word[id[t]] + type[tt[t]]) + pos[pos_ids[t]])
//
//	for each layer:
//	    q, k, v = linear(x, Wq/Wk/Wv, bq/bk/bv)
//	    attn    = linear(bidir_mha(q, k, v; scale=1/sqrt(head_dim)), Wo, bo)
//	    x       = attn_ln(attn + x)                                      (post-LayerNorm)
//	    mlp     = linear(gelu(linear(x, Wi, bi)), Wout, bout)            (exact-erf GELU)
//	    x       = out_ln(mlp + x)                                        (post-LayerNorm)
func (e *Encoder) HiddenStatesWithTokenTypes(inputIDs, tokenTypeIDs []int) ([][]float64, error) {
	if e.closed {
		return nil, fmt.Errorf("encoder is closed")
	}
	if len(inputIDs) == 0 {
		return nil, fmt.Errorf("inputIDs must be non-empty")
	}
	if tokenTypeIDs != nil && len(tokenTypeIDs) != len(inputIDs) {
		return nil, fmt.Errorf("tokenTypeIDs length (%d) != inputIDs length (%d)", len(tokenTypeIDs), len(inputIDs))
	}

	x, err := e.embed(inputIDs, tokenTypeIDs)
	if err != nil {
		return nil, err
	}

	eps := e.cfg.LayerNormEps
	hSize := e.cfg.HiddenSize
	interSize := e.cfg.IntermediateSize

	for l := range e.layers {
		layer := &e.layers[l]

		attnOut := e.attention(layer, x)
		for pos := range x {
			x[pos] = layerNorm(addVectors(attnOut[pos], x[pos]), layer.attnLN, layer.attnLNBias, eps)
		}

		inter := linearBatch(x, layer.interWeight, layer.interBias, interSize, hSize)
		for pos := range inter {
			for i := range interSize {
				inter[pos][i] = gelu(inter[pos][i])
			}
		}
		mlpOut := linearBatch(inter, layer.outWeight, layer.outBias, hSize, interSize)
		for pos := range x {
			x[pos] = layerNorm(addVectors(mlpOut[pos], x[pos]), layer.outLN, layer.outLNBias, eps)
		}
	}
	return x, nil
}

// embed builds the initial encoder hidden states:
// LayerNorm((word_embeddings[id] + token_type_embeddings[tt]) + position_embeddings[pos]).
func (e *Encoder) embed(inputIDs, tokenTypeIDs []int) ([][]float64, error) {
	seqLen := len(inputIDs)
	hSize := e.cfg.HiddenSize

	posIDs := e.positionIDs(inputIDs)
	wordRow := make([]float64, hSize)
	typeRow := make([]float64, hSize)
	posRow := make([]float64, hSize)

	x := make([][]float64, seqLen)
	for pos, id := range inputIDs {
		if id < 0 || id >= e.cfg.VocabSize {
			return nil, fmt.Errorf("token id %d at pos %d out of vocab range [0, %d)", id, pos, e.cfg.VocabSize)
		}
		tt := 0
		if tokenTypeIDs != nil {
			tt = tokenTypeIDs[pos]
		}
		if tt < 0 || tt >= e.cfg.TypeVocabSize {
			return nil, fmt.Errorf("token_type_id %d at pos %d out of range [0, %d)", tt, pos, e.cfg.TypeVocabSize)
		}
		pid := posIDs[pos]
		if pid < 0 || pid >= e.cfg.MaxPositionEmbeddings {
			return nil, fmt.Errorf("position id %d at pos %d out of range [0, %d)", pid, pos, e.cfg.MaxPositionEmbeddings)
		}

		if err := e.wordEmbeddings.DecodeFloat64(wordRow, id*hSize); err != nil {
			return nil, fmt.Errorf("decode word embedding %d: %w", id, err)
		}
		if err := e.tokenTypeEmbeddings.DecodeFloat64(typeRow, tt*hSize); err != nil {
			return nil, fmt.Errorf("decode token_type embedding %d: %w", tt, err)
		}
		if err := e.positionEmbeddings.DecodeFloat64(posRow, pid*hSize); err != nil {
			return nil, fmt.Errorf("decode position embedding %d: %w", pid, err)
		}

		sum := make([]float64, hSize)
		for i := range hSize {
			sum[i] = (wordRow[i] + typeRow[i]) + posRow[i]
		}
		x[pos] = layerNorm(sum, e.embedLN, e.embedLNBias, e.cfg.LayerNormEps)
	}
	return x, nil
}

// positionIDs computes learned absolute position indices for inputIDs.
// BERT numbers positions 0..L-1; RoBERTa and XLM-R follow HF's
// create_position_ids_from_input_ids (non-pad tokens count from pad_token_id+1;
// pad tokens keep pad_token_id).
func (e *Encoder) positionIDs(inputIDs []int) []int {
	posIDs := make([]int, len(inputIDs))
	if e.cfg.ModelType == "roberta" || e.cfg.ModelType == "xlm-roberta" {
		cum := 0
		for i, id := range inputIDs {
			if id != e.cfg.PadTokenID {
				cum++
				posIDs[i] = cum + e.cfg.PadTokenID
			} else {
				posIDs[i] = e.cfg.PadTokenID
			}
		}
		return posIDs
	}
	for i := range inputIDs {
		posIDs[i] = i
	}
	return posIDs
}

// attention is bidirectional multi-head self-attention (no causal mask),
// returning the output-projected hidden states before the residual add and
// post-LayerNorm.
func (e *Encoder) attention(layer *encoderLayer, h [][]float64) [][]float64 {
	seqLen := len(h)
	hSize := e.cfg.HiddenSize
	nHeads := e.cfg.NumAttentionHeads
	headDim := e.cfg.HeadDim
	scale := 1.0 / math.Sqrt(float64(headDim))

	qs := linearBatch(h, layer.qWeight, layer.qBias, hSize, hSize)
	ks := linearBatch(h, layer.kWeight, layer.kBias, hSize, hSize)
	vs := linearBatch(h, layer.vWeight, layer.vBias, hSize, hSize)

	attnOuts := make([][]float64, seqLen)
	for pos := range seqLen {
		attnOut := make([]float64, hSize)
		scores := make([]float64, seqLen)
		for hd := range nHeads {
			lo := hd * headDim
			hi := lo + headDim
			qHead := qs[pos][lo:hi]
			for t := range seqLen {
				kHead := ks[t][lo:hi]
				scores[t] = dot(qHead, kHead) * scale
			}
			softmaxInPlace(scores)
			outHead := attnOut[lo:hi]
			for t := range seqLen {
				w := scores[t]
				vHead := vs[t][lo:hi]
				for d := range headDim {
					outHead[d] += float64(w * vHead[d])
				}
			}
		}
		attnOuts[pos] = attnOut
	}
	return linearBatch(attnOuts, layer.oWeight, layer.oBias, hSize, hSize)
}

// addVectors returns a + b elementwise as a new slice.
func addVectors(a, b []float64) []float64 {
	out := make([]float64, len(a))
	for i := range a {
		out[i] = a[i] + b[i]
	}
	return out
}

// Embed runs the encoder forward pass on inputIDs and applies the sentence
// pooling and optional L2 normalization configured in modules.json /
// 1_Pooling/config.json.
func (e *Encoder) Embed(inputIDs []int) ([]float64, error) {
	if e.cfg.Pooling != config.PoolMean && e.cfg.Pooling != config.PoolCLS {
		return nil, fmt.Errorf("Embed requires mean or cls pooling, got %s", e.cfg.Pooling)
	}
	hidden, err := e.HiddenStates(inputIDs)
	if err != nil {
		return nil, err
	}
	return PoolHiddenStates(hidden, e.cfg.Pooling, e.cfg.Normalize)
}

// PoolHiddenStates reduces per-token hidden states [seqLen, hiddenSize] into a
// single embedding vector using mode (PoolMean or PoolCLS) and optionally L2
// normalizes it (matching sentence-transformers Normalize: v / max(||v||_2, 1e-12)).
func PoolHiddenStates(hidden [][]float64, mode config.PoolingMode, normalize bool) ([]float64, error) {
	if len(hidden) == 0 || len(hidden[0]) == 0 {
		return nil, fmt.Errorf("hidden states must be non-empty")
	}
	hSize := len(hidden[0])
	var pooled []float64
	switch mode {
	case config.PoolCLS:
		pooled = slices.Clone(hidden[0])
	case config.PoolMean:
		pooled = make([]float64, hSize)
		for pos := range hidden {
			for d := range hSize {
				pooled[d] += hidden[pos][d]
			}
		}
		invLen := 1.0 / float64(len(hidden))
		for d := range hSize {
			pooled[d] *= invLen
		}
	default:
		return nil, fmt.Errorf("unsupported sentence pooling mode %s", mode)
	}

	if normalize {
		norm := math.Sqrt(dot(pooled, pooled))
		denom := max(norm, 1e-12)
		for d := range hSize {
			pooled[d] /= denom
		}
	}
	return pooled, nil
}

// Classify runs a BertForSequenceClassification cross-encoder forward pass:
//
//	hidden = encoder(inputIDs, tokenTypeIDs)
//	pooled = tanh(pooler.dense(hidden[0]))
//	logits = classifier(pooled)
func (e *Encoder) Classify(inputIDs, tokenTypeIDs []int) ([]float64, error) {
	if e.closed {
		return nil, fmt.Errorf("encoder is closed")
	}
	if !e.hasClassifier || !e.hasPooler {
		return nil, fmt.Errorf("model does not have a BERT sequence classification head")
	}
	hidden, err := e.HiddenStatesWithTokenTypes(inputIDs, tokenTypeIDs)
	if err != nil {
		return nil, err
	}
	hSize := e.cfg.HiddenSize
	pooled := linear(hidden[0], e.poolerWeight, e.poolerBias, hSize, hSize)
	for i := range pooled {
		pooled[i] = fmath.Tanh(pooled[i])
	}
	return linear(pooled, e.classifierWeight, e.classifierBias, e.cfg.NumLabels, hSize), nil
}

// MLMLogits runs a BertForMaskedLM forward pass, returning per-token vocabulary
// logits of shape [len(inputIDs), vocab_size]:
//
//	hidden = encoder(inputIDs, tokenTypeIDs)
//	h      = LayerNorm(gelu(transform.dense(hidden)))
//	logits = decoder(h)
func (e *Encoder) MLMLogits(inputIDs, tokenTypeIDs []int) ([][]float64, error) {
	if e.closed {
		return nil, fmt.Errorf("encoder is closed")
	}
	if !e.hasMLMHead {
		return nil, fmt.Errorf("model does not have a BERT MLM head")
	}
	hidden, err := e.HiddenStatesWithTokenTypes(inputIDs, tokenTypeIDs)
	if err != nil {
		return nil, err
	}
	hSize := e.cfg.HiddenSize
	h := linearBatch(hidden, e.mlmTransformWeight, e.mlmTransformBias, hSize, hSize)
	for pos := range h {
		for i := range hSize {
			h[pos][i] = gelu(h[pos][i])
		}
		h[pos] = layerNorm(h[pos], e.mlmTransformLN, e.mlmTransformLNBias, e.cfg.LayerNormEps)
	}
	return linearBatch(h, e.mlmDecoderWeight, e.mlmDecoderBias, e.cfg.VocabSize, hSize), nil
}

// SPLADE runs the SPLADE sparse expansion head over inputIDs:
//
//	logits = MLMLogits(inputIDs, nil)                     [L, V]
//	vec[v] = max_{t=0..L-1} log(1 + max(0, logits[t][v])) [V]
//
// Returns the sorted nonzero vocabulary term IDs and their weights.
func (e *Encoder) SPLADE(inputIDs []int) (terms []int, weights []float64, err error) {
	logits, err := e.MLMLogits(inputIDs, nil)
	if err != nil {
		return nil, nil, err
	}
	vocab := e.cfg.VocabSize
	maxVals := make([]float64, vocab)
	for pos := range logits {
		row := logits[pos]
		for v := range vocab {
			if row[v] > 0 {
				val := fmath.Log1p(row[v])
				if val > maxVals[v] {
					maxVals[v] = val
				}
			}
		}
	}
	for v, val := range maxVals {
		if val > 0 {
			terms = append(terms, v)
			weights = append(weights, val)
		}
	}
	return terms, weights, nil
}
