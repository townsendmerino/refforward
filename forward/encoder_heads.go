// Encoder pooling and task heads: sentence-transformers pooling (mean, CLS,
// optional L2 normalization), BERT sequence classification (cross-encoder),
// and BERT MLM / SPLADE sparse expansion.

package forward

import (
	"fmt"
	"math"
	"slices"

	"github.com/townsendmerino/refforward/config"
	"github.com/townsendmerino/refforward/internal/fmath"
)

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
