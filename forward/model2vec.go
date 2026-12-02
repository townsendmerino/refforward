// Model2Vec static-embedding forward pass (no transformer layers).
//
// Supports both standard unquantized checkpoints (single "embeddings" [V, D]
// table, e.g. potion-retrieval-32M) and vocabulary-quantized checkpoints
// ("embeddings" [M, D] + "mapping" I64 [V] + "weights" F64 [V], e.g.
// potion-code-16M). Each token id maps to embeddings[mapping[id]] * weights[id]
// (or embeddings[id] directly when mapping/weights are absent), tokens are
// mean-pooled, and the result is optionally L2-normalized.

package forward

import (
	"fmt"
	"math"

	"github.com/townsendmerino/refforward/config"
	"github.com/townsendmerino/refforward/safetensors"
)

// Model2Vec holds a loaded Model2Vec StaticModel checkpoint.
type Model2Vec struct {
	cfg   config.Model2Vec
	store *safetensors.Store

	embeddings safetensors.View
	numRows    int
	vocabSize  int
	dim        int
	mapping    []int64   // nil when unquantized (identity mapping)
	weights    []float64 // nil when unweighted

	closed bool
}

// LoadModel2Vec loads config.json (and optional modules.json) and opens
// model.safetensors from dir. Call Close when done to release memory mappings.
func LoadModel2Vec(dir string) (*Model2Vec, error) {
	cfg, err := config.LoadModel2VecDir(dir)
	if err != nil {
		return nil, err
	}
	store, err := safetensors.OpenDir(dir)
	if err != nil {
		return nil, err
	}
	m, err := loadModel2VecFromStore(cfg, store)
	if err != nil {
		_ = store.Close()
		return nil, err
	}
	return m, nil
}

// Close releases the underlying safetensors store and any memory mappings.
func (m *Model2Vec) Close() error {
	if m == nil || m.store == nil {
		return nil
	}
	m.closed = true
	return m.store.Close()
}

// Config returns the resolved Model2Vec configuration.
func (m *Model2Vec) Config() config.Model2Vec {
	return m.cfg
}

// VocabSize returns the number of valid input token IDs [0, VocabSize).
func (m *Model2Vec) VocabSize() int {
	return m.vocabSize
}

// EmbeddingDim returns the output embedding vector length.
func (m *Model2Vec) EmbeddingDim() int {
	return m.dim
}

// HasMapping reports whether the checkpoint carries a vocabulary mapping table.
func (m *Model2Vec) HasMapping() bool {
	return m.mapping != nil
}

// HasWeights reports whether the checkpoint carries per-token pooling weights.
func (m *Model2Vec) HasWeights() bool {
	return m.weights != nil
}

func loadModel2VecFromStore(cfg config.Model2Vec, store *safetensors.Store) (*Model2Vec, error) {
	embView, err := store.View("embeddings")
	if err != nil {
		return nil, err
	}
	switch embView.DType {
	case "F64", "F32", "BF16", "F16":
	default:
		return nil, fmt.Errorf("tensor %q: unsupported dtype %q (want F64, F32, BF16, or F16)", "embeddings", embView.DType)
	}
	if len(embView.Shape) != 2 || embView.Shape[0] <= 0 || embView.Shape[1] <= 0 {
		return nil, fmt.Errorf("tensor %q: expected 2D positive shape [rows, dim], got %v", "embeddings", embView.Shape)
	}
	numRows, dim := embView.Shape[0], embView.Shape[1]
	if cfg.HiddenDim > 0 && cfg.HiddenDim != dim {
		return nil, fmt.Errorf("embeddings dim (%d) != config hidden_dim (%d)", dim, cfg.HiddenDim)
	}
	if cfg.VocabQuantization > 0 && cfg.VocabQuantization != numRows {
		return nil, fmt.Errorf("embeddings rows (%d) != config vocabulary_quantization (%d)", numRows, cfg.VocabQuantization)
	}

	vocabSize := numRows
	var mapping []int64
	if store.Has("mapping") {
		mv, err := store.View("mapping")
		if err != nil {
			return nil, err
		}
		if len(mv.Shape) != 1 || mv.Shape[0] <= 0 {
			return nil, fmt.Errorf("tensor %q: expected 1D positive shape [vocab], got %v", "mapping", mv.Shape)
		}
		mapping, err = mv.Int64()
		if err != nil {
			return nil, err
		}
		for i, idx := range mapping {
			if idx < 0 || idx >= int64(numRows) {
				return nil, fmt.Errorf("mapping[%d] = %d out of range [0, %d)", i, idx, numRows)
			}
		}
		vocabSize = len(mapping)
	}

	var weights []float64
	if store.Has("weights") {
		weights, err = readTensor(store, "weights", vocabSize)
		if err != nil {
			return nil, err
		}
	}

	return &Model2Vec{
		cfg:        cfg,
		store:      store,
		embeddings: embView,
		numRows:    numRows,
		vocabSize:  vocabSize,
		dim:        dim,
		mapping:    mapping,
		weights:    weights,
	}, nil
}

// Embed computes the Model2Vec sentence embedding for inputIDs:
//
//	for each token id in inputIDs:
//	    row = embeddings[mapping[id]]   (or embeddings[id] if no mapping)
//	    v   = row * weights[id]         (or row if no weights)
//	out = mean(v over tokens)           (all zeros if inputIDs is empty)
//	if cfg.Normalize: out = out / max(||out||_2, 1e-12)
func (m *Model2Vec) Embed(inputIDs []int) ([]float64, error) {
	if m.closed {
		return nil, fmt.Errorf("model2vec is closed")
	}
	out := make([]float64, m.dim)
	if len(inputIDs) == 0 {
		return out, nil
	}

	rowBuf := make([]float64, m.dim)
	for pos, id := range inputIDs {
		if id < 0 || id >= m.vocabSize {
			return nil, fmt.Errorf("token id %d at pos %d out of vocab range [0, %d)", id, pos, m.vocabSize)
		}
		rowIdx := id
		if m.mapping != nil {
			rowIdx = int(m.mapping[id])
		}
		if err := m.embeddings.DecodeFloat64(rowBuf, rowIdx*m.dim); err != nil {
			return nil, fmt.Errorf("decode embedding row %d (token %d): %w", rowIdx, id, err)
		}
		if m.weights != nil {
			w := m.weights[id]
			for d := range m.dim {
				out[d] += float64(rowBuf[d] * w)
			}
		} else {
			for d := range m.dim {
				out[d] += rowBuf[d]
			}
		}
	}

	invLen := 1.0 / float64(len(inputIDs))
	for d := range m.dim {
		out[d] *= invLen
	}

	if m.cfg.Normalize {
		norm := math.Sqrt(dot(out, out))
		denom := max(norm, 1e-12)
		for d := range m.dim {
			out[d] /= denom
		}
	}
	return out, nil
}
