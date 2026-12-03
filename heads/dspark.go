// DSpark semi-autoregressive block drafter: reuses blockTrunk for context
// fusion and non-causal cross-attention, and adds own embedding/LM head,
// sequential rank-256 vanilla Markov head, and per-position confidence head.

package heads

import (
	"fmt"

	"github.com/townsendmerino/refforward/safetensors"
)

// DSparkConfig holds the resolved hyperparameters for a DSpark drafter.
type DSparkConfig struct {
	BlockDraftConfig
	MarkovRank               int
	MarkovHeadType           string
	EnableConfidenceHead     bool
	ConfidenceHeadWithMarkov bool
}

// DSpark is a semi-autoregressive block drafter sharing the DFlash non-causal
// trunk and adding its own embeddings, LM head, sequential Markov head, and
// optional confidence head.
type DSpark struct {
	store *safetensors.Store
	cfg   DSparkConfig
	trunk *blockTrunk

	embedWeight safetensors.View // [vocab, hidden]
	lmHead      safetensors.View // [vocab, hidden]
	markovW1    safetensors.View // [vocab, markovRank]
	markovW2    safetensors.View // [vocab, markovRank]

	confWeight safetensors.View // [1, confInDim] when EnableConfidenceHead
	confBias   []float64        // [1] when EnableConfidenceHead
	confInDim  int
}

// LoadDSpark loads a DSpark drafter checkpoint directory containing config.json
// and safetensors weights. Call Close when finished.
func LoadDSpark(dir string) (*DSpark, error) {
	raw, baseCfg, err := parseRawBlockDraftConfig(dir)
	if err != nil {
		return nil, err
	}
	if baseCfg.VocabSize <= 0 {
		return nil, fmt.Errorf("dspark: vocab_size must be positive, got %d", baseCfg.VocabSize)
	}
	if raw.MarkovRank <= 0 {
		return nil, fmt.Errorf("dspark: markov_rank must be positive, got %d", raw.MarkovRank)
	}
	headType := raw.MarkovHeadType
	if headType == "" {
		headType = "vanilla"
	}
	if headType != "vanilla" {
		return nil, fmt.Errorf("dspark: markov_head_type %q is not implemented (want vanilla)", headType)
	}

	store, err := safetensors.OpenDir(dir)
	if err != nil {
		return nil, fmt.Errorf("open weights in %s: %w", dir, err)
	}
	ok := false
	defer func() {
		if !ok {
			_ = store.Close()
		}
	}()

	trunk, err := loadBlockTrunk(&baseCfg, store)
	if err != nil {
		return nil, err
	}

	prefix := ""
	if !store.Has("fc.weight") && store.Has("model.fc.weight") {
		prefix = "model."
	}

	vocab := baseCfg.VocabSize
	hSize := baseCfg.HiddenSize
	rank := raw.MarkovRank

	embedWeight, err := viewTensor(store, prefix+"embed_tokens.weight", vocab, hSize)
	if err != nil {
		return nil, err
	}
	lmHeadName := "lm_head.weight"
	if !store.Has(lmHeadName) && store.Has(prefix+"lm_head.weight") {
		lmHeadName = prefix + "lm_head.weight"
	}
	lmHead, err := viewTensor(store, lmHeadName, vocab, hSize)
	if err != nil {
		return nil, err
	}
	markovW1, err := viewTensor(store, prefix+"markov_w1.weight", vocab, rank)
	if err != nil {
		return nil, err
	}
	markovW2, err := viewTensor(store, prefix+"markov_w2.weight", vocab, rank)
	if err != nil {
		return nil, err
	}

	enableConf := false
	if raw.EnableConfidenceHead != nil {
		enableConf = *raw.EnableConfidenceHead
	} else if raw.ConfidenceHeadAlpha != nil && *raw.ConfidenceHeadAlpha > 0 {
		enableConf = true
	} else if store.Has(prefix + "confidence_head.proj.weight") {
		enableConf = true
	}
	confWithMarkov := raw.ConfidenceHeadWithMarkov != nil && *raw.ConfidenceHeadWithMarkov

	var confWeight safetensors.View
	var confBias []float64
	confInDim := 0
	if enableConf {
		confInDim = hSize
		if confWithMarkov {
			confInDim += rank
		}
		if confWeight, err = viewTensor(store, prefix+"confidence_head.proj.weight", 1, confInDim); err != nil {
			return nil, err
		}
		if store.Has(prefix + "confidence_head.proj.bias") {
			if confBias, err = readTensor(store, prefix+"confidence_head.proj.bias", 1); err != nil {
				return nil, err
			}
		}
	}

	cfg := DSparkConfig{
		BlockDraftConfig:         baseCfg,
		MarkovRank:               rank,
		MarkovHeadType:           headType,
		EnableConfidenceHead:     enableConf,
		ConfidenceHeadWithMarkov: confWithMarkov,
	}
	ok = true
	return &DSpark{
		store:       store,
		cfg:         cfg,
		trunk:       trunk,
		embedWeight: embedWeight,
		lmHead:      lmHead,
		markovW1:    markovW1,
		markovW2:    markovW2,
		confWeight:  confWeight,
		confBias:    confBias,
		confInDim:   confInDim,
	}, nil
}

// Close releases the underlying safetensors memory mappings.
func (d *DSpark) Close() error {
	if d == nil || d.store == nil {
		return nil
	}
	return d.store.Close()
}

// Config returns the resolved DSpark configuration.
func (d *DSpark) Config() DSparkConfig {
	return d.cfg
}

// EmbedBlock looks up tokenIDs in DSpark's own embed_tokens table.
func (d *DSpark) EmbedBlock(tokenIDs []int) ([][]float64, error) {
	if len(tokenIDs) == 0 {
		return nil, fmt.Errorf("EmbedBlock: empty tokenIDs")
	}
	hSize := d.cfg.HiddenSize
	vocab := d.cfg.VocabSize
	out := make([][]float64, len(tokenIDs))
	for i, id := range tokenIDs {
		if id < 0 || id >= vocab {
			return nil, fmt.Errorf("EmbedBlock: token %d at pos %d out of range [0, %d)", id, i, vocab)
		}
		row := make([]float64, hSize)
		if err := d.embedWeight.DecodeFloat64(row, id*hSize); err != nil {
			return nil, err
		}
		out[i] = row
	}
	return out, nil
}

// FuseContext projects and normalizes captured target hidden states.
func (d *DSpark) FuseContext(taps [][][]float64) ([][]float64, error) {
	return d.trunk.fuseContext(taps)
}

// ForwardTrunk runs the shared non-causal drafter trunk over fusedCtx and
// blockIn at position offset ctxOffset.
func (d *DSpark) ForwardTrunk(fusedCtx, blockIn [][]float64, ctxOffset int) (layerOuts [][][]float64, trunkOut [][]float64, err error) {
	return d.trunk.forwardTrunk(fusedCtx, blockIn, ctxOffset)
}

// BaseLogits projects all block positions (logits_start = 0) through DSpark's
// own lm_head.weight.
func (d *DSpark) BaseLogits(trunkOut [][]float64) ([][]float64, error) {
	if len(trunkOut) == 0 {
		return nil, fmt.Errorf("BaseLogits: empty trunkOut")
	}
	hSize := d.cfg.HiddenSize
	for i, row := range trunkOut {
		if len(row) != hSize {
			return nil, fmt.Errorf("BaseLogits: trunkOut[%d] width %d, want %d", i, len(row), hSize)
		}
	}
	return linearBatch(trunkOut, d.lmHead, nil, d.cfg.VocabSize, hSize), nil
}

// SampleBlockGreedy runs the sequential rank-256 vanilla Markov head:
//
//	for i = 0..B-1:
//	    step_logits[i] = baseLogits[i] + markov_w2 @ markov_w1[prev]
//	    sampled[i]     = argmax(step_logits[i])
//	    prev           = sampled[i]
//
// starting with prev = firstPrevTokenID (typically block_ids[0], the anchor).
func (d *DSpark) SampleBlockGreedy(baseLogits [][]float64, firstPrevTokenID int) (sampled []int, corrected [][]float64, err error) {
	if len(baseLogits) == 0 {
		return nil, nil, fmt.Errorf("SampleBlockGreedy: empty baseLogits")
	}
	vocab := d.cfg.VocabSize
	rank := d.cfg.MarkovRank
	if firstPrevTokenID < 0 || firstPrevTokenID >= vocab {
		return nil, nil, fmt.Errorf("SampleBlockGreedy: firstPrevTokenID %d out of range [0, %d)", firstPrevTokenID, vocab)
	}

	B := len(baseLogits)
	sampled = make([]int, B)
	corrected = make([][]float64, B)
	lat := make([]float64, rank)
	prev := firstPrevTokenID
	for i := range B {
		if len(baseLogits[i]) != vocab {
			return nil, nil, fmt.Errorf("SampleBlockGreedy: baseLogits[%d] width %d, want %d", i, len(baseLogits[i]), vocab)
		}
		if err := d.markovW1.DecodeFloat64(lat, prev*rank); err != nil {
			return nil, nil, err
		}
		bias := linear(lat, d.markovW2, nil, vocab, rank)
		row := make([]float64, vocab)
		for v := range vocab {
			row[v] = baseLogits[i][v] + bias[v]
		}
		corrected[i] = row
		next := Argmax(row)
		sampled[i] = next
		prev = next
	}
	return sampled, corrected, nil
}

// Confidence computes the per-position accept-rate logit for each position in
// trunkOut. When ConfidenceHeadWithMarkov is enabled, prevTokenIDs must supply
// the previous token id at every position ([anchor, sampled[0], ..., sampled[B-2]])
// so its markov_w1 embedding is concatenated onto trunkOut[i].
func (d *DSpark) Confidence(trunkOut [][]float64, prevTokenIDs []int) ([]float64, error) {
	if !d.cfg.EnableConfidenceHead {
		return nil, fmt.Errorf("Confidence: confidence head is disabled")
	}
	B := len(trunkOut)
	if B == 0 {
		return nil, fmt.Errorf("Confidence: empty trunkOut")
	}
	hSize := d.cfg.HiddenSize
	rank := d.cfg.MarkovRank
	vocab := d.cfg.VocabSize
	if d.cfg.ConfidenceHeadWithMarkov && len(prevTokenIDs) != B {
		return nil, fmt.Errorf("Confidence: len(prevTokenIDs)=%d != len(trunkOut)=%d", len(prevTokenIDs), B)
	}

	feats := make([][]float64, B)
	for i := range B {
		if len(trunkOut[i]) != hSize {
			return nil, fmt.Errorf("Confidence: trunkOut[%d] width %d, want %d", i, len(trunkOut[i]), hSize)
		}
		if d.cfg.ConfidenceHeadWithMarkov {
			id := prevTokenIDs[i]
			if id < 0 || id >= vocab {
				return nil, fmt.Errorf("Confidence: prevTokenIDs[%d]=%d out of range [0, %d)", i, id, vocab)
			}
			feat := make([]float64, hSize+rank)
			copy(feat[:hSize], trunkOut[i])
			if err := d.markovW1.DecodeFloat64(feat[hSize:], id*rank); err != nil {
				return nil, err
			}
			feats[i] = feat
		} else {
			feats[i] = trunkOut[i]
		}
	}

	raw := linearBatch(feats, d.confWeight, d.confBias, 1, d.confInDim)
	out := make([]float64, B)
	for i := range B {
		out[i] = raw[i][0]
	}
	return out, nil
}
