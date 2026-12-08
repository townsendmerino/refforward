// Checkpoint loader for qwen4_moe (Qwen4MoeForCausalLM state-dict names).

package forward

import (
	"fmt"
	"slices"

	"github.com/townsendmerino/refforward/config"
	"github.com/townsendmerino/refforward/safetensors"
)

// loadQwen4Model builds a qwen4_moe Model. The model has no final norm; the
// hyper_connection_mixer feeds the LM head.
func loadQwen4Model(cfg config.Llama, store *safetensors.Store) (*Model, error) {
	const basePfx = "model."
	embed, err := viewTensor(store, basePfx+"embed_tokens.weight", cfg.VocabSize, cfg.HiddenSize)
	if err != nil {
		return nil, err
	}

	layers := make([]llamaLayer, cfg.NumHiddenLayers)
	for i := range layers {
		pfx := fmt.Sprintf("%slayers.%d.", basePfx, i)
		lc := cfg.Layers[i]
		l := &layers[i]
		l.numHeads = lc.NumAttentionHeads
		l.numKVHeads = lc.NumKeyValueHeads
		l.headDim = lc.HeadDim
		q := &qwen4Layer{}
		l.qwen4 = q

		if q.attnHC, err = loadQwen4HyperConnection(cfg, store, pfx+"attn_hyper_connection.", true); err != nil {
			return nil, err
		}
		if q.mlpHC, err = loadQwen4HyperConnection(cfg, store, pfx+"mlp_hyper_connection.", true); err != nil {
			return nil, err
		}

		if lc.IsDeltaNet {
			// Qwen3.5's unfused in_proj_qkv / in_proj_z / in_proj_b / in_proj_a layout.
			if l.deltaNet, err = loadQwen35DeltaNet(cfg, store, pfx+"linear_attn."); err != nil {
				return nil, err
			}
		} else {
			if err = loadQwen4Attention(cfg, lc, store, pfx+"self_attn.", l); err != nil {
				return nil, err
			}
		}

		if l.moe, err = loadDecoderMoELayer(cfg, store, pfx); err != nil {
			return nil, err
		}

		if pleIdx := cfg.Qwen4.PLELayerIndex[i]; pleIdx >= 0 {
			if q.ple, err = loadQwen4PLE(cfg, store, pfx+"ple.", pleIdx); err != nil {
				return nil, err
			}
		}
	}

	mixer, err := loadQwen4HyperConnection(cfg, store, basePfx+"hyper_connection_mixer.", false)
	if err != nil {
		return nil, err
	}

	lmHead := contigMatrix(embed)
	if !cfg.TieWordEmbeddings {
		v, err := viewTensor(store, "lm_head.weight", cfg.VocabSize, cfg.HiddenSize)
		if err != nil {
			return nil, err
		}
		lmHead = contigMatrix(v)
	}

	return &Model{
		cfg:         cfg,
		basePfx:     basePfx,
		store:       store,
		embedTokens: embed,
		layers:      layers,
		lmHead:      lmHead,
		qwen4Mixer:  &mixer,
	}, nil
}

// loadQwen4HyperConnection loads one Qwen4MoeTextGatedResidual. The final mixer
// has no block_inject_weight.
func loadQwen4HyperConnection(cfg config.Llama, store *safetensors.Store, pfx string, withInject bool) (qwen4HyperConnection, error) {
	hcCount, lowRank := cfg.Qwen4.HCCount, cfg.Qwen4.HCLowRank
	width := hcCount * cfg.HiddenSize
	var hc qwen4HyperConnection
	var err error
	if hc.norm, err = readTensor(store, pfx+"hc_norm.weight", width); err != nil {
		return hc, err
	}
	down, err := viewTensor(store, pfx+"input_mix_weight_down.weight", lowRank, width)
	if err != nil {
		return hc, err
	}
	hc.down = contigMatrix(down)
	up, err := viewTensor(store, pfx+"input_mix_weight_up.weight", width, lowRank)
	if err != nil {
		return hc, err
	}
	hc.up = contigMatrix(up)
	if withInject {
		inject, err := viewTensor(store, pfx+"block_inject_weight.weight", hcCount, width)
		if err != nil {
			return hc, err
		}
		hc.inject = contigMatrix(inject)
		hc.hasInject = true
	}
	return hc, nil
}

// loadQwen4Attention loads an indexed_attention layer: q_proj holding, per head,
// the query rows then the output-gate rows (the fused layout loadStandardAttentionAt
// reads for cfg.AttnGateFusedInQ), k/v/o projections, the per-head q_norm and
// k_norm, and the indexer.
func loadQwen4Attention(cfg config.Llama, lc config.LayerConfig, store *safetensors.Store, pfx string, l *llamaLayer) error {
	if err := loadStandardAttentionAt(cfg, store, pfx, l); err != nil {
		return err
	}
	var err error
	if l.qNorm, err = readTensor(store, pfx+"q_norm.weight", l.headDim); err != nil {
		return err
	}
	if l.kNorm, err = readTensor(store, pfx+"k_norm.weight", l.headDim); err != nil {
		return err
	}
	l.useRoPE = true
	l.invFreq = ropeInvFreq(lc.RoPE.RotaryDim, lc.RoPE.Theta)
	l.ropeAttnFactor = 1.0

	q4 := cfg.Qwen4
	idx := &qwen4Indexer{
		nHeads:    q4.IndexerHeads,
		headDim:   q4.IndexerHeadDim,
		budget:    q4.IndexerBudget,
		groupSize: q4.IndexerCompressRatio,
	}
	qk, err := viewTensor(store, pfx+"indexer.index_qk_proj.weight", (idx.nHeads+1)*idx.headDim, cfg.HiddenSize)
	if err != nil {
		return err
	}
	idx.qkProj = contigMatrix(qk)
	if idx.qNorm, err = readTensor(store, pfx+"indexer.q_layernorm.weight", idx.headDim); err != nil {
		return err
	}
	if idx.kNorm, err = readTensor(store, pfx+"indexer.k_layernorm.weight", idx.headDim); err != nil {
		return err
	}
	l.qwen4.indexer = idx
	return nil
}

// loadQwen4PLE loads one Qwen4MoeTextPLELayer.
//
// The hash multipliers, head vocabulary sizes and head offsets follow from the
// config, and a state dict also stores them as int64 buffers. Hugging Face
// loads the stored buffers over the derived ones, so they are used when present;
// they must then address rows inside the embedding table, whose shape always
// follows from the config.
//
// Only the single ngram_embedding.weight tensor of a state dict is read. A
// checkpoint written by save_pretrained splits that table into
// split_ngram_parts shards; that layout is not implemented and is refused by
// the missing tensor's name.
func loadQwen4PLE(cfg config.Llama, store *safetensors.Store, pfx string, pleLayerIndex int) (*qwen4PLE, error) {
	q4 := cfg.Qwen4
	hidden := cfg.HiddenSize
	width := q4.HCCount * hidden
	ngramHeads := (q4.NGramSize - 1) * q4.HeadsPerNGram
	headDim := q4.PLEEmbedDim / ngramHeads

	sizes, offsets, rows := qwen4HeadVocab(q4.NGramVocabBase, ngramHeads, pleLayerIndex, q4.NGramVocabDivisor)
	p := &qwen4PLE{
		hash: qwen4NGramHash{
			ngramSize:     q4.NGramSize,
			headsPerNGram: q4.HeadsPerNGram,
			eos:           int64(q4.EOSTokenID),
			multipliers:   qwen4LayerMultipliers(cfg.VocabSize, q4.NGramSize, pleLayerIndex, q4.Seed),
			vocabSizes:    sizes,
			offsets:       offsets,
		},
		tableRows: rows,
		headDim:   headDim,
		embedDim:  q4.PLEEmbedDim,
		kernel:    q4.PLEConvKernel,
		dilation:  q4.NGramSize,
	}

	embPfx := pfx + "ple_embedding."
	tableName := embPfx + "ngram_embedding.weight"
	if !store.Has(tableName) {
		return nil, fmt.Errorf("tensor %q is missing: an n-gram embedding table split into split_ngram_parts shards is not implemented", tableName)
	}
	var err error
	if p.table, err = viewTensor(store, tableName, rows, headDim); err != nil {
		return nil, err
	}
	for _, buf := range []struct {
		name string
		dst  *[]int64
	}{
		{embPfx + "layer_multipliers", &p.hash.multipliers},
		{embPfx + "ngram_heads_vocab_sizes", &p.hash.vocabSizes},
		{embPfx + "ngram_heads_offsets", &p.hash.offsets},
	} {
		if !store.Has(buf.name) {
			continue
		}
		v, err := store.View(buf.name)
		if err != nil {
			return nil, err
		}
		if !slices.Equal(v.Shape, []int{len(*buf.dst)}) {
			return nil, fmt.Errorf("tensor %q: shape %v != expected [%d]", buf.name, v.Shape, len(*buf.dst))
		}
		if *buf.dst, err = v.Int64(); err != nil {
			return nil, err
		}
	}
	for h := range ngramHeads {
		size, off := p.hash.vocabSizes[h], p.hash.offsets[h]
		if size <= 0 || off < 0 || off > int64(rows) || size > int64(rows)-off {
			return nil, fmt.Errorf("n-gram head %d under %q: vocabulary size %d at offset %d does not fit the %d-row embedding table", h, embPfx, size, off, rows)
		}
	}

	keyProj, err := viewTensor(store, pfx+"key_proj.weight", width, q4.PLEEmbedDim)
	if err != nil {
		return nil, err
	}
	p.keyProj = contigMatrix(keyProj)
	valueProj, err := viewTensor(store, pfx+"value_proj.weight", hidden, q4.PLEEmbedDim)
	if err != nil {
		return nil, err
	}
	p.valueProj = contigMatrix(valueProj)
	if p.normKey, err = readTensor(store, pfx+"norm_key.weight", width); err != nil {
		return nil, err
	}
	if p.normQuery, err = readTensor(store, pfx+"norm_query.weight", width); err != nil {
		return nil, err
	}
	if p.normConv, err = readTensor(store, pfx+"norm_conv.weight", width); err != nil {
		return nil, err
	}
	if p.convWeight, err = readTensor(store, pfx+"conv1d.weight", width, 1, q4.PLEConvKernel); err != nil {
		return nil, err
	}
	return p, nil
}
