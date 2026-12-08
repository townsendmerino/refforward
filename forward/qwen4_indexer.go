// qwen4_moe indexed attention: the QSA indexer (Qwen4MoeTextQSAIndexer) picks,
// for every query, which key positions its attention may read, and the attention
// (Qwen4MoeTextAttention) runs over exactly those.
//
// The keys are grouped into consecutive blocks of groupSize tokens. A query at
// position i (having seen c = i+1 tokens) may read
//
//   - the tokens of up to budget/groupSize complete blocks, the blocks with the
//     highest index scores among the c/groupSize blocks that lie entirely at or
//     before i, and
//   - the tail: the tokens of the unfinished block, positions
//     (c/groupSize)*groupSize .. i, at most groupSize-1 of them.
//
// Nothing else is visible, and there is no separate causal mask: a query whose
// own block has just completed (c a multiple of groupSize) has an empty tail and
// reads itself only if its block is among those selected.

package forward

import (
	"math"
	"slices"

	"github.com/townsendmerino/refforward/config"
)

// qwen4Indexer holds one attention layer's indexer weights.
type qwen4Indexer struct {
	qkProj    weightMatrix // index_qk_proj [(nHeads+1)*headDim, hidden]: nHeads queries, then one key
	qNorm     []float64    // q_layernorm [headDim], add-one
	kNorm     []float64    // k_layernorm [headDim], add-one
	nHeads    int
	headDim   int
	budget    int // tokens selectable from complete blocks
	groupSize int // tokens per key block
}

// qwen4GroupScores returns scores[pos][g], the indexer's score of key block g
// for the query at pos, over all ceil(seqLen/groupSize) blocks.
//
// Each token projects to nHeads index queries (RMS-normalized per head, then
// rotated by the token's position) and one index key. A block's key is the mean
// of its tokens' keys over groupSize slots (a block still short of tokens
// averages in zeros for the missing ones, but such a block is never selectable),
// RMS-normalized and rotated by the position of the block's first token. The
// score sums relu(query . key) over the index heads and divides by sqrt(headDim).
func qwen4GroupScores(idx *qwen4Indexer, h [][]float64, positions [][3]int, invFreq []float64, hidden int, eps float64) [][]float64 {
	seqLen := len(h)
	hd := idx.headDim
	qk := linearBatch(h, idx.qkProj, nil, (idx.nHeads+1)*hd, hidden)

	queries := make([][]float64, seqLen)
	for pos := range seqLen {
		q := slices.Clone(qk[pos][:idx.nHeads*hd])
		for hh := range idx.nHeads {
			copy(q[hh*hd:(hh+1)*hd], rmsNormAddOne(q[hh*hd:(hh+1)*hd], idx.qNorm, eps))
		}
		applyRoPE(q, idx.nHeads, hd, positions[pos], invFreq, 1.0, config.MRoPENone, nil)
		queries[pos] = q
	}

	nGroups := (seqLen + idx.groupSize - 1) / idx.groupSize
	keys := make([][]float64, nGroups)
	for g := range nGroups {
		mean := make([]float64, hd)
		for pos := g * idx.groupSize; pos < min((g+1)*idx.groupSize, seqLen); pos++ {
			for d, v := range qk[pos][idx.nHeads*hd:] {
				mean[d] += v
			}
		}
		for d := range mean {
			mean[d] /= float64(idx.groupSize)
		}
		key := rmsNormAddOne(mean, idx.kNorm, eps)
		applyRoPE(key, 1, hd, positions[g*idx.groupSize], invFreq, 1.0, config.MRoPENone, nil)
		keys[g] = key
	}

	scores := make([][]float64, seqLen)
	for pos := range seqLen {
		row := make([]float64, nGroups)
		for g := range nGroups {
			var sum float64
			for hh := range idx.nHeads {
				sum += max(0, dot(queries[pos][hh*hd:(hh+1)*hd], keys[g]))
			}
			row[g] = sum / math.Sqrt(float64(hd))
		}
		scores[pos] = row
	}
	return scores
}

// qwen4SelectKeys is select_compression_indices for one query without padding
// or a cache: the key positions, ascending, that the query at pos may attend to
// given its block scores. Blocks g < (pos+1)/groupSize are complete and compete
// for budget/groupSize places; equal scores go to the lower block, as
// selectTopK's do. The tail positions follow.
func qwen4SelectKeys(scores []float64, pos, budget, groupSize int) []int {
	seen := pos + 1
	complete := seen / groupSize
	nPick := min(budget/groupSize, len(scores), complete)

	var sel []int
	if nPick > 0 {
		_, groups := selectTopK(scores[:complete], nPick, 0)
		slices.Sort(groups)
		for _, g := range groups {
			for j := range groupSize {
				sel = append(sel, g*groupSize+j)
			}
		}
	}
	for p := complete * groupSize; p < seen; p++ {
		sel = append(sel, p)
	}
	return sel
}

// qwen4Attention is one indexed_attention layer on the mixed stream input h
// ([seqLen][hidden]).
//
// q_proj yields, per head, a query and an output gate of head_dim each. Queries
// and keys are RMS-normalized per head and rotated (partial RoPE on the leading
// rotary channels), each query attends over the key positions the indexer
// selected for it, and the concatenated head outputs are multiplied by
// sigmoid(gate) before o_proj.
func (m *Model) qwen4Attention(layer *llamaLayer, h [][]float64, positions [][3]int) [][]float64 {
	hSize := m.cfg.HiddenSize
	nHeads, nKV, headDim := layer.numHeads, layer.numKVHeads, layer.headDim
	qDim, kvDim := nHeads*headDim, nKV*headDim
	eps := m.cfg.RMSNormEps
	idx := layer.qwen4.indexer

	qs := linearBatch(h, layer.qWeight, layer.qBias, qDim, hSize)
	ks := linearBatch(h, layer.kWeight, layer.kBias, kvDim, hSize)
	vs := linearBatch(h, layer.vWeight, layer.vBias, kvDim, hSize)
	applyQKNorm(qs, layer.qNorm, config.QKNormPerHead, config.NormRMSAddOne, nHeads, headDim, eps)
	applyQKNorm(ks, layer.kNorm, config.QKNormPerHead, config.NormRMSAddOne, nKV, headDim, eps)
	for pos := range h {
		applyRoPE(qs[pos], nHeads, headDim, positions[pos], layer.invFreq, 1.0, config.MRoPENone, nil)
		applyRoPE(ks[pos], nKV, headDim, positions[pos], layer.invFreq, 1.0, config.MRoPENone, nil)
	}

	scores := qwen4GroupScores(idx, h, positions, layer.invFreq, hSize, eps)
	groupSize := nHeads / nKV
	attnOuts := make([][]float64, len(h))
	for pos := range h {
		sel := qwen4SelectKeys(scores[pos], pos, idx.budget, idx.groupSize)
		out := make([]float64, qDim)
		weights := make([]float64, len(sel))
		for hd := range nHeads {
			kLo := (hd / groupSize) * headDim
			qHead := qs[pos][hd*headDim : (hd+1)*headDim]
			for i, key := range sel {
				weights[i] = dot(qHead, ks[key][kLo:kLo+headDim]) * m.cfg.AttentionScale
			}
			softmaxInPlace(weights)
			outHead := out[hd*headDim : (hd+1)*headDim]
			for i, key := range sel {
				vHead := vs[key][kLo : kLo+headDim]
				for d := range headDim {
					outHead[d] += float64(weights[i] * vHead[d])
				}
			}
		}
		attnOuts[pos] = out
	}
	applyAttnOutputGate(attnOuts, h, layer.attnGateWeight, layer.attnGateBias, config.AttnGateSigmoid, true, nHeads, headDim, hSize)
	return linearBatch(attnOuts, layer.oWeight, layer.oBias, hSize, qDim)
}
