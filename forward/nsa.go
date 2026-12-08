// Native Sparse Attention (llama-nsa), written from public source that was
// read, not run:
//
//   - the family's model code, modeling_llama_nsa.py of zen-E/NSA-1B on the
//     Hugging Face Hub at revision 3dc3694d2f873820122b094276ae626a44f00a36.
//     LlamaNSAAttention projects q, k, v and three gates per query head,
//     rotates q and k as Llama does, and calls parallel_nsa.
//   - the op, fla-org/native-sparse-attention at commit
//     bd67af59b90afa34b25f61d2922e612d10dba3bd. native_sparse_attention/ops/
//     naive.py (compression, naive_nsa_compression, naive_nsa,
//     naive_nsa_with_compression) is the plain PyTorch statement of it, which
//     this file follows; ops/parallel.py is the Triton kernel parallel_nsa
//     that the model calls.
//
// Names below (BS, C, S, G, casual_mask, local_mask, g_cmp, g_slc, g_swa) are
// naive.py's.
//
// For a query at token t, with blocks of BS tokens and own block m = t // BS:
//
//	compressed  softmax over the mean-pooled keys of the blocks that are
//	            complete at t (block c is visible when its last token
//	            (c+1)*BS-1 <= t); zero when no block is complete yet
//	selected    the compressed weights, summed over the G query heads of one
//	            key/value head and with block m forced to 1 per head, pick the
//	            top S = min(block_counts, C) blocks; softmax over the tokens
//	            <= t of the picked blocks
//	sliding     softmax over tokens max(0, t-window_size+1) .. t
//
// Each branch is scaled by its own sigmoid gate and the output is
// (selected + sliding) + compressed, in that order.
//
// naive.py and the kernel were read against each other. They state the same
// scores, masks, group sum and forced own block, and differ in four places:
//
//   - parallel_nsa asserts that G is a multiple of 16; naive.py runs any G.
//     This file runs any G (the committed golden has G = 2).
//   - parallel_nsa_topk rounds block_counts up to a power of two and reads that
//     many blocks; naive.py reads block_counts. config refuses a block_counts
//     that is not a power of two, where the two would differ.
//   - parallel_nsa adds (selected + compressed) + sliding; naive.py adds
//     (selected + sliding) + compressed. Same value up to rounding; this file
//     uses naive.py's order.
//   - naive.py casts q, k and v to float32; this file is float64.

package forward

// nsaSpec describes one Native Sparse Attention layer.
type nsaSpec struct {
	nHeads      int     // query heads (HQ)
	nKV         int     // key/value heads (H); query head hq reads kv head hq / (nHeads/nKV)
	headDim     int     // per-head width of q, k and v
	scale       float64 // multiplies the queries before every dot product
	blockSize   int     // BS
	blockCounts int     // blocks the selected branch reads per query
	windowSize  int     // sliding-window width; 0 turns the branch off
}

// Gate order inside g_proj's three outputs per query head: LlamaNSAAttention
// unbinds sigmoid(g_proj(h)) viewed as [.., head, 3] into g_cmp, g_slc, g_swa.
const (
	nsaGateCmp = 0
	nsaGateSlc = 1
	nsaGateSwa = 2
)

// floorDiv is Python's and torch's integer //: the quotient rounded toward
// negative infinity. Go's / truncates toward zero, which differs for a < 0.
func floorDiv(a, b int) int {
	q := a / b
	if (a%b != 0) && ((a < 0) != (b < 0)) {
		q--
	}
	return q
}

// nsaCausalMasked is the reference's casual_mask[t, c]: true when compressed
// block c must not be read at token t.
//
//	casual_mask = (arange(T) - BS + 1)[:, None] // BS < arange(C)[None, :]
func nsaCausalMasked(t, c, blockSize int) bool {
	return floorDiv(t-blockSize+1, blockSize) < c
}

// nsaCompress is the reference's compression(): k and v are padded with zero
// rows to a whole number of blocks and each block of blockSize rows is replaced
// by its mean, so a partial last block is the sum of its rows divided by
// blockSize, not by the number of rows it has. ks and vs are [T][width].
func nsaCompress(ks, vs [][]float64, blockSize int) (kCmp, vCmp [][]float64) {
	seqLen := len(ks)
	numBlock := (seqLen + blockSize - 1) / blockSize // math.ceil(T / block_size)
	mean := func(xs [][]float64) [][]float64 {
		out := make([][]float64, numBlock)
		for c := range numBlock {
			out[c] = make([]float64, len(xs[0]))
			for j := range blockSize {
				t := c*blockSize + j
				if t >= seqLen {
					break // a zero padding row adds nothing
				}
				for d, x := range xs[t] {
					out[c][d] += x
				}
			}
			for d := range out[c] {
				out[c][d] /= float64(blockSize)
			}
		}
		return out
	}
	return mean(ks), mean(vs)
}

// nsaCompressed is the reference's naive_nsa_compression(). It returns the
// ungated compressed-branch output [T][nHeads*headDim] and the selected block
// indices [T][nKV][S], in top-k order, with -1 where a picked block lies after
// the query's own block.
//
// qs is [T][nHeads*headDim], already multiplied by the scale; ks and vs are
// [T][nKV*headDim].
func nsaCompressed(qs, ks, vs [][]float64, s nsaSpec) (oCmp [][]float64, blockIdx [][][]int) {
	seqLen := len(qs)
	bs := s.blockSize
	g := s.nHeads / s.nKV
	kCmp, vCmp := nsaCompress(ks, vs, bs)
	numBlock := len(kCmp)               // C
	sel := min(s.blockCounts, numBlock) // S = min(block_counts, C)

	oCmp = make([][]float64, seqLen)
	blockIdx = make([][][]int, seqLen)
	attnCmp := make([][]float64, s.nHeads) // [head][C] for the current token
	for h := range attnCmp {
		attnCmp[h] = make([]float64, numBlock)
	}
	visible := make([]float64, 0, numBlock)
	attnSelect := make([]float64, numBlock)

	for t := range seqLen {
		oCmp[t] = make([]float64, s.nHeads*s.headDim)
		for h := range s.nHeads {
			kvHead := h / g
			qHead := qs[t][h*s.headDim : (h+1)*s.headDim]

			// attn_cmp = softmax over the blocks casual_mask leaves visible. The
			// visible blocks are a prefix 0..n-1 because casual_mask is monotone
			// in c. A row with no visible block (empty_mask) is all zeros.
			visible = visible[:0]
			for c := range numBlock {
				if nsaCausalMasked(t, c, bs) {
					break
				}
				visible = append(visible, dot(qHead, kCmp[c][kvHead*s.headDim:(kvHead+1)*s.headDim]))
			}
			clear(attnCmp[h])
			if len(visible) > 0 {
				softmaxInPlace(visible)
				copy(attnCmp[h], visible)
			}

			// o_cmp = sum_c attn_cmp[c] * v_cmp[c]
			out := oCmp[t][h*s.headDim : (h+1)*s.headDim]
			for c, w := range attnCmp[h] {
				if w == 0 {
					continue
				}
				vBlock := vCmp[c][kvHead*s.headDim : (kvHead+1)*s.headDim]
				for d := range out {
					out[d] += float64(w * vBlock[d])
				}
			}
		}

		// attn_select = attn_cmp.masked_fill(local_mask, 1.0), summed over the G
		// query heads of each kv head; topk(S) picks the blocks, and a picked
		// block after the query's own block (index > t // BS) becomes -1.
		//
		// torch.topk does not document which of two equal scores it returns
		// first, and the kernel sorts with a bitonic network instead.
		// selectTopK takes the lower index first. The order of two picked
		// blocks only reorders a sum; which blocks are picked can turn on a tie
		// only when more blocks tie than there are picks left (see
		// docs/anchors.md, C14).
		local := t / bs
		blockIdx[t] = make([][]int, s.nKV)
		for kvHead := range s.nKV {
			for c := range numBlock {
				var sum float64
				for j := range g {
					if c == local {
						sum += 1.0
					} else {
						sum += attnCmp[kvHead*g+j][c]
					}
				}
				attnSelect[c] = sum
			}
			_, idx := selectTopK(attnSelect, sel, 0)
			for i, c := range idx {
				if c > local {
					idx[i] = -1
				}
			}
			blockIdx[t][kvHead] = idx
		}
	}
	return oCmp, blockIdx
}

// nsaSelectedAndSliding is the reference's naive_nsa(): the ungated selected
// and sliding-window outputs, each [T][nHeads*headDim]. oSwa is nil when
// windowSize is 0. qs is already multiplied by the scale.
func nsaSelectedAndSliding(qs, ks, vs [][]float64, blockIdx [][][]int, s nsaSpec) (oSlc, oSwa [][]float64) {
	seqLen := len(qs)
	bs := s.blockSize
	g := s.nHeads / s.nKV
	oSlc = make([][]float64, seqLen)
	if s.windowSize > 0 {
		oSwa = make([][]float64, seqLen)
	}
	var scores []float64
	var tokens []int

	// attend writes softmax(scores) . v[tokens] for one head.
	attend := func(out []float64, kvHead int) {
		softmaxInPlace(scores)
		for n, tok := range tokens {
			vHead := vs[tok][kvHead*s.headDim : (kvHead+1)*s.headDim]
			w := scores[n]
			for d := range out {
				out[d] += float64(w * vHead[d])
			}
		}
	}

	for t := range seqLen {
		oSlc[t] = make([]float64, s.nHeads*s.headDim)
		if oSwa != nil {
			oSwa[t] = make([]float64, s.nHeads*s.headDim)
		}
		for h := range s.nHeads {
			kvHead := h / g
			qHead := qs[t][h*s.headDim : (h+1)*s.headDim]

			// Selected branch: token indices block*BS + 0..BS-1 for each picked
			// block in top-k order; an index is masked when it is negative (the
			// block was -1) or after the query. The query's own block is always
			// picked or tied with a picked complete block, so at least one index
			// survives. The reference's third mask term, c >= block_counts, is
			// never true for an integer block_counts because S <= block_counts.
			scores, tokens = scores[:0], tokens[:0]
			for _, block := range blockIdx[t][kvHead] {
				for j := range bs {
					tok := block*bs + j
					if tok < 0 || tok > t {
						continue
					}
					tokens = append(tokens, tok)
					scores = append(scores, dot(qHead, ks[tok][kvHead*s.headDim:(kvHead+1)*s.headDim]))
				}
			}
			attend(oSlc[t][h*s.headDim:(h+1)*s.headDim], kvHead)

			// Sliding branch: keys max(0, t-window_size+1) .. t.
			if oSwa != nil {
				scores, tokens = scores[:0], tokens[:0]
				for tok := max(0, t-s.windowSize+1); tok <= t; tok++ {
					tokens = append(tokens, tok)
					scores = append(scores, dot(qHead, ks[tok][kvHead*s.headDim:(kvHead+1)*s.headDim]))
				}
				attend(oSwa[t][h*s.headDim:(h+1)*s.headDim], kvHead)
			}
		}
	}
	return oSlc, oSwa
}

// nsaAttend is the reference's naive_nsa_with_compression(): the three branches,
// each times its gate, summed as (selected + sliding) + compressed.
//
// qs is [T][nHeads*headDim] and ks, vs are [T][nKV*headDim], q and k already
// rotated; gates is [T][nHeads*3], already through the sigmoid, indexed
// head*3 + {nsaGateCmp, nsaGateSlc, nsaGateSwa}. The result is
// [T][nHeads*headDim], the input of o_proj.
//
// The reference's scale is head_dim ** -0.5; the caller passes the shared
// 1/sqrt(head_dim), which is the same number for a head_dim that is a power of
// four and may differ in the last bit otherwise.
func nsaAttend(qs, ks, vs, gates [][]float64, s nsaSpec) [][]float64 {
	seqLen := len(qs)
	// The reference scales the query (q * scale), not the score.
	scaled := make([][]float64, seqLen)
	for t := range seqLen {
		scaled[t] = make([]float64, len(qs[t]))
		for i, q := range qs[t] {
			scaled[t][i] = q * s.scale
		}
	}

	oCmp, blockIdx := nsaCompressed(scaled, ks, vs, s)
	oSlc, oSwa := nsaSelectedAndSliding(scaled, ks, vs, blockIdx, s)

	out := make([][]float64, seqLen)
	for t := range seqLen {
		out[t] = make([]float64, s.nHeads*s.headDim)
		for h := range s.nHeads {
			gCmp := gates[t][h*3+nsaGateCmp]
			gSlc := gates[t][h*3+nsaGateSlc]
			gSwa := gates[t][h*3+nsaGateSwa]
			for d := range s.headDim {
				i := h*s.headDim + d
				o := float64(oSlc[t][i] * gSlc)
				if oSwa != nil {
					o += float64(oSwa[t][i] * gSwa)
				}
				out[t][i] = o + float64(oCmp[t][i]*gCmp)
			}
		}
	}
	return out
}
