// Hashed n-gram ids for qwen4_moe's per-layer embedding (Qwen4MoeTextNGramEmbedding).
//
// Every token position gets one row id per hash head. The ids come from integer
// arithmetic alone, so they are reproduced exactly: 64-bit wrap-around products,
// xor, and a non-negative remainder, as torch computes them on int64 tensors.

package forward

// The SplitMix64 constants of the reference's _splitmix64, and the prime it
// spaces the per-layer seeds by.
const (
	qwen4SplitMixGamma = 0x9E3779B97F4A7C15
	qwen4SplitMixM1    = 0xBF58476D1CE4E5B9
	qwen4SplitMixM2    = 0x94D049BB133111EB
	qwen4SeedPrime     = 10007
)

// qwen4SplitMix64 is one SplitMix64 step. uint64 arithmetic wraps modulo 2^64,
// which is the reference's "& _MASK64" after each operation.
func qwen4SplitMix64(v uint64) uint64 {
	v += qwen4SplitMixGamma
	v = (v ^ (v >> 30)) * qwen4SplitMixM1
	v = (v ^ (v >> 27)) * qwen4SplitMixM2
	return v ^ (v >> 31)
}

// qwen4LayerMultipliers returns the ngramSize odd hash multipliers of PLE layer
// pleLayerIndex (_build_layer_multipliers). Each is below (2^63-1)/vocabSize, so
// a token id times a multiplier does not overflow int64.
func qwen4LayerMultipliers(vocabSize, ngramSize, pleLayerIndex int, seed int64) []int64 {
	const maxLong = uint64(1)<<63 - 1
	multiplierMax := maxLong / uint64(max(vocabSize, 1))
	halfBound := max(uint64(1), multiplierMax/2)
	baseSeed := uint64(seed) + qwen4SeedPrime*uint64(pleLayerIndex)
	mults := make([]int64, ngramSize)
	for i := range mults {
		value := baseSeed + qwen4SplitMixGamma*uint64(i+1)
		mults[i] = int64(2*(qwen4SplitMix64(value)%halfBound) + 1)
	}
	return mults
}

// qwen4IsPrime is trial division by odd numbers up to the square root.
func qwen4IsPrime(v int) bool {
	if v < 2 {
		return false
	}
	if v%2 == 0 {
		return v == 2
	}
	for d := 3; d*d <= v; d += 2 {
		if v%d == 0 {
			return false
		}
	}
	return true
}

// qwen4NthPrimeAfter returns the count-th prime strictly greater than start.
func qwen4NthPrimeAfter(start, count int) int {
	p := start
	for range count {
		p++
		for !qwen4IsPrime(p) {
			p++
		}
	}
	return p
}

// qwen4HeadVocab returns the vocabulary size and row offset of every hash head
// of PLE layer pleLayerIndex, and the padded row count of its embedding table.
// Head h of the layer is global head pleLayerIndex*ngramHeads+h, and global head
// g has the (g+1)-th prime at or above vocabBase rows, so no two heads of the
// model share a modulus. Offsets are the running sum of the layer's own sizes.
func qwen4HeadVocab(vocabBase, ngramHeads, pleLayerIndex, divisor int) (sizes, offsets []int64, paddedRows int) {
	sizes = make([]int64, ngramHeads)
	offsets = make([]int64, ngramHeads)
	total := 0
	for h := range ngramHeads {
		size := qwen4NthPrimeAfter(vocabBase-1, pleLayerIndex*ngramHeads+h+1)
		sizes[h] = int64(size)
		offsets[h] = int64(total)
		total += size
	}
	paddedRows = (total + divisor - 1) / divisor * divisor
	return sizes, offsets, paddedRows
}

// qwen4NGramHash holds one PLE layer's hash parameters.
type qwen4NGramHash struct {
	ngramSize     int
	headsPerNGram int
	eos           int64
	multipliers   []int64 // [ngramSize]
	vocabSizes    []int64 // [(ngramSize-1)*headsPerNGram]
	offsets       []int64 // [(ngramSize-1)*headsPerNGram]
}

// qwen4ShiftedToken is _shift_right_ignore_eos at one position p of history:
// the token shift places back, or eos when that would reach across the most
// recent eos before p (or before the start). A segment starts just after an eos,
// and the eos itself still belongs to the segment it ends.
func qwen4ShiftedToken(history []int64, p, shift int, eos int64) int64 {
	if shift == 0 {
		return history[p]
	}
	segmentStart := 0
	for i := p - 1; i >= 0; i-- {
		if history[i] == eos {
			segmentStart = i + 1
			break
		}
	}
	if p-segmentStart >= shift && p-shift >= 0 {
		return history[p-shift]
	}
	return eos
}

// ids returns, for every position of inputIDs, the embedding row of each hash
// head ([seqLen][ngramHeads]).
//
// The history is ngramSize-1 eos tokens followed by inputIDs. For an n-gram of
// order n (2..ngramSize) the tokens 0..n-1 places back are each multiplied by
// their multiplier and xor-ed together; each of the order's headsPerNGram heads
// reduces that hash modulo its own prime vocabulary and adds its row offset.
// Only tokens at or before a position enter its ids.
func (g *qwen4NGramHash) ids(inputIDs []int) [][]int64 {
	ctx := g.ngramSize - 1
	history := make([]int64, ctx+len(inputIDs))
	for i := range ctx {
		history[i] = g.eos
	}
	for i, id := range inputIDs {
		history[ctx+i] = int64(id)
	}

	out := make([][]int64, len(inputIDs))
	for pos := range inputIDs {
		p := ctx + pos
		row := make([]int64, 0, ctx*g.headsPerNGram)
		for n := 2; n <= g.ngramSize; n++ {
			mixed := qwen4ShiftedToken(history, p, 0, g.eos) * g.multipliers[0]
			for j := 1; j < n; j++ {
				mixed ^= qwen4ShiftedToken(history, p, j, g.eos) * g.multipliers[j]
			}
			first := (n - 2) * g.headsPerNGram
			for h := first; h < first+g.headsPerNGram; h++ {
				// torch.remainder takes the divisor's sign, so the id is never negative.
				r := mixed % g.vocabSizes[h]
				if r < 0 {
					r += g.vocabSizes[h]
				}
				row = append(row, r+g.offsets[h])
			}
		}
		out[pos] = row
	}
	return out
}
