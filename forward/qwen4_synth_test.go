package forward

import (
	"encoding/binary"
	"math"
	"math/big"
	"math/rand/v2"
	"slices"
	"testing"

	"github.com/townsendmerino/refforward/config"
	"github.com/townsendmerino/refforward/safetensors"
)

// Synthetic tests for the qwen4_moe mechanisms, on inputs small enough to work
// out by hand or against a second, independent formulation.

// f64View stores vals as an F64 [rows, cols] tensor, so test weights are exact.
func f64View(vals []float64, rows, cols int) safetensors.View {
	buf := make([]byte, 8*len(vals))
	for i, v := range vals {
		binary.LittleEndian.PutUint64(buf[8*i:], math.Float64bits(v))
	}
	return safetensors.View{Name: "w", DType: "F64", Shape: []int{rows, cols}, Raw: buf}
}

func f64Matrix(vals []float64, rows, cols int) weightMatrix {
	return contigMatrix(f64View(vals, rows, cols))
}

func randVals(rng *rand.Rand, n int, scale float64) []float64 {
	out := make([]float64, n)
	for i := range out {
		out[i] = rng.NormFloat64() * scale
	}
	return out
}

func wantClose(t *testing.T, label string, got, want []float64, tol float64) {
	t.Helper()
	if len(got) != len(want) {
		t.Fatalf("%s: len %d, want %d", label, len(got), len(want))
	}
	for i := range got {
		if math.Abs(got[i]-want[i]) > tol {
			t.Errorf("%s[%d] = %.17g, want %.17g", label, i, got[i], want[i])
		}
	}
}

func refSigmoid(x float64) float64 { return 1 / (1 + math.Exp(-x)) }
func refSiLU(x float64) float64    { return x * refSigmoid(x) }

// TestQwen4SplitMix64 checks the hash step against SplitMix64's published first
// two outputs for seed 0 (the generator adds its increment before mixing, as
// the reference's _splitmix64 does).
func TestQwen4SplitMix64(t *testing.T) {
	t.Parallel()
	if got := qwen4SplitMix64(0); got != 0xE220A8397B1DCDAF {
		t.Errorf("qwen4SplitMix64(0) = %#x, want 0xe220a8397b1dcdaf", got)
	}
	if got := qwen4SplitMix64(qwen4SplitMixGamma); got != 0x6E789E6AA1B965F4 {
		t.Errorf("qwen4SplitMix64(gamma) = %#x, want 0x6e789e6aa1b965f4", got)
	}
}

// TestQwen4LayerMultipliers checks the uint64 wrap-around arithmetic against
// the reference's formulas evaluated with unbounded integers and an explicit
// "& (2^64 - 1)" after each step, as Python evaluates them: negative and large
// seeds included.
func TestQwen4LayerMultipliers(t *testing.T) {
	t.Parallel()
	mask := new(big.Int).Sub(new(big.Int).Lsh(big.NewInt(1), 64), big.NewInt(1))
	gamma := new(big.Int).SetUint64(qwen4SplitMixGamma)
	m1 := new(big.Int).SetUint64(qwen4SplitMixM1)
	m2 := new(big.Int).SetUint64(qwen4SplitMixM2)
	splitmix := func(v *big.Int) *big.Int {
		v = new(big.Int).And(new(big.Int).Add(v, gamma), mask)
		v = new(big.Int).And(new(big.Int).Mul(new(big.Int).Xor(v, new(big.Int).Rsh(v, 30)), m1), mask)
		v = new(big.Int).And(new(big.Int).Mul(new(big.Int).Xor(v, new(big.Int).Rsh(v, 27)), m2), mask)
		return new(big.Int).And(new(big.Int).Xor(v, new(big.Int).Rsh(v, 31)), mask)
	}
	reference := func(vocab, ngramSize, layer int, seed int64) []int64 {
		maxLong := new(big.Int).Sub(new(big.Int).Lsh(big.NewInt(1), 63), big.NewInt(1))
		halfBound := new(big.Int).Div(new(big.Int).Div(maxLong, big.NewInt(int64(max(vocab, 1)))), big.NewInt(2))
		if halfBound.Sign() == 0 {
			halfBound = big.NewInt(1)
		}
		baseSeed := new(big.Int).Add(big.NewInt(seed), big.NewInt(int64(10007*layer)))
		out := make([]int64, ngramSize)
		for i := range out {
			value := new(big.Int).And(new(big.Int).Add(baseSeed, new(big.Int).Mul(gamma, big.NewInt(int64(i+1)))), mask)
			r := new(big.Int).Mod(splitmix(value), halfBound)
			out[i] = new(big.Int).Add(new(big.Int).Mul(r, big.NewInt(2)), big.NewInt(1)).Int64()
		}
		return out
	}
	for _, seed := range []int64{1234, 0, 7, -5, -1, 1 << 62, math.MaxInt64, math.MinInt64} {
		for _, vocab := range []int{1, 2, 256, 1000, 248320} {
			for _, layer := range []int{0, 1, 7} {
				got := qwen4LayerMultipliers(vocab, 4, layer, seed)
				want := reference(vocab, 4, layer, seed)
				if !slices.Equal(got, want) {
					t.Errorf("seed=%d vocab=%d layer=%d: %v, want %v", seed, vocab, layer, got, want)
				}
				for _, m := range got {
					// Odd, positive, and small enough that (vocab-1)*m stays inside int64.
					if m <= 0 || m%2 != 1 || m > math.MaxInt64/int64(vocab) {
						t.Errorf("seed=%d vocab=%d layer=%d: multiplier %d out of range", seed, vocab, layer, m)
					}
				}
			}
		}
	}
}

// TestQwen4HeadVocab checks the prime head vocabularies by hand: head g of the
// model takes the (g+1)-th prime at or above the base, a PLE layer's heads
// continue where the previous layer's stopped, and the row count is the layer's
// own total rounded up to the divisor.
func TestQwen4HeadVocab(t *testing.T) {
	t.Parallel()
	cases := []struct {
		base, heads, layer, divisor int
		sizes, offsets              []int64
		rows                        int
	}{
		{64, 4, 0, 16, []int64{67, 71, 73, 79}, []int64{0, 67, 138, 211}, 304},  // 290 -> 304
		{64, 4, 1, 16, []int64{83, 89, 97, 101}, []int64{0, 83, 172, 269}, 384}, // 370 -> 384
		{1, 4, 0, 1, []int64{2, 3, 5, 7}, []int64{0, 2, 5, 10}, 17},             // primes from 1 up
		{5, 3, 0, 128, []int64{5, 7, 11}, []int64{0, 5, 12}, 128},               // the base itself when prime
		{90, 2, 2, 10, []int64{109, 113}, []int64{0, 109}, 230},                 // 97 101 | 103 107 | 109 113
		{7919, 1, 0, 7919, []int64{7919}, []int64{0}, 7919},                     // already a multiple
	}
	for _, tc := range cases {
		sizes, offsets, rows := qwen4HeadVocab(tc.base, tc.heads, tc.layer, tc.divisor)
		if !slices.Equal(sizes, tc.sizes) || !slices.Equal(offsets, tc.offsets) || rows != tc.rows {
			t.Errorf("base=%d heads=%d layer=%d divisor=%d: sizes=%v offsets=%v rows=%d, want %v %v %d",
				tc.base, tc.heads, tc.layer, tc.divisor, sizes, offsets, rows, tc.sizes, tc.offsets, tc.rows)
		}
	}
}

// TestQwen4NGramIDs works the n-gram ids of a four-token prompt by hand, with
// multipliers 1, 16, 256 so each hash is readable: token + 16*previous +
// 256*the one before, combined by xor, with eos (0) standing in for a token
// that lies across the most recent eos.
func TestQwen4NGramIDs(t *testing.T) {
	t.Parallel()
	g := qwen4NGramHash{
		ngramSize: 3, headsPerNGram: 1, eos: 0,
		multipliers: []int64{1, 16, 256},
		vocabSizes:  []int64{1000, 100000},
		offsets:     []int64{0, 1000},
	}
	// history = [0 0 | 5 6 0 7]
	//   5: nothing before it in its segment          bigram 5              trigram 5
	//   6: one token back is 5, two back is across   bigram 6^80 = 86      trigram 86
	//   0: the eos still sees its own segment        bigram 0^96 = 96      trigram 96^1280 = 1376
	//   7: first token after the eos                 bigram 7              trigram 7
	want := [][]int64{{5, 1005}, {86, 1086}, {96, 2376}, {7, 1007}}
	got := g.ids([]int{5, 6, 0, 7})
	for pos := range want {
		if !slices.Equal(got[pos], want[pos]) {
			t.Errorf("pos %d: ids %v, want %v", pos, got[pos], want[pos])
		}
	}

	// A prefix gives the same ids as the full prompt: the hash looks back only.
	if prefix := g.ids([]int{5, 6}); !slices.Equal(prefix[0], want[0]) || !slices.Equal(prefix[1], want[1]) {
		t.Errorf("prefix ids %v differ from the full prompt's", prefix)
	}

	// Two heads per order share the hash and differ in modulus and offset.
	two := qwen4NGramHash{ngramSize: 2, headsPerNGram: 2, eos: 9, multipliers: []int64{1, 16}, vocabSizes: []int64{7, 11}, offsets: []int64{0, 7}}
	// history = [9 | 3 4]: 3 has no predecessor in its segment -> 3 ^ 16*9 = 147; 4 -> 4 ^ 48 = 52.
	if got := two.ids([]int{3, 4}); !slices.Equal(got[0], []int64{147 % 7, 147%11 + 7}) || !slices.Equal(got[1], []int64{52 % 7, 52%11 + 7}) {
		t.Errorf("two heads: %v", got)
	}

	// A negative hash still gives a row in [0, size): torch.remainder, not C's %.
	neg := qwen4NGramHash{ngramSize: 2, headsPerNGram: 1, eos: 0, multipliers: []int64{-3, 0}, vocabSizes: []int64{7}, offsets: []int64{10}}
	if got := neg.ids([]int{5}); got[0][0] != 10+6 { // -15 mod 7 = 6
		t.Errorf("negative hash: id %d, want 16", got[0][0])
	}

	// Products wrap around int64, as torch's do: 3 * (2^62+1) = 2^63 + 2^62 + 3 -> -2^62 + 3.
	wrap := qwen4NGramHash{ngramSize: 2, headsPerNGram: 1, eos: 0, multipliers: []int64{1<<62 + 1, 0}, vocabSizes: []int64{1 << 40}, offsets: []int64{0}}
	if got := wrap.ids([]int{3}); got[0][0] != 3 { // (-2^62 + 3) mod 2^40 = 3
		t.Errorf("wrapped product: id %d, want 3", got[0][0])
	}
}

// TestQwen4ShiftedToken checks _shift_right_ignore_eos position by position.
func TestQwen4ShiftedToken(t *testing.T) {
	t.Parallel()
	const eos = 9
	history := []int64{9, 9, 1, 2, 9, 9, 3, 4, 5}
	want := map[int][]int64{
		0: {9, 9, 1, 2, 9, 9, 3, 4, 5},
		1: {9, 9, 9, 1, 2, 9, 9, 3, 4}, // each eos is the last token of its segment
		2: {9, 9, 9, 9, 1, 9, 9, 9, 3},
		3: {9, 9, 9, 9, 9, 9, 9, 9, 9},
	}
	for shift, row := range want {
		for p := range history {
			if got := qwen4ShiftedToken(history, p, shift, eos); got != row[p] {
				t.Errorf("shift %d, position %d: %d, want %d", shift, p, got, row[p])
			}
		}
	}
}

// TestQwen4HyperConnection works a two-stream, two-wide hyper-connection by
// hand. Streams [3 4] and [0 5] both have mean square 12.5.
func TestQwen4HyperConnection(t *testing.T) {
	t.Parallel()
	const hcCount, hidden, lowRank = 2, 2, 1
	x := []float64{3, 4, 0, 5}
	r := math.Sqrt(12.5)
	n := []float64{3 / r, 4 / r, 0, 5 / r}

	// Zero mixer weights: the gate is sigmoid(0) = 1/2 everywhere, so the input is
	// a quarter of the sum of the normalized streams, and every stream is written
	// with weight 2*sigmoid(0) = 1.
	zero := qwen4HyperConnection{
		norm: make([]float64, 4), down: f64Matrix(make([]float64, 4), 1, 4), up: f64Matrix(make([]float64, 4), 4, 1),
		inject: f64Matrix(make([]float64, 8), 2, 4), hasInject: true,
	}
	mixed, inject := zero.eval(x, hcCount, hidden, lowRank, 0)
	wantClose(t, "zero-weight mixed", mixed, []float64{0.75 / r, 2.25 / r}, 1e-15)
	wantClose(t, "zero-weight inject", inject, []float64{1, 1}, 0)

	// General weights, written out stream by stream.
	normW := []float64{0.5, -0.25, 1, 0}
	down := []float64{1, -2, 0.5, 3}
	up := []float64{2, -1, 0.5, -3}
	injectW := []float64{1, 0, -1, 2, 0, 3, 0, -2}
	hc := qwen4HyperConnection{
		norm: normW, down: f64Matrix(down, 1, 4), up: f64Matrix(up, 4, 1),
		inject: f64Matrix(injectW, 2, 4), hasInject: true,
	}
	for i := range n {
		n[i] *= 1 + normW[i]
	}
	low := refSiLU((down[0]*n[0] + down[1]*n[1] + down[2]*n[2] + down[3]*n[3]) / hcCount)
	wantMixed := []float64{
		(refSigmoid(up[0]*low)*n[0] + refSigmoid(up[2]*low)*n[2]) / hcCount,
		(refSigmoid(up[1]*low)*n[1] + refSigmoid(up[3]*low)*n[3]) / hcCount,
	}
	wantInject := []float64{
		2 * refSigmoid((injectW[0]*n[0]+injectW[1]*n[1]+injectW[2]*n[2]+injectW[3]*n[3])/hcCount),
		2 * refSigmoid((injectW[4]*n[0]+injectW[5]*n[1]+injectW[6]*n[2]+injectW[7]*n[3])/hcCount),
	}
	mixed, inject = hc.eval(x, hcCount, hidden, lowRank, 0)
	wantClose(t, "mixed", mixed, wantMixed, 1e-14)
	wantClose(t, "inject", inject, wantInject, 1e-14)

	// The final mixer has no write-back weights.
	hc.hasInject = false
	if _, inject := hc.eval(x, hcCount, hidden, lowRank, 0); inject != nil {
		t.Errorf("mixer returned write-back weights %v", inject)
	}

	// Writing a sublayer output back: stream s gains inject[s] * output, and the
	// residual is the un-normalized stream.
	streams := [][]float64{{3, 4, 0, 5}}
	injectStreams(streams, [][]float64{{10, -20}}, [][]float64{{0.5, 2}}, hcCount, hidden)
	wantClose(t, "streams", streams[0], []float64{8, -6, 20, -35}, 0)
}

// TestGroupRMSNormAddOne checks that each group is normalized by its own RMS and
// scaled by one plus its own slice of the weight.
func TestGroupRMSNormAddOne(t *testing.T) {
	t.Parallel()
	// [3 4] and [6 8] point the same way: both normalize to [3 4]/sqrt(12.5).
	r := math.Sqrt(12.5)
	got := groupRMSNormAddOne([]float64{3, 4, 6, 8}, []float64{0, 1, 0, 0}, 2, 0)
	wantClose(t, "groups", got, []float64{3 / r, 8 / r, 3 / r, 4 / r}, 1e-15)
	// eps sits under the root, so an all-zero group stays zero.
	wantClose(t, "zero group", groupRMSNormAddOne([]float64{0, 0}, []float64{5, 5}, 2, 1e-6), []float64{0, 0}, 0)
}

// TestCausalDilatedConv checks the dilated causal convolution by hand and
// against the undilated one.
func TestCausalDilatedConv(t *testing.T) {
	t.Parallel()
	// One channel, kernel 2, dilation 3: out[t] = w0*x[t-3] + w1*x[t].
	u := [][]float64{{1}, {2}, {3}, {4}, {5}}
	got := causalDilatedDepthwiseConv1d(u, []float64{10, 1}, 1, 2, 3)
	for t0, want := range []float64{1, 2, 3, 14, 25} {
		if got[t0][0] != want {
			t.Errorf("dilation 3, t=%d: %g, want %g", t0, got[t0][0], want)
		}
	}
	// Two channels with their own taps; kernel 3, dilation 2: taps at t-4, t-2, t.
	u2 := [][]float64{{1, -1}, {2, -2}, {3, -3}, {4, -4}, {5, -5}}
	got = causalDilatedDepthwiseConv1d(u2, []float64{100, 10, 1, 0, 0, 2}, 2, 3, 2)
	for t0, want := range [][]float64{{1, -2}, {2, -4}, {13, -6}, {24, -8}, {135, -10}} {
		if !slices.Equal(got[t0], want) {
			t.Errorf("dilation 2, t=%d: %v, want %v", t0, got[t0], want)
		}
	}
	// Dilation 1 is the convolution the DeltaNet layers use.
	rng := rand.New(rand.NewPCG(14, 1))
	const channels, kernel = 3, 4
	x := make([][]float64, 9)
	for i := range x {
		x[i] = randVals(rng, channels, 1)
	}
	w := randVals(rng, channels*kernel, 1)
	a := causalDilatedDepthwiseConv1d(x, w, channels, kernel, 1)
	b := causalDepthwiseConv1d(x, w, nil, channels, kernel)
	for i := range a {
		if !slices.Equal(a[i], b[i]) {
			t.Errorf("dilation 1, t=%d: %v, want %v", i, a[i], b[i])
		}
	}
}

// TestQwen4PLE works one PLE layer by hand: two streams of width two, one hash
// head whose id is the token itself, and a kernel-1 convolution.
func TestQwen4PLE(t *testing.T) {
	t.Parallel()
	const hcCount, hidden = 2, 2
	p := &qwen4PLE{
		// Multipliers [1, 0] and a 5-row vocabulary: the bigram id is token % 5.
		hash:      qwen4NGramHash{ngramSize: 2, headsPerNGram: 1, eos: 0, multipliers: []int64{1, 0}, vocabSizes: []int64{5}, offsets: []int64{0}},
		table:     f64View([]float64{0, 0, 3, 4, 0, 0, 0, 0, 0, 0}, 5, 2), // row 1 = [3 4]
		tableRows: 5, headDim: 2, embedDim: 2,
		// Stream 0's key is the embedding e, stream 1's is e rotated a quarter turn.
		keyProj:    f64Matrix([]float64{1, 0, 0, 1, 0, 1, -1, 0}, 4, 2),
		valueProj:  f64Matrix([]float64{1, 0, 0, 1}, 2, 2),
		normKey:    make([]float64, 4),
		normQuery:  make([]float64, 4),
		normConv:   make([]float64, 4),
		convWeight: []float64{1, 0, -1, 2},
		kernel:     1, dilation: 2,
	}
	r := math.Sqrt(12.5)
	// Token 1 embeds to e = [3 4]; keys [3 4] and [4 -3], each of RMS r; value [3 4].
	//
	// Position 0, streams [3 4 | 3 4]: stream 0 is parallel to its key, so
	// a = 25/12.5/sqrt(2) = sqrt(2) and its gate is sigmoid(2^(1/4)); stream 1 is
	// orthogonal to its key, a = 0, sign(0) = 0, gate sigmoid(0) = 1/2.
	// Position 1, streams [-3 -4 | 4 -3]: a = -sqrt(2) and +sqrt(2).
	gPos := refSigmoid(math.Pow(2, 0.25))
	gNeg := refSigmoid(-math.Pow(2, 0.25))
	// Each gated stream is a multiple of [3 4], so it normalizes back to [3 4]/r;
	// the kernel-1 convolution scales channel c by convWeight[c].
	conv := []float64{refSiLU(3 / r), 0, refSiLU(-3 / r), refSiLU(8 / r)}
	want := [][]float64{
		{gPos*3 + conv[0], gPos*4 + conv[1], 0.5*3 + conv[2], 0.5*4 + conv[3]},
		{gNeg*3 + conv[0], gNeg*4 + conv[1], gPos*3 + conv[2], gPos*4 + conv[3]},
	}
	got, err := p.eval([][]float64{{3, 4, 3, 4}, {-3, -4, 4, -3}}, []int{1, 1}, hcCount, hidden, 0)
	if err != nil {
		t.Fatal(err)
	}
	for pos := range want {
		wantClose(t, "PLE output", got[pos], want[pos], 1e-14)
	}

	// An id outside the table is an error, not a read of some other row.
	p.hash.offsets = []int64{4}
	if _, err := p.eval([][]float64{{3, 4, 3, 4}}, []int{1}, hcCount, hidden, 0); err == nil {
		t.Error("n-gram id 5 in a 5-row table: no error")
	}
}

// TestQwen4SelectKeys checks the indexer's selection on cases worked by hand.
func TestQwen4SelectKeys(t *testing.T) {
	t.Parallel()
	seq := func(lo, hi int) []int { // lo..hi inclusive
		var out []int
		for i := lo; i <= hi; i++ {
			out = append(out, i)
		}
		return out
	}
	cases := []struct {
		name              string
		scores            []float64
		pos, budget, size int
		want              []int
	}{
		{"fewer tokens than a block: the tail alone", []float64{0.3, 0.9, 0.1, 0.5}, 2, 8, 4, seq(0, 2)},
		{"one complete block, empty tail", []float64{0.3, 0.9, 0.1, 0.5}, 3, 8, 4, seq(0, 3)},
		{"one complete block and a tail", []float64{0.3, 0.9, 0.1, 0.5}, 5, 8, 4, seq(0, 5)},
		{"two blocks fit the budget", []float64{0.3, 0.9, 0.1, 0.5}, 7, 8, 4, seq(0, 7)},
		{"three blocks, two places: the best two and the tail", []float64{0.3, 0.9, 0.1, 0.5}, 13, 8, 4, append(seq(0, 7), 12, 13)},
		{"later blocks win", []float64{0.1, 0.9, 0.5, 7}, 13, 8, 4, append(seq(4, 11), 12, 13)},
		// 12 tokens seen: the tail is empty and the query's own block (2) loses, so it does not read itself.
		{"own block not selected", []float64{0.9, 0.5, 0.1}, 11, 8, 4, seq(0, 7)},
		{"own block selected", []float64{0.1, 0.5, 0.9}, 11, 8, 4, seq(4, 11)},
		// An unfinished block's score is never a candidate, however high.
		{"unfinished block ignored", []float64{0.1, 0.2, 0.3, 100}, 14, 4, 4, append(seq(8, 11), 12, 13, 14)},
		{"equal scores go to the lower block", []float64{0, 0, 0, 0}, 13, 8, 4, append(seq(0, 7), 12, 13)},
		{"blocks of one token have no tail", []float64{5, 1, 4, 2, 3, 9}, 4, 2, 1, []int{0, 2}},
		{"blocks of two", []float64{1, 3, 2, 0}, 6, 4, 2, []int{2, 3, 4, 5, 6}},
	}
	for _, tc := range cases {
		if got := qwen4SelectKeys(tc.scores, tc.pos, tc.budget, tc.size); !slices.Equal(got, tc.want) {
			t.Errorf("%s: %v, want %v", tc.name, got, tc.want)
		}
	}
}

// refSelectCompressionIndices follows select_compression_indices step by step
// for one query without padding: mask the blocks that are not complete, take
// the top budget/groupSize (lower index first among equals, the reference's
// deterministic rule), turn -inf picks into -1, expand blocks to token ranks,
// pad to the budget with -1, append the tail ranks masked where they reach the
// query's count, and keep the ranks build_selection_mask accepts.
func refSelectCompressionIndices(scores []float64, pos, budget, groupSize, kvLength int) []int {
	queryCount := pos + 1
	complete := queryCount / groupSize
	masked := slices.Clone(scores)
	for g := range masked {
		if g >= complete {
			masked[g] = math.Inf(-1)
		}
	}
	k := min(budget/groupSize, len(masked))
	order := make([]int, len(masked))
	for i := range order {
		order[i] = i
	}
	slices.SortStableFunc(order, func(a, b int) int {
		switch {
		case masked[a] > masked[b]:
			return -1
		case masked[a] < masked[b]:
			return 1
		}
		return 0
	})
	var indices []int
	for _, g := range order[:k] {
		if math.IsInf(masked[g], -1) {
			g = -1
		}
		for off := range groupSize {
			indices = append(indices, max(g*groupSize+off, -1))
		}
	}
	for len(indices) < budget {
		indices = append(indices, -1)
	}
	for off := range groupSize - 1 {
		rank := complete*groupSize + off
		if rank >= queryCount {
			rank = -1
		}
		indices = append(indices, rank)
	}
	var sel []int
	for _, idx := range indices {
		if idx >= 0 && idx < kvLength {
			sel = append(sel, idx)
		}
	}
	slices.Sort(sel)
	return slices.Compact(sel)
}

// TestQwen4SelectKeysAgainstReferenceSteps compares qwen4SelectKeys with the
// step-by-step transcription above over random scores (with repeated values, so
// ties occur), every query position, and several block sizes and budgets, and
// checks the properties the selection must have.
func TestQwen4SelectKeysAgainstReferenceSteps(t *testing.T) {
	t.Parallel()
	rng := rand.New(rand.NewPCG(14, 2))
	for _, groupSize := range []int{1, 2, 3, 4, 8} {
		for _, groups := range []int{1, 2, 5} {
			budget := groups * groupSize
			for _, seqLen := range []int{1, groupSize, groupSize + 1, 3*groupSize - 1, 7 * groupSize, 7*groupSize + 2} {
				nGroups := (seqLen + groupSize - 1) / groupSize
				for range 20 {
					scores := make([]float64, nGroups)
					for g := range scores {
						scores[g] = float64(rng.IntN(4)) // relu output: zeros and repeats
					}
					for pos := range seqLen {
						got := qwen4SelectKeys(scores, pos, budget, groupSize)
						want := refSelectCompressionIndices(scores, pos, budget, groupSize, seqLen)
						if !slices.Equal(got, want) {
							t.Fatalf("groupSize=%d budget=%d seqLen=%d pos=%d scores=%v: %v, want %v", groupSize, budget, seqLen, pos, scores, got, want)
						}
						if len(got) == 0 || got[len(got)-1] > pos || len(got) > budget+groupSize-1 {
							t.Fatalf("groupSize=%d budget=%d pos=%d: selection %v is empty, reads the future, or exceeds budget+tail", groupSize, budget, pos, got)
						}
						// A budget that covers every complete block leaves plain causal attention.
						if (pos+1)/groupSize <= groups && len(got) != pos+1 {
							t.Fatalf("groupSize=%d budget=%d pos=%d: %v, want all of 0..%d", groupSize, budget, pos, got, pos)
						}
					}
				}
			}
		}
	}
}

// TestQwen4GroupScores works the indexer's block scores by hand: one index
// head of width two, an identity projection (the query is the first half of the
// hidden state, the key the second), blocks of two tokens, and every position 0
// so that RoPE is the identity.
func TestQwen4GroupScores(t *testing.T) {
	t.Parallel()
	idx := &qwen4Indexer{
		qkProj: f64Matrix([]float64{1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1}, 4, 4),
		qNorm:  []float64{0, 0}, kNorm: []float64{0, 0},
		nHeads: 1, headDim: 2, budget: 2, groupSize: 2,
	}
	h := [][]float64{
		{1, 1, 1, 0},  // query [1 1]  -> [1 1] (RMS 1);        key [1 0]
		{-1, 0, 3, 0}, // query [-1 0] -> [-sqrt2 0];           key [3 0]
		{0, 2, 0, 4},  // query [0 2]  -> [0 sqrt2];            key [0 4]
	}
	// Block 0 key: mean([1 0], [3 0]) = [2 0] -> [sqrt2 0].
	// Block 1 key: one token of two, averaged with a zero: [0 2] -> [0 sqrt2].
	// score = relu(q . k) / sqrt(2)
	want := [][]float64{
		{1, 1},              // sqrt2/sqrt2, sqrt2/sqrt2
		{0, 0},              // -2 -> 0, 0
		{0, 2 / math.Sqrt2}, // 0, 2/sqrt2
	}
	positions := [][3]int{{0, 0, 0}, {0, 0, 0}, {0, 0, 0}}
	got := qwen4GroupScores(idx, h, positions, ropeInvFreq(2, 10000), 4, 0)
	for pos := range want {
		wantClose(t, "scores", got[pos], want[pos], 1e-15)
	}

	// Two heads add their relu-ed scores: the second head sees the query negated,
	// so exactly one of the two contributes for each block.
	idx2 := &qwen4Indexer{
		qkProj: f64Matrix([]float64{
			1, 0, 0, 0, 0, 1, 0, 0, // head 0 query
			-1, 0, 0, 0, 0, -1, 0, 0, // head 1 query
			0, 0, 1, 0, 0, 0, 0, 1, // key
		}, 6, 4),
		qNorm: []float64{0, 0}, kNorm: []float64{0, 0},
		nHeads: 2, headDim: 2, budget: 2, groupSize: 2,
	}
	got = qwen4GroupScores(idx2, h, positions, ropeInvFreq(2, 10000), 4, 0)
	wantClose(t, "two heads", got[1], []float64{2 / math.Sqrt2, 0}, 1e-15) // head 1: [sqrt2 0].[sqrt2 0] = 2

	// Rotation: the query turns with its own position and a block's key with its
	// first token's, so the score of a query against its own block's first token
	// position is unchanged, and against another block it is not.
	shifted := qwen4GroupScores(idx, h, [][3]int{{7, 7, 7}, {8, 8, 8}, {7, 7, 7}}, ropeInvFreq(2, 10000), 4, 0)
	if math.Abs(shifted[0][0]-want[0][0]) > 1e-12 { // query at 7, block 0 starts at 7
		t.Errorf("query and block start at the same position: score %g, want %g", shifted[0][0], want[0][0])
	}
	if math.Abs(shifted[2][1]-want[2][1]) > 1e-12 { // query at 7, block 1 starts at 7
		t.Errorf("query and block start at the same position: score %g, want %g", shifted[2][1], want[2][1])
	}
	// Query 2 at position 7 against block 0 starting at 7: unchanged (0). Query 0
	// at 7 against block 1 at 7: unchanged too. Query 1 sits one position later
	// than block 0's start, a rotation by one radian: -2*cos(1) is still negative.
	if shifted[1][0] != 0 {
		t.Errorf("rotated negative score: %g, want 0", shifted[1][0])
	}
}

// qwen4AttentionFixture builds a Model with one indexed_attention layer of
// random weights and returns it with a random input.
func qwen4AttentionFixture(rng *rand.Rand, seqLen, budget, groupSize int) (*Model, *llamaLayer, [][]float64) {
	const hidden, nHeads, nKV, headDim, rotaryDim = 12, 4, 2, 6, 4
	const idxHeads, idxHeadDim = 3, 8
	qDim, kvDim := nHeads*headDim, nKV*headDim
	qView := f64View(randVals(rng, 2*qDim*hidden, 0.4), 2*qDim, hidden)
	layer := &llamaLayer{
		qWeight:            groupedMatrix(qView, headDim, 2*headDim, 0),
		attnGateWeight:     groupedMatrix(qView, headDim, 2*headDim, headDim),
		attnGateAct:        config.AttnGateSigmoid,
		attnGatePerElement: true,
		kWeight:            f64Matrix(randVals(rng, kvDim*hidden, 0.4), kvDim, hidden),
		vWeight:            f64Matrix(randVals(rng, kvDim*hidden, 0.4), kvDim, hidden),
		oWeight:            f64Matrix(randVals(rng, hidden*qDim, 0.4), hidden, qDim),
		qNorm:              randVals(rng, headDim, 0.3),
		kNorm:              randVals(rng, headDim, 0.3),
		numHeads:           nHeads,
		numKVHeads:         nKV,
		headDim:            headDim,
		useRoPE:            true,
		invFreq:            ropeInvFreq(rotaryDim, 10000),
		ropeAttnFactor:     1.0,
		qwen4: &qwen4Layer{indexer: &qwen4Indexer{
			qkProj: f64Matrix(randVals(rng, (idxHeads+1)*idxHeadDim*hidden, 0.4), (idxHeads+1)*idxHeadDim, hidden),
			qNorm:  randVals(rng, idxHeadDim, 0.3), kNorm: randVals(rng, idxHeadDim, 0.3),
			nHeads: idxHeads, headDim: idxHeadDim, budget: budget, groupSize: groupSize,
		}},
	}
	m := &Model{cfg: config.Llama{
		ModelType: "qwen4_moe", HiddenSize: hidden, NumAttentionHeads: nHeads, NumKeyValueHeads: nKV, HeadDim: headDim,
		NormKind: config.NormRMSAddOne, RMSNormEps: 1e-6, QKNorm: config.QKNormPerHead,
		AttentionScale: 1 / math.Sqrt(headDim), AttnOutputGate: true, AttnGateAct: config.AttnGateSigmoid, AttnGateFusedInQ: true,
	}}
	h := make([][]float64, seqLen)
	for i := range h {
		h[i] = randVals(rng, hidden, 1)
	}
	return m, layer, h
}

// TestQwen4AttentionEqualsCausalWhenBudgetCovers checks the indexed attention
// against the shared causal attention (the Qwen3.5 path: fused query/gate
// q_proj, per-head add-one QK norm, partial RoPE, sigmoid output gate). When
// the budget covers every complete block, the selection is every token up to
// the query, so the two must agree bit for bit.
func TestQwen4AttentionEqualsCausalWhenBudgetCovers(t *testing.T) {
	t.Parallel()
	rng := rand.New(rand.NewPCG(14, 3))
	const seqLen = 11
	m, layer, h := qwen4AttentionFixture(rng, seqLen, 12, 4)
	positions := defaultPositions(seqLen)

	got := m.qwen4Attention(layer, h, positions)
	want, _, _ := m.attention(layer, h, positions, nil, nil, nil)
	for pos := range want {
		if !slices.Equal(got[pos], want[pos]) {
			t.Errorf("pos %d: max abs diff %.3e from causal attention, want bit-identical", pos, maxAbsDiff(got[pos], want[pos]))
		}
	}

	// With a budget of one block the outputs change exactly where a complete
	// block is left out: from the 8th token on (two complete blocks, one place).
	m2, layer2, _ := qwen4AttentionFixture(rand.New(rand.NewPCG(14, 3)), seqLen, 4, 4)
	narrow := m2.qwen4Attention(layer2, h, positions)
	for pos := range narrow {
		same := slices.Equal(narrow[pos], want[pos])
		if pos < 7 && !same {
			t.Errorf("pos %d: budget 4 differs from causal attention before any block is left out", pos)
		}
		if pos >= 7 && same {
			t.Errorf("pos %d: budget 4 equals causal attention although a complete block is left out", pos)
		}
	}
}

// TestQwen4AttentionSelectedKeysOnly checks the attention under a binding
// budget against a dense formulation: every key is scored, the keys the indexer
// did not select get -inf before the softmax, and the head outputs are gated
// and projected the same way.
func TestQwen4AttentionSelectedKeysOnly(t *testing.T) {
	t.Parallel()
	rng := rand.New(rand.NewPCG(14, 4))
	const seqLen, budget, groupSize = 19, 4, 2
	m, layer, h := qwen4AttentionFixture(rng, seqLen, budget, groupSize)
	positions := defaultPositions(seqLen)
	hidden := m.cfg.HiddenSize
	nHeads, nKV, headDim := layer.numHeads, layer.numKVHeads, layer.headDim
	qDim, kvDim := nHeads*headDim, nKV*headDim

	qs := linearBatch(h, layer.qWeight, nil, qDim, hidden)
	ks := linearBatch(h, layer.kWeight, nil, kvDim, hidden)
	vs := linearBatch(h, layer.vWeight, nil, kvDim, hidden)
	gates := linearBatch(h, layer.attnGateWeight, nil, qDim, hidden)
	for pos := range h {
		for hd := range nHeads {
			copy(qs[pos][hd*headDim:], rmsNormAddOne(qs[pos][hd*headDim:(hd+1)*headDim], layer.qNorm, 1e-6))
		}
		for kv := range nKV {
			copy(ks[pos][kv*headDim:], rmsNormAddOne(ks[pos][kv*headDim:(kv+1)*headDim], layer.kNorm, 1e-6))
		}
		applyRoPE(qs[pos], nHeads, headDim, positions[pos], layer.invFreq, 1, config.MRoPENone, nil)
		applyRoPE(ks[pos], nKV, headDim, positions[pos], layer.invFreq, 1, config.MRoPENone, nil)
	}
	scores := qwen4GroupScores(layer.qwen4.indexer, h, positions, layer.invFreq, hidden, 1e-6)
	dense := make([][]float64, seqLen)
	leftOut := 0
	for pos := range h {
		visible := make([]bool, seqLen)
		for _, key := range refSelectCompressionIndices(scores[pos], pos, budget, groupSize, seqLen) {
			visible[key] = true
		}
		out := make([]float64, qDim)
		for hd := range nHeads {
			kv := hd / (nHeads / nKV)
			logits := make([]float64, seqLen)
			for key := range seqLen {
				logits[key] = math.Inf(-1)
				if visible[key] {
					logits[key] = dot(qs[pos][hd*headDim:(hd+1)*headDim], ks[key][kv*headDim:(kv+1)*headDim]) / math.Sqrt(float64(headDim))
				} else if key <= pos {
					leftOut++
				}
			}
			softmaxInPlace(logits)
			for key, w := range logits {
				for d := range headDim {
					out[hd*headDim+d] += w * vs[key][kv*headDim+d]
				}
			}
		}
		for i := range out {
			out[i] *= refSigmoid(gates[pos][i])
		}
		dense[pos] = out
	}
	want := linearBatch(dense, layer.oWeight, nil, hidden, qDim)
	if leftOut == 0 {
		t.Fatal("the budget leaves no earlier token out: the test does not exercise selection")
	}

	got := m.qwen4Attention(layer, h, positions)
	for pos := range want {
		wantClose(t, "attention output", got[pos], want[pos], 1e-12)
	}
}

// TestQwen4DeltaNetOutputGate checks the sigmoid output gate of linear
// attention against the SiLU-gated Qwen3.5 operator. With out_proj the identity
// the two differ only in the gate: silu(z) = z * sigmoid(z), so the SiLU output
// is z times the sigmoid output, element by element.
func TestQwen4DeltaNetOutputGate(t *testing.T) {
	t.Parallel()
	rng := rand.New(rand.NewPCG(14, 5))
	const nK, nV, kDim, vDim, kernel, seqLen = 2, 4, 3, 5, 3, 7
	const hidden = nV * vDim // out_proj is then square, and can be the identity
	keyDim, valueDim := nK*kDim, nV*vDim
	convDim := 2*keyDim + valueDim
	identity := make([]float64, valueDim*valueDim)
	for i := range valueDim {
		identity[i*valueDim+i] = 1
	}
	zProj := f64Matrix(randVals(rng, valueDim*hidden, 0.5), valueDim, hidden)
	dn := &gatedDeltaNetLayer{
		qProj:      f64Matrix(randVals(rng, keyDim*hidden, 0.5), keyDim, hidden),
		kProj:      f64Matrix(randVals(rng, keyDim*hidden, 0.5), keyDim, hidden),
		vProj:      f64Matrix(randVals(rng, valueDim*hidden, 0.5), valueDim, hidden),
		zProj:      zProj,
		bProj:      f64Matrix(randVals(rng, nV*hidden, 0.5), nV, hidden),
		aProj:      f64Matrix(randVals(rng, nV*hidden, 0.5), nV, hidden),
		convWeight: randVals(rng, convDim*kernel, 0.5),
		dtBias:     randVals(rng, nV, 0.3),
		aLog:       randVals(rng, nV, 0.3),
		normWeight: randVals(rng, vDim, 0.5),
		outProj:    f64Matrix(identity, valueDim, valueDim),
		numKHeads:  nK, numVHeads: nV, headKDim: kDim, headVDim: vDim, convKernel: kernel, normEps: 1e-6,
	}
	h := make([][]float64, seqLen)
	for i := range h {
		h[i] = randVals(rng, hidden, 1)
	}
	sig := evalQwen4DeltaNet(dn, h, hidden, true)
	siluOut := evalQwen4DeltaNet(dn, h, hidden, false)
	z := linearBatch(h, zProj, nil, valueDim, hidden)
	for pos := range sig {
		for i := range sig[pos] {
			if want := sig[pos][i] * z[pos][i]; math.Abs(siluOut[pos][i]-want) > 1e-13*max(1, math.Abs(want)) {
				t.Errorf("pos %d elem %d: silu-gated %.15g, want z * sigmoid-gated = %.15g", pos, i, siluOut[pos][i], want)
			}
		}
	}
}
