package forward

import (
	"fmt"
	"math"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/townsendmerino/refforward/safetensors"
)

// TestAnchorLlamaNSATiny reproduces goinfer's committed llama-nsa golden: the
// argmax, the greedy continuation, and the last-token logits. The golden is a
// float64 PyTorch re-implementation's output, so the bar is a float64 one
// (docs/anchors.md, "C14 llama-nsa").
func TestAnchorLlamaNSATiny(t *testing.T) {
	t.Parallel()
	runTinyAnchors(t, []c12Anchor{
		{"llama-nsa-tiny", "llama-nsa-tiny", "llama_nsa_tiny_text_golden.json", 1e-12},
	})
}

// The synthetic NSA tests below use a toy in which every softmax weight can be
// read off by hand. Heads are two wide, the query of a head is a unit vector,
// and a key is [ln a, ln b], so a head whose query is [1, 0] gives token t the
// unnormalised weight a[t] and one whose query is [0, 1] gives it b[t]. A value
// is [1, x[t]]: the first output component is the total weight a branch gave
// out (1, or 0 for the empty compressed branch) and the second is the weighted
// mean of x.

// nsaToyKeys returns [T][2] keys [ln a[t], ln b[t]] divided by scale, so that
// a query multiplied by scale sees the weights a and b again.
func nsaToyKeys(a, b []float64, scale float64) [][]float64 {
	ks := make([][]float64, len(a))
	for t := range a {
		ks[t] = []float64{math.Log(a[t]) / scale, math.Log(b[t]) / scale}
	}
	return ks
}

// nsaToyValues returns [T][2] values [1, x[t]].
func nsaToyValues(x []float64) [][]float64 {
	vs := make([][]float64, len(x))
	for t := range x {
		vs[t] = []float64{1, x[t]}
	}
	return vs
}

// nsaRange is the tokens lo..hi inclusive; lo < 0 means no tokens.
type nsaRange struct{ lo, hi int }

var nsaNone = nsaRange{-1, -1}

// nsaMix is the hand expectation of one branch for one head: the weighted mean
// of the values [1, x[t]] over the tokens of r with weights w[t], or zero when
// r is empty.
func nsaMix(x, w []float64, r nsaRange) []float64 {
	if r.lo < 0 {
		return []float64{0, 0}
	}
	var sum, sumX float64
	for t := r.lo; t <= r.hi; t++ {
		sum += w[t]
		sumX += w[t] * x[t]
	}
	return []float64{1, sumX / sum}
}

func nsaWantClose(t *testing.T, label string, got, want []float64) {
	t.Helper()
	if len(got) != len(want) {
		t.Errorf("%s: len = %d, want %d", label, len(got), len(want))
		return
	}
	for i := range got {
		if math.Abs(got[i]-want[i]) > 1e-12*math.Max(1, math.Abs(want[i])) {
			t.Errorf("%s: got %v, want %v", label, got, want)
			return
		}
	}
}

// nsaRepeat returns T copies of row.
func nsaRepeat(row []float64, seqLen int) [][]float64 {
	out := make([][]float64, seqLen)
	for t := range out {
		out[t] = slices.Clone(row)
	}
	return out
}

// Ten tokens in blocks of four: block 0 = tokens 0..3, block 1 = 4..7, and a
// partial block 2 = 8..9. nsaTokW is each token's key weight. The compressed
// key of a block is the mean of its keys, so its weight is the geometric mean
// of its tokens' weights: 1 for block 0 and (1*9*3*3)^(1/4) = 3 for block 1.
// Block 2 is never complete, so its compressed key is never read.
var (
	nsaTokW = []float64{1, 1, 1, 1, 1, 9, 3, 3, 2, 4}
	nsaCmpW = []float64{1, 1, 1, 1, 3, 3, 3, 3, 0, 0} // block weight, spread over the block's tokens
	nsaX    = []float64{1, 2, 4, 8, 16, 32, 64, 128, 256, 512}
)

// nsaRunToy runs one single-head NSA over the first seqLen tokens of the toy
// and returns the three ungated branch outputs.
func nsaRunToy(seqLen, blockCounts, windowSize int) (oCmp, oSlc, oSwa [][]float64, blockIdx [][][]int) {
	s := nsaSpec{nHeads: 1, nKV: 1, headDim: 2, scale: 1, blockSize: 4, blockCounts: blockCounts, windowSize: windowSize}
	qs := nsaRepeat([]float64{1, 0}, seqLen)
	ks := nsaToyKeys(nsaTokW[:seqLen], nsaTokW[:seqLen], 1)
	vs := nsaToyValues(nsaX[:seqLen])
	oCmp, blockIdx = nsaCompressed(qs, ks, vs, s)
	oSlc, oSwa = nsaSelectedAndSliding(qs, ks, vs, blockIdx, s)
	return oCmp, oSlc, oSwa, blockIdx
}

// TestNSABranches checks each branch against hand-derived attention sets on a
// prompt whose last block is partial (10 tokens, blocks of 4), with
// block_counts = 2 and window_size = 3.
//
// Compressed weights at token t are 1 on block 0 once t >= 3, and 1 : 3 on
// blocks 0 : 1 once t >= 7. The selection scores are those weights with the
// query's own block forced to 1:
//
//	t = 0..3  [1, 0, 0]       picks block 0 and a zero-score later block (-1)
//	t = 4..6  [1, 1, 0]       picks blocks 0 and 1 (an exact tie; both fit)
//	t = 7     [.25, 1, 0]     picks blocks 1 and 0
//	t = 8..9  [.25, .75, 1]   picks blocks 2 and 1, and drops block 0
//
// The order [0, 1] at t = 4..6, and which zero-score block fills the second
// pick at t = 0..3, are refforward's lower-index-first tie rule; neither
// changes what is read (TestNSATopKTieRule has the case that does).
func TestNSABranches(t *testing.T) {
	t.Parallel()
	const seqLen = 10
	oCmp, oSlc, oSwa, blockIdx := nsaRunToy(seqLen, 2, 3)

	want := []struct {
		cmp, slc, swa nsaRange
		blocks        []int
	}{
		{nsaNone, nsaRange{0, 0}, nsaRange{0, 0}, []int{0, -1}},
		{nsaNone, nsaRange{0, 1}, nsaRange{0, 1}, []int{0, -1}},
		{nsaNone, nsaRange{0, 2}, nsaRange{0, 2}, []int{0, -1}},
		{nsaRange{0, 3}, nsaRange{0, 3}, nsaRange{1, 3}, []int{0, -1}},
		{nsaRange{0, 3}, nsaRange{0, 4}, nsaRange{2, 4}, []int{0, 1}},
		{nsaRange{0, 3}, nsaRange{0, 5}, nsaRange{3, 5}, []int{0, 1}},
		{nsaRange{0, 3}, nsaRange{0, 6}, nsaRange{4, 6}, []int{0, 1}},
		{nsaRange{0, 7}, nsaRange{0, 7}, nsaRange{5, 7}, []int{1, 0}},
		{nsaRange{0, 7}, nsaRange{4, 8}, nsaRange{6, 8}, []int{2, 1}},
		{nsaRange{0, 7}, nsaRange{4, 9}, nsaRange{7, 9}, []int{2, 1}},
	}
	for tok, w := range want {
		if !slices.Equal(blockIdx[tok][0], w.blocks) {
			t.Errorf("t=%d: selected blocks = %v, want %v", tok, blockIdx[tok][0], w.blocks)
		}
		nsaWantClose(t, fmt.Sprintf("compressed t=%d", tok), oCmp[tok], nsaMix(nsaX, nsaCmpW, w.cmp))
		nsaWantClose(t, fmt.Sprintf("selected t=%d", tok), oSlc[tok], nsaMix(nsaX, nsaTokW, w.slc))
		nsaWantClose(t, fmt.Sprintf("sliding t=%d", tok), oSwa[tok], nsaMix(nsaX, nsaTokW, w.swa))
	}

	// A hand-worked row, so the helper is not the only witness. At t = 8 the
	// selected branch reads tokens 4..8 with weights 1, 9, 3, 3, 2 (sum 18):
	// (16 + 9*32 + 3*64 + 3*128 + 2*256) / 18 = 1392 / 18.
	nsaWantClose(t, "selected t=8 by hand", oSlc[8], []float64{1, 1392.0 / 18})
	// At t = 7 the compressed branch gives block 0 weight 1/4 and block 1
	// weight 3/4; the block values are the means 15/4 and 240/4.
	nsaWantClose(t, "compressed t=7 by hand", oCmp[7], []float64{1, 0.25*15.0/4 + 0.75*240.0/4})
	// At t = 9 the window is tokens 7, 8, 9 with weights 3, 2, 4.
	nsaWantClose(t, "sliding t=9 by hand", oSwa[9], []float64{1, (3*128.0 + 2*256 + 4*512) / 9})
}

// TestNSAShortPrompt: a prompt shorter than one block has a single, partial
// block, so S = min(block_counts, 1) = 1, the compressed branch is zero
// everywhere, and the selected branch reads the query's own block up to t.
func TestNSAShortPrompt(t *testing.T) {
	t.Parallel()
	const seqLen = 3
	oCmp, oSlc, oSwa, blockIdx := nsaRunToy(seqLen, 2, 2)
	for tok := range seqLen {
		if !slices.Equal(blockIdx[tok][0], []int{0}) {
			t.Errorf("t=%d: selected blocks = %v, want [0]", tok, blockIdx[tok][0])
		}
		nsaWantClose(t, "compressed", oCmp[tok], []float64{0, 0})
		nsaWantClose(t, "selected", oSlc[tok], nsaMix(nsaX, nsaTokW, nsaRange{0, tok}))
		nsaWantClose(t, "sliding", oSwa[tok], nsaMix(nsaX, nsaTokW, nsaRange{max(0, tok-1), tok}))
	}

	// Exactly one block: the last token completes block 0 and reads it compressed.
	oCmp, _, _, _ = nsaRunToy(4, 2, 2)
	for tok := range 3 {
		nsaWantClose(t, "compressed, one block", oCmp[tok], []float64{0, 0})
	}
	nsaWantClose(t, "compressed, one block, t=3", oCmp[3], nsaMix(nsaX, nsaCmpW, nsaRange{0, 3}))
}

// TestNSAFewerBlocksThanBlockCounts: with block_counts = 4 and only three
// blocks, S = 3 and every block up to the query's own is selected, so the
// selected branch is a plain causal softmax over all tokens <= t.
func TestNSAFewerBlocksThanBlockCounts(t *testing.T) {
	t.Parallel()
	const seqLen = 10
	_, oSlc, _, blockIdx := nsaRunToy(seqLen, 4, 3)
	wantBlocks := [][]int{
		{0, -1, -1}, {0, -1, -1}, {0, -1, -1}, {0, -1, -1},
		{0, 1, -1}, {0, 1, -1}, {0, 1, -1}, {1, 0, -1},
		{2, 1, 0}, {2, 1, 0},
	}
	for tok := range seqLen {
		if !slices.Equal(blockIdx[tok][0], wantBlocks[tok]) {
			t.Errorf("t=%d: selected blocks = %v, want %v", tok, blockIdx[tok][0], wantBlocks[tok])
		}
		nsaWantClose(t, "selected", oSlc[tok], nsaMix(nsaX, nsaTokW, nsaRange{0, tok}))
	}
}

// TestNSATopKTieRule pins the one place where the reference leaves the result
// open. With block_counts = 1, a query in block 1 before block 1 is complete
// (t = 4..6) scores block 0 at exactly 1 (the softmax over one visible block)
// and its own block at exactly 1 (forced). torch.topk(1) does not document
// which it returns, and the Triton kernel's bitonic sort was not traced.
// refforward takes the lower index, so it reads block 0 and not the query's
// own block. No golden reaches this case.
func TestNSATopKTieRule(t *testing.T) {
	t.Parallel()
	const seqLen = 10
	_, oSlc, _, blockIdx := nsaRunToy(seqLen, 1, 3)
	wantBlocks := []int{0, 0, 0, 0, 0, 0, 0, 1, 2, 2}
	wantSlc := []nsaRange{{0, 0}, {0, 1}, {0, 2}, {0, 3}, {0, 3}, {0, 3}, {0, 3}, {4, 7}, {8, 8}, {8, 9}}
	for tok := range seqLen {
		if !slices.Equal(blockIdx[tok][0], []int{wantBlocks[tok]}) {
			t.Errorf("t=%d: selected block = %v, want [%d]", tok, blockIdx[tok][0], wantBlocks[tok])
		}
		nsaWantClose(t, "selected", oSlc[tok], nsaMix(nsaX, nsaTokW, wantSlc[tok]))
	}
}

// TestNSAGatesAndSum checks nsaAttend's combination: each branch times its own
// gate, at gate index head*3 + {compressed, selected, sliding}, and a
// window_size of 0 dropping the sliding branch altogether.
func TestNSAGatesAndSum(t *testing.T) {
	t.Parallel()
	const seqLen = 10
	oCmp, oSlc, oSwa, _ := nsaRunToy(seqLen, 2, 3)
	s := nsaSpec{nHeads: 1, nKV: 1, headDim: 2, scale: 1, blockSize: 4, blockCounts: 2, windowSize: 3}
	qs := nsaRepeat([]float64{1, 0}, seqLen)
	ks := nsaToyKeys(nsaTokW, nsaTokW, 1)
	vs := nsaToyValues(nsaX)

	for _, g := range [][]float64{{1, 0, 0}, {0, 1, 0}, {0, 0, 1}, {0.5, 0.25, 0.125}, {1, 1, 1}} {
		out := nsaAttend(qs, ks, vs, nsaRepeat(g, seqLen), s)
		for tok := range seqLen {
			want := make([]float64, 2)
			for d := range want {
				want[d] = g[0]*oCmp[tok][d] + g[1]*oSlc[tok][d] + g[2]*oSwa[tok][d]
			}
			nsaWantClose(t, "gated sum", out[tok], want)
		}
	}

	// window_size = 0: no sliding branch, whatever its gate says.
	s.windowSize = 0
	out := nsaAttend(qs, ks, vs, nsaRepeat([]float64{1, 1, 1}, seqLen), s)
	for tok := range seqLen {
		nsaWantClose(t, "window_size=0", out[tok], []float64{oCmp[tok][0] + oSlc[tok][0], oCmp[tok][1] + oSlc[tok][1]})
	}
}

// TestNSAGroupedHeads checks grouped-query attention (4 query heads on 2
// key/value heads, G = 2), the scale, and the per-head gate layout, at the last
// token of three complete blocks of four (t = 11, own block 2, all blocks
// visible to the compressed branch), block_counts = 2, window_size = 2.
//
// Query heads 0 and 1 read kv head 0 with block weights a = [1, 2, 1] and
// b = [6, 1, 1]; heads 2 and 3 read kv head 1 with a = [1, 1, 4], b = [1, 3, 1].
// The selection sums the compressed weights of the two heads of a kv head:
//
//	kv 0: head 0 [.25, .5, .25] + head 1 [.75, .125, .125], own block -> 2:
//	      [1, .625, 2] picks blocks 2 and 0 for both heads, although head 0
//	      alone weighs block 1 above block 0
//	kv 1: head 2 [1/6, 1/6, 4/6] + head 3 [.2, .6, .2], own block -> 2:
//	      [.367, .767, 2] picks blocks 2 and 1
func TestNSAGroupedHeads(t *testing.T) {
	t.Parallel()
	const (
		seqLen = 12
		scale  = 0.5
		last   = seqLen - 1
	)
	perToken := func(block []float64) []float64 {
		out := make([]float64, seqLen)
		for t := range out {
			out[t] = block[t/4]
		}
		return out
	}
	a0, b0 := perToken([]float64{1, 2, 1}), perToken([]float64{6, 1, 1})
	a1, b1 := perToken([]float64{1, 1, 4}), perToken([]float64{1, 3, 1})
	x0 := make([]float64, seqLen)
	x1 := make([]float64, seqLen)
	for t := range seqLen {
		x0[t] = float64(t)
		x1[t] = float64(t * t)
	}

	// Rows are [kv head 0 | kv head 1] for k and v and [head 0 | .. | head 3] for q.
	k0, k1 := nsaToyKeys(a0, b0, scale), nsaToyKeys(a1, b1, scale)
	v0, v1 := nsaToyValues(x0), nsaToyValues(x1)
	ks := make([][]float64, seqLen)
	vs := make([][]float64, seqLen)
	for t := range seqLen {
		ks[t] = slices.Concat(k0[t], k1[t])
		vs[t] = slices.Concat(v0[t], v1[t])
	}
	qs := nsaRepeat([]float64{1, 0, 0, 1, 1, 0, 0, 1}, seqLen)
	s := nsaSpec{nHeads: 4, nKV: 2, headDim: 2, scale: scale, blockSize: 4, blockCounts: 2, windowSize: 2}

	scaled := make([][]float64, seqLen)
	for t := range seqLen {
		scaled[t] = make([]float64, len(qs[t]))
		for i, q := range qs[t] {
			scaled[t][i] = q * scale
		}
	}
	oCmp, blockIdx := nsaCompressed(scaled, ks, vs, s)
	oSlc, oSwa := nsaSelectedAndSliding(scaled, ks, vs, blockIdx, s)
	if !slices.Equal(blockIdx[last][0], []int{2, 0}) || !slices.Equal(blockIdx[last][1], []int{2, 1}) {
		t.Errorf("t=%d: selected blocks = %v, want [[2 0] [2 1]]", last, blockIdx[last])
	}
	// The own block is forced to 1 on every head of the group, so it scores G = 2
	// and outranks a block the group likes: at t = 7 (own block 1) kv head 0
	// scores block 0 at 1/3 + 6/7 = 1.19, and the own block still comes first.
	if !slices.Equal(blockIdx[7][0], []int{1, 0}) {
		t.Errorf("t=7: kv head 0 selected blocks = %v, want [1 0]", blockIdx[7][0])
	}
	one := s
	one.blockCounts = 1
	_, oneIdx := nsaCompressed(scaled, ks, vs, one)
	oneSlc, _ := nsaSelectedAndSliding(scaled, ks, vs, oneIdx, one)
	if !slices.Equal(oneIdx[7][0], []int{1}) || !slices.Equal(oneIdx[7][1], []int{1}) {
		t.Errorf("t=7, block_counts=1: selected blocks = %v, want [[1] [1]]", oneIdx[7])
	}
	nsaWantClose(t, "t=7, block_counts=1, head 1", oneSlc[7][2:4], nsaMix(x0, b0, nsaRange{4, 7}))

	head := func(o [][]float64, h int) []float64 { return o[last][h*2 : h*2+2] }
	// mixRanges is nsaMix over two token ranges.
	mixRanges := func(x, w []float64, rs ...nsaRange) []float64 {
		var sum, sumX float64
		for _, r := range rs {
			for t := r.lo; t <= r.hi; t++ {
				sum += w[t]
				sumX += w[t] * x[t]
			}
		}
		return []float64{1, sumX / sum}
	}
	all := nsaRange{0, last}
	wantCmp := [][]float64{nsaMix(x0, a0, all), nsaMix(x0, b0, all), nsaMix(x1, a1, all), nsaMix(x1, b1, all)}
	wantSlc := [][]float64{
		mixRanges(x0, a0, nsaRange{8, 11}, nsaRange{0, 3}),
		mixRanges(x0, b0, nsaRange{8, 11}, nsaRange{0, 3}),
		mixRanges(x1, a1, nsaRange{8, 11}, nsaRange{4, 7}),
		mixRanges(x1, b1, nsaRange{8, 11}, nsaRange{4, 7}),
	}
	window := nsaRange{10, 11}
	wantSwa := [][]float64{nsaMix(x0, a0, window), nsaMix(x0, b0, window), nsaMix(x1, a1, window), nsaMix(x1, b1, window)}
	for h := range 4 {
		nsaWantClose(t, "compressed", head(oCmp, h), wantCmp[h])
		nsaWantClose(t, "selected", head(oSlc, h), wantSlc[h])
		nsaWantClose(t, "sliding", head(oSwa, h), wantSwa[h])
	}
	// Head 1 by hand: blocks 2 and 0 with weights 1 and 6 over tokens 8..11 and
	// 0..3: (8+9+10+11 + 6*(0+1+2+3)) / (4 + 24) = 74 / 28.
	nsaWantClose(t, "selected head 1 by hand", head(oSlc, 1), []float64{1, 74.0 / 28})

	// One gate triple per head, each isolating a different branch.
	gates := nsaRepeat([]float64{
		1, 0, 0, // head 0: compressed only
		0, 1, 0, // head 1: selected only
		0, 0, 1, // head 2: sliding only
		0.5, 0.5, 0.5, // head 3: half of each
	}, seqLen)
	out := nsaAttend(qs, ks, vs, gates, s)
	nsaWantClose(t, "head 0 gate", head(out, 0), wantCmp[0])
	nsaWantClose(t, "head 1 gate", head(out, 1), wantSlc[1])
	nsaWantClose(t, "head 2 gate", head(out, 2), wantSwa[2])
	nsaWantClose(t, "head 3 gate", head(out, 3), []float64{1.5, 0.5 * (wantCmp[3][1] + wantSlc[3][1] + wantSwa[3][1])})
}

// TestNSAMaskAndCompression checks the two pieces the branches rest on: the
// reference's floor-division causal mask, and a partial block's mean dividing
// by the block size.
func TestNSAMaskAndCompression(t *testing.T) {
	t.Parallel()
	for _, tc := range []struct{ a, b, want int }{{-3, 4, -1}, {-4, 4, -1}, {-5, 4, -2}, {-1, 4, -1}, {0, 4, 0}, {3, 4, 0}, {4, 4, 1}, {7, 4, 1}} {
		if got := floorDiv(tc.a, tc.b); got != tc.want {
			t.Errorf("floorDiv(%d, %d) = %d, want %d", tc.a, tc.b, got, tc.want)
		}
	}
	// Block c is readable at t exactly when its last token (c+1)*BS-1 <= t.
	for _, bs := range []int{1, 3, 4} {
		for tok := range 13 {
			for c := range 5 {
				if got, want := nsaCausalMasked(tok, c, bs), (c+1)*bs-1 > tok; got != want {
					t.Errorf("nsaCausalMasked(t=%d, c=%d, BS=%d) = %v, want %v", tok, c, bs, got, want)
				}
			}
		}
	}

	ks := [][]float64{{4, 1}, {8, 3}, {2, 5}}
	vs := [][]float64{{1, 0}, {3, 0}, {6, 2}}
	kCmp, vCmp := nsaCompress(ks, vs, 2)
	if !slices.EqualFunc(kCmp, [][]float64{{6, 2}, {1, 2.5}}, slices.Equal[[]float64]) {
		t.Errorf("kCmp = %v, want [[6 2] [1 2.5]] (the partial block is its sum over block_size)", kCmp)
	}
	if !slices.EqualFunc(vCmp, [][]float64{{2, 0}, {3, 1}}, slices.Equal[[]float64]) {
		t.Errorf("vCmp = %v, want [[2 0] [3 1]]", vCmp)
	}
}

// nsaFixtureVariant copies the llama-nsa fixture into a temp dir, with the
// config's NSA keys replaced and each tensor passed through edit (which returns
// false to drop it).
func nsaFixtureVariant(t *testing.T, nsaKeys string, edit func(*c6SynthTensor) bool) string {
	t.Helper()
	src := filepath.Join("..", "testdata", "llama-nsa-tiny")
	store, err := safetensors.OpenDir(src)
	if err != nil {
		t.Fatalf("OpenDir: %v", err)
	}
	defer store.Close()
	var tensors []c6SynthTensor
	for _, name := range store.Names() {
		tn, err := store.Read(name)
		if err != nil {
			t.Fatalf("Read %s: %v", name, err)
		}
		data := make([]float32, len(tn.Data))
		for i, x := range tn.Data {
			data[i] = float32(x)
		}
		ts := c6SynthTensor{name, tn.Shape, data}
		if edit == nil || edit(&ts) {
			tensors = append(tensors, ts)
		}
	}
	cfgBytes, err := os.ReadFile(filepath.Join(src, "config.json"))
	if err != nil {
		t.Fatal(err)
	}
	const fixtureKeys = `"block_size": 4,
  "block_counts": 2,
  "window_size": 6`
	cfg := string(cfgBytes)
	if !strings.Contains(cfg, fixtureKeys) {
		t.Fatalf("fixture config no longer ends with the NSA keys as written:\n%s", cfg)
	}
	dir := t.TempDir()
	if err := os.WriteFile(filepath.Join(dir, "config.json"), []byte(strings.Replace(cfg, fixtureKeys, nsaKeys, 1)), 0o644); err != nil {
		t.Fatal(err)
	}
	writeSynthSafetensorsFile(t, filepath.Join(dir, "model.safetensors"), tensors)
	return dir
}

// TestNSACausalPrefixes: the logits at position n-1 of a long prompt equal,
// bit for bit, the last logits of its first n tokens. A query never reads a
// later token, an incomplete block's compressed key, or a block after its own,
// and the number of blocks in the whole sequence only adds picks that are
// masked. That is what lets the greedy continuation re-run the whole sequence
// per step, and it covers on real weights every prompt length from one token
// (shorter than a block) through partial and complete last blocks.
func TestNSACausalPrefixes(t *testing.T) {
	t.Parallel()
	prompt := []int{2, 17, 45, 88, 13, 199, 7, 64, 120, 31, 5, 211, 90, 42, 156, 29, 129}
	fixture := filepath.Join("..", "testdata", "llama-nsa-tiny")
	for _, tc := range []struct{ name, dir string }{
		{"fixture (4, 2, 6)", fixture},
		{"block_size 3, block_counts 1, no window", nsaFixtureVariant(t, `"block_size": 3, "block_counts": 1, "window_size": 0`, nil)},
		{"block_size 2, block_counts 4, window 3", nsaFixtureVariant(t, `"block_size": 2, "block_counts": 4, "window_size": 3`, nil)},
		{"block_size 1, block_counts 2, window 1", nsaFixtureVariant(t, `"block_size": 1, "block_counts": 2, "window_size": 1`, nil)},
		{"one block for the whole prompt", nsaFixtureVariant(t, `"block_size": 64, "block_counts": 16, "window_size": 512`, nil)},
	} {
		model, err := Load(tc.dir)
		if err != nil {
			t.Fatalf("%s: Load: %v", tc.name, err)
		}
		all, err := model.AllLogits(prompt)
		if err != nil {
			t.Fatalf("%s: AllLogits: %v", tc.name, err)
		}
		for n := 1; n <= len(prompt); n++ {
			last, err := model.LastLogits(prompt[:n])
			if err != nil {
				t.Fatalf("%s: LastLogits(%d tokens): %v", tc.name, n, err)
			}
			if !slices.Equal(last, all[n-1]) {
				t.Errorf("%s: %d-token prefix differs from position %d of the full prompt: max abs diff %.3e",
					tc.name, n, n-1, maxAbsDiff(last, all[n-1]))
			}
		}
		model.Close()
	}
}

// TestNSALoadAndGuards: the gate projection is required at exactly
// [3*heads, hidden], and bidirectional spans are refused.
func TestNSALoadAndGuards(t *testing.T) {
	t.Parallel()
	const gate = "model.layers.1.self_attn.g_proj.weight"
	const fixtureKeys = `"block_size": 4,
  "block_counts": 2,
  "window_size": 6`

	missing := nsaFixtureVariant(t, fixtureKeys, func(ts *c6SynthTensor) bool { return ts.name != gate })
	if m, err := Load(missing); err == nil {
		m.Close()
		t.Errorf("Load accepted a checkpoint without %s", gate)
	} else if !strings.Contains(err.Error(), gate) {
		t.Errorf("missing gate: error %q does not name %s", err, gate)
	}

	// One gate per head (the Laguna output-gate shape) is not three per head.
	perHead := nsaFixtureVariant(t, fixtureKeys, func(ts *c6SynthTensor) bool {
		if ts.name == gate {
			ts.shape = []int{4, 64}
			ts.data = ts.data[:4*64]
		}
		return true
	})
	if m, err := Load(perHead); err == nil {
		m.Close()
		t.Errorf("Load accepted a [4, 64] %s", gate)
	} else if !strings.Contains(err.Error(), gate) || !strings.Contains(err.Error(), "[12 64]") {
		t.Errorf("per-head gate: error %q does not name %s and the expected shape [12 64]", err, gate)
	}

	model, err := Load(filepath.Join("..", "testdata", "llama-nsa-tiny"))
	if err != nil {
		t.Fatalf("Load: %v", err)
	}
	defer model.Close()
	patch := EmbedPatch{Start: 1, Vectors: [][]float64{make([]float64, 64), make([]float64, 64)}, Bidirectional: true}
	if _, err := model.LastLogitsWithEmbeds([]int{2, 17, 45, 88}, nil, []EmbedPatch{patch}, nil); err == nil ||
		!strings.Contains(err.Error(), "Native Sparse Attention") {
		t.Errorf("bidirectional patch: err = %v, want a Native Sparse Attention refusal", err)
	}
}
