package forward

import (
	"encoding/binary"
	"encoding/json"
	"os"
	"path/filepath"
	"reflect"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/townsendmerino/refforward/safetensors"
)

// qwen4Anchors is the qwen4_moe anchor: the rescued upstream Qwen4MoeForCausalLM in
// float32 on the committed random-weight fixture (docs/anchors.md, "C14 qwen4_moe").
var qwen4Anchors = []c12Anchor{
	{"qwen4-moe-tiny", "qwen4-moe-tiny", "qwen4_moe_tiny_text_golden.json", 1e-5},
}

// TestAnchorQwen4Tiny reproduces the qwen4_moe golden: the argmax, the greedy
// continuation, and the last-token logits within the anchor's bar. The golden's
// continuation was decoded one token at a time through the reference's cache;
// GreedyContinue re-runs the whole sequence for every token.
func TestAnchorQwen4Tiny(t *testing.T) {
	t.Parallel()
	runTinyAnchors(t, qwen4Anchors)
}

const qwen4Fixture = "qwen4-moe-tiny"

// qwen4GoldenPrompt returns the golden's prompt followed by its continuation.
func qwen4GoldenPrompt(t *testing.T) (prompt, withContinuation []int) {
	t.Helper()
	raw, err := os.ReadFile(filepath.Join("..", "testdata", "qwen4_moe_tiny_text_golden.json"))
	if err != nil {
		t.Fatal(err)
	}
	var g anchorGolden
	if err := json.Unmarshal(raw, &g); err != nil {
		t.Fatal(err)
	}
	return g.PromptIDs, append(slices.Clone(g.PromptIDs), g.ContinuationIDs...)
}

// qwen4RawTensor is one tensor of a checkpoint in its stored dtype.
type qwen4RawTensor struct {
	name  string
	dtype string
	shape []int
	raw   []byte
}

// writeQwen4Variant writes a copy of the fixture to a temp dir, with editConfig
// applied to its config and editTensors to its tensors (either may be nil), and
// returns the directory.
func writeQwen4Variant(t *testing.T, editConfig func(cfg map[string]any), editTensors func(ts []qwen4RawTensor) []qwen4RawTensor) string {
	t.Helper()
	src := filepath.Join("..", "testdata", qwen4Fixture)
	dir := t.TempDir()

	cfgBytes, err := os.ReadFile(filepath.Join(src, "config.json"))
	if err != nil {
		t.Fatal(err)
	}
	var cfg map[string]any
	if err := json.Unmarshal(cfgBytes, &cfg); err != nil {
		t.Fatal(err)
	}
	if editConfig != nil {
		editConfig(cfg)
	}
	if cfgBytes, err = json.Marshal(cfg); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, "config.json"), cfgBytes, 0o644); err != nil {
		t.Fatal(err)
	}

	store, err := safetensors.OpenDir(src)
	if err != nil {
		t.Fatal(err)
	}
	defer store.Close()
	var tensors []qwen4RawTensor
	for _, name := range store.Names() {
		v, err := store.View(name)
		if err != nil {
			t.Fatal(err)
		}
		tensors = append(tensors, qwen4RawTensor{name, v.DType, slices.Clone(v.Shape), slices.Clone(v.Raw)})
	}
	if editTensors != nil {
		tensors = editTensors(tensors)
	}

	hdr := map[string]any{"__metadata__": map[string]string{"format": "pt"}}
	var payload []byte
	for _, ts := range tensors {
		start := len(payload)
		payload = append(payload, ts.raw...)
		hdr[ts.name] = map[string]any{"dtype": ts.dtype, "shape": ts.shape, "data_offsets": []int{start, len(payload)}}
	}
	hdrBytes, err := json.Marshal(hdr)
	if err != nil {
		t.Fatal(err)
	}
	buf := binary.LittleEndian.AppendUint64(nil, uint64(len(hdrBytes)))
	buf = append(append(buf, hdrBytes...), payload...)
	if err := os.WriteFile(filepath.Join(dir, "model.safetensors"), buf, 0o644); err != nil {
		t.Fatal(err)
	}
	return dir
}

func qwen4LastLogits(t *testing.T, dir string, ids []int) []float64 {
	t.Helper()
	m, err := Load(dir)
	if err != nil {
		t.Fatalf("Load %s: %v", dir, err)
	}
	defer m.Close()
	logits, err := m.LastLogits(ids)
	if err != nil {
		t.Fatalf("LastLogits: %v", err)
	}
	return logits
}

const qwen4PLEEmbedding = "model.layers.1.ple.ple_embedding."

// TestQwen4NGramBuffersMatchFixture checks the hash parameters derived from the
// config against the int64 buffers the reference wrote into the fixture's state
// dict: the per-layer multipliers (SplitMix64 of the seed), the prime head
// vocabularies, and their offsets.
func TestQwen4NGramBuffersMatchFixture(t *testing.T) {
	t.Parallel()
	m, err := Load(filepath.Join("..", "testdata", qwen4Fixture))
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	q4 := m.cfg.Qwen4
	if m.layers[1].qwen4.ple == nil || m.layers[0].qwen4.ple != nil {
		t.Fatal("fixture should have a PLE on layer 1 only (ple_layer_ids [2])")
	}

	sizes, offsets, rows := qwen4HeadVocab(q4.NGramVocabBase, (q4.NGramSize-1)*q4.HeadsPerNGram, 0, q4.NGramVocabDivisor)
	mults := qwen4LayerMultipliers(m.cfg.VocabSize, q4.NGramSize, 0, q4.Seed)
	// Base 64: the first four primes from 64 up; 290 rows padded to a multiple of 16.
	if !slices.Equal(sizes, []int64{67, 71, 73, 79}) || !slices.Equal(offsets, []int64{0, 67, 138, 211}) || rows != 304 {
		t.Errorf("derived head vocabularies: sizes=%v offsets=%v rows=%d", sizes, offsets, rows)
	}
	for _, buf := range []struct {
		name    string
		derived []int64
	}{
		{"layer_multipliers", mults},
		{"ngram_heads_vocab_sizes", sizes},
		{"ngram_heads_offsets", offsets},
	} {
		v, err := m.store.View(qwen4PLEEmbedding + buf.name)
		if err != nil {
			t.Fatal(err)
		}
		stored, err := v.Int64()
		if err != nil {
			t.Fatal(err)
		}
		if !slices.Equal(stored, buf.derived) {
			t.Errorf("%s: derived %v, the reference stored %v", buf.name, buf.derived, stored)
		}
	}
}

// TestQwen4StoredHashBuffers checks how the loader treats the stored hash
// buffers: a checkpoint without them derives the same values (bit-identical
// logits), a stored buffer that differs from the derived one is the one used (as
// Hugging Face loads it over its own), and one that addresses rows outside the
// embedding table is refused.
func TestQwen4StoredHashBuffers(t *testing.T) {
	t.Parallel()
	prompt, _ := qwen4GoldenPrompt(t)
	base := qwen4LastLogits(t, filepath.Join("..", "testdata", qwen4Fixture), prompt)

	without := writeQwen4Variant(t, nil, func(ts []qwen4RawTensor) []qwen4RawTensor {
		return slices.DeleteFunc(ts, func(x qwen4RawTensor) bool {
			return strings.HasPrefix(x.name, qwen4PLEEmbedding) && x.dtype == "I64"
		})
	})
	if got := qwen4LastLogits(t, without, prompt); !slices.Equal(got, base) {
		t.Errorf("checkpoint without the stored hash buffers: max abs diff %.3e, want bit-identical", maxAbsDiff(got, base))
	}

	setInt64 := func(name string, idx int, val int64) func(ts []qwen4RawTensor) []qwen4RawTensor {
		return func(ts []qwen4RawTensor) []qwen4RawTensor {
			for i := range ts {
				if ts[i].name == qwen4PLEEmbedding+name {
					binary.LittleEndian.PutUint64(ts[i].raw[8*idx:], uint64(val))
					return ts
				}
			}
			t.Fatalf("no tensor %s", name)
			return nil
		}
	}
	changed := writeQwen4Variant(t, nil, setInt64("layer_multipliers", 1, 12345))
	if got := qwen4LastLogits(t, changed, prompt); maxAbsDiff(got, base) < 1e-6 {
		t.Errorf("a changed stored layer_multipliers left the logits unchanged (max abs diff %.3e): the stored buffer is not used", maxAbsDiff(got, base))
	}

	tooBig := writeQwen4Variant(t, nil, setInt64("ngram_heads_vocab_sizes", 3, 500))
	if _, err := Load(tooBig); err == nil || !strings.Contains(err.Error(), "does not fit the 304-row embedding table") {
		t.Errorf("out-of-table head vocabulary: err = %v", err)
	}
}

// TestQwen4ShardedTableRefused checks that a checkpoint without the single
// n-gram embedding tensor (save_pretrained writes it as split_ngram_parts
// shards) is refused by name.
func TestQwen4ShardedTableRefused(t *testing.T) {
	t.Parallel()
	dir := writeQwen4Variant(t, nil, func(ts []qwen4RawTensor) []qwen4RawTensor {
		return slices.DeleteFunc(ts, func(x qwen4RawTensor) bool { return x.name == qwen4PLEEmbedding+"ngram_embedding.weight" })
	})
	_, err := Load(dir)
	if err == nil || !strings.Contains(err.Error(), "ngram_embedding.weight") || !strings.Contains(err.Error(), "split_ngram_parts shards is not implemented") {
		t.Errorf("err = %v", err)
	}
}

// TestQwen4DependsOnPrefixOnly checks that nothing a position computes depends
// on later tokens: the logits at every position of one pass over the golden's
// prompt and continuation equal, bit for bit, the last-token logits of a pass
// over just that prefix. The n-gram context, the PLE and DeltaNet convolutions,
// the DeltaNet state and the indexer's block selection are therefore all
// functions of the prefix, and re-running the sequence for each generated token
// is the same computation as decoding through a cache.
func TestQwen4DependsOnPrefixOnly(t *testing.T) {
	t.Parallel()
	_, ids := qwen4GoldenPrompt(t)
	m, err := Load(filepath.Join("..", "testdata", qwen4Fixture))
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	all, err := m.AllLogitsWithEmbeds(ids, nil, nil, nil)
	if err != nil {
		t.Fatal(err)
	}
	for n := 1; n <= len(ids); n++ {
		last, err := m.LastLogits(ids[:n])
		if err != nil {
			t.Fatalf("LastLogits(%d tokens): %v", n, err)
		}
		if !slices.Equal(last, all[n-1]) {
			t.Errorf("prefix of %d tokens: max abs diff %.3e from the full pass, want bit-identical", n, maxAbsDiff(last, all[n-1]))
		}
	}
}

// TestQwen4FixtureSelectionBinds checks that the golden exercises the indexer's
// selection. The fixture selects 8 tokens (two blocks of 4): a query that has
// seen 12 or more tokens has three complete blocks and must leave one out. With
// the budget raised to 16 nothing is left out, so the logits of the 14-token
// prompt change, while those of an 11-token prefix (two complete blocks) do not.
func TestQwen4FixtureSelectionBinds(t *testing.T) {
	t.Parallel()
	prompt, _ := qwen4GoldenPrompt(t)
	src := filepath.Join("..", "testdata", qwen4Fixture)
	wide := writeQwen4Variant(t, func(cfg map[string]any) { cfg["indexer_budget"] = 16 }, nil)

	if a, b := qwen4LastLogits(t, src, prompt[:11]), qwen4LastLogits(t, wide, prompt[:11]); !slices.Equal(a, b) {
		t.Errorf("11 tokens: budget 8 and 16 differ by %.3e, want bit-identical (two complete blocks fit either budget)", maxAbsDiff(a, b))
	}
	for _, n := range []int{12, len(prompt)} {
		a, b := qwen4LastLogits(t, src, prompt[:n]), qwen4LastLogits(t, wide, prompt[:n])
		if d := maxAbsDiff(a, b); d < 1e-6 {
			t.Errorf("%d tokens: budget 8 and 16 differ by only %.3e: the budget of 8 does not bind", n, d)
		}
	}
}

// TestQwen4TextOnly checks that inputs the family does not implement are
// refused: M-RoPE positions whose streams differ, and embedding patches.
func TestQwen4TextOnly(t *testing.T) {
	t.Parallel()
	m, err := Load(filepath.Join("..", "testdata", qwen4Fixture))
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	ids := []int{1, 7, 42}

	if _, err := m.LastLogitsWithPositions(ids, [][3]int{{0, 0, 0}, {1, 0, 1}, {2, 2, 2}}); err == nil ||
		!strings.Contains(err.Error(), "only text positions are implemented for qwen4_moe") {
		t.Errorf("differing position streams: err = %v", err)
	}
	patch := EmbedPatch{Start: 1, Vectors: [][]float64{make([]float64, m.cfg.HiddenSize)}}
	if _, err := m.LastLogitsWithEmbeds(ids, nil, []EmbedPatch{patch}, nil); err == nil ||
		!strings.Contains(err.Error(), "embedding patches are not implemented for qwen4_moe") {
		t.Errorf("embedding patch: err = %v", err)
	}
	// Equal streams are text positions, whatever their values.
	shifted, err := m.LastLogitsWithPositions(ids, [][3]int{{5, 5, 5}, {6, 6, 6}, {7, 7, 7}})
	if err != nil {
		t.Fatalf("shifted text positions: %v", err)
	}
	plain, err := m.LastLogits(ids)
	if err != nil {
		t.Fatal(err)
	}
	// Three tokens fit in the tail of the first block, and RoPE scores depend on
	// position differences only, so a uniform shift changes nothing but rounding.
	if d := maxAbsDiff(shifted, plain); d > 1e-9 {
		t.Errorf("positions shifted by 5: max abs diff %.3e", d)
	}

	// The n-gram layer hashes token ids: embeddings alone are not enough for it,
	// and are enough for a stack without one.
	x, err := m.embed(ids)
	if err != nil {
		t.Fatal(err)
	}
	pos := defaultPositions(len(ids))
	if _, err := m.forwardHidden(x, nil, pos, nil, nil, 1, 1, time.Now(), nil); err == nil ||
		!strings.Contains(err.Error(), "hashes the token ids for its n-gram embedding: got 0 ids for 3 positions") {
		t.Errorf("embeddings without ids: err = %v", err)
	}
	noPLE, err := Load(writeQwen4Variant(t, func(cfg map[string]any) { cfg["ple_layer_ids"] = []int{} },
		func(ts []qwen4RawTensor) []qwen4RawTensor {
			return slices.DeleteFunc(ts, func(ts qwen4RawTensor) bool { return strings.Contains(ts.name, ".ple.") })
		}))
	if err != nil {
		t.Fatal(err)
	}
	defer noPLE.Close()
	if x, err = noPLE.embed(ids); err != nil {
		t.Fatal(err)
	}
	withoutIDs, err := noPLE.forwardHidden(x, nil, pos, nil, nil, 1, 1, time.Now(), nil)
	if err != nil {
		t.Fatalf("no n-gram layer, embeddings without ids: %v", err)
	}
	if x, err = noPLE.embed(ids); err != nil {
		t.Fatal(err)
	}
	withIDs, err := noPLE.forwardHidden(x, ids, pos, nil, nil, 1, 1, time.Now(), nil)
	if err != nil {
		t.Fatal(err)
	}
	if !reflect.DeepEqual(withoutIDs, withIDs) {
		t.Error("no n-gram layer: the hidden states depend on whether ids were passed")
	}
}

// TestQwen4LoadedAttentionEqualsCausal checks the indexed layer as the loader
// fills it: on a prompt the budget covers (8 tokens: two complete blocks, budget
// 8 at ratio 4) the selection is every earlier token, so the layer must equal
// the shared causal attention bit for bit, RoPE, QK norm and output gate included.
func TestQwen4LoadedAttentionEqualsCausal(t *testing.T) {
	t.Parallel()
	m, err := Load(filepath.Join("..", "testdata", qwen4Fixture))
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	layer := &m.layers[3]
	if layer.deltaNet != nil || layer.qwen4.indexer == nil {
		t.Fatal("fixture layer 3 is not an indexed attention layer")
	}
	const seqLen = 8
	h, err := m.embed([]int{1, 7, 42, 100, 5, 200, 2, 13})
	if err != nil {
		t.Fatal(err)
	}
	positions := defaultPositions(seqLen)
	got := m.qwen4Attention(layer, h, positions)
	want, _, _ := m.attention(layer, h, positions, nil, nil, nil)
	for pos := range want {
		if !slices.Equal(got[pos], want[pos]) {
			t.Errorf("pos %d: max abs diff %.3e from causal attention, want bit-identical", pos, maxAbsDiff(got[pos], want[pos]))
		}
	}
	// Without RoPE the same layer gives something else, so the comparison sees it.
	noRoPE := *layer
	noRoPE.useRoPE = false
	other, _, _ := m.attention(&noRoPE, h, positions, nil, nil, nil)
	if slices.Equal(other[seqLen-1], want[seqLen-1]) {
		t.Error("causal attention without RoPE equals the one with it: the comparison is blind to RoPE")
	}
}

// TestQwen4Progress checks that the layer callback counts the layers from one.
func TestQwen4Progress(t *testing.T) {
	t.Parallel()
	m, err := Load(filepath.Join("..", "testdata", qwen4Fixture))
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	var got [][2]int
	if _, err := m.LastLogitsWithProgress([]int{1, 7, 42}, func(p Progress) {
		if p.Kind == ProgressLayer {
			got = append(got, [2]int{p.Layer, p.TotalLayers})
		}
	}); err != nil {
		t.Fatal(err)
	}
	if want := [][2]int{{1, 4}, {2, 4}, {3, 4}, {4, 4}}; !reflect.DeepEqual(got, want) {
		t.Errorf("layer progress = %v, want %v", got, want)
	}
}
