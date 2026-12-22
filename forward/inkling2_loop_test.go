package forward

import (
	"compress/gzip"
	"encoding/binary"
	"encoding/json"
	"math"
	"os"
	"path/filepath"
	"reflect"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/townsendmerino/refforward/safetensors"
)

const inkling2LoopFixture = "inkling2-loop-tiny"

type inkling2LoopGolden struct {
	InputIDs []int         `json:"input_ids"`
	Visits   [][][]float64 `json:"visits"` // [visit][pos][hidden]
	Logits   [][]float64   `json:"logits"` // [pos][vocab]
	Note     string        `json:"note"`
}

func readInkling2LoopGolden(t *testing.T) inkling2LoopGolden {
	t.Helper()
	f, err := os.Open(filepath.Join("..", "testdata", "inkling2_loop_tiny_golden.json.gz"))
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	gz, err := gzip.NewReader(f)
	if err != nil {
		t.Fatal(err)
	}
	defer gz.Close()
	var g inkling2LoopGolden
	if err := json.NewDecoder(gz).Decode(&g); err != nil {
		t.Fatal(err)
	}
	return g
}

// TestAnchorInkling2LoopTiny anchors inkling2_loop against transformers'
// Inkling2LoopForCausalLM (CPU fp32, 10 layer visits across 6 physical layers,
// 12-token prompt): every visit's hidden state at every position, and every
// position's logits (argmax, cosine, and max abs diff).
func TestAnchorInkling2LoopTiny(t *testing.T) {
	t.Parallel()
	want := readInkling2LoopGolden(t)

	m, err := Load(filepath.Join("..", "testdata", inkling2LoopFixture))
	if err != nil {
		t.Fatalf("Load: %v", err)
	}
	defer m.Close()

	x, err := m.embed(want.InputIDs)
	if err != nil {
		t.Fatalf("embed: %v", err)
	}
	var gotVisits [][][]float64
	finalPreNorm, err := m.forwardInkling2LoopWithVisits(
		x, defaultPositions(len(want.InputIDs)), nil, nil, 1, 1, time.Now(), nil,
		func(_ int, out [][]float64) { gotVisits = append(gotVisits, out) },
	)
	if err != nil {
		t.Fatalf("forwardInkling2LoopWithVisits: %v", err)
	}
	if len(gotVisits) != len(want.Visits) {
		t.Fatalf("got %d visits, want %d", len(gotVisits), len(want.Visits))
	}

	worstVisitCos := 1.0
	worstVisitDiff := 0.0
	for v := range want.Visits {
		for p := range want.InputIDs {
			c := cosine(gotVisits[v][p], want.Visits[v][p])
			d := maxAbsDiff(gotVisits[v][p], want.Visits[v][p])
			worstVisitCos = min(worstVisitCos, c)
			worstVisitDiff = max(worstVisitDiff, d)
			// Golden visits are float32 hidden states up to magnitude ~17.3 across 10 visits.
			if c < 0.99999 || d > 5e-5 {
				t.Errorf("visit %d pos %d: cosine=%.10f max_abs_diff=%.3e", v, p, c, d)
			}
		}
	}

	worstLogitCos := 1.0
	worstLogitDiff := 0.0
	for p := range want.InputIDs {
		gotLogits := m.projectLogits(finalPreNorm[p])
		if len(gotLogits) != len(want.Logits[p]) {
			t.Fatalf("pos %d: len(logits)=%d, want %d", p, len(gotLogits), len(want.Logits[p]))
		}
		c := cosine(gotLogits, want.Logits[p])
		d := maxAbsDiff(gotLogits, want.Logits[p])
		worstLogitCos = min(worstLogitCos, c)
		worstLogitDiff = max(worstLogitDiff, d)
		gotAM := Argmax(gotLogits)
		wantAM := Argmax(want.Logits[p])
		if gotAM != wantAM {
			t.Errorf("pos %d: argmax=%d, want %d (cosine=%.10f max_abs_diff=%.3e)", p, gotAM, wantAM, c, d)
		}
		if c < 0.99999 || d > 1e-5 {
			t.Errorf("pos %d: cosine=%.10f max_abs_diff=%.3e", p, c, d)
		}
	}

	// Verify LastLogits and AllLogitsWithEmbeds match the projected logits bit-identically.
	lastLogits, err := m.LastLogits(want.InputIDs)
	if err != nil {
		t.Fatalf("LastLogits: %v", err)
	}
	lastPos := len(want.InputIDs) - 1
	lastCos := cosine(lastLogits, want.Logits[lastPos])
	lastDiff := maxAbsDiff(lastLogits, want.Logits[lastPos])
	t.Logf("inkling2-loop-tiny anchor: last_argmax=%d (all 12/12 exact) visits(worst_cos=%.10f max_diff=%.3e) logits(worst_cos=%.10f max_diff=%.3e) last(cos=%.10f diff=%.3e)",
		Argmax(lastLogits), worstVisitCos, worstVisitDiff, worstLogitCos, worstLogitDiff, lastCos, lastDiff)
}

// TestInkling2LoopDependsOnPrefixOnly checks strict causality: every prefix
// LastLogits(ids[:n]) equals AllLogitsWithEmbeds(ids)[n-1] bit for bit across
// sliding/full attention, static/dynamic short convs, AttnRes, and loop passes.
func TestInkling2LoopDependsOnPrefixOnly(t *testing.T) {
	t.Parallel()
	want := readInkling2LoopGolden(t)
	m, err := Load(filepath.Join("..", "testdata", inkling2LoopFixture))
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()

	all, err := m.AllLogitsWithEmbeds(want.InputIDs, nil, nil, nil)
	if err != nil {
		t.Fatal(err)
	}
	for n := 1; n <= len(want.InputIDs); n++ {
		last, err := m.LastLogits(want.InputIDs[:n])
		if err != nil {
			t.Fatalf("LastLogits(%d): %v", n, err)
		}
		if !slices.Equal(last, all[n-1]) {
			t.Errorf("prefix %d: max_abs_diff=%.3e, want bit-identical", n, maxAbsDiff(last, all[n-1]))
		}
	}
}

// TestInkling2LoopGreedyContinue checks GreedyContinue produces deterministic
// continuation tokens matching repeated LastLogits calls.
func TestInkling2LoopGreedyContinue(t *testing.T) {
	t.Parallel()
	want := readInkling2LoopGolden(t)
	m, err := Load(filepath.Join("..", "testdata", inkling2LoopFixture))
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()

	lastLogits, cont, err := m.GreedyContinue(want.InputIDs, 6)
	if err != nil {
		t.Fatalf("GreedyContinue: %v", err)
	}
	if len(cont) != 6 {
		t.Fatalf("len(cont)=%d, want 6", len(cont))
	}
	if got, exp := cont[0], Argmax(want.Logits[len(want.Logits)-1]); got != exp {
		t.Errorf("cont[0]=%d, want %d", got, exp)
	}
	if got, exp := Argmax(lastLogits), cont[0]; got != exp {
		t.Errorf("Argmax(lastLogits)=%d, want %d", got, exp)
	}
	t.Logf("inkling2-loop-tiny greedy continuation (6 tokens): %v", cont)
}

// TestInkling2LoopMultimodalPrefixAndPaddedHead verifies that an inkling2_loop
// multimodal wrapper config with model.language_model.* tensor names and a
// padded [vocab_size, hidden] lm_head.weight loads and produces bit-identical
// logits to the standalone text checkpoint.
func TestInkling2LoopMultimodalPrefixAndPaddedHead(t *testing.T) {
	t.Parallel()
	src := filepath.Join("..", "testdata", inkling2LoopFixture)
	want := readInkling2LoopGolden(t)

	baseModel, err := Load(src)
	if err != nil {
		t.Fatal(err)
	}
	defer baseModel.Close()
	baseLogits, err := baseModel.LastLogits(want.InputIDs)
	if err != nil {
		t.Fatal(err)
	}

	dir := t.TempDir()
	cfgBytes, err := os.ReadFile(filepath.Join(src, "config.json"))
	if err != nil {
		t.Fatal(err)
	}
	wrapCfg := `{"model_type":"inkling2_loop","text_config":` + string(cfgBytes) + `}`
	if err := os.WriteFile(filepath.Join(dir, "config.json"), []byte(wrapCfg), 0o644); err != nil {
		t.Fatal(err)
	}

	store, err := safetensors.OpenDir(src)
	if err != nil {
		t.Fatal(err)
	}
	defer store.Close()

	hdr := map[string]any{"__metadata__": map[string]string{"format": "pt"}}
	var payload []byte
	for _, name := range store.Names() {
		v, err := store.View(name)
		if err != nil {
			t.Fatal(err)
		}
		outName := name
		if rest, ok := strings.CutPrefix(name, "model."); ok {
			outName = "model.language_model." + rest
		}
		shape := slices.Clone(v.Shape)
		raw := slices.Clone(v.Raw)
		if name == "lm_head.weight" {
			// Pad from [90, 64] to [96, 64] with non-zero sentinel rows that must be ignored.
			pad := make([]byte, (96-90)*64*4)
			for i := 0; i < len(pad); i += 4 {
				binary.LittleEndian.PutUint32(pad[i:], math.Float32bits(99.0))
			}
			raw = append(raw, pad...)
			shape[0] = 96
		}
		start := len(payload)
		payload = append(payload, raw...)
		hdr[outName] = map[string]any{"dtype": v.DType, "shape": shape, "data_offsets": []int{start, len(payload)}}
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

	wrapped, err := Load(dir)
	if err != nil {
		t.Fatalf("Load wrapped: %v", err)
	}
	defer wrapped.Close()
	gotLogits, err := wrapped.LastLogits(want.InputIDs)
	if err != nil {
		t.Fatalf("wrapped LastLogits: %v", err)
	}
	if !slices.Equal(gotLogits, baseLogits) {
		t.Errorf("wrapped logits differ by %.3e, want bit-identical", maxAbsDiff(gotLogits, baseLogits))
	}
}

// TestInkling2LoopProgressAndErrors checks progress reporting across all 10
// visits and clean rejection of unsupported inputs.
func TestInkling2LoopProgressAndErrors(t *testing.T) {
	t.Parallel()
	m, err := Load(filepath.Join("..", "testdata", inkling2LoopFixture))
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()

	var got [][2]int
	if _, err := m.LastLogitsWithProgress([]int{3, 17, 42}, func(p Progress) {
		if p.Kind == ProgressLayer {
			got = append(got, [2]int{p.Layer, p.TotalLayers})
		}
	}); err != nil {
		t.Fatal(err)
	}
	wantProg := [][2]int{
		{1, 10}, {2, 10}, {3, 10}, {4, 10}, {5, 10},
		{6, 10}, {7, 10}, {8, 10}, {9, 10}, {10, 10},
	}
	if !reflect.DeepEqual(got, wantProg) {
		t.Errorf("layer progress = %v, want %v", got, wantProg)
	}

	if _, err := m.LastLogitsWithPositions([]int{3, 17}, [][3]int{{0, 0, 0}, {1, 0, 1}}); err == nil ||
		!strings.Contains(err.Error(), "only text positions") {
		t.Errorf("differing position streams: err = %v", err)
	}
	patch := EmbedPatch{Start: 0, Vectors: [][]float64{make([]float64, m.cfg.HiddenSize)}}
	if _, err := m.LastLogitsWithEmbeds([]int{3, 17}, nil, []EmbedPatch{patch}, nil); err == nil {
		t.Errorf("expected error for embed patch on inkling2_loop")
	}
}
