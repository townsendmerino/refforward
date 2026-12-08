package forward

import (
	"encoding/json"
	"os"
	"path/filepath"
	"slices"
	"testing"
)

// c12Anchor names one C12 tiny fixture, its Hugging Face golden, and the
// largest last-token logit difference its anchor allows.
type c12Anchor struct {
	label   string
	ckpt    string
	golden  string
	maxDiff float64
}

// c12Anchors lists the C12 dense decoder anchors. The goldens are Hugging Face
// transformers outputs on the committed random-weight fixtures (docs/anchors.md,
// "C12 dense decoder goldens"). Their logits carry float32 precision, so the
// float64 forward agrees with them to about 1e-7; the bar is 1e-5, the same as
// the other tiny anchors.
var c12Anchors = []c12Anchor{
	{"arcee-tiny", "arcee-tiny", "arcee_tiny_text_golden.json", 1e-5},
	{"seed-oss-tiny", "seed-oss-tiny", "seed_oss_tiny_text_golden.json", 1e-5},
	{"ernie4-5-tiny", "ernie4-5-tiny", "ernie4_5_tiny_text_golden.json", 1e-5},
	{"helium-tiny", "helium-tiny", "helium_tiny_text_golden.json", 1e-5},
	{"glm1-tiny", "glm1-tiny", "glm1_tiny_text_golden.json", 1e-5},
	{"glm4-tiny", "glm4-tiny", "glm4_tiny_text_golden.json", 1e-5},
	{"stablelm-tiny", "stablelm-tiny", "stablelm_tiny_text_golden.json", 1e-5},
	{"olmo-tiny", "olmo-tiny", "olmo_tiny_text_golden.json", 1e-5},
	{"olmo2-tiny", "olmo2-tiny", "olmo2_tiny_text_golden.json", 1e-5},
	{"exaone4-tiny", "exaone4-tiny", "exaone4_tiny_text_golden.json", 1e-5},
	{"hunyuan-dense-tiny", "hunyuan-dense-tiny", "hunyuan_v1_dense_tiny_text_golden.json", 1e-5},
	{"starcoder2-tiny", "starcoder2-tiny", "starcoder2_tiny_text_golden.json", 1e-5},
	{"gpt-bigcode-tiny", "gpt-bigcode-tiny", "gpt_bigcode_tiny_text_golden.json", 1e-5},
	{"qwen1-tiny", "qwen1-tiny", "qwen1_tiny_text_golden.json", 1e-5},
	{"aion-instruct-tiny", "aion-instruct-tiny", "aion_instruct_tiny_text_golden.json", 1e-5},
}

// TestAnchorC12Tiny reproduces each C12 golden: the argmax, the greedy
// continuation, and the last-token logits within the anchor's bar.
func TestAnchorC12Tiny(t *testing.T) {
	t.Parallel()
	runTinyAnchors(t, c12Anchors)
}

// runTinyAnchors checks each anchor's argmax, greedy continuation, and
// last-token logits against its golden.
func runTinyAnchors(t *testing.T, anchors []c12Anchor) {
	for _, a := range anchors {
		t.Run(a.label, func(t *testing.T) {
			t.Parallel()
			raw, err := os.ReadFile(filepath.Join("..", "testdata", a.golden))
			if err != nil {
				t.Fatalf("read golden: %v", err)
			}
			var want anchorGolden
			if err := json.Unmarshal(raw, &want); err != nil {
				t.Fatalf("parse golden: %v", err)
			}
			model, err := Load(filepath.Join("..", "testdata", a.ckpt))
			if err != nil {
				t.Fatalf("Load: %v", err)
			}
			defer model.Close()

			// Some of these goldens omit n_new; the continuation's own length is the count.
			gotLogits, gotCont, err := model.GreedyContinue(want.PromptIDs, len(want.ContinuationIDs))
			if err != nil {
				t.Fatalf("GreedyContinue: %v", err)
			}
			if len(gotLogits) != len(want.LastLogits) {
				t.Fatalf("len(logits) = %d, want %d", len(gotLogits), len(want.LastLogits))
			}
			cos := cosine(gotLogits, want.LastLogits)
			diff := maxAbsDiff(gotLogits, want.LastLogits)
			t.Logf("%s anchor: argmax=%d cont=%v cosine=%.10f max_abs_diff=%.3e", a.label, Argmax(gotLogits), gotCont, cos, diff)
			if got := Argmax(gotLogits); got != want.Argmax {
				t.Errorf("argmax = %d, want %d", got, want.Argmax)
			}
			if !slices.Equal(gotCont, want.ContinuationIDs) {
				t.Errorf("continuation_ids = %v, want %v", gotCont, want.ContinuationIDs)
			}
			if cos < 0.99999 {
				t.Errorf("cosine(last_logits) = %.10f < 0.99999", cos)
			}
			if diff > a.maxDiff {
				t.Errorf("max_abs_diff(last_logits) = %.3e > %.0e", diff, a.maxDiff)
			}
		})
	}
}
