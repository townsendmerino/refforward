package forward

import "testing"

// TestAnchorMuseGlimmerTiny reproduces the Hugging Face transformers 5.27.1
// float64 anchor golden (testdata/anchor_muse_glimmer.py) for muse_glimmer.
func TestAnchorMuseGlimmerTiny(t *testing.T) {
	t.Parallel()
	runTinyAnchors(t, []c12Anchor{
		{"muse-glimmer-tiny", "muse-glimmer-tiny", "muse_glimmer_tiny_text_golden.json", 1e-6},
	})
}
