package forward

import "testing"

// TestAnchorMiniCPM5MoeTiny reproduces the Hugging Face transformers 5.27.1
// float64 anchor golden (testdata/anchor_minicpm5_moe.py) for minicpm5_moe.
func TestAnchorMiniCPM5MoeTiny(t *testing.T) {
	t.Parallel()
	runTinyAnchors(t, []c12Anchor{
		{"minicpm5-moe-tiny", "minicpm5-moe-tiny", "minicpm5_moe_tiny_text_golden.json", 1e-6},
	})
}
