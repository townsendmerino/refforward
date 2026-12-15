package forward

import "testing"

// TestAnchorNanbeigeTiny reproduces the Nanbeige/Nanbeige4.3-3B modeling_nanbeige.py
// float64 anchor golden (testdata/anchor_nanbeige.py, num_loops=2, skip_loop_final_norm=false).
func TestAnchorNanbeigeTiny(t *testing.T) {
	t.Parallel()
	runTinyAnchors(t, []c12Anchor{
		{"nanbeige-tiny", "nanbeige-tiny", "nanbeige_tiny_text_golden.json", 1e-6},
	})
}
