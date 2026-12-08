package forward

import "testing"

// c14Anchors lists the C14 olmicro anchor. The golden is the upstream modeling
// code's output on the committed random-weight fixture (docs/anchors.md,
// "C14 olmicro").
var c14Anchors = []c12Anchor{
	{"olmicro-tiny", "olmicro-tiny", "olmicro_tiny_text_golden.json", 1e-5},
}

// TestAnchorC14Tiny reproduces the olmicro golden: the argmax, the greedy
// continuation, and the last-token logits within the anchor's bar.
func TestAnchorC14Tiny(t *testing.T) {
	t.Parallel()
	runTinyAnchors(t, c14Anchors)
}
