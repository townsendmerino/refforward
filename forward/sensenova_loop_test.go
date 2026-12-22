package forward

import (
	"path/filepath"
	"testing"
)

func TestAnchorSenseNovaLoopTiny(t *testing.T) {
	t.Parallel()
	runTextAnchor(
		t,
		"sensenova-loop-tiny",
		filepath.Join("..", "testdata", "sensenova-loop-tiny"),
		filepath.Join("..", "testdata", "sensenova_loop_tiny_text_golden.json"),
	)
}
