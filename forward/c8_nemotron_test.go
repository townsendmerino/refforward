package forward

import (
	"path/filepath"
	"testing"
)

func TestAnchorNemotronTiny(t *testing.T) {
	t.Parallel()
	runTextAnchor(
		t,
		"nemotron-tiny",
		filepath.Join("..", "testdata", "nemotron-tiny"),
		filepath.Join("..", "testdata", "nemotron_tiny_text_golden.json"),
	)
}

func TestAnchorNemotron3NanoTiny(t *testing.T) {
	t.Parallel()
	runTextAnchor(
		t,
		"nemotron3nano-tiny",
		filepath.Join("..", "testdata", "nemotron3nano-tiny"),
		filepath.Join("..", "testdata", "nemotron3nano_tiny_text_golden.json"),
	)
}
