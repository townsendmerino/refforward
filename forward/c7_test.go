package forward

import (
	"path/filepath"
	"testing"
)

func TestAnchorDeepSeekTiny(t *testing.T) {
	t.Parallel()
	runTextAnchor(
		t,
		"deepseek-tiny",
		filepath.Join("..", "testdata", "deepseek-tiny"),
		filepath.Join("..", "testdata", "deepseek_tiny_text_golden.json"),
	)
}

func TestAnchorKimiTiny(t *testing.T) {
	t.Parallel()
	ckptDir := requireGoinferFixtureDir(t, "kimi-tiny")
	runTextAnchor(
		t,
		"kimi-tiny",
		ckptDir,
		filepath.Join("..", "testdata", "kimi_tiny_text_golden.json"),
	)
}
