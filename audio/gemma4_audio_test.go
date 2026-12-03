package audio

import (
	"compress/gzip"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"testing"
)

type gemma4AudioGolden struct {
	Transformers string      `json:"transformers"`
	Torch        string      `json:"torch"`
	AttnImpl     string      `json:"attn_implementation"`
	TValid       int         `json:"t_valid"`
	Features     []float64   `json:"features"`
	NSoft        int         `json:"n_soft"`
	Sub          []float64   `json:"sub"`
	Blocks       [][]float64 `json:"blocks"`
	Tower        []float64   `json:"tower"`
	Embed        []float64   `json:"embed"`
}

func readGemma4AudioGolden(t *testing.T, path string) gemma4AudioGolden {
	t.Helper()
	f, err := os.Open(path)
	if err != nil {
		t.Fatalf("open %s: %v", path, err)
	}
	defer f.Close()
	gz, err := gzip.NewReader(f)
	if err != nil {
		t.Fatalf("gzip reader %s: %v", path, err)
	}
	defer gz.Close()
	var g gemma4AudioGolden
	if err := json.NewDecoder(gz).Decode(&g); err != nil {
		t.Fatalf("decode %s: %v", path, err)
	}
	return g
}

func TestAnchorGemma4AudioTiny(t *testing.T) {
	t.Parallel()
	dir := filepath.Join("..", "testdata", "gemma4-audio-tiny")
	m, err := LoadGemma4Audio(dir)
	if err != nil {
		t.Fatalf("LoadGemma4Audio: %v", err)
	}
	defer m.Close()

	g := readGemma4AudioGolden(t, filepath.Join(dir, "golden.json.gz"))
	cfg := m.Config()
	if g.TValid <= 0 || len(g.Features)%g.TValid != 0 {
		t.Fatalf("invalid golden features len=%d for t_valid=%d", len(g.Features), g.TValid)
	}
	melBins := len(g.Features) / g.TValid
	feats := reshape2D(g.Features, g.TValid, melBins)
	mask := make([]bool, g.TValid)
	for i := range mask {
		mask[i] = true
	}

	stages, err := m.EncodeStages(feats, mask)
	if err != nil {
		t.Fatalf("EncodeStages: %v", err)
	}
	if len(stages.Tower) != g.NSoft {
		t.Fatalf("n_soft = %d, want %d", len(stages.Tower), g.NSoft)
	}
	if len(stages.Blocks) != len(g.Blocks) || len(stages.Blocks) != cfg.NumHiddenLayers {
		t.Fatalf("blocks = %d, golden = %d, config = %d", len(stages.Blocks), len(g.Blocks), cfg.NumHiddenLayers)
	}
	embed, err := m.Embed(stages.Tower)
	if err != nil {
		t.Fatalf("Embed: %v", err)
	}

	const (
		minCos  = 0.99999
		maxDiff = 1e-5
	)
	checkStage := func(name string, got2D [][]float64, want []float64) {
		t.Helper()
		got := flatten2D(got2D)
		if len(got) != len(want) {
			t.Fatalf("%s len = %d, want %d", name, len(got), len(want))
		}
		cos := cosine(got, want)
		diff := maxAbsDiff(got, want)
		t.Logf("gemma4-audio-tiny %-6s: cosine=%.12f max_abs_diff=%.3e", name, cos, diff)
		if cos < minCos {
			t.Errorf("%s cosine = %.12f < %.5f (max=%.3e)", name, cos, minCos, diff)
		}
		if diff > maxDiff {
			t.Errorf("%s max_abs_diff = %.3e > %.0e (cos=%.12f)", name, diff, maxDiff, cos)
		}
	}

	checkStage("sub", stages.Sub, g.Sub)
	for i := range stages.Blocks {
		checkStage(fmt.Sprintf("block%d", i), stages.Blocks[i], g.Blocks[i])
	}
	checkStage("tower", stages.Tower, g.Tower)
	checkStage("embed", embed, g.Embed)

	// Right-padding with masked-out frames must produce bit-identical valid rows.
	const padFrames = 17
	paddedFeats := make([][]float64, g.TValid+padFrames)
	copy(paddedFeats, feats)
	for i := g.TValid; i < len(paddedFeats); i++ {
		row := make([]float64, melBins)
		for j := range row {
			row[j] = 123.45 + float64(j)
		}
		paddedFeats[i] = row
	}
	paddedMask := make([]bool, g.TValid+padFrames)
	copy(paddedMask, mask)
	padTower, padEmbed, padOutMask, err := m.EncodeAndEmbed(paddedFeats, paddedMask)
	if err != nil {
		t.Fatalf("EncodeAndEmbed(padded): %v", err)
	}
	validCount := 0
	for i, v := range padOutMask {
		if v {
			validCount++
		}
		if i < g.NSoft && !v {
			t.Fatalf("padded outputMask[%d] = false, want true", i)
		}
		if i >= g.NSoft && v {
			t.Fatalf("padded outputMask[%d] = true, want false", i)
		}
	}
	if validCount != g.NSoft {
		t.Fatalf("padded validCount = %d, want %d", validCount, g.NSoft)
	}
	if d := maxAbsDiff(flatten2D(padTower[:g.NSoft]), flatten2D(stages.Tower)); d != 0 {
		t.Errorf("padded tower valid rows differ from unpadded by %.3e", d)
	}
	if d := maxAbsDiff(flatten2D(padEmbed[:g.NSoft]), flatten2D(embed)); d != 0 {
		t.Errorf("padded embed valid rows differ from unpadded by %.3e", d)
	}
}
