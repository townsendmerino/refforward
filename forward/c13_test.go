package forward

import (
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/townsendmerino/refforward/safetensors"
)

// c13Anchors lists the C13 sparse MoE decoder anchors. The goldens are Hugging
// Face transformers outputs on the committed random-weight fixtures
// (docs/anchors.md, "C13 sparse MoE decoder goldens").
var c13Anchors = []c12Anchor{
	{"granitemoe-tiny", "granitemoe-tiny", "granitemoe_tiny_text_golden.json", 1e-5},
	{"olmoe-tiny", "olmoe-tiny", "olmoe_tiny_text_golden.json", 1e-5},
	{"dots1-tiny", "dots1-tiny", "dots1_tiny_text_golden.json", 1e-5},
	{"hunyuan-moe-tiny", "hunyuan-moe-tiny", "hunyuan_v1_moe_tiny_text_golden.json", 1e-5},
}

// TestAnchorC13Tiny reproduces each C13 golden: the argmax, the greedy
// continuation, and the last-token logits within the anchor's bar.
func TestAnchorC13Tiny(t *testing.T) {
	t.Parallel()
	runTinyAnchors(t, c13Anchors)
}

// TestHunYuanMoEPerExpertLayout checks the two checkpoint layouts of HunYuan
// MoE experts against each other: the stacked gate_up_proj/down_proj tensors of
// the committed fixture, and one gate_proj/up_proj/down_proj module per expert,
// which is what transformers writes with save_pretrained. The same weights must
// give bit-identical logits.
func TestHunYuanMoEPerExpertLayout(t *testing.T) {
	t.Parallel()
	src := filepath.Join("..", "testdata", "hunyuan-moe-tiny")
	store, err := safetensors.OpenDir(src)
	if err != nil {
		t.Fatalf("OpenDir: %v", err)
	}
	defer store.Close()

	f32 := func(v []float64) []float32 {
		out := make([]float32, len(v))
		for i, x := range v {
			out[i] = float32(x)
		}
		return out
	}
	var tensors []c6SynthTensor
	split := 0
	for _, name := range store.Names() {
		tn, err := store.Read(name)
		if err != nil {
			t.Fatalf("Read %s: %v", name, err)
		}
		pfx, isGateUp := strings.CutSuffix(name, "mlp.experts.gate_up_proj")
		dpfx, isDown := strings.CutSuffix(name, "mlp.experts.down_proj")
		switch {
		case isGateUp: // [nExp, 2*inter, hidden]: gate rows, then up rows
			nExp, inter, hidden := tn.Shape[0], tn.Shape[1]/2, tn.Shape[2]
			for e := range nExp {
				block := tn.Data[e*2*inter*hidden : (e+1)*2*inter*hidden]
				ep := fmt.Sprintf("%smlp.experts.%d.", pfx, e)
				tensors = append(tensors,
					c6SynthTensor{ep + "gate_proj.weight", []int{inter, hidden}, f32(block[:inter*hidden])},
					c6SynthTensor{ep + "up_proj.weight", []int{inter, hidden}, f32(block[inter*hidden:])})
			}
			split++
		case isDown: // [nExp, hidden, inter]
			nExp, hidden, inter := tn.Shape[0], tn.Shape[1], tn.Shape[2]
			for e := range nExp {
				ep := fmt.Sprintf("%smlp.experts.%d.", dpfx, e)
				tensors = append(tensors, c6SynthTensor{ep + "down_proj.weight", []int{hidden, inter}, f32(tn.Data[e*hidden*inter : (e+1)*hidden*inter])})
			}
			split++
		default:
			tensors = append(tensors, c6SynthTensor{name, tn.Shape, f32(tn.Data)})
		}
	}
	if split != 4 {
		t.Fatalf("split %d stacked expert tensors, want 4 (two layers)", split)
	}

	dir := t.TempDir()
	cfgBytes, err := os.ReadFile(filepath.Join(src, "config.json"))
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, "config.json"), cfgBytes, 0o644); err != nil {
		t.Fatal(err)
	}
	writeSynthSafetensorsFile(t, filepath.Join(dir, "model.safetensors"), tensors)

	prompt := []int{11, 42, 7, 200, 3, 99}
	var logits [2][]float64
	var conts [2][]int
	for i, ckpt := range []string{src, dir} {
		model, err := Load(ckpt)
		if err != nil {
			t.Fatalf("Load %s: %v", ckpt, err)
		}
		logits[i], conts[i], err = model.GreedyContinue(prompt, 4)
		model.Close()
		if err != nil {
			t.Fatalf("GreedyContinue %s: %v", ckpt, err)
		}
	}
	if !slices.Equal(logits[0], logits[1]) || !slices.Equal(conts[0], conts[1]) {
		t.Errorf("per-expert layout differs from the stacked layout: max abs diff %.3e, continuations %v vs %v",
			maxAbsDiff(logits[0], logits[1]), conts[0], conts[1])
	}
}
