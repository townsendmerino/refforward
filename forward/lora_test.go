package forward

import (
	"math"
	"path/filepath"
	"testing"

	"github.com/townsendmerino/refforward/safetensors"
)

func TestAllHiddenAndLMHeadRow(t *testing.T) {
	t.Parallel()
	m, err := Load(filepath.Join("..", "testdata", "qwen3_5-tiny-normw"))
	if err != nil {
		t.Fatalf("Load(qwen3_5-tiny-normw): %v", err)
	}
	defer m.Close()

	ids := []int{216, 77, 204, 47, 108, 220}
	allH, err := m.AllHidden(ids)
	if err != nil {
		t.Fatalf("AllHidden: %v", err)
	}
	if len(allH) != len(ids) {
		t.Fatalf("len(allH) = %d, want %d", len(allH), len(ids))
	}
	lastLogits, err := m.LastLogits(ids)
	if err != nil {
		t.Fatalf("LastLogits: %v", err)
	}
	lastH := allH[len(allH)-1]
	for tok := range 8 {
		row, err := m.LMHeadRow(tok)
		if err != nil {
			t.Fatalf("LMHeadRow(%d): %v", tok, err)
		}
		got := dot(lastH, row)
		if diff := math.Abs(got - lastLogits[tok]); diff > 1e-12 {
			t.Errorf("tok %d: dot(lastHidden, lmHeadRow) = %g, LastLogits = %g (diff %.3e)", tok, got, lastLogits[tok], diff)
		}
	}
	if _, err := m.LMHeadRow(-1); err == nil {
		t.Error("LMHeadRow(-1): expected error, got nil")
	}
	if _, err := m.LMHeadRow(m.Config().VocabSize); err == nil {
		t.Error("LMHeadRow(vocab): expected error, got nil")
	}
}

func TestApplyLoRAMovesHiddenAndRejectsBadModules(t *testing.T) {
	t.Parallel()
	ckpt := filepath.Join("..", "testdata", "qwen3_5-tiny")
	base, err := Load(ckpt)
	if err != nil {
		t.Fatalf("Load(base): %v", err)
	}
	defer base.Close()

	adapted, err := Load(ckpt)
	if err != nil {
		t.Fatalf("Load(adapted): %v", err)
	}
	defer adapted.Close()

	adStore, err := safetensors.OpenFile(filepath.Join("..", "testdata", "jev-tiny", "adapter", "adapter_model.safetensors"))
	if err != nil {
		t.Fatalf("open adapter_model.safetensors: %v", err)
	}
	defer adStore.Close()

	aViews := make(map[string]safetensors.View)
	bViews := make(map[string]safetensors.View)
	for _, name := range adStore.Names() {
		v, err := adStore.View(name)
		if err != nil {
			t.Fatal(err)
		}
		const sufA, sufB = ".lora_A.weight", ".lora_B.weight"
		if len(name) > len(sufA) && name[len(name)-len(sufA):] == sufA {
			aViews[name[:len(name)-len(sufA)]] = v
		} else if len(name) > len(sufB) && name[len(name)-len(sufB):] == sufB {
			bViews[name[:len(name)-len(sufB)]] = v
		}
	}
	var mods []LoRAModule
	for k, a := range aViews {
		mods = append(mods, LoRAModule{Name: k, Scale: 2.0, A: a, B: bViews[k]})
	}
	if err := adapted.ApplyLoRA(mods); err != nil {
		t.Fatalf("ApplyLoRA: %v", err)
	}

	ids := []int{141, 3, 155, 214, 211, 24, 251}
	hBase, err := base.AllHidden(ids)
	if err != nil {
		t.Fatalf("base.AllHidden: %v", err)
	}
	hAd, err := adapted.AllHidden(ids)
	if err != nil {
		t.Fatalf("adapted.AllHidden: %v", err)
	}
	var maxDiff float64
	for d := range hBase[len(ids)-1] {
		maxDiff = max(maxDiff, math.Abs(hBase[len(ids)-1][d]-hAd[len(ids)-1][d]))
	}
	if maxDiff < 1e-3 {
		t.Fatalf("LoRA did not move last hidden state (maxDiff = %.3e)", maxDiff)
	}

	// Duplicate attachment must fail.
	if err := adapted.ApplyLoRA(mods[:1]); err == nil {
		t.Error("second ApplyLoRA on same module: expected error, got nil")
	}
	// Unknown target projection must fail.
	bad := mods[0]
	bad.Name = "base_model.model.model.layers.0.mlp.nonexistent"
	if err := base.ApplyLoRA([]LoRAModule{bad}); err == nil {
		t.Error("ApplyLoRA on unknown projection: expected error, got nil")
	}
}

// TestApplyLoRARejectsUnusedProjectionAndIsAtomic verifies that:
//  1. attaching self_attn.* to a DeltaNet layer fails (projection is unused), and
//  2. ApplyLoRA is atomic: if a later module in the batch fails, earlier modules
//     are not left attached on the model.
func TestApplyLoRARejectsUnusedProjectionAndIsAtomic(t *testing.T) {
	t.Parallel()
	ckpt := filepath.Join("..", "testdata", "qwen3_5-tiny")
	base, err := Load(ckpt)
	if err != nil {
		t.Fatalf("Load(base): %v", err)
	}
	defer base.Close()

	cand, err := Load(ckpt)
	if err != nil {
		t.Fatalf("Load(cand): %v", err)
	}
	defer cand.Close()

	adStore, err := safetensors.OpenFile(filepath.Join("..", "testdata", "jev-tiny", "adapter", "adapter_model.safetensors"))
	if err != nil {
		t.Fatalf("open adapter: %v", err)
	}
	defer adStore.Close()

	// Find a valid self_attn.q_proj LoRA from the full-attention layer (layer 3)
	// and a valid mlp.gate_proj LoRA from layer 0.
	var validQProj, validGate LoRAModule
	for _, name := range adStore.Names() {
		const sufA = ".lora_A.weight"
		if len(name) <= len(sufA) || name[len(name)-len(sufA):] != sufA {
			continue
		}
		key := name[:len(name)-len(sufA)]
		a, err := adStore.View(name)
		if err != nil {
			t.Fatal(err)
		}
		b, err := adStore.View(key + ".lora_B.weight")
		if err != nil {
			t.Fatal(err)
		}
		mod := LoRAModule{Name: key, Scale: 2.0, A: a, B: b}
		if key == "base_model.model.model.layers.3.self_attn.q_proj" {
			validQProj = mod
		}
		if key == "base_model.model.model.layers.0.mlp.gate_proj" {
			validGate = mod
		}
	}
	if validQProj.Name == "" || validGate.Name == "" {
		t.Fatalf("expected q_proj on layer 3 and gate_proj on layer 0 in jev-tiny adapter")
	}

	// Layer 0 in qwen3_5-tiny is a DeltaNet layer; self_attn.q_proj is unused there.
	wrongLayerQ := validQProj
	wrongLayerQ.Name = "base_model.model.model.layers.0.self_attn.q_proj"
	if err := cand.ApplyLoRA([]LoRAModule{wrongLayerQ}); err == nil {
		t.Fatal("ApplyLoRA accepted self_attn.q_proj on a DeltaNet layer; want error")
	}

	// Atomicity: first module is valid, second targets an unused projection.
	// ApplyLoRA must fail AND leave cand's hidden states bit-identical to base.
	if err := cand.ApplyLoRA([]LoRAModule{validGate, wrongLayerQ}); err == nil {
		t.Fatal("ApplyLoRA batch with invalid second module succeeded; want error")
	}
	ids := []int{141, 3, 155, 214, 211, 24, 251}
	hBase, err := base.AllHidden(ids)
	if err != nil {
		t.Fatal(err)
	}
	hCand, err := cand.AllHidden(ids)
	if err != nil {
		t.Fatal(err)
	}
	for pos := range hBase {
		for d := range hBase[pos] {
			if hCand[pos][d] != hBase[pos][d] {
				t.Fatalf("failed ApplyLoRA mutated model (pos %d dim %d: got %g, want %g)", pos, d, hCand[pos][d], hBase[pos][d])
			}
		}
	}
}
