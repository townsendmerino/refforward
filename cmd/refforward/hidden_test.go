package main

import (
	"encoding/json"
	"io"
	"os"
	"path/filepath"
	"slices"
	"testing"
)

// TestRunHidden checks that -last is the final row of the all-positions output,
// that -adapter reports the no-adapter states as base_hidden, and that a
// non-zero adapter moves hidden away from them.
func TestRunHidden(t *testing.T) {
	t.Parallel()
	dir := t.TempDir()
	ckpt := filepath.Join("..", "..", "testdata", "qwen3_5-tiny")
	inputs := filepath.Join(dir, "in.json")
	if err := os.WriteFile(inputs, []byte(`{"meta":{"note":"t"},"prompts":[[3,1,4,1,5]]}`), 0o644); err != nil {
		t.Fatal(err)
	}

	// A rank-1 adapter on layers.0.mlp.gate_proj (64 in, 128 out), all 0.1.
	adapter := filepath.Join(dir, "adapter")
	if err := os.Mkdir(adapter, 0o755); err != nil {
		t.Fatal(err)
	}
	cfg := []byte(`{"peft_type":"LORA","r":1,"lora_alpha":1}`)
	if err := os.WriteFile(filepath.Join(adapter, "adapter_config.json"), cfg, 0o644); err != nil {
		t.Fatal(err)
	}
	const mod = "base_model.model.model.layers.0.mlp.gate_proj"
	if err := writeSafetensorsF32(filepath.Join(adapter, "adapter_model.safetensors"), nil, []safetensorsF32Tensor{
		{mod + ".lora_A.weight", []int{1, 64}, slices.Repeat([]float32{0.1}, 64)},
		{mod + ".lora_B.weight", []int{128, 1}, slices.Repeat([]float32{0.1}, 128)},
	}); err != nil {
		t.Fatal(err)
	}

	type item struct {
		IDs        []int           `json:"ids"`
		Hidden     json.RawMessage `json:"hidden"`
		BaseHidden json.RawMessage `json:"base_hidden"`
	}
	run := func(args ...string) item {
		t.Helper()
		out := filepath.Join(dir, "out.json")
		if err := runHidden(append([]string{"-ckpt", ckpt, "-inputs", inputs, "-out", out}, args...), io.Discard); err != nil {
			t.Fatal(err)
		}
		raw, err := os.ReadFile(out)
		if err != nil {
			t.Fatal(err)
		}
		var got struct {
			Note    string `json:"note"`
			Prompts []item `json:"prompts"`
		}
		if err := json.Unmarshal(raw, &got); err != nil {
			t.Fatal(err)
		}
		if got.Note != "t" || len(got.Prompts) != 1 || len(got.Prompts[0].IDs) != 5 {
			t.Fatalf("unexpected output shape: %s", raw)
		}
		return got.Prompts[0]
	}
	decode := func(raw json.RawMessage, v any) {
		t.Helper()
		if err := json.Unmarshal(raw, v); err != nil {
			t.Fatal(err)
		}
	}

	var all [][]float64
	var last, lora, base []float64
	decode(run().Hidden, &all)
	decode(run("-last").Hidden, &last)
	if len(all) != 5 || len(last) != 64 || !slices.Equal(all[4], last) {
		t.Fatalf("-last is not the final row: %d rows, last width %d", len(all), len(last))
	}
	with := run("-last", "-adapter", adapter)
	decode(with.Hidden, &lora)
	decode(with.BaseHidden, &base)
	if !slices.Equal(base, last) {
		t.Error("base_hidden differs from the no-adapter states")
	}
	if slices.Equal(lora, base) {
		t.Error("the adapter did not change the hidden states")
	}
}
