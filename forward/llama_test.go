package forward

import (
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"encoding/json"
	"math"
	"os"
	"path/filepath"
	"slices"
	"testing"
)

type anchorGolden struct {
	Note            string    `json:"note"`
	PromptIDs       []int     `json:"prompt_ids"`
	Argmax          int       `json:"argmax"`
	LastLogits      []float64 `json:"last_logits"`
	NNew            int       `json:"n_new"`
	ContinuationIDs []int     `json:"continuation_ids"`
}

func cosine(a, b []float64) float64 {
	var ab, aa, bb float64
	for i := range a {
		ab += a[i] * b[i]
		aa += a[i] * a[i]
		bb += b[i] * b[i]
	}
	return ab / (math.Sqrt(aa) * math.Sqrt(bb))
}

func maxAbsDiff(a, b []float64) float64 {
	var best float64
	for i := range a {
		best = max(best, math.Abs(a[i]-b[i]))
	}
	return best
}

func TestAnchorLlamaTiny(t *testing.T) {
	t.Parallel()

	goldenRaw, err := os.ReadFile(filepath.Join("..", "testdata", "llama_tiny_text_golden.json"))
	if err != nil {
		t.Fatalf("read golden: %v", err)
	}
	var want anchorGolden
	if err := json.Unmarshal(goldenRaw, &want); err != nil {
		t.Fatalf("parse golden: %v", err)
	}

	model, err := Load(filepath.Join("..", "testdata", "llama-tiny"))
	if err != nil {
		t.Fatalf("Load(llama-tiny): %v", err)
	}
	defer model.Close()

	gotLogits, gotCont, err := model.GreedyContinue(want.PromptIDs, want.NNew)
	if err != nil {
		t.Fatalf("GreedyContinue: %v", err)
	}
	if len(gotLogits) != len(want.LastLogits) {
		t.Fatalf("len(logits) = %d, want %d", len(gotLogits), len(want.LastLogits))
	}

	gotArgmax := Argmax(gotLogits)
	cos := cosine(gotLogits, want.LastLogits)
	diff := maxAbsDiff(gotLogits, want.LastLogits)
	t.Logf("llama-tiny anchor: argmax=%d cont=%v cosine=%.10f max_abs_diff=%.3e", gotArgmax, gotCont, cos, diff)

	if gotArgmax != want.Argmax {
		t.Errorf("argmax = %d, want %d (cosine=%.10f, max_abs_diff=%.3e)", gotArgmax, want.Argmax, cos, diff)
	}
	if !slices.Equal(gotCont, want.ContinuationIDs) {
		t.Errorf("continuation_ids = %v, want %v (cosine=%.10f, max_abs_diff=%.3e)", gotCont, want.ContinuationIDs, cos, diff)
	}
	const minCos = 0.99999
	if cos < minCos {
		t.Errorf("cosine(last_logits) = %.10f < %.5f (max_abs_diff=%.3e)", cos, minCos, diff)
	}
	// Small random weights keep attention near uniform, so cosine stays near 1 under a RoPE
	// defect (a hardcoded theta still scores 0.999998). The absolute bound is what catches it:
	// the golden is an f32 forward, so a correct f64 forward differs only by f32 rounding.
	const maxDiff = 1e-5
	if diff > maxDiff {
		t.Errorf("max_abs_diff(last_logits) = %.3e > %.0e (cosine=%.10f)", diff, maxDiff, cos)
	}
}

func hashFloat64s(xs []float64) string {
	h := sha256.New()
	var buf [8]byte
	for _, x := range xs {
		binary.LittleEndian.PutUint64(buf[:], math.Float64bits(x))
		h.Write(buf[:])
	}
	return hex.EncodeToString(h.Sum(nil))
}

func TestAnchorLlamaTinyBitIdentity(t *testing.T) {
	t.Parallel()

	goldenRaw, err := os.ReadFile(filepath.Join("..", "testdata", "llama_tiny_text_golden.json"))
	if err != nil {
		t.Fatalf("read golden: %v", err)
	}
	var want anchorGolden
	if err := json.Unmarshal(goldenRaw, &want); err != nil {
		t.Fatalf("parse golden: %v", err)
	}

	model, err := Load(filepath.Join("..", "testdata", "llama-tiny"))
	if err != nil {
		t.Fatalf("Load(llama-tiny): %v", err)
	}
	defer model.Close()

	gotLogits, gotCont, err := model.GreedyContinue(want.PromptIDs, want.NNew)
	if err != nil {
		t.Fatalf("GreedyContinue: %v", err)
	}

	gotHash := hashFloat64s(gotLogits)
	t.Logf("pinned logits sha256=%s cont=%v", gotHash, gotCont)

	const pinnedLogitsSHA256 = "18215265c748e2135285cc1a989273cf75f2b38fc30be36b084c27ae1166f34d"
	pinnedCont := []int{45, 125, 111, 224, 146, 111}
	if gotHash != pinnedLogitsSHA256 {
		t.Errorf("last_logits sha256 = %s, want %s", gotHash, pinnedLogitsSHA256)
	}
	if !slices.Equal(gotCont, pinnedCont) {
		t.Errorf("continuation_ids = %v, want %v", gotCont, pinnedCont)
	}
}

func TestQwen2BiasAndTiedHead(t *testing.T) {
	t.Parallel()
	dir := t.TempDir()

	cfgJSON := `{
		"model_type": "qwen2",
		"vocab_size": 8,
		"hidden_size": 4,
		"intermediate_size": 6,
		"num_hidden_layers": 1,
		"num_attention_heads": 2,
		"num_key_value_heads": 1,
		"rms_norm_eps": 1e-6,
		"rope_theta": 10000.0,
		"tie_word_embeddings": true,
		"attention_bias": true
	}`
	if err := os.WriteFile(filepath.Join(dir, "config.json"), []byte(cfgJSON), 0o644); err != nil {
		t.Fatal(err)
	}

	type spec struct {
		name  string
		shape []int
		vals  []float32
	}
	fill := func(n int, scale float32) []float32 {
		v := make([]float32, n)
		for i := range n {
			v[i] = float32((i%5)-2) * scale
		}
		return v
	}
	ones := func(n int) []float32 {
		v := make([]float32, n)
		for i := range n {
			v[i] = 1.0
		}
		return v
	}

	// Qwen2 omits o_proj.bias and (when tied) lm_head.weight.
	specs := []spec{
		{"model.embed_tokens.weight", []int{8, 4}, fill(32, 0.2)},
		{"model.layers.0.input_layernorm.weight", []int{4}, ones(4)},
		{"model.layers.0.self_attn.q_proj.weight", []int{4, 4}, fill(16, 0.1)},
		{"model.layers.0.self_attn.q_proj.bias", []int{4}, []float32{0.1, -0.2, 0.3, -0.1}},
		{"model.layers.0.self_attn.k_proj.weight", []int{2, 4}, fill(8, 0.1)},
		{"model.layers.0.self_attn.k_proj.bias", []int{2}, []float32{0.05, -0.05}},
		{"model.layers.0.self_attn.v_proj.weight", []int{2, 4}, fill(8, 0.1)},
		{"model.layers.0.self_attn.v_proj.bias", []int{2}, []float32{0.2, -0.1}},
		{"model.layers.0.self_attn.o_proj.weight", []int{4, 4}, fill(16, 0.1)},
		{"model.layers.0.post_attention_layernorm.weight", []int{4}, ones(4)},
		{"model.layers.0.mlp.gate_proj.weight", []int{6, 4}, fill(24, 0.1)},
		{"model.layers.0.mlp.up_proj.weight", []int{6, 4}, fill(24, 0.1)},
		{"model.layers.0.mlp.down_proj.weight", []int{4, 6}, fill(24, 0.1)},
		{"model.norm.weight", []int{4}, ones(4)},
	}

	hdr := make(map[string]any, len(specs))
	var payload []byte
	for _, sp := range specs {
		start := len(payload)
		for _, f := range sp.vals {
			var b [4]byte
			binary.LittleEndian.PutUint32(b[:], math.Float32bits(f))
			payload = append(payload, b[:]...)
		}
		hdr[sp.name] = map[string]any{
			"dtype":        "F32",
			"shape":        sp.shape,
			"data_offsets": []int{start, len(payload)},
		}
	}
	hdrBytes, _ := json.Marshal(hdr)
	buf := make([]byte, 8+len(hdrBytes)+len(payload))
	binary.LittleEndian.PutUint64(buf[:8], uint64(len(hdrBytes)))
	copy(buf[8:], hdrBytes)
	copy(buf[8+len(hdrBytes):], payload)
	if err := os.WriteFile(filepath.Join(dir, "model.safetensors"), buf, 0o644); err != nil {
		t.Fatal(err)
	}

	m, err := Load(dir)
	if err != nil {
		t.Fatalf("Load(qwen2 synthetic): %v", err)
	}
	defer m.Close()
	logits, cont, err := m.GreedyContinue([]int{1, 3, 5}, 2)
	if err != nil {
		t.Fatalf("GreedyContinue: %v", err)
	}
	if len(logits) != 8 || len(cont) != 2 {
		t.Fatalf("unexpected shapes: len(logits)=%d len(cont)=%d", len(logits), len(cont))
	}
	for i, v := range logits {
		if math.IsNaN(v) || math.IsInf(v, 0) {
			t.Fatalf("non-finite logit[%d]=%v", i, v)
		}
	}
}

func TestProgressCallback(t *testing.T) {
	t.Parallel()

	model, err := Load(filepath.Join("..", "testdata", "llama-tiny"))
	if err != nil {
		t.Fatalf("Load(llama-tiny): %v", err)
	}
	defer model.Close()

	var layerEvents, stepEvents int
	_, cont, err := model.GreedyContinueWithProgress([]int{2, 7, 42}, 3, func(p Progress) {
		if p.TotalSteps != 3 || p.TotalLayers != 4 {
			t.Errorf("unexpected totals: step=%d/%d layer=%d/%d", p.Step, p.TotalSteps, p.Layer, p.TotalLayers)
		}
		switch p.Kind {
		case ProgressLayer:
			layerEvents++
		case ProgressStep:
			stepEvents++
		}
	})
	if err != nil {
		t.Fatalf("GreedyContinueWithProgress: %v", err)
	}
	if len(cont) != 3 {
		t.Fatalf("len(cont) = %d, want 3", len(cont))
	}
	if stepEvents != 3 {
		t.Errorf("stepEvents = %d, want 3", stepEvents)
	}
	if layerEvents != 3*4 {
		t.Errorf("layerEvents = %d, want 12", layerEvents)
	}
}

func TestForwardAfterCloseReturnsError(t *testing.T) {
	t.Parallel()
	model, err := Load(filepath.Join("..", "testdata", "llama-tiny"))
	if err != nil {
		t.Fatalf("Load: %v", err)
	}
	if err := model.Close(); err != nil {
		t.Fatalf("Close: %v", err)
	}
	if _, err := model.LastLogits([]int{2, 7}); err == nil {
		t.Fatal("LastLogits after Close returned nil error; want an error, not a read of unmapped memory")
	}
}
