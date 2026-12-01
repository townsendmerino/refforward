package forward

import (
	"compress/gzip"
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"slices"
	"strings"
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

func runTextAnchor(t *testing.T, label, ckptDir, goldenPath string) {
	t.Helper()

	goldenRaw, err := os.ReadFile(goldenPath)
	if err != nil {
		t.Fatalf("read golden: %v", err)
	}
	var want anchorGolden
	if err := json.Unmarshal(goldenRaw, &want); err != nil {
		t.Fatalf("parse golden: %v", err)
	}

	model, err := Load(ckptDir)
	if err != nil {
		t.Fatalf("Load(%s): %v", label, err)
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
	t.Logf("%s anchor: argmax=%d cont=%v cosine=%.10f max_abs_diff=%.3e", label, gotArgmax, gotCont, cos, diff)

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

func TestAnchorLlamaTiny(t *testing.T) {
	t.Parallel()
	runTextAnchor(
		t,
		"llama-tiny",
		filepath.Join("..", "testdata", "llama-tiny"),
		filepath.Join("..", "testdata", "llama_tiny_text_golden.json"),
	)
}

func TestAnchorPhi3Tiny(t *testing.T) {
	t.Parallel()
	runTextAnchor(
		t,
		"phi3-tiny",
		filepath.Join("..", "testdata", "phi3-tiny"),
		filepath.Join("..", "testdata", "phi3_tiny_text_golden.json"),
	)
}

func TestAnchorInternLM2Tiny(t *testing.T) {
	t.Parallel()
	runTextAnchor(
		t,
		"internlm2-tiny",
		filepath.Join("..", "testdata", "internlm2-tiny"),
		filepath.Join("..", "testdata", "internlm2_tiny_text_golden.json"),
	)
}

func TestAnchorInternLM3Tiny(t *testing.T) {
	t.Parallel()
	runTextAnchor(
		t,
		"internlm3-tiny",
		filepath.Join("..", "testdata", "internlm3-tiny"),
		filepath.Join("..", "testdata", "internlm3_tiny_text_golden.json"),
	)
}

func TestAnchorMistralTinyWindow(t *testing.T) {
	t.Parallel()
	runTextAnchor(
		t,
		"mistral-tiny-window",
		filepath.Join("..", "testdata", "mistral-tiny-window"),
		filepath.Join("..", "testdata", "mistral_tiny_window_golden.json"),
	)
}

type forwardSummaryGolden struct {
	IDs    []int       `json:"ids"`
	Argmax int         `json:"argmax"`
	TopK   [][]float64 `json:"top_k"`
}

type forwardFullGolden struct {
	Argmax int       `json:"argmax"`
	Logits []float64 `json:"logits"`
}

func runForwardFullAnchor(t *testing.T, label, ckptDir, goldenPath, fullPath string) {
	t.Helper()

	goldenRaw, err := os.ReadFile(goldenPath)
	if err != nil {
		t.Fatalf("read %s golden: %v", label, err)
	}
	var golden forwardSummaryGolden
	if err := json.Unmarshal(goldenRaw, &golden); err != nil {
		t.Fatalf("parse %s golden: %v", label, err)
	}

	fullRaw, err := os.ReadFile(fullPath)
	if err != nil {
		t.Fatalf("read %s full golden: %v", label, err)
	}
	var full forwardFullGolden
	if err := json.Unmarshal(fullRaw, &full); err != nil {
		t.Fatalf("parse %s full golden: %v", label, err)
	}

	model, err := Load(ckptDir)
	if err != nil {
		t.Fatalf("Load(%s): %v", label, err)
	}
	defer model.Close()

	gotLogits, err := model.LastLogits(golden.IDs)
	if err != nil {
		t.Fatalf("LastLogits: %v", err)
	}
	if len(gotLogits) != len(full.Logits) {
		t.Fatalf("len(logits) = %d, want %d", len(gotLogits), len(full.Logits))
	}

	gotArgmax := Argmax(gotLogits)
	cos := cosine(gotLogits, full.Logits)
	diff := maxAbsDiff(gotLogits, full.Logits)
	t.Logf("%s anchor: argmax=%d cosine=%.10f max_abs_diff=%.3e", label, gotArgmax, cos, diff)

	if gotArgmax != golden.Argmax || gotArgmax != full.Argmax {
		t.Errorf("argmax = %d, want golden=%d full=%d (cosine=%.10f, max_abs_diff=%.3e)",
			gotArgmax, golden.Argmax, full.Argmax, cos, diff)
	}
	const minCos = 0.99999
	if cos < minCos {
		t.Errorf("cosine(logits) = %.10f < %.5f (max_abs_diff=%.3e)", cos, minCos, diff)
	}
	const maxDiff = 1e-5
	if diff > maxDiff {
		t.Errorf("max_abs_diff(logits) = %.3e > %.0e (cosine=%.10f)", diff, maxDiff, cos)
	}

	// Verify golden top_k indices and values.
	order := make([]int, len(gotLogits))
	for i := range order {
		order[i] = i
	}
	slices.SortFunc(order, func(a, b int) int {
		if gotLogits[a] > gotLogits[b] {
			return -1
		}
		if gotLogits[a] < gotLogits[b] {
			return 1
		}
		return a - b
	})
	for rank, entry := range golden.TopK {
		if len(entry) != 2 {
			t.Fatalf("top_k[%d] malformed: %v", rank, entry)
		}
		wantID := int(entry[0])
		wantVal := entry[1]
		if order[rank] != wantID {
			t.Errorf("top_k[%d] id = %d (val=%g), want %d (val=%g)", rank, order[rank], gotLogits[order[rank]], wantID, wantVal)
		}
		if d := math.Abs(gotLogits[wantID] - wantVal); d > maxDiff {
			t.Errorf("top_k[%d] id=%d logit diff = %.3e > %.0e", rank, wantID, d, maxDiff)
		}
	}
}

func TestAnchorGraniteDenseTiny(t *testing.T) {
	t.Parallel()
	runForwardFullAnchor(
		t,
		"granite-dense-tiny",
		filepath.Join("..", "testdata", "granite-dense-tiny"),
		filepath.Join("..", "testdata", "granite_dense_forward_golden.json"),
		filepath.Join("..", "testdata", "granite_dense_forward_full.json"),
	)
}

func TestAnchorSmolLM3Tiny(t *testing.T) {
	t.Parallel()
	runForwardFullAnchor(
		t,
		"smollm3-tiny",
		filepath.Join("..", "testdata", "smollm3-tiny"),
		filepath.Join("..", "testdata", "smollm3_forward_golden.json"),
		filepath.Join("..", "testdata", "smollm3_forward_full.json"),
	)
}

func TestAnchorMinistral3Tiny(t *testing.T) {
	t.Parallel()
	runForwardFullAnchor(
		t,
		"ministral3-tiny",
		filepath.Join("..", "testdata", "ministral3-tiny"),
		filepath.Join("..", "testdata", "ministral3_forward_golden.json"),
		filepath.Join("..", "testdata", "ministral3_forward_full.json"),
	)
}

func TestAnchorOlmo3Tiny(t *testing.T) {
	t.Parallel()
	runForwardFullAnchor(
		t,
		"olmo3-tiny",
		filepath.Join("..", "testdata", "olmo3-tiny"),
		filepath.Join("..", "testdata", "olmo3_forward_golden.json"),
		filepath.Join("..", "testdata", "olmo3_forward_full.json"),
	)
}

func runRealGzipAnchor(t *testing.T, envVar, label, goldenPath string) {
	t.Helper()
	ckptDir := os.Getenv(envVar)
	if ckptDir == "" {
		t.Skipf("%s is not set; skipping opt-in real %s anchor", envVar, label)
	}

	f, err := os.Open(goldenPath)
	if err != nil {
		t.Fatalf("open %s real golden: %v", label, err)
	}
	defer f.Close()
	gzr, err := gzip.NewReader(f)
	if err != nil {
		t.Fatalf("gzip reader: %v", err)
	}
	defer gzr.Close()
	var want anchorGolden
	if err := json.NewDecoder(gzr).Decode(&want); err != nil {
		t.Fatalf("decode %s real golden: %v", label, err)
	}

	model, err := Load(ckptDir)
	if err != nil {
		t.Fatalf("Load(%s): %v", ckptDir, err)
	}
	defer model.Close()

	gotLogits, gotCont, err := model.GreedyContinueWithProgress(want.PromptIDs, want.NNew, func(p Progress) {
		if p.Kind == ProgressStep {
			fmt.Fprintf(os.Stderr, "%s: step %d/%d seq=%d %.2fs\n",
				label, p.Step, p.TotalSteps, p.SeqLen, p.Elapsed.Seconds())
		}
	})
	if err != nil {
		t.Fatalf("GreedyContinueWithProgress: %v", err)
	}
	if len(gotLogits) != len(want.LastLogits) {
		t.Fatalf("len(logits) = %d, want %d", len(gotLogits), len(want.LastLogits))
	}

	gotArgmax := Argmax(gotLogits)
	cos := cosine(gotLogits, want.LastLogits)
	diff := maxAbsDiff(gotLogits, want.LastLogits)
	t.Logf("%s anchor: argmax=%d cont=%v cosine=%.10f max_abs_diff=%.3e", label, gotArgmax, gotCont, cos, diff)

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
	const maxDiff = 1e-4
	if diff > maxDiff {
		t.Errorf("max_abs_diff(last_logits) = %.3e > %.0e (cosine=%.10f)", diff, maxDiff, cos)
	}
}

func TestAnchorQwen2RealOptIn(t *testing.T) {
	runRealGzipAnchor(
		t,
		"REFFORWARD_QWEN2_05B_DIR",
		"qwen2-0.5b-real",
		filepath.Join("..", "testdata", "qwen2_real_golden.json.gz"),
	)
}

func TestAnchorQwen3RealOptIn(t *testing.T) {
	runRealGzipAnchor(
		t,
		"REFFORWARD_QWEN3_17B_DIR",
		"qwen3-1.7b-real",
		filepath.Join("..", "testdata", "qwen3_real_golden.json.gz"),
	)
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

func TestDynamicRoPEPastWindowReturnsError(t *testing.T) {
	t.Parallel()
	model, err := Load(filepath.Join("..", "testdata", "internlm3-tiny"))
	if err != nil {
		t.Fatalf("Load(internlm3-tiny): %v", err)
	}
	defer model.Close()

	// internlm3-tiny has max_position_embeddings=128; 129 tokens must be rejected explicitly.
	tooLong := make([]int, model.Config().MaxPositionEmbeddings+1)
	_, err = model.LastLogits(tooLong)
	if err == nil {
		t.Fatal("LastLogits past max_position_embeddings succeeded on dynamic RoPE; want error")
	}
	if !strings.Contains(err.Error(), "dynamic") || !strings.Contains(err.Error(), "max_position_embeddings") {
		t.Fatalf("unexpected error = %q, want dynamic/max_position_embeddings mention", err.Error())
	}
}

func TestFusedViewsZeroCopy(t *testing.T) {
	t.Parallel()

	// Phi-3: Q/K/V slices share backing memory with qkv_proj; gate/up with gate_up_proj.
	phi3, err := Load(filepath.Join("..", "testdata", "phi3-tiny"))
	if err != nil {
		t.Fatalf("Load(phi3-tiny): %v", err)
	}
	defer phi3.Close()
	qkvRaw, err := phi3.store.View("model.layers.0.self_attn.qkv_proj.weight")
	if err != nil {
		t.Fatalf("View(qkv_proj): %v", err)
	}
	l0 := &phi3.layers[0]
	if &l0.qWeight.view.Raw[0] != &qkvRaw.Raw[0] {
		t.Fatal("phi3 qWeight copied qkv_proj bytes")
	}
	qBytes := phi3.cfg.NumAttentionHeads * phi3.cfg.HeadDim * phi3.cfg.HiddenSize * 4
	kvBytes := phi3.cfg.NumKeyValueHeads * phi3.cfg.HeadDim * phi3.cfg.HiddenSize * 4
	if &l0.kWeight.view.Raw[0] != &qkvRaw.Raw[qBytes] {
		t.Fatal("phi3 kWeight copied qkv_proj bytes")
	}
	if &l0.vWeight.view.Raw[0] != &qkvRaw.Raw[qBytes+kvBytes] {
		t.Fatal("phi3 vWeight copied qkv_proj bytes")
	}
	gateUpRaw, err := phi3.store.View("model.layers.0.mlp.gate_up_proj.weight")
	if err != nil {
		t.Fatalf("View(gate_up_proj): %v", err)
	}
	interBytes := phi3.cfg.IntermediateSize * phi3.cfg.HiddenSize * 4
	if &l0.gateWeight.view.Raw[0] != &gateUpRaw.Raw[0] || &l0.upWeight.view.Raw[0] != &gateUpRaw.Raw[interBytes] {
		t.Fatal("phi3 gate/up weights copied gate_up_proj bytes")
	}

	// InternLM2: Q/K/V grouped views all share backing memory with attention.wqkv.weight.
	ilm2, err := Load(filepath.Join("..", "testdata", "internlm2-tiny"))
	if err != nil {
		t.Fatalf("Load(internlm2-tiny): %v", err)
	}
	defer ilm2.Close()
	wqkvRaw, err := ilm2.store.View("model.layers.0.attention.wqkv.weight")
	if err != nil {
		t.Fatalf("View(wqkv): %v", err)
	}
	il0 := &ilm2.layers[0]
	if &il0.qWeight.view.Raw[0] != &wqkvRaw.Raw[0] ||
		&il0.kWeight.view.Raw[0] != &wqkvRaw.Raw[0] ||
		&il0.vWeight.view.Raw[0] != &wqkvRaw.Raw[0] {
		t.Fatal("internlm2 Q/K/V views copied wqkv bytes")
	}
}

func TestGraniteResidualMultiplier(t *testing.T) {
	t.Parallel()

	// Compare a 1-layer synthetic Granite checkpoint with residual_multiplier=0.25
	// against the same weights scaled in o_proj and down_proj by 0.25 with
	// residual_multiplier=1.0: mathematically identical outputs.
	build := func(dir string, residMul, projScale float32) {
		cfgJSON := fmt.Sprintf(`{
			"model_type": "granite",
			"vocab_size": 8,
			"hidden_size": 4,
			"intermediate_size": 6,
			"num_hidden_layers": 1,
			"num_attention_heads": 2,
			"num_key_value_heads": 1,
			"rms_norm_eps": 1e-6,
			"rope_theta": 10000.0,
			"tie_word_embeddings": false,
			"embedding_multiplier": 3.0,
			"attention_multiplier": 0.5,
			"residual_multiplier": %g,
			"logits_scaling": 2.0
		}`, residMul)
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
		specs := []spec{
			{"model.embed_tokens.weight", []int{8, 4}, fill(32, 0.2)},
			{"model.layers.0.input_layernorm.weight", []int{4}, ones(4)},
			{"model.layers.0.self_attn.q_proj.weight", []int{4, 4}, fill(16, 0.1)},
			{"model.layers.0.self_attn.k_proj.weight", []int{2, 4}, fill(8, 0.1)},
			{"model.layers.0.self_attn.v_proj.weight", []int{2, 4}, fill(8, 0.1)},
			{"model.layers.0.self_attn.o_proj.weight", []int{4, 4}, fill(16, 0.1*projScale)},
			{"model.layers.0.post_attention_layernorm.weight", []int{4}, ones(4)},
			{"model.layers.0.mlp.gate_proj.weight", []int{6, 4}, fill(24, 0.1)},
			{"model.layers.0.mlp.up_proj.weight", []int{6, 4}, fill(24, 0.1)},
			{"model.layers.0.mlp.down_proj.weight", []int{4, 6}, fill(24, 0.1*projScale)},
			{"model.norm.weight", []int{4}, ones(4)},
			{"lm_head.weight", []int{8, 4}, fill(32, 0.15)},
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
	}

	dirA := t.TempDir()
	dirB := t.TempDir()
	build(dirA, 0.25, 1.0)
	build(dirB, 1.0, 0.25)

	mA, err := Load(dirA)
	if err != nil {
		t.Fatalf("Load(dirA): %v", err)
	}
	defer mA.Close()
	mB, err := Load(dirB)
	if err != nil {
		t.Fatalf("Load(dirB): %v", err)
	}
	defer mB.Close()

	lA, err := mA.LastLogits([]int{1, 3, 5})
	if err != nil {
		t.Fatalf("mA.LastLogits: %v", err)
	}
	lB, err := mB.LastLogits([]int{1, 3, 5})
	if err != nil {
		t.Fatalf("mB.LastLogits: %v", err)
	}
	if diff := maxAbsDiff(lA, lB); diff > 1e-12 {
		t.Fatalf("residual_multiplier=0.25 vs pre-scaled o/down proj max_abs_diff = %.3e > 1e-12", diff)
	}
}

func TestQwen3PerHeadQKNorm(t *testing.T) {
	t.Parallel()

	// Synthetic 1-layer Qwen3 checkpoint (2 Q heads, 1 KV head, head_dim=4,
	// hidden_size=8, eps=1e-12). Per-head RMSNorm makes each head invariant to
	// positive rescaling of that single head's projection rows (up to eps), which
	// neither whole-vector QK-norm nor unnormalized Q/K satisfies.
	build := func(dir string, head0Scale float32, qNormW, kNormW []float32) {
		cfgJSON := `{
			"model_type": "qwen3",
			"vocab_size": 8,
			"hidden_size": 8,
			"intermediate_size": 12,
			"num_hidden_layers": 1,
			"num_attention_heads": 2,
			"num_key_value_heads": 1,
			"head_dim": 4,
			"rms_norm_eps": 1e-12,
			"rope_theta": 1000000.0,
			"tie_word_embeddings": true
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
				v[i] = float32(((i*7)%11)-5) * scale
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
		qProj := fill(8*8, 0.25)
		// Scale only head 0's rows [0:4] by head0Scale.
		for i := range 4 * 8 {
			qProj[i] *= head0Scale
		}
		specs := []spec{
			{"model.embed_tokens.weight", []int{8, 8}, fill(8*8, 0.3)},
			{"model.layers.0.input_layernorm.weight", []int{8}, ones(8)},
			{"model.layers.0.self_attn.q_proj.weight", []int{8, 8}, qProj},
			{"model.layers.0.self_attn.k_proj.weight", []int{4, 8}, fill(4*8, 0.25)},
			{"model.layers.0.self_attn.v_proj.weight", []int{4, 8}, fill(4*8, 0.25)},
			{"model.layers.0.self_attn.o_proj.weight", []int{8, 8}, fill(8*8, 0.25)},
			{"model.layers.0.self_attn.q_norm.weight", []int{4}, qNormW},
			{"model.layers.0.self_attn.k_norm.weight", []int{4}, kNormW},
			{"model.layers.0.post_attention_layernorm.weight", []int{8}, ones(8)},
			{"model.layers.0.mlp.gate_proj.weight", []int{12, 8}, fill(12*8, 0.15)},
			{"model.layers.0.mlp.up_proj.weight", []int{12, 8}, fill(12*8, 0.15)},
			{"model.layers.0.mlp.down_proj.weight", []int{8, 12}, fill(8*12, 0.15)},
			{"model.norm.weight", []int{8}, ones(8)},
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
	}

	run := func(dir string) []float64 {
		m, err := Load(dir)
		if err != nil {
			t.Fatalf("Load(%s): %v", dir, err)
		}
		defer m.Close()
		logits, err := m.LastLogits([]int{1, 3, 5, 2})
		if err != nil {
			t.Fatalf("LastLogits: %v", err)
		}
		return logits
	}

	baseQ := []float32{1.2, 0.7, 1.5, 0.9}
	baseK := []float32{0.8, 1.3, 0.6, 1.1}
	dirBase := t.TempDir()
	dirHead0Scaled := t.TempDir()
	dirQKBalanced := t.TempDir()
	dirQDoubled := t.TempDir()

	build(dirBase, 1.0, baseQ, baseK)
	build(dirHead0Scaled, 10.0, baseQ, baseK)
	build(dirQKBalanced, 1.0, []float32{2.4, 1.4, 3.0, 1.8}, []float32{0.4, 0.65, 0.3, 0.55})
	build(dirQDoubled, 1.0, []float32{2.4, 1.4, 3.0, 1.8}, baseK)

	lBase := run(dirBase)
	lHead0 := run(dirHead0Scaled)
	lBalanced := run(dirQKBalanced)
	lQDoubled := run(dirQDoubled)

	if diff := maxAbsDiff(lBase, lHead0); diff > 1e-10 {
		t.Errorf("per-head QK-norm head-0 scale invariance max_abs_diff = %.3e > 1e-10", diff)
	}
	if diff := maxAbsDiff(lBase, lBalanced); diff > 1e-12 {
		t.Errorf("balanced (2*q_norm, 0.5*k_norm) max_abs_diff = %.3e > 1e-12", diff)
	}
	if diff := maxAbsDiff(lBase, lQDoubled); diff < 1e-3 {
		t.Errorf("2*q_norm_weight had negligible effect (max_abs_diff = %.3e < 1e-3); q_norm.weight may be ignored", diff)
	}
}
