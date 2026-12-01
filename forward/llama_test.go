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

type graniteGolden struct {
	IDs    []int       `json:"ids"`
	Argmax int         `json:"argmax"`
	TopK   [][]float64 `json:"top_k"`
}

type graniteFullGolden struct {
	Argmax int       `json:"argmax"`
	Logits []float64 `json:"logits"`
}

func TestAnchorGraniteDenseTiny(t *testing.T) {
	t.Parallel()

	goldenRaw, err := os.ReadFile(filepath.Join("..", "testdata", "granite_dense_forward_golden.json"))
	if err != nil {
		t.Fatalf("read granite golden: %v", err)
	}
	var golden graniteGolden
	if err := json.Unmarshal(goldenRaw, &golden); err != nil {
		t.Fatalf("parse granite golden: %v", err)
	}

	fullRaw, err := os.ReadFile(filepath.Join("..", "testdata", "granite_dense_forward_full.json"))
	if err != nil {
		t.Fatalf("read granite full golden: %v", err)
	}
	var full graniteFullGolden
	if err := json.Unmarshal(fullRaw, &full); err != nil {
		t.Fatalf("parse granite full golden: %v", err)
	}

	model, err := Load(filepath.Join("..", "testdata", "granite-dense-tiny"))
	if err != nil {
		t.Fatalf("Load(granite-dense-tiny): %v", err)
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
	t.Logf("granite-dense-tiny anchor: argmax=%d cosine=%.10f max_abs_diff=%.3e", gotArgmax, cos, diff)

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

func TestAnchorQwen2RealOptIn(t *testing.T) {
	ckptDir := os.Getenv("REFFORWARD_QWEN2_05B_DIR")
	if ckptDir == "" {
		t.Skip("REFFORWARD_QWEN2_05B_DIR is not set; skipping opt-in real Qwen2.5-0.5B-Instruct anchor")
	}

	f, err := os.Open(filepath.Join("..", "testdata", "qwen2_real_golden.json.gz"))
	if err != nil {
		t.Fatalf("open qwen2 real golden: %v", err)
	}
	defer f.Close()
	gzr, err := gzip.NewReader(f)
	if err != nil {
		t.Fatalf("gzip reader: %v", err)
	}
	defer gzr.Close()
	var want anchorGolden
	if err := json.NewDecoder(gzr).Decode(&want); err != nil {
		t.Fatalf("decode qwen2 real golden: %v", err)
	}

	model, err := Load(ckptDir)
	if err != nil {
		t.Fatalf("Load(%s): %v", ckptDir, err)
	}
	defer model.Close()

	gotLogits, gotCont, err := model.GreedyContinueWithProgress(want.PromptIDs, want.NNew, func(p Progress) {
		if p.Kind == ProgressStep {
			fmt.Fprintf(os.Stderr, "qwen2-0.5b-real: step %d/%d seq=%d %.2fs\n",
				p.Step, p.TotalSteps, p.SeqLen, p.Elapsed.Seconds())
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
	t.Logf("qwen2-0.5b-real anchor: argmax=%d cont=%v cosine=%.10f max_abs_diff=%.3e", gotArgmax, gotCont, cos, diff)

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
