package forward

import (
	"encoding/binary"
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"slices"
	"testing"

	"github.com/townsendmerino/refforward/config"
	"github.com/townsendmerino/refforward/internal/fmath"
)

// --- Opt-in real-checkpoint anchor tests (testdata/aikit/*.json) ---

func requireEncoderModelDir(t *testing.T, subdir string) string {
	t.Helper()
	root := os.Getenv("REFFORWARD_MODELS_DIR")
	if root == "" {
		t.Skipf("REFFORWARD_MODELS_DIR is not set; skipping opt-in encoder anchor (missing checkpoint dir %q)", subdir)
	}
	dir := filepath.Join(root, subdir)
	entries, err := os.ReadDir(dir)
	if err != nil {
		t.Skipf("checkpoint directory %s not found: %v", dir, err)
	}
	for _, ent := range entries {
		if filepath.Ext(ent.Name()) == ".part" {
			t.Skipf("checkpoint directory %s download incomplete (found %s)", dir, ent.Name())
		}
	}
	indexPath := filepath.Join(dir, "model.safetensors.index.json")
	if rawIdx, err := os.ReadFile(indexPath); err == nil {
		var idx struct {
			WeightMap map[string]string `json:"weight_map"`
		}
		if err := json.Unmarshal(rawIdx, &idx); err != nil {
			t.Fatalf("parse %s: %v", indexPath, err)
		}
		for _, shard := range idx.WeightMap {
			if _, err := os.Stat(filepath.Join(dir, shard)); err != nil {
				t.Skipf("checkpoint directory %s missing shard %s: %v", dir, shard, err)
			}
		}
		return dir
	}
	if _, err := os.Stat(filepath.Join(dir, "model.safetensors")); err != nil {
		t.Skipf("checkpoint directory %s missing model.safetensors: %v", dir, err)
	}
	return dir
}

type encoderGoldenCase struct {
	Text      string    `json:"text"`
	InputIDs  []int     `json:"input_ids"`
	L         int       `json:"L"`
	Hidden    []float64 `json:"hidden"`
	Embedding []float64 `json:"embedding"`
}

type encoderGolden struct {
	Model   string              `json:"model"`
	Hidden  int                 `json:"hidden"`
	Layers  int                 `json:"layers"`
	Pooling string              `json:"pooling"`
	Cases   []encoderGoldenCase `json:"cases"`
}

func flattenHidden(h [][]float64) []float64 {
	if len(h) == 0 {
		return nil
	}
	out := make([]float64, 0, len(h)*len(h[0]))
	for _, row := range h {
		out = append(out, row...)
	}
	return out
}

func runEncoderEmbeddingAnchor(t *testing.T, label, modelSubdir, goldenFile string, checkEmbed bool, wantPooling config.PoolingMode, hiddenMaxDiff float64) {
	t.Helper()
	ckptDir := requireEncoderModelDir(t, modelSubdir)

	raw, err := os.ReadFile(filepath.Join("..", "testdata", "aikit", goldenFile))
	if err != nil {
		t.Fatalf("read %s: %v", goldenFile, err)
	}
	var want encoderGolden
	if err := json.Unmarshal(raw, &want); err != nil {
		t.Fatalf("parse %s: %v", goldenFile, err)
	}

	enc, err := LoadEncoder(ckptDir)
	if err != nil {
		t.Fatalf("LoadEncoder(%s): %v", ckptDir, err)
	}
	defer enc.Close()

	if enc.Config().Pooling != wantPooling {
		t.Fatalf("resolved pooling = %s, want %s", enc.Config().Pooling, wantPooling)
	}

	const minCos = 0.99999
	const embedMaxDiff = 1e-5

	var worstHidCos, worstHidDiff float64 = 1.0, 0.0
	var worstEmbCos, worstEmbDiff float64 = 1.0, 0.0

	for i, tc := range want.Cases {
		gotHid, err := enc.HiddenStates(tc.InputIDs)
		if err != nil {
			t.Fatalf("case[%d] HiddenStates: %v", i, err)
		}
		if len(gotHid) != tc.L {
			t.Fatalf("case[%d] len(hidden)=%d, want %d", i, len(gotHid), tc.L)
		}
		gotFlat := flattenHidden(gotHid)
		if len(gotFlat) != len(tc.Hidden) {
			t.Fatalf("case[%d] flat hidden len=%d, want %d", i, len(gotFlat), len(tc.Hidden))
		}
		hCos := cosine(gotFlat, tc.Hidden)
		hDiff := maxAbsDiff(gotFlat, tc.Hidden)
		worstHidCos = min(worstHidCos, hCos)
		worstHidDiff = max(worstHidDiff, hDiff)
		if hCos < minCos {
			t.Errorf("case[%d] (%q) hidden cosine = %.10f < %.5f (max_abs_diff=%.3e)", i, tc.Text, hCos, minCos, hDiff)
		}
		if hDiff > hiddenMaxDiff {
			t.Errorf("case[%d] (%q) hidden max_abs_diff = %.3e > %.0e (cosine=%.10f)", i, tc.Text, hDiff, hiddenMaxDiff, hCos)
		}

		if checkEmbed {
			gotEmb, err := enc.Embed(tc.InputIDs)
			if err != nil {
				t.Fatalf("case[%d] Embed: %v", i, err)
			}
			if len(gotEmb) != len(tc.Embedding) {
				t.Fatalf("case[%d] len(embedding)=%d, want %d", i, len(gotEmb), len(tc.Embedding))
			}
			eCos := cosine(gotEmb, tc.Embedding)
			eDiff := maxAbsDiff(gotEmb, tc.Embedding)
			worstEmbCos = min(worstEmbCos, eCos)
			worstEmbDiff = max(worstEmbDiff, eDiff)
			if eCos < minCos {
				t.Errorf("case[%d] (%q) embedding cosine = %.10f < %.5f (max_abs_diff=%.3e)", i, tc.Text, eCos, minCos, eDiff)
			}
			if eDiff > embedMaxDiff {
				t.Errorf("case[%d] (%q) embedding max_abs_diff = %.3e > %.0e (cosine=%.10f)", i, tc.Text, eDiff, embedMaxDiff, eCos)
			}
		}
	}

	if checkEmbed {
		t.Logf("%s anchor (%d cases): hidden worst_cos=%.10f worst_diff=%.3e; embed worst_cos=%.10f worst_diff=%.3e",
			label, len(want.Cases), worstHidCos, worstHidDiff, worstEmbCos, worstEmbDiff)
	} else {
		t.Logf("%s anchor (%d cases): hidden worst_cos=%.10f worst_diff=%.3e",
			label, len(want.Cases), worstHidCos, worstHidDiff)
	}
}

func TestAnchorEncoderMiniLM(t *testing.T) {
	runEncoderEmbeddingAnchor(t, "all-minilm-l6-v2", "all-minilm-l6-v2", "minilm_golden.json", true, config.PoolMean, 1e-5)
}

func TestAnchorEncoderBGE(t *testing.T) {
	runEncoderEmbeddingAnchor(t, "bge-small-en-v1.5", "bge-small-en-v1.5", "bge_golden.json", true, config.PoolCLS, 1e-5)
}

func TestAnchorEncoderGranite(t *testing.T) {
	runEncoderEmbeddingAnchor(t, "granite-embedding-125m-english", "granite-embedding-125m-english", "granite_golden.json", true, config.PoolCLS, 1e-5)
}

func TestAnchorEncoderE5(t *testing.T) {
	// multilingual-e5-base has 12 layers (hidden_size=768, hidden magnitudes up to
	// ~4.9) and pin_e5.py ran in float32 with 6-decimal rounding. HF's own float64
	// forward differs from e5_golden.json by 1.1712e-5 (max|h64-h32|=1.1521e-5),
	// matching our float64 diff (1.171e-5). Pooled embeddings stay well under 1e-5
	// (6.5e-7). Bound hidden states tightly at 2e-5.
	runEncoderEmbeddingAnchor(t, "multilingual-e5-base", "multilingual-e5-base", "e5_golden.json", true, config.PoolMean, 2e-5)
}

func TestAnchorEncoderXLMR(t *testing.T) {
	// xlm-roberta-base has 12 layers (hidden_size=768, hidden magnitudes up to
	// ~18.5) and pin_xlmr.py ran in float32 with 6-decimal rounding. HF's own
	// float64 forward differs from xlmr_golden.json by 1.2742e-5
	// (max|h64-h32|=1.2899e-5), matching our float64 diff (1.274e-5). Bound tightly
	// at 2e-5.
	runEncoderEmbeddingAnchor(t, "xlm-roberta-base", "xlm-roberta-base", "xlmr_golden.json", false, config.PoolNone, 2e-5)
}

type crossEncoderGoldenCase struct {
	Query        string    `json:"query"`
	Doc          string    `json:"doc"`
	InputIDs     []int     `json:"input_ids"`
	TokenTypeIDs []int     `json:"token_type_ids"`
	Score        []float64 `json:"score"`
}

type crossEncoderGolden struct {
	Model  string                   `json:"model"`
	Labels int                      `json:"labels"`
	Cases  []crossEncoderGoldenCase `json:"cases"`
}

func TestAnchorEncoderCrossEncoder(t *testing.T) {
	ckptDir := requireEncoderModelDir(t, "ms-marco-minilm-l6-v2")

	raw, err := os.ReadFile(filepath.Join("..", "testdata", "aikit", "crossencoder_golden.json"))
	if err != nil {
		t.Fatalf("read crossencoder_golden.json: %v", err)
	}
	var want crossEncoderGolden
	if err := json.Unmarshal(raw, &want); err != nil {
		t.Fatalf("parse crossencoder_golden.json: %v", err)
	}

	enc, err := LoadEncoder(ckptDir)
	if err != nil {
		t.Fatalf("LoadEncoder(%s): %v", ckptDir, err)
	}
	defer enc.Close()

	const maxDiff = 1e-5
	var worstDiff float64
	for i, tc := range want.Cases {
		got, err := enc.Classify(tc.InputIDs, tc.TokenTypeIDs)
		if err != nil {
			t.Fatalf("case[%d] Classify: %v", i, err)
		}
		if len(got) != len(tc.Score) {
			t.Fatalf("case[%d] len(score)=%d, want %d", i, len(got), len(tc.Score))
		}
		d := maxAbsDiff(got, tc.Score)
		worstDiff = max(worstDiff, d)
		if d > maxDiff {
			t.Errorf("case[%d] score=%v want=%v max_abs_diff=%.3e > %.0e", i, got, tc.Score, d, maxDiff)
		}
	}
	t.Logf("ms-marco-minilm-l6-v2 cross-encoder anchor (%d cases): worst_diff=%.3e", len(want.Cases), worstDiff)
}

type spladeGoldenCase struct {
	Text     string    `json:"text"`
	InputIDs []int     `json:"input_ids"`
	Terms    []int     `json:"terms"`
	Weights  []float64 `json:"weights"`
}

type spladeGolden struct {
	Model string             `json:"model"`
	Vocab int                `json:"vocab"`
	Cases []spladeGoldenCase `json:"cases"`
}

func TestAnchorEncoderSPLADE(t *testing.T) {
	ckptDir := requireEncoderModelDir(t, "splade-cocondenser-ensembledistil")

	raw, err := os.ReadFile(filepath.Join("..", "testdata", "aikit", "splade_golden.json"))
	if err != nil {
		t.Fatalf("read splade_golden.json: %v", err)
	}
	var want spladeGolden
	if err := json.Unmarshal(raw, &want); err != nil {
		t.Fatalf("parse splade_golden.json: %v", err)
	}

	enc, err := LoadEncoder(ckptDir)
	if err != nil {
		t.Fatalf("LoadEncoder(%s): %v", ckptDir, err)
	}
	defer enc.Close()

	const maxDiff = 1e-5
	var worstDiff float64
	totalTerms := 0
	for i, tc := range want.Cases {
		gotTerms, gotWeights, err := enc.SPLADE(tc.InputIDs)
		if err != nil {
			t.Fatalf("case[%d] SPLADE: %v", i, err)
		}
		if !slices.Equal(gotTerms, tc.Terms) {
			t.Errorf("case[%d] (%q) terms mismatch: got %d terms %v, want %d terms %v",
				i, tc.Text, len(gotTerms), gotTerms, len(tc.Terms), tc.Terms)
			continue
		}
		d := maxAbsDiff(gotWeights, tc.Weights)
		worstDiff = max(worstDiff, d)
		totalTerms += len(gotTerms)
		if d > maxDiff {
			t.Errorf("case[%d] (%q) weights max_abs_diff = %.3e > %.0e", i, tc.Text, d, maxDiff)
		}
	}
	t.Logf("splade-cocondenser-ensembledistil anchor (%d cases, %d nonzero terms): worst_diff=%.3e",
		len(want.Cases), totalTerms, worstDiff)
}

// --- Committed synthetic encoder tests (no checkpoint download required) ---

type synthTensor struct {
	name  string
	shape []int
	vals  []float32
}

func writeSynthSafetensors(t *testing.T, path string, specs []synthTensor) {
	t.Helper()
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
	hdrBytes, err := json.Marshal(hdr)
	if err != nil {
		t.Fatal(err)
	}
	buf := make([]byte, 8+len(hdrBytes)+len(payload))
	binary.LittleEndian.PutUint64(buf[:8], uint64(len(hdrBytes)))
	copy(buf[8:], hdrBytes)
	copy(buf[8+len(hdrBytes):], payload)
	if err := os.WriteFile(path, buf, 0o644); err != nil {
		t.Fatal(err)
	}
}

type synthEncoderOpts struct {
	modelType      string // "bert", "roberta", "xlm-roberta"
	prefix         string // "", "bert.", "roberta."
	padTokenID     int
	typeVocabSize  int
	maxPos         int
	pooling        string // "", "mean", "cls", "splade"
	normalize      bool
	withPooler     bool
	withClassifier bool
	withMLM        bool
	explicitDec    bool // if true, also write cls.predictions.decoder.{weight,bias}
	posRows        []float32
}

func buildSynthEncoder(t *testing.T, dir string, opts synthEncoderOpts) {
	t.Helper()
	if opts.modelType == "" {
		opts.modelType = "bert"
	}
	if opts.typeVocabSize == 0 {
		opts.typeVocabSize = 2
	}
	if opts.maxPos == 0 {
		opts.maxPos = 16
	}
	const (
		vocab = 12
		hid   = 4
		heads = 2
		inter = 6
	)
	cfgJSON := fmt.Sprintf(`{
		"model_type": %q,
		"vocab_size": %d,
		"hidden_size": %d,
		"num_hidden_layers": 1,
		"num_attention_heads": %d,
		"intermediate_size": %d,
		"max_position_embeddings": %d,
		"type_vocab_size": %d,
		"layer_norm_eps": 1e-12,
		"hidden_act": "gelu",
		"pad_token_id": %d,
		"position_embedding_type": "absolute",
		"id2label": {"0": "LABEL_0"}
	}`, opts.modelType, vocab, hid, heads, inter, opts.maxPos, opts.typeVocabSize, opts.padTokenID)
	if err := os.WriteFile(filepath.Join(dir, "config.json"), []byte(cfgJSON), 0o644); err != nil {
		t.Fatal(err)
	}

	if opts.pooling == "mean" || opts.pooling == "cls" {
		mods := []map[string]any{
			{"idx": 0, "name": "0", "path": "", "type": "sentence_transformers.models.Transformer"},
			{"idx": 1, "name": "1", "path": "1_Pooling", "type": "sentence_transformers.models.Pooling"},
		}
		if opts.normalize {
			mods = append(mods, map[string]any{"idx": 2, "name": "2", "path": "2_Normalize", "type": "sentence_transformers.models.Normalize"})
		}
		mb, _ := json.Marshal(mods)
		if err := os.WriteFile(filepath.Join(dir, "modules.json"), mb, 0o644); err != nil {
			t.Fatal(err)
		}
		if err := os.MkdirAll(filepath.Join(dir, "1_Pooling"), 0o755); err != nil {
			t.Fatal(err)
		}
		pc := fmt.Sprintf(`{
			"word_embedding_dimension": %d,
			"pooling_mode_cls_token": %v,
			"pooling_mode_mean_tokens": %v,
			"pooling_mode_max_tokens": false,
			"pooling_mode_mean_sqrt_len_tokens": false
		}`, hid, opts.pooling == "cls", opts.pooling == "mean")
		if err := os.WriteFile(filepath.Join(dir, "1_Pooling", "config.json"), []byte(pc), 0o644); err != nil {
			t.Fatal(err)
		}
	} else if opts.pooling == "splade" {
		if err := os.WriteFile(filepath.Join(dir, "modules.json"), []byte(`[
			{"idx": 0, "name": "0", "path": "", "type": "sentence_transformers.sparse_encoder.models.MLMTransformer"},
			{"idx": 1, "name": "1", "path": "1_SpladePooling", "type": "sentence_transformers.sparse_encoder.models.SpladePooling"}
		]`), 0o644); err != nil {
			t.Fatal(err)
		}
	}

	fill := func(n, seed int, scale float32) []float32 {
		v := make([]float32, n)
		for i := range n {
			v[i] = float32((((i+1)*seed+3)%13)-6) * scale
		}
		return v
	}
	lnW := func(n int) []float32 {
		v := make([]float32, n)
		for i := range n {
			v[i] = 1.0 + float32(i)*0.1
		}
		return v
	}
	lnB := func(n int) []float32 {
		v := make([]float32, n)
		for i := range n {
			v[i] = float32(i-1) * 0.05
		}
		return v
	}

	posVals := opts.posRows
	if posVals == nil {
		posVals = fill(opts.maxPos*hid, 5, 0.07)
	}
	wordVals := fill(vocab*hid, 3, 0.25)

	pfx := opts.prefix
	lpfx := pfx + "encoder.layer.0."
	specs := []synthTensor{
		{pfx + "embeddings.word_embeddings.weight", []int{vocab, hid}, wordVals},
		{pfx + "embeddings.position_embeddings.weight", []int{opts.maxPos, hid}, posVals},
		{pfx + "embeddings.token_type_embeddings.weight", []int{opts.typeVocabSize, hid}, fill(opts.typeVocabSize*hid, 11, 0.15)},
		{pfx + "embeddings.LayerNorm.weight", []int{hid}, lnW(hid)},
		{pfx + "embeddings.LayerNorm.bias", []int{hid}, lnB(hid)},

		{lpfx + "attention.self.query.weight", []int{hid, hid}, fill(hid*hid, 7, 0.2)},
		{lpfx + "attention.self.query.bias", []int{hid}, fill(hid, 13, 0.1)},
		{lpfx + "attention.self.key.weight", []int{hid, hid}, fill(hid*hid, 17, 0.2)},
		{lpfx + "attention.self.key.bias", []int{hid}, fill(hid, 19, 0.1)},
		{lpfx + "attention.self.value.weight", []int{hid, hid}, fill(hid*hid, 23, 0.2)},
		{lpfx + "attention.self.value.bias", []int{hid}, fill(hid, 29, 0.1)},
		{lpfx + "attention.output.dense.weight", []int{hid, hid}, fill(hid*hid, 31, 0.2)},
		{lpfx + "attention.output.dense.bias", []int{hid}, fill(hid, 37, 0.1)},
		{lpfx + "attention.output.LayerNorm.weight", []int{hid}, lnW(hid)},
		{lpfx + "attention.output.LayerNorm.bias", []int{hid}, lnB(hid)},

		{lpfx + "intermediate.dense.weight", []int{inter, hid}, fill(inter*hid, 41, 0.25)},
		{lpfx + "intermediate.dense.bias", []int{inter}, fill(inter, 43, 0.1)},
		{lpfx + "output.dense.weight", []int{hid, inter}, fill(hid*inter, 47, 0.2)},
		{lpfx + "output.dense.bias", []int{hid}, fill(hid, 53, 0.1)},
		{lpfx + "output.LayerNorm.weight", []int{hid}, lnW(hid)},
		{lpfx + "output.LayerNorm.bias", []int{hid}, lnB(hid)},
	}

	if opts.withPooler || opts.withClassifier {
		specs = append(specs,
			synthTensor{pfx + "pooler.dense.weight", []int{hid, hid}, fill(hid*hid, 59, 0.2)},
			synthTensor{pfx + "pooler.dense.bias", []int{hid}, fill(hid, 61, 0.1)},
		)
	}
	if opts.withClassifier {
		specs = append(specs,
			synthTensor{"classifier.weight", []int{1, hid}, fill(hid, 67, 0.3)},
			synthTensor{"classifier.bias", []int{1}, []float32{0.125}},
		)
	}
	if opts.withMLM {
		mlmBias := fill(vocab, 79, 0.15)
		specs = append(specs,
			synthTensor{"cls.predictions.transform.dense.weight", []int{hid, hid}, fill(hid*hid, 71, 0.2)},
			synthTensor{"cls.predictions.transform.dense.bias", []int{hid}, fill(hid, 73, 0.1)},
			synthTensor{"cls.predictions.transform.LayerNorm.weight", []int{hid}, lnW(hid)},
			synthTensor{"cls.predictions.transform.LayerNorm.bias", []int{hid}, lnB(hid)},
			synthTensor{"cls.predictions.bias", []int{vocab}, mlmBias},
		)
		if opts.explicitDec {
			specs = append(specs,
				synthTensor{"cls.predictions.decoder.weight", []int{vocab, hid}, wordVals},
				synthTensor{"cls.predictions.decoder.bias", []int{vocab}, mlmBias},
			)
		}
	}

	writeSynthSafetensors(t, filepath.Join(dir, "model.safetensors"), specs)
}

// TestEncoderBidirectionalAttention verifies that earlier tokens attend to later
// tokens (bidirectional, not causal): mutating token 2 must change token 0's
// hidden state.
func TestEncoderBidirectionalAttention(t *testing.T) {
	t.Parallel()
	dir := t.TempDir()
	buildSynthEncoder(t, dir, synthEncoderOpts{modelType: "bert"})

	enc, err := LoadEncoder(dir)
	if err != nil {
		t.Fatalf("LoadEncoder: %v", err)
	}
	defer enc.Close()

	hA, err := enc.HiddenStates([]int{1, 3, 5})
	if err != nil {
		t.Fatalf("HiddenStates(A): %v", err)
	}
	hB, err := enc.HiddenStates([]int{1, 3, 9})
	if err != nil {
		t.Fatalf("HiddenStates(B): %v", err)
	}
	diffPos0 := maxAbsDiff(hA[0], hB[0])
	if diffPos0 < 1e-4 {
		t.Fatalf("mutating token 2 changed token 0 by only %.3e; attention appears causal instead of bidirectional", diffPos0)
	}
}

// TestEncoderPostLayerNormAndGELU verifies the exact 1-layer post-LayerNorm
// residual order and exact-erf GELU activation against an independent scalar
// reference over the same synthetic checkpoint.
func TestEncoderPostLayerNormAndGELU(t *testing.T) {
	t.Parallel()
	dir := t.TempDir()
	buildSynthEncoder(t, dir, synthEncoderOpts{modelType: "bert"})

	enc, err := LoadEncoder(dir)
	if err != nil {
		t.Fatalf("LoadEncoder: %v", err)
	}
	defer enc.Close()

	ids := []int{2, 5, 8}
	got, err := enc.HiddenStates(ids)
	if err != nil {
		t.Fatalf("HiddenStates: %v", err)
	}

	// Independent reference calculation checking post-norm placement and exact-erf GELU.
	x, err := enc.embed(ids, nil)
	if err != nil {
		t.Fatalf("embed: %v", err)
	}
	l := &enc.layers[0]
	attnOut := enc.attention(l, x)
	for pos := range x {
		// Post-LayerNorm: LayerNorm(attnOut + residual)
		x[pos] = layerNorm(addVectors(attnOut[pos], x[pos]), l.attnLN, l.attnLNBias, enc.cfg.LayerNormEps)
	}
	inter := linearBatch(x, l.interWeight, l.interBias, enc.cfg.IntermediateSize, enc.cfg.HiddenSize)
	for pos := range inter {
		for i, v := range inter[pos] {
			inter[pos][i] = 0.5 * v * (1.0 + math.Erf(v/math.Sqrt2))
		}
	}
	mlpOut := linearBatch(inter, l.outWeight, l.outBias, enc.cfg.HiddenSize, enc.cfg.IntermediateSize)
	for pos := range x {
		x[pos] = layerNorm(addVectors(mlpOut[pos], x[pos]), l.outLN, l.outLNBias, enc.cfg.LayerNormEps)
	}

	if diff := maxAbsDiff(flattenHidden(got), flattenHidden(x)); diff > 1e-13 {
		t.Fatalf("1-layer post-LN + exact-erf GELU mismatch: max_abs_diff = %.3e > 1e-13", diff)
	}

	// Verify exact-erf GELU differs visibly from tanh-approx GELU on this input,
	// so swapping GELU form cannot go undetected.
	xTanh, _ := enc.embed(ids, nil)
	attnOut2 := enc.attention(l, xTanh)
	for pos := range xTanh {
		xTanh[pos] = layerNorm(addVectors(attnOut2[pos], xTanh[pos]), l.attnLN, l.attnLNBias, enc.cfg.LayerNormEps)
	}
	interTanh := linearBatch(xTanh, l.interWeight, l.interBias, enc.cfg.IntermediateSize, enc.cfg.HiddenSize)
	c := math.Sqrt(2.0 / math.Pi)
	for pos := range interTanh {
		for i, v := range interTanh[pos] {
			interTanh[pos][i] = 0.5 * v * (1.0 + math.Tanh(c*(v+0.044715*v*v*v)))
		}
	}
	mlpTanh := linearBatch(interTanh, l.outWeight, l.outBias, enc.cfg.HiddenSize, enc.cfg.IntermediateSize)
	for pos := range xTanh {
		xTanh[pos] = layerNorm(addVectors(mlpTanh[pos], xTanh[pos]), l.outLN, l.outLNBias, enc.cfg.LayerNormEps)
	}
	if diff := maxAbsDiff(flattenHidden(got), flattenHidden(xTanh)); diff < 1e-5 {
		t.Fatalf("exact-erf GELU vs tanh-approx GELU diff = %.3e < 1e-5; test lacks GELU sensitivity", diff)
	}
}

// TestEncoderRoBERTaPositionOffset verifies that roberta and xlm-roberta shift
// non-padding position IDs by pad_token_id+1 (and leave pad tokens at pad_token_id).
func TestEncoderRoBERTaPositionOffset(t *testing.T) {
	t.Parallel()

	const hid = 4
	const maxPos = 16
	// Build a BERT position table and a RoBERTa/XLM-R table shifted by +2 rows so
	// RoBERTa pos 2,3,4 equals BERT pos 0,1,2.
	bertPos := make([]float32, maxPos*hid)
	robPos := make([]float32, maxPos*hid)
	for r := range maxPos {
		for c := range hid {
			bertPos[r*hid+c] = float32(r*hid+c+1) * 0.03
		}
	}
	copy(robPos[2*hid:], bertPos[:(maxPos-2)*hid])

	dirBert := t.TempDir()
	dirRob := t.TempDir()
	dirXLMR := t.TempDir()
	buildSynthEncoder(t, dirBert, synthEncoderOpts{modelType: "bert", typeVocabSize: 1, posRows: bertPos})
	buildSynthEncoder(t, dirRob, synthEncoderOpts{modelType: "roberta", padTokenID: 1, typeVocabSize: 1, posRows: robPos})
	buildSynthEncoder(t, dirXLMR, synthEncoderOpts{modelType: "xlm-roberta", prefix: "roberta.", padTokenID: 1, typeVocabSize: 1, posRows: robPos})

	mBert, err := LoadEncoder(dirBert)
	if err != nil {
		t.Fatalf("LoadEncoder(bert): %v", err)
	}
	defer mBert.Close()
	mRob, err := LoadEncoder(dirRob)
	if err != nil {
		t.Fatalf("LoadEncoder(roberta): %v", err)
	}
	defer mRob.Close()
	mXLMR, err := LoadEncoder(dirXLMR)
	if err != nil {
		t.Fatalf("LoadEncoder(xlm-roberta): %v", err)
	}
	defer mXLMR.Close()

	// Non-pad tokens (pad_token_id=1, so avoid id=1): RoBERTa/XLM-R positions [2,3,4]
	// must match BERT positions [0,1,2] bit-for-bit.
	ids := []int{0, 4, 7}
	hBert, err := mBert.HiddenStates(ids)
	if err != nil {
		t.Fatal(err)
	}
	hRob, err := mRob.HiddenStates(ids)
	if err != nil {
		t.Fatal(err)
	}
	hXLMR, err := mXLMR.HiddenStates(ids)
	if err != nil {
		t.Fatal(err)
	}
	if diff := maxAbsDiff(flattenHidden(hBert), flattenHidden(hRob)); diff != 0 {
		t.Fatalf("roberta shifted pos vs bert max_abs_diff = %.3e, want 0", diff)
	}
	if diff := maxAbsDiff(flattenHidden(hBert), flattenHidden(hXLMR)); diff != 0 {
		t.Fatalf("xlm-roberta shifted pos vs bert max_abs_diff = %.3e, want 0", diff)
	}

	// Verify pad-aware position IDs: [0, 4, 1 (pad), 7] -> [2, 3, 1, 4].
	gotPos := mRob.positionIDs([]int{0, 4, 1, 7})
	wantPos := []int{2, 3, 1, 4}
	if !slices.Equal(gotPos, wantPos) {
		t.Fatalf("roberta positionIDs([0,4,1,7]) = %v, want %v", gotPos, wantPos)
	}
}

// TestEncoderPoolingModes verifies mean vs CLS pooling and optional L2 normalization.
func TestEncoderPoolingModes(t *testing.T) {
	t.Parallel()

	dirMean := t.TempDir()
	dirCLS := t.TempDir()
	dirMeanRaw := t.TempDir()
	buildSynthEncoder(t, dirMean, synthEncoderOpts{pooling: "mean", normalize: true})
	buildSynthEncoder(t, dirCLS, synthEncoderOpts{pooling: "cls", normalize: true})
	buildSynthEncoder(t, dirMeanRaw, synthEncoderOpts{pooling: "mean", normalize: false})

	mMean, err := LoadEncoder(dirMean)
	if err != nil {
		t.Fatal(err)
	}
	defer mMean.Close()
	mCLS, err := LoadEncoder(dirCLS)
	if err != nil {
		t.Fatal(err)
	}
	defer mCLS.Close()
	mMeanRaw, err := LoadEncoder(dirMeanRaw)
	if err != nil {
		t.Fatal(err)
	}
	defer mMeanRaw.Close()

	ids := []int{1, 4, 9}
	hid, err := mMean.HiddenStates(ids)
	if err != nil {
		t.Fatal(err)
	}
	embMean, err := mMean.Embed(ids)
	if err != nil {
		t.Fatal(err)
	}
	embCLS, err := mCLS.Embed(ids)
	if err != nil {
		t.Fatal(err)
	}
	embMeanRaw, err := mMeanRaw.Embed(ids)
	if err != nil {
		t.Fatal(err)
	}

	// Check unit L2 norm on normalized embeddings.
	if n := math.Sqrt(dot(embMean, embMean)); math.Abs(n-1.0) > 1e-12 {
		t.Errorf("mean normalized L2 norm = %.15f, want 1", n)
	}
	if n := math.Sqrt(dot(embCLS, embCLS)); math.Abs(n-1.0) > 1e-12 {
		t.Errorf("cls normalized L2 norm = %.15f, want 1", n)
	}
	// Mean and CLS must differ meaningfully.
	if diff := maxAbsDiff(embMean, embCLS); diff < 1e-2 {
		t.Errorf("mean and cls embeddings too close: max_abs_diff = %.3e", diff)
	}
	// Check raw mean equals manual average of hid, and normalized mean equals raw/||raw||.
	wantMean := make([]float64, len(hid[0]))
	for pos := range hid {
		for d := range wantMean {
			wantMean[d] += hid[pos][d] / float64(len(hid))
		}
	}
	if diff := maxAbsDiff(embMeanRaw, wantMean); diff > 1e-14 {
		t.Errorf("raw mean mismatch: %.3e", diff)
	}
	norm := math.Sqrt(dot(wantMean, wantMean))
	for d := range wantMean {
		wantMean[d] /= norm
	}
	if diff := maxAbsDiff(embMean, wantMean); diff > 1e-14 {
		t.Errorf("normalized mean mismatch: %.3e", diff)
	}
	// CLS must equal normalized hid[0].
	wantCLS := slices.Clone(hid[0])
	normCLS := math.Sqrt(dot(wantCLS, wantCLS))
	for d := range wantCLS {
		wantCLS[d] /= normCLS
	}
	if diff := maxAbsDiff(embCLS, wantCLS); diff > 1e-14 {
		t.Errorf("normalized cls mismatch: %.3e", diff)
	}
}

// TestEncoderCrossEncoderHead verifies token_type_ids sensitivity and the
// BertPooler (dense + tanh) -> classifier linear head.
func TestEncoderCrossEncoderHead(t *testing.T) {
	t.Parallel()
	dir := t.TempDir()
	buildSynthEncoder(t, dir, synthEncoderOpts{prefix: "bert.", withClassifier: true})

	enc, err := LoadEncoder(dir)
	if err != nil {
		t.Fatalf("LoadEncoder: %v", err)
	}
	defer enc.Close()

	ids := []int{1, 3, 2, 7, 9}
	ttPair := []int{0, 0, 0, 1, 1}
	ttZero := []int{0, 0, 0, 0, 0}

	scorePair, err := enc.Classify(ids, ttPair)
	if err != nil {
		t.Fatalf("Classify(pair): %v", err)
	}
	scoreZero, err := enc.Classify(ids, ttZero)
	if err != nil {
		t.Fatalf("Classify(zero): %v", err)
	}
	if len(scorePair) != 1 {
		t.Fatalf("len(score) = %d, want 1", len(scorePair))
	}
	if math.Abs(scorePair[0]-scoreZero[0]) < 1e-4 {
		t.Fatalf("token_type_ids had negligible effect: pair=%g zero=%g", scorePair[0], scoreZero[0])
	}

	// Verify exact pooler -> tanh -> classifier computation.
	hid, err := enc.HiddenStatesWithTokenTypes(ids, ttPair)
	if err != nil {
		t.Fatal(err)
	}
	pooled := linear(hid[0], enc.poolerWeight, enc.poolerBias, enc.cfg.HiddenSize, enc.cfg.HiddenSize)
	for i := range pooled {
		pooled[i] = fmath.Tanh(pooled[i])
	}
	want := linear(pooled, enc.classifierWeight, enc.classifierBias, 1, enc.cfg.HiddenSize)
	if diff := math.Abs(scorePair[0] - want[0]); diff > 1e-14 {
		t.Fatalf("Classify score diff = %.3e > 1e-14", diff)
	}
}

// TestEncoderSPLADEAndTiedMLMHead verifies that:
//  1. A checkpoint omitting cls.predictions.decoder.{weight,bias} produces
//     bit-identical SPLADE terms and weights to one storing them explicitly tied
//     to word_embeddings.weight and cls.predictions.bias.
//  2. SPLADE applies log(1 + ReLU(logits)) and max-pools over token positions.
func TestEncoderSPLADEAndTiedMLMHead(t *testing.T) {
	t.Parallel()

	dirTied := t.TempDir()
	dirExplicit := t.TempDir()
	buildSynthEncoder(t, dirTied, synthEncoderOpts{prefix: "bert.", pooling: "splade", withMLM: true, explicitDec: false})
	buildSynthEncoder(t, dirExplicit, synthEncoderOpts{prefix: "bert.", pooling: "splade", withMLM: true, explicitDec: true})

	mTied, err := LoadEncoder(dirTied)
	if err != nil {
		t.Fatalf("LoadEncoder(tied): %v", err)
	}
	defer mTied.Close()
	mExp, err := LoadEncoder(dirExplicit)
	if err != nil {
		t.Fatalf("LoadEncoder(explicit): %v", err)
	}
	defer mExp.Close()

	// Verify zero-copy tie to word_embeddings.weight.
	if &mTied.mlmDecoderWeight.view.Raw[0] != &mTied.wordEmbeddings.Raw[0] {
		t.Fatal("tied MLM decoder weight did not alias word_embeddings.weight")
	}

	ids := []int{1, 4, 7, 10}
	termsTied, weightsTied, err := mTied.SPLADE(ids)
	if err != nil {
		t.Fatalf("SPLADE(tied): %v", err)
	}
	termsExp, weightsExp, err := mExp.SPLADE(ids)
	if err != nil {
		t.Fatalf("SPLADE(explicit): %v", err)
	}
	if !slices.Equal(termsTied, termsExp) || maxAbsDiff(weightsTied, weightsExp) != 0 {
		t.Fatalf("tied vs explicit MLM decoder mismatch: tied=(%v,%v) explicit=(%v,%v)",
			termsTied, weightsTied, termsExp, weightsExp)
	}
	if len(termsTied) == 0 {
		t.Fatal("expected at least one nonzero SPLADE term")
	}

	// Verify exact log(1 + ReLU) + max-pool against MLMLogits.
	logits, err := mTied.MLMLogits(ids, nil)
	if err != nil {
		t.Fatal(err)
	}
	var wantTerms []int
	var wantWeights []float64
	for v := range mTied.cfg.VocabSize {
		best := 0.0
		for pos := range logits {
			if logits[pos][v] > 0 {
				val := math.Log1p(logits[pos][v])
				if val > best {
					best = val
				}
			}
		}
		if best > 0 {
			wantTerms = append(wantTerms, v)
			wantWeights = append(wantWeights, best)
		}
	}
	if !slices.Equal(termsTied, wantTerms) {
		t.Fatalf("SPLADE terms = %v, want %v", termsTied, wantTerms)
	}
	if diff := maxAbsDiff(weightsTied, wantWeights); diff > 1e-14 {
		t.Fatalf("SPLADE weights diff = %.3e > 1e-14", diff)
	}
}

// TestEncoderSyntheticBitIdentity pins the exact IEEE-754 output hash of a
// synthetic encoder across architectures (arm64 and amd64).
func TestEncoderSyntheticBitIdentity(t *testing.T) {
	t.Parallel()
	dir := t.TempDir()
	buildSynthEncoder(t, dir, synthEncoderOpts{
		prefix:         "bert.",
		pooling:        "mean",
		normalize:      true,
		withClassifier: true,
		withMLM:        true,
	})

	enc, err := LoadEncoder(dir)
	if err != nil {
		t.Fatal(err)
	}
	defer enc.Close()

	ids := []int{1, 4, 7, 10}
	tt := []int{0, 0, 1, 1}
	hid, err := enc.HiddenStatesWithTokenTypes(ids, tt)
	if err != nil {
		t.Fatal(err)
	}
	emb, err := enc.Embed(ids)
	if err != nil {
		t.Fatal(err)
	}
	cls, err := enc.Classify(ids, tt)
	if err != nil {
		t.Fatal(err)
	}
	_, spW, err := enc.SPLADE(ids)
	if err != nil {
		t.Fatal(err)
	}

	var all []float64
	all = append(all, flattenHidden(hid)...)
	all = append(all, emb...)
	all = append(all, cls...)
	all = append(all, spW...)

	gotHash := hashFloat64s(all)
	t.Logf("synthetic encoder bit-identity sha256=%s", gotHash)
	const wantHash = "3b423b6aa54fd4135a5f165a518642977a095c6312ed43b72c96cc1921ae2de5"
	if gotHash != wantHash {
		t.Errorf("synthetic encoder sha256 = %s, want %s", gotHash, wantHash)
	}
}

func TestEncoderAfterCloseReturnsError(t *testing.T) {
	t.Parallel()
	dir := t.TempDir()
	buildSynthEncoder(t, dir, synthEncoderOpts{prefix: "bert.", pooling: "mean", withClassifier: true, withMLM: true})

	enc, err := LoadEncoder(dir)
	if err != nil {
		t.Fatal(err)
	}
	if err := enc.Close(); err != nil {
		t.Fatal(err)
	}
	if _, err := enc.HiddenStates([]int{1, 2}); err == nil {
		t.Error("HiddenStates after Close succeeded")
	}
	if _, err := enc.Embed([]int{1, 2}); err == nil {
		t.Error("Embed after Close succeeded")
	}
	if _, err := enc.Classify([]int{1, 2}, nil); err == nil {
		t.Error("Classify after Close succeeded")
	}
	if _, _, err := enc.SPLADE([]int{1, 2}); err == nil {
		t.Error("SPLADE after Close succeeded")
	}
}
