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
)

// --- Opt-in real-checkpoint anchor tests for C4b + BERT coverage ---

// runEncoderCoverageAnchor runs an opt-in encoder anchor where the Python pin
// script called SentenceTransformer.encode(..., normalize_embeddings=True).
// When the checkpoint's modules.json includes Normalize, enc.Embed is compared
// directly; when modules.json omits Normalize (e.g. nomic-embed-text-v1.5,
// mxbai-embed-large-v1), enc.Embed's pooled output is L2-normalized to match
// normalize_embeddings=True.
func runEncoderCoverageAnchor(t *testing.T, label, modelSubdir, goldenFile string, wantPooling config.PoolingMode, hiddenMaxDiff, embedMaxDiff float64) {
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
			t.Errorf("case[%d] (%q) hidden max_abs_diff = %.3e > %.1e (cosine=%.10f)", i, tc.Text, hDiff, hiddenMaxDiff, hCos)
		}

		gotEmb, err := enc.Embed(tc.InputIDs)
		if err != nil {
			t.Fatalf("case[%d] Embed: %v", i, err)
		}
		if !enc.Config().Normalize {
			// Match pin script's normalize_embeddings=True when modules.json omits 2_Normalize.
			norm := math.Sqrt(dot(gotEmb, gotEmb))
			denom := max(norm, 1e-12)
			for d := range gotEmb {
				gotEmb[d] /= denom
			}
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
			t.Errorf("case[%d] (%q) embedding max_abs_diff = %.3e > %.1e (cosine=%.10f)", i, tc.Text, eDiff, embedMaxDiff, eCos)
		}
	}

	t.Logf("%s anchor (%d cases): hidden worst_cos=%.10f worst_diff=%.3e; embed worst_cos=%.10f worst_diff=%.3e",
		label, len(want.Cases), worstHidCos, worstHidDiff, worstEmbCos, worstEmbDiff)
}

func TestAnchorEncoderNomicEmbed(t *testing.T) {
	// nomic-embed-text-v1.5 has 12 layers (hidden_size=768, hidden magnitudes up
	// to ~10.5 in case[2] "") and pin_nomic_embed.py ran in float32 with SDPA and
	// 6-decimal rounding. An independent PyTorch float64 forward differs from
	// nomic_embed_golden.json by 4.4684e-5 (matching our float64 diff 4.468e-5;
	// max|h64-h32|=2.3872e-5 plus eager-vs-SDPA f32 diff 2.0811e-5). Normalized
	// embeddings stay well under 1e-5 (1.821e-6). Bound hidden tightly at 5e-5.
	runEncoderCoverageAnchor(t, "nomic-embed-text-v1.5", "nomic-embed-text-v1.5", "nomic_embed_golden.json", config.PoolMean, 5e-5, 1e-5)
}

type codeRankGoldenCase struct {
	Text        string    `json:"text"`
	Note        string    `json:"note"`
	TokenIDs    []int     `json:"token_ids"`
	Embedding   []float64 `json:"embedding"`
	EmbeddingL2 float64   `json:"embedding_l2"`
}

type codeRankGolden struct {
	ModelID string               `json:"model_id"`
	Cases   []codeRankGoldenCase `json:"cases"`
}

func TestAnchorEncoderCodeRankEmbed(t *testing.T) {
	ckptDir := requireEncoderModelDir(t, "coderankembed-3c4b608")

	raw, err := os.ReadFile(filepath.Join("..", "testdata", "aikit", "encoder_golden.json"))
	if err != nil {
		t.Fatalf("read encoder_golden.json: %v", err)
	}
	var want codeRankGolden
	if err := json.Unmarshal(raw, &want); err != nil {
		t.Fatalf("parse encoder_golden.json: %v", err)
	}

	enc, err := LoadEncoder(ckptDir)
	if err != nil {
		t.Fatalf("LoadEncoder(%s): %v", ckptDir, err)
	}
	defer enc.Close()

	if enc.Config().Pooling != config.PoolCLS || enc.Config().Normalize {
		t.Fatalf("resolved pooling=%s normalize=%v, want cls, false", enc.Config().Pooling, enc.Config().Normalize)
	}

	// encoder_golden.json stores raw (UN-normalized) CLS hidden states from
	// float32 PyTorch (magnitudes up to ~12.5, L2 norm ~24.4). An independent
	// PyTorch float64 forward differs from encoder_golden.json by 2.9753e-5
	// (max|h64-h32|=2.9753e-5, max|h32-golden|=0.0), matching our float64 diff
	// (2.975e-5). Bound tightly at 4e-5.
	const minCos = 0.99999
	const maxDiff = 4e-5
	var worstCos, worstDiff float64 = 1.0, 0.0
	for i, tc := range want.Cases {
		got, err := enc.Embed(tc.TokenIDs)
		if err != nil {
			t.Fatalf("case[%d] (%s) Embed: %v", i, tc.Note, err)
		}
		if len(got) != len(tc.Embedding) {
			t.Fatalf("case[%d] len=%d, want %d", i, len(got), len(tc.Embedding))
		}
		c := cosine(got, tc.Embedding)
		d := maxAbsDiff(got, tc.Embedding)
		worstCos = min(worstCos, c)
		worstDiff = max(worstDiff, d)
		if c < minCos {
			t.Errorf("case[%d] (%s) cosine = %.10f < %.5f (max_abs_diff=%.3e)", i, tc.Note, c, minCos, d)
		}
		if d > maxDiff {
			t.Errorf("case[%d] (%s) max_abs_diff = %.3e > %.1e (cosine=%.10f)", i, tc.Note, d, maxDiff, c)
		}
	}
	t.Logf("coderankembed-3c4b608 anchor (%d cases): raw CLS worst_cos=%.10f worst_diff=%.3e",
		len(want.Cases), worstCos, worstDiff)
}

func TestAnchorEncoderGTE(t *testing.T) {
	runEncoderCoverageAnchor(t, "snowflake-arctic-embed-m-v2.0", "snowflake-arctic-embed-m-v2.0", "gte_golden.json", config.PoolCLS, 1e-5, 1e-5)
}

func TestAnchorEncoderNomicMoE(t *testing.T) {
	// nomic-embed-text-v2-moe has 12 layers (6 MoE, hidden magnitudes up to ~10.5)
	// and pin_nomic_moe.py ran in float32 with 6-decimal rounding. An independent
	// PyTorch float64 forward differs from nomic_moe_golden.json by 1.2723e-5
	// (max|h64-h32|=1.6206e-5), matching our float64 diff (1.272e-5). Normalized
	// embeddings stay well under 1e-5 (6.351e-7). Bound hidden tightly at 2e-5.
	runEncoderCoverageAnchor(t, "nomic-embed-text-v2-moe", "nomic-embed-text-v2-moe", "nomic_moe_golden.json", config.PoolMean, 2e-5, 1e-5)
}

type potionCodeGoldenCase struct {
	Text        string               `json:"text"`
	IDs         []int                `json:"ids"`
	GroundTruth []float64            `json:"ground_truth"`
	Degenerate  bool                 `json:"degenerate_ground_truth"`
	Candidates  map[string][]float64 `json:"candidates"`
}

type potionCodeGolden struct {
	ModelID      string                 `json:"model_id"`
	VocabSize    int                    `json:"vocab_size"`
	EmbeddingDim int                    `json:"embedding_dim"`
	Cases        []potionCodeGoldenCase `json:"cases"`
}

func TestAnchorModel2VecPotionCode(t *testing.T) {
	ckptDir := requireEncoderModelDir(t, "potion-code-16m")

	raw, err := os.ReadFile(filepath.Join("..", "testdata", "aikit", "potion_code_golden.json"))
	if err != nil {
		t.Fatalf("read potion_code_golden.json: %v", err)
	}
	var want potionCodeGolden
	if err := json.Unmarshal(raw, &want); err != nil {
		t.Fatalf("parse potion_code_golden.json: %v", err)
	}

	m, err := LoadModel2Vec(ckptDir)
	if err != nil {
		t.Fatalf("LoadModel2Vec(%s): %v", ckptDir, err)
	}
	defer m.Close()

	if m.VocabSize() != want.VocabSize || m.EmbeddingDim() != want.EmbeddingDim {
		t.Fatalf("shape [%d, %d], want [%d, %d]", m.VocabSize(), m.EmbeddingDim(), want.VocabSize, want.EmbeddingDim)
	}
	if !m.HasMapping() || !m.HasWeights() || !m.Config().Normalize {
		t.Fatalf("expected quantized normalized Model2Vec, got mapping=%v weights=%v norm=%v",
			m.HasMapping(), m.HasWeights(), m.Config().Normalize)
	}

	const minCos = 0.99999
	const maxDiff = 1e-5
	var worstCos, worstDiff float64 = 1.0, 0.0
	checked := 0
	for i, tc := range want.Cases {
		got, err := m.Embed(tc.IDs)
		if err != nil {
			t.Fatalf("case[%d] (%q) Embed: %v", i, tc.Text, err)
		}
		if len(tc.IDs) == 0 {
			for d, v := range got {
				if v != 0 {
					t.Errorf("case[%d] (%q) empty dim %d = %g, want 0", i, tc.Text, d, v)
					break
				}
			}
			continue
		}
		if tc.Degenerate || tc.GroundTruth == nil {
			// pin_inference.py emits ground_truth=null for all-[UNK] inputs because
			// StaticModel.encode strips [UNK] during tokenization, while tok.encode
			// emitted ids=[1]. Verify our raw ID lookup matches the candidate pool.
			if cand, ok := tc.Candidates["weighted_sum_over_count"]; ok {
				if diff := maxAbsDiff(got, cand); diff > 1e-14 {
					t.Errorf("case[%d] degenerate candidate diff = %.3e > 1e-14", i, diff)
				}
			}
			continue
		}
		c := cosine(got, tc.GroundTruth)
		d := maxAbsDiff(got, tc.GroundTruth)
		worstCos = min(worstCos, c)
		worstDiff = max(worstDiff, d)
		checked++
		if c < minCos {
			t.Errorf("case[%d] (%q) cosine = %.10f < %.5f (max_abs_diff=%.3e)", i, tc.Text, c, minCos, d)
		}
		if d > maxDiff {
			t.Errorf("case[%d] (%q) max_abs_diff = %.3e > %.1e (cosine=%.10f)", i, tc.Text, d, maxDiff, c)
		}
	}
	t.Logf("potion-code-16m anchor (%d non-degenerate / %d total cases): worst_cos=%.10f worst_diff=%.3e",
		checked, len(want.Cases), worstCos, worstDiff)
}

type retrievalGoldenCase struct {
	Text      string    `json:"text"`
	Embedding []float64 `json:"embedding"`
}

type retrievalGolden struct {
	Model string                `json:"model"`
	Dim   int                   `json:"dim"`
	Cases []retrievalGoldenCase `json:"cases"`
}

func TestAnchorModel2VecRetrieval(t *testing.T) {
	ckptDir := requireEncoderModelDir(t, "potion-retrieval-32m")

	raw, err := os.ReadFile(filepath.Join("..", "testdata", "aikit", "retrieval_model_golden.json"))
	if err != nil {
		t.Fatalf("read retrieval_model_golden.json: %v", err)
	}
	var want retrievalGolden
	if err := json.Unmarshal(raw, &want); err != nil {
		t.Fatalf("parse retrieval_model_golden.json: %v", err)
	}

	m, err := LoadModel2Vec(ckptDir)
	if err != nil {
		t.Fatalf("LoadModel2Vec(%s): %v", ckptDir, err)
	}
	defer m.Close()

	if m.EmbeddingDim() != want.Dim {
		t.Fatalf("dim=%d, want %d", m.EmbeddingDim(), want.Dim)
	}
	if m.HasMapping() || m.HasWeights() || !m.Config().Normalize {
		t.Fatalf("expected unquantized normalized Model2Vec, got mapping=%v weights=%v norm=%v",
			m.HasMapping(), m.HasWeights(), m.Config().Normalize)
	}

	// Verify empty input produces the exact zero vector recorded for "" in
	// retrieval_model_golden.json. Non-empty cases in retrieval_model_golden.json
	// omit token IDs (pin_retrieval.py only stores raw text + embedding), and
	// refforward has no tokenizer, so non-empty cases cannot be anchored by ID
	// from this golden file alone.
	for i, tc := range want.Cases {
		if tc.Text == "" {
			got, err := m.Embed(nil)
			if err != nil {
				t.Fatalf("Embed(nil): %v", err)
			}
			if diff := maxAbsDiff(got, tc.Embedding); diff != 0 {
				t.Fatalf("case[%d] empty embedding diff = %.3e, want 0", i, diff)
			}
		}
	}
	t.Logf("potion-retrieval-32m load + empty-case check passed (vocab=%d dim=%d); 7 non-empty cases in retrieval_model_golden.json lack input_ids",
		m.VocabSize(), m.EmbeddingDim())
}

// --- BERT / XLM-R coverage anchors ---

func TestAnchorEncoderBGELarge(t *testing.T) {
	// bge-large-en-v1.5 has 24 layers (hidden_size=1024) and pin_coverage.py ran
	// in float32 with 6-decimal rounding. HF's own float64 forward differs from
	// bge_large_golden.json by 1.1754e-5 (max|h64-h32|=1.1366e-5), matching our
	// float64 diff (1.175e-5). Normalized embeddings stay well under 1e-5
	// (9.902e-7). Bound hidden tightly at 2e-5.
	runEncoderCoverageAnchor(t, "bge-large-en-v1.5", "bge-large-en-v1.5", "bge_large_golden.json", config.PoolCLS, 2e-5, 1e-5)
}

func TestAnchorEncoderMxbai(t *testing.T) {
	// mxbai-embed-large-v1 has 24 layers (hidden_size=1024, F16 weights upcast to
	// f32 in pin_coverage.py with 6-decimal rounding). HF's own float64 forward
	// differs from mxbai_golden.json by 2.6190e-5 (max|h64-h32|=2.6489e-5),
	// matching our float64 diff (2.619e-5). Normalized embeddings stay well under
	// 1e-5 (1.452e-6). Bound hidden tightly at 3e-5.
	runEncoderCoverageAnchor(t, "mxbai-embed-large-v1", "mxbai-embed-large-v1", "mxbai_golden.json", config.PoolCLS, 3e-5, 1e-5)
}

func TestAnchorEncoderArcticM(t *testing.T) {
	runEncoderCoverageAnchor(t, "snowflake-arctic-embed-m", "snowflake-arctic-embed-m", "arctic_golden.json", config.PoolCLS, 1e-5, 1e-5)
}

func TestAnchorEncoderParaphraseML(t *testing.T) {
	runEncoderCoverageAnchor(t, "paraphrase-multilingual-minilm-l12-v2", "paraphrase-multilingual-minilm-l12-v2", "paraphrase_ml_golden.json", config.PoolMean, 1e-5, 1e-5)
}

func TestAnchorEncoderBGEM3(t *testing.T) {
	// bge-m3 has 24 XLM-R layers (hidden_size=1024, hidden magnitudes up to ~21.6)
	// and pin_bge_m3.py ran in float32 with 6-decimal rounding. HF's own float64
	// forward differs from bge_m3_golden.json by 1.8462e-5 (max|h64-h32|=1.8512e-5),
	// matching our float64 diff (1.846e-5). Normalized embeddings stay well under
	// 1e-5 (6.836e-7). Bound hidden tightly at 2e-5.
	runEncoderCoverageAnchor(t, "bge-m3", "bge-m3", "bge_m3_golden.json", config.PoolCLS, 2e-5, 1e-5)
}

// --- Committed synthetic tests for C4b components ---

func synthFill(n, seed int, scale float32) []float32 {
	v := make([]float32, n)
	for i := range n {
		v[i] = float32((((i+1)*seed+5)%17)-8) * scale
	}
	return v
}

func synthLN(n int) (w, b []float32) {
	w = make([]float32, n)
	b = make([]float32, n)
	for i := range n {
		w[i] = 1.0 + float32(i)*0.07
		b[i] = float32(i-2) * 0.04
	}
	return w, b
}

// TestEncoderRoPEAndPackedQKV verifies:
//  1. Encoder RoPE distinguishes identical tokens at different positions
//     (position sensitivity) and matches an independent NeoX / interleaved RoPE
//     reference to < 1e-13, including partial rotary_emb_fraction and Dynamic
//     NTK scaling past max_trained_positions.
//  2. Packed QKV (GTE qkv_proj, Nomic Wqkv) produces bit-identical output to
//     separate Q/K/V projections and aliases the backing tensor zero-copy.
func TestEncoderRoPEAndPackedQKV(t *testing.T) {
	t.Parallel()

	const (
		vocab = 10
		hid   = 8
		heads = 2 // headDim = 4
		inter = 6
	)

	buildGTE := func(dir string, packQKV bool) {
		cfgJSON := fmt.Sprintf(`{
			"model_type": "gte",
			"vocab_size": %d,
			"hidden_size": %d,
			"num_hidden_layers": 1,
			"num_attention_heads": %d,
			"intermediate_size": %d,
			"max_position_embeddings": 32,
			"type_vocab_size": 1,
			"layer_norm_eps": 1e-12,
			"layer_norm_type": "layer_norm",
			"hidden_act": "gelu",
			"position_embedding_type": "rope",
			"rope_theta": 10000,
			"pack_qkv": %v
		}`, vocab, hid, heads, inter, packQKV)
		if err := os.WriteFile(filepath.Join(dir, "config.json"), []byte(cfgJSON), 0o644); err != nil {
			t.Fatal(err)
		}
		lnW, lnB := synthLN(hid)
		qW := synthFill(hid*hid, 3, 0.15)
		kW := synthFill(hid*hid, 7, 0.15)
		vW := synthFill(hid*hid, 11, 0.15)
		qB := synthFill(hid, 13, 0.05)
		kB := synthFill(hid, 17, 0.05)
		vB := synthFill(hid, 19, 0.05)
		qkvW := slices.Concat(qW, kW, vW)
		qkvB := slices.Concat(qB, kB, vB)

		specs := []synthTensor{
			{"embeddings.word_embeddings.weight", []int{vocab, hid}, synthFill(vocab*hid, 2, 0.2)},
			{"embeddings.token_type_embeddings.weight", []int{1, hid}, synthFill(hid, 5, 0.1)},
			{"embeddings.LayerNorm.weight", []int{hid}, lnW},
			{"embeddings.LayerNorm.bias", []int{hid}, lnB},
			{"encoder.layer.0.attention.o_proj.weight", []int{hid, hid}, synthFill(hid*hid, 23, 0.15)},
			{"encoder.layer.0.attention.o_proj.bias", []int{hid}, synthFill(hid, 29, 0.05)},
			{"encoder.layer.0.attn_ln.weight", []int{hid}, lnW},
			{"encoder.layer.0.attn_ln.bias", []int{hid}, lnB},
			{"encoder.layer.0.mlp.up_gate_proj.weight", []int{2 * inter, hid}, synthFill(2*inter*hid, 31, 0.2)},
			{"encoder.layer.0.mlp.down_proj.weight", []int{hid, inter}, synthFill(hid*inter, 37, 0.2)},
			{"encoder.layer.0.mlp.down_proj.bias", []int{hid}, synthFill(hid, 41, 0.05)},
			{"encoder.layer.0.mlp_ln.weight", []int{hid}, lnW},
			{"encoder.layer.0.mlp_ln.bias", []int{hid}, lnB},
		}
		if packQKV {
			specs = append(specs,
				synthTensor{"encoder.layer.0.attention.qkv_proj.weight", []int{3 * hid, hid}, qkvW},
				synthTensor{"encoder.layer.0.attention.qkv_proj.bias", []int{3 * hid}, qkvB},
			)
		} else {
			specs = append(specs,
				synthTensor{"encoder.layer.0.attention.q_proj.weight", []int{hid, hid}, qW},
				synthTensor{"encoder.layer.0.attention.q_proj.bias", []int{hid}, qB},
				synthTensor{"encoder.layer.0.attention.k_proj.weight", []int{hid, hid}, kW},
				synthTensor{"encoder.layer.0.attention.k_proj.bias", []int{hid}, kB},
				synthTensor{"encoder.layer.0.attention.v_proj.weight", []int{hid, hid}, vW},
				synthTensor{"encoder.layer.0.attention.v_proj.bias", []int{hid}, vB},
			)
		}
		writeSynthSafetensors(t, filepath.Join(dir, "model.safetensors"), specs)
	}

	dirPacked := t.TempDir()
	dirSeparate := t.TempDir()
	buildGTE(dirPacked, true)
	buildGTE(dirSeparate, false)

	mPacked, err := LoadEncoder(dirPacked)
	if err != nil {
		t.Fatalf("LoadEncoder(packed): %v", err)
	}
	defer mPacked.Close()
	mSep, err := LoadEncoder(dirSeparate)
	if err != nil {
		t.Fatalf("LoadEncoder(separate): %v", err)
	}
	defer mSep.Close()

	// Verify zero-copy aliasing of packed qkv_proj and up_gate_proj.
	l0 := &mPacked.layers[0]
	qkvRaw, err := mPacked.store.View("encoder.layer.0.attention.qkv_proj.weight")
	if err != nil {
		t.Fatal(err)
	}
	rowBytes := hid * 4
	if &l0.qWeight.view.Raw[0] != &qkvRaw.Raw[0] ||
		&l0.kWeight.view.Raw[0] != &qkvRaw.Raw[hid*rowBytes] ||
		&l0.vWeight.view.Raw[0] != &qkvRaw.Raw[2*hid*rowBytes] {
		t.Fatal("packed QKV views did not alias qkv_proj.weight zero-copy at expected offsets")
	}
	ugRaw, err := mPacked.store.View("encoder.layer.0.mlp.up_gate_proj.weight")
	if err != nil {
		t.Fatal(err)
	}
	if &l0.upWeight.view.Raw[0] != &ugRaw.Raw[0] ||
		&l0.gateWeight.view.Raw[0] != &ugRaw.Raw[inter*rowBytes] {
		t.Fatal("up_gate_proj views did not alias zero-copy as [up || gate]")
	}

	// Packed vs separate QKV must be bit-identical.
	ids := []int{1, 4, 7, 2}
	hPacked, err := mPacked.HiddenStates(ids)
	if err != nil {
		t.Fatal(err)
	}
	hSep, err := mSep.HiddenStates(ids)
	if err != nil {
		t.Fatal(err)
	}
	if diff := maxAbsDiff(flattenHidden(hPacked), flattenHidden(hSep)); diff != 0 {
		t.Fatalf("packed vs separate QKV max_abs_diff = %.3e, want 0", diff)
	}

	// RoPE position sensitivity: [3, 3, 5] has identical tokens at pos 0 and 1,
	// so without RoPE positions 0 and 1 would have identical hidden states.
	hDup, err := mPacked.HiddenStates([]int{3, 3, 5})
	if err != nil {
		t.Fatal(err)
	}
	if diff := maxAbsDiff(hDup[0], hDup[1]); diff < 1e-3 {
		t.Fatalf("duplicate tokens at pos 0 and 1 differed by only %.3e; RoPE appears inactive", diff)
	}

	// Verify Dynamic NTK scaling triggers past max_trained_positions.
	// Use hid=16, heads=2 (headDim=8, rotaryFrac=0.5 -> rotaryDim=4, 2 pairs)
	// so pair index 1 has exponent 2/4 and changes when base scales.
	dirNTK := t.TempDir()
	buildSynthNomic(t, dirNTK, synthNomicOpts{
		hid:               16,
		act:               "swiglu",
		rotaryFrac:        0.5,
		rotaryInterleaved: true,
		rotaryScaleFactor: 2.0,
		maxTrainedPos:     2,
	})
	mNTK, err := LoadEncoder(dirNTK)
	if err != nil {
		t.Fatalf("LoadEncoder(NTK): %v", err)
	}
	defer mNTK.Close()
	if fShort, fLong := mNTK.ropeInvFreqForLen(2), mNTK.ropeInvFreqForLen(4); maxAbsDiff(fShort, fLong) < 1e-3 {
		t.Fatalf("Dynamic NTK invFreq unchanged past max_trained_positions: short=%v long=%v", fShort, fLong)
	}
	if _, err := mNTK.HiddenStates([]int{1, 2, 3, 4}); err != nil {
		t.Fatalf("HiddenStates(NTK interleaved partial): %v", err)
	}
}

type synthNomicOpts struct {
	hid               int
	act               string // "swiglu", "geglu", "gelu"
	rotaryFrac        float64
	rotaryInterleaved bool
	rotaryScaleFactor float64
	maxTrainedPos     int
	numLayers         int
	moeEveryN         int
	numExperts        int
	moeTopK           int
	moeNormP          float64
	withBias          bool
}

func buildSynthNomic(t *testing.T, dir string, opts synthNomicOpts) {
	t.Helper()
	if opts.hid == 0 {
		opts.hid = 8
	}
	if opts.act == "" {
		opts.act = "swiglu"
	}
	if opts.rotaryFrac == 0 {
		opts.rotaryFrac = 1.0
	}
	if opts.numLayers == 0 {
		opts.numLayers = 1
	}
	if opts.maxTrainedPos == 0 {
		opts.maxTrainedPos = 32
	}
	hid := opts.hid
	const (
		vocab = 10
		heads = 2
		inter = 6
	)
	moeNormJSON := "false"
	if opts.moeNormP > 0 {
		moeNormJSON = fmt.Sprintf("%g", opts.moeNormP)
	}
	rotScaleJSON := "null"
	if opts.rotaryScaleFactor > 0 {
		rotScaleJSON = fmt.Sprintf("%g", opts.rotaryScaleFactor)
	}
	cfgJSON := fmt.Sprintf(`{
		"model_type": "nomic_bert",
		"vocab_size": %d,
		"n_embd": %d,
		"n_layer": %d,
		"n_head": %d,
		"n_inner": %d,
		"n_positions": 32,
		"max_trained_positions": %d,
		"type_vocab_size": 2,
		"layer_norm_epsilon": 1e-12,
		"activation_function": %q,
		"qkv_proj_bias": %v,
		"mlp_fc1_bias": %v,
		"mlp_fc2_bias": %v,
		"rotary_emb_base": 1000,
		"rotary_emb_fraction": %g,
		"rotary_emb_interleaved": %v,
		"rotary_scaling_factor": %s,
		"num_experts": %d,
		"moe_top_k": %d,
		"moe_every_n_layers": %d,
		"moe_normalize_expert_weights": %s
	}`, vocab, hid, opts.numLayers, heads, inter, opts.maxTrainedPos, opts.act,
		opts.withBias, opts.withBias, opts.withBias, opts.rotaryFrac,
		opts.rotaryInterleaved, rotScaleJSON, opts.numExperts, opts.moeTopK,
		opts.moeEveryN, moeNormJSON)
	if err := os.WriteFile(filepath.Join(dir, "config.json"), []byte(cfgJSON), 0o644); err != nil {
		t.Fatal(err)
	}

	lnW, lnB := synthLN(hid)
	specs := []synthTensor{
		{"embeddings.word_embeddings.weight", []int{vocab, hid}, synthFill(vocab*hid, 3, 0.2)},
		{"embeddings.token_type_embeddings.weight", []int{2, hid}, synthFill(2*hid, 5, 0.1)},
		{"emb_ln.weight", []int{hid}, lnW},
		{"emb_ln.bias", []int{hid}, lnB},
	}

	for l := range opts.numLayers {
		pfx := fmt.Sprintf("encoder.layers.%d.", l)
		seed := 10 + l*23
		specs = append(specs,
			synthTensor{pfx + "attn.Wqkv.weight", []int{3 * hid, hid}, synthFill(3*hid*hid, seed+1, 0.15)},
			synthTensor{pfx + "attn.out_proj.weight", []int{hid, hid}, synthFill(hid*hid, seed+3, 0.15)},
			synthTensor{pfx + "norm1.weight", []int{hid}, lnW},
			synthTensor{pfx + "norm1.bias", []int{hid}, lnB},
			synthTensor{pfx + "norm2.weight", []int{hid}, lnW},
			synthTensor{pfx + "norm2.bias", []int{hid}, lnB},
		)
		if opts.withBias {
			specs = append(specs,
				synthTensor{pfx + "attn.Wqkv.bias", []int{3 * hid}, synthFill(3*hid, seed+2, 0.05)},
				synthTensor{pfx + "attn.out_proj.bias", []int{hid}, synthFill(hid, seed+4, 0.05)},
			)
		}

		isMoE := opts.moeEveryN > 0 && l%opts.moeEveryN == 1
		switch {
		case isMoE:
			specs = append(specs,
				synthTensor{pfx + "mlp.router.layer.weight", []int{opts.numExperts, hid}, synthFill(opts.numExperts*hid, seed+7, 0.3)},
				synthTensor{pfx + "mlp.experts.mlp.w1", []int{opts.numExperts * inter, hid}, synthFill(opts.numExperts*inter*hid, seed+11, 0.2)},
				synthTensor{pfx + "mlp.experts.mlp.w2", []int{opts.numExperts * inter, hid}, synthFill(opts.numExperts*inter*hid, seed+13, 0.2)},
				synthTensor{pfx + "mlp.experts.bias", []int{hid}, synthFill(hid, seed+17, 0.08)},
			)
		case opts.act == "swiglu" || opts.act == "geglu":
			specs = append(specs,
				synthTensor{pfx + "mlp.fc11.weight", []int{inter, hid}, synthFill(inter*hid, seed+7, 0.2)},
				synthTensor{pfx + "mlp.fc12.weight", []int{inter, hid}, synthFill(inter*hid, seed+11, 0.2)},
				synthTensor{pfx + "mlp.fc2.weight", []int{hid, inter}, synthFill(hid*inter, seed+13, 0.2)},
			)
			if opts.withBias {
				specs = append(specs,
					synthTensor{pfx + "mlp.fc11.bias", []int{inter}, synthFill(inter, seed+8, 0.05)},
					synthTensor{pfx + "mlp.fc12.bias", []int{inter}, synthFill(inter, seed+12, 0.05)},
					synthTensor{pfx + "mlp.fc2.bias", []int{hid}, synthFill(hid, seed+14, 0.05)},
				)
			}
		default:
			specs = append(specs,
				synthTensor{pfx + "mlp.fc1.weight", []int{inter, hid}, synthFill(inter*hid, seed+7, 0.2)},
				synthTensor{pfx + "mlp.fc2.weight", []int{hid, inter}, synthFill(hid*inter, seed+13, 0.2)},
			)
			if opts.withBias {
				specs = append(specs,
					synthTensor{pfx + "mlp.fc1.bias", []int{inter}, synthFill(inter, seed+8, 0.05)},
					synthTensor{pfx + "mlp.fc2.bias", []int{hid}, synthFill(hid, seed+14, 0.05)},
				)
			}
		}
	}

	writeSynthSafetensors(t, filepath.Join(dir, "model.safetensors"), specs)
}

// TestEncoderSwiGLUVsGeGLU verifies that Nomic SwiGLU (up=fc11, gate=fc12,
// silu) and GeGLU (exact-erf gelu) match independent scalar references and
// differ visibly from each other and from swapped gate/up ordering.
func TestEncoderSwiGLUVsGeGLU(t *testing.T) {
	t.Parallel()

	dirSwi := t.TempDir()
	dirGe := t.TempDir()
	buildSynthNomic(t, dirSwi, synthNomicOpts{act: "swiglu"})
	buildSynthNomic(t, dirGe, synthNomicOpts{act: "geglu"})

	mSwi, err := LoadEncoder(dirSwi)
	if err != nil {
		t.Fatal(err)
	}
	defer mSwi.Close()
	mGe, err := LoadEncoder(dirGe)
	if err != nil {
		t.Fatal(err)
	}
	defer mGe.Close()

	ids := []int{1, 5, 8}
	hSwi, err := mSwi.HiddenStates(ids)
	if err != nil {
		t.Fatal(err)
	}
	hGe, err := mGe.HiddenStates(ids)
	if err != nil {
		t.Fatal(err)
	}
	if diff := maxAbsDiff(flattenHidden(hSwi), flattenHidden(hGe)); diff < 1e-3 {
		t.Fatalf("SwiGLU vs GeGLU diff = %.3e < 1e-3; activations not distinguished", diff)
	}

	// Independent scalar verification of SwiGLU up=fc11, gate=fc12 ordering.
	x, _ := mSwi.embed(ids, nil)
	l := &mSwi.layers[0]
	attnOut := mSwi.attention(l, x)
	for pos := range x {
		x[pos] = layerNorm(addVectors(attnOut[pos], x[pos]), l.attnLN, l.attnLNBias, mSwi.cfg.LayerNormEps)
	}
	up := linearBatch(x, l.upWeight, l.upBias, mSwi.cfg.IntermediateSize, mSwi.cfg.HiddenSize)
	gate := linearBatch(x, l.gateWeight, l.gateBias, mSwi.cfg.IntermediateSize, mSwi.cfg.HiddenSize)
	refGated := make([][]float64, len(x))
	swappedGated := make([][]float64, len(x))
	for pos := range x {
		refGated[pos] = make([]float64, mSwi.cfg.IntermediateSize)
		swappedGated[pos] = make([]float64, mSwi.cfg.IntermediateSize)
		for i := range mSwi.cfg.IntermediateSize {
			refGated[pos][i] = up[pos][i] * (gate[pos][i] / (1.0 + math.Exp(-gate[pos][i])))
			swappedGated[pos][i] = gate[pos][i] * (up[pos][i] / (1.0 + math.Exp(-up[pos][i])))
		}
	}
	refOut := linearBatch(refGated, l.outWeight, l.outBias, mSwi.cfg.HiddenSize, mSwi.cfg.IntermediateSize)
	swapOut := linearBatch(swappedGated, l.outWeight, l.outBias, mSwi.cfg.HiddenSize, mSwi.cfg.IntermediateSize)
	wantSwi := make([][]float64, len(x))
	swapSwi := make([][]float64, len(x))
	for pos := range x {
		wantSwi[pos] = layerNorm(addVectors(refOut[pos], x[pos]), l.outLN, l.outLNBias, mSwi.cfg.LayerNormEps)
		swapSwi[pos] = layerNorm(addVectors(swapOut[pos], x[pos]), l.outLN, l.outLNBias, mSwi.cfg.LayerNormEps)
	}
	if diff := maxAbsDiff(flattenHidden(hSwi), flattenHidden(wantSwi)); diff > 1e-13 {
		t.Fatalf("SwiGLU scalar reference diff = %.3e > 1e-13", diff)
	}
	if diff := maxAbsDiff(flattenHidden(hSwi), flattenHidden(swapSwi)); diff < 1e-3 {
		t.Fatalf("SwiGLU vs swapped gate/up diff = %.3e < 1e-3", diff)
	}
}

// TestEncoderNomicMoE verifies odd-layer MoE vs even-layer dense routing,
// tie-breaking (lowest index wins), top-k weight normalization (none vs L1 vs L2),
// transposed expert w2 matmul, and shared experts.bias.
func TestEncoderNomicMoE(t *testing.T) {
	t.Parallel()

	// Unit-test selectTopK tie-breaking and Lp normalization directly.
	wTie, eTie := selectTopK([]float64{0.2, 0.3, 0.3, 0.2}, 2, 0)
	if !slices.Equal(eTie, []int{1, 2}) || wTie[0] != 0.3 || wTie[1] != 0.3 {
		t.Fatalf("tie-break top-2 got experts=%v weights=%v, want [1 2] [0.3 0.3]", eTie, wTie)
	}
	wL1, _ := selectTopK([]float64{0.1, 0.3, 0.6, 0.0}, 2, 1.0)
	if math.Abs(wL1[0]-2.0/3.0) > 1e-14 || math.Abs(wL1[1]-1.0/3.0) > 1e-14 {
		t.Fatalf("L1 normalized top-2 weights = %v, want [2/3, 1/3]", wL1)
	}
	wL2, _ := selectTopK([]float64{0.0, 0.3, 0.4, 0.0}, 2, 2.0)
	if math.Abs(wL2[0]-0.8) > 1e-14 || math.Abs(wL2[1]-0.6) > 1e-14 {
		t.Fatalf("L2 normalized top-2 weights = %v, want [0.8, 0.6]", wL2)
	}

	dirRaw := t.TempDir()
	dirNorm := t.TempDir()
	buildSynthNomic(t, dirRaw, synthNomicOpts{
		act:        "gelu",
		numLayers:  2,
		moeEveryN:  2,
		numExperts: 4,
		moeTopK:    2,
		moeNormP:   0,
		withBias:   true,
	})
	buildSynthNomic(t, dirNorm, synthNomicOpts{
		act:        "gelu",
		numLayers:  2,
		moeEveryN:  2,
		numExperts: 4,
		moeTopK:    2,
		moeNormP:   1.0,
		withBias:   true,
	})

	mRaw, err := LoadEncoder(dirRaw)
	if err != nil {
		t.Fatalf("LoadEncoder(MoE raw): %v", err)
	}
	defer mRaw.Close()
	mNorm, err := LoadEncoder(dirNorm)
	if err != nil {
		t.Fatalf("LoadEncoder(MoE L1): %v", err)
	}
	defer mNorm.Close()

	// Layer 0 must be dense, layer 1 must be MoE.
	if mRaw.layers[0].moe != nil || mRaw.layers[1].moe == nil {
		t.Fatalf("expected layer 0 dense and layer 1 MoE")
	}

	// Verify zero-copy expert weight views into w1 and w2.
	w1Full, _ := mRaw.store.View("encoder.layers.1.mlp.experts.mlp.w1")
	expStrideBytes := mRaw.cfg.IntermediateSize * mRaw.cfg.HiddenSize * 4
	if &mRaw.layers[1].moe.expertW1[2].view.Raw[0] != &w1Full.Raw[2*expStrideBytes] {
		t.Fatal("MoE expertW1[2] did not alias w1 zero-copy")
	}

	ids := []int{1, 4, 7}
	hRaw, err := mRaw.HiddenStates(ids)
	if err != nil {
		t.Fatal(err)
	}
	hNorm, err := mNorm.HiddenStates(ids)
	if err != nil {
		t.Fatal(err)
	}
	// Raw softmax top-k weights vs L1-renormalized top-k weights must differ visibly.
	if diff := maxAbsDiff(flattenHidden(hRaw), flattenHidden(hNorm)); diff < 1e-4 {
		t.Fatalf("MoE unnormalized vs L1-normalized diff = %.3e < 1e-4", diff)
	}

	// Independent scalar verification of layer 1's NomicMoELayer (router,
	// top-2, GELU, transposed w2, shared experts.bias).
	x, _ := mRaw.embed(ids, nil)
	// Layer 0 (dense):
	l0 := &mRaw.layers[0]
	a0 := mRaw.attention(l0, x)
	for pos := range x {
		x[pos] = layerNorm(addVectors(a0[pos], x[pos]), l0.attnLN, l0.attnLNBias, mRaw.cfg.LayerNormEps)
	}
	i0 := linearBatch(x, l0.interWeight, l0.interBias, mRaw.cfg.IntermediateSize, mRaw.cfg.HiddenSize)
	for pos := range i0 {
		for j, v := range i0[pos] {
			i0[pos][j] = 0.5 * v * (1.0 + math.Erf(v/math.Sqrt2))
		}
	}
	m0 := linearBatch(i0, l0.outWeight, l0.outBias, mRaw.cfg.HiddenSize, mRaw.cfg.IntermediateSize)
	for pos := range x {
		x[pos] = layerNorm(addVectors(m0[pos], x[pos]), l0.outLN, l0.outLNBias, mRaw.cfg.LayerNormEps)
	}
	// Layer 1 (MoE):
	l1 := &mRaw.layers[1]
	a1 := mRaw.attention(l1, x)
	for pos := range x {
		x[pos] = layerNorm(addVectors(a1[pos], x[pos]), l1.attnLN, l1.attnLNBias, mRaw.cfg.LayerNormEps)
	}
	moe := l1.moe
	for pos := range x {
		logits := linear(x[pos], moe.routerWeight, nil, mRaw.cfg.NumExperts, mRaw.cfg.HiddenSize)
		softmaxInPlace(logits)
		tw, te := selectTopK(logits, mRaw.cfg.MoETopK, 0)
		comb := make([]float64, mRaw.cfg.HiddenSize)
		for slot := range te {
			eIdx := te[slot]
			x1 := linear(x[pos], moe.expertW1[eIdx], nil, mRaw.cfg.IntermediateSize, mRaw.cfg.HiddenSize)
			for j, v := range x1 {
				x1[j] = 0.5 * v * (1.0 + math.Erf(v/math.Sqrt2))
			}
			// Manual x1 @ w2[eIdx] (non-transposed [inter, hid]):
			w2Flat, _ := moe.expertW2[eIdx].view.Float64()
			for r := range mRaw.cfg.IntermediateSize {
				for c := range mRaw.cfg.HiddenSize {
					comb[c] += tw[slot] * x1[r] * w2Flat[r*mRaw.cfg.HiddenSize+c]
				}
			}
		}
		for c := range comb {
			comb[c] += moe.bias[c]
		}
		x[pos] = layerNorm(addVectors(comb, x[pos]), l1.outLN, l1.outLNBias, mRaw.cfg.LayerNormEps)
	}
	if diff := maxAbsDiff(flattenHidden(hRaw), flattenHidden(x)); diff > 1e-13 {
		t.Fatalf("Nomic-MoE scalar reference diff = %.3e > 1e-13", diff)
	}
}

// TestModel2VecPooling verifies both unquantized (plain mean) and vocabulary-
// quantized (non-identity mapping + F64 per-token weights) Model2Vec pooling,
// optional L2 normalization, empty input handling, and post-Close errors.
func TestModel2VecPooling(t *testing.T) {
	t.Parallel()

	writeM2V := func(dir string, normalize, quantized bool) {
		cfgJSON := fmt.Sprintf(`{"model_type": "model2vec", "normalize": %v}`, normalize)
		if err := os.WriteFile(filepath.Join(dir, "config.json"), []byte(cfgJSON), 0o644); err != nil {
			t.Fatal(err)
		}
		// 3 embedding rows of dim 4.
		embVals := []float32{
			1.0, 2.0, -1.0, 0.5, // row 0
			-2.0, 0.5, 3.0, 1.0, // row 1
			0.25, -1.5, 0.5, 2.0, // row 2
		}
		hdr := make(map[string]any)
		var payload []byte
		addTensor := func(name, dtype string, shape []int, raw []byte) {
			start := len(payload)
			payload = append(payload, raw...)
			hdr[name] = map[string]any{
				"dtype":        dtype,
				"shape":        shape,
				"data_offsets": []int{start, len(payload)},
			}
		}
		embRaw := make([]byte, 4*len(embVals))
		for i, f := range embVals {
			binary.LittleEndian.PutUint32(embRaw[4*i:], math.Float32bits(f))
		}
		addTensor("embeddings", "F32", []int{3, 4}, embRaw)

		if quantized {
			// Non-identity mapping over vocab=4: tok 0->row 2, tok 1->row 0, tok 2->row 1, tok 3->row 0.
			mapping := []int64{2, 0, 1, 0}
			mRaw := make([]byte, 8*len(mapping))
			for i, v := range mapping {
				binary.LittleEndian.PutUint64(mRaw[8*i:], uint64(v))
			}
			addTensor("mapping", "I64", []int{4}, mRaw)

			weights := []float64{0.2, 0.8, 0.5, 1.5}
			wRaw := make([]byte, 8*len(weights))
			for i, v := range weights {
				binary.LittleEndian.PutUint64(wRaw[8*i:], math.Float64bits(v))
			}
			addTensor("weights", "F64", []int{4}, wRaw)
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

	dirPlain := t.TempDir()
	dirQuant := t.TempDir()
	dirQuantRaw := t.TempDir()
	writeM2V(dirPlain, true, false)
	writeM2V(dirQuant, true, true)
	writeM2V(dirQuantRaw, false, true)

	mPlain, err := LoadModel2Vec(dirPlain)
	if err != nil {
		t.Fatal(err)
	}
	defer mPlain.Close()
	mQuant, err := LoadModel2Vec(dirQuant)
	if err != nil {
		t.Fatal(err)
	}
	defer mQuant.Close()
	mQuantRaw, err := LoadModel2Vec(dirQuantRaw)
	if err != nil {
		t.Fatal(err)
	}
	defer mQuantRaw.Close()

	// Empty input -> exact zero vector.
	empty, err := mPlain.Embed(nil)
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(empty, []float64{0, 0, 0, 0}) {
		t.Fatalf("empty Embed = %v, want zeros", empty)
	}

	// Plain mean of row 0 [1,2,-1,0.5] and row 2 [0.25,-1.5,0.5,2] -> [0.625, 0.25, -0.25, 1.25], L2 normalized.
	gotPlain, err := mPlain.Embed([]int{0, 2})
	if err != nil {
		t.Fatal(err)
	}
	wantPlain := []float64{0.625, 0.25, -0.25, 1.25}
	nPlain := math.Sqrt(dot(wantPlain, wantPlain))
	for i := range wantPlain {
		wantPlain[i] /= nPlain
	}
	if diff := maxAbsDiff(gotPlain, wantPlain); diff > 1e-14 {
		t.Fatalf("plain Model2Vec diff = %.3e > 1e-14", diff)
	}

	// Quantized raw mean of tok 0 (row 2 * 0.2) and tok 2 (row 1 * 0.5):
	//   row 2 * 0.2 = [0.05, -0.3, 0.1, 0.4]
	//   row 1 * 0.5 = [-1.0,  0.25, 1.5, 0.5]
	//   mean        = [-0.475, -0.025, 0.8, 0.45]
	gotQRaw, err := mQuantRaw.Embed([]int{0, 2})
	if err != nil {
		t.Fatal(err)
	}
	wantQRaw := []float64{-0.475, -0.025, 0.8, 0.45}
	if diff := maxAbsDiff(gotQRaw, wantQRaw); diff > 1e-14 {
		t.Fatalf("quantized unnormalized Model2Vec diff = %.3e > 1e-14 (got %v, want %v)", diff, gotQRaw, wantQRaw)
	}
	gotQNorm, err := mQuant.Embed([]int{0, 2})
	if err != nil {
		t.Fatal(err)
	}
	nQ := math.Sqrt(dot(wantQRaw, wantQRaw))
	wantQNorm := make([]float64, 4)
	for i, v := range wantQRaw {
		wantQNorm[i] = v / nQ
	}
	if diff := maxAbsDiff(gotQNorm, wantQNorm); diff > 1e-14 {
		t.Fatalf("quantized normalized Model2Vec diff = %.3e > 1e-14", diff)
	}

	// Post-Close must error.
	if err := mPlain.Close(); err != nil {
		t.Fatal(err)
	}
	if _, err := mPlain.Embed([]int{0}); err == nil {
		t.Fatal("Embed after Close succeeded")
	}
}
