package heads

import (
	"encoding/json"
	"fmt"
	"math/rand/v2"
	"os"
	"path/filepath"
	"slices"
	"testing"

	"github.com/townsendmerino/refforward/safetensors"
)

type dsparkTrace struct {
	Name                  string                 `json:"name"`
	PromptIDs             []int                  `json:"prompt_ids"`
	BlockSize             int                    `json:"block_size"`
	TargetLayerIDs        []int                  `json:"target_layer_ids"`
	MaskTokenID           int                    `json:"mask_token_id"`
	AnchorToken           int                    `json:"anchor_token"`
	BlockIDs              []int                  `json:"block_ids"`
	Tensors               map[string]tensorStats `json:"tensors"`
	DraftedIDs            []int                  `json:"drafted_ids"`
	ConfidenceLogits      []float64              `json:"confidence_logits"`
	MarkovTopK            [][][2]float64         `json:"markov_topk"`
	BaseLogitsPos0First64 []float64              `json:"base_logits_pos0_first64"`
}

type dsparkGolden struct {
	Drafter string        `json:"drafter"`
	Target  string        `json:"target"`
	DType   string        `json:"dtype"`
	Traces  []dsparkTrace `json:"traces"`
}

// TestDSparkGoldenFixtureReadable verifies that the committed DSpark golden
// JSON and reference safetensors archive parse and agree on shapes and first8.
func TestDSparkGoldenFixtureReadable(t *testing.T) {
	t.Parallel()
	raw, err := os.ReadFile(filepath.Join("..", "testdata", "dspark_qwen3_4b_golden.json"))
	if err != nil {
		t.Fatalf("read dspark_qwen3_4b_golden.json: %v", err)
	}
	var g dsparkGolden
	if err := json.Unmarshal(raw, &g); err != nil {
		t.Fatalf("parse dspark_qwen3_4b_golden.json: %v", err)
	}
	if len(g.Traces) != 2 {
		t.Fatalf("got %d traces, want 2", len(g.Traces))
	}
	ref, err := safetensors.OpenFile(filepath.Join("..", "testdata", "dspark_qwen3_4b_ref.safetensors"))
	if err != nil {
		t.Fatalf("open dspark_qwen3_4b_ref.safetensors: %v", err)
	}
	defer ref.Close()

	for _, tr := range g.Traces {
		for _, key := range []string{"fused_context", "block_in", "layer_out.0", "layer_out.4", "trunk_out"} {
			ts, err := ref.Read(tr.Name + "/" + key)
			if err != nil {
				t.Fatalf("read %s/%s: %v", tr.Name, key, err)
			}
			want := tr.Tensors[key]
			if !slices.Equal(ts.Shape, want.Shape) {
				t.Errorf("%s/%s shape = %v, want %v", tr.Name, key, ts.Shape, want.Shape)
			}
			if d := maxAbsDiff(ts.Data[:8], want.First8); d > 1e-6 {
				t.Errorf("%s/%s first8 diff = %.3e", tr.Name, key, d)
			}
		}
		if _, err := ref.View(tr.Name + "/markov_logits_pos0"); err != nil {
			t.Errorf("missing %s/markov_logits_pos0: %v", tr.Name, err)
		}
	}
}

// TestAnchorDSparkQwen3_4BOptIn anchors DSpark against
// deepseek-ai/dspark_qwen3_4b_block7 (testdata/dspark_qwen3_4b_golden.json +
// dspark_qwen3_4b_ref.safetensors) when REFFORWARD_MODELS_DIR contains
// dspark-qwen3-4b/.
func TestAnchorDSparkQwen3_4BOptIn(t *testing.T) {
	t.Parallel()
	draftDir := requireModelDir(t, "dspark-qwen3-4b")

	raw, err := os.ReadFile(filepath.Join("..", "testdata", "dspark_qwen3_4b_golden.json"))
	if err != nil {
		t.Fatalf("read dspark golden: %v", err)
	}
	var g dsparkGolden
	if err := json.Unmarshal(raw, &g); err != nil {
		t.Fatalf("parse dspark golden: %v", err)
	}
	ref, err := safetensors.OpenFile(filepath.Join("..", "testdata", "dspark_qwen3_4b_ref.safetensors"))
	if err != nil {
		t.Fatalf("open dspark ref safetensors: %v", err)
	}
	defer ref.Close()

	m, err := LoadDSpark(draftDir)
	if err != nil {
		t.Fatalf("LoadDSpark(%s): %v", draftDir, err)
	}
	defer m.Close()

	const (
		minCos  = 0.99999
		maxDiff = 1e-5
	)
	for _, tr := range g.Traces {
		t.Run(tr.Name, func(t *testing.T) {
			fusedCtx, err := readMatrix2D(ref, tr.Name+"/fused_context")
			if err != nil {
				t.Fatalf("read fused_context: %v", err)
			}
			wantBlockIn, err := readMatrix2D(ref, tr.Name+"/block_in")
			if err != nil {
				t.Fatalf("read block_in: %v", err)
			}
			gotBlockIn, err := m.EmbedBlock(tr.BlockIDs)
			if err != nil {
				t.Fatalf("EmbedBlock: %v", err)
			}
			if d := maxAbsDiff(flatten2D(gotBlockIn), flatten2D(wantBlockIn)); d > 1e-6 {
				t.Errorf("%s block_in max_abs_diff = %.3e > 1e-6", tr.Name, d)
			}

			layerOuts, trunkOut, err := m.ForwardTrunk(fusedCtx, wantBlockIn, 0)
			if err != nil {
				t.Fatalf("ForwardTrunk: %v", err)
			}
			for i, got := range layerOuts {
				want, err := readMatrix2D(ref, fmt.Sprintf("%s/layer_out.%d", tr.Name, i))
				if err != nil {
					t.Fatalf("read layer_out.%d: %v", i, err)
				}
				cos := cosine(flatten2D(got), flatten2D(want))
				diff := maxAbsDiff(flatten2D(got), flatten2D(want))
				t.Logf("%s layer_out.%d: cosine=%.10f max_abs_diff=%.3e", tr.Name, i, cos, diff)
				if cos < minCos || diff > maxDiff {
					t.Errorf("%s layer_out.%d: cosine=%.10f max_abs_diff=%.3e", tr.Name, i, cos, diff)
				}
			}

			wantTrunk, err := readMatrix2D(ref, tr.Name+"/trunk_out")
			if err != nil {
				t.Fatalf("read trunk_out: %v", err)
			}
			cos := cosine(flatten2D(trunkOut), flatten2D(wantTrunk))
			diff := maxAbsDiff(flatten2D(trunkOut), flatten2D(wantTrunk))
			t.Logf("%s trunk_out: cosine=%.10f max_abs_diff=%.3e", tr.Name, cos, diff)
			if cos < minCos || diff > maxDiff {
				t.Errorf("%s trunk_out: cosine=%.10f max_abs_diff=%.3e", tr.Name, cos, diff)
			}

			baseLogits, err := m.BaseLogits(trunkOut)
			if err != nil {
				t.Fatalf("BaseLogits: %v", err)
			}
			if d := maxAbsDiff(baseLogits[0][:64], tr.BaseLogitsPos0First64); d > maxDiff {
				t.Errorf("%s base_logits_pos0[:64] max_abs_diff = %.3e > %.0e", tr.Name, d, maxDiff)
			}

			sampled, corrected, err := m.SampleBlockGreedy(baseLogits, tr.BlockIDs[0])
			if err != nil {
				t.Fatalf("SampleBlockGreedy: %v", err)
			}
			if !slices.Equal(sampled, tr.DraftedIDs) {
				t.Errorf("%s drafted_ids = %v, want %v", tr.Name, sampled, tr.DraftedIDs)
			}
			wantPos0, err := ref.Read(tr.Name + "/markov_logits_pos0")
			if err != nil {
				t.Fatalf("read markov_logits_pos0: %v", err)
			}
			mCos := cosine(corrected[0], wantPos0.Data)
			mDiff := maxAbsDiff(corrected[0], wantPos0.Data)
			t.Logf("%s markov_logits_pos0: cosine=%.10f max_abs_diff=%.3e", tr.Name, mCos, mDiff)
			if mCos < minCos || mDiff > maxDiff {
				t.Errorf("%s markov_logits_pos0: cosine=%.10f max_abs_diff=%.3e", tr.Name, mCos, mDiff)
			}

			prev := make([]int, len(sampled))
			prev[0] = tr.BlockIDs[0]
			copy(prev[1:], sampled[:len(sampled)-1])
			conf, err := m.Confidence(trunkOut, prev)
			if err != nil {
				t.Fatalf("Confidence: %v", err)
			}
			cCos := cosine(conf, tr.ConfidenceLogits)
			cDiff := maxAbsDiff(conf, tr.ConfidenceLogits)
			t.Logf("%s confidence: cosine=%.10f max_abs_diff=%.3e", tr.Name, cCos, cDiff)
			if cCos < minCos || cDiff > maxDiff {
				t.Errorf("%s confidence: cosine=%.10f max_abs_diff=%.3e", tr.Name, cCos, cDiff)
			}
		})
	}
}

// TestSyntheticDSpark exercises DSpark's own embeddings, shared trunk,
// full-block base logits (logits_start=0), sequential Markov chain (verifying
// that each position depends on the previous sampled token), and confidence
// head (both with_markov=true, with_markov=false, and disabled).
func TestSyntheticDSpark(t *testing.T) {
	t.Parallel()
	rng := rand.New(rand.NewPCG(1201, 1202))

	const (
		hidden     = 8
		inter      = 16
		nLayers    = 2
		nHeads     = 2
		nKV        = 1
		headDim    = 4
		vocab      = 12
		markovRank = 6
		nTaps      = 2
		ctxLen     = 4
		blockLen   = 5
		eps        = 1e-6
		ropeTheta  = 1000000.0
	)

	build := func(t *testing.T, enableConf, confWithMarkov bool) (*DSpark, []float32, []float32, []float32, []float32, []float32, []float32) {
		t.Helper()
		embedW := randF32(rng, vocab*hidden, 0, 0.3)
		lmHeadW := randF32(rng, vocab*hidden, 0, 0.3)
		fcW := randF32(rng, hidden*nTaps*hidden, 0, 0.25)
		hiddenNormW := randF32(rng, hidden, 1.0, 0.15)
		finalNormW := randF32(rng, hidden, 1.0, 0.15)
		markovW1 := randF32(rng, vocab*markovRank, 0, 0.8)
		markovW2 := randF32(rng, vocab*markovRank, 0, 0.8)

		confIn := hidden
		if confWithMarkov {
			confIn += markovRank
		}
		confW := randF32(rng, confIn, 0, 0.4)
		confB := randF32(rng, 1, 0.1, 0.3)

		cfgJSON := fmt.Sprintf(`{
			"model_type": "qwen3",
			"hidden_size": %d, "intermediate_size": %d,
			"num_hidden_layers": %d, "num_attention_heads": %d,
			"num_key_value_heads": %d, "head_dim": %d, "vocab_size": %d,
			"rms_norm_eps": %g, "hidden_act": "silu",
			"rope_parameters": {"rope_type": "default", "rope_theta": %g},
			"block_size": %d, "mask_token_id": 11, "target_layer_ids": [0, 3],
			"markov_rank": %d, "markov_head_type": "vanilla",
			"enable_confidence_head": %v, "confidence_head_with_markov": %v
		}`, hidden, inter, nLayers, nHeads, nKV, headDim, vocab, eps, ropeTheta, blockLen, markovRank, enableConf, confWithMarkov)

		ts := []synthTensor{
			{"embed_tokens.weight", []int{vocab, hidden}, embedW},
			{"lm_head.weight", []int{vocab, hidden}, lmHeadW},
			{"fc.weight", []int{hidden, nTaps * hidden}, fcW},
			{"hidden_norm.weight", []int{hidden}, hiddenNormW},
			{"norm.weight", []int{hidden}, finalNormW},
			{"markov_w1.weight", []int{vocab, markovRank}, markovW1},
			{"markov_w2.weight", []int{vocab, markovRank}, markovW2},
		}
		if enableConf {
			ts = append(ts,
				synthTensor{"confidence_head.proj.weight", []int{1, confIn}, confW},
				synthTensor{"confidence_head.proj.bias", []int{1}, confB},
			)
		}
		for i := range nLayers {
			pfx := fmt.Sprintf("layers.%d.", i)
			ts = append(ts,
				synthTensor{pfx + "input_layernorm.weight", []int{hidden}, randF32(rng, hidden, 1.0, 0.15)},
				synthTensor{pfx + "post_attention_layernorm.weight", []int{hidden}, randF32(rng, hidden, 1.0, 0.15)},
				synthTensor{pfx + "self_attn.q_proj.weight", []int{nHeads * headDim, hidden}, randF32(rng, nHeads*headDim*hidden, 0, 0.25)},
				synthTensor{pfx + "self_attn.k_proj.weight", []int{nKV * headDim, hidden}, randF32(rng, nKV*headDim*hidden, 0, 0.25)},
				synthTensor{pfx + "self_attn.v_proj.weight", []int{nKV * headDim, hidden}, randF32(rng, nKV*headDim*hidden, 0, 0.25)},
				synthTensor{pfx + "self_attn.o_proj.weight", []int{hidden, nHeads * headDim}, randF32(rng, hidden*nHeads*headDim, 0, 0.25)},
				synthTensor{pfx + "self_attn.q_norm.weight", []int{headDim}, randF32(rng, headDim, 1.0, 0.15)},
				synthTensor{pfx + "self_attn.k_norm.weight", []int{headDim}, randF32(rng, headDim, 1.0, 0.15)},
				synthTensor{pfx + "mlp.gate_proj.weight", []int{inter, hidden}, randF32(rng, inter*hidden, 0, 0.25)},
				synthTensor{pfx + "mlp.up_proj.weight", []int{inter, hidden}, randF32(rng, inter*hidden, 0, 0.25)},
				synthTensor{pfx + "mlp.down_proj.weight", []int{hidden, inter}, randF32(rng, hidden*inter, 0, 0.25)},
			)
		}

		dir := t.TempDir()
		writeSynthCheckpoint(t, dir, cfgJSON, ts)
		m, err := LoadDSpark(dir)
		if err != nil {
			t.Fatalf("LoadDSpark: %v", err)
		}
		return m, embedW, lmHeadW, markovW1, markovW2, confW, confB
	}

	runCase := func(t *testing.T, enableConf, confWithMarkov bool) {
		m, embedW, lmHeadW, markovW1, markovW2, confW, confB := build(t, enableConf, confWithMarkov)
		defer m.Close()

		taps := make([][][]float64, nTaps)
		for k := range nTaps {
			taps[k] = make([][]float64, ctxLen)
			for p := range ctxLen {
				taps[k][p] = f32To64(randF32(rng, hidden, 0, 1.0))
			}
		}
		fused, err := m.FuseContext(taps)
		if err != nil {
			t.Fatalf("FuseContext: %v", err)
		}
		blockIDs := []int{3, 11, 11, 11, 11}
		blockIn, err := m.EmbedBlock(blockIDs)
		if err != nil {
			t.Fatalf("EmbedBlock: %v", err)
		}
		for p, id := range blockIDs {
			want := f32To64(embedW[id*hidden : (id+1)*hidden])
			if d := maxAbsDiff(blockIn[p], want); d != 0 {
				t.Fatalf("EmbedBlock[%d] diff = %.3e", p, d)
			}
		}

		_, trunkOut, err := m.ForwardTrunk(fused, blockIn, 0)
		if err != nil {
			t.Fatalf("ForwardTrunk: %v", err)
		}
		baseLogits, err := m.BaseLogits(trunkOut)
		if err != nil {
			t.Fatalf("BaseLogits: %v", err)
		}
		if len(baseLogits) != blockLen {
			t.Fatalf("len(baseLogits) = %d, want %d (logits_start=0)", len(baseLogits), blockLen)
		}
		for p := range blockLen {
			want := refMatVec(lmHeadW, nil, vocab, hidden, trunkOut[p])
			if d := maxAbsDiff(baseLogits[p], want); d > 1e-12 {
				t.Fatalf("baseLogits[%d] diff = %.3e", p, d)
			}
		}

		gotSampled, gotCorr, err := m.SampleBlockGreedy(baseLogits, blockIDs[0])
		if err != nil {
			t.Fatalf("SampleBlockGreedy: %v", err)
		}

		// Independent sequential Markov reference.
		wantSampled := make([]int, blockLen)
		prev := blockIDs[0]
		for p := range blockLen {
			lat := f32To64(markovW1[prev*markovRank : (prev+1)*markovRank])
			bias := refMatVec(markovW2, nil, vocab, markovRank, lat)
			wantRow := make([]float64, vocab)
			for v := range vocab {
				wantRow[v] = baseLogits[p][v] + bias[v]
			}
			if d := maxAbsDiff(gotCorr[p], wantRow); d > 1e-12 {
				t.Fatalf("corrected[%d] diff = %.3e > 1e-12", p, d)
			}
			wantSampled[p] = Argmax(wantRow)
			prev = wantSampled[p]
		}
		if !slices.Equal(gotSampled, wantSampled) {
			t.Fatalf("sampled = %v, want %v", gotSampled, wantSampled)
		}

		prevIDs := make([]int, blockLen)
		prevIDs[0] = blockIDs[0]
		copy(prevIDs[1:], gotSampled[:blockLen-1])

		if !enableConf {
			if _, err := m.Confidence(trunkOut, prevIDs); err == nil {
				t.Fatal("Confidence with disabled head: expected error, got nil")
			}
			return
		}

		gotConf, err := m.Confidence(trunkOut, prevIDs)
		if err != nil {
			t.Fatalf("Confidence: %v", err)
		}
		for p := range blockLen {
			feat := slices.Clone(trunkOut[p])
			if confWithMarkov {
				id := prevIDs[p]
				feat = append(feat, f32To64(markovW1[id*markovRank:(id+1)*markovRank])...)
			}
			want := refMatVec(confW, confB, 1, len(feat), feat)[0]
			if d := maxAbsDiff([]float64{gotConf[p]}, []float64{want}); d > 1e-12 {
				t.Fatalf("confidence[%d] diff = %.3e > 1e-12", p, d)
			}
		}
	}

	t.Run("conf_with_markov", func(t *testing.T) { runCase(t, true, true) })
	t.Run("conf_hidden_only", func(t *testing.T) { runCase(t, true, false) })
	t.Run("conf_disabled", func(t *testing.T) { runCase(t, false, false) })
}

func TestDSparkConfigRejectsNonVanillaMarkov(t *testing.T) {
	t.Parallel()
	dir := t.TempDir()
	cfgJSON := `{
		"hidden_size": 8, "intermediate_size": 16, "num_hidden_layers": 1,
		"num_attention_heads": 2, "vocab_size": 16, "block_size": 4,
		"target_layer_ids": [0], "markov_rank": 4, "markov_head_type": "gated"
	}`
	if err := os.WriteFile(filepath.Join(dir, "config.json"), []byte(cfgJSON), 0o644); err != nil {
		t.Fatal(err)
	}
	if _, err := LoadDSpark(dir); err == nil {
		t.Fatal("LoadDSpark(markov_head_type=gated): expected error, got nil")
	}
}
