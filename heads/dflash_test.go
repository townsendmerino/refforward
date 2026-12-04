package heads

import (
	"encoding/json"
	"fmt"
	"math"
	"math/rand/v2"
	"os"
	"path/filepath"
	"slices"
	"testing"

	"github.com/townsendmerino/refforward/safetensors"
)

type tensorStats struct {
	Shape  []int     `json:"shape"`
	Mean   float64   `json:"mean"`
	Std    float64   `json:"std"`
	Min    float64   `json:"min"`
	Max    float64   `json:"max"`
	First8 []float64 `json:"first8"`
}

type dflashTrace struct {
	Name                   string                 `json:"name"`
	PromptIDs              []int                  `json:"prompt_ids"`
	BlockSize              int                    `json:"block_size"`
	TargetLayerIDs         []int                  `json:"target_layer_ids"`
	MaskTokenID            int                    `json:"mask_token_id"`
	AnchorToken            int                    `json:"anchor_token"`
	BlockIDs               []int                  `json:"block_ids"`
	Tensors                map[string]tensorStats `json:"tensors"`
	DraftedIDs             []int                  `json:"drafted_ids"`
	DraftLogitsTopK        [][][2]float64         `json:"draft_logits_topk"`
	DraftLogitsPos0First64 []float64              `json:"draft_logits_pos0_first64"`
}

type dflashGolden struct {
	Drafter string        `json:"drafter"`
	Target  string        `json:"target"`
	DType   string        `json:"dtype"`
	Traces  []dflashTrace `json:"traces"`
}

// TestDFlashGoldenFixtureReadable checks that the committed DFlash golden JSON
// and reference safetensors archive are intact and agree on shapes and first8.
func TestDFlashGoldenFixtureReadable(t *testing.T) {
	t.Parallel()
	raw, err := os.ReadFile(filepath.Join("..", "testdata", "dflash_qwen3_4b_golden.json"))
	if err != nil {
		t.Fatalf("read dflash_qwen3_4b_golden.json: %v", err)
	}
	var g dflashGolden
	if err := json.Unmarshal(raw, &g); err != nil {
		t.Fatalf("parse dflash_qwen3_4b_golden.json: %v", err)
	}
	if len(g.Traces) != 2 {
		t.Fatalf("got %d traces, want 2", len(g.Traces))
	}
	ref, err := safetensors.OpenFile(filepath.Join("..", "testdata", "dflash_qwen3_4b_ref.safetensors"))
	if err != nil {
		t.Fatalf("open dflash_qwen3_4b_ref.safetensors: %v", err)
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
	}
}

// TestAnchorDFlashQwen3_4BOptIn anchors DFlash against z-lab/Qwen3-4B-DFlash-b16
// (testdata/dflash_qwen3_4b_golden.json + dflash_qwen3_4b_ref.safetensors) when
// REFFORWARD_MODELS_DIR contains qwen3-4b-dflash/. If qwen3-4b/ is also present,
// it additionally verifies target.lm_head draft logits and drafted_ids.
func TestAnchorDFlashQwen3_4BOptIn(t *testing.T) {
	t.Parallel()
	draftDir := requireModelDir(t, "qwen3-4b-dflash")

	raw, err := os.ReadFile(filepath.Join("..", "testdata", "dflash_qwen3_4b_golden.json"))
	if err != nil {
		t.Fatalf("read dflash golden: %v", err)
	}
	var g dflashGolden
	if err := json.Unmarshal(raw, &g); err != nil {
		t.Fatalf("parse dflash golden: %v", err)
	}
	ref, err := safetensors.OpenFile(filepath.Join("..", "testdata", "dflash_qwen3_4b_ref.safetensors"))
	if err != nil {
		t.Fatalf("open dflash ref safetensors: %v", err)
	}
	defer ref.Close()

	m, err := LoadDFlash(draftDir)
	if err != nil {
		t.Fatalf("LoadDFlash(%s): %v", draftDir, err)
	}
	defer m.Close()

	var targetStore *safetensors.Store
	var lmHead safetensors.View
	targetDir := filepath.Join(os.Getenv("REFFORWARD_MODELS_DIR"), "qwen3-4b")
	if _, err := os.Stat(filepath.Join(targetDir, "config.json")); err == nil {
		targetStore, err = safetensors.OpenDir(targetDir)
		if err != nil {
			t.Fatalf("open target %s: %v", targetDir, err)
		}
		defer targetStore.Close()
		lmHead, err = targetStore.View("lm_head.weight")
		if err != nil {
			lmHead, err = targetStore.View("model.embed_tokens.weight")
			if err != nil {
				t.Fatalf("read target lm_head: %v", err)
			}
		}
	}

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
			blockIn, err := readMatrix2D(ref, tr.Name+"/block_in")
			if err != nil {
				t.Fatalf("read block_in: %v", err)
			}
			layerOuts, trunkOut, err := m.ForwardTrunk(fusedCtx, blockIn, 0)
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
					t.Errorf("%s layer_out.%d: cosine=%.10f max_abs_diff=%.3e (want >= %.5f, <= %.0e)",
						tr.Name, i, cos, diff, minCos, maxDiff)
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
				t.Errorf("%s trunk_out: cosine=%.10f max_abs_diff=%.3e (want >= %.5f, <= %.0e)",
					tr.Name, cos, diff, minCos, maxDiff)
			}

			if targetStore != nil {
				logits, err := m.ProjectDraftLogits(trunkOut, lmHead)
				if err != nil {
					t.Fatalf("ProjectDraftLogits: %v", err)
				}
				gotIDs := make([]int, len(logits))
				for p, row := range logits {
					gotIDs[p] = Argmax(row)
				}
				if !slices.Equal(gotIDs, tr.DraftedIDs) {
					t.Errorf("%s drafted_ids = %v, want %v", tr.Name, gotIDs, tr.DraftedIDs)
				}
				pos0Diff := maxAbsDiff(logits[0][:64], tr.DraftLogitsPos0First64)
				pos0Cos := cosine(logits[0][:64], tr.DraftLogitsPos0First64)
				t.Logf("%s draft_logits_pos0[:64]: cosine=%.10f max_abs_diff=%.3e", tr.Name, pos0Cos, pos0Diff)
				if pos0Cos < minCos || pos0Diff > maxDiff {
					t.Errorf("%s draft_logits_pos0[:64]: cosine=%.10f max_abs_diff=%.3e", tr.Name, pos0Cos, pos0Diff)
				}
			}
		})
	}
}

// TestSyntheticDFlash exercises every DFlash component against an independent
// reference written directly from the specification:
//   - FuseContext over 3 target taps (concat -> fc + optional bias -> hidden_norm)
//   - 2-layer non-causal cross-attention trunk with GQA (4 Q / 2 KV heads),
//     per-head QK-RMSNorm, split absolute RoPE (with non-zero ctxOffset),
//     un-normed fused context keys/values, SwiGLU MLP, and final RMSNorm
//   - Both config dialects (top-level and nested dflash_config + rope_parameters)
//   - Optional attention_bias=true and Llama-style no-QK-norm variant
//   - ProjectDraftLogits (logits_start = 1, skipping anchor slot 0)
func TestSyntheticDFlash(t *testing.T) {
	t.Parallel()
	rng := rand.New(rand.NewPCG(1101, 1102))

	const (
		hidden    = 12
		inter     = 20
		nLayers   = 2
		nHeads    = 4
		nKV       = 2
		headDim   = 6 // intentionally != hidden/nHeads to test explicit head_dim
		qDim      = nHeads * headDim
		kvDim     = nKV * headDim
		vocab     = 15
		nTaps     = 3
		ctxLen    = 5
		blockLen  = 4
		ctxOffset = 7
		eps       = 1e-5
		ropeTheta = 1000000.0
	)

	type layerW struct {
		inNorm, postNorm []float32
		qW, kW, vW, oW   []float32
		qB, kB, vB, oB   []float32
		qNorm, kNorm     []float32
		gateW, upW, dnW  []float32
	}

	buildAndVerify := func(t *testing.T, nestedCfg, withQKNorm, withAttnBias, withFCBias bool) {
		t.Helper()
		fcW := randF32(rng, hidden*nTaps*hidden, 0, 0.25)
		var fcB []float32
		if withFCBias {
			fcB = randF32(rng, hidden, 0, 0.2)
		}
		hiddenNormW := randF32(rng, hidden, 1.0, 0.2)
		finalNormW := randF32(rng, hidden, 1.0, 0.2)
		lmHeadW := randF32(rng, vocab*hidden, 0, 0.3)

		lw := make([]layerW, nLayers)
		for i := range nLayers {
			w := layerW{
				inNorm:   randF32(rng, hidden, 1.0, 0.2),
				postNorm: randF32(rng, hidden, 1.0, 0.2),
				qW:       randF32(rng, qDim*hidden, 0, 0.25),
				kW:       randF32(rng, kvDim*hidden, 0, 0.25),
				vW:       randF32(rng, kvDim*hidden, 0, 0.25),
				oW:       randF32(rng, hidden*qDim, 0, 0.25),
				gateW:    randF32(rng, inter*hidden, 0, 0.25),
				upW:      randF32(rng, inter*hidden, 0, 0.25),
				dnW:      randF32(rng, hidden*inter, 0, 0.25),
			}
			if withQKNorm {
				w.qNorm = randF32(rng, headDim, 1.0, 0.2)
				w.kNorm = randF32(rng, headDim, 1.0, 0.2)
			}
			if withAttnBias {
				w.qB = randF32(rng, qDim, 0, 0.2)
				w.kB = randF32(rng, kvDim, 0, 0.2)
				w.vB = randF32(rng, kvDim, 0, 0.2)
				w.oB = randF32(rng, hidden, 0, 0.2)
			}
			lw[i] = w
		}

		var cfgJSON string
		if nestedCfg {
			cfgJSON = fmt.Sprintf(`{
				"model_type": "qwen3",
				"hidden_size": %d, "intermediate_size": %d,
				"num_hidden_layers": %d, "num_attention_heads": %d,
				"num_key_value_heads": %d, "head_dim": %d, "vocab_size": %d,
				"rms_norm_eps": %g, "hidden_act": "silu", "attention_bias": %v,
				"rope_parameters": {"rope_type": "default", "rope_theta": %g},
				"dflash_config": {"block_size": %d, "mask_token_id": 14, "target_layer_ids": [0, 2, 4]}
			}`, hidden, inter, nLayers, nHeads, nKV, headDim, vocab, eps, withAttnBias, ropeTheta, blockLen)
		} else {
			cfgJSON = fmt.Sprintf(`{
				"model_type": "qwen3",
				"hidden_size": %d, "intermediate_size": %d,
				"num_hidden_layers": %d, "num_attention_heads": %d,
				"num_key_value_heads": %d, "head_dim": %d, "vocab_size": %d,
				"rms_norm_eps": %g, "hidden_act": "silu", "attention_bias": %v,
				"rope_theta": %g, "block_size": %d, "mask_token_id": 14,
				"target_layer_ids": [0, 2, 4]
			}`, hidden, inter, nLayers, nHeads, nKV, headDim, vocab, eps, withAttnBias, ropeTheta, blockLen)
		}

		ts := []synthTensor{
			{"fc.weight", []int{hidden, nTaps * hidden}, fcW},
			{"hidden_norm.weight", []int{hidden}, hiddenNormW},
			{"norm.weight", []int{hidden}, finalNormW},
		}
		if withFCBias {
			ts = append(ts, synthTensor{"fc.bias", []int{hidden}, fcB})
		}
		for i, w := range lw {
			pfx := fmt.Sprintf("layers.%d.", i)
			ts = append(ts,
				synthTensor{pfx + "input_layernorm.weight", []int{hidden}, w.inNorm},
				synthTensor{pfx + "post_attention_layernorm.weight", []int{hidden}, w.postNorm},
				synthTensor{pfx + "self_attn.q_proj.weight", []int{qDim, hidden}, w.qW},
				synthTensor{pfx + "self_attn.k_proj.weight", []int{kvDim, hidden}, w.kW},
				synthTensor{pfx + "self_attn.v_proj.weight", []int{kvDim, hidden}, w.vW},
				synthTensor{pfx + "self_attn.o_proj.weight", []int{hidden, qDim}, w.oW},
				synthTensor{pfx + "mlp.gate_proj.weight", []int{inter, hidden}, w.gateW},
				synthTensor{pfx + "mlp.up_proj.weight", []int{inter, hidden}, w.upW},
				synthTensor{pfx + "mlp.down_proj.weight", []int{hidden, inter}, w.dnW},
			)
			if withQKNorm {
				ts = append(ts,
					synthTensor{pfx + "self_attn.q_norm.weight", []int{headDim}, w.qNorm},
					synthTensor{pfx + "self_attn.k_norm.weight", []int{headDim}, w.kNorm},
				)
			}
			if withAttnBias {
				ts = append(ts,
					synthTensor{pfx + "self_attn.q_proj.bias", []int{qDim}, w.qB},
					synthTensor{pfx + "self_attn.k_proj.bias", []int{kvDim}, w.kB},
					synthTensor{pfx + "self_attn.v_proj.bias", []int{kvDim}, w.vB},
					synthTensor{pfx + "self_attn.o_proj.bias", []int{hidden}, w.oB},
				)
			}
		}

		dir := t.TempDir()
		writeSynthCheckpoint(t, dir, cfgJSON, ts)
		lmPath := filepath.Join(dir, "lm_head.safetensors")
		writeSafetensorsFile(t, lmPath, []synthTensor{{"lm_head.weight", []int{vocab, hidden}, lmHeadW}})

		m, err := LoadDFlash(dir)
		if err != nil {
			t.Fatalf("LoadDFlash: %v", err)
		}
		defer m.Close()

		if m.Config().HasQKNorm != withQKNorm {
			t.Fatalf("HasQKNorm = %v, want %v", m.Config().HasQKNorm, withQKNorm)
		}

		// Build synthetic target layer taps and block inputs.
		taps := make([][][]float64, nTaps)
		for k := range nTaps {
			taps[k] = make([][]float64, ctxLen)
			for p := range ctxLen {
				taps[k][p] = f32To64(randF32(rng, hidden, 0, 1.0))
			}
		}
		blockIn := make([][]float64, blockLen)
		for p := range blockLen {
			blockIn[p] = f32To64(randF32(rng, hidden, 0, 1.0))
		}

		gotFused, err := m.FuseContext(taps)
		if err != nil {
			t.Fatalf("FuseContext: %v", err)
		}
		gotLayers, gotTrunk, err := m.ForwardTrunk(gotFused, blockIn, ctxOffset)
		if err != nil {
			t.Fatalf("ForwardTrunk: %v", err)
		}

		lmStore, err := safetensors.OpenFile(lmPath)
		if err != nil {
			t.Fatalf("open lm_head: %v", err)
		}
		defer lmStore.Close()
		lmView, err := lmStore.View("lm_head.weight")
		if err != nil {
			t.Fatalf("view lm_head: %v", err)
		}
		gotLogits, err := m.ProjectDraftLogits(gotTrunk, lmView)
		if err != nil {
			t.Fatalf("ProjectDraftLogits: %v", err)
		}

		// Independent reference calculation.
		wantFused := make([][]float64, ctxLen)
		for p := range ctxLen {
			cat := make([]float64, 0, nTaps*hidden)
			for k := range nTaps {
				cat = append(cat, taps[k][p]...)
			}
			wantFused[p] = refRMSNorm(refMatVec(fcW, fcB, hidden, nTaps*hidden, cat), f32To64(hiddenNormW), eps)
		}
		if d := maxAbsDiff(flatten2D(gotFused), flatten2D(wantFused)); d > 1e-12 {
			t.Fatalf("FuseContext max_abs_diff = %.3e > 1e-12", d)
		}

		invFreq := make([]float64, headDim/2)
		for i := range headDim / 2 {
			invFreq[i] = 1.0 / math.Pow(ropeTheta, float64(2*i)/float64(headDim))
		}
		rotHalf := func(v []float64, pos int) []float64 {
			half := len(v) / 2
			out := make([]float64, len(v))
			for i := range half {
				ang := float64(pos) * invFreq[i]
				c, s := math.Cos(ang), math.Sin(ang)
				out[i] = v[i]*c - v[i+half]*s
				out[i+half] = v[i+half]*c + v[i]*s
			}
			return out
		}

		x := cloneRows(blockIn)
		for li, w := range lw {
			h := make([][]float64, blockLen)
			for p := range blockLen {
				h[p] = refRMSNorm(x[p], f32To64(w.inNorm), eps)
			}
			qs := make([][][]float64, blockLen)
			for p := range blockLen {
				qFlat := refMatVec(w.qW, w.qB, qDim, hidden, h[p])
				qs[p] = make([][]float64, nHeads)
				for hd := range nHeads {
					qh := qFlat[hd*headDim : (hd+1)*headDim]
					if withQKNorm {
						qh = refRMSNorm(qh, f32To64(w.qNorm), eps)
					}
					qs[p][hd] = rotHalf(qh, ctxOffset+ctxLen+p)
				}
			}
			kvLen := ctxLen + blockLen
			ks := make([][][]float64, kvLen)
			vs := make([][][]float64, kvLen)
			for p := range kvLen {
				var src []float64
				if p < ctxLen {
					src = wantFused[p]
				} else {
					src = h[p-ctxLen]
				}
				kFlat := refMatVec(w.kW, w.kB, kvDim, hidden, src)
				vFlat := refMatVec(w.vW, w.vB, kvDim, hidden, src)
				ks[p] = make([][]float64, nKV)
				vs[p] = make([][]float64, nKV)
				for hd := range nKV {
					kh := kFlat[hd*headDim : (hd+1)*headDim]
					if withQKNorm {
						kh = refRMSNorm(kh, f32To64(w.kNorm), eps)
					}
					ks[p][hd] = rotHalf(kh, ctxOffset+p)
					vs[p][hd] = vFlat[hd*headDim : (hd+1)*headDim]
				}
			}

			scale := 1.0 / math.Sqrt(float64(headDim))
			for p := range blockLen {
				cat := make([]float64, qDim)
				for hd := range nHeads {
					kv := hd / (nHeads / nKV)
					scores := make([]float64, kvLen)
					mVal := math.Inf(-1)
					for k := range kvLen {
						var s float64
						for d := range headDim {
							s += qs[p][hd][d] * ks[k][kv][d]
						}
						scores[k] = s * scale
						mVal = max(mVal, scores[k])
					}
					var sum float64
					for k := range scores {
						scores[k] = math.Exp(scores[k] - mVal)
						sum += scores[k]
					}
					for k := range scores {
						wt := scores[k] / sum
						for d := range headDim {
							cat[hd*headDim+d] += wt * vs[k][kv][d]
						}
					}
				}
				oOut := refMatVec(w.oW, w.oB, hidden, qDim, cat)
				for d := range hidden {
					x[p][d] += oOut[d]
				}
				mh := refRMSNorm(x[p], f32To64(w.postNorm), eps)
				g := refMatVec(w.gateW, nil, inter, hidden, mh)
				u := refMatVec(w.upW, nil, inter, hidden, mh)
				mid := make([]float64, inter)
				for i := range inter {
					mid[i] = (g[i] / (1.0 + math.Exp(-g[i]))) * u[i]
				}
				mlpOut := refMatVec(w.dnW, nil, hidden, inter, mid)
				for d := range hidden {
					x[p][d] += mlpOut[d]
				}
			}

			if d := maxAbsDiff(flatten2D(gotLayers[li]), flatten2D(x)); d > 1e-12 {
				t.Fatalf("layer %d max_abs_diff = %.3e > 1e-12", li, d)
			}
		}

		wantTrunk := make([][]float64, blockLen)
		for p := range blockLen {
			wantTrunk[p] = refRMSNorm(x[p], f32To64(finalNormW), eps)
		}
		if d := maxAbsDiff(flatten2D(gotTrunk), flatten2D(wantTrunk)); d > 1e-12 {
			t.Fatalf("trunkOut max_abs_diff = %.3e > 1e-12", d)
		}
		if len(gotLogits) != blockLen-1 {
			t.Fatalf("len(draftLogits) = %d, want %d", len(gotLogits), blockLen-1)
		}
		for p := range blockLen - 1 {
			wantL := refMatVec(lmHeadW, nil, vocab, hidden, wantTrunk[p+1])
			if d := maxAbsDiff(gotLogits[p], wantL); d > 1e-12 {
				t.Fatalf("draftLogits[%d] max_abs_diff = %.3e > 1e-12", p, d)
			}
		}
	}

	t.Run("top_level_qknorm", func(t *testing.T) { buildAndVerify(t, false, true, false, false) })
	t.Run("nested_bias_no_qknorm", func(t *testing.T) { buildAndVerify(t, true, false, true, true) })
}

func TestDFlashConfigRejectsUnsupported(t *testing.T) {
	t.Parallel()
	cases := []struct {
		name string
		json string
	}{
		{"bad_act", `{"hidden_size":8,"intermediate_size":16,"num_hidden_layers":1,"num_attention_heads":2,"block_size":4,"target_layer_ids":[0],"hidden_act":"gelu"}`},
		{"bad_rope_type", `{"hidden_size":8,"intermediate_size":16,"num_hidden_layers":1,"num_attention_heads":2,"block_size":4,"target_layer_ids":[0],"rope_parameters":{"rope_type":"yarn","rope_theta":10000}}`},
		{"rope_scaling_yarn", `{"hidden_size":8,"intermediate_size":16,"num_hidden_layers":1,"num_attention_heads":2,"block_size":4,"target_layer_ids":[0],"rope_scaling":{"rope_type":"yarn","factor":4.0}}`},
		{"rope_scaling_legacy_type", `{"hidden_size":8,"intermediate_size":16,"num_hidden_layers":1,"num_attention_heads":2,"block_size":4,"target_layer_ids":[0],"rope_scaling":{"type":"linear","factor":2.0}}`},
		{"layer_types_sliding", `{"hidden_size":8,"intermediate_size":16,"num_hidden_layers":1,"num_attention_heads":2,"block_size":4,"target_layer_ids":[0],"layer_types":["sliding_attention"]}`},
		{"sliding_window", `{"hidden_size":8,"intermediate_size":16,"num_hidden_layers":1,"num_attention_heads":2,"block_size":4,"target_layer_ids":[0],"sliding_window":128}`},
		{"use_sliding_window", `{"hidden_size":8,"intermediate_size":16,"num_hidden_layers":1,"num_attention_heads":2,"block_size":4,"target_layer_ids":[0],"use_sliding_window":true}`},
		{"partial_rotary_top", `{"hidden_size":8,"intermediate_size":16,"num_hidden_layers":1,"num_attention_heads":2,"block_size":4,"target_layer_ids":[0],"partial_rotary_factor":0.5}`},
		{"partial_rotary_in_rope_params", `{"hidden_size":8,"intermediate_size":16,"num_hidden_layers":1,"num_attention_heads":2,"block_size":4,"target_layer_ids":[0],"rope_parameters":{"rope_type":"default","partial_rotary_factor":0.5}}`},
		{"no_taps", `{"hidden_size":8,"intermediate_size":16,"num_hidden_layers":1,"num_attention_heads":2,"block_size":4}`},
		{"conflict_block", `{"hidden_size":8,"intermediate_size":16,"num_hidden_layers":1,"num_attention_heads":2,"block_size":4,"target_layer_ids":[0],"dflash_config":{"block_size":8}}`},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			dir := t.TempDir()
			if err := os.WriteFile(filepath.Join(dir, "config.json"), []byte(tc.json), 0o644); err != nil {
				t.Fatal(err)
			}
			if _, _, err := parseRawBlockDraftConfig(dir); err == nil {
				t.Errorf("parseRawBlockDraftConfig(%s): expected error, got nil", tc.name)
			}
		})
	}
}
