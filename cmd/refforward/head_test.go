package main

import (
	"bytes"
	"encoding/json"
	"fmt"
	"math"
	"math/rand/v2"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/townsendmerino/refforward/forward"
	"github.com/townsendmerino/refforward/heads"
	"github.com/townsendmerino/refforward/safetensors"
)

// TestHeadTensorStatsMatchesPyTorchGolden checks computeHeadTensorStats
// (including Bessel's N-1 sample std) directly against PyTorch's double()
// stats recorded in testdata/dflash_qwen3_4b_golden.json + _ref.safetensors.
func TestHeadTensorStatsMatchesPyTorchGolden(t *testing.T) {
	t.Parallel()
	raw, err := os.ReadFile(filepath.Join("..", "..", "testdata", "dflash_qwen3_4b_golden.json"))
	if err != nil {
		t.Fatalf("read dflash golden: %v", err)
	}
	var g struct {
		Traces []struct {
			Name    string                     `json:"name"`
			Tensors map[string]headTensorStats `json:"tensors"`
		} `json:"traces"`
	}
	if err := json.Unmarshal(raw, &g); err != nil {
		t.Fatalf("parse dflash golden: %v", err)
	}
	ref, err := safetensors.OpenFile(filepath.Join("..", "..", "testdata", "dflash_qwen3_4b_ref.safetensors"))
	if err != nil {
		t.Fatalf("open dflash ref safetensors: %v", err)
	}
	defer ref.Close()

	for _, tr := range g.Traces {
		for key, want := range tr.Tensors {
			mat, err := readSafetensorsMatrix2D(ref, tr.Name+"/"+key)
			if err != nil {
				t.Fatalf("read %s/%s: %v", tr.Name, key, err)
			}
			got := computeHeadTensorStats(mat)
			if !slices.Equal(got.Shape, want.Shape) {
				t.Errorf("%s/%s shape = %v, want %v", tr.Name, key, got.Shape, want.Shape)
			}
			// Relative tolerance 1e-12 for float64 reduction order differences vs PyTorch.
			checkClose := func(field string, a, b float64) {
				scale := max(1.0, math.Abs(b))
				if d := math.Abs(a - b); d > 1e-12*scale {
					t.Errorf("%s/%s %s = %.15g, want %.15g (diff %.3e)", tr.Name, key, field, a, b, d)
				}
			}
			checkClose("mean", got.Mean, want.Mean)
			checkClose("std", got.Std, want.Std)
			checkClose("min", got.Min, want.Min)
			checkClose("max", got.Max, want.Max)
			if len(got.First8) != len(want.First8) {
				t.Errorf("%s/%s first8 len = %d, want %d", tr.Name, key, len(got.First8), len(want.First8))
				continue
			}
			for i := range want.First8 {
				checkClose(fmt.Sprintf("first8[%d]", i), got.First8[i], want.First8[i])
			}
		}
	}
}

// TestHeadClefSelfContained tests `refforward head` on Clef in three modes:
//  1. end-to-end with -backbone (qwen3_5-tiny-normw) matching testdata/clef-tiny/golden.json,
//  2. isolated-head directory mode (array_output=true + -ref-in/-ref-out *.hidden.f32/*.rows.f32),
//  3. inline precomputed hidden + lm_head_rows mode.
func TestHeadClefSelfContained(t *testing.T) {
	t.Parallel()
	ckpt := filepath.Join("..", "..", "testdata", "clef-tiny")
	backbone := filepath.Join("..", "..", "testdata", "qwen3_5-tiny-normw")
	wantRaw, err := os.ReadFile(filepath.Join(ckpt, "golden.json"))
	if err != nil {
		t.Fatalf("read clef-tiny/golden.json: %v", err)
	}

	// 1. Backbone e2e mode (also checks deterministic repeated runs).
	computed := map[string]bool{"n_tokens": true, "logits": true, "probs": true}
	inBytes := deriveHeadInputsFromGoldenObject(t, wantRaw, "items", computed, nil, nil)
	dir := t.TempDir()
	inPath := filepath.Join(dir, "inputs.json")
	out1 := filepath.Join(dir, "out1.json")
	out2 := filepath.Join(dir, "out2.json")
	if err := os.WriteFile(inPath, inBytes, 0o644); err != nil {
		t.Fatal(err)
	}
	var stderr bytes.Buffer
	if err := runHead([]string{"-ckpt", ckpt, "-backbone", backbone, "-inputs", inPath, "-out", out1, "-emit", "n_tokens=n_tokens,logits=logits,probs=probs"}, &stderr); err != nil {
		t.Fatalf("runHead(clef e2e #1): %v\n%s", err, stderr.String())
	}
	if err := runHead([]string{"-ckpt", ckpt, "-backbone", backbone, "-inputs", inPath, "-out", out2, "-emit", "n_tokens=n_tokens,logits=logits,probs=probs"}, &stderr); err != nil {
		t.Fatalf("runHead(clef e2e #2): %v", err)
	}
	b1, err := os.ReadFile(out1)
	if err != nil {
		t.Fatal(err)
	}
	b2, err := os.ReadFile(out2)
	if err != nil {
		t.Fatal(err)
	}
	if !bytes.Equal(b1, b2) {
		t.Fatal("clef e2e output is not deterministic across repeated runs")
	}
	if _, err := compareHeadGoldenObjects(b1, wantRaw, "items", computed, nil, nil, 1e-5, 0.99999); err != nil {
		t.Fatalf("clef e2e vs committed golden: %v", err)
	}

	// 2. Isolated-head directory mode (array_output=true + *.hidden.f32 / *.rows.f32).
	// Build a real-shape isolated directory from item 0 & 3 of clef-tiny.
	bb, err := forward.Load(backbone)
	if err != nil {
		t.Fatalf("forward.Load: %v", err)
	}
	defer bb.Close()
	var g struct {
		Items []struct {
			Name      string              `json:"name"`
			InputIDs  []int               `json:"input_ids"`
			NTokens   int                 `json:"n_tokens"`
			Logits    [][]float64         `json:"logits"`
			Probs     [][]float64         `json:"probs"`
			Questions []clefInputQuestion `json:"questions"`
		} `json:"items"`
	}
	if err := json.Unmarshal(wantRaw, &g); err != nil {
		t.Fatal(err)
	}

	refInDir := filepath.Join(dir, "clef_ref_in")
	refOutDir := filepath.Join(dir, "clef_ref_out")
	type isoItem struct {
		Tag       string              `json:"tag"`
		ID        string              `json:"id"`
		N         int                 `json:"n"`
		IDs       []int               `json:"ids"`
		RowTokens []int               `json:"row_tokens"`
		Logits    [][]float64         `json:"logits"`
		Probs     [][]float64         `json:"probs"`
		Questions []clefInputQuestion `json:"questions"`
	}
	var wantArr []isoItem
	var inlineItems []map[string]any
	for _, idx := range []int{0, 3} {
		it := g.Items[idx]
		tag := fmt.Sprintf("item%d", idx)
		h, err := bb.AllHidden(it.InputIDs)
		if err != nil {
			t.Fatal(err)
		}
		tokSet := make(map[int]bool)
		for _, q := range it.Questions {
			for _, sp := range q.OptionSpans {
				for pos := sp[0]; pos < sp[1]; pos++ {
					tokSet[it.InputIDs[pos]] = true
				}
			}
		}
		var rowToks []int
		for tok := range tokSet {
			rowToks = append(rowToks, tok)
		}
		slices.Sort(rowToks)
		rowMat := make([][]float64, len(rowToks))
		rowMap := make(map[string][]float64, len(rowToks))
		for j, tok := range rowToks {
			r, err := bb.LMHeadRow(tok)
			if err != nil {
				t.Fatal(err)
			}
			rowMat[j] = r
			rowMap[fmt.Sprintf("%d", tok)] = r
		}
		if err := writeF32MatrixFile(filepath.Join(refInDir, tag+".hidden.f32"), h); err != nil {
			t.Fatal(err)
		}
		if err := writeF32MatrixFile(filepath.Join(refInDir, tag+".rows.f32"), rowMat); err != nil {
			t.Fatal(err)
		}
		wantArr = append(wantArr, isoItem{
			Tag: tag, ID: it.Name, N: it.NTokens, IDs: it.InputIDs, RowTokens: rowToks,
			Logits: it.Logits, Probs: it.Probs, Questions: it.Questions,
		})
		inlineItems = append(inlineItems, map[string]any{
			"name":         it.Name,
			"input_ids":    it.InputIDs,
			"questions":    it.Questions,
			"hidden":       h,
			"lm_head_rows": rowMap,
		})
	}
	wantArrRaw, err := json.Marshal(wantArr)
	if err != nil {
		t.Fatal(err)
	}
	arrInBytes := deriveHeadInputsFromGoldenArray(t, wantArrRaw, computed)
	arrInPath := filepath.Join(dir, "iso_inputs.json")
	arrOutPath := filepath.Join(refOutDir, "golden.json")
	if err := os.WriteFile(arrInPath, arrInBytes, 0o644); err != nil {
		t.Fatal(err)
	}
	stderr.Reset()
	if err := runHead([]string{"-ckpt", ckpt, "-inputs", arrInPath, "-ref-in", refInDir, "-out", arrOutPath, "-ref-out", refOutDir}, &stderr); err != nil {
		t.Fatalf("runHead(clef isolated): %v\n%s", err, stderr.String())
	}
	gotArrRaw, err := os.ReadFile(arrOutPath)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := compareHeadGoldenArrays(gotArrRaw, wantArrRaw, computed, 1e-5, 0.99999); err != nil {
		t.Fatalf("clef isolated array mismatch: %v", err)
	}
	for _, it := range wantArr {
		for _, suffix := range []string{".hidden.f32", ".rows.f32"} {
			gotB, err := os.ReadFile(filepath.Join(refOutDir, it.Tag+suffix))
			if err != nil {
				t.Fatalf("missing output %s%s: %v", it.Tag, suffix, err)
			}
			wantB, err := os.ReadFile(filepath.Join(refInDir, it.Tag+suffix))
			if err != nil {
				t.Fatal(err)
			}
			if !bytes.Equal(gotB, wantB) {
				t.Fatalf("%s%s bytes differ from input", it.Tag, suffix)
			}
		}
	}

	// 3. Inline precomputed hidden + lm_head_rows mode.
	inlineInPath := filepath.Join(dir, "inline_inputs.json")
	inlineOutPath := filepath.Join(dir, "inline_out.json")
	inlinePayload, err := json.Marshal(map[string]any{
		"meta":  map[string]any{"head": map[string]any{"hidden_size": 64, "width": 32}},
		"items": inlineItems,
	})
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(inlineInPath, inlinePayload, 0o644); err != nil {
		t.Fatal(err)
	}
	stderr.Reset()
	if err := runHead([]string{"-ckpt", ckpt, "-inputs", inlineInPath, "-out", inlineOutPath, "-emit", "n_tokens=n_tokens,logits=logits,probs=probs"}, &stderr); err != nil {
		t.Fatalf("runHead(clef inline): %v\n%s", err, stderr.String())
	}
	var inlineOut struct {
		Items []struct {
			NTokens int         `json:"n_tokens"`
			Logits  [][]float64 `json:"logits"`
			Probs   [][]float64 `json:"probs"`
		} `json:"items"`
	}
	inlineOutRaw, err := os.ReadFile(inlineOutPath)
	if err != nil {
		t.Fatal(err)
	}
	if err := json.Unmarshal(inlineOutRaw, &inlineOut); err != nil {
		t.Fatal(err)
	}
	if len(inlineOut.Items) != 2 || inlineOut.Items[0].NTokens != g.Items[0].NTokens {
		t.Fatalf("inline clef output unexpected: %+v", inlineOut)
	}
}

// TestHeadJEVSelfContained tests `refforward head` on JEV in four modes:
//  1. end-to-end with -backbone + auto-loaded unmerged LoRA against testdata/jev_head_tiny_golden.json,
//  2. -no-adapter proves disabling LoRA changes outputs materially,
//  3. calibration-only mode (-emit T=temperature,p=probs without -backbone),
//  4. precomputed -ref-in safetensors hidden states mode.
func TestHeadJEVSelfContained(t *testing.T) {
	t.Parallel()
	ckpt := filepath.Join("..", "..", "testdata", "jev-tiny")
	backbone := filepath.Join("..", "..", "testdata", "qwen3_5-tiny")
	wantRaw, err := os.ReadFile(filepath.Join("..", "..", "testdata", "jev_head_tiny_golden.json"))
	if err != nil {
		t.Fatalf("read jev_head_tiny_golden.json: %v", err)
	}

	computed := map[string]bool{"logits": true, "T": true, "p": true}
	inBytes := deriveHeadInputsFromGoldenObject(t, wantRaw, "cases", computed, nil, nil)
	dir := t.TempDir()
	inPath := filepath.Join(dir, "inputs.json")
	outPath := filepath.Join(dir, "golden.json")
	if err := os.WriteFile(inPath, inBytes, 0o644); err != nil {
		t.Fatal(err)
	}

	// 1. Full e2e with auto-loaded unmerged LoRA.
	var stderr bytes.Buffer
	if err := runHead([]string{"-ckpt", ckpt, "-backbone", backbone, "-inputs", inPath, "-out", outPath}, &stderr); err != nil {
		t.Fatalf("runHead(jev e2e): %v\n%s", err, stderr.String())
	}
	gotRaw, err := os.ReadFile(outPath)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := compareHeadGoldenObjects(gotRaw, wantRaw, "cases", computed, nil, nil, 1e-5, 0.99999); err != nil {
		t.Fatalf("jev e2e vs committed golden: %v", err)
	}

	// 2. With -no-adapter, output MUST diverge from the LoRA-adapted golden.
	noAdOut := filepath.Join(dir, "no_adapter.json")
	stderr.Reset()
	if err := runHead([]string{"-ckpt", ckpt, "-backbone", backbone, "-no-adapter", "-inputs", inPath, "-out", noAdOut}, &stderr); err != nil {
		t.Fatalf("runHead(jev -no-adapter): %v\n%s", err, stderr.String())
	}
	noAdRaw, err := os.ReadFile(noAdOut)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := compareHeadGoldenObjects(noAdRaw, wantRaw, "cases", computed, nil, nil, 1e-5, 0.99999); err == nil {
		t.Fatal("jev -no-adapter unexpectedly matched LoRA-adapted golden")
	}

	// 3. Calibration-only mode (no -backbone, logits passed through).
	calComputed := map[string]bool{"T": true, "p": true}
	calInBytes := deriveHeadInputsFromGoldenObject(t, wantRaw, "cases", calComputed, nil, nil)
	calInPath := filepath.Join(dir, "cal_inputs.json")
	calOutPath := filepath.Join(dir, "cal_out.json")
	if err := os.WriteFile(calInPath, calInBytes, 0o644); err != nil {
		t.Fatal(err)
	}
	stderr.Reset()
	if err := runHead([]string{"-ckpt", ckpt, "-inputs", calInPath, "-out", calOutPath, "-emit", "T=temperature,p=probs"}, &stderr); err != nil {
		t.Fatalf("runHead(jev cal-only): %v\n%s", err, stderr.String())
	}
	calOutRaw, err := os.ReadFile(calOutPath)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := compareHeadGoldenObjects(calOutRaw, wantRaw, "cases", calComputed, nil, nil, 1e-5, 0.99999); err != nil {
		t.Fatalf("jev cal-only mismatch: %v", err)
	}

	// 4. Precomputed -ref-in safetensors mode.
	bb, err := forward.Load(backbone)
	if err != nil {
		t.Fatal(err)
	}
	defer bb.Close()
	ad, err := heads.LoadLoRAAdapter(filepath.Join(ckpt, "adapter"))
	if err != nil {
		t.Fatal(err)
	}
	defer ad.Close()
	srcMods := ad.Modules()
	fwdMods := make([]forward.LoRAModule, len(srcMods))
	for i, sm := range srcMods {
		fwdMods[i] = forward.LoRAModule{Name: sm.Name, Scale: sm.Scale, A: sm.A, B: sm.B}
	}
	if err := bb.ApplyLoRA(fwdMods); err != nil {
		t.Fatal(err)
	}
	var parsed struct {
		Cases []struct {
			IDs []int `json:"ids"`
		} `json:"cases"`
	}
	if err := json.Unmarshal(wantRaw, &parsed); err != nil {
		t.Fatal(err)
	}
	var refTs []safetensorsF32Tensor
	for i, c := range parsed.Cases {
		allH, err := bb.AllHidden(c.IDs)
		if err != nil {
			t.Fatal(err)
		}
		sh, f32 := slice1DF32(allH[len(allH)-1])
		refTs = append(refTs, safetensorsF32Tensor{Name: fmt.Sprintf("case_%d", i), Shape: sh, Data: f32})
	}
	refInPath := filepath.Join(dir, "jev_hidden.safetensors")
	if err := writeSafetensorsF32(refInPath, nil, refTs); err != nil {
		t.Fatal(err)
	}
	refOutPath := filepath.Join(dir, "jev_ref_out.json")
	stderr.Reset()
	if err := runHead([]string{"-ckpt", ckpt, "-inputs", inPath, "-ref-in", refInPath, "-out", refOutPath}, &stderr); err != nil {
		t.Fatalf("runHead(jev -ref-in): %v\n%s", err, stderr.String())
	}
	refOutRaw, err := os.ReadFile(refOutPath)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := compareHeadGoldenObjects(refOutRaw, wantRaw, "cases", computed, nil, nil, 1e-5, 0.99999); err != nil {
		t.Fatalf("jev -ref-in mismatch: %v", err)
	}
}

func randSliceF32(rng *rand.Rand, n int, mean, scale float64) []float32 {
	out := make([]float32, n)
	for i := range n {
		out[i] = float32(mean + rng.NormFloat64()*scale)
	}
	return out
}

// TestHeadDFlashSynthetic builds a tiny synthetic DFlash drafter and target
// lm_head, runs `refforward head` with both -ref-in/-ref-out safetensors and
// taps fusion, and verifies JSON and safetensors outputs against heads.LoadDFlash.
func TestHeadDFlashSynthetic(t *testing.T) {
	t.Parallel()
	rng := rand.New(rand.NewPCG(2101, 2102))
	const (
		hidden   = 8
		inter    = 16
		nLayers  = 2
		nHeads   = 2
		nKV      = 1
		headDim  = 4
		vocab    = 12
		nTaps    = 2
		ctxLen   = 4
		blockLen = 5
		maskID   = 11
	)

	dir := t.TempDir()
	ckptDir := filepath.Join(dir, "dflash-tiny")
	targetDir := filepath.Join(dir, "target-tiny")
	if err := os.MkdirAll(ckptDir, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.MkdirAll(targetDir, 0o755); err != nil {
		t.Fatal(err)
	}

	cfgJSON := fmt.Sprintf(`{
		"model_type": "qwen3",
		"hidden_size": %d, "intermediate_size": %d,
		"num_hidden_layers": %d, "num_attention_heads": %d,
		"num_key_value_heads": %d, "head_dim": %d, "vocab_size": %d,
		"rms_norm_eps": 1e-6, "hidden_act": "silu", "rope_theta": 1000000,
		"block_size": %d, "mask_token_id": %d, "target_layer_ids": [0, 2]
	}`, hidden, inter, nLayers, nHeads, nKV, headDim, vocab, blockLen, maskID)
	if err := os.WriteFile(filepath.Join(ckptDir, "config.json"), []byte(cfgJSON), 0o644); err != nil {
		t.Fatal(err)
	}
	ts := []safetensorsF32Tensor{
		{"fc.weight", []int{hidden, nTaps * hidden}, randSliceF32(rng, hidden*nTaps*hidden, 0, 0.25)},
		{"hidden_norm.weight", []int{hidden}, randSliceF32(rng, hidden, 1.0, 0.15)},
		{"norm.weight", []int{hidden}, randSliceF32(rng, hidden, 1.0, 0.15)},
	}
	for i := range nLayers {
		pfx := fmt.Sprintf("layers.%d.", i)
		ts = append(ts,
			safetensorsF32Tensor{pfx + "input_layernorm.weight", []int{hidden}, randSliceF32(rng, hidden, 1.0, 0.15)},
			safetensorsF32Tensor{pfx + "post_attention_layernorm.weight", []int{hidden}, randSliceF32(rng, hidden, 1.0, 0.15)},
			safetensorsF32Tensor{pfx + "self_attn.q_proj.weight", []int{nHeads * headDim, hidden}, randSliceF32(rng, nHeads*headDim*hidden, 0, 0.25)},
			safetensorsF32Tensor{pfx + "self_attn.k_proj.weight", []int{nKV * headDim, hidden}, randSliceF32(rng, nKV*headDim*hidden, 0, 0.25)},
			safetensorsF32Tensor{pfx + "self_attn.v_proj.weight", []int{nKV * headDim, hidden}, randSliceF32(rng, nKV*headDim*hidden, 0, 0.25)},
			safetensorsF32Tensor{pfx + "self_attn.o_proj.weight", []int{hidden, nHeads * headDim}, randSliceF32(rng, hidden*nHeads*headDim, 0, 0.25)},
			safetensorsF32Tensor{pfx + "self_attn.q_norm.weight", []int{headDim}, randSliceF32(rng, headDim, 1.0, 0.15)},
			safetensorsF32Tensor{pfx + "self_attn.k_norm.weight", []int{headDim}, randSliceF32(rng, headDim, 1.0, 0.15)},
			safetensorsF32Tensor{pfx + "mlp.gate_proj.weight", []int{inter, hidden}, randSliceF32(rng, inter*hidden, 0, 0.25)},
			safetensorsF32Tensor{pfx + "mlp.up_proj.weight", []int{inter, hidden}, randSliceF32(rng, inter*hidden, 0, 0.25)},
			safetensorsF32Tensor{pfx + "mlp.down_proj.weight", []int{hidden, inter}, randSliceF32(rng, hidden*inter, 0, 0.25)},
		)
	}
	if err := writeSafetensorsF32(filepath.Join(ckptDir, "model.safetensors"), nil, ts); err != nil {
		t.Fatal(err)
	}
	targetStPath := filepath.Join(targetDir, "model.safetensors")
	if err := writeSafetensorsF32(targetStPath, nil, []safetensorsF32Tensor{
		{"model.embed_tokens.weight", []int{vocab, hidden}, randSliceF32(rng, vocab*hidden, 0, 0.3)},
		{"lm_head.weight", []int{vocab, hidden}, randSliceF32(rng, vocab*hidden, 0, 0.3)},
	}); err != nil {
		t.Fatal(err)
	}

	// Compute reference using heads.LoadDFlash directly.
	m, err := heads.LoadDFlash(ckptDir)
	if err != nil {
		t.Fatalf("LoadDFlash: %v", err)
	}
	defer m.Close()
	tStore, err := safetensors.OpenFile(targetStPath)
	if err != nil {
		t.Fatal(err)
	}
	defer tStore.Close()
	lmHeadView, err := tStore.View("lm_head.weight")
	if err != nil {
		t.Fatal(err)
	}
	embedView, err := tStore.View("model.embed_tokens.weight")
	if err != nil {
		t.Fatal(err)
	}

	tap0 := randSliceF32(rng, ctxLen*hidden, 0, 0.8)
	tap1 := randSliceF32(rng, ctxLen*hidden, 0, 0.8)
	refInPath := filepath.Join(dir, "ref_in.safetensors")
	if err := writeSafetensorsF32(refInPath, nil, []safetensorsF32Tensor{
		{"raw/taps.0", []int{ctxLen, hidden}, tap0},
		{"raw/taps.1", []int{ctxLen, hidden}, tap1},
	}); err != nil {
		t.Fatal(err)
	}
	refInStore, err := safetensors.OpenFile(refInPath)
	if err != nil {
		t.Fatal(err)
	}
	defer refInStore.Close()
	mTap0, err := readSafetensorsMatrix2D(refInStore, "raw/taps.0")
	if err != nil {
		t.Fatal(err)
	}
	mTap1, err := readSafetensorsMatrix2D(refInStore, "raw/taps.1")
	if err != nil {
		t.Fatal(err)
	}
	wantFused, err := m.FuseContext([][][]float64{mTap0, mTap1})
	if err != nil {
		t.Fatal(err)
	}
	blockIDs := []int{3, maskID, maskID, maskID, maskID}
	wantBlockIn, err := decodeEmbedRows(embedView, blockIDs, hidden)
	if err != nil {
		t.Fatal(err)
	}
	wantLayers, wantTrunk, err := m.ForwardTrunk(wantFused, wantBlockIn, 0)
	if err != nil {
		t.Fatal(err)
	}
	wantLogits, err := m.ProjectDraftLogits(wantTrunk, lmHeadView)
	if err != nil {
		t.Fatal(err)
	}
	wantDrafted := make([]int, len(wantLogits))
	for p, row := range wantLogits {
		wantDrafted[p] = heads.Argmax(row)
	}

	inJSON := fmt.Sprintf(`{
		"meta": {"note": "synthetic dflash", "drafter": "tiny", "target": "tiny", "dtype": "float32"},
		"traces": [{
			"name": "raw",
			"prompt_ids": [1, 2, 3, 4],
			"block_size": %d,
			"target_layer_ids": [0, 2],
			"mask_token_id": %d,
			"anchor_token": 3,
			"block_ids": [3, %d, %d, %d, %d],
			"drafted_text": "ok",
			"expect_drafted_ids": %s,
			"key_order": ["name","prompt_ids","block_size","target_layer_ids","mask_token_id","anchor_token","block_ids","tensors","drafted_ids","drafted_text","draft_logits_topk","draft_logits_pos0_first64"]
		}],
		"key_order": ["note","drafter","target","dtype","traces"]
	}`, blockLen, maskID, maskID, maskID, maskID, maskID, mustJSON(t, wantDrafted))

	inPath := filepath.Join(dir, "inputs.json")
	outPath := filepath.Join(dir, "golden.json")
	refOutPath := filepath.Join(dir, "ref_out.safetensors")
	if err := os.WriteFile(inPath, []byte(inJSON), 0o644); err != nil {
		t.Fatal(err)
	}

	var stderr bytes.Buffer
	args := []string{
		"-ckpt", ckptDir,
		"-backbone", targetStPath,
		"-inputs", inPath,
		"-ref-in", refInPath,
		"-out", outPath,
		"-ref-out", refOutPath,
		"-top-k", "4",
	}
	if err := runHead(args, &stderr); err != nil {
		t.Fatalf("runHead(dflash synth): %v\n%s", err, stderr.String())
	}

	gotRaw, err := os.ReadFile(outPath)
	if err != nil {
		t.Fatal(err)
	}
	var got struct {
		Traces []struct {
			Name                   string                     `json:"name"`
			Tensors                map[string]headTensorStats `json:"tensors"`
			DraftedIDs             []int                      `json:"drafted_ids"`
			DraftLogitsTopK        [][][2]float64             `json:"draft_logits_topk"`
			DraftLogitsPos0First64 []float64                  `json:"draft_logits_pos0_first64"`
		} `json:"traces"`
	}
	if err := json.Unmarshal(gotRaw, &got); err != nil {
		t.Fatal(err)
	}
	if len(got.Traces) != 1 || !slices.Equal(got.Traces[0].DraftedIDs, wantDrafted) {
		t.Fatalf("drafted_ids = %v, want %v", got.Traces[0].DraftedIDs, wantDrafted)
	}
	if len(got.Traces[0].DraftLogitsTopK) != blockLen-1 || len(got.Traces[0].DraftLogitsTopK[0]) != 4 {
		t.Fatalf("unexpected topk shape: %v", got.Traces[0].DraftLogitsTopK)
	}
	if len(got.Traces[0].DraftLogitsPos0First64) != vocab {
		t.Fatalf("pos0_first64 len = %d, want %d", len(got.Traces[0].DraftLogitsPos0First64), vocab)
	}

	// Verify companion safetensors tensors match heads.LoadDFlash to f32 precision.
	outSt, err := safetensors.OpenFile(refOutPath)
	if err != nil {
		t.Fatalf("open ref_out: %v", err)
	}
	defer outSt.Close()
	wantNames := []string{"raw/block_in", "raw/fused_context", "raw/layer_out.0", "raw/layer_out.1", "raw/trunk_out"}
	if !slices.Equal(outSt.Names(), wantNames) {
		t.Fatalf("ref_out names = %v, want %v", outSt.Names(), wantNames)
	}
	gotTrunk, err := readSafetensorsMatrix2D(outSt, "raw/trunk_out")
	if err != nil {
		t.Fatal(err)
	}
	var res headCompareResult
	res.worstCos = 1.0
	if err := checkHeadFloatSlice("trunk_out", flatten2D64(gotTrunk), flatten2D64(wantTrunk), 1e-5, 0.99999, &res); err != nil {
		t.Fatal(err)
	}
	for li, wl := range wantLayers {
		gl, err := readSafetensorsMatrix2D(outSt, fmt.Sprintf("raw/layer_out.%d", li))
		if err != nil {
			t.Fatal(err)
		}
		if err := checkHeadFloatSlice(fmt.Sprintf("layer_out.%d", li), flatten2D64(gl), flatten2D64(wl), 1e-5, 0.99999, &res); err != nil {
			t.Fatal(err)
		}
	}

	// drafted_text token guard must fail on wrong expect_drafted_ids.
	badExpect := slices.Clone(wantDrafted)
	badExpect[0] = (badExpect[0] + 1) % vocab
	badJSON := strings.Replace(inJSON, mustJSON(t, wantDrafted), mustJSON(t, badExpect), 1)
	badInPath := filepath.Join(dir, "bad_inputs.json")
	if err := os.WriteFile(badInPath, []byte(badJSON), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := runHead([]string{"-ckpt", ckptDir, "-backbone", targetStPath, "-inputs", badInPath, "-ref-in", refInPath, "-out", filepath.Join(dir, "bad.json"), "-top-k", "4"}, &stderr); err == nil {
		t.Fatal("dflash drafted_text guard: expected error on mismatched expect_drafted_ids, got nil")
	}
}

// TestHeadDSparkSynthetic builds a tiny synthetic DSpark drafter, runs
// `refforward head`, and verifies all JSON fields (tensors, drafted_ids,
// confidence_logits, markov_topk, base_logits_pos0_first64) and companion
// safetensors (including markov_logits_pos0) against heads.LoadDSpark.
func TestHeadDSparkSynthetic(t *testing.T) {
	t.Parallel()
	rng := rand.New(rand.NewPCG(2201, 2202))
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
		maskID     = 11
	)

	dir := t.TempDir()
	ckptDir := filepath.Join(dir, "dspark-tiny")
	if err := os.MkdirAll(ckptDir, 0o755); err != nil {
		t.Fatal(err)
	}
	cfgJSON := fmt.Sprintf(`{
		"model_type": "qwen3",
		"hidden_size": %d, "intermediate_size": %d,
		"num_hidden_layers": %d, "num_attention_heads": %d,
		"num_key_value_heads": %d, "head_dim": %d, "vocab_size": %d,
		"rms_norm_eps": 1e-6, "hidden_act": "silu", "rope_theta": 1000000,
		"block_size": %d, "mask_token_id": %d, "target_layer_ids": [0, 3],
		"markov_rank": %d, "markov_head_type": "vanilla",
		"enable_confidence_head": true, "confidence_head_with_markov": true
	}`, hidden, inter, nLayers, nHeads, nKV, headDim, vocab, blockLen, maskID, markovRank)
	if err := os.WriteFile(filepath.Join(ckptDir, "config.json"), []byte(cfgJSON), 0o644); err != nil {
		t.Fatal(err)
	}

	ts := []safetensorsF32Tensor{
		{"embed_tokens.weight", []int{vocab, hidden}, randSliceF32(rng, vocab*hidden, 0, 0.3)},
		{"lm_head.weight", []int{vocab, hidden}, randSliceF32(rng, vocab*hidden, 0, 0.3)},
		{"fc.weight", []int{hidden, nTaps * hidden}, randSliceF32(rng, hidden*nTaps*hidden, 0, 0.25)},
		{"hidden_norm.weight", []int{hidden}, randSliceF32(rng, hidden, 1.0, 0.15)},
		{"norm.weight", []int{hidden}, randSliceF32(rng, hidden, 1.0, 0.15)},
		{"markov_w1.weight", []int{vocab, markovRank}, randSliceF32(rng, vocab*markovRank, 0, 0.6)},
		{"markov_w2.weight", []int{vocab, markovRank}, randSliceF32(rng, vocab*markovRank, 0, 0.6)},
		{"confidence_head.proj.weight", []int{1, hidden + markovRank}, randSliceF32(rng, hidden+markovRank, 0, 0.4)},
		{"confidence_head.proj.bias", []int{1}, randSliceF32(rng, 1, 0.1, 0.2)},
	}
	for i := range nLayers {
		pfx := fmt.Sprintf("layers.%d.", i)
		ts = append(ts,
			safetensorsF32Tensor{pfx + "input_layernorm.weight", []int{hidden}, randSliceF32(rng, hidden, 1.0, 0.15)},
			safetensorsF32Tensor{pfx + "post_attention_layernorm.weight", []int{hidden}, randSliceF32(rng, hidden, 1.0, 0.15)},
			safetensorsF32Tensor{pfx + "self_attn.q_proj.weight", []int{nHeads * headDim, hidden}, randSliceF32(rng, nHeads*headDim*hidden, 0, 0.25)},
			safetensorsF32Tensor{pfx + "self_attn.k_proj.weight", []int{nKV * headDim, hidden}, randSliceF32(rng, nKV*headDim*hidden, 0, 0.25)},
			safetensorsF32Tensor{pfx + "self_attn.v_proj.weight", []int{nKV * headDim, hidden}, randSliceF32(rng, nKV*headDim*hidden, 0, 0.25)},
			safetensorsF32Tensor{pfx + "self_attn.o_proj.weight", []int{hidden, nHeads * headDim}, randSliceF32(rng, hidden*nHeads*headDim, 0, 0.25)},
			safetensorsF32Tensor{pfx + "self_attn.q_norm.weight", []int{headDim}, randSliceF32(rng, headDim, 1.0, 0.15)},
			safetensorsF32Tensor{pfx + "self_attn.k_norm.weight", []int{headDim}, randSliceF32(rng, headDim, 1.0, 0.15)},
			safetensorsF32Tensor{pfx + "mlp.gate_proj.weight", []int{inter, hidden}, randSliceF32(rng, inter*hidden, 0, 0.25)},
			safetensorsF32Tensor{pfx + "mlp.up_proj.weight", []int{inter, hidden}, randSliceF32(rng, inter*hidden, 0, 0.25)},
			safetensorsF32Tensor{pfx + "mlp.down_proj.weight", []int{hidden, inter}, randSliceF32(rng, hidden*inter, 0, 0.25)},
		)
	}
	if err := writeSafetensorsF32(filepath.Join(ckptDir, "model.safetensors"), nil, ts); err != nil {
		t.Fatal(err)
	}

	fusedF32 := randSliceF32(rng, ctxLen*hidden, 0, 0.8)
	refInPath := filepath.Join(dir, "ref_in.safetensors")
	if err := writeSafetensorsF32(refInPath, nil, []safetensorsF32Tensor{
		{"raw/fused_context", []int{ctxLen, hidden}, fusedF32},
	}); err != nil {
		t.Fatal(err)
	}

	m, err := heads.LoadDSpark(ckptDir)
	if err != nil {
		t.Fatalf("LoadDSpark: %v", err)
	}
	defer m.Close()
	refInStore, err := safetensors.OpenFile(refInPath)
	if err != nil {
		t.Fatal(err)
	}
	defer refInStore.Close()
	fused, err := readSafetensorsMatrix2D(refInStore, "raw/fused_context")
	if err != nil {
		t.Fatal(err)
	}
	blockIDs := []int{2, maskID, maskID, maskID, maskID}
	blockIn, err := m.EmbedBlock(blockIDs)
	if err != nil {
		t.Fatal(err)
	}
	_, wantTrunk, err := m.ForwardTrunk(fused, blockIn, 0)
	if err != nil {
		t.Fatal(err)
	}
	wantBase, err := m.BaseLogits(wantTrunk)
	if err != nil {
		t.Fatal(err)
	}
	wantSampled, wantCorr, err := m.SampleBlockGreedy(wantBase, blockIDs[0])
	if err != nil {
		t.Fatal(err)
	}
	prev := make([]int, len(wantSampled))
	prev[0] = blockIDs[0]
	copy(prev[1:], wantSampled[:len(wantSampled)-1])
	wantConf, err := m.Confidence(wantTrunk, prev)
	if err != nil {
		t.Fatal(err)
	}

	inJSON := fmt.Sprintf(`{
		"meta": {"note": "synthetic dspark", "drafter": "tiny", "target": "tiny", "dtype": "float32"},
		"traces": [{
			"name": "raw",
			"prompt_ids": [1, 2, 3, 4],
			"block_size": %d,
			"target_layer_ids": [0, 3],
			"mask_token_id": %d,
			"logits_start": 0,
			"anchor_token": 2,
			"block_ids": [2, %d, %d, %d, %d],
			"drafted_text": "ok",
			"expect_drafted_ids": %s,
			"key_order": ["name","prompt_ids","block_size","target_layer_ids","mask_token_id","logits_start","anchor_token","block_ids","tensors","drafted_ids","drafted_text","confidence_logits","markov_topk","base_logits_pos0_first64"]
		}],
		"key_order": ["note","drafter","target","dtype","traces"]
	}`, blockLen, maskID, maskID, maskID, maskID, maskID, mustJSON(t, wantSampled))

	inPath := filepath.Join(dir, "inputs.json")
	outPath := filepath.Join(dir, "golden.json")
	refOutPath := filepath.Join(dir, "ref_out.safetensors")
	if err := os.WriteFile(inPath, []byte(inJSON), 0o644); err != nil {
		t.Fatal(err)
	}

	var stderr bytes.Buffer
	args := []string{
		"-ckpt", ckptDir,
		"-inputs", inPath,
		"-ref-in", refInPath,
		"-out", outPath,
		"-ref-out", refOutPath,
		"-top-k", "4",
	}
	if err := runHead(args, &stderr); err != nil {
		t.Fatalf("runHead(dspark synth): %v\n%s", err, stderr.String())
	}

	gotRaw, err := os.ReadFile(outPath)
	if err != nil {
		t.Fatal(err)
	}
	var got struct {
		Traces []struct {
			Tensors               map[string]headTensorStats `json:"tensors"`
			DraftedIDs            []int                      `json:"drafted_ids"`
			ConfidenceLogits      []float64                  `json:"confidence_logits"`
			MarkovTopK            [][][2]float64             `json:"markov_topk"`
			BaseLogitsPos0First64 []float64                  `json:"base_logits_pos0_first64"`
		} `json:"traces"`
	}
	if err := json.Unmarshal(gotRaw, &got); err != nil {
		t.Fatal(err)
	}
	tr := got.Traces[0]
	if _, has := tr.Tensors["fused_context"]; has {
		t.Fatal("passthrough fused_context must not be emitted in dspark tensors")
	}
	if _, has := tr.Tensors["block_in"]; !has {
		t.Fatal("computed block_in missing from dspark tensors")
	}
	if !slices.Equal(tr.DraftedIDs, wantSampled) {
		t.Fatalf("drafted_ids = %v, want %v", tr.DraftedIDs, wantSampled)
	}
	var res headCompareResult
	res.worstCos = 1.0
	if err := checkHeadFloatSlice("confidence", tr.ConfidenceLogits, wantConf, 1e-12, 0.999999, &res); err != nil {
		t.Fatal(err)
	}
	if err := checkHeadFloatSlice("base_pos0", tr.BaseLogitsPos0First64, wantBase[0], 1e-12, 0.999999, &res); err != nil {
		t.Fatal(err)
	}

	outSt, err := safetensors.OpenFile(refOutPath)
	if err != nil {
		t.Fatalf("open ref_out: %v", err)
	}
	defer outSt.Close()
	wantNames := []string{
		"raw/block_in", "raw/layer_out.0", "raw/layer_out.1",
		"raw/markov_logits_pos0", "raw/trunk_out",
	}
	if !slices.Equal(outSt.Names(), wantNames) {
		t.Fatalf("ref_out names = %v, want %v", outSt.Names(), wantNames)
	}
	gotPos0, err := outSt.Read("raw/markov_logits_pos0")
	if err != nil {
		t.Fatal(err)
	}
	if err := checkHeadFloatSlice("markov_logits_pos0", gotPos0.Data, wantCorr[0], 1e-5, 0.99999, &res); err != nil {
		t.Fatal(err)
	}
}

func TestHeadMetaValidationAndErrors(t *testing.T) {
	t.Parallel()
	dir := t.TempDir()
	out := filepath.Join(dir, "out.json")
	writeIn := func(name, content string) string {
		p := filepath.Join(dir, name)
		if err := os.WriteFile(p, []byte(content), 0o644); err != nil {
			t.Fatal(err)
		}
		return p
	}
	clefCkpt := filepath.Join("..", "..", "testdata", "clef-tiny")
	jevCkpt := filepath.Join("..", "..", "testdata", "jev-tiny")

	cases := []struct {
		name string
		args []string
	}{
		{"missing_flags", []string{"-ckpt", clefCkpt}},
		{"bad_kind", []string{"-ckpt", clefCkpt, "-kind", "bogus", "-inputs", writeIn("k.json", `{"meta":{},"items":[{}]}`), "-out", out}},
		{"bad_emit_for_kind", []string{"-ckpt", clefCkpt, "-inputs", writeIn("e.json", `{"meta":{},"items":[{}]}`), "-out", out, "-emit", "t=temperature"}},
		{"clef_stale_head_width", []string{"-ckpt", clefCkpt, "-inputs", writeIn("cw.json", `{"meta":{"head":{"width":999}},"items":[{}]}`), "-out", out}},
		{"jev_stale_slots", []string{"-ckpt", jevCkpt, "-inputs", writeIn("js.json", `{"meta":{"num_slots":12},"cases":[{}]}`), "-out", out}},
		{"jev_stale_weights_mode", []string{"-ckpt", jevCkpt, "-inputs", writeIn("jm.json", `{"meta":{"weights_mode":"merged"},"cases":[{}]}`), "-out", out}},
		{"unknown_top_key", []string{"-ckpt", clefCkpt, "-inputs", writeIn("u.json", `{"meta":{},"items":[{}],"extra":1}`), "-out", out}},
		{"empty_items", []string{"-ckpt", clefCkpt, "-inputs", writeIn("empty.json", `{"meta":{},"items":[]}`), "-out", out}},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			var stderr bytes.Buffer
			if err := runHead(tc.args, &stderr); err == nil {
				t.Errorf("%s: expected error, got nil", tc.name)
			}
		})
	}
}

// TestHeadDetectsOutputMismatch verifies that the golden comparison path fails
// when a computed value, passthrough value, key order, drafted id, or
// safetensors tensor differs from the golden.
func TestHeadDetectsOutputMismatch(t *testing.T) {
	t.Parallel()
	base := []byte(`{"judge":"judge-tiny","cases":[{"kind":"noul","logits":[1.0,2.0],"T":1.3,"p":[0.3,0.7]}]}`)
	computed := map[string]bool{"logits": true, "T": true, "p": true}

	if _, err := compareHeadGoldenObjects(base, base, "cases", computed, nil, nil, 1e-5, 0.99999); err != nil {
		t.Fatalf("identical goldens failed comparison: %v", err)
	}
	badVal := []byte(`{"judge":"judge-tiny","cases":[{"kind":"noul","logits":[1.0,2.001],"T":1.3,"p":[0.3,0.7]}]}`)
	if _, err := compareHeadGoldenObjects(badVal, base, "cases", computed, nil, nil, 1e-5, 0.99999); err == nil {
		t.Error("perturbed logit passed comparison; expected failure")
	}
	badPass := []byte(`{"judge":"other-judge","cases":[{"kind":"noul","logits":[1.0,2.0],"T":1.3,"p":[0.3,0.7]}]}`)
	if _, err := compareHeadGoldenObjects(badPass, base, "cases", computed, nil, nil, 1e-5, 0.99999); err == nil {
		t.Error("perturbed passthrough passed comparison; expected failure")
	}
	badOrder := []byte(`{"cases":[{"kind":"noul","logits":[1.0,2.0],"T":1.3,"p":[0.3,0.7]}],"judge":"judge-tiny"}`)
	if _, err := compareHeadGoldenObjects(badOrder, base, "cases", computed, nil, nil, 1e-5, 0.99999); err == nil {
		t.Error("reordered top-level keys passed comparison; expected failure")
	}
	badItemOrder := []byte(`{"judge":"judge-tiny","cases":[{"kind":"noul","T":1.3,"logits":[1.0,2.0],"p":[0.3,0.7]}]}`)
	if _, err := compareHeadGoldenObjects(badItemOrder, base, "cases", computed, nil, nil, 1e-5, 0.99999); err == nil {
		t.Error("reordered item keys passed comparison; expected failure")
	}

	dir := t.TempDir()
	st1 := filepath.Join(dir, "a.safetensors")
	st2 := filepath.Join(dir, "b.safetensors")
	if err := writeSafetensorsF32(st1, nil, []safetensorsF32Tensor{{"t", []int{2}, []float32{1.0, 2.0}}}); err != nil {
		t.Fatal(err)
	}
	if err := writeSafetensorsF32(st2, nil, []safetensorsF32Tensor{{"t", []int{2}, []float32{1.0, 2.01}}}); err != nil {
		t.Fatal(err)
	}
	if err := compareSafetensorsFiles(st1, st2, nil, 1e-5, 0.99999); err == nil {
		t.Error("perturbed safetensors tensor passed comparison; expected failure")
	}
}

// TestHeadReviewFixesB1ToB4 verifies:
//   - B.1: passthrough fused_context / block_in are never emitted in tensors or -ref-out;
//   - B.2: no-target dflash refuses passthrough drafted_ids / draft_logits_* / drafted_text;
//   - B.3: narrower -emit refuses stale computed fields (e.g. n_tokens, probs, logits) in inputs;
//   - B.4: -ref-out with Clef -backbone or JEV, and -adapter without -backbone, are errors.
func TestHeadReviewFixesB1ToB4(t *testing.T) {
	t.Parallel()
	dir := t.TempDir()
	clefCkpt := filepath.Join("..", "..", "testdata", "clef-tiny")
	clefBB := filepath.Join("..", "..", "testdata", "qwen3_5-tiny-normw")
	jevCkpt := filepath.Join("..", "..", "testdata", "jev-tiny")
	jevAdapter := filepath.Join(jevCkpt, "adapter")

	// B.3: Clef with narrower -emit must reject stale computed fields in inputs (probs, n_tokens).
	t.Run("B3_clef_stale_computed_field_rejected", func(t *testing.T) {
		wantRaw, err := os.ReadFile(filepath.Join(clefCkpt, "golden.json"))
		if err != nil {
			t.Fatal(err)
		}
		// Strip only logits, leaving stale probs and n_tokens in inputs.
		inBytes := deriveHeadInputsFromGoldenObject(t, wantRaw, "items", map[string]bool{"logits": true}, nil, nil)
		inPath := filepath.Join(dir, "clef_stale.json")
		if err := os.WriteFile(inPath, inBytes, 0o644); err != nil {
			t.Fatal(err)
		}
		var stderr bytes.Buffer
		err = runHead([]string{
			"-ckpt", clefCkpt, "-backbone", clefBB,
			"-inputs", inPath, "-out", filepath.Join(dir, "clef_stale_out.json"),
			"-emit", "logits=logits",
		}, &stderr)
		if err == nil {
			t.Fatal("clef narrower -emit accepted stale probs/n_tokens from inputs; want error")
		}
	})

	// B.3: Clef default -emit without n_tokens must reject passthrough n_tokens in inputs.
	t.Run("B3_clef_passthrough_n_tokens_rejected", func(t *testing.T) {
		wantRaw, err := os.ReadFile(filepath.Join(clefCkpt, "golden.json"))
		if err != nil {
			t.Fatal(err)
		}
		inBytes := deriveHeadInputsFromGoldenObject(t, wantRaw, "items", map[string]bool{"logits": true, "probs": true}, nil, nil)
		inPath := filepath.Join(dir, "clef_ntok.json")
		if err := os.WriteFile(inPath, inBytes, 0o644); err != nil {
			t.Fatal(err)
		}
		var stderr bytes.Buffer
		err = runHead([]string{
			"-ckpt", clefCkpt, "-backbone", clefBB,
			"-inputs", inPath, "-out", filepath.Join(dir, "clef_ntok_out.json"),
		}, &stderr)
		if err == nil {
			t.Fatal("clef accepted passthrough n_tokens from inputs; want error")
		}
	})

	// B.4: -ref-out with Clef -backbone must error.
	t.Run("B4_clef_ref_out_with_backbone_rejected", func(t *testing.T) {
		wantRaw, err := os.ReadFile(filepath.Join(clefCkpt, "golden.json"))
		if err != nil {
			t.Fatal(err)
		}
		inBytes := deriveHeadInputsFromGoldenObject(t, wantRaw, "items", map[string]bool{"n_tokens": true, "logits": true, "probs": true}, nil, nil)
		inPath := filepath.Join(dir, "clef_refout.json")
		if err := os.WriteFile(inPath, inBytes, 0o644); err != nil {
			t.Fatal(err)
		}
		var stderr bytes.Buffer
		err = runHead([]string{
			"-ckpt", clefCkpt, "-backbone", clefBB,
			"-inputs", inPath, "-out", filepath.Join(dir, "clef_refout_out.json"),
			"-ref-out", filepath.Join(dir, "clef_refout_dir"),
			"-emit", "n_tokens=n_tokens,logits=logits,probs=probs",
		}, &stderr)
		if err == nil {
			t.Fatal("clef with -backbone and -ref-out succeeded; want error")
		}
	})

	// B.4: -ref-out with JEV must error.
	t.Run("B4_jev_ref_out_rejected", func(t *testing.T) {
		wantRaw, err := os.ReadFile(filepath.Join("..", "..", "testdata", "jev_head_tiny_golden.json"))
		if err != nil {
			t.Fatal(err)
		}
		inBytes := deriveHeadInputsFromGoldenObject(t, wantRaw, "cases", map[string]bool{"T": true, "p": true}, nil, nil)
		inPath := filepath.Join(dir, "jev_refout.json")
		if err := os.WriteFile(inPath, inBytes, 0o644); err != nil {
			t.Fatal(err)
		}
		var stderr bytes.Buffer
		err = runHead([]string{
			"-ckpt", jevCkpt, "-inputs", inPath,
			"-out", filepath.Join(dir, "jev_refout_out.json"),
			"-ref-out", filepath.Join(dir, "jev_ref.safetensors"),
			"-emit", "T=temperature,p=probs",
		}, &stderr)
		if err == nil {
			t.Fatal("jev with -ref-out succeeded; want error")
		}
	})

	// B.4: -adapter without -backbone must error.
	t.Run("B4_adapter_without_backbone_rejected", func(t *testing.T) {
		wantRaw, err := os.ReadFile(filepath.Join("..", "..", "testdata", "jev_head_tiny_golden.json"))
		if err != nil {
			t.Fatal(err)
		}
		inBytes := deriveHeadInputsFromGoldenObject(t, wantRaw, "cases", map[string]bool{"T": true, "p": true}, nil, nil)
		inPath := filepath.Join(dir, "jev_ad.json")
		if err := os.WriteFile(inPath, inBytes, 0o644); err != nil {
			t.Fatal(err)
		}
		var stderr bytes.Buffer
		err = runHead([]string{
			"-ckpt", jevCkpt, "-adapter", jevAdapter, "-inputs", inPath,
			"-out", filepath.Join(dir, "jev_ad_out.json"),
			"-emit", "T=temperature,p=probs",
		}, &stderr)
		if err == nil {
			t.Fatal("jev with -adapter and no -backbone succeeded; want error")
		}
	})

	// B.1 & B.2: Build tiny synthetic DFlash checkpoint without target backbone.
	rng := rand.New(rand.NewPCG(3101, 3102))
	const (
		hidden   = 8
		inter    = 16
		nLayers  = 1
		nHeads   = 2
		nKV      = 1
		headDim  = 4
		vocab    = 12
		nTaps    = 2
		ctxLen   = 3
		blockLen = 4
		maskID   = 11
	)
	dfDir := filepath.Join(dir, "dflash-b12")
	if err := os.MkdirAll(dfDir, 0o755); err != nil {
		t.Fatal(err)
	}
	dfCfg := fmt.Sprintf(`{
		"model_type": "qwen3",
		"hidden_size": %d, "intermediate_size": %d,
		"num_hidden_layers": %d, "num_attention_heads": %d,
		"num_key_value_heads": %d, "head_dim": %d, "vocab_size": %d,
		"rms_norm_eps": 1e-6, "hidden_act": "silu", "rope_theta": 1000000,
		"block_size": %d, "mask_token_id": %d, "target_layer_ids": [0, 2]
	}`, hidden, inter, nLayers, nHeads, nKV, headDim, vocab, blockLen, maskID)
	if err := os.WriteFile(filepath.Join(dfDir, "config.json"), []byte(dfCfg), 0o644); err != nil {
		t.Fatal(err)
	}
	dfTs := []safetensorsF32Tensor{
		{"fc.weight", []int{hidden, nTaps * hidden}, randSliceF32(rng, hidden*nTaps*hidden, 0, 0.25)},
		{"hidden_norm.weight", []int{hidden}, randSliceF32(rng, hidden, 1.0, 0.15)},
		{"norm.weight", []int{hidden}, randSliceF32(rng, hidden, 1.0, 0.15)},
		{"layers.0.input_layernorm.weight", []int{hidden}, randSliceF32(rng, hidden, 1.0, 0.15)},
		{"layers.0.post_attention_layernorm.weight", []int{hidden}, randSliceF32(rng, hidden, 1.0, 0.15)},
		{"layers.0.self_attn.q_proj.weight", []int{nHeads * headDim, hidden}, randSliceF32(rng, nHeads*headDim*hidden, 0, 0.25)},
		{"layers.0.self_attn.k_proj.weight", []int{nKV * headDim, hidden}, randSliceF32(rng, nKV*headDim*hidden, 0, 0.25)},
		{"layers.0.self_attn.v_proj.weight", []int{nKV * headDim, hidden}, randSliceF32(rng, nKV*headDim*hidden, 0, 0.25)},
		{"layers.0.self_attn.o_proj.weight", []int{hidden, nHeads * headDim}, randSliceF32(rng, hidden*nHeads*headDim, 0, 0.25)},
		{"layers.0.self_attn.q_norm.weight", []int{headDim}, randSliceF32(rng, headDim, 1.0, 0.15)},
		{"layers.0.self_attn.k_norm.weight", []int{headDim}, randSliceF32(rng, headDim, 1.0, 0.15)},
		{"layers.0.mlp.gate_proj.weight", []int{inter, hidden}, randSliceF32(rng, inter*hidden, 0, 0.25)},
		{"layers.0.mlp.up_proj.weight", []int{inter, hidden}, randSliceF32(rng, inter*hidden, 0, 0.25)},
		{"layers.0.mlp.down_proj.weight", []int{hidden, inter}, randSliceF32(rng, hidden*inter, 0, 0.25)},
	}
	if err := writeSafetensorsF32(filepath.Join(dfDir, "model.safetensors"), nil, dfTs); err != nil {
		t.Fatal(err)
	}
	dfRefIn := filepath.Join(dir, "df_ref_in.safetensors")
	if err := writeSafetensorsF32(dfRefIn, nil, []safetensorsF32Tensor{
		{"raw/fused_context", []int{ctxLen, hidden}, randSliceF32(rng, ctxLen*hidden, 0, 0.5)},
		{"raw/block_in", []int{blockLen, hidden}, randSliceF32(rng, blockLen*hidden, 0, 0.5)},
	}); err != nil {
		t.Fatal(err)
	}

	// B.1: Passthrough fused_context and block_in must NOT be emitted in tensors or -ref-out.
	t.Run("B1_passthrough_fused_and_block_in_not_emitted", func(t *testing.T) {
		inPath := filepath.Join(dir, "df_b1.json")
		outPath := filepath.Join(dir, "df_b1_out.json")
		refOut := filepath.Join(dir, "df_b1_ref_out.safetensors")
		inJSON := `{"meta":{},"traces":[{"name":"raw","block_size":4,"target_layer_ids":[0,2],"mask_token_id":11}]}`
		if err := os.WriteFile(inPath, []byte(inJSON), 0o644); err != nil {
			t.Fatal(err)
		}
		var stderr bytes.Buffer
		if err := runHead([]string{
			"-ckpt", dfDir, "-inputs", inPath, "-ref-in", dfRefIn,
			"-out", outPath, "-ref-out", refOut, "-emit", "tensors=tensors",
		}, &stderr); err != nil {
			t.Fatalf("runHead(dflash b1): %v\n%s", err, stderr.String())
		}
		gotRaw, err := os.ReadFile(outPath)
		if err != nil {
			t.Fatal(err)
		}
		var got struct {
			Traces []struct {
				Tensors map[string]headTensorStats `json:"tensors"`
			} `json:"traces"`
		}
		if err := json.Unmarshal(gotRaw, &got); err != nil {
			t.Fatal(err)
		}
		if _, has := got.Traces[0].Tensors["fused_context"]; has {
			t.Error("passthrough fused_context was emitted in tensors")
		}
		if _, has := got.Traces[0].Tensors["block_in"]; has {
			t.Error("passthrough block_in was emitted in tensors")
		}
		st, err := safetensors.OpenFile(refOut)
		if err != nil {
			t.Fatal(err)
		}
		defer st.Close()
		if st.Has("raw/fused_context") {
			t.Error("passthrough raw/fused_context was written to -ref-out")
		}
		if st.Has("raw/block_in") {
			t.Error("passthrough raw/block_in was written to -ref-out")
		}
	})

	// B.2: No-target dflash must reject passthrough drafted_ids, draft_logits_*, and drafted_text.
	for _, tc := range []struct {
		name  string
		extra string
	}{
		{"drafted_ids", `,"drafted_ids":[1,2,3]`},
		{"draft_logits_topk", `,"draft_logits_topk":[[[1,0.5]]]`},
		{"draft_logits_pos0_first64", `,"draft_logits_pos0_first64":[0.1,0.2]`},
		{"drafted_text", `,"drafted_text":"stale"`},
	} {
		t.Run("B2_no_target_rejects_"+tc.name, func(t *testing.T) {
			inPath := filepath.Join(dir, "df_b2_"+tc.name+".json")
			inJSON := `{"meta":{},"traces":[{"name":"raw","block_size":4,"target_layer_ids":[0,2],"mask_token_id":11` + tc.extra + `}]}`
			if err := os.WriteFile(inPath, []byte(inJSON), 0o644); err != nil {
				t.Fatal(err)
			}
			var stderr bytes.Buffer
			err := runHead([]string{
				"-ckpt", dfDir, "-inputs", inPath, "-ref-in", dfRefIn,
				"-out", filepath.Join(dir, "df_b2_out_"+tc.name+".json"),
				"-emit", "tensors=tensors",
			}, &stderr)
			if err == nil {
				t.Fatalf("no-target dflash accepted passthrough %s; want error", tc.name)
			}
		})
	}
}

func mustJSON(t *testing.T, v any) string {
	t.Helper()
	b, err := json.Marshal(v)
	if err != nil {
		t.Fatal(err)
	}
	return string(b)
}

func flatten2D64(mat [][]float64) []float64 {
	var out []float64
	for _, r := range mat {
		out = append(out, r...)
	}
	return out
}
