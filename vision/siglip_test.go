package vision

import (
	"encoding/json"
	"fmt"
	"math"
	"math/rand/v2"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

type siglipGolden struct {
	Note                 string    `json:"note"`
	NumPatches           int       `json:"num_patches"`
	PixelValuesShape     []int     `json:"pixel_values_shape"`
	PixelValues          []float64 `json:"pixel_values"`
	LastHiddenStateShape []int     `json:"last_hidden_state_shape"`
	LastHiddenState      []float64 `json:"last_hidden_state"`
}

func TestAnchorSiglipTiny(t *testing.T) {
	t.Parallel()

	raw, err := os.ReadFile(filepath.Join("..", "testdata", "siglip_vision_golden.json"))
	if err != nil {
		t.Fatalf("read siglip_vision_golden.json: %v", err)
	}
	var g siglipGolden
	if err := json.Unmarshal(raw, &g); err != nil {
		t.Fatalf("parse siglip_vision_golden.json: %v", err)
	}

	m, err := LoadSiglip(filepath.Join("..", "testdata", "siglip-tiny"))
	if err != nil {
		t.Fatalf("LoadSiglip: %v", err)
	}
	defer m.Close()

	cfg := m.Config()
	if cfg.NumPatches != g.NumPatches {
		t.Fatalf("NumPatches=%d, want %d", cfg.NumPatches, g.NumPatches)
	}
	if len(g.PixelValuesShape) != 4 || g.PixelValuesShape[0] != 1 {
		t.Fatalf("unexpected pixel_values_shape: %v", g.PixelValuesShape)
	}

	out, err := m.Forward(g.PixelValues, g.PixelValuesShape[2], g.PixelValuesShape[3])
	if err != nil {
		t.Fatalf("Forward: %v", err)
	}
	if len(out.LastHiddenState) != g.LastHiddenStateShape[1] || len(out.LastHiddenState[0]) != g.LastHiddenStateShape[2] {
		t.Fatalf("output shape [%d, %d], want [%d, %d]",
			len(out.LastHiddenState), len(out.LastHiddenState[0]),
			g.LastHiddenStateShape[1], g.LastHiddenStateShape[2])
	}
	checkAnchorBar(t, "siglip-tiny last_hidden_state", flatten2D(out.LastHiddenState), g.LastHiddenState)

	if len(out.PoolerOutput) != cfg.HiddenSize {
		t.Fatalf("expected pooler_output of length %d from siglip-tiny head.*, got %d", cfg.HiddenSize, len(out.PoolerOutput))
	}
}

func TestParseSiglipConfigAndRejections(t *testing.T) {
	t.Parallel()

	t.Run("defaults_and_wrapper", func(t *testing.T) {
		t.Parallel()
		cfg, err := ParseSiglipConfig([]byte(`{"model_type":"siglip","vision_config":{"model_type":"siglip_vision_model","image_size":[64,64],"patch_size":[8,8]}}`))
		if err != nil {
			t.Fatal(err)
		}
		if cfg.HiddenSize != 768 || cfg.NumHiddenLayers != 12 || cfg.ImageSize != 64 || cfg.PatchSize != 8 || cfg.NumPatches != 64 {
			t.Fatalf("unexpected config: %+v", cfg)
		}
		if cfg.HiddenAct != ActGELUTanh || cfg.LayerNormEps != 1e-6 {
			t.Fatalf("unexpected act/eps: %v %g", cfg.HiddenAct, cfg.LayerNormEps)
		}
	})

	rejects := []struct {
		name    string
		json    string
		wantSub string
	}{
		{"bad_model_type", `{"model_type":"clip_vision_model"}`, "siglip_vision_model"},
		{"non_square_image", `{"model_type":"siglip_vision_model","image_size":[32,64]}`, "non-square"},
		{"non_square_patch", `{"model_type":"siglip_vision_model","patch_size":[4,8]}`, "non-square"},
		{"indivisible_heads", `{"model_type":"siglip_vision_model","hidden_size":30,"num_attention_heads":4}`, "not divisible"},
		{"bad_act", `{"model_type":"siglip_vision_model","hidden_act":"relu2"}`, "relu2"},
		{"zero_eps", `{"model_type":"siglip_vision_model","layer_norm_eps":0}`, "layer_norm_eps"},
		{"image_smaller_than_patch", `{"model_type":"siglip_vision_model","image_size":8,"patch_size":16}`, "image_size"},
	}
	for _, tc := range rejects {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			_, err := ParseSiglipConfig([]byte(tc.json))
			if err == nil || !strings.Contains(err.Error(), tc.wantSub) {
				t.Fatalf("ParseSiglipConfig err=%v, want substring %q", err, tc.wantSub)
			}
		})
	}
}

// TestSyntheticSiglipPoolHeadAndOptions exercises SigLIP features not covered
// by siglip-tiny's golden: exact-erf GELU, non-default layer_norm_eps, 1-channel
// input, wrapped vision_config with "vision_model." tensor prefix, and the
// SiglipMultiheadAttentionPoolingHead (pooler_output) plus vision_use_head=false.
func TestSyntheticSiglipPoolHeadAndOptions(t *testing.T) {
	t.Parallel()
	rng := rand.New(rand.NewPCG(901, 902))

	const (
		hidden   = 8
		inter    = 12
		nHeads   = 2
		headDim  = hidden / nHeads
		channels = 1
		imgSize  = 6
		patchSz  = 3 // 2x2 = 4 patches
		nPatches = 4
		eps      = 1e-4
	)

	f64 := func(s []float32) []float64 {
		out := make([]float64, len(s))
		for i, v := range s {
			out[i] = float64(v)
		}
		return out
	}
	refLN := func(x, w, b []float64) []float64 {
		var mean float64
		for _, v := range x {
			mean += v
		}
		mean /= float64(len(x))
		var vsum float64
		for _, v := range x {
			d := v - mean
			vsum += d * d
		}
		inv := 1.0 / math.Sqrt(vsum/float64(len(x))+eps)
		y := make([]float64, len(x))
		for i, v := range x {
			y[i] = (v-mean)*inv*w[i] + b[i]
		}
		return y
	}
	matVec := func(w, b []float32, rows, cols int, x []float64) []float64 {
		out := make([]float64, rows)
		for r := range rows {
			var s float64
			for c := range cols {
				s += float64(w[r*cols+c]) * x[c]
			}
			if b != nil {
				s += float64(b[r])
			}
			out[r] = s
		}
		return out
	}
	refGELU := func(x float64) float64 {
		return 0.5 * x * (1.0 + math.Erf(x/math.Sqrt2))
	}

	patchW := randF32(rng, hidden*channels*patchSz*patchSz, 0, 0.3)
	patchB := randF32(rng, hidden, 0, 0.2)
	posW := randF32(rng, nPatches*hidden, 0, 0.25)
	ln1W, ln1B := randF32(rng, hidden, 1.0, 0.2), randF32(rng, hidden, 0, 0.1)
	qW, qB := randF32(rng, hidden*hidden, 0, 0.3), randF32(rng, hidden, 0, 0.1)
	kW, kB := randF32(rng, hidden*hidden, 0, 0.3), randF32(rng, hidden, 0, 0.1)
	vW, vB := randF32(rng, hidden*hidden, 0, 0.3), randF32(rng, hidden, 0, 0.1)
	oW, oB := randF32(rng, hidden*hidden, 0, 0.3), randF32(rng, hidden, 0, 0.1)
	ln2W, ln2B := randF32(rng, hidden, 1.0, 0.2), randF32(rng, hidden, 0, 0.1)
	fc1W, fc1B := randF32(rng, inter*hidden, 0, 0.3), randF32(rng, inter, 0, 0.1)
	fc2W, fc2B := randF32(rng, hidden*inter, 0, 0.3), randF32(rng, hidden, 0, 0.1)
	postLNW, postLNB := randF32(rng, hidden, 1.0, 0.2), randF32(rng, hidden, 0, 0.1)

	probe := randF32(rng, hidden, 0, 0.3)
	inProjW, inProjB := randF32(rng, 3*hidden*hidden, 0, 0.3), randF32(rng, 3*hidden, 0, 0.1)
	hOutW, hOutB := randF32(rng, hidden*hidden, 0, 0.3), randF32(rng, hidden, 0, 0.1)
	hLNW, hLNB := randF32(rng, hidden, 1.0, 0.2), randF32(rng, hidden, 0, 0.1)
	hFC1W, hFC1B := randF32(rng, inter*hidden, 0, 0.3), randF32(rng, inter, 0, 0.1)
	hFC2W, hFC2B := randF32(rng, hidden*inter, 0, 0.3), randF32(rng, hidden, 0, 0.1)

	pfx := "vision_model."
	baseTensors := []synthTensor{
		{pfx + "embeddings.patch_embedding.weight", []int{hidden, channels, patchSz, patchSz}, patchW},
		{pfx + "embeddings.patch_embedding.bias", []int{hidden}, patchB},
		{pfx + "embeddings.position_embedding.weight", []int{nPatches, hidden}, posW},
		{pfx + "encoder.layers.0.layer_norm1.weight", []int{hidden}, ln1W},
		{pfx + "encoder.layers.0.layer_norm1.bias", []int{hidden}, ln1B},
		{pfx + "encoder.layers.0.self_attn.q_proj.weight", []int{hidden, hidden}, qW},
		{pfx + "encoder.layers.0.self_attn.q_proj.bias", []int{hidden}, qB},
		{pfx + "encoder.layers.0.self_attn.k_proj.weight", []int{hidden, hidden}, kW},
		{pfx + "encoder.layers.0.self_attn.k_proj.bias", []int{hidden}, kB},
		{pfx + "encoder.layers.0.self_attn.v_proj.weight", []int{hidden, hidden}, vW},
		{pfx + "encoder.layers.0.self_attn.v_proj.bias", []int{hidden}, vB},
		{pfx + "encoder.layers.0.self_attn.out_proj.weight", []int{hidden, hidden}, oW},
		{pfx + "encoder.layers.0.self_attn.out_proj.bias", []int{hidden}, oB},
		{pfx + "encoder.layers.0.layer_norm2.weight", []int{hidden}, ln2W},
		{pfx + "encoder.layers.0.layer_norm2.bias", []int{hidden}, ln2B},
		{pfx + "encoder.layers.0.mlp.fc1.weight", []int{inter, hidden}, fc1W},
		{pfx + "encoder.layers.0.mlp.fc1.bias", []int{inter}, fc1B},
		{pfx + "encoder.layers.0.mlp.fc2.weight", []int{hidden, inter}, fc2W},
		{pfx + "encoder.layers.0.mlp.fc2.bias", []int{hidden}, fc2B},
		{pfx + "post_layernorm.weight", []int{hidden}, postLNW},
		{pfx + "post_layernorm.bias", []int{hidden}, postLNB},
	}
	headTensors := []synthTensor{
		{pfx + "head.probe", []int{1, 1, hidden}, probe},
		{pfx + "head.attention.in_proj_weight", []int{3 * hidden, hidden}, inProjW},
		{pfx + "head.attention.in_proj_bias", []int{3 * hidden}, inProjB},
		{pfx + "head.attention.out_proj.weight", []int{hidden, hidden}, hOutW},
		{pfx + "head.attention.out_proj.bias", []int{hidden}, hOutB},
		{pfx + "head.layernorm.weight", []int{hidden}, hLNW},
		{pfx + "head.layernorm.bias", []int{hidden}, hLNB},
		{pfx + "head.mlp.fc1.weight", []int{inter, hidden}, hFC1W},
		{pfx + "head.mlp.fc1.bias", []int{inter}, hFC1B},
		{pfx + "head.mlp.fc2.weight", []int{hidden, inter}, hFC2W},
		{pfx + "head.mlp.fc2.bias", []int{hidden}, hFC2B},
	}

	cfgWithHead := fmt.Sprintf(`{"model_type":"siglip","vision_config":{
		"model_type":"siglip_vision_model","hidden_size":%d,"intermediate_size":%d,
		"num_hidden_layers":1,"num_attention_heads":%d,"num_channels":%d,
		"image_size":%d,"patch_size":%d,"hidden_act":"gelu","layer_norm_eps":%g,
		"vision_use_head":true}}`, hidden, inter, nHeads, channels, imgSize, patchSz, eps)

	dir := t.TempDir()
	writeSynthCheckpoint(t, dir, cfgWithHead, append(baseTensors, headTensors...))
	m, err := LoadSiglip(dir)
	if err != nil {
		t.Fatalf("LoadSiglip: %v", err)
	}
	defer m.Close()

	pixels := f64(randF32(rng, channels*imgSize*imgSize, 0, 1.0))
	out, err := m.Forward(pixels, imgSize, imgSize)
	if err != nil {
		t.Fatalf("Forward: %v", err)
	}

	// Independent reference calculation directly from HF modeling_siglip.py.
	x := make([][]float64, nPatches)
	for py := range 2 {
		for px := range 2 {
			p := py*2 + px
			row := make([]float64, hidden)
			for oc := range hidden {
				s := float64(patchB[oc])
				for ky := range patchSz {
					for kx := range patchSz {
						s += pixels[(py*patchSz+ky)*imgSize+(px*patchSz+kx)] * float64(patchW[oc*patchSz*patchSz+ky*patchSz+kx])
					}
				}
				row[oc] = s + float64(posW[p*hidden+oc])
			}
			x[p] = row
		}
	}
	// Encoder layer 0.
	qs, ks, vs := make([][]float64, nPatches), make([][]float64, nPatches), make([][]float64, nPatches)
	for p := range nPatches {
		h1 := refLN(x[p], f64(ln1W), f64(ln1B))
		qs[p] = matVec(qW, qB, hidden, hidden, h1)
		ks[p] = matVec(kW, kB, hidden, hidden, h1)
		vs[p] = matVec(vW, vB, hidden, hidden, h1)
	}
	scale := 1.0 / math.Sqrt(float64(headDim))
	for p := range nPatches {
		cat := make([]float64, hidden)
		for hd := range nHeads {
			scores := make([]float64, nPatches)
			mx := math.Inf(-1)
			for k := range nPatches {
				var s float64
				for d := range headDim {
					s += qs[p][hd*headDim+d] * ks[k][hd*headDim+d]
				}
				scores[k] = s * scale
				mx = max(mx, scores[k])
			}
			var sum float64
			for k := range nPatches {
				scores[k] = math.Exp(scores[k] - mx)
				sum += scores[k]
			}
			for k := range nPatches {
				wt := scores[k] / sum
				for d := range headDim {
					cat[hd*headDim+d] += wt * vs[k][hd*headDim+d]
				}
			}
		}
		ao := matVec(oW, oB, hidden, hidden, cat)
		for d := range hidden {
			x[p][d] += ao[d]
		}
	}
	for p := range nPatches {
		h2 := refLN(x[p], f64(ln2W), f64(ln2B))
		m1 := matVec(fc1W, fc1B, inter, hidden, h2)
		for i := range inter {
			m1[i] = refGELU(m1[i])
		}
		m2 := matVec(fc2W, fc2B, hidden, inter, m1)
		for d := range hidden {
			x[p][d] += m2[d]
		}
		x[p] = refLN(x[p], f64(postLNW), f64(postLNB))
	}
	if d := maxAbsDiff(flatten2D(out.LastHiddenState), flatten2D(x)); d > 1e-12 {
		t.Fatalf("last_hidden_state max_abs_diff=%.3e > 1e-12", d)
	}

	// Reference SiglipMultiheadAttentionPoolingHead.
	hq := matVec(inProjW[:hidden*hidden], inProjB[:hidden], hidden, hidden, f64(probe))
	hks, hvs := make([][]float64, nPatches), make([][]float64, nPatches)
	for p := range nPatches {
		hks[p] = matVec(inProjW[hidden*hidden:2*hidden*hidden], inProjB[hidden:2*hidden], hidden, hidden, x[p])
		hvs[p] = matVec(inProjW[2*hidden*hidden:], inProjB[2*hidden:], hidden, hidden, x[p])
	}
	hcat := make([]float64, hidden)
	for hd := range nHeads {
		scores := make([]float64, nPatches)
		mx := math.Inf(-1)
		for k := range nPatches {
			var s float64
			for d := range headDim {
				s += hq[hd*headDim+d] * hks[k][hd*headDim+d]
			}
			scores[k] = s * scale
			mx = max(mx, scores[k])
		}
		var sum float64
		for k := range nPatches {
			scores[k] = math.Exp(scores[k] - mx)
			sum += scores[k]
		}
		for k := range nPatches {
			wt := scores[k] / sum
			for d := range headDim {
				hcat[hd*headDim+d] += wt * hvs[k][hd*headDim+d]
			}
		}
	}
	hAttn := matVec(hOutW, hOutB, hidden, hidden, hcat)
	hMid := matVec(hFC1W, hFC1B, inter, hidden, refLN(hAttn, f64(hLNW), f64(hLNB)))
	for i := range inter {
		hMid[i] = refGELU(hMid[i])
	}
	hMLP := matVec(hFC2W, hFC2B, hidden, inter, hMid)
	wantPool := make([]float64, hidden)
	for d := range hidden {
		wantPool[d] = hAttn[d] + hMLP[d]
	}
	if d := maxAbsDiff(out.PoolerOutput, wantPool); d > 1e-12 {
		t.Fatalf("pooler_output max_abs_diff=%.3e > 1e-12", d)
	}

	// Also verify vision_use_head=false loads cleanly without head.* tensors.
	dirNoHead := t.TempDir()
	cfgNoHead := strings.ReplaceAll(cfgWithHead, `"vision_use_head":true`, `"vision_use_head":false`)
	writeSynthCheckpoint(t, dirNoHead, cfgNoHead, baseTensors)
	m2, err := LoadSiglip(dirNoHead)
	if err != nil {
		t.Fatalf("LoadSiglip(no head): %v", err)
	}
	defer m2.Close()
	out2, err := m2.Forward(pixels, imgSize, imgSize)
	if err != nil {
		t.Fatalf("Forward(no head): %v", err)
	}
	if out2.PoolerOutput != nil {
		t.Fatalf("expected nil pooler_output when vision_use_head=false")
	}
	if d := maxAbsDiff(flatten2D(out2.LastHiddenState), flatten2D(x)); d > 1e-12 {
		t.Fatalf("no-head last_hidden_state diff=%.3e > 1e-12", d)
	}
}
