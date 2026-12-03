package audio

import (
	"fmt"
	"math"
	"strings"
	"testing"
)

func TestParseQwen3ASRConfigValidation(t *testing.T) {
	t.Parallel()

	t.Run("defaults", func(t *testing.T) {
		cfg, err := ParseQwen3ASRConfig([]byte(`{"model_type":"qwen3_asr"}`))
		if err != nil {
			t.Fatalf("ParseQwen3ASRConfig: %v", err)
		}
		if cfg.NumMelBins != 128 || cfg.DModel != 1024 || cfg.EncoderLayers != 24 ||
			cfg.NWindow != 50 || cfg.NWindowInfer != 800 || cfg.DownsampleHiddenSize != 480 || cfg.OutputDim != 3584 {
			t.Fatalf("unexpected defaults: %+v", cfg)
		}
	})

	badCases := []struct {
		name string
		js   string
		want string
	}{
		{"wrong_model_type", `{"model_type":"whisper"}`, "unsupported model_type"},
		{"wrong_audio_type", `{"model_type":"qwen3_asr","audio_config":{"model_type":"other"}}`, "unsupported audio_config.model_type"},
		{"bad_activation", `{"model_type":"qwen3_asr","audio_config":{"activation_function":"bad"}}`, "unsupported activation_function"},
		{"odd_d_model", `{"model_type":"qwen3_asr","audio_config":{"d_model":15,"encoder_attention_heads":3}}`, "even"},
		{"indivisible_heads", `{"model_type":"qwen3_asr","audio_config":{"d_model":16,"encoder_attention_heads":3}}`, "divisible"},
		{"bad_n_window_infer", `{"model_type":"qwen3_asr","audio_config":{"n_window":50,"n_window_infer":150}}`, "multiple of 2*n_window"},
		{"small_max_pos", `{"model_type":"qwen3_asr","audio_config":{"n_window":50,"max_position_embeddings":10}}`, "max_position_embeddings"},
	}
	for _, tc := range badCases {
		t.Run(tc.name, func(t *testing.T) {
			_, err := ParseQwen3ASRConfig([]byte(tc.js))
			if err == nil || !strings.Contains(err.Error(), tc.want) {
				t.Fatalf("ParseQwen3ASRConfig(%s) err = %v, want substring %q", tc.name, err, tc.want)
			}
		})
	}
}

func TestConv2dExact(t *testing.T) {
	t.Parallel()
	// 1 input channel, 3x3 input, 1 output channel, 3x3 kernel, stride 2, padding 1 -> 2x2 output.
	in := [][][]float64{{{
		1, 2, 3,
	}, {
		4, 5, 6,
	}, {
		7, 8, 9,
	}}}
	// All-ones 3x3 kernel + bias 0.5 -> each output cell sums its 3x3 zero-padded neighborhood + 0.5.
	w := []float64{1, 1, 1, 1, 1, 1, 1, 1, 1}
	b := []float64{0.5}
	got := conv2d(in, w, b, 1, 1, 3, 3, 2, 2, 1, 1)
	// (0,0) center at (0,0): {1,2,4,5} = 12 + 0.5 = 12.5
	// (0,1) center at (0,2): {2,3,5,6} = 16 + 0.5 = 16.5
	// (1,0) center at (2,0): {4,5,7,8} = 24 + 0.5 = 24.5
	// (1,1) center at (2,2): {5,6,8,9} = 28 + 0.5 = 28.5
	want := [][]float64{{12.5, 16.5}, {24.5, 28.5}}
	for r := range want {
		for c := range want[r] {
			if math.Abs(got[0][r][c]-want[r][c]) > 1e-14 {
				t.Fatalf("conv2d[%d][%d] = %g, want %g", r, c, got[0][r][c], want[r][c])
			}
		}
	}
}

func makeSynthQwen3ASR(t *testing.T, hfLayout bool, nWindow, nWindowInfer int, act string) *Qwen3ASRAudioModel {
	t.Helper()
	const (
		melBins = 16 // postCNNLen(16) = 2
		ds      = 4
		dModel  = 8
		heads   = 2
		ffn     = 12
		outDim  = 6
	)
	chunkPost := qwen3PostCNNLen(2 * nWindow)
	var cfgJSON string
	if hfLayout {
		cfgJSON = fmt.Sprintf(`{
			"model_type": "qwen3_asr",
			"audio_config": {
				"model_type": "qwen3_asr_encoder",
				"num_mel_bins": %d,
				"encoder_layers": 1,
				"encoder_attention_heads": %d,
				"encoder_ffn_dim": %d,
				"d_model": %d,
				"activation_function": %q,
				"n_window": %d,
				"n_window_infer": %d,
				"downsample_hidden_size": %d,
				"max_position_embeddings": %d,
				"output_dim": %d
			}
		}`, melBins, heads, ffn, dModel, act, nWindow, nWindowInfer, ds, chunkPost, outDim)
	} else {
		cfgJSON = fmt.Sprintf(`{
			"model_type": "qwen3_asr",
			"thinker_config": {
				"audio_config": {
					"model_type": "qwen3_asr_encoder",
					"num_mel_bins": %d,
					"encoder_layers": 1,
					"encoder_attention_heads": %d,
					"encoder_ffn_dim": %d,
					"d_model": %d,
					"activation_function": %q,
					"n_window": %d,
					"n_window_infer": %d,
					"downsample_hidden_size": %d,
					"max_position_embeddings": %d,
					"output_dim": %d
				}
			}
		}`, melBins, heads, ffn, dModel, act, nWindow, nWindowInfer, ds, chunkPost, outDim)
	}

	fill := func(n int, seed float64) []float64 {
		out := make([]float64, n)
		for i := range n {
			out[i] = math.Sin(seed+float64(i)*0.57) * 0.35
		}
		return out
	}
	ones := func(n int) []float64 {
		out := make([]float64, n)
		for i := range n {
			out[i] = 1.0 + 0.05*float64(i)
		}
		return out
	}

	towerPfx := "thinker.audio_tower."
	p1Pfx, p2Pfx := "thinker.audio_tower.proj1.", "thinker.audio_tower.proj2."
	if hfLayout {
		towerPfx = "model.audio_tower."
		p1Pfx, p2Pfx = "model.multi_modal_projector.linear_1.", "model.multi_modal_projector.linear_2."
	}
	convOutIn := ds * qwen3PostCNNLen(melBins)
	ts := map[string]synthTensor{
		towerPfx + "conv2d1.weight":                       {[]int{ds, 1, 3, 3}, fill(ds*1*9, 1)},
		towerPfx + "conv2d1.bias":                         {[]int{ds}, fill(ds, 2)},
		towerPfx + "conv2d2.weight":                       {[]int{ds, ds, 3, 3}, fill(ds*ds*9, 3)},
		towerPfx + "conv2d2.bias":                         {[]int{ds}, fill(ds, 4)},
		towerPfx + "conv2d3.weight":                       {[]int{ds, ds, 3, 3}, fill(ds*ds*9, 5)},
		towerPfx + "conv2d3.bias":                         {[]int{ds}, fill(ds, 6)},
		towerPfx + "conv_out.weight":                      {[]int{dModel, convOutIn}, fill(dModel*convOutIn, 7)},
		towerPfx + "layers.0.self_attn_layer_norm.weight": {[]int{dModel}, ones(dModel)},
		towerPfx + "layers.0.self_attn_layer_norm.bias":   {[]int{dModel}, fill(dModel, 8)},
		towerPfx + "layers.0.self_attn.q_proj.weight":     {[]int{dModel, dModel}, fill(dModel*dModel, 9)},
		towerPfx + "layers.0.self_attn.q_proj.bias":       {[]int{dModel}, fill(dModel, 10)},
		towerPfx + "layers.0.self_attn.k_proj.weight":     {[]int{dModel, dModel}, fill(dModel*dModel, 11)},
		towerPfx + "layers.0.self_attn.k_proj.bias":       {[]int{dModel}, fill(dModel, 12)},
		towerPfx + "layers.0.self_attn.v_proj.weight":     {[]int{dModel, dModel}, fill(dModel*dModel, 13)},
		towerPfx + "layers.0.self_attn.v_proj.bias":       {[]int{dModel}, fill(dModel, 14)},
		towerPfx + "layers.0.self_attn.out_proj.weight":   {[]int{dModel, dModel}, fill(dModel*dModel, 15)},
		towerPfx + "layers.0.self_attn.out_proj.bias":     {[]int{dModel}, fill(dModel, 16)},
		towerPfx + "layers.0.final_layer_norm.weight":     {[]int{dModel}, ones(dModel)},
		towerPfx + "layers.0.final_layer_norm.bias":       {[]int{dModel}, fill(dModel, 17)},
		towerPfx + "layers.0.fc1.weight":                  {[]int{ffn, dModel}, fill(ffn*dModel, 18)},
		towerPfx + "layers.0.fc1.bias":                    {[]int{ffn}, fill(ffn, 19)},
		towerPfx + "layers.0.fc2.weight":                  {[]int{dModel, ffn}, fill(dModel*ffn, 20)},
		towerPfx + "layers.0.fc2.bias":                    {[]int{dModel}, fill(dModel, 21)},
		towerPfx + "ln_post.weight":                       {[]int{dModel}, ones(dModel)},
		towerPfx + "ln_post.bias":                         {[]int{dModel}, fill(dModel, 22)},
		p1Pfx + "weight":                                  {[]int{dModel, dModel}, fill(dModel*dModel, 23)},
		p1Pfx + "bias":                                    {[]int{dModel}, fill(dModel, 24)},
		p2Pfx + "weight":                                  {[]int{outDim, dModel}, fill(outDim*dModel, 25)},
		p2Pfx + "bias":                                    {[]int{outDim}, fill(outDim, 26)},
	}
	dir := writeSynthCheckpoint(t, cfgJSON, ts)
	m, err := LoadQwen3ASRAudio(dir)
	if err != nil {
		t.Fatalf("LoadQwen3ASRAudio: %v", err)
	}
	t.Cleanup(func() { _ = m.Close() })
	return m
}

func TestQwen3ASRSyntheticPieces(t *testing.T) {
	t.Parallel()

	// n_window=8 -> chunkLen=16 -> 3 chunks = 48 frames.
	// With n_window_infer=16 (1 chunk per attention window), modifying chunk 2
	// must NOT affect tokens in chunk 0. With n_window_infer=48 (all 3 chunks
	// in one window), modifying chunk 2 MUST affect tokens in chunk 0.
	makeFeats := func(delta float64) [][]float64 {
		f := make([][]float64, 16)
		for b := range 16 {
			row := make([]float64, 48)
			for pos := range 48 {
				row[pos] = 0.2 * math.Sin(float64(b*5+pos)*0.31)
				if pos >= 32 {
					row[pos] += delta
				}
			}
			f[b] = row
		}
		return f
	}

	mThinker := makeSynthQwen3ASR(t, false, 8, 16, "gelu")
	mHF := makeSynthQwen3ASR(t, true, 8, 16, "gelu")
	mWide := makeSynthQwen3ASR(t, false, 8, 48, "gelu")
	mSilu := makeSynthQwen3ASR(t, false, 8, 16, "silu")

	fA := makeFeats(0)
	fB := makeFeats(1.5)

	tA, oA, err := mThinker.EncodeAndProject(fA, nil)
	if err != nil {
		t.Fatalf("EncodeAndProject A: %v", err)
	}
	tHF, oHF, err := mHF.EncodeAndProject(fA, nil)
	if err != nil {
		t.Fatalf("EncodeAndProject HF layout: %v", err)
	}
	if maxAbsDiff(flatten2D(tA), flatten2D(tHF)) != 0 || maxAbsDiff(flatten2D(oA), flatten2D(oHF)) != 0 {
		t.Fatal("HF layout differs from thinker layout")
	}

	// Window isolation check (n_window_infer = 16 -> 2 tokens per chunk).
	tB, _, err := mThinker.EncodeAndProject(fB, nil)
	if err != nil {
		t.Fatalf("EncodeAndProject B: %v", err)
	}
	if maxAbsDiff(flatten2D(tA[:2]), flatten2D(tB[:2])) != 0 {
		t.Fatal("windowed attention leaked chunk 2 changes into chunk 0")
	}
	if maxAbsDiff(flatten2D(tA[4:]), flatten2D(tB[4:])) < 1e-3 {
		t.Fatal("chunk 2 outputs unaffected by chunk 2 perturbation")
	}

	// Wide window check (n_window_infer = 48 -> all chunks attend to each other).
	wA, _, err := mWide.EncodeAndProject(fA, nil)
	if err != nil {
		t.Fatalf("EncodeAndProject wide A: %v", err)
	}
	wB, _, err := mWide.EncodeAndProject(fB, nil)
	if err != nil {
		t.Fatalf("EncodeAndProject wide B: %v", err)
	}
	if maxAbsDiff(flatten2D(wA[:2]), flatten2D(wB[:2])) < 1e-4 {
		t.Fatal("wide window failed to attend from chunk 0 to chunk 2")
	}

	// Activation switch check.
	_, oSilu, err := mSilu.EncodeAndProject(fA, nil)
	if err != nil {
		t.Fatalf("EncodeAndProject silu: %v", err)
	}
	if maxAbsDiff(flatten2D(oA), flatten2D(oSilu)) < 1e-3 {
		t.Fatal("activation_function=silu produced same output as gelu")
	}

	// Non-right-padded mask must be rejected.
	badMask := make([]bool, 48)
	for i := range 20 {
		badMask[i] = true
	}
	badMask[30] = true
	if _, err := mThinker.Encode(fA, badMask); err == nil {
		t.Fatal("expected error for non-right-padded mask")
	}
}
