package audio

import (
	"fmt"
	"math"
	"path/filepath"
	"strings"
	"testing"
)

func TestParseVoxtralConfigValidation(t *testing.T) {
	t.Parallel()

	t.Run("defaults", func(t *testing.T) {
		cfg, err := ParseVoxtralConfig([]byte(`{"model_type":"voxtral"}`))
		if err != nil {
			t.Fatalf("ParseVoxtralConfig: %v", err)
		}
		if cfg.NumMelBins != 128 || cfg.AudioHiddenSize != 1280 || cfg.AudioInterSize != 5120 ||
			cfg.AudioLayers != 32 || cfg.AudioHeads != 20 || cfg.MaxSourcePositions != 1500 ||
			cfg.AudioActivation != "gelu" || cfg.ProjectorAct != "gelu" || cfg.TextHiddenSize != 3072 {
			t.Fatalf("unexpected defaults: %+v", cfg)
		}
	})

	badCases := []struct {
		name string
		js   string
		want string
	}{
		{"wrong_model_type", `{"model_type":"whisper"}`, "unsupported model_type"},
		{"wrong_audio_type", `{"model_type":"voxtral","audio_config":{"model_type":"other"}}`, "unsupported audio_config.model_type"},
		{"bad_audio_act", `{"model_type":"voxtral","audio_config":{"activation_function":"swish"}}`, "unsupported activation_function"},
		{"bad_proj_act", `{"model_type":"voxtral","projector_hidden_act":"swish"}`, "projector_hidden_act"},
		{"gqa_not_supported", `{"model_type":"voxtral","audio_config":{"hidden_size":32,"num_attention_heads":4,"num_key_value_heads":2}}`, "GQA"},
		{"head_dim_mismatch", `{"model_type":"voxtral","audio_config":{"hidden_size":32,"num_attention_heads":4,"head_dim":16}}`, "head_dim"},
		{"indivisible_reshape", `{"model_type":"voxtral","audio_config":{"hidden_size":32,"intermediate_size":96,"num_attention_heads":2,"max_source_positions":5}}`, "divisible"},
	}
	for _, tc := range badCases {
		t.Run(tc.name, func(t *testing.T) {
			_, err := ParseVoxtralConfig([]byte(tc.js))
			if err == nil || !strings.Contains(err.Error(), tc.want) {
				t.Fatalf("ParseVoxtralConfig(%s) err = %v, want substring %q", tc.name, err, tc.want)
			}
		})
	}
}

// TestVoxtralTinyLoadAndShapes exercises LoadVoxtralAudio and AudioFeatures on
// the committed voxtral-tiny checkpoint weights. (voxtral-tiny/golden.zip
// stores raw pcm16 audio rather than log-mel features, so it cannot be
// anchored directly without mel extraction; see docs/anchors.md.)
func TestVoxtralTinyLoadAndShapes(t *testing.T) {
	t.Parallel()
	dir := filepath.Join("..", "testdata", "voxtral-tiny")
	m, err := LoadVoxtralAudio(dir)
	if err != nil {
		t.Fatalf("LoadVoxtralAudio: %v", err)
	}
	defer m.Close()

	cfg := m.Config()
	if cfg.NumMelBins != 128 || cfg.AudioHiddenSize != 32 || cfg.AudioInterSize != 128 || cfg.TextHiddenSize != 48 {
		t.Fatalf("unexpected voxtral-tiny config: %+v", cfg)
	}

	win := make([][]float64, cfg.NumMelBins)
	for b := range cfg.NumMelBins {
		row := make([]float64, cfg.MaxSourcePositions*2)
		for pos := range row {
			row[pos] = 0.01 * math.Sin(float64(b*7+pos)*0.03)
		}
		win[b] = row
	}
	out, err := m.AudioFeatures([][][]float64{win})
	if err != nil {
		t.Fatalf("AudioFeatures: %v", err)
	}
	if len(out) != 375 || len(out[0]) != cfg.TextHiddenSize {
		t.Fatalf("AudioFeatures shape = [%d][%d], want [375][%d]", len(out), len(out[0]), cfg.TextHiddenSize)
	}
}

func makeSynthVoxtral(t *testing.T, prefix, audioAct, projAct string) *VoxtralAudioModel {
	t.Helper()
	const (
		melBins = 4
		aHid    = 4
		aInter  = 8 // 2x aHid -> stacks 2 encoder frames per projected token
		aHeads  = 2
		maxSrc  = 4 // 4 frames -> 2 projected tokens per window
		tHid    = 6
	)
	cfgJSON := fmt.Sprintf(`{
		"model_type": "voxtral",
		"projector_hidden_act": %q,
		"audio_config": {
			"model_type": "voxtral_encoder",
			"num_mel_bins": %d,
			"hidden_size": %d,
			"intermediate_size": %d,
			"num_hidden_layers": 1,
			"num_attention_heads": %d,
			"max_source_positions": %d,
			"activation_function": %q
		},
		"text_config": {
			"hidden_size": %d
		}
	}`, projAct, melBins, aHid, aInter, aHeads, maxSrc, audioAct, tHid)

	fill := func(n int, seed float64) []float64 {
		out := make([]float64, n)
		for i := range n {
			out[i] = math.Sin(seed+float64(i)*0.61) * 0.3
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

	ts := map[string]synthTensor{
		prefix + "audio_tower.conv1.weight":                         {[]int{aHid, melBins, 3}, fill(aHid*melBins*3, 1)},
		prefix + "audio_tower.conv1.bias":                           {[]int{aHid}, fill(aHid, 2)},
		prefix + "audio_tower.conv2.weight":                         {[]int{aHid, aHid, 3}, fill(aHid*aHid*3, 3)},
		prefix + "audio_tower.conv2.bias":                           {[]int{aHid}, fill(aHid, 4)},
		prefix + "audio_tower.embed_positions.weight":               {[]int{maxSrc, aHid}, fill(maxSrc*aHid, 5)},
		prefix + "audio_tower.layers.0.self_attn_layer_norm.weight": {[]int{aHid}, ones(aHid)},
		prefix + "audio_tower.layers.0.self_attn_layer_norm.bias":   {[]int{aHid}, fill(aHid, 6)},
		prefix + "audio_tower.layers.0.self_attn.q_proj.weight":     {[]int{aHid, aHid}, fill(aHid*aHid, 7)},
		prefix + "audio_tower.layers.0.self_attn.q_proj.bias":       {[]int{aHid}, fill(aHid, 8)},
		prefix + "audio_tower.layers.0.self_attn.k_proj.weight":     {[]int{aHid, aHid}, fill(aHid*aHid, 9)},
		prefix + "audio_tower.layers.0.self_attn.v_proj.weight":     {[]int{aHid, aHid}, fill(aHid*aHid, 10)},
		prefix + "audio_tower.layers.0.self_attn.v_proj.bias":       {[]int{aHid}, fill(aHid, 11)},
		prefix + "audio_tower.layers.0.self_attn.out_proj.weight":   {[]int{aHid, aHid}, fill(aHid*aHid, 12)},
		prefix + "audio_tower.layers.0.self_attn.out_proj.bias":     {[]int{aHid}, fill(aHid, 13)},
		prefix + "audio_tower.layers.0.final_layer_norm.weight":     {[]int{aHid}, ones(aHid)},
		prefix + "audio_tower.layers.0.final_layer_norm.bias":       {[]int{aHid}, fill(aHid, 14)},
		prefix + "audio_tower.layers.0.fc1.weight":                  {[]int{aInter, aHid}, fill(aInter*aHid, 15)},
		prefix + "audio_tower.layers.0.fc1.bias":                    {[]int{aInter}, fill(aInter, 16)},
		prefix + "audio_tower.layers.0.fc2.weight":                  {[]int{aHid, aInter}, fill(aHid*aInter, 17)},
		prefix + "audio_tower.layers.0.fc2.bias":                    {[]int{aHid}, fill(aHid, 18)},
		prefix + "audio_tower.layer_norm.weight":                    {[]int{aHid}, ones(aHid)},
		prefix + "audio_tower.layer_norm.bias":                      {[]int{aHid}, fill(aHid, 19)},
		prefix + "multi_modal_projector.linear_1.weight":            {[]int{tHid, aInter}, fill(tHid*aInter, 20)},
		prefix + "multi_modal_projector.linear_2.weight":            {[]int{tHid, tHid}, fill(tHid*tHid, 21)},
	}
	dir := writeSynthCheckpoint(t, cfgJSON, ts)
	m, err := LoadVoxtralAudio(dir)
	if err != nil {
		t.Fatalf("LoadVoxtralAudio: %v", err)
	}
	t.Cleanup(func() { _ = m.Close() })
	return m
}

func TestVoxtralSyntheticPieces(t *testing.T) {
	t.Parallel()
	win1 := [][]float64{
		{0.1, -0.2, 0.3, 0.4, -0.5, 0.6, 0.2, -0.1},
		{-0.3, 0.2, -0.1, 0.5, 0.1, -0.4, 0.3, 0.2},
		{0.2, 0.4, -0.3, -0.2, 0.6, 0.1, -0.2, 0.5},
		{-0.5, 0.1, 0.2, -0.3, 0.4, 0.2, -0.1, 0.3},
	}
	win2 := [][]float64{
		{-0.2, 0.5, -0.1, 0.2, 0.3, -0.4, 0.1, 0.2},
		{0.4, -0.3, 0.2, -0.5, 0.2, 0.1, -0.3, 0.4},
		{-0.1, 0.2, 0.5, -0.1, -0.3, 0.4, 0.2, -0.2},
		{0.3, -0.4, 0.1, 0.3, -0.2, 0.5, -0.4, 0.1},
	}

	mBare := makeSynthVoxtral(t, "", "gelu", "gelu")
	mPrefixed := makeSynthVoxtral(t, "model.", "gelu", "gelu")

	// Multi-window concatenation: AudioFeatures([win1, win2]) must equal
	// AudioFeatures([win1]) concatenated with AudioFeatures([win2]).
	out1, err := mBare.AudioFeatures([][][]float64{win1})
	if err != nil {
		t.Fatalf("AudioFeatures(win1): %v", err)
	}
	out2, err := mBare.AudioFeatures([][][]float64{win2})
	if err != nil {
		t.Fatalf("AudioFeatures(win2): %v", err)
	}
	outBoth, err := mBare.AudioFeatures([][][]float64{win1, win2})
	if err != nil {
		t.Fatalf("AudioFeatures(both): %v", err)
	}
	if len(outBoth) != len(out1)+len(out2) {
		t.Fatalf("len(outBoth) = %d, want %d", len(outBoth), len(out1)+len(out2))
	}
	if maxAbsDiff(flatten2D(outBoth[:len(out1)]), flatten2D(out1)) != 0 ||
		maxAbsDiff(flatten2D(outBoth[len(out1):]), flatten2D(out2)) != 0 {
		t.Fatal("multi-window output does not match concatenation of per-window outputs")
	}

	// model.-prefixed layout must match bare layout bit-for-bit.
	outPfx, err := mPrefixed.AudioFeatures([][][]float64{win1, win2})
	if err != nil {
		t.Fatalf("AudioFeatures(prefixed): %v", err)
	}
	if maxAbsDiff(flatten2D(outBoth), flatten2D(outPfx)) != 0 {
		t.Fatal("model.-prefixed voxtral differs from bare layout")
	}

	// Projector activation switch must affect output.
	mSilu := makeSynthVoxtral(t, "", "gelu", "silu")
	outSilu, err := mSilu.AudioFeatures([][][]float64{win1})
	if err != nil {
		t.Fatalf("AudioFeatures(silu): %v", err)
	}
	if maxAbsDiff(flatten2D(out1), flatten2D(outSilu)) < 1e-4 {
		t.Fatal("projector_hidden_act=silu produced same output as gelu")
	}
}
