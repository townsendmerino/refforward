package audio

import (
	"fmt"
	"math"
	"strings"
	"testing"
)

func TestParseGemma4AudioConfigValidation(t *testing.T) {
	t.Parallel()

	t.Run("standalone_defaults", func(t *testing.T) {
		cfg, err := ParseGemma4AudioConfig([]byte(`{"model_type":"gemma4_audio"}`))
		if err != nil {
			t.Fatalf("ParseGemma4AudioConfig: %v", err)
		}
		if cfg.HiddenSize != 1024 || cfg.NumHiddenLayers != 12 || cfg.NumAttentionHeads != 8 ||
			cfg.HiddenAct != "silu" || cfg.SubsamplingConvChannels != [2]int{128, 32} ||
			cfg.ConvKernelSize != 5 || cfg.ResidualWeight != 0.5 ||
			cfg.AttentionChunkSize != 12 || cfg.AttentionContextLeft != 13 || cfg.AttentionContextRight != 0 ||
			cfg.AttentionLogitCap != 50.0 || cfg.AttentionInvalidLogitsValue != -1.0e9 ||
			!cfg.UseClippedLinears || cfg.RMSNormEps != 1e-6 || cfg.GradientClipping != 1e10 ||
			cfg.OutputProjDims != 1536 || cfg.TextHiddenSize != 0 {
			t.Fatalf("unexpected defaults: %+v", cfg)
		}
	})

	t.Run("composite_gemma4", func(t *testing.T) {
		cfg, err := ParseGemma4AudioConfig([]byte(`{
			"model_type": "gemma4",
			"audio_config": {"hidden_size": 32, "num_hidden_layers": 1, "num_attention_heads": 4, "output_proj_dims": 24},
			"text_config": {"hidden_size": 48}
		}`))
		if err != nil {
			t.Fatalf("ParseGemma4AudioConfig composite: %v", err)
		}
		if cfg.HiddenSize != 32 || cfg.OutputProjDims != 24 || cfg.TextHiddenSize != 48 {
			t.Fatalf("unexpected composite config: %+v", cfg)
		}
	})

	badCases := []struct {
		name string
		js   string
		want string
	}{
		{"wrong_model_type", `{"model_type":"whisper"}`, "unsupported model_type"},
		{"missing_audio_config", `{"model_type":"gemma4"}`, "missing audio_config"},
		{"wrong_audio_model_type", `{"model_type":"gemma4","audio_config":{"model_type":"other"}}`, "unsupported audio_config.model_type"},
		{"bad_hidden_act", `{"model_type":"gemma4_audio","hidden_act":"bogus"}`, "unsupported activation_function"},
		{"odd_hidden_size", `{"model_type":"gemma4_audio","hidden_size":15,"num_attention_heads":3}`, "even"},
		{"indivisible_heads", `{"model_type":"gemma4_audio","hidden_size":16,"num_attention_heads":3}`, "divisible"},
		{"bad_sub_channels_len", `{"model_type":"gemma4_audio","subsampling_conv_channels":[128]}`, "length 2"},
		{"small_sub_ch0", `{"model_type":"gemma4_audio","subsampling_conv_channels":[2,8]}`, "ch0 >= 4"},
		{"zero_conv_kernel", `{"model_type":"gemma4_audio","conv_kernel_size":0}`, "conv_kernel_size"},
		{"zero_chunk_size", `{"model_type":"gemma4_audio","attention_chunk_size":0}`, "attention_chunk_size"},
		{"zero_context_left", `{"model_type":"gemma4_audio","attention_context_left":0}`, "attention_context_left"},
		{"neg_context_right", `{"model_type":"gemma4_audio","attention_context_right":-1}`, "attention_context_right"},
		{"zero_logit_cap", `{"model_type":"gemma4_audio","attention_logit_cap":0}`, "attention_logit_cap"},
		{"zero_rms_eps", `{"model_type":"gemma4_audio","rms_norm_eps":0}`, "rms_norm_eps"},
		{"zero_grad_clip", `{"model_type":"gemma4_audio","gradient_clipping":0}`, "gradient_clipping"},
		{"zero_output_proj", `{"model_type":"gemma4_audio","output_proj_dims":0}`, "output_proj_dims"},
		{"zero_text_hidden", `{"model_type":"gemma4","audio_config":{},"text_config":{"hidden_size":0}}`, "text_config.hidden_size"},
	}
	for _, tc := range badCases {
		t.Run(tc.name, func(t *testing.T) {
			_, err := ParseGemma4AudioConfig([]byte(tc.js))
			if err == nil || !strings.Contains(err.Error(), tc.want) {
				t.Fatalf("ParseGemma4AudioConfig(%s) err = %v, want substring %q", tc.name, err, tc.want)
			}
		})
	}
}

type synthGemma4Opts struct {
	prefix        string // "", "audio_tower.", or "model.audio_tower."
	withEmbed     bool
	useClipped    bool
	clipBound     float64 // finite bound when useClipped is true (0 => +/-Inf)
	convKernel    int
	chunkSize     int
	contextLeft   int
	contextRight  int
	residualW     float64
	logitCap      float64
	hiddenAct     string
	gradClip      float64
	rmsNormEps    float64
	perDimLarge   bool
	invalidLogits float64
}

func defaultSynthGemma4Opts() synthGemma4Opts {
	return synthGemma4Opts{
		prefix:        "audio_tower.",
		withEmbed:     true,
		useClipped:    false,
		convKernel:    3,
		chunkSize:     4,
		contextLeft:   4,
		contextRight:  0,
		residualW:     0.5,
		logitCap:      50.0,
		hiddenAct:     "silu",
		gradClip:      1e10,
		rmsNormEps:    1e-6,
		invalidLogits: -1e9,
	}
}

func makeSynthGemma4Audio(t *testing.T, opt synthGemma4Opts) *Gemma4AudioModel {
	t.Helper()
	const (
		c0         = 16 // melBins = 16 -> freqOut = 4 -> projIn = 4*4 = 16
		c1         = 4
		hidden     = 8
		heads      = 2
		outDims    = 6
		textHidden = 5
	)
	audioCfg := fmt.Sprintf(`{
		"model_type": "gemma4_audio",
		"hidden_size": %d,
		"num_hidden_layers": 1,
		"num_attention_heads": %d,
		"hidden_act": %q,
		"subsampling_conv_channels": [%d, %d],
		"conv_kernel_size": %d,
		"residual_weight": %g,
		"attention_chunk_size": %d,
		"attention_context_left": %d,
		"attention_context_right": %d,
		"attention_logit_cap": %g,
		"attention_invalid_logits_value": %g,
		"use_clipped_linears": %v,
		"rms_norm_eps": %g,
		"gradient_clipping": %g,
		"output_proj_dims": %d
	}`, hidden, heads, opt.hiddenAct, c0, c1, opt.convKernel, opt.residualW,
		opt.chunkSize, opt.contextLeft, opt.contextRight, opt.logitCap, opt.invalidLogits,
		opt.useClipped, opt.rmsNormEps, opt.gradClip, outDims)

	var cfgJSON string
	switch opt.prefix {
	case "":
		cfgJSON = audioCfg
	case "model.audio_tower.":
		cfgJSON = fmt.Sprintf(`{"model_type":"gemma4","audio_config":%s,"text_config":{"hidden_size":%d}}`, audioCfg, textHidden)
	default:
		cfgJSON = fmt.Sprintf(`{"model_type":"embedding_gemma2","audio_config":%s,"text_config":{"hidden_size":%d}}`, audioCfg, textHidden)
	}

	fill := func(n int, seed float64) []float64 {
		out := make([]float64, n)
		for i := range n {
			out[i] = math.Sin(seed+float64(i)*0.73) * 0.4
		}
		return out
	}
	normW := func(n int, seed float64) []float64 {
		out := make([]float64, n)
		for i := range n {
			out[i] = 0.7 + 0.3*math.Cos(seed+float64(i)*0.5)
		}
		return out
	}

	ts := map[string]synthTensor{}
	addClip := func(pfx string, outDim, inDim int, seed float64) {
		ts[pfx+"linear.weight"] = synthTensor{[]int{outDim, inDim}, fill(outDim*inDim, seed)}
		if opt.useClipped {
			lo, hi := math.Inf(-1), math.Inf(1)
			if opt.clipBound > 0 {
				lo, hi = -opt.clipBound, opt.clipBound
			}
			ts[pfx+"input_min"] = synthTensor{[]int{}, []float64{lo}}
			ts[pfx+"input_max"] = synthTensor{[]int{}, []float64{hi}}
			ts[pfx+"output_min"] = synthTensor{[]int{}, []float64{lo}}
			ts[pfx+"output_max"] = synthTensor{[]int{}, []float64{hi}}
		}
	}

	p := opt.prefix
	projIn := (c0 / 4) * c1
	ts[p+"subsample_conv_projection.layer0.conv.weight"] = synthTensor{[]int{c0, 1, 3, 3}, fill(c0*9, 1)}
	ts[p+"subsample_conv_projection.layer0.norm.weight"] = synthTensor{[]int{c0}, normW(c0, 2)}
	ts[p+"subsample_conv_projection.layer1.conv.weight"] = synthTensor{[]int{c1, c0, 3, 3}, fill(c1*c0*9, 3)}
	ts[p+"subsample_conv_projection.layer1.norm.weight"] = synthTensor{[]int{c1}, normW(c1, 4)}
	ts[p+"subsample_conv_projection.input_proj_linear.weight"] = synthTensor{[]int{hidden, projIn}, fill(hidden*projIn, 5)}

	lp := p + "layers.0."
	ts[lp+"feed_forward1.pre_layer_norm.weight"] = synthTensor{[]int{hidden}, normW(hidden, 6)}
	addClip(lp+"feed_forward1.ffw_layer_1.", hidden*4, hidden, 7)
	addClip(lp+"feed_forward1.ffw_layer_2.", hidden, hidden*4, 8)
	ts[lp+"feed_forward1.post_layer_norm.weight"] = synthTensor{[]int{hidden}, normW(hidden, 9)}

	ts[lp+"norm_pre_attn.weight"] = synthTensor{[]int{hidden}, normW(hidden, 10)}
	addClip(lp+"self_attn.q_proj.", hidden, hidden, 11)
	addClip(lp+"self_attn.k_proj.", hidden, hidden, 12)
	addClip(lp+"self_attn.v_proj.", hidden, hidden, 13)
	addClip(lp+"self_attn.post.", hidden, hidden, 14)
	ts[lp+"self_attn.relative_k_proj.weight"] = synthTensor{[]int{hidden, hidden}, fill(hidden*hidden, 15)}
	pds := fill(hidden/heads, 16)
	if opt.perDimLarge {
		for i := range pds {
			pds[i] = 25.0 + float64(i)
		}
	}
	ts[lp+"self_attn.per_dim_scale"] = synthTensor{[]int{hidden / heads}, pds}
	ts[lp+"norm_post_attn.weight"] = synthTensor{[]int{hidden}, normW(hidden, 17)}

	ts[lp+"lconv1d.pre_layer_norm.weight"] = synthTensor{[]int{hidden}, normW(hidden, 18)}
	addClip(lp+"lconv1d.linear_start.", hidden*2, hidden, 19)
	ts[lp+"lconv1d.depthwise_conv1d.weight"] = synthTensor{[]int{hidden, 1, opt.convKernel}, fill(hidden*opt.convKernel, 20)}
	ts[lp+"lconv1d.conv_norm.weight"] = synthTensor{[]int{hidden}, normW(hidden, 21)}
	addClip(lp+"lconv1d.linear_end.", hidden, hidden, 22)

	ts[lp+"feed_forward2.pre_layer_norm.weight"] = synthTensor{[]int{hidden}, normW(hidden, 23)}
	addClip(lp+"feed_forward2.ffw_layer_1.", hidden*4, hidden, 24)
	addClip(lp+"feed_forward2.ffw_layer_2.", hidden, hidden*4, 25)
	ts[lp+"feed_forward2.post_layer_norm.weight"] = synthTensor{[]int{hidden}, normW(hidden, 26)}
	ts[lp+"norm_out.weight"] = synthTensor{[]int{hidden}, normW(hidden, 27)}

	ts[p+"output_proj.weight"] = synthTensor{[]int{outDims, hidden}, fill(outDims*hidden, 28)}
	ts[p+"output_proj.bias"] = synthTensor{[]int{outDims}, fill(outDims, 29)}

	if opt.withEmbed {
		ep := "embed_audio."
		if opt.prefix == "model.audio_tower." {
			ep = "model.embed_audio."
		}
		ts[ep+"embedding_projection.weight"] = synthTensor{[]int{textHidden, outDims}, fill(textHidden*outDims, 30)}
	}

	dir := writeSynthCheckpoint(t, cfgJSON, ts)
	m, err := LoadGemma4Audio(dir)
	if err != nil {
		t.Fatalf("LoadGemma4Audio: %v", err)
	}
	t.Cleanup(func() { _ = m.Close() })
	return m
}

func makeSynthGemma4Feats(frames, melBins int, deltaStart int, delta float64) [][]float64 {
	out := make([][]float64, frames)
	for t := range frames {
		row := make([]float64, melBins)
		for f := range melBins {
			v := 0.3 * math.Sin(float64(t*7+f)*0.29)
			if t >= deltaStart {
				v += delta
			}
			row[f] = v
		}
		out[t] = row
	}
	return out
}

func TestGemma4AudioSyntheticPieces(t *testing.T) {
	t.Parallel()

	// 1. Layout equivalence: standalone "", "audio_tower.", and "model.audio_tower.".
	t.Run("checkpoint_layouts", func(t *testing.T) {
		feats := makeSynthGemma4Feats(25, 16, 25, 0)
		oBase := defaultSynthGemma4Opts()
		mBase := makeSynthGemma4Audio(t, oBase)

		oModel := defaultSynthGemma4Opts()
		oModel.prefix = "model.audio_tower."
		mModel := makeSynthGemma4Audio(t, oModel)

		oStandalone := defaultSynthGemma4Opts()
		oStandalone.prefix = ""
		oStandalone.withEmbed = false
		mStandalone := makeSynthGemma4Audio(t, oStandalone)

		tBase, eBase, _, err := mBase.EncodeAndEmbed(feats, nil)
		if err != nil {
			t.Fatalf("base: %v", err)
		}
		tModel, eModel, _, err := mModel.EncodeAndEmbed(feats, nil)
		if err != nil {
			t.Fatalf("model prefix: %v", err)
		}
		tSolo, _, err := mStandalone.Encode(feats, nil)
		if err != nil {
			t.Fatalf("standalone: %v", err)
		}
		if maxAbsDiff(flatten2D(tBase), flatten2D(tModel)) != 0 || maxAbsDiff(flatten2D(eBase), flatten2D(eModel)) != 0 {
			t.Fatal("model.audio_tower. layout differs from audio_tower.")
		}
		if maxAbsDiff(flatten2D(tBase), flatten2D(tSolo)) != 0 {
			t.Fatal("standalone layout differs from audio_tower.")
		}
		if _, err := mStandalone.Embed(tSolo); err == nil {
			t.Fatal("expected error calling Embed on model without embed_audio weights")
		}
	})

	// 2. Clippable linears: infinite bounds match unclipped exactly; tight finite bounds change output.
	t.Run("clippable_linears", func(t *testing.T) {
		feats := makeSynthGemma4Feats(25, 16, 25, 0)
		oUnclipped := defaultSynthGemma4Opts()
		mUnclipped := makeSynthGemma4Audio(t, oUnclipped)

		oInf := defaultSynthGemma4Opts()
		oInf.useClipped = true
		oInf.clipBound = 0 // +/-Inf
		mInf := makeSynthGemma4Audio(t, oInf)

		oTight := defaultSynthGemma4Opts()
		oTight.useClipped = true
		oTight.clipBound = 0.05
		mTight := makeSynthGemma4Audio(t, oTight)

		tUnclipped, _, _ := mUnclipped.Encode(feats, nil)
		tInf, _, _ := mInf.Encode(feats, nil)
		tTight, _, _ := mTight.Encode(feats, nil)
		if maxAbsDiff(flatten2D(tUnclipped), flatten2D(tInf)) != 0 {
			t.Fatal("infinite clip bounds changed output vs use_clipped_linears=false")
		}
		if maxAbsDiff(flatten2D(tUnclipped), flatten2D(tTight)) < 1e-3 {
			t.Fatal("tight finite clip bounds failed to affect output")
		}
	})

	// 3. Lookahead context_right > 0: future perturbation leaks into earlier token iff context_right > 1.
	// With 28 input frames -> 7 subsampled frames (0..6):
	// Perturbing input frames [20..27] alters subsampled frames >= 5 (layer0/1 conv radius <= 2 frames).
	// Wait: with causal conv1d and context_right=0, frame 0 cannot see frames >= 5.
	// With context_right=6, frame 0 attends to frames 1..5, so perturbing frames >= 20 changes frame 0.
	t.Run("attention_context_right", func(t *testing.T) {
		fA := makeSynthGemma4Feats(28, 16, 28, 0)
		fB := makeSynthGemma4Feats(28, 16, 20, 2.0)

		oCausal := defaultSynthGemma4Opts()
		oCausal.chunkSize = 4
		oCausal.contextLeft = 4
		oCausal.contextRight = 0
		mCausal := makeSynthGemma4Audio(t, oCausal)

		oLookahead := oCausal
		oLookahead.contextRight = 6
		mLookahead := makeSynthGemma4Audio(t, oLookahead)

		cA, _, _ := mCausal.Encode(fA, nil)
		cB, _, _ := mCausal.Encode(fB, nil)
		if d := maxAbsDiff(cA[0], cB[0]); d != 0 {
			t.Fatalf("context_right=0 leaked future frames into token 0: diff=%.3e", d)
		}

		lA, _, _ := mLookahead.Encode(fA, nil)
		lB, _, _ := mLookahead.Encode(fB, nil)
		if d := maxAbsDiff(lA[0], lB[0]); d < 1e-4 {
			t.Fatalf("context_right=6 failed to attend to future frames: diff=%.3e", d)
		}
	})

	// 4. Config switches: conv_kernel_size=1 vs 7, residual_weight, hidden_act, gradient_clipping,
	// rms_norm_eps, and softplus threshold (per_dim_scale > 20).
	t.Run("config_switches", func(t *testing.T) {
		feats := makeSynthGemma4Feats(25, 16, 25, 0)
		base := makeSynthGemma4Audio(t, defaultSynthGemma4Opts())
		tBase, _, _ := base.Encode(feats, nil)

		cases := []struct {
			name   string
			mutate func(*synthGemma4Opts)
		}{
			{"kernel_1", func(o *synthGemma4Opts) { o.convKernel = 1 }},
			{"kernel_7", func(o *synthGemma4Opts) { o.convKernel = 7 }},
			{"residual_weight_1", func(o *synthGemma4Opts) { o.residualW = 1.0 }},
			{"logit_cap_tight", func(o *synthGemma4Opts) { o.logitCap = 0.25 }},
			{"act_gelu", func(o *synthGemma4Opts) { o.hiddenAct = "gelu" }},
			{"act_relu", func(o *synthGemma4Opts) { o.hiddenAct = "relu" }},
			{"grad_clip_tight", func(o *synthGemma4Opts) { o.gradClip = 0.05 }},
			{"rms_eps_large", func(o *synthGemma4Opts) { o.rmsNormEps = 1e-1 }},
			{"softplus_threshold", func(o *synthGemma4Opts) { o.perDimLarge = true }},
		}
		for _, tc := range cases {
			t.Run(tc.name, func(t *testing.T) {
				o := defaultSynthGemma4Opts()
				tc.mutate(&o)
				m := makeSynthGemma4Audio(t, o)
				got, _, err := m.Encode(feats, nil)
				if err != nil {
					t.Fatalf("Encode(%s): %v", tc.name, err)
				}
				for pos, row := range got {
					for i, v := range row {
						if math.IsNaN(v) || math.IsInf(v, 0) {
							t.Fatalf("%s produced non-finite value at [%d][%d]: %v", tc.name, pos, i, v)
						}
					}
				}
				if d := maxAbsDiff(flatten2D(tBase), flatten2D(got)); d < 1e-4 {
					t.Fatalf("%s did not change output (diff=%.3e)", tc.name, d)
				}
			})
		}
	})
}

func TestGemma4RelShiftExact(t *testing.T) {
	t.Parallel()
	// Verify _rel_shift against manual flatten/pad/slice on blockSize=3, posLen=3, contextSize=4.
	raw := [][]float64{
		{1, 2, 3},
		{4, 5, 6},
		{7, 8, 9},
	}
	// Right-pad each row to contextSize+1=5:
	// [1,2,3,0,0, 4,5,6,0,0, 7,8,9,0,0]
	// Take first 3*4=12 elements, reshape to [3][4]:
	want := [][]float64{
		{1, 2, 3, 0},
		{0, 4, 5, 6},
		{0, 0, 7, 8},
	}
	got := gemma4RelShift(raw, 3, 4)
	for r := range want {
		for c := range want[r] {
			if got[r][c] != want[r][c] {
				t.Fatalf("relShift[%d][%d] = %g, want %g", r, c, got[r][c], want[r][c])
			}
		}
	}
}
