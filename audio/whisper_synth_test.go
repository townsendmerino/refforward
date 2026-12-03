package audio

import (
	"fmt"
	"math"
	"strings"
	"testing"
)

func TestParseWhisperConfigValidation(t *testing.T) {
	t.Parallel()

	t.Run("defaults", func(t *testing.T) {
		cfg, err := ParseWhisperConfig([]byte(`{"model_type":"whisper"}`))
		if err != nil {
			t.Fatalf("ParseWhisperConfig: %v", err)
		}
		if cfg.VocabSize != 51865 || cfg.NumMelBins != 80 || cfg.DModel != 384 || !cfg.TieWordEmbeddings || cfg.ActivationFunction != "gelu" {
			t.Fatalf("unexpected defaults: %+v", cfg)
		}
	})

	badCases := []struct {
		name string
		js   string
		want string
	}{
		{"wrong_model_type", `{"model_type":"llama"}`, "unsupported model_type"},
		{"weighted_layer_sum", `{"model_type":"whisper","use_weighted_layer_sum":true}`, "use_weighted_layer_sum"},
		{"bad_activation", `{"model_type":"whisper","activation_function":"mish"}`, "unsupported activation_function"},
		{"indivisible_enc_heads", `{"model_type":"whisper","d_model":32,"encoder_attention_heads":3}`, "divisible"},
		{"indivisible_dec_heads", `{"model_type":"whisper","d_model":32,"encoder_attention_heads":2,"decoder_attention_heads":5}`, "divisible"},
		{"bad_start_token", `{"model_type":"whisper","vocab_size":16,"decoder_start_token_id":16}`, "decoder_start_token_id"},
	}
	for _, tc := range badCases {
		t.Run(tc.name, func(t *testing.T) {
			_, err := ParseWhisperConfig([]byte(tc.js))
			if err == nil || !strings.Contains(err.Error(), tc.want) {
				t.Fatalf("ParseWhisperConfig(%s) err = %v, want substring %q", tc.name, err, tc.want)
			}
		})
	}
}

func TestSinusoids(t *testing.T) {
	t.Parallel()
	s, err := Sinusoids(5, 6, 10000)
	if err != nil {
		t.Fatalf("Sinusoids: %v", err)
	}
	if len(s) != 5 || len(s[0]) != 6 {
		t.Fatalf("shape = [%d][%d], want [5][6]", len(s), len(s[0]))
	}
	// Position 0: sin(0)=0 for first half, cos(0)=1 for second half.
	for j := range 3 {
		if s[0][j] != 0 || s[0][3+j] != 1 {
			t.Fatalf("pos 0[%d]: sin=%g cos=%g, want 0, 1", j, s[0][j], s[0][3+j])
		}
	}
	// Position 3, channel j=1: logInc = ln(10000)/2 = ln(100), inv[1] = 1/100.
	wantSin := math.Sin(3.0 / 100.0)
	wantCos := math.Cos(3.0 / 100.0)
	if math.Abs(s[3][1]-wantSin) > 1e-14 || math.Abs(s[3][4]-wantCos) > 1e-14 {
		t.Fatalf("pos 3 j=1: got (%g, %g), want (%g, %g)", s[3][1], s[3][4], wantSin, wantCos)
	}

	if _, err := Sinusoids(2, 3, 10000); err == nil {
		t.Fatal("expected error for odd channels")
	}
	if _, err := Sinusoids(2, 2, 10000); err == nil {
		t.Fatal("expected error for channels < 4")
	}
}

func TestConv1dExact(t *testing.T) {
	t.Parallel()
	// 2 input channels, length 4; 2 output channels, kernel 3, padding 1, stride 2 -> outLen 2.
	in := [][]float64{
		{1, 2, 3, 4},
		{-1, 0, 1, 2},
	}
	// weight shape [2, 2, 3]
	w := []float64{
		// oc=0: ic=0 [1, 2, 3], ic=1 [0, -1, 1]
		1, 2, 3, 0, -1, 1,
		// oc=1: ic=0 [-1, 0, 1], ic=1 [2, 1, 0]
		-1, 0, 1, 2, 1, 0,
	}
	b := []float64{0.5, -0.5}
	got := conv1d(in, w, b, 2, 2, 3, 2, 1)
	// oPos=0 reads inPos -1,0,1:
	//   oc=0: (0*1 + 1*2 + 2*3) + (0*0 + (-1)*(-1) + 0*1) + 0.5 = 8 + 1 + 0.5 = 9.5
	//   oc=1: (0*(-1) + 1*0 + 2*1) + (0*2 + (-1)*1 + 0*0) - 0.5 = 2 - 1 - 0.5 = 0.5
	// oPos=1 reads inPos 1,2,3:
	//   oc=0: (2*1 + 3*2 + 4*3) + (0*0 + 1*(-1) + 2*1) + 0.5 = 20 + 1 + 0.5 = 21.5
	//   oc=1: (2*(-1) + 3*0 + 4*1) + (0*2 + 1*1 + 2*0) - 0.5 = 2 + 1 - 0.5 = 2.5
	want := [][]float64{{9.5, 21.5}, {0.5, 2.5}}
	for oc := range want {
		for p := range want[oc] {
			if math.Abs(got[oc][p]-want[oc][p]) > 1e-14 {
				t.Fatalf("conv1d[%d][%d] = %g, want %g", oc, p, got[oc][p], want[oc][p])
			}
		}
	}
}

func makeSynthWhisper(t *testing.T, prefix string, tie bool, act string) (string, *WhisperModel) {
	t.Helper()
	const (
		vocab   = 8
		melBins = 4
		dModel  = 4
		heads   = 2
		ffn     = 6
		maxSrc  = 3
		maxTgt  = 5
	)
	cfgJSON := fmt.Sprintf(`{
		"model_type": "whisper",
		"vocab_size": %d,
		"num_mel_bins": %d,
		"d_model": %d,
		"encoder_layers": 1,
		"encoder_attention_heads": %d,
		"encoder_ffn_dim": %d,
		"decoder_layers": 1,
		"decoder_attention_heads": %d,
		"decoder_ffn_dim": %d,
		"max_source_positions": %d,
		"max_target_positions": %d,
		"activation_function": %q,
		"decoder_start_token_id": 1,
		"tie_word_embeddings": %v
	}`, vocab, melBins, dModel, heads, ffn, heads, ffn, maxSrc, maxTgt, act, tie)

	fill := func(n int, seed float64) []float64 {
		out := make([]float64, n)
		for i := range n {
			out[i] = math.Sin(seed+float64(i)*0.73) * 0.25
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
		prefix + "encoder.conv1.weight":                         {[]int{dModel, melBins, 3}, fill(dModel*melBins*3, 1)},
		prefix + "encoder.conv1.bias":                           {[]int{dModel}, fill(dModel, 2)},
		prefix + "encoder.conv2.weight":                         {[]int{dModel, dModel, 3}, fill(dModel*dModel*3, 3)},
		prefix + "encoder.conv2.bias":                           {[]int{dModel}, fill(dModel, 4)},
		prefix + "encoder.embed_positions.weight":               {[]int{maxSrc, dModel}, fill(maxSrc*dModel, 5)},
		prefix + "encoder.layers.0.self_attn_layer_norm.weight": {[]int{dModel}, ones(dModel)},
		prefix + "encoder.layers.0.self_attn_layer_norm.bias":   {[]int{dModel}, fill(dModel, 6)},
		prefix + "encoder.layers.0.self_attn.q_proj.weight":     {[]int{dModel, dModel}, fill(dModel*dModel, 7)},
		prefix + "encoder.layers.0.self_attn.q_proj.bias":       {[]int{dModel}, fill(dModel, 8)},
		prefix + "encoder.layers.0.self_attn.k_proj.weight":     {[]int{dModel, dModel}, fill(dModel*dModel, 9)},
		prefix + "encoder.layers.0.self_attn.v_proj.weight":     {[]int{dModel, dModel}, fill(dModel*dModel, 10)},
		prefix + "encoder.layers.0.self_attn.v_proj.bias":       {[]int{dModel}, fill(dModel, 11)},
		prefix + "encoder.layers.0.self_attn.out_proj.weight":   {[]int{dModel, dModel}, fill(dModel*dModel, 12)},
		prefix + "encoder.layers.0.self_attn.out_proj.bias":     {[]int{dModel}, fill(dModel, 13)},
		prefix + "encoder.layers.0.final_layer_norm.weight":     {[]int{dModel}, ones(dModel)},
		prefix + "encoder.layers.0.final_layer_norm.bias":       {[]int{dModel}, fill(dModel, 14)},
		prefix + "encoder.layers.0.fc1.weight":                  {[]int{ffn, dModel}, fill(ffn*dModel, 15)},
		prefix + "encoder.layers.0.fc1.bias":                    {[]int{ffn}, fill(ffn, 16)},
		prefix + "encoder.layers.0.fc2.weight":                  {[]int{dModel, ffn}, fill(dModel*ffn, 17)},
		prefix + "encoder.layers.0.fc2.bias":                    {[]int{dModel}, fill(dModel, 18)},
		prefix + "encoder.layer_norm.weight":                    {[]int{dModel}, ones(dModel)},
		prefix + "encoder.layer_norm.bias":                      {[]int{dModel}, fill(dModel, 19)},

		prefix + "decoder.embed_tokens.weight":                     {[]int{vocab, dModel}, fill(vocab*dModel, 20)},
		prefix + "decoder.embed_positions.weight":                  {[]int{maxTgt, dModel}, fill(maxTgt*dModel, 21)},
		prefix + "decoder.layers.0.self_attn_layer_norm.weight":    {[]int{dModel}, ones(dModel)},
		prefix + "decoder.layers.0.self_attn_layer_norm.bias":      {[]int{dModel}, fill(dModel, 22)},
		prefix + "decoder.layers.0.self_attn.q_proj.weight":        {[]int{dModel, dModel}, fill(dModel*dModel, 23)},
		prefix + "decoder.layers.0.self_attn.q_proj.bias":          {[]int{dModel}, fill(dModel, 24)},
		prefix + "decoder.layers.0.self_attn.k_proj.weight":        {[]int{dModel, dModel}, fill(dModel*dModel, 25)},
		prefix + "decoder.layers.0.self_attn.v_proj.weight":        {[]int{dModel, dModel}, fill(dModel*dModel, 26)},
		prefix + "decoder.layers.0.self_attn.v_proj.bias":          {[]int{dModel}, fill(dModel, 27)},
		prefix + "decoder.layers.0.self_attn.out_proj.weight":      {[]int{dModel, dModel}, fill(dModel*dModel, 28)},
		prefix + "decoder.layers.0.self_attn.out_proj.bias":        {[]int{dModel}, fill(dModel, 29)},
		prefix + "decoder.layers.0.encoder_attn_layer_norm.weight": {[]int{dModel}, ones(dModel)},
		prefix + "decoder.layers.0.encoder_attn_layer_norm.bias":   {[]int{dModel}, fill(dModel, 30)},
		prefix + "decoder.layers.0.encoder_attn.q_proj.weight":     {[]int{dModel, dModel}, fill(dModel*dModel, 31)},
		prefix + "decoder.layers.0.encoder_attn.q_proj.bias":       {[]int{dModel}, fill(dModel, 32)},
		prefix + "decoder.layers.0.encoder_attn.k_proj.weight":     {[]int{dModel, dModel}, fill(dModel*dModel, 33)},
		prefix + "decoder.layers.0.encoder_attn.v_proj.weight":     {[]int{dModel, dModel}, fill(dModel*dModel, 34)},
		prefix + "decoder.layers.0.encoder_attn.v_proj.bias":       {[]int{dModel}, fill(dModel, 35)},
		prefix + "decoder.layers.0.encoder_attn.out_proj.weight":   {[]int{dModel, dModel}, fill(dModel*dModel, 36)},
		prefix + "decoder.layers.0.encoder_attn.out_proj.bias":     {[]int{dModel}, fill(dModel, 37)},
		prefix + "decoder.layers.0.final_layer_norm.weight":        {[]int{dModel}, ones(dModel)},
		prefix + "decoder.layers.0.final_layer_norm.bias":          {[]int{dModel}, fill(dModel, 38)},
		prefix + "decoder.layers.0.fc1.weight":                     {[]int{ffn, dModel}, fill(ffn*dModel, 39)},
		prefix + "decoder.layers.0.fc1.bias":                       {[]int{ffn}, fill(ffn, 40)},
		prefix + "decoder.layers.0.fc2.weight":                     {[]int{dModel, ffn}, fill(dModel*ffn, 41)},
		prefix + "decoder.layers.0.fc2.bias":                       {[]int{dModel}, fill(dModel, 42)},
		prefix + "decoder.layer_norm.weight":                       {[]int{dModel}, ones(dModel)},
		prefix + "decoder.layer_norm.bias":                         {[]int{dModel}, fill(dModel, 43)},
	}
	if !tie {
		ts["proj_out.weight"] = synthTensor{[]int{vocab, dModel}, fill(vocab*dModel, 99)}
	}
	dir := writeSynthCheckpoint(t, cfgJSON, ts)
	m, err := LoadWhisper(dir)
	if err != nil {
		t.Fatalf("LoadWhisper: %v", err)
	}
	t.Cleanup(func() { _ = m.Close() })
	return dir, m
}

func TestWhisperSyntheticPieces(t *testing.T) {
	t.Parallel()

	feats := [][]float64{
		{0.1, -0.2, 0.3, 0.4, -0.5, 0.6},
		{-0.3, 0.2, -0.1, 0.5, 0.1, -0.4},
		{0.2, 0.4, -0.3, -0.2, 0.6, 0.1},
		{-0.5, 0.1, 0.2, -0.3, 0.4, 0.2},
	}

	// Bare prefix (no "model.") + tied head + gelu.
	_, mTied := makeSynthWhisper(t, "", true, "gelu")
	enc, err := mTied.Encode(feats)
	if err != nil {
		t.Fatalf("Encode: %v", err)
	}

	// Causal mask check: altering token 2 must not change logits at positions 0 or 1.
	lgA, err := mTied.DecodeLogits([]int{1, 3, 5}, enc)
	if err != nil {
		t.Fatalf("DecodeLogits A: %v", err)
	}
	lgB, err := mTied.DecodeLogits([]int{1, 3, 7}, enc)
	if err != nil {
		t.Fatalf("DecodeLogits B: %v", err)
	}
	if maxAbsDiff(lgA[0], lgB[0]) != 0 || maxAbsDiff(lgA[1], lgB[1]) != 0 {
		t.Fatalf("causal mask violated: pos0 diff=%g pos1 diff=%g", maxAbsDiff(lgA[0], lgB[0]), maxAbsDiff(lgA[1], lgB[1]))
	}
	if maxAbsDiff(lgA[2], lgB[2]) == 0 {
		t.Fatal("expected position 2 logits to differ when token 2 changes")
	}

	// Cross-attention sensitivity: perturbing encoder state must change decoder logits.
	encPerturbed := make([][]float64, len(enc))
	for i := range enc {
		encPerturbed[i] = append([]float64(nil), enc[i]...)
	}
	encPerturbed[0][0] += 1.0
	lgC, err := mTied.DecodeLogits([]int{1, 3, 5}, encPerturbed)
	if err != nil {
		t.Fatalf("DecodeLogits C: %v", err)
	}
	if maxAbsDiff(flatten2D(lgA), flatten2D(lgC)) < 1e-4 {
		t.Fatal("decoder logits insensitive to encoder hidden states")
	}

	// Untied head must differ from tied head when proj_out.weight differs.
	_, mUntied := makeSynthWhisper(t, "model.", false, "gelu")
	encUntied, err := mUntied.Encode(feats)
	if err != nil {
		t.Fatalf("Encode untied: %v", err)
	}
	if maxAbsDiff(flatten2D(enc), flatten2D(encUntied)) != 0 {
		t.Fatal("encoder output should be identical between bare and model.-prefixed checkpoints")
	}
	lgUntied, err := mUntied.DecodeLogits([]int{1, 3, 5}, encUntied)
	if err != nil {
		t.Fatalf("DecodeLogits untied: %v", err)
	}
	if maxAbsDiff(flatten2D(lgA), flatten2D(lgUntied)) < 1e-2 {
		t.Fatal("untied proj_out.weight had no effect")
	}

	// Alternate activation functions must run cleanly and differ from gelu.
	for _, act := range []string{"gelu_new", "quick_gelu", "silu", "relu"} {
		_, mAct := makeSynthWhisper(t, "model.", true, act)
		encAct, err := mAct.Encode(feats)
		if err != nil {
			t.Fatalf("Encode(%s): %v", act, err)
		}
		if maxAbsDiff(flatten2D(enc), flatten2D(encAct)) == 0 {
			t.Fatalf("activation %q produced identical encoder output to gelu", act)
		}
	}
}
