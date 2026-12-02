package forward

import (
	"encoding/binary"
	"encoding/json"
	"math"
	"math/rand/v2"
	"os"
	"path/filepath"
	"testing"

	"github.com/townsendmerino/refforward/config"
	"github.com/townsendmerino/refforward/internal/fmath"
)

type c6SynthTensor struct {
	name  string
	shape []int
	data  []float32
}

func writeC6SynthCheckpoint(t *testing.T, dir, cfgJSON string, tensors []c6SynthTensor) {
	t.Helper()
	if err := os.WriteFile(filepath.Join(dir, "config.json"), []byte(cfgJSON), 0o644); err != nil {
		t.Fatal(err)
	}
	header := make(map[string]any, len(tensors))
	var payload []byte
	for _, ts := range tensors {
		start := len(payload)
		buf := make([]byte, len(ts.data)*4)
		for i, v := range ts.data {
			binary.LittleEndian.PutUint32(buf[i*4:], math.Float32bits(v))
		}
		payload = append(payload, buf...)
		header[ts.name] = map[string]any{
			"dtype":        "F32",
			"shape":        ts.shape,
			"data_offsets": []int{start, len(payload)},
		}
	}
	hdrBytes, err := json.Marshal(header)
	if err != nil {
		t.Fatal(err)
	}
	var out []byte
	out = binary.LittleEndian.AppendUint64(out, uint64(len(hdrBytes)))
	out = append(out, hdrBytes...)
	out = append(out, payload...)
	if err := os.WriteFile(filepath.Join(dir, "model.safetensors"), out, 0o644); err != nil {
		t.Fatal(err)
	}
}

func randF32(rng *rand.Rand, n int, mean, std float64) []float32 {
	out := make([]float32, n)
	for i := range n {
		out[i] = float32(mean + rng.NormFloat64()*std)
	}
	return out
}

func onesF32(n int) []float32 {
	out := make([]float32, n)
	for i := range n {
		out[i] = 1
	}
	return out
}

// TestSyntheticProportionalRoPE verifies Gemma 4's proportional partial RoPE:
// exponent denominator is head_dim (not rotary_dim), frequencies past
// rope_angles = floor(partial*head_dim/2) are zero (identity on NeoX pairs
// (i, i+head_dim/2)), and optional factor divides all frequencies.
func TestSyntheticProportionalRoPE(t *testing.T) {
	t.Parallel()

	headDim := 16
	r := config.RoPE{
		Type:      "proportional",
		Theta:     1000000.0,
		RotaryDim: 4, // partial_rotary_factor = 0.25 -> rope_angles = 2
		Factor:    2.0,
	}
	inv := proportionalInvFreq(headDim, r)
	if len(inv) != headDim/2 {
		t.Fatalf("len(inv) = %d, want %d", len(inv), headDim/2)
	}
	for i := range 2 {
		want := (1.0 / fmath.Pow(1000000.0, float64(2*i)/float64(headDim))) / 2.0
		if math.Abs(inv[i]-want) > 1e-15 {
			t.Fatalf("inv[%d] = %.16g, want %.16g", i, inv[i], want)
		}
	}
	for i := 2; i < headDim/2; i++ {
		if inv[i] != 0 {
			t.Fatalf("inv[%d] = %g, want 0 (unrotated proportional tail)", i, inv[i])
		}
	}

	// Verify applyRoPE rotates pairs (0,8) and (1,9) and leaves (2..7, 10..15) bit-identical.
	orig := make([]float64, headDim)
	for i := range headDim {
		orig[i] = float64(i+1) * 0.25
	}
	vec := append([]float64(nil), orig...)
	applyRoPE(vec, 1, headDim, [3]int{5, 5, 5}, inv, 1.0, config.MRoPENone, nil)
	for i := range 2 {
		if vec[i] == orig[i] || vec[i+8] == orig[i+8] {
			t.Fatalf("pair (%d,%d) was not rotated", i, i+8)
		}
	}
	for i := 2; i < 8; i++ {
		if vec[i] != orig[i] || vec[i+8] != orig[i+8] {
			t.Fatalf("unrotated pair (%d,%d) moved: got (%g,%g), want (%g,%g)", i, i+8, vec[i], vec[i+8], orig[i], orig[i+8])
		}
	}
}

// TestSyntheticGemma3QKNormAddOneWindowAndFinalSoftcap exercises Gemma 3 features
// not isolated by gemma3-vl-tiny (which has zero-initialized q_norm/k_norm,
// prompt_len < sliding_window, and final_logit_softcapping=null):
// non-zero add-one q_norm/k_norm weights, sliding_window clipping, and
// final_logit_softcapping.
func TestSyntheticGemma3QKNormAddOneWindowAndFinalSoftcap(t *testing.T) {
	t.Parallel()
	rng := rand.New(rand.NewPCG(601, 602))
	const (
		vocab  = 16
		hidden = 8
		inter  = 16
		nHeads = 2
		nKV    = 1
		hDim   = 4
	)

	makeTensors := func() []c6SynthTensor {
		return []c6SynthTensor{
			{"model.embed_tokens.weight", []int{vocab, hidden}, randF32(rng, vocab*hidden, 0, 1.5)},
			{"model.layers.0.input_layernorm.weight", []int{hidden}, randF32(rng, hidden, 0.2, 0.3)},
			{"model.layers.0.post_attention_layernorm.weight", []int{hidden}, randF32(rng, hidden, -0.1, 0.3)},
			{"model.layers.0.pre_feedforward_layernorm.weight", []int{hidden}, randF32(rng, hidden, 0.1, 0.3)},
			{"model.layers.0.post_feedforward_layernorm.weight", []int{hidden}, randF32(rng, hidden, 0.2, 0.3)},
			{"model.layers.0.self_attn.q_proj.weight", []int{nHeads * hDim, hidden}, randF32(rng, nHeads*hDim*hidden, 0, 0.5)},
			{"model.layers.0.self_attn.k_proj.weight", []int{nKV * hDim, hidden}, randF32(rng, nKV*hDim*hidden, 0, 0.5)},
			{"model.layers.0.self_attn.v_proj.weight", []int{nKV * hDim, hidden}, randF32(rng, nKV*hDim*hidden, 0, 0.5)},
			{"model.layers.0.self_attn.o_proj.weight", []int{hidden, nHeads * hDim}, randF32(rng, hidden*nHeads*hDim, 0, 0.5)},
			{"model.layers.0.self_attn.q_norm.weight", []int{hDim}, randF32(rng, hDim, 0.5, 0.4)},
			{"model.layers.0.self_attn.k_norm.weight", []int{hDim}, randF32(rng, hDim, -0.4, 0.3)},
			{"model.layers.0.mlp.gate_proj.weight", []int{inter, hidden}, randF32(rng, inter*hidden, 0, 0.3)},
			{"model.layers.0.mlp.up_proj.weight", []int{inter, hidden}, randF32(rng, inter*hidden, 0, 0.3)},
			{"model.layers.0.mlp.down_proj.weight", []int{hidden, inter}, randF32(rng, hidden*inter, 0, 0.3)},
			{"model.norm.weight", []int{hidden}, randF32(rng, hidden, 0.1, 0.2)},
		}
	}
	tensors := makeTensors()
	prompt := []int{1, 3, 5, 7, 9}

	dirCap := t.TempDir()
	writeC6SynthCheckpoint(t, dirCap, `{
		"model_type": "gemma3_text",
		"vocab_size": 16, "hidden_size": 8, "intermediate_size": 16,
		"num_hidden_layers": 1, "num_attention_heads": 2, "num_key_value_heads": 1, "head_dim": 4,
		"query_pre_attn_scalar": 8, "sliding_window": 2, "layer_types": ["sliding_attention"],
		"final_logit_softcapping": 2.0, "rms_norm_eps": 1e-6, "tie_word_embeddings": true
	}`, tensors)

	dirNoCapFull := t.TempDir()
	writeC6SynthCheckpoint(t, dirNoCapFull, `{
		"model_type": "gemma3_text",
		"vocab_size": 16, "hidden_size": 8, "intermediate_size": 16,
		"num_hidden_layers": 1, "num_attention_heads": 2, "num_key_value_heads": 1, "head_dim": 4,
		"query_pre_attn_scalar": 8, "sliding_window": 2, "layer_types": ["full_attention"],
		"final_logit_softcapping": null, "rms_norm_eps": 1e-6, "tie_word_embeddings": true
	}`, tensors)

	dirNoCapSlide := t.TempDir()
	writeC6SynthCheckpoint(t, dirNoCapSlide, `{
		"model_type": "gemma3_text",
		"vocab_size": 16, "hidden_size": 8, "intermediate_size": 16,
		"num_hidden_layers": 1, "num_attention_heads": 2, "num_key_value_heads": 1, "head_dim": 4,
		"query_pre_attn_scalar": 8, "sliding_window": 2, "layer_types": ["sliding_attention"],
		"final_logit_softcapping": null, "rms_norm_eps": 1e-6, "tie_word_embeddings": true
	}`, tensors)

	mCap, err := Load(dirCap)
	if err != nil {
		t.Fatal(err)
	}
	defer mCap.Close()
	mNoCapFull, err := Load(dirNoCapFull)
	if err != nil {
		t.Fatal(err)
	}
	defer mNoCapFull.Close()
	mNoCapSlide, err := Load(dirNoCapSlide)
	if err != nil {
		t.Fatal(err)
	}
	defer mNoCapSlide.Close()

	lgCap, err := mCap.LastLogits(prompt)
	if err != nil {
		t.Fatal(err)
	}
	lgNoCapFull, err := mNoCapFull.LastLogits(prompt)
	if err != nil {
		t.Fatal(err)
	}
	lgNoCapSlide, err := mNoCapSlide.LastLogits(prompt)
	if err != nil {
		t.Fatal(err)
	}

	// 1. Sliding window of 2 on 5 tokens must change logits vs full attention.
	if d := maxAbsDiff(lgNoCapSlide, lgNoCapFull); d < 1e-3 {
		t.Fatalf("sliding_window=2 barely changed logits vs full_attention: diff=%g", d)
	}
	// 2. Final logit softcap=2.0 must equal 2*tanh(raw/2) bit-for-bit on every logit.
	for i, raw := range lgNoCapSlide {
		want := fmath.Tanh(raw/2.0) * 2.0
		if math.Abs(lgCap[i]-want) > 1e-14 {
			t.Fatalf("softcapped logit[%d] = %.16g, want %.16g", i, lgCap[i], want)
		}
		if math.Abs(lgCap[i]) >= 2.0 {
			t.Fatalf("softcapped logit[%d] = %g exceeds cap 2.0", i, lgCap[i])
		}
	}
}

// TestSyntheticEmbeddingGemma2PLEScale verifies EmbeddingGemma 2's projection-only
// PLE path and its 1/sqrt(hidden) scaling before ple.per_layer_projection_norm
// against a closed-form calculation at rms_norm_eps=1.0 (where RMSNorm is no
// longer scale-invariant, so omitting 1/sqrt(hidden) fails the check).
func TestSyntheticEmbeddingGemma2PLEScale(t *testing.T) {
	t.Parallel()
	rng := rand.New(rand.NewPCG(701, 702))
	const (
		vocab  = 8
		hidden = 16
		embDim = 6
		inter  = 8
		pleDim = 4
		nHeads = 2
		nKV    = 1
		hDim   = 8
		eps    = 1.0
	)

	embedW := randF32(rng, vocab*hidden, 0, 0.5)
	pleModelProjW := randF32(rng, pleDim*hidden, 0, 0.5)
	pleProjNormW := randF32(rng, pleDim, 1.0, 0.2)
	pleGateW := randF32(rng, pleDim*hidden, 0, 0.4)
	pleProjW := randF32(rng, hidden*pleDim, 0, 0.4)
	plePostNormW := randF32(rng, hidden, 1.0, 0.2)
	finalNormW := randF32(rng, hidden, 1.0, 0.2)
	embProjW := randF32(rng, embDim*hidden, 0, 0.3)
	layerScalar := float32(0.85)

	// Zero o_proj and down_proj so attention and MLP contribute zero, isolating
	// embed -> projection-only PLE -> layer_scalar -> finalNorm -> embedding_projection.
	tensors := []c6SynthTensor{
		{"language_model.embed_tokens.weight", []int{vocab, hidden}, embedW},
		{"language_model.ple.per_layer_model_projection.weight", []int{pleDim, hidden}, pleModelProjW},
		{"language_model.ple.per_layer_projection_norm.weight", []int{pleDim}, pleProjNormW},
		{"language_model.layers.0.input_layernorm.weight", []int{hidden}, onesF32(hidden)},
		{"language_model.layers.0.post_attention_layernorm.weight", []int{hidden}, onesF32(hidden)},
		{"language_model.layers.0.pre_feedforward_layernorm.weight", []int{hidden}, onesF32(hidden)},
		{"language_model.layers.0.post_feedforward_layernorm.weight", []int{hidden}, onesF32(hidden)},
		{"language_model.layers.0.self_attn.q_proj.weight", []int{nHeads * hDim, hidden}, make([]float32, nHeads*hDim*hidden)},
		{"language_model.layers.0.self_attn.k_proj.weight", []int{nKV * hDim, hidden}, make([]float32, nKV*hDim*hidden)},
		{"language_model.layers.0.self_attn.v_proj.weight", []int{nKV * hDim, hidden}, make([]float32, nKV*hDim*hidden)},
		{"language_model.layers.0.self_attn.o_proj.weight", []int{hidden, nHeads * hDim}, make([]float32, hidden*nHeads*hDim)},
		{"language_model.layers.0.self_attn.q_norm.weight", []int{hDim}, onesF32(hDim)},
		{"language_model.layers.0.self_attn.k_norm.weight", []int{hDim}, onesF32(hDim)},
		{"language_model.layers.0.mlp.gate_proj.weight", []int{inter, hidden}, make([]float32, inter*hidden)},
		{"language_model.layers.0.mlp.up_proj.weight", []int{inter, hidden}, make([]float32, inter*hidden)},
		{"language_model.layers.0.mlp.down_proj.weight", []int{hidden, inter}, make([]float32, hidden*inter)},
		{"language_model.layers.0.ple_block.per_layer_input_gate.weight", []int{pleDim, hidden}, pleGateW},
		{"language_model.layers.0.ple_block.per_layer_projection.weight", []int{hidden, pleDim}, pleProjW},
		{"language_model.layers.0.ple_block.post_per_layer_input_norm.weight", []int{hidden}, plePostNormW},
		{"language_model.layers.0.layer_scalar", []int{1}, []float32{layerScalar}},
		{"language_model.norm.weight", []int{hidden}, finalNormW},
		{"language_model.embedding_projection.weight", []int{embDim, hidden}, embProjW},
	}

	dir := t.TempDir()
	writeC6SynthCheckpoint(t, dir, `{
		"model_type": "embedding_gemma2",
		"text_config": {
			"model_type": "embedding_gemma2_text",
			"vocab_size": 8, "hidden_size": 16, "embedding_dim": 6, "intermediate_size": 8,
			"num_hidden_layers": 1, "num_attention_heads": 2, "num_key_value_heads": 1, "head_dim": 8,
			"hidden_size_per_layer_input": 4, "layer_types": ["full_attention"],
			"rms_norm_eps": 1.0, "hidden_activation": "gelu_pytorch_tanh"
		}
	}`, tensors)

	enc, err := LoadEncoder(dir)
	if err != nil {
		t.Fatal(err)
	}
	defer enc.Close()

	const tokID = 3
	got, err := enc.HiddenStates([]int{tokID})
	if err != nil {
		t.Fatal(err)
	}

	// Independent closed-form calculation of projection-only PLE with 1/sqrt(hidden).
	f64 := func(s []float32) []float64 {
		out := make([]float64, len(s))
		for i, v := range s {
			out[i] = float64(v)
		}
		return out
	}
	matVec := func(w []float32, rows, cols int, x []float64) []float64 {
		out := make([]float64, rows)
		for r := range rows {
			var sum float64
			for c := range cols {
				sum += float64(float64(w[r*cols+c]) * x[c])
			}
			out[r] = sum
		}
		return out
	}

	scale := math.Sqrt(float64(hidden))
	emb := make([]float64, hidden)
	for d := range hidden {
		emb[d] = float64(embedW[tokID*hidden+d]) * scale
	}
	pleRaw := matVec(pleModelProjW, pleDim, hidden, emb)
	for i := range pleRaw {
		pleRaw[i] /= scale
	}
	ple := rmsNorm(pleRaw, f64(pleProjNormW), eps)
	gate := matVec(pleGateW, pleDim, hidden, emb)
	for i := range gate {
		gate[i] = geluNew(gate[i]) * ple[i]
	}
	pleDelta := rmsNorm(matVec(pleProjW, hidden, pleDim, gate), f64(plePostNormW), eps)
	x := make([]float64, hidden)
	for d := range hidden {
		x[d] = (emb[d] + pleDelta[d]) * float64(layerScalar)
	}
	want := matVec(embProjW, embDim, hidden, rmsNorm(x, f64(finalNormW), eps))

	if d := maxAbsDiff(got[0], want); d > 1e-12 {
		t.Fatalf("projection-only PLE output diff = %g > 1e-12\n got: %v\nwant: %v", d, got[0], want)
	}
}
