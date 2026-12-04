package forward

import (
	"encoding/binary"
	"encoding/json"
	"math"
	"math/rand/v2"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"testing"

	"github.com/townsendmerino/refforward/config"
)

func writeSynthSafetensorsFile(t *testing.T, path string, tensors []c6SynthTensor) {
	t.Helper()
	hdr := make(map[string]any, len(tensors)+1)
	hdr["__metadata__"] = map[string]string{"format": "pt"}
	var payload []byte
	for _, ts := range tensors {
		start := len(payload)
		raw := make([]byte, 4*len(ts.data))
		for i, v := range ts.data {
			binary.LittleEndian.PutUint32(raw[4*i:], math.Float32bits(v))
		}
		payload = append(payload, raw...)
		end := len(payload)
		hdr[ts.name] = map[string]any{
			"dtype":        "F32",
			"shape":        ts.shape,
			"data_offsets": []int{start, end},
		}
	}
	hdrBytes, err := json.Marshal(hdr)
	if err != nil {
		t.Fatalf("marshal header: %v", err)
	}
	buf := make([]byte, 8+len(hdrBytes)+len(payload))
	binary.LittleEndian.PutUint64(buf[:8], uint64(len(hdrBytes)))
	copy(buf[8:], hdrBytes)
	copy(buf[8+len(hdrBytes):], payload)
	if err := os.WriteFile(path, buf, 0o644); err != nil {
		t.Fatalf("write %s: %v", path, err)
	}
}

// TestLoadFixGranite42ShardedMismatch verifies that a sharded Granite checkpoint
// whose weight_map lists tensors in the wrong shard loads when each indexed
// tensor appears in exactly one indexed shard and produces logits bit-identical
// to the same weights stored in a single file.
func TestLoadFixGranite42ShardedMismatch(t *testing.T) {
	t.Parallel()
	rng := rand.New(rand.NewPCG(101, 202))
	vocab, hidden, inter, nHeads, nKV := 16, 8, 16, 2, 1
	headDim := hidden / nHeads
	kvDim := nKV * headDim

	cfgJSON := `{
		"architectures": ["GraniteForCausalLM"],
		"model_type": "granite",
		"vocab_size": 16, "hidden_size": 8, "intermediate_size": 16,
		"num_hidden_layers": 1, "num_attention_heads": 2, "num_key_value_heads": 1,
		"max_position_embeddings": 64, "rms_norm_eps": 1e-5,
		"attention_multiplier": 0.25, "embedding_multiplier": 1.0,
		"residual_multiplier": 1.0, "logits_scaling": 1.0,
		"rope_parameters": {"rope_theta": 10000000, "rope_type": "default"},
		"rope_theta": 10000000, "tie_word_embeddings": false
	}`
	tensors := []c6SynthTensor{
		{"model.embed_tokens.weight", []int{vocab, hidden}, randF32(rng, vocab*hidden, 0, 0.3)},
		{"model.layers.0.input_layernorm.weight", []int{hidden}, randF32(rng, hidden, 1.0, 0.1)},
		{"model.layers.0.self_attn.q_proj.weight", []int{hidden, hidden}, randF32(rng, hidden*hidden, 0, 0.3)},
		{"model.layers.0.self_attn.k_proj.weight", []int{kvDim, hidden}, randF32(rng, kvDim*hidden, 0, 0.3)},
		{"model.layers.0.self_attn.v_proj.weight", []int{kvDim, hidden}, randF32(rng, kvDim*hidden, 0, 0.3)},
		{"model.layers.0.self_attn.o_proj.weight", []int{hidden, hidden}, randF32(rng, hidden*hidden, 0, 0.3)},
		{"model.layers.0.post_attention_layernorm.weight", []int{hidden}, randF32(rng, hidden, 1.0, 0.1)},
		{"model.layers.0.mlp.gate_proj.weight", []int{inter, hidden}, randF32(rng, inter*hidden, 0, 0.3)},
		{"model.layers.0.mlp.up_proj.weight", []int{inter, hidden}, randF32(rng, inter*hidden, 0, 0.3)},
		{"model.layers.0.mlp.down_proj.weight", []int{hidden, inter}, randF32(rng, hidden*inter, 0, 0.3)},
		{"model.norm.weight", []int{hidden}, randF32(rng, hidden, 1.0, 0.1)},
		{"lm_head.weight", []int{vocab, hidden}, randF32(rng, vocab*hidden, 0, 0.3)},
	}

	dirSingle := t.TempDir()
	writeC6SynthCheckpoint(t, dirSingle, cfgJSON, tensors)

	dirSharded := t.TempDir()
	if err := os.WriteFile(filepath.Join(dirSharded, "config.json"), []byte(cfgJSON), 0o644); err != nil {
		t.Fatal(err)
	}
	shard1Name := "model-00001-of-00002.safetensors"
	shard2Name := "model-00002-of-00002.safetensors"
	writeSynthSafetensorsFile(t, filepath.Join(dirSharded, shard1Name), tensors[:6])
	writeSynthSafetensorsFile(t, filepath.Join(dirSharded, shard2Name), tensors[6:])
	weightMap := make(map[string]string, len(tensors))
	for i, ts := range tensors {
		// Deliberately assign shard 1 tensors to shard 2 and vice versa in weight_map.
		if i < 6 {
			weightMap[ts.name] = shard2Name
		} else {
			weightMap[ts.name] = shard1Name
		}
	}
	idxRaw, _ := json.Marshal(map[string]any{"weight_map": weightMap})
	if err := os.WriteFile(filepath.Join(dirSharded, "model.safetensors.index.json"), idxRaw, 0o644); err != nil {
		t.Fatal(err)
	}

	mSingle, err := Load(dirSingle)
	if err != nil {
		t.Fatalf("Load(single): %v", err)
	}
	defer mSingle.Close()
	mSharded, err := Load(dirSharded)
	if err != nil {
		t.Fatalf("Load(sharded mismatched): %v", err)
	}
	defer mSharded.Close()

	prompt := []int{1, 4, 9, 2}
	gotSingle, err := mSingle.LastLogits(prompt)
	if err != nil {
		t.Fatal(err)
	}
	gotSharded, err := mSharded.LastLogits(prompt)
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(gotSingle, gotSharded) {
		t.Fatalf("sharded mismatched logits differ from single-file logits: max_abs=%.3e", maxAbsDiff(gotSingle, gotSharded))
	}
}

// TestLoadFixPhi3SlidingWindow verifies that phi3 accepts sliding_window and
// applies HF Phi3Model's sliding_window_causal_mask (kv_idx > q_idx - window).
func TestLoadFixPhi3SlidingWindow(t *testing.T) {
	t.Parallel()
	rng := rand.New(rand.NewPCG(201, 302))
	vocab, hidden, inter := 16, 8, 16
	qkvOut := 3 * hidden

	makeCfg := func(sw string) string {
		return `{
			"architectures": ["Phi3ForCausalLM"],
			"model_type": "phi3",
			"vocab_size": 16, "hidden_size": 8, "intermediate_size": 16,
			"num_hidden_layers": 1, "num_attention_heads": 2, "num_key_value_heads": 2,
			"max_position_embeddings": 64, "original_max_position_embeddings": 64,
			"rms_norm_eps": 1e-5, "rope_theta": 10000.0,
			"sliding_window": ` + sw + `, "tie_word_embeddings": false, "attention_bias": false
		}`
	}
	tensors := []c6SynthTensor{
		{"model.embed_tokens.weight", []int{vocab, hidden}, randF32(rng, vocab*hidden, 0, 0.4)},
		{"model.layers.0.input_layernorm.weight", []int{hidden}, randF32(rng, hidden, 1.0, 0.1)},
		{"model.layers.0.self_attn.qkv_proj.weight", []int{qkvOut, hidden}, randF32(rng, qkvOut*hidden, 0, 0.3)},
		{"model.layers.0.self_attn.o_proj.weight", []int{hidden, hidden}, randF32(rng, hidden*hidden, 0, 0.3)},
		{"model.layers.0.post_attention_layernorm.weight", []int{hidden}, randF32(rng, hidden, 1.0, 0.1)},
		{"model.layers.0.mlp.gate_up_proj.weight", []int{2 * inter, hidden}, randF32(rng, 2*inter*hidden, 0, 0.3)},
		{"model.layers.0.mlp.down_proj.weight", []int{hidden, inter}, randF32(rng, hidden*inter, 0, 0.3)},
		{"model.norm.weight", []int{hidden}, randF32(rng, hidden, 1.0, 0.1)},
		{"lm_head.weight", []int{vocab, hidden}, randF32(rng, vocab*hidden, 0, 0.3)},
	}

	dirWin := t.TempDir()
	writeC6SynthCheckpoint(t, dirWin, makeCfg("2"), tensors)
	dirFull := t.TempDir()
	writeC6SynthCheckpoint(t, dirFull, makeCfg("null"), tensors)

	mWin, err := Load(dirWin)
	if err != nil {
		t.Fatalf("Load(phi3 sliding_window=2): %v", err)
	}
	defer mWin.Close()
	mFull, err := Load(dirFull)
	if err != nil {
		t.Fatalf("Load(phi3 full): %v", err)
	}
	defer mFull.Close()

	// With 1 layer and sliding_window=2, position 3 attends only to positions {2, 3}.
	// Changing token 0 must leave position-3 logits identical under sliding_window=2,
	// whereas under full attention it must change them.
	p1 := []int{1, 3, 5, 7}
	p2 := []int{2, 3, 5, 7}
	p3 := []int{1, 3, 6, 7}

	w1, err := mWin.LastLogits(p1)
	if err != nil {
		t.Fatal(err)
	}
	w2, err := mWin.LastLogits(p2)
	if err != nil {
		t.Fatal(err)
	}
	w3, err := mWin.LastLogits(p3)
	if err != nil {
		t.Fatal(err)
	}
	f1, err := mFull.LastLogits(p1)
	if err != nil {
		t.Fatal(err)
	}
	f2, err := mFull.LastLogits(p2)
	if err != nil {
		t.Fatal(err)
	}

	if !slices.Equal(w1, w2) {
		t.Fatalf("phi3 sliding_window=2 leaked token 0 outside window: max_abs=%.3e", maxAbsDiff(w1, w2))
	}
	if maxAbsDiff(w1, w3) < 1e-4 {
		t.Fatalf("phi3 sliding_window=2 did not attend to in-window token 2: max_abs=%.3e", maxAbsDiff(w1, w3))
	}
	if maxAbsDiff(f1, f2) < 1e-4 {
		t.Fatalf("phi3 full attention unexpectedly insensitive to token 0: max_abs=%.3e", maxAbsDiff(f1, f2))
	}
	if maxAbsDiff(w1, f1) < 1e-4 {
		t.Fatalf("phi3 sliding_window=2 matched full attention (window not applied): max_abs=%.3e", maxAbsDiff(w1, f1))
	}
}

// TestLoadFixGemma3VLWrapperAndLinearRoPE verifies Gemma3 VL wrapper defaults
// when text_config omits vocab_size/head counts/head_dim, plus linear RoPE
// scaling on full_attention layers and language_model.model.* tensor unwrapping.
func TestLoadFixGemma3VLWrapperAndLinearRoPE(t *testing.T) {
	t.Parallel()

	// 1. Check HF Gemma3TextConfig defaults when omitted from a gemma3 VL wrapper.
	cfg, err := config.Parse([]byte(`{
		"architectures": ["Gemma3ForConditionalGeneration"],
		"model_type": "gemma3",
		"text_config": {
			"hidden_size": 2560,
			"intermediate_size": 10240,
			"model_type": "gemma3_text",
			"num_hidden_layers": 34,
			"rope_scaling": {"factor": 8.0, "rope_type": "linear"},
			"sliding_window": 1024
		},
		"vision_config": {"model_type": "siglip_vision_model", "hidden_size": 1152}
	}`))
	if err != nil {
		t.Fatalf("Parse(gemma-3-4b-it shape): %v", err)
	}
	if cfg.VocabSize != 262208 || cfg.NumAttentionHeads != 8 || cfg.NumKeyValueHeads != 4 || cfg.HeadDim != 256 || cfg.MaxPositionEmbeddings != 131072 {
		t.Fatalf("gemma3 defaults = vocab=%d heads=%d kv=%d hd=%d maxPos=%d, want 262208/8/4/256/131072",
			cfg.VocabSize, cfg.NumAttentionHeads, cfg.NumKeyValueHeads, cfg.HeadDim, cfg.MaxPositionEmbeddings)
	}
	if cfg.Layers[0].RoPE.Type != "default" || cfg.Layers[0].RoPE.Theta != 10000.0 || cfg.Layers[0].SlidingWindow != 1024 {
		t.Fatalf("layer 0 (sliding) = %+v", cfg.Layers[0])
	}
	if cfg.Layers[5].RoPE.Type != "linear" || cfg.Layers[5].RoPE.Factor != 8.0 || cfg.Layers[5].RoPE.Theta != 1000000.0 || cfg.Layers[5].SlidingWindow != 0 {
		t.Fatalf("layer 5 (full) = %+v", cfg.Layers[5])
	}

	// 2. Synthetic checkpoint verifying linear RoPE scaling behavior on full_attention
	// and language_model.model.* prefix + ignored vision_tower.* tensors.
	rng := rand.New(rand.NewPCG(301, 402))
	vocab, hidden, inter, nHeads, nKV, headDim := 16, 8, 16, 2, 1, 4
	qDim, kvDim := nHeads*headDim, nKV*headDim

	makeCfg := func(ropeScaling string) string {
		return `{
			"architectures": ["Gemma3ForConditionalGeneration"],
			"model_type": "gemma3",
			"text_config": {
				"model_type": "gemma3_text",
				"vocab_size": 16, "hidden_size": 8, "intermediate_size": 16,
				"num_hidden_layers": 2, "num_attention_heads": 2, "num_key_value_heads": 1, "head_dim": 4,
				"sliding_window": 2, "layer_types": ["sliding_attention", "full_attention"],
				"rope_scaling": ` + ropeScaling + `
			},
			"vision_config": {"model_type": "siglip_vision_model", "hidden_size": 8}
		}`
	}

	tensors := []c6SynthTensor{
		{"language_model.model.embed_tokens.weight", []int{vocab, hidden}, randF32(rng, vocab*hidden, 0, 0.3)},
		{"vision_tower.vision_model.embeddings.patch_embedding.weight", []int{4, 3, 2, 2}, randF32(rng, 48, 0, 0.1)},
		{"language_model.model.norm.weight", []int{hidden}, randF32(rng, hidden, 0.1, 0.2)},
	}
	for l := range 2 {
		p := "language_model.model.layers." + strconv.Itoa(l) + "."
		tensors = append(tensors,
			c6SynthTensor{p + "input_layernorm.weight", []int{hidden}, randF32(rng, hidden, 0.1, 0.2)},
			c6SynthTensor{p + "post_attention_layernorm.weight", []int{hidden}, randF32(rng, hidden, 0.1, 0.2)},
			c6SynthTensor{p + "pre_feedforward_layernorm.weight", []int{hidden}, randF32(rng, hidden, 0.1, 0.2)},
			c6SynthTensor{p + "post_feedforward_layernorm.weight", []int{hidden}, randF32(rng, hidden, 0.1, 0.2)},
			c6SynthTensor{p + "self_attn.q_proj.weight", []int{qDim, hidden}, randF32(rng, qDim*hidden, 0, 0.3)},
			c6SynthTensor{p + "self_attn.k_proj.weight", []int{kvDim, hidden}, randF32(rng, kvDim*hidden, 0, 0.3)},
			c6SynthTensor{p + "self_attn.v_proj.weight", []int{kvDim, hidden}, randF32(rng, kvDim*hidden, 0, 0.3)},
			c6SynthTensor{p + "self_attn.o_proj.weight", []int{hidden, qDim}, randF32(rng, hidden*qDim, 0, 0.3)},
			c6SynthTensor{p + "self_attn.q_norm.weight", []int{headDim}, randF32(rng, headDim, 0.1, 0.2)},
			c6SynthTensor{p + "self_attn.k_norm.weight", []int{headDim}, randF32(rng, headDim, 0.1, 0.2)},
			c6SynthTensor{p + "mlp.gate_proj.weight", []int{inter, hidden}, randF32(rng, inter*hidden, 0, 0.3)},
			c6SynthTensor{p + "mlp.up_proj.weight", []int{inter, hidden}, randF32(rng, inter*hidden, 0, 0.3)},
			c6SynthTensor{p + "mlp.down_proj.weight", []int{hidden, inter}, randF32(rng, hidden*inter, 0, 0.3)},
		)
	}

	dirLin := t.TempDir()
	writeC6SynthCheckpoint(t, dirLin, makeCfg(`{"rope_type": "linear", "factor": 8.0}`), tensors)
	dirDef := t.TempDir()
	writeC6SynthCheckpoint(t, dirDef, makeCfg(`null`), tensors)

	mLin, err := Load(dirLin)
	if err != nil {
		t.Fatalf("Load(gemma3 linear): %v", err)
	}
	defer mLin.Close()
	mDef, err := Load(dirDef)
	if err != nil {
		t.Fatalf("Load(gemma3 default): %v", err)
	}
	defer mDef.Close()

	// Check exact invFreq ratio on layer 1 (full_attention): linear divides invFreq by factor=8.0,
	// while layer 0 (sliding_attention) is unchanged.
	for i := range mLin.layers[0].invFreq {
		if mLin.layers[0].invFreq[i] != mDef.layers[0].invFreq[i] {
			t.Fatalf("sliding layer invFreq[%d] changed under rope_scaling: got %g want %g",
				i, mLin.layers[0].invFreq[i], mDef.layers[0].invFreq[i])
		}
	}
	for i := range mLin.layers[1].invFreq {
		want := mDef.layers[1].invFreq[i] / 8.0
		if math.Abs(mLin.layers[1].invFreq[i]-want) > 1e-15 {
			t.Fatalf("full layer invFreq[%d] = %g, want %g", i, mLin.layers[1].invFreq[i], want)
		}
	}

	prompt := []int{1, 3, 5, 7, 9}
	gotLin, err := mLin.LastLogits(prompt)
	if err != nil {
		t.Fatal(err)
	}
	gotDef, err := mDef.LastLogits(prompt)
	if err != nil {
		t.Fatal(err)
	}
	if maxAbsDiff(gotLin, gotDef) < 1e-4 {
		t.Fatalf("linear RoPE scaling factor=8.0 did not affect full_attention logits: max_abs=%.3e", maxAbsDiff(gotLin, gotDef))
	}
}

// TestLoadFixGraniteMoeHybridNoPE verifies that granitemoehybrid accepts
// position_embedding_type="nope", disables RoPE on attention layers identically
// to position_embedding_type=null, and differs from position_embedding_type="rope".
func TestLoadFixGraniteMoeHybridNoPE(t *testing.T) {
	t.Parallel()
	rng := rand.New(rand.NewPCG(401, 502))
	vocab, hidden, inter, sharedInter := 16, 8, 8, 12
	nHeads, nKV, headDim := 2, 1, 4
	nExp := 4
	mHeads, mHeadDim, mGroups, mState, mConv := 4, 4, 1, 4, 3
	dInner := mHeads * mHeadDim
	convDim := dInner + 2*mGroups*mState
	projDim := dInner + convDim + mHeads

	makeCfg := func(posType string) string {
		return `{
			"architectures": ["GraniteMoeHybridForCausalLM"],
			"model_type": "granitemoehybrid",
			"vocab_size": 16, "hidden_size": 8, "intermediate_size": 8,
			"shared_intermediate_size": 12, "num_hidden_layers": 2,
			"num_attention_heads": 2, "num_key_value_heads": 1,
			"num_local_experts": 4, "num_experts_per_tok": 2,
			"layer_types": ["mamba", "attention"],
			"mamba_n_heads": 4, "mamba_d_head": 4, "mamba_d_state": 4,
			"mamba_expand": 2, "mamba_n_groups": 1, "mamba_d_conv": 3,
			"mamba_conv_bias": true, "mamba_proj_bias": false, "mamba_chunk_size": 8,
			"embedding_multiplier": 2.0, "attention_multiplier": 0.5,
			"residual_multiplier": 0.5, "logits_scaling": 2.0,
			"rms_norm_eps": 1e-5, "rope_theta": 10000,
			"position_embedding_type": ` + posType + `,
			"tie_word_embeddings": true
		}`
	}

	moeAndShared := func(p string) []c6SynthTensor {
		return []c6SynthTensor{
			{p + "input_layernorm.weight", []int{hidden}, randF32(rng, hidden, 1.0, 0.1)},
			{p + "post_attention_layernorm.weight", []int{hidden}, randF32(rng, hidden, 1.0, 0.1)},
			{p + "block_sparse_moe.router.layer.weight", []int{nExp, hidden}, randF32(rng, nExp*hidden, 0, 0.3)},
			{p + "block_sparse_moe.input_linear.weight", []int{nExp, 2 * inter, hidden}, randF32(rng, nExp*2*inter*hidden, 0, 0.25)},
			{p + "block_sparse_moe.output_linear.weight", []int{nExp, hidden, inter}, randF32(rng, nExp*hidden*inter, 0, 0.25)},
			{p + "shared_mlp.input_linear.weight", []int{2 * sharedInter, hidden}, randF32(rng, 2*sharedInter*hidden, 0, 0.25)},
			{p + "shared_mlp.output_linear.weight", []int{hidden, sharedInter}, randF32(rng, hidden*sharedInter, 0, 0.25)},
		}
	}

	tensors := []c6SynthTensor{
		{"model.embed_tokens.weight", []int{vocab, hidden}, randF32(rng, vocab*hidden, 0, 0.3)},
		{"model.norm.weight", []int{hidden}, randF32(rng, hidden, 1.0, 0.1)},
		// Layer 0: mamba
		{"model.layers.0.mamba.in_proj.weight", []int{projDim, hidden}, randF32(rng, projDim*hidden, 0, 0.25)},
		{"model.layers.0.mamba.conv1d.weight", []int{convDim, 1, mConv}, randF32(rng, convDim*mConv, 0, 0.25)},
		{"model.layers.0.mamba.conv1d.bias", []int{convDim}, randF32(rng, convDim, 0, 0.1)},
		{"model.layers.0.mamba.A_log", []int{mHeads}, randF32(rng, mHeads, 0, 0.5)},
		{"model.layers.0.mamba.D", []int{mHeads}, randF32(rng, mHeads, 1.0, 0.1)},
		{"model.layers.0.mamba.dt_bias", []int{mHeads}, randF32(rng, mHeads, 0, 0.1)},
		{"model.layers.0.mamba.norm.weight", []int{dInner}, randF32(rng, dInner, 1.0, 0.1)},
		{"model.layers.0.mamba.out_proj.weight", []int{hidden, dInner}, randF32(rng, hidden*dInner, 0, 0.25)},
		// Layer 1: attention
		{"model.layers.1.self_attn.q_proj.weight", []int{nHeads * headDim, hidden}, randF32(rng, nHeads*headDim*hidden, 0, 0.3)},
		{"model.layers.1.self_attn.k_proj.weight", []int{nKV * headDim, hidden}, randF32(rng, nKV*headDim*hidden, 0, 0.3)},
		{"model.layers.1.self_attn.v_proj.weight", []int{nKV * headDim, hidden}, randF32(rng, nKV*headDim*hidden, 0, 0.3)},
		{"model.layers.1.self_attn.o_proj.weight", []int{hidden, nHeads * headDim}, randF32(rng, hidden*nHeads*headDim, 0, 0.3)},
	}
	tensors = append(tensors, moeAndShared("model.layers.0.")...)
	tensors = append(tensors, moeAndShared("model.layers.1.")...)

	dirNoPE := t.TempDir()
	writeC6SynthCheckpoint(t, dirNoPE, makeCfg(`"nope"`), tensors)
	dirNull := t.TempDir()
	writeC6SynthCheckpoint(t, dirNull, makeCfg(`null`), tensors)
	dirRoPE := t.TempDir()
	writeC6SynthCheckpoint(t, dirRoPE, makeCfg(`"rope"`), tensors)

	mNoPE, err := Load(dirNoPE)
	if err != nil {
		t.Fatalf("Load(granitemoehybrid nope): %v", err)
	}
	defer mNoPE.Close()
	mNull, err := Load(dirNull)
	if err != nil {
		t.Fatalf("Load(granitemoehybrid null): %v", err)
	}
	defer mNull.Close()
	mRoPE, err := Load(dirRoPE)
	if err != nil {
		t.Fatalf("Load(granitemoehybrid rope): %v", err)
	}
	defer mRoPE.Close()

	prompt := []int{1, 4, 7, 11}
	gotNoPE, err := mNoPE.LastLogits(prompt)
	if err != nil {
		t.Fatal(err)
	}
	gotNull, err := mNull.LastLogits(prompt)
	if err != nil {
		t.Fatal(err)
	}
	gotRoPE, err := mRoPE.LastLogits(prompt)
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(gotNoPE, gotNull) {
		t.Fatalf("nope logits differ from null logits: max_abs=%.3e", maxAbsDiff(gotNoPE, gotNull))
	}
	if maxAbsDiff(gotNoPE, gotRoPE) < 1e-4 {
		t.Fatalf("nope logits matched rope logits (NoPE not distinguished): max_abs=%.3e", maxAbsDiff(gotNoPE, gotRoPE))
	}
}

// TestLoadFixMistral3Wrapper verifies that a mistral3 VL wrapper unwraps its
// ministral3 text_config and language_model.model.* tensor prefix, ignores
// vision_tower.* weights, and matches an unwrapped ministral3 checkpoint bit-for-bit.
func TestLoadFixMistral3Wrapper(t *testing.T) {
	t.Parallel()
	rng := rand.New(rand.NewPCG(501, 602))
	vocab, hidden, inter, nHeads, nKV, headDim := 16, 8, 16, 2, 1, 4
	qDim, kvDim := nHeads*headDim, nKV*headDim

	textCfg := `{
		"model_type": "ministral3",
		"vocab_size": 16, "hidden_size": 8, "intermediate_size": 16,
		"num_hidden_layers": 1, "num_attention_heads": 2, "num_key_value_heads": 1,
		"head_dim": 4, "max_position_embeddings": 64, "rms_norm_eps": 1e-5,
		"rope_parameters": {
			"beta_fast": 32.0, "beta_slow": 1.0, "factor": 4.0,
			"llama_4_scaling_beta": 0.1, "mscale": 1.0, "mscale_all_dim": 1.0,
			"original_max_position_embeddings": 16, "rope_theta": 1000000.0,
			"rope_type": "yarn", "type": "yarn"
		},
		"sliding_window": null, "tie_word_embeddings": true
	}`
	wrapCfg := `{
		"architectures": ["Mistral3ForConditionalGeneration"],
		"model_type": "mistral3",
		"image_token_index": 10,
		"projector_hidden_act": "gelu",
		"spatial_merge_size": 2,
		"text_config": ` + textCfg + `,
		"vision_config": {"model_type": "pixtral", "hidden_size": 8, "patch_size": 2}
	}`

	baseTensors := []c6SynthTensor{
		{"model.embed_tokens.weight", []int{vocab, hidden}, randF32(rng, vocab*hidden, 0, 0.3)},
		{"model.layers.0.input_layernorm.weight", []int{hidden}, randF32(rng, hidden, 1.0, 0.1)},
		{"model.layers.0.self_attn.q_proj.weight", []int{qDim, hidden}, randF32(rng, qDim*hidden, 0, 0.3)},
		{"model.layers.0.self_attn.k_proj.weight", []int{kvDim, hidden}, randF32(rng, kvDim*hidden, 0, 0.3)},
		{"model.layers.0.self_attn.v_proj.weight", []int{kvDim, hidden}, randF32(rng, kvDim*hidden, 0, 0.3)},
		{"model.layers.0.self_attn.o_proj.weight", []int{hidden, qDim}, randF32(rng, hidden*qDim, 0, 0.3)},
		{"model.layers.0.post_attention_layernorm.weight", []int{hidden}, randF32(rng, hidden, 1.0, 0.1)},
		{"model.layers.0.mlp.gate_proj.weight", []int{inter, hidden}, randF32(rng, inter*hidden, 0, 0.3)},
		{"model.layers.0.mlp.up_proj.weight", []int{inter, hidden}, randF32(rng, inter*hidden, 0, 0.3)},
		{"model.layers.0.mlp.down_proj.weight", []int{hidden, inter}, randF32(rng, hidden*inter, 0, 0.3)},
		{"model.norm.weight", []int{hidden}, randF32(rng, hidden, 1.0, 0.1)},
	}
	wrappedTensors := make([]c6SynthTensor, 0, len(baseTensors)+1)
	for _, ts := range baseTensors {
		wrappedTensors = append(wrappedTensors, c6SynthTensor{
			name:  "language_model." + ts.name,
			shape: ts.shape,
			data:  ts.data,
		})
	}
	wrappedTensors = append(wrappedTensors, c6SynthTensor{
		name:  "vision_tower.patch_conv.weight",
		shape: []int{4, 3, 2, 2},
		data:  randF32(rng, 48, 0, 0.1),
	})

	dirPlain := t.TempDir()
	writeC6SynthCheckpoint(t, dirPlain, textCfg, baseTensors)
	dirWrap := t.TempDir()
	writeC6SynthCheckpoint(t, dirWrap, wrapCfg, wrappedTensors)

	mPlain, err := Load(dirPlain)
	if err != nil {
		t.Fatalf("Load(ministral3 plain): %v", err)
	}
	defer mPlain.Close()
	mWrap, err := Load(dirWrap)
	if err != nil {
		t.Fatalf("Load(mistral3 wrapper): %v", err)
	}
	defer mWrap.Close()

	prompt := []int{2, 5, 8, 12}
	gotPlain, err := mPlain.LastLogits(prompt)
	if err != nil {
		t.Fatal(err)
	}
	gotWrap, err := mWrap.LastLogits(prompt)
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(gotPlain, gotWrap) {
		t.Fatalf("mistral3 wrapper logits differ from plain ministral3: max_abs=%.3e", maxAbsDiff(gotPlain, gotWrap))
	}
}

// TestLoadFixCohere2PositionEmbeddingType verifies that cohere2 accepts
// position_embedding_type="rope_gptj" (as shipped in command-r7b), matches a
// config omitting the key bit-for-bit, applies pairwise RoPE on sliding layers,
// and leaves global layers NoPE.
func TestLoadFixCohere2PositionEmbeddingType(t *testing.T) {
	t.Parallel()
	rng := rand.New(rand.NewPCG(601, 702))
	vocab, hidden, inter, nHeads, nKV, headDim := 16, 8, 16, 2, 1, 4
	qDim, kvDim := nHeads*headDim, nKV*headDim

	makeCfg := func(extra string) string {
		return `{
			"architectures": ["Cohere2ForCausalLM"],
			"model_type": "cohere2",
			"vocab_size": 16, "hidden_size": 8, "intermediate_size": 16,
			"num_hidden_layers": 4, "num_attention_heads": 2, "num_key_value_heads": 1,
			"head_dim": 4, "layer_norm_eps": 1e-5, "logit_scale": 0.25,
			"max_position_embeddings": 64, "rope_theta": 50000,
			"sliding_window": 2, "sliding_window_pattern": 4,
			"attention_bias": false` + extra + `
		}`
	}
	tensors := []c6SynthTensor{
		{"model.embed_tokens.weight", []int{vocab, hidden}, randF32(rng, vocab*hidden, 0, 0.3)},
		{"model.norm.weight", []int{hidden}, randF32(rng, hidden, 1.0, 0.1)},
	}
	for l := range 4 {
		p := "model.layers." + strconv.Itoa(l) + "."
		tensors = append(tensors,
			c6SynthTensor{p + "input_layernorm.weight", []int{hidden}, randF32(rng, hidden, 1.0, 0.1)},
			c6SynthTensor{p + "self_attn.q_proj.weight", []int{qDim, hidden}, randF32(rng, qDim*hidden, 0, 0.3)},
			c6SynthTensor{p + "self_attn.k_proj.weight", []int{kvDim, hidden}, randF32(rng, kvDim*hidden, 0, 0.3)},
			c6SynthTensor{p + "self_attn.v_proj.weight", []int{kvDim, hidden}, randF32(rng, kvDim*hidden, 0, 0.3)},
			c6SynthTensor{p + "self_attn.o_proj.weight", []int{hidden, qDim}, randF32(rng, hidden*qDim, 0, 0.3)},
			c6SynthTensor{p + "mlp.gate_proj.weight", []int{inter, hidden}, randF32(rng, inter*hidden, 0, 0.3)},
			c6SynthTensor{p + "mlp.up_proj.weight", []int{inter, hidden}, randF32(rng, inter*hidden, 0, 0.3)},
			c6SynthTensor{p + "mlp.down_proj.weight", []int{hidden, inter}, randF32(rng, hidden*inter, 0, 0.3)},
		)
	}

	dirWith := t.TempDir()
	writeC6SynthCheckpoint(t, dirWith, makeCfg(`, "position_embedding_type": "rope_gptj"`), tensors)
	dirPlain := t.TempDir()
	writeC6SynthCheckpoint(t, dirPlain, makeCfg(""), tensors)

	mWith, err := Load(dirWith)
	if err != nil {
		t.Fatalf("Load(cohere2 rope_gptj): %v", err)
	}
	defer mWith.Close()
	mPlain, err := Load(dirPlain)
	if err != nil {
		t.Fatalf("Load(cohere2 plain): %v", err)
	}
	defer mPlain.Close()

	// Verify layer pattern: layers 0..2 are sliding with pairwise RoPE, layer 3 is full NoPE.
	for l := range 4 {
		wantRoPE := l < 3
		if mWith.layers[l].useRoPE != wantRoPE {
			t.Errorf("layer %d useRoPE = %v, want %v", l, mWith.layers[l].useRoPE, wantRoPE)
		}
		if wantRoPE && mWith.layers[l].mropeLayout != config.MRoPEPairwise {
			t.Errorf("layer %d mropeLayout = %v, want MRoPEPairwise", l, mWith.layers[l].mropeLayout)
		}
	}

	prompt := []int{1, 3, 5, 7}
	gotWith, err := mWith.LastLogits(prompt)
	if err != nil {
		t.Fatal(err)
	}
	gotPlain, err := mPlain.LastLogits(prompt)
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(gotWith, gotPlain) {
		t.Fatalf("cohere2 rope_gptj logits differ from plain cohere2: max_abs=%.3e", maxAbsDiff(gotWith, gotPlain))
	}

	// Unsupported position_embedding_type on cohere2 must still fail.
	if _, err := config.Parse([]byte(makeCfg(`, "position_embedding_type": "alibi"`))); err == nil {
		t.Fatal("cohere2 accepted unsupported position_embedding_type=alibi, want error")
	}
}

// TestLoadReleasedCheckpointHeadersOptIn validates config parsing, sharded
// index resolution, and every tensor name/shape in Load() against header-only
// checkpoint directories (config.json, model.safetensors.index.json, TENSORS.txt)
// when REFFORWARD_HEADER_CHECKPOINTS_DIR is set.
func TestLoadReleasedCheckpointHeadersOptIn(t *testing.T) {
	root := os.Getenv("REFFORWARD_HEADER_CHECKPOINTS_DIR")
	if root == "" {
		t.Skip("REFFORWARD_HEADER_CHECKPOINTS_DIR not set")
	}
	entries, err := os.ReadDir(root)
	if err != nil {
		t.Fatalf("read %s: %v", root, err)
	}
	for _, ent := range entries {
		if !ent.IsDir() {
			continue
		}
		name := ent.Name()
		t.Run(name, func(t *testing.T) {
			srcDir := filepath.Join(root, name)
			stubDir := t.TempDir()

			for _, fn := range []string{"config.json", "model.safetensors.index.json"} {
				raw, err := os.ReadFile(filepath.Join(srcDir, fn))
				if err != nil {
					t.Fatalf("read %s: %v", fn, err)
				}
				if err := os.WriteFile(filepath.Join(stubDir, fn), raw, 0o644); err != nil {
					t.Fatalf("write %s: %v", fn, err)
				}
			}

			tensorsTxt, err := os.ReadFile(filepath.Join(srcDir, "TENSORS.txt"))
			if err != nil {
				t.Fatalf("read TENSORS.txt: %v", err)
			}
			writeSparseStubShards(t, stubDir, string(tensorsTxt))

			m, err := Load(stubDir)
			if err != nil {
				t.Fatalf("Load(%s header stub): %v", name, err)
			}
			defer m.Close()
		})
	}
}

func writeSparseStubShards(t *testing.T, dir, tensorsTxt string) {
	t.Helper()
	type spec struct {
		name  string
		dtype string
		shape []int
		bytes uint64
	}
	shards := make(map[string][]spec)
	var curShard string
	for line := range strings.SplitSeq(tensorsTxt, "\n") {
		line = strings.TrimSpace(line)
		if line == "" {
			continue
		}
		if strings.HasPrefix(line, "# ") {
			fields := strings.Fields(line[2:])
			if len(fields) == 0 {
				t.Fatalf("malformed shard header line: %q", line)
			}
			curShard = fields[0]
			continue
		}
		fields := strings.Fields(line)
		if len(fields) < 3 {
			t.Fatalf("malformed tensor line: %q", line)
		}
		tName := fields[0]
		dtype := fields[1]
		shapeStr := strings.Join(fields[2:], "")
		shapeStr = strings.TrimPrefix(shapeStr, "[")
		shapeStr = strings.TrimSuffix(shapeStr, "]")
		var shape []int
		elems := uint64(1)
		if shapeStr != "" {
			for part := range strings.SplitSeq(shapeStr, ",") {
				d, err := strconv.Atoi(strings.TrimSpace(part))
				if err != nil {
					t.Fatalf("parse shape %q in %q: %v", shapeStr, line, err)
				}
				shape = append(shape, d)
				elems *= uint64(d)
			}
		}
		var elemBytes uint64
		switch dtype {
		case "F64", "I64", "U64":
			elemBytes = 8
		case "F32", "I32", "U32":
			elemBytes = 4
		case "BF16", "F16", "I16", "U16":
			elemBytes = 2
		case "I8", "U8", "BOOL":
			elemBytes = 1
		default:
			t.Fatalf("unknown dtype %q in %q", dtype, line)
		}
		shards[curShard] = append(shards[curShard], spec{
			name:  tName,
			dtype: dtype,
			shape: shape,
			bytes: elems * elemBytes,
		})
	}

	for shardName, list := range shards {
		hdr := make(map[string]any, len(list)+1)
		hdr["__metadata__"] = map[string]string{"format": "pt"}
		var maxBytes uint64
		for _, sp := range list {
			// Share offset 0 across tensors so sparse payload needs only maxBytes.
			hdr[sp.name] = map[string]any{
				"dtype":        sp.dtype,
				"shape":        sp.shape,
				"data_offsets": []uint64{0, sp.bytes},
			}
			if sp.bytes > maxBytes {
				maxBytes = sp.bytes
			}
		}
		hdrBytes, err := json.Marshal(hdr)
		if err != nil {
			t.Fatalf("marshal stub header %s: %v", shardName, err)
		}
		f, err := os.Create(filepath.Join(dir, shardName))
		if err != nil {
			t.Fatalf("create %s: %v", shardName, err)
		}
		var lenBuf [8]byte
		binary.LittleEndian.PutUint64(lenBuf[:], uint64(len(hdrBytes)))
		if _, err := f.Write(lenBuf[:]); err != nil {
			_ = f.Close()
			t.Fatal(err)
		}
		if _, err := f.Write(hdrBytes); err != nil {
			_ = f.Close()
			t.Fatal(err)
		}
		totalSize := int64(8) + int64(len(hdrBytes)) + int64(maxBytes)
		if err := f.Truncate(totalSize); err != nil {
			_ = f.Close()
			t.Fatalf("truncate %s to %d: %v", shardName, totalSize, err)
		}
		if err := f.Close(); err != nil {
			t.Fatal(err)
		}
	}
}
