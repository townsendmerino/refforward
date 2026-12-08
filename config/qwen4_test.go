package config

import (
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
)

// qwen4Small is a qwen4_moe_text config that names the sizes and the PLE keys a
// small table needs; every other key takes Qwen4MoeTextConfig's default.
func qwen4Small(extra string) []byte {
	return fmt.Appendf(nil,
		`{"model_type":"qwen4_moe_text","vocab_size":256,"hidden_size":64,"num_hidden_layers":4,"num_attention_heads":4%s}`, extra)
}

// TestParseQwen4ClassDefaults checks a config naming only model_type against
// Qwen4MoeTextConfig's class defaults (docs/anchors.md, "C14 qwen4_moe").
func TestParseQwen4ClassDefaults(t *testing.T) {
	t.Parallel()
	cfg, err := Parse([]byte(`{"model_type":"qwen4_moe_text"}`))
	if err != nil {
		t.Fatalf("Parse: %v", err)
	}
	if cfg.ModelType != "qwen4_moe" || cfg.VocabSize != 248320 || cfg.HiddenSize != 2048 || cfg.NumHiddenLayers != 40 ||
		cfg.NumAttentionHeads != 16 || cfg.NumKeyValueHeads != 2 || cfg.HeadDim != 256 || cfg.MaxPositionEmbeddings != 32768 {
		t.Errorf("sizes: %+v", cfg)
	}
	if cfg.RMSNormEps != 1e-6 || cfg.NormKind != NormRMSAddOne || cfg.TieWordEmbeddings || cfg.AttentionBias ||
		cfg.HiddenAct != ActSiLU || cfg.QKNorm != QKNormPerHead || !cfg.AttnOutputGate || !cfg.AttnGateFusedInQ || cfg.AttnGateAct != AttnGateSigmoid {
		t.Errorf("norm/attention settings: %+v", cfg)
	}
	if cfg.AttentionScale != 1.0/16 || cfg.EmbeddingMultiplier != 1 || cfg.ResidualMultiplier != 1 || cfg.LogitsScaling != 1 || cfg.LogitScale != 1 {
		t.Errorf("scalars: %+v", cfg)
	}
	if cfg.RopeTheta != 1e4 || cfg.RopeType != "default" {
		t.Errorf("rope: theta=%g type=%q", cfg.RopeTheta, cfg.RopeType)
	}
	wantDN := DeltaNetConfig{ConvKernelDim: 4, KeyHeadDim: 128, ValueHeadDim: 128, NumKeyHeads: 16, NumValueHeads: 32, NormEps: 1e-6}
	if cfg.DeltaNet != wantDN {
		t.Errorf("DeltaNet = %+v, want %+v", cfg.DeltaNet, wantDN)
	}
	wantMoE := MoEConfig{NumExperts: 512, NumExpertsPerTok: 10, IntermediateSize: 512, Router: RouterSoftmax, NormTopKProb: true,
		RoutedScalingFactor: 1, SharedExpertIntermediate: 512, SharedExpertGated: true}
	if cfg.MoE != wantMoE {
		t.Errorf("MoE = %+v, want %+v", cfg.MoE, wantMoE)
	}
	q := cfg.Qwen4
	if !q.Enabled() || q.HCCount != 4 || q.HCLowRank != 320 || q.PLEEmbedDim != 2048 || q.PLEConvKernel != 4 || q.NGramSize != 3 ||
		q.HeadsPerNGram != 8 || q.NGramVocabBase != 20_000_000 || q.NGramVocabDivisor != 128 || q.Seed != 1234 ||
		q.IndexerHeads != 4 || q.IndexerHeadDim != 256 || q.IndexerBudget != 2048 || q.IndexerCompressRatio != 4 || q.LinearGateSigmoid {
		t.Errorf("Qwen4 = %+v", q)
	}
	// Default layer pattern: indexed attention on every 4th layer; no PLE layers.
	for i, lc := range cfg.Layers {
		indexed := (i+1)%4 == 0
		if lc.IsDeltaNet == indexed || lc.UseRoPE != indexed || !lc.IsMoE || q.PLELayerIndex[i] != -1 ||
			lc.NumAttentionHeads != 16 || lc.NumKeyValueHeads != 2 || lc.HeadDim != 256 {
			t.Errorf("layer %d: %+v ple=%d", i, lc, q.PLELayerIndex[i])
		}
		// Without rope_parameters the whole head is rotated.
		if indexed && (lc.RoPE.RotaryDim != 256 || lc.RoPE.Theta != 1e4 || lc.RoPE.MRoPELayout != MRoPENone) {
			t.Errorf("layer %d RoPE: %+v", i, lc.RoPE)
		}
	}
}

// TestParseQwen4Fixture checks the committed fixture's config, which sets most
// keys away from their defaults.
func TestParseQwen4Fixture(t *testing.T) {
	t.Parallel()
	data, err := os.ReadFile(filepath.Join("..", "testdata", "qwen4-moe-tiny", "config.json"))
	if err != nil {
		t.Fatal(err)
	}
	cfg, err := Parse(data)
	if err != nil {
		t.Fatalf("Parse: %v", err)
	}
	q := cfg.Qwen4
	if cfg.HeadDim != 32 || cfg.NumKeyValueHeads != 2 || q.HCCount != 4 || q.HCLowRank != 16 || !q.LinearGateSigmoid ||
		q.EOSTokenID != 2 || q.PLEEmbedDim != 64 || q.HeadsPerNGram != 2 || q.NGramVocabBase != 64 || q.NGramVocabDivisor != 16 ||
		q.IndexerHeadDim != 16 || q.IndexerBudget != 8 || q.IndexerCompressRatio != 4 {
		t.Errorf("fixture config: %+v / %+v", cfg, q)
	}
	if !slices.Equal(q.PLELayerIndex, []int{-1, 0, -1, -1}) {
		t.Errorf("PLELayerIndex = %v, want layer 1 only (ple_layer_ids [2])", q.PLELayerIndex)
	}
	// layer_types is three linear layers then "indexed_attention"; partial_rotary_factor 0.25 of head_dim 32.
	for i, lc := range cfg.Layers {
		if lc.IsDeltaNet != (i < 3) {
			t.Errorf("layer %d IsDeltaNet = %v", i, lc.IsDeltaNet)
		}
	}
	if r := cfg.Layers[3].RoPE; r.RotaryDim != 8 || r.Theta != 1e4 {
		t.Errorf("RoPE = %+v, want rotary_dim 8", r)
	}
}

// TestParseQwen4Options checks the keys that change what Parse resolves.
func TestParseQwen4Options(t *testing.T) {
	t.Parallel()
	parse := func(extra string) Llama {
		t.Helper()
		cfg, err := Parse(qwen4Small(extra))
		if err != nil {
			t.Fatalf("Parse %s: %v", extra, err)
		}
		return cfg
	}
	types := func(cfg Llama) string {
		var sb strings.Builder
		for _, lc := range cfg.Layers {
			if lc.IsDeltaNet {
				sb.WriteByte('L')
			} else {
				sb.WriteByte('I')
			}
		}
		return sb.String()
	}

	if got := types(parse("")); got != "LLLI" {
		t.Errorf("default layer types = %s, want LLLI", got)
	}
	if got := types(parse(`,"full_attention_interval":2`)); got != "LILI" {
		t.Errorf("full_attention_interval=2 layer types = %s, want LILI", got)
	}
	// "full_attention" names the indexed attention; an explicit list overrides the interval.
	if got := types(parse(`,"full_attention_interval":2,"layer_types":["full_attention","linear_attention","indexed_attention","linear_attention"]`)); got != "ILIL" {
		t.Errorf("explicit layer types = %s, want ILIL", got)
	}

	// ple_layer_ids are one-indexed, sorted and de-duplicated; the index is the
	// layer's rank among them. ple_embed_dim defaults to hidden_size.
	cfg := parse(`,"layer_types":["linear_attention","linear_attention","linear_attention","indexed_attention"],"ple_layer_ids":[3,1,3],"eos_token_id":[7,2]`)
	if !slices.Equal(cfg.Qwen4.PLELayerIndex, []int{0, -1, 1, -1}) || cfg.Qwen4.EOSTokenID != 7 || cfg.Qwen4.PLEEmbedDim != 64 {
		t.Errorf("PLE: %+v", cfg.Qwen4)
	}
	// 48 is a multiple of the (ngram_size-1)*heads_per_ngram = 16 n-gram heads, and of nothing larger they could be mistaken for.
	if cfg := parse(`,"ple_layer_ids":[1],"eos_token_id":5,"ple_embed_dim":48,"seed":-5`); cfg.Qwen4.EOSTokenID != 5 || cfg.Qwen4.PLEEmbedDim != 48 || cfg.Qwen4.Seed != -5 {
		t.Errorf("PLE: %+v", cfg.Qwen4)
	}

	if cfg := parse(`,"output_gate_type":"sigmoid"`); !cfg.Qwen4.LinearGateSigmoid {
		t.Error("output_gate_type=sigmoid not resolved")
	}
	if cfg := parse(`,"output_gate_type":"silu"`); cfg.Qwen4.LinearGateSigmoid {
		t.Error("output_gate_type=silu resolved as sigmoid")
	}
	if cfg := parse(`,"norm_topk_prob":false,"num_experts":6,"num_experts_per_tok":3`); cfg.MoE.NormTopKProb || cfg.MoE.NumExperts != 6 || cfg.MoE.NumExpertsPerTok != 3 {
		t.Errorf("MoE: %+v", cfg.MoE)
	}
	if cfg := parse(`,"tie_word_embeddings":true,"rms_norm_eps":0.001`); !cfg.TieWordEmbeddings || cfg.RMSNormEps != 1e-3 || cfg.DeltaNet.NormEps != 1e-3 {
		t.Errorf("tie/eps: %+v", cfg)
	}

	// RoPE: rope_parameters, or the top-level keys Hugging Face folds into it.
	if r := parse(`,"head_dim":16,"indexer_head_dim":16,"rope_parameters":{"rope_type":"default","rope_theta":100.0,"partial_rotary_factor":0.5}`).Layers[3].RoPE; r.RotaryDim != 8 || r.Theta != 100 {
		t.Errorf("rope_parameters: %+v", r)
	}
	if r := parse(`,"head_dim":16,"indexer_head_dim":16,"rope_theta":100.0,"partial_rotary_factor":0.5`).Layers[3].RoPE; r.RotaryDim != 8 || r.Theta != 100 {
		t.Errorf("top-level rope keys: %+v", r)
	}
	if r := parse(`,"head_dim":16,"indexer_head_dim":16,"rope_parameters":{"rope_theta":100.0}`).Layers[3].RoPE; r.RotaryDim != 16 || r.Theta != 100 {
		t.Errorf("rope_parameters without a factor: %+v", r)
	}

	// num_mtp_layers 0 or null and an empty mtp_layer_types are the defaults.
	parse(`,"num_mtp_layers":null,"mtp_layer_types":null`)
	parse(`,"num_mtp_layers":0`)
}

// TestParseQwen4Rejections checks every option Parse refuses, by the name in
// its message.
func TestParseQwen4Rejections(t *testing.T) {
	t.Parallel()
	const lin4 = `"layer_types":["linear_attention","linear_attention","linear_attention","linear_attention"]`
	cases := []struct {
		extra string
		want  string
	}{
		{`,"hidden_act":"gelu"`, `unsupported hidden_act "gelu" for qwen4_moe`},
		{`,"attention_bias":true`, "attention_bias=true is not implemented for qwen4_moe"},
		{`,"num_mtp_layers":1`, "num_mtp_layers=1 is not implemented for qwen4_moe"},
		{`,"mtp_num_hidden_layers":2`, "mtp_num_hidden_layers=2 is not implemented for qwen4_moe"},
		{`,"mtp_layer_types":["indexed_attention"]`, "mtp_layer_types is not implemented for qwen4_moe"},
		{`,"mtp":{"layer_types":["full_attention"]}`, "mtp is not implemented for qwen4_moe"},
		{`,"output_gate_type":"relu"`, `unsupported output_gate_type "relu"`},
		{`,"hc_count":1`, "qwen4_moe requires hc_count > 1, got 1"},
		{`,"hc_lowrank":0`, "hc_lowrank must be positive"},
		{`,"num_experts":0`, "num_experts must be positive"},
		{`,"num_experts":4,"num_experts_per_tok":5`, "num_experts_per_tok (5) must be in [1, num_experts=4]"},
		{`,"moe_intermediate_size":0`, "moe_intermediate_size must be positive"},
		{`,"shared_expert_intermediate_size":0`, "shared_expert_intermediate_size must be positive"},
		{`,"layer_types":["linear_attention","sliding_attention","linear_attention","linear_attention"]`, `unsupported qwen4_moe layer type "sliding_attention" at layer 1`},
		{`,"layer_types":["linear_attention"]`, "layer_types length (1) != num_hidden_layers (4)"},
		{`,"full_attention_interval":0`, "full_attention_interval must be positive"},
		{`,"indexer_n_heads":null`, "indexer_n_heads=null is not implemented"},
		{`,"indexer_budget":0`, "indexer_budget must be positive"},
		{`,"indexer_kv_heads":2`, "qwen4_moe requires indexer_kv_heads=1, got 2"},
		{`,"indexer_budget":10`, "indexer_budget (10) must be divisible by indexer_compress_ratio (4)"},
		{`,"indexer_head_dim":64`, "rotary_dim=256, indexer_head_dim=64"},
		{`,"num_key_value_heads":3`, "num_attention_heads (4) must be a positive multiple of num_key_value_heads (3)"},
		{`,"linear_num_key_heads":3,"linear_num_value_heads":4`, "linear_num_value_heads (4) must be a positive multiple of linear_num_key_heads (3)"},
		{`,"linear_conv_kernel_dim":0`, "linear_conv_kernel_dim must be positive"},
		{`,"head_dim":0`, "head_dim must be positive"},
		{`,"rope_scaling":{"type":"yarn","factor":2.0}`, "rope_scaling is not implemented for qwen4_moe"},
		{`,"rope_parameters":{"rope_type":"yarn","factor":2.0}`, `rope_parameters.rope_type="yarn" is not implemented for qwen4_moe`},
		{`,"rope_parameters":{"rope_theta":0}`, "rope_theta must be positive"},
		{`,"rope_theta":100.0,"rope_parameters":{"rope_theta":50.0}`, "conflicting rope_theta"},
		{`,"rope_parameters":{"partial_rotary_factor":1.5}`, "partial_rotary_factor must be in (0, 1]"},
		{`,"head_dim":18,"rope_parameters":{"partial_rotary_factor":0.5}`, "yields rotary_dim=9, which must be positive and even"},
		{`,"partial_rotary_factor":0.5,"rope_parameters":{"partial_rotary_factor":0.25}`, "conflicting partial_rotary_factor"},
		{`,"rms_norm_eps":-1`, "rms_norm_eps must be finite and non-negative"},
		// PLE
		{`,"ple_layer_ids":[1]`, "eos_token_id must be set when qwen4_moe ple_layer_ids is not empty"},
		{`,"ple_layer_ids":[1],"eos_token_id":[]`, "eos_token_id must be set"},
		{`,"ple_layer_ids":[1],"eos_token_id":"</s>"`, "eos_token_id: want an integer or a list of integers"},
		{`,"ple_layer_ids":[0],"eos_token_id":2`, "ple_layer_ids must hold one-indexed layer ids in [1, 4], got 0"},
		{`,"ple_layer_ids":[5],"eos_token_id":2`, "ple_layer_ids must hold one-indexed layer ids in [1, 4], got 5"},
		{`,"ple_layer_ids":[4],"eos_token_id":2`, "PLE is only supported on linear_attention layers, got ple_layer_ids entry 4 on a indexed_attention layer"},
		{`,` + lin4 + `,"ple_layer_ids":[1],"eos_token_id":2,"ple_embed_dim":40`, "ple_embed_dim (40) must be a positive multiple"},
		{`,` + lin4 + `,"ple_layer_ids":[1],"eos_token_id":2,"ngram_size":1`, "must be a positive multiple of the n-gram head count"},
		{`,` + lin4 + `,"ple_layer_ids":[1],"eos_token_id":2,"heads_per_ngram":0`, "must be a positive multiple of the n-gram head count"},
		{`,` + lin4 + `,"ple_layer_ids":[1],"eos_token_id":2,"ngram_vocab_size_base":0`, "ngram_vocab_size_base must be positive"},
		{`,"make_ngram_vocab_size_divisible_by":0`, "make_ngram_vocab_size_divisible_by must be positive"},
		{`,"ple_conv_kernel_size":0`, "ple_conv_kernel_size must be positive"},
	}
	for _, tc := range cases {
		_, err := Parse(qwen4Small(tc.extra))
		if err == nil || !strings.Contains(err.Error(), tc.want) {
			t.Errorf("%s: err = %v, want it to contain %q", tc.extra, err, tc.want)
		}
	}

	// The multimodal wrapper is refused by name, not read as its text decoder.
	_, err := Parse([]byte(`{"model_type":"qwen4_moe","text_config":{"model_type":"qwen4_moe_text"},"vision_config":{}}`))
	if err == nil || !strings.Contains(err.Error(), "qwen4_moe multimodal wrapper config is not implemented") {
		t.Errorf("wrapper: err = %v", err)
	}
}

// TestQwen4OnlyKeysRefusedElsewhere checks that every other family refuses the
// keys only Qwen4MoeTextConfig defines, at the top level and inside a wrapper's
// text_config.
func TestQwen4OnlyKeysRefusedElsewhere(t *testing.T) {
	t.Parallel()
	for _, key := range qwen4OnlyKeys {
		for _, mt := range []string{"llama", "qwen3_5_moe_text", "qwen3_next"} {
			data := fmt.Appendf(nil, `{"model_type":%q,"vocab_size":256,"hidden_size":64,"intermediate_size":96,"num_hidden_layers":4,"num_attention_heads":4,%q:1}`, mt, key)
			_, err := Parse(data)
			want := key + " is only implemented for qwen4_moe"
			if err == nil || !strings.Contains(err.Error(), want) {
				t.Errorf("%s with %s: err = %v, want it to contain %q", mt, key, err, want)
			}
		}
	}
	wrapped := []byte(`{"model_type":"qwen3_5_moe","text_config":{"model_type":"qwen3_5_moe_text","vocab_size":256,"hidden_size":64,"num_hidden_layers":4,"num_attention_heads":4,"hc_count":4}}`)
	if _, err := Parse(wrapped); err == nil || !strings.Contains(err.Error(), "hc_count is only implemented for qwen4_moe") {
		t.Errorf("wrapped text_config: err = %v", err)
	}
}
