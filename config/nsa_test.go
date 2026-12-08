package config

import (
	"math"
	"path/filepath"
	"reflect"
	"strings"
	"testing"
)

const nsaKeys = `,"block_size":4,"block_counts":2,"window_size":6`

// TestParseLlamaNSAFixture checks the committed llama-nsa config, which is the
// golden's own config object.
func TestParseLlamaNSAFixture(t *testing.T) {
	t.Parallel()
	cfg, err := LoadFile(filepath.Join("..", "testdata", "llama-nsa-tiny", "config.json"))
	if err != nil {
		t.Fatalf("LoadFile: %v", err)
	}
	if cfg.NSA != (NSAConfig{BlockSize: 4, BlockCounts: 2, WindowSize: 6}) || !cfg.NSA.Enabled() {
		t.Errorf("NSA = %+v", cfg.NSA)
	}
	if cfg.ModelType != "llama-nsa" || cfg.HiddenSize != 64 || cfg.IntermediateSize != 128 || cfg.NumHiddenLayers != 2 ||
		cfg.NumAttentionHeads != 4 || cfg.NumKeyValueHeads != 2 || cfg.HeadDim != 16 || cfg.VocabSize != 256 ||
		cfg.RMSNormEps != 1e-5 || cfg.RopeTheta != 500000 || cfg.AttentionScale != 0.25 || cfg.HiddenAct != ActSiLU ||
		cfg.TieWordEmbeddings || cfg.AttentionBias || cfg.MLPBias {
		t.Errorf("unexpected fixture config: %+v", cfg)
	}
	for i, lc := range cfg.Layers {
		if !lc.UseRoPE || lc.RoPE.Theta != 500000 || lc.SlidingWindow != 0 || lc.NormPlacement != NormPre {
			t.Errorf("layer %d: %+v", i, lc)
		}
	}
}

// TestParseLlamaNSADefaults checks a config that names only the sizes against
// LlamaNSAConfig's defaults (configuration_llama_nsa.py of zen-E/NSA-1B at
// revision 3dc3694d): block_size 64, block_counts 16, window_size 512, and
// LlamaConfig's defaults for everything else, so that outside the NSA keys the
// config resolves exactly as it does for llama.
func TestParseLlamaNSADefaults(t *testing.T) {
	t.Parallel()
	nsa, err := Parse(c12Minimal("llama-nsa", 4, ""))
	if err != nil {
		t.Fatalf("llama-nsa: %v", err)
	}
	llama, err := Parse(c12Minimal("llama", 4, ""))
	if err != nil {
		t.Fatalf("llama: %v", err)
	}
	if llama.NSA.Enabled() {
		t.Errorf("llama: NSA = %+v, want the zero value", llama.NSA)
	}
	if nsa.NSA != (NSAConfig{BlockSize: 64, BlockCounts: 16, WindowSize: 512}) {
		t.Errorf("llama-nsa: NSA = %+v, want the class defaults 64, 16, 512", nsa.NSA)
	}
	// Spot-check the LlamaConfig defaults before comparing the rest wholesale.
	if nsa.NumKeyValueHeads != 4 || nsa.HeadDim != 8 || nsa.RMSNormEps != 1e-6 || nsa.RopeTheta != 1e4 ||
		nsa.TieWordEmbeddings || nsa.AttentionBias || nsa.HiddenAct != ActSiLU || nsa.QKNorm != QKNormNone ||
		nsa.NormKind != NormRMS || nsa.NormPlacement != NormPre || nsa.AttentionScale != 1/math.Sqrt(8) {
		t.Errorf("llama-nsa defaults: %+v", nsa)
	}
	nsa.ModelType, nsa.NSA = llama.ModelType, llama.NSA
	if !reflect.DeepEqual(nsa, llama) {
		t.Errorf("llama-nsa resolves differently from llama outside the NSA keys:\n got %+v\nwant %+v", nsa, llama)
	}

	for _, tc := range []struct {
		extra string
		want  NSAConfig
	}{
		{nsaKeys, NSAConfig{BlockSize: 4, BlockCounts: 2, WindowSize: 6}},
		{`,"block_size":8`, NSAConfig{BlockSize: 8, BlockCounts: 16, WindowSize: 512}},
		{`,"block_counts":1,"inference_mode":"sparse"`, NSAConfig{BlockSize: 64, BlockCounts: 1, WindowSize: 512}},
		// window_size 0 is the reference's "no sliding branch" (if window_size > 0).
		{`,"window_size":0`, NSAConfig{BlockSize: 64, BlockCounts: 16}},
	} {
		cfg, err := Parse(c12Minimal("llama-nsa", 4, tc.extra))
		if err != nil {
			t.Errorf("%s: %v", tc.extra, err)
			continue
		}
		if cfg.NSA != tc.want || !cfg.NSA.Enabled() {
			t.Errorf("%s: NSA = %+v, want %+v", tc.extra, cfg.NSA, tc.want)
		}
	}
}

// TestParseLlamaNSAReleasedConfig parses the config.json of the released
// checkpoint (zen-E/NSA-1B at revision 3dc3694d), keys as published.
func TestParseLlamaNSAReleasedConfig(t *testing.T) {
	t.Parallel()
	const released = `{
  "architectures": ["LlamaNSAForCausalLM"],
  "attention_bias": false,
  "attention_dropout": 0.0,
  "auto_map": {
    "AutoConfig": "configuration_llama_nsa.LlamaNSAConfig",
    "AutoModelForCausalLM": "modeling_llama_nsa.LlamaNSAForCausalLM"
  },
  "block_counts": 16,
  "block_size": 16,
  "bos_token_id": 128000,
  "eos_token_id": 128001,
  "head_dim": 64,
  "hidden_act": "silu",
  "hidden_size": 2048,
  "initializer_range": 0.02,
  "intermediate_size": 8192,
  "max_position_embeddings": 131072,
  "mlp_bias": false,
  "model_type": "llama-nsa",
  "num_attention_heads": 32,
  "num_hidden_layers": 16,
  "num_key_value_heads": 2,
  "pretraining_tp": 1,
  "rms_norm_eps": 1e-05,
  "rope_scaling": null,
  "rope_theta": 500000.0,
  "tie_word_embeddings": true,
  "torch_dtype": "bfloat16",
  "transformers_version": "4.54.0",
  "use_cache": false,
  "vocab_size": 128256,
  "window_size": 128
}`
	cfg, err := Parse([]byte(released))
	if err != nil {
		t.Fatalf("Parse: %v", err)
	}
	if cfg.NSA != (NSAConfig{BlockSize: 16, BlockCounts: 16, WindowSize: 128}) {
		t.Errorf("NSA = %+v", cfg.NSA)
	}
	if cfg.HiddenSize != 2048 || cfg.NumHiddenLayers != 16 || cfg.NumAttentionHeads != 32 || cfg.NumKeyValueHeads != 2 ||
		cfg.HeadDim != 64 || cfg.RMSNormEps != 1e-5 || cfg.RopeTheta != 500000 || !cfg.TieWordEmbeddings ||
		cfg.AttentionBias || cfg.AttentionScale != 0.125 {
		t.Errorf("unexpected released config: %+v", cfg)
	}
}

// TestParseLlamaNSARejections: the NSA keys are range-checked, the options
// nothing anchors are refused by name, and the NSA keys are refused on every
// other family.
func TestParseLlamaNSARejections(t *testing.T) {
	t.Parallel()
	cases := []struct {
		name      string
		modelType string
		extra     string
		wantSub   string
	}{
		{"null_block_size", "llama-nsa", `,"block_size":null`, "block_size is null"},
		{"null_block_counts", "llama-nsa", `,"block_counts":null`, "block_counts is null"},
		{"null_window_size", "llama-nsa", `,"window_size":null`, "window_size is null"},
		{"zero_block_size", "llama-nsa", `,"block_size":0`, "block_size must be positive"},
		{"zero_block_counts", "llama-nsa", `,"block_counts":0`, "block_counts must be positive"},
		{"negative_window", "llama-nsa", `,"window_size":-1`, "window_size must be non-negative"},
		{"block_counts_list", "llama-nsa", `,"block_counts":[2,2]`, "block_counts"},
		{"block_counts_3", "llama-nsa", `,"block_counts":3`, "block_counts=3 is not implemented"},
		{"block_counts_12", "llama-nsa", `,"block_counts":12`, "block_counts=12 is not implemented"},
		{"inference_mode", "llama-nsa", `,"inference_mode":"full"`, `inference_mode="full" is not implemented for llama-nsa`},
		{"attention_bias", "llama-nsa", nsaKeys + `,"attention_bias":true`, "attention_bias=true is not implemented for llama-nsa"},
		{"qkv_bias", "llama-nsa", nsaKeys + `,"qkv_bias":true`, "qkv_bias=true is not implemented for llama-nsa"},
		{"mlp_bias", "llama-nsa", nsaKeys + `,"mlp_bias":true`, "mlp_bias=true is not implemented"},
		{"sliding_window", "llama-nsa", nsaKeys + `,"sliding_window":8`, "sliding_window is not used by llama-nsa"},
		{"rope_scaling", "llama-nsa", nsaKeys + `,"rope_scaling":{"rope_type":"yarn","factor":2.0}`, "rope_scaling is not implemented for llama-nsa"},
		{"rope_parameters", "llama-nsa", nsaKeys + `,"rope_parameters":{"rope_theta":10000.0}`, "rope_parameters is not implemented for llama-nsa"},
		{"partial_rotary_factor", "llama-nsa", nsaKeys + `,"partial_rotary_factor":0.5`, "partial_rotary_factor is not implemented for llama-nsa"},
		{"layer_types", "llama-nsa", nsaKeys + `,"layer_types":["full_attention","full_attention","full_attention","full_attention","full_attention"]`,
			"layer_types is not implemented"},
		{"moe_key", "llama-nsa", nsaKeys + `,"num_experts":4`, "num_experts is not implemented"},
		{"block_size_on_llama", "llama", `,"block_size":4`, `block_size is only implemented for llama-nsa, not "llama"`},
		{"block_counts_on_qwen3", "qwen3", `,"block_counts":2`, `block_counts is only implemented for llama-nsa, not "qwen3"`},
		{"window_size_on_mistral", "mistral", `,"window_size":6`, `window_size is only implemented for llama-nsa, not "mistral"`},
		{"nsa_keys_on_olmoe", "olmoe", nsaKeys, `block_size is only implemented for llama-nsa, not "olmoe"`},
		{"inference_mode_on_llama", "llama", `,"inference_mode":"sparse"`, `inference_mode is only implemented for llama-nsa, not "llama"`},
	}
	for _, tc := range cases {
		_, err := Parse(c12Minimal(tc.modelType, 4, tc.extra))
		if err == nil {
			t.Errorf("%s: Parse accepted the config, want an error containing %q", tc.name, tc.wantSub)
			continue
		}
		if !strings.Contains(err.Error(), tc.wantSub) {
			t.Errorf("%s: error %q does not contain %q", tc.name, err, tc.wantSub)
		}
	}

	// Null NSA keys on another family are absent keys, not NSA settings.
	if _, err := Parse(c12Minimal("llama", 4, `,"block_size":null,"window_size":null`)); err != nil {
		t.Errorf("null NSA keys on llama: %v", err)
	}
	// The config class's model_type is spelled with a hyphen; an underscore is
	// not a model type.
	if _, err := Parse(c12Minimal("llama_nsa", 4, nsaKeys)); err == nil || !strings.Contains(err.Error(), "unsupported model_type") {
		t.Errorf("llama_nsa: err = %v, want unsupported model_type", err)
	}
}
