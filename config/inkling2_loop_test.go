package config

import (
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
)

// TestParseInkling2LoopClassDefaults checks a minimal config naming only
// model_type against Inkling2LoopTextConfig's class defaults in transformers.
func TestParseInkling2LoopClassDefaults(t *testing.T) {
	t.Parallel()
	cfg, err := Parse([]byte(`{"model_type":"inkling2_loop_text"}`))
	if err != nil {
		t.Fatalf("Parse: %v", err)
	}
	if cfg.ModelType != "inkling2_loop" || cfg.VocabSize != 200058 || cfg.HiddenSize != 2304 ||
		cfg.NumHiddenLayers != 24 || cfg.NumAttentionHeads != 24 || cfg.NumKeyValueHeads != 8 ||
		cfg.HeadDim != 128 || cfg.MaxPositionEmbeddings != 1048576 || cfg.RMSNormEps != 1e-6 ||
		cfg.FinalLogitSoftcap != 30.0 || !cfg.EmbedNorm || cfg.EmbedNormEps != 1e-6 ||
		cfg.TieWordEmbeddings {
		t.Errorf("flat fields: %+v", cfg)
	}
	if cfg.MoE.NumExperts != 128 || cfg.MoE.NumExpertsPerTok != 8 || cfg.MoE.IntermediateSize != 1152 ||
		cfg.MoE.Router != RouterSigmoid || !cfg.MoE.NormTopKProb || cfg.MoE.RoutedScalingFactor != 8.0 ||
		!cfg.MoE.HasCorrectionBias {
		t.Errorf("MoE: %+v", cfg.MoE)
	}
	ink := cfg.Inkling2Loop
	if !ink.Enabled() || ink.PaddedVocabSize != 201024 || ink.SWAHeads != 24 || ink.SWAKVHeads != 8 ||
		ink.SWAHeadDim != 128 || ink.SlidingWindowSize != 1024 || ink.DRel != 16 || ink.RelExtent != 1024 ||
		ink.LogScalingNFloor != 8192 || ink.LogScalingAlpha != 0.1 || ink.ConvKernelSize != 4 ||
		ink.BlockSize != 6 || ink.RelL2ClipThreshold != 8.0 || ink.MLPGateSoftcap != 4.0 ||
		ink.MLPUpSoftcap != 25.0 || ink.LoopStart != 6 || ink.LoopEnd != 18 ||
		ink.LoopPasses != 3 || ink.LoopGateRank != 64 {
		t.Errorf("Inkling2Loop: %+v", ink)
	}
	for i, swa := range ink.IsSliding {
		want := (i+1)%6 != 0
		if swa != want {
			t.Errorf("layer %d IsSliding = %v, want %v", i, swa, want)
		}
	}
}

// TestParseInkling2LoopFixture checks the committed inkling2-loop-tiny fixture.
func TestParseInkling2LoopFixture(t *testing.T) {
	t.Parallel()
	data, err := os.ReadFile(filepath.Join("..", "testdata", "inkling2-loop-tiny", "config.json"))
	if err != nil {
		t.Fatal(err)
	}
	cfg, err := Parse(data)
	if err != nil {
		t.Fatalf("Parse: %v", err)
	}
	ink := cfg.Inkling2Loop
	if cfg.ModelType != "inkling2_loop" || cfg.VocabSize != 90 || ink.PaddedVocabSize != 96 ||
		cfg.HiddenSize != 64 || cfg.NumHiddenLayers != 6 || cfg.HeadDim != 32 || ink.SWAHeadDim != 32 ||
		ink.SlidingWindowSize != 4 || ink.DRel != 4 || ink.RelExtent != 8 || ink.LogScalingNFloor != 4 ||
		ink.LogScalingAlpha != 0.5 || ink.BlockSize != 2 || ink.LoopStart != 2 || ink.LoopEnd != 4 ||
		ink.LoopPasses != 3 || ink.LoopGateRank != 8 || ink.QKL2ClipThreshold != 6.0 ||
		ink.RelL2ClipThreshold != 3.0 || ink.MLPGateSoftcap != 2.0 || ink.MLPUpSoftcap != 3.0 ||
		cfg.FinalLogitSoftcap != 5.0 || cfg.MoE.NumExperts != 8 || cfg.MoE.NumExpertsPerTok != 2 ||
		cfg.MoE.IntermediateSize != 16 || cfg.MoE.RoutedScalingFactor != 8.0 {
		t.Errorf("fixture config: %+v / %+v", cfg, ink)
	}
	wantSWA := []bool{true, false, true, false, true, false}
	if !slices.Equal(ink.IsSliding, wantSWA) {
		t.Errorf("IsSliding = %v, want %v", ink.IsSliding, wantSWA)
	}
}

// TestParseInkling2LoopWrapperAndLoopConfig checks multimodal wrapper unwrapping
// and loop_config alias parsing.
func TestParseInkling2LoopWrapperAndLoopConfig(t *testing.T) {
	t.Parallel()
	raw := `{
		"model_type": "inkling2_loop",
		"text_config": {
			"model_type": "inkling2_loop_text",
			"vocab_size": 96,
			"unpadded_vocab_size": 90,
			"hidden_size": 64,
			"num_hidden_layers": 6,
			"num_attention_heads": 4,
			"num_key_value_heads": 2,
			"head_dim": 32,
			"swa_num_attention_heads": 4,
			"swa_num_key_value_heads": 2,
			"swa_head_dim": 32,
			"n_layers_per_attn_res_block": 2,
			"loop_config": {"core_start": 2, "core_end": 4, "num_passes": 3, "gate_rank": 8, "is_varloop": false},
			"layer_types": ["hybrid_sliding", "hybrid", "hybrid_sliding", "hybrid", "hybrid_sliding", "hybrid"]
		},
		"vision_config": {"model_type": "inkling2_vision", "text_hidden_size": 64}
	}`
	cfg, err := Parse([]byte(raw))
	if err != nil {
		t.Fatalf("Parse wrapper: %v", err)
	}
	if cfg.ModelType != "inkling2_loop" || cfg.VocabSize != 90 || cfg.Inkling2Loop.LoopStart != 2 ||
		cfg.Inkling2Loop.LoopEnd != 4 || cfg.Inkling2Loop.LoopPasses != 3 || cfg.Inkling2Loop.LoopGateRank != 8 {
		t.Errorf("wrapper config: %+v / %+v", cfg, cfg.Inkling2Loop)
	}
}

// TestParseInkling2LoopErrors checks validation of unsupported or invalid configs.
func TestParseInkling2LoopErrors(t *testing.T) {
	t.Parallel()
	cases := []struct {
		name string
		json string
		want string
	}{
		{
			name: "varloop",
			json: `{"model_type":"inkling2_loop_text","loop_config":{"is_varloop":true}}`,
			want: "is_varloop=true",
		},
		{
			name: "tied_embeddings",
			json: `{"model_type":"inkling2_loop_text","tie_word_embeddings":true}`,
			want: "tie_word_embeddings=true",
		},
		{
			name: "unpadded_gt_padded",
			json: `{"model_type":"inkling2_loop_text","vocab_size":64,"unpadded_vocab_size":80}`,
			want: "unpadded_vocab_size",
		},
		{
			name: "loop_not_block_aligned",
			json: `{"model_type":"inkling2_loop_text","num_hidden_layers":6,"n_layers_per_attn_res_block":2,"loop_layer_index_start":1,"loop_layer_index_end":4}`,
			want: "multiples of n_layers_per_attn_res_block",
		},
		{
			name: "bad_layer_type",
			json: `{"model_type":"inkling2_loop_text","num_hidden_layers":6,"n_layers_per_attn_res_block":2,"loop_layer_index_start":2,"loop_layer_index_end":4,"layer_types":["full_attention","hybrid","hybrid","hybrid","hybrid","hybrid"]}`,
			want: "unsupported inkling2_loop layer_type",
		},
		{
			name: "rejected_on_llama",
			json: `{"model_type":"llama","vocab_size":256,"hidden_size":64,"intermediate_size":128,"num_hidden_layers":2,"num_attention_heads":4,"unpadded_vocab_size":250}`,
			want: "only implemented for inkling2_loop",
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			_, err := Parse([]byte(tc.json))
			if err == nil || !strings.Contains(err.Error(), tc.want) {
				t.Errorf("Parse(%s): err = %v, want substring %q", tc.name, err, tc.want)
			}
		})
	}
}
