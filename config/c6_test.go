package config_test

import (
	"math"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/townsendmerino/refforward/config"
)

func goinferTestdataDir(t *testing.T, sub string) string {
	t.Helper()
	root := os.Getenv("REFFORWARD_GOINFER_DIR")
	if root == "" {
		root = filepath.Join("..", "..", "goinfer")
	}
	p := filepath.Join(root, "testdata", sub)
	if _, err := os.Stat(filepath.Join(p, "config.json")); err != nil {
		t.Skipf("goinfer fixture %s not found at %s (set REFFORWARD_GOINFER_DIR): %v", sub, p, err)
	}
	return p
}

func TestLoadC6Fixtures(t *testing.T) {
	t.Parallel()

	t.Run("gemma1-tiny", func(t *testing.T) {
		t.Parallel()
		cfg, err := config.LoadFile(filepath.Join("..", "testdata", "gemma1-tiny", "config.json"))
		if err != nil {
			t.Fatal(err)
		}
		if cfg.ModelType != "gemma" || cfg.NormKind != config.NormRMSAddOne || cfg.NormPlacement != config.NormPre {
			t.Fatalf("unexpected gemma1 norm settings: %+v", cfg)
		}
		if cfg.QKNorm != config.QKNormNone || cfg.HiddenAct != config.ActGELUNew || !cfg.TieWordEmbeddings {
			t.Fatalf("unexpected gemma1 flags: %+v", cfg)
		}
		if math.Abs(cfg.EmbeddingMultiplier-math.Sqrt(64)) > 1e-12 {
			t.Fatalf("EmbeddingMultiplier = %g, want sqrt(64)", cfg.EmbeddingMultiplier)
		}
		if math.Abs(cfg.AttentionScale-1.0/math.Sqrt(32)) > 1e-12 {
			t.Fatalf("AttentionScale = %g, want 1/sqrt(32)", cfg.AttentionScale)
		}
		if cfg.AttnLogitSoftcap != 0 || cfg.FinalLogitSoftcap != 0 {
			t.Fatalf("expected zero softcaps for gemma1, got attn=%g final=%g", cfg.AttnLogitSoftcap, cfg.FinalLogitSoftcap)
		}
	})

	t.Run("gemma2-tiny", func(t *testing.T) {
		t.Parallel()
		cfg, err := config.LoadFile(filepath.Join("..", "testdata", "gemma2-tiny", "config.json"))
		if err != nil {
			t.Fatal(err)
		}
		if cfg.NormKind != config.NormRMSAddOne || cfg.NormPlacement != config.NormSandwich {
			t.Fatalf("unexpected gemma2 norm settings: kind=%v place=%v", cfg.NormKind, cfg.NormPlacement)
		}
		if math.Abs(cfg.AttentionScale-1.0/math.Sqrt(24)) > 1e-12 {
			t.Fatalf("AttentionScale = %g, want 1/sqrt(24)", cfg.AttentionScale)
		}
		if cfg.AttnLogitSoftcap != 5.0 || cfg.FinalLogitSoftcap != 3.0 {
			t.Fatalf("softcaps = (%g, %g), want (5, 3)", cfg.AttnLogitSoftcap, cfg.FinalLogitSoftcap)
		}
		wantWin := []int{4, 0, 4, 0}
		for i, w := range wantWin {
			if cfg.Layers[i].SlidingWindow != w {
				t.Fatalf("layer %d slidingWindow = %d, want %d", i, cfg.Layers[i].SlidingWindow, w)
			}
		}
	})

	t.Run("gemma2-hd-tiny", func(t *testing.T) {
		t.Parallel()
		cfg, err := config.LoadFile(filepath.Join("..", "testdata", "gemma2-hd-tiny", "config.json"))
		if err != nil {
			t.Fatal(err)
		}
		if math.Abs(cfg.AttentionScale-1.0/math.Sqrt(32)) > 1e-12 {
			t.Fatalf("AttentionScale = %g, want 1/sqrt(32)", cfg.AttentionScale)
		}
	})

	t.Run("gemma3-vl-tiny", func(t *testing.T) {
		t.Parallel()
		cfg, err := config.LoadFile(filepath.Join("..", "testdata", "gemma3-vl-tiny", "config.json"))
		if err != nil {
			t.Fatal(err)
		}
		if cfg.ModelType != "gemma3" || cfg.NormKind != config.NormRMSAddOne || cfg.NormPlacement != config.NormSandwich || cfg.QKNorm != config.QKNormPerHead {
			t.Fatalf("unexpected gemma3 settings: %+v", cfg)
		}
		if math.Abs(cfg.AttentionScale-1.0/math.Sqrt(256)) > 1e-12 {
			t.Fatalf("AttentionScale = %g, want 1/sqrt(256)", cfg.AttentionScale)
		}
		if cfg.Layers[0].SlidingWindow != 16 || cfg.Layers[0].RoPE.Theta != 10000.0 {
			t.Fatalf("layer 0 = %+v", cfg.Layers[0])
		}
		if cfg.Layers[1].SlidingWindow != 0 || cfg.Layers[1].RoPE.Theta != 1000000.0 {
			t.Fatalf("layer 1 = %+v", cfg.Layers[1])
		}
		if !cfg.BidirectionalVision {
			t.Fatalf("gemma3 BidirectionalVision = false, want true")
		}
	})

	t.Run("gemma4-moe-kv-tiny", func(t *testing.T) {
		t.Parallel()
		cfg, err := config.LoadFile(filepath.Join("..", "testdata", "gemma4-moe-kv-tiny", "config.json"))
		if err != nil {
			t.Fatal(err)
		}
		if cfg.ModelType != "gemma4" || cfg.NormKind != config.NormRMS || cfg.NormPlacement != config.NormSandwich {
			t.Fatalf("unexpected gemma4 norm settings: %+v", cfg)
		}
		if cfg.QKNorm != config.QKNormPerHead || !cfg.VNorm || !cfg.HasLayerScalar || !cfg.ParallelMoEDense {
			t.Fatalf("unexpected gemma4 flags: %+v", cfg)
		}
		if cfg.AttentionScale != 1.0 || cfg.FinalLogitSoftcap != 30.0 {
			t.Fatalf("scale=%g softcap=%g, want (1, 30)", cfg.AttentionScale, cfg.FinalLogitSoftcap)
		}
		if cfg.BidirectionalVision {
			t.Fatalf("gemma4 without use_bidirectional_attention=vision has BidirectionalVision = true, want false")
		}
		if cfg.MoE.NumExperts != 8 || cfg.MoE.NumExpertsPerTok != 2 || cfg.MoE.IntermediateSize != 16 {
			t.Fatalf("MoE = %+v", cfg.MoE)
		}
		if cfg.Layers[0].HeadDim != 16 || cfg.Layers[0].NumKeyValueHeads != 2 || cfg.Layers[0].VFromK || cfg.Layers[0].RoPE.Type != "default" {
			t.Fatalf("layer 0 = %+v", cfg.Layers[0])
		}
		if cfg.Layers[1].HeadDim != 512 || cfg.Layers[1].NumKeyValueHeads != 1 || !cfg.Layers[1].VFromK || cfg.Layers[1].RoPE.Type != "proportional" || cfg.Layers[1].RoPE.RotaryDim != 128 {
			t.Fatalf("layer 1 = %+v", cfg.Layers[1])
		}
	})

	t.Run("gemma4-emodel-tiny", func(t *testing.T) {
		t.Parallel()
		dir := goinferTestdataDir(t, "gemma4-emodel-tiny")
		cfg, err := config.LoadFile(filepath.Join(dir, "config.json"))
		if err != nil {
			t.Fatal(err)
		}
		if cfg.HiddenSizePerLayerInput != 32 || cfg.VocabSizePerLayerInput != 256 || cfg.ParallelMoEDense {
			t.Fatalf("PLE/MoE mismatch: %+v", cfg)
		}
		wantHD := []int{32, 32, 64, 32, 32, 64}
		wantInter := []int{256, 256, 256, 256, 512, 512}
		wantShared := []bool{false, false, false, false, true, true}
		wantSrc := []int{0, 0, 0, 0, 3, 2}
		for i := range cfg.Layers {
			lc := cfg.Layers[i]
			if lc.HeadDim != wantHD[i] || lc.IntermediateSize != wantInter[i] || lc.IsKVShared != wantShared[i] || (lc.IsKVShared && lc.KVShareSource != wantSrc[i]) {
				t.Fatalf("layer %d = %+v", i, lc)
			}
		}
	})

	t.Run("gemma4-dense-twogeom-tiny", func(t *testing.T) {
		t.Parallel()
		dir := goinferTestdataDir(t, "gemma4-dense-twogeom-tiny")
		cfg, err := config.LoadFile(filepath.Join(dir, "config.json"))
		if err != nil {
			t.Fatal(err)
		}
		if cfg.ParallelMoEDense || cfg.HiddenSizePerLayerInput != 0 || !cfg.Layers[1].VFromK || cfg.Layers[1].HeadDim != 512 {
			t.Fatalf("unexpected twogeom config: %+v", cfg)
		}
	})

	t.Run("gemma4-vl-bidir-tiny", func(t *testing.T) {
		t.Parallel()
		dir := goinferTestdataDir(t, "gemma4-vl-bidir-tiny")
		cfg, err := config.LoadFile(filepath.Join(dir, "config.json"))
		if err != nil {
			t.Fatal(err)
		}
		if cfg.ModelType != "gemma4" || cfg.NumHiddenLayers != 4 || !cfg.Layers[1].VFromK || !cfg.Layers[3].VFromK {
			t.Fatalf("unexpected vl-bidir config: %+v", cfg)
		}
	})

	t.Run("embeddinggemma2-tiny", func(t *testing.T) {
		t.Parallel()
		cfg, err := config.LoadEncoderDir(filepath.Join("..", "testdata", "embeddinggemma2-tiny"))
		if err != nil {
			t.Fatal(err)
		}
		if cfg.ModelType != "embedding_gemma2" || cfg.HiddenSize != 64 || cfg.EmbeddingDim != 48 || cfg.OutputDim() != 48 {
			t.Fatalf("unexpected embeddinggemma2 dims: %+v", cfg)
		}
		if cfg.HiddenSizePerLayerInput != 16 || cfg.HiddenAct != config.ActGELUNew || len(cfg.Layers) != 6 {
			t.Fatalf("unexpected embeddinggemma2 fields: %+v", cfg)
		}
		for i, lc := range cfg.Layers {
			if i == 2 || i == 5 {
				if lc.HeadDim != 32 || lc.NumKeyValueHeads != 1 || lc.SlidingWindow != 0 || lc.RopeTheta != 1000000.0 {
					t.Fatalf("layer %d = %+v", i, lc)
				}
			} else {
				if lc.HeadDim != 16 || lc.NumKeyValueHeads != 2 || lc.SlidingWindow != 3 || lc.RopeTheta != 10000.0 {
					t.Fatalf("layer %d = %+v", i, lc)
				}
			}
		}
	})
}

func TestParseC6DefaultsAndRejections(t *testing.T) {
	t.Parallel()

	// Gemma 2 defaults when softcaps / layer_types / query_pre_attn_scalar are omitted,
	// vs explicit null disabling softcaps.
	t.Run("gemma2_defaults_and_null_softcap", func(t *testing.T) {
		t.Parallel()
		cfg, err := config.Parse([]byte(`{
			"model_type": "gemma2",
			"vocab_size": 256, "hidden_size": 64, "intermediate_size": 128,
			"num_hidden_layers": 2, "num_attention_heads": 4, "num_key_value_heads": 2
		}`))
		if err != nil {
			t.Fatal(err)
		}
		if cfg.AttnLogitSoftcap != 50.0 || cfg.FinalLogitSoftcap != 30.0 {
			t.Fatalf("default softcaps = (%g, %g), want (50, 30)", cfg.AttnLogitSoftcap, cfg.FinalLogitSoftcap)
		}
		if cfg.Layers[0].SlidingWindow != 4096 || cfg.Layers[1].SlidingWindow != 0 {
			t.Fatalf("default gemma2 windows = (%d, %d), want (4096, 0)", cfg.Layers[0].SlidingWindow, cfg.Layers[1].SlidingWindow)
		}

		cfgNull, err := config.Parse([]byte(`{
			"model_type": "gemma2",
			"vocab_size": 256, "hidden_size": 64, "intermediate_size": 128,
			"num_hidden_layers": 2, "num_attention_heads": 4, "num_key_value_heads": 2,
			"attn_logit_softcapping": null, "final_logit_softcapping": null
		}`))
		if err != nil {
			t.Fatal(err)
		}
		if cfgNull.AttnLogitSoftcap != 0 || cfgNull.FinalLogitSoftcap != 0 {
			t.Fatalf("null softcaps = (%g, %g), want (0, 0)", cfgNull.AttnLogitSoftcap, cfgNull.FinalLogitSoftcap)
		}
	})

	rejectCases := []struct {
		name    string
		json    string
		wantSub string
	}{
		{
			name:    "gemma1_attention_bias",
			json:    `{"model_type":"gemma","vocab_size":64,"hidden_size":32,"intermediate_size":64,"num_hidden_layers":1,"num_attention_heads":2,"attention_bias":true}`,
			wantSub: "attention_bias",
		},
		{
			name:    "gemma1_attn_softcap_rejected",
			json:    `{"model_type":"gemma","vocab_size":64,"hidden_size":32,"intermediate_size":64,"num_hidden_layers":1,"num_attention_heads":2,"attn_logit_softcapping":50}`,
			wantSub: "attn_logit_softcapping",
		},
		{
			name:    "gemma1_bidirectional_rejected",
			json:    `{"model_type":"gemma","vocab_size":64,"hidden_size":32,"intermediate_size":64,"num_hidden_layers":1,"num_attention_heads":2,"use_bidirectional_attention":true}`,
			wantSub: "use_bidirectional_attention",
		},
		{
			name:    "gemma2_unsupported_activation",
			json:    `{"model_type":"gemma2","vocab_size":64,"hidden_size":32,"intermediate_size":64,"num_hidden_layers":1,"num_attention_heads":2,"hidden_activation":"silu"}`,
			wantSub: "hidden_activation",
		},
		{
			name:    "gemma3_attn_softcap_rejected",
			json:    `{"model_type":"gemma3_text","vocab_size":64,"hidden_size":32,"intermediate_size":64,"num_hidden_layers":1,"num_attention_heads":2,"attn_logit_softcapping":50}`,
			wantSub: "attn_logit_softcapping",
		},
		{
			name:    "gemma4_bidirectional_all_rejected",
			json:    `{"model_type":"gemma4_text","vocab_size":64,"hidden_size":32,"intermediate_size":64,"num_hidden_layers":1,"num_attention_heads":2,"hidden_size_per_layer_input":0,"use_bidirectional_attention":"all"}`,
			wantSub: "use_bidirectional_attention",
		},
		{
			name:    "gemma4_query_pre_attn_scalar_rejected",
			json:    `{"model_type":"gemma4_text","vocab_size":64,"hidden_size":32,"intermediate_size":64,"num_hidden_layers":1,"num_attention_heads":2,"hidden_size_per_layer_input":0,"query_pre_attn_scalar":256}`,
			wantSub: "query_pre_attn_scalar",
		},
		{
			name:    "gemma4_moe_missing_experts",
			json:    `{"model_type":"gemma4_text","vocab_size":64,"hidden_size":32,"intermediate_size":64,"num_hidden_layers":1,"num_attention_heads":2,"hidden_size_per_layer_input":0,"enable_moe_block":true}`,
			wantSub: "num_experts",
		},
		{
			name:    "gemma4_kv_shared_no_matching_source",
			json:    `{"model_type":"gemma4_text","vocab_size":64,"hidden_size":32,"intermediate_size":64,"num_hidden_layers":2,"num_attention_heads":2,"hidden_size_per_layer_input":0,"layer_types":["sliding_attention","full_attention"],"num_kv_shared_layers":1}`,
			wantSub: "no preceding non-shared layer",
		},
		{
			name:    "llama_gemma_field_rejected",
			json:    `{"model_type":"llama","vocab_size":64,"hidden_size":32,"intermediate_size":64,"num_hidden_layers":1,"num_attention_heads":2,"query_pre_attn_scalar":256}`,
			wantSub: "query_pre_attn_scalar",
		},
		{
			name:    "llama_proportional_rope_rejected",
			json:    `{"model_type":"llama","vocab_size":64,"hidden_size":32,"intermediate_size":64,"num_hidden_layers":1,"num_attention_heads":2,"rope_parameters":{"rope_type":"proportional","partial_rotary_factor":0.25}}`,
			wantSub: "proportional",
		},
	}

	for _, tc := range rejectCases {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			_, err := config.Parse([]byte(tc.json))
			if err == nil {
				t.Fatalf("expected error containing %q, got nil", tc.wantSub)
			}
			if !strings.Contains(err.Error(), tc.wantSub) {
				t.Fatalf("error = %q, want substring %q", err.Error(), tc.wantSub)
			}
		})
	}

	encRejects := []struct {
		name    string
		json    string
		wantSub string
	}{
		{
			name:    "eg2_missing_text_config",
			json:    `{"model_type":"embedding_gemma2"}`,
			wantSub: "text_config",
		},
		{
			name:    "eg2_attention_bias_rejected",
			json:    `{"model_type":"embedding_gemma2_text","vocab_size":64,"hidden_size":32,"intermediate_size":64,"num_hidden_layers":1,"num_attention_heads":2,"attention_bias":true}`,
			wantSub: "attention_bias",
		},
		{
			name:    "eg2_unsupported_act",
			json:    `{"model_type":"embedding_gemma2_text","vocab_size":64,"hidden_size":32,"intermediate_size":64,"num_hidden_layers":1,"num_attention_heads":2,"hidden_activation":"silu"}`,
			wantSub: "hidden_activation",
		},
	}
	for _, tc := range encRejects {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			_, err := config.ParseEncoder([]byte(tc.json))
			if err == nil {
				t.Fatalf("expected error containing %q, got nil", tc.wantSub)
			}
			if !strings.Contains(err.Error(), tc.wantSub) {
				t.Fatalf("error = %q, want substring %q", err.Error(), tc.wantSub)
			}
		})
	}
}
