package config

import (
	"path/filepath"
	"strings"
	"testing"
)

func TestLoadC2bFixtures(t *testing.T) {
	t.Parallel()

	spark, err := LoadFile(filepath.Join("..", "testdata", "spark2-5-tiny", "config.json"))
	if err != nil {
		t.Fatalf("LoadFile(spark2-5-tiny): %v", err)
	}
	if spark.ModelType != "spark2_5" || spark.VocabSize != 256 || spark.HiddenSize != 64 ||
		spark.NumHiddenLayers != 4 || spark.NumAttentionHeads != 4 || spark.NumKeyValueHeads != 2 ||
		spark.HeadDim != 32 || spark.IntermediateSize != 128 || spark.RMSNormEps != 1e-6 ||
		spark.HiddenAct != ActGELU || !spark.AttnOutputGate || spark.TieWordEmbeddings ||
		spark.AttentionBias || spark.NormPlacement != NormPre || spark.QKNorm != QKNormNone {
		t.Fatalf("unexpected spark2-5-tiny config: %+v", spark)
	}
	for i := range 3 {
		lc := spark.Layers[i]
		if lc.SlidingWindow != 8 || !lc.UseRoPE || lc.RoPE.Type != "default" ||
			lc.RoPE.Theta != 10000.0 || lc.RoPE.RotaryDim != 32 || lc.RoPE.MRoPELayout != MRoPENone {
			t.Fatalf("spark2_5 sliding layer %d = %+v", i, lc)
		}
	}
	full := spark.Layers[3]
	if full.SlidingWindow != 0 || !full.UseRoPE || full.RoPE.Type != "default" ||
		full.RoPE.Theta != 5000000.0 || full.RoPE.RotaryDim != 8 || full.RoPE.MRoPELayout != MRoPENone {
		t.Fatalf("spark2_5 full layer 3 = %+v", full)
	}

	glm, err := LoadFile(filepath.Join("..", "testdata", "glm-ocr-tiny", "config.json"))
	if err != nil {
		t.Fatalf("LoadFile(glm-ocr-tiny): %v", err)
	}
	if glm.ModelType != "glm_ocr" || glm.VocabSize != 160 || glm.HiddenSize != 48 ||
		glm.NumHiddenLayers != 3 || glm.NumAttentionHeads != 4 || glm.NumKeyValueHeads != 2 ||
		glm.HeadDim != 32 || glm.IntermediateSize != 144 || glm.RMSNormEps != 1e-5 ||
		glm.HiddenAct != ActSiLU || glm.AttnOutputGate || glm.TieWordEmbeddings ||
		glm.AttentionBias || glm.NormPlacement != NormSandwich || glm.QKNorm != QKNormNone {
		t.Fatalf("unexpected glm-ocr-tiny config: %+v", glm)
	}
	for i, lc := range glm.Layers {
		if lc.SlidingWindow != 0 || !lc.UseRoPE || lc.RoPE.Type != "default" ||
			lc.RoPE.Theta != 10000.0 || lc.RoPE.RotaryDim != 32 ||
			lc.RoPE.MRoPELayout != MRoPEPairwise || lc.RoPE.MRoPESection != [3]int{4, 6, 6} {
			t.Fatalf("glm_ocr layer %d = %+v", i, lc)
		}
	}

	q25vl, err := LoadFile(filepath.Join("..", "testdata", "qwen25vl-tiny", "config.json"))
	if err != nil {
		t.Fatalf("LoadFile(qwen25vl-tiny): %v", err)
	}
	if q25vl.ModelType != "qwen2_5_vl" || q25vl.VocabSize != 300 || q25vl.HiddenSize != 64 ||
		q25vl.NumHiddenLayers != 2 || q25vl.NumAttentionHeads != 4 || q25vl.NumKeyValueHeads != 2 ||
		q25vl.HeadDim != 16 || q25vl.IntermediateSize != 128 || q25vl.RMSNormEps != 1e-6 ||
		q25vl.HiddenAct != ActSiLU || q25vl.AttnOutputGate || q25vl.TieWordEmbeddings ||
		!q25vl.AttentionBias || q25vl.NormPlacement != NormPre || q25vl.QKNorm != QKNormNone {
		t.Fatalf("unexpected qwen25vl-tiny config: %+v", q25vl)
	}
	for i, lc := range q25vl.Layers {
		if lc.SlidingWindow != 0 || !lc.UseRoPE || lc.RoPE.Type != "default" ||
			lc.RoPE.Theta != 10000.0 || lc.RoPE.RotaryDim != 16 ||
			lc.RoPE.MRoPELayout != MRoPEChunked || lc.RoPE.MRoPESection != [3]int{4, 2, 2} {
			t.Fatalf("qwen2_5_vl layer %d = %+v", i, lc)
		}
	}

	q3vl, err := LoadFile(filepath.Join("..", "testdata", "qwen3vl-tiny", "config.json"))
	if err != nil {
		t.Fatalf("LoadFile(qwen3vl-tiny): %v", err)
	}
	if q3vl.ModelType != "qwen3_vl" || q3vl.VocabSize != 300 || q3vl.HiddenSize != 64 ||
		q3vl.NumHiddenLayers != 2 || q3vl.NumAttentionHeads != 4 || q3vl.NumKeyValueHeads != 2 ||
		q3vl.HeadDim != 16 || q3vl.IntermediateSize != 128 || q3vl.RMSNormEps != 1e-6 ||
		q3vl.HiddenAct != ActSiLU || q3vl.AttnOutputGate || q3vl.TieWordEmbeddings ||
		q3vl.AttentionBias || q3vl.NormPlacement != NormPre || q3vl.QKNorm != QKNormPerHead {
		t.Fatalf("unexpected qwen3vl-tiny config: %+v", q3vl)
	}
	for i, lc := range q3vl.Layers {
		if lc.SlidingWindow != 0 || !lc.UseRoPE || lc.RoPE.Type != "default" ||
			lc.RoPE.Theta != 10000.0 || lc.RoPE.RotaryDim != 16 ||
			lc.RoPE.MRoPELayout != MRoPEInterleaved || lc.RoPE.MRoPESection != [3]int{4, 2, 2} {
			t.Fatalf("qwen3_vl layer %d = %+v", i, lc)
		}
	}
}

func TestParseC2bVariants(t *testing.T) {
	t.Parallel()

	// Flat Qwen2.5-VL Hub config with legacy rope_scaling type="mrope" and sliding window on layer 1.
	flatQ25, err := Parse([]byte(`{
		"model_type": "qwen2_5_vl",
		"vocab_size": 300,
		"hidden_size": 64,
		"intermediate_size": 128,
		"num_hidden_layers": 2,
		"num_attention_heads": 4,
		"num_key_value_heads": 2,
		"use_sliding_window": true,
		"sliding_window": 16,
		"max_window_layers": 1,
		"rope_scaling": {"type": "mrope", "mrope_section": [4, 2, 2]}
	}`))
	if err != nil {
		t.Fatalf("Parse(flat qwen2_5_vl): %v", err)
	}
	if flatQ25.ModelType != "qwen2_5_vl" || !flatQ25.AttentionBias || flatQ25.RMSNormEps != 1e-5 ||
		flatQ25.RopeTheta != 1000000.0 || flatQ25.Layers[0].SlidingWindow != 0 ||
		flatQ25.Layers[1].SlidingWindow != 16 || flatQ25.Layers[0].RoPE.MRoPELayout != MRoPEChunked {
		t.Fatalf("unexpected flat qwen2_5_vl config: %+v", flatQ25)
	}

	// Standalone glm_ocr_text with partial_rotary_factor=0.5 and default mrope_section [8,12,12] at rotary_dim=64.
	glmText, err := Parse([]byte(`{
		"model_type": "glm_ocr_text",
		"vocab_size": 160,
		"hidden_size": 256,
		"intermediate_size": 512,
		"num_hidden_layers": 1,
		"num_attention_heads": 2,
		"head_dim": 128,
		"rope_parameters": {"rope_type": "default", "partial_rotary_factor": 0.5}
	}`))
	if err != nil {
		t.Fatalf("Parse(glm_ocr_text): %v", err)
	}
	if glmText.ModelType != "glm_ocr" || glmText.NormPlacement != NormSandwich ||
		glmText.Layers[0].RoPE.RotaryDim != 64 || glmText.Layers[0].RoPE.MRoPESection != [3]int{8, 12, 12} {
		t.Fatalf("unexpected glm_ocr_text config: %+v", glmText)
	}

	// Qwen3-VL wrapper with mrope_interleaved=true and default mrope_section [24,20,20] at head_dim=128.
	q3vlDef, err := Parse([]byte(`{
		"model_type": "qwen3_vl",
		"tie_word_embeddings": true,
		"text_config": {
			"model_type": "qwen3_vl_text",
			"vocab_size": 300,
			"hidden_size": 256,
			"intermediate_size": 512,
			"num_hidden_layers": 1,
			"num_attention_heads": 2,
			"head_dim": 128,
			"rope_parameters": {"rope_type": "default", "mrope_interleaved": true}
		}
	}`))
	if err != nil {
		t.Fatalf("Parse(qwen3_vl default mrope_section): %v", err)
	}
	if !q3vlDef.TieWordEmbeddings || q3vlDef.RopeTheta != 500000.0 ||
		q3vlDef.Layers[0].RoPE.MRoPESection != [3]int{24, 20, 20} {
		t.Fatalf("unexpected qwen3_vl defaults: %+v", q3vlDef)
	}

	// Spark 2.5 defaults: omitted hidden_act defaults to ActGELU, omitted layer_types defaults to full_attention.
	sparkDef, err := Parse([]byte(`{
		"model_type": "spark2_5",
		"vocab_size": 128,
		"hidden_size": 32,
		"intermediate_size": 64,
		"num_hidden_layers": 2,
		"num_attention_heads": 4
	}`))
	if err != nil {
		t.Fatalf("Parse(spark2_5 defaults): %v", err)
	}
	if sparkDef.HiddenAct != ActGELU || sparkDef.AttnOutputGate || sparkDef.Layers[0].SlidingWindow != 0 ||
		sparkDef.Layers[0].RoPE.RotaryDim != 8 || sparkDef.Layers[0].RoPE.Theta != 10000.0 {
		t.Fatalf("unexpected spark2_5 defaults: %+v", sparkDef)
	}
}

func TestParseC2bRejectsUnsupported(t *testing.T) {
	t.Parallel()
	cases := []struct {
		name    string
		json    string
		wantSub string
	}{
		{
			name:    "spark2_5_silu_act",
			json:    `{"model_type":"spark2_5","vocab_size":10,"hidden_size":8,"intermediate_size":16,"num_hidden_layers":1,"num_attention_heads":2,"hidden_act":"silu"}`,
			wantSub: "silu",
		},
		{
			name:    "spark2_5_gate_mode_silu",
			json:    `{"model_type":"spark2_5","vocab_size":10,"hidden_size":8,"intermediate_size":16,"num_hidden_layers":1,"num_attention_heads":2,"headwise_attn_output_gate":true,"gate_attn_act_mode":"silu"}`,
			wantSub: "gate_attn_act_mode",
		},
		{
			name:    "spark2_5_attention_bias",
			json:    `{"model_type":"spark2_5","vocab_size":10,"hidden_size":8,"intermediate_size":16,"num_hidden_layers":1,"num_attention_heads":2,"attention_bias":true}`,
			wantSub: "attention_bias",
		},
		{
			name:    "spark2_5_odd_rotary_dim",
			json:    `{"model_type":"spark2_5","vocab_size":10,"hidden_size":12,"intermediate_size":16,"num_hidden_layers":1,"num_attention_heads":2,"rope_parameters":{"full_attention":{"partial_rotary_factor":0.5}}}`,
			wantSub: "rotary_dim",
		},
		{
			name:    "spark2_5_sliding_without_window",
			json:    `{"model_type":"spark2_5","vocab_size":10,"hidden_size":8,"intermediate_size":16,"num_hidden_layers":1,"num_attention_heads":2,"layer_types":["sliding_attention"]}`,
			wantSub: "sliding_window",
		},
		{
			name:    "llama_output_gate",
			json:    `{"model_type":"llama","vocab_size":10,"hidden_size":8,"intermediate_size":16,"num_hidden_layers":1,"num_attention_heads":2,"headwise_attn_output_gate":true}`,
			wantSub: "headwise_attn_output_gate",
		},
		{
			name:    "llama_gate_mode",
			json:    `{"model_type":"llama","vocab_size":10,"hidden_size":8,"intermediate_size":16,"num_hidden_layers":1,"num_attention_heads":2,"gate_attn_act_mode":"sigmoid"}`,
			wantSub: "gate_attn_act_mode",
		},
		{
			name:    "llama_mrope_section",
			json:    `{"model_type":"llama","vocab_size":10,"hidden_size":8,"intermediate_size":16,"num_hidden_layers":1,"num_attention_heads":2,"rope_parameters":{"rope_type":"default","mrope_section":[1,1,0]}}`,
			wantSub: "mrope_section",
		},
		{
			name:    "llama_rope_type_mrope",
			json:    `{"model_type":"llama","vocab_size":10,"hidden_size":8,"intermediate_size":16,"num_hidden_layers":1,"num_attention_heads":2,"rope_scaling":{"type":"mrope"}}`,
			wantSub: "mrope",
		},
		{
			name:    "glm_ocr_missing_text_config",
			json:    `{"model_type":"glm_ocr"}`,
			wantSub: "text_config",
		},
		{
			name:    "qwen3_vl_missing_text_config",
			json:    `{"model_type":"qwen3_vl"}`,
			wantSub: "text_config",
		},
		{
			name:    "glm_ocr_wrong_inner_model_type",
			json:    `{"model_type":"glm_ocr","text_config":{"model_type":"llama","vocab_size":10,"hidden_size":8,"intermediate_size":16,"num_hidden_layers":1,"num_attention_heads":2}}`,
			wantSub: "llama",
		},
		{
			name:    "glm_ocr_attention_bias",
			json:    `{"model_type":"glm_ocr","text_config":{"vocab_size":10,"hidden_size":8,"intermediate_size":16,"num_hidden_layers":1,"num_attention_heads":2,"attention_bias":true,"rope_parameters":{"mrope_section":[1,1,0]}}}`,
			wantSub: "attention_bias",
		},
		{
			name:    "glm_ocr_mrope_interleaved_true",
			json:    `{"model_type":"glm_ocr","text_config":{"vocab_size":10,"hidden_size":8,"intermediate_size":16,"num_hidden_layers":1,"num_attention_heads":2,"rope_parameters":{"mrope_section":[1,1,0],"mrope_interleaved":true}}}`,
			wantSub: "mrope_interleaved",
		},
		{
			name:    "qwen2_5_vl_attention_bias_false",
			json:    `{"model_type":"qwen2_5_vl","text_config":{"vocab_size":10,"hidden_size":8,"intermediate_size":16,"num_hidden_layers":1,"num_attention_heads":2,"attention_bias":false,"rope_parameters":{"mrope_section":[1,1,0]}}}`,
			wantSub: "attention_bias",
		},
		{
			name:    "qwen2_5_vl_missing_mrope_section",
			json:    `{"model_type":"qwen2_5_vl","text_config":{"vocab_size":10,"hidden_size":8,"intermediate_size":16,"num_hidden_layers":1,"num_attention_heads":2}}`,
			wantSub: "mrope_section",
		},
		{
			name:    "qwen2_5_vl_bad_mrope_section_sum",
			json:    `{"model_type":"qwen2_5_vl","text_config":{"vocab_size":10,"hidden_size":8,"intermediate_size":16,"num_hidden_layers":1,"num_attention_heads":2,"rope_parameters":{"mrope_section":[4,2,2]}}}`,
			wantSub: "mrope_section",
		},
		{
			name:    "qwen2_5_vl_mrope_interleaved_true",
			json:    `{"model_type":"qwen2_5_vl","text_config":{"vocab_size":10,"hidden_size":8,"intermediate_size":16,"num_hidden_layers":1,"num_attention_heads":2,"rope_parameters":{"mrope_section":[1,1,0],"mrope_interleaved":true}}}`,
			wantSub: "mrope_interleaved",
		},
		{
			name:    "qwen3_vl_mrope_interleaved_false",
			json:    `{"model_type":"qwen3_vl","text_config":{"vocab_size":10,"hidden_size":8,"intermediate_size":16,"num_hidden_layers":1,"num_attention_heads":2,"rope_parameters":{"mrope_section":[1,1,0],"mrope_interleaved":false}}}`,
			wantSub: "mrope_interleaved",
		},
		{
			name:    "qwen3_vl_partial_rotary",
			json:    `{"model_type":"qwen3_vl","text_config":{"vocab_size":10,"hidden_size":8,"intermediate_size":16,"num_hidden_layers":1,"num_attention_heads":2,"rope_parameters":{"mrope_section":[1,0,0],"partial_rotary_factor":0.5}}}`,
			wantSub: "partial_rotary_factor",
		},
		{
			name:    "qwen3_vl_sliding_window",
			json:    `{"model_type":"qwen3_vl","text_config":{"vocab_size":10,"hidden_size":8,"intermediate_size":16,"num_hidden_layers":1,"num_attention_heads":2,"sliding_window":16,"rope_parameters":{"mrope_section":[1,1,0]}}}`,
			wantSub: "sliding_window",
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			_, err := Parse([]byte(tc.json))
			if err == nil {
				t.Fatalf("Parse(%s) succeeded, want error containing %q", tc.name, tc.wantSub)
			}
			if !strings.Contains(err.Error(), tc.wantSub) {
				t.Fatalf("Parse(%s) error = %q, want substring %q", tc.name, err.Error(), tc.wantSub)
			}
		})
	}
}
