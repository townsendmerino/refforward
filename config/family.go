// Per-family defaults and feature-specific config validation (RMSNorm epsilon,
// RoPE theta, Granite multipliers, MLP activation, and attention output gate).

package config

import (
	"fmt"
	"math"
)

func defaultRMSNormEps(modelType string) float64 {
	switch modelType {
	case "ministral3", "olmo3", "glm_ocr", "qwen2_5_vl", "mixtral", "glm4_moe", "minicpm5_moe", "muse_glimmer", "nanbeige", "llama4",
		"arcee", "ernie4_5", "olmo2", "exaone4", "hunyuan_v1_dense", "olmoe", "hunyuan_v1_moe":
		return 1e-5
	case "glm", "glm4":
		return 1.5625e-7
	case "helium":
		return 1e-8
	default:
		return 1e-6
	}
}

func defaultRopeTheta(modelType string) float64 {
	switch modelType {
	case "smollm3":
		return 2000000.0
	case "ministral3", "qwen2_5_vl", "mixtral", "lfm2":
		return 1000000.0
	case "olmo3", "qwen3_vl", "qwen3_vl_moe", "cohere", "llama4", "ernie4_5", "muse_glimmer":
		return 500000.0
	case "helium":
		return 100000.0
	case "aion_instruct":
		return 32000.0
	default:
		return 10000.0
	}
}

func resolveHiddenAct(raw *rawLlamaConfig) (Activation, error) {
	switch raw.ModelType {
	case "spark2_5":
		if raw.HiddenAct == "" || raw.HiddenAct == "gelu" {
			return ActGELU, nil
		}
		return 0, fmt.Errorf("unsupported hidden_act %q for spark2_5 (only gelu is implemented)", raw.HiddenAct)
	case "arcee":
		// ArceeMLP is down(act(up(x))); ArceeConfig defaults hidden_act to relu2.
		if raw.HiddenAct == "" || raw.HiddenAct == "relu2" {
			return ActReLU2, nil
		}
		return 0, fmt.Errorf("unsupported hidden_act %q for arcee (only relu2 is implemented)", raw.HiddenAct)
	case "starcoder2":
		if raw.HiddenAct == "" || raw.HiddenAct == "gelu_pytorch_tanh" {
			return ActGELUNew, nil
		}
		return 0, fmt.Errorf("unsupported hidden_act %q for starcoder2 (only gelu_pytorch_tanh is implemented)", raw.HiddenAct)
	case "gpt2", "gpt_bigcode":
		switch raw.ActivationFunction {
		case "", "gelu_new", "gelu_pytorch_tanh":
			return ActGELUNew, nil
		case "gelu":
			return ActGELU, nil
		default:
			return 0, fmt.Errorf("unsupported activation_function %q for %s (only gelu_new, gelu_pytorch_tanh, and gelu are implemented)", raw.ActivationFunction, raw.ModelType)
		}
	case "gemma", "gemma2", "gemma3", "gemma4":
		act := raw.HiddenActivation
		if raw.HiddenAct != "" {
			if act != "" && act != raw.HiddenAct {
				return 0, fmt.Errorf("conflicting hidden_act (%q) and hidden_activation (%q) for %s", raw.HiddenAct, act, raw.ModelType)
			}
			act = raw.HiddenAct
		}
		switch act {
		case "", "gelu_pytorch_tanh":
			return ActGELUNew, nil
		case "gelu":
			return ActGELU, nil
		default:
			return 0, fmt.Errorf("unsupported hidden_activation %q for %s (only gelu_pytorch_tanh and gelu are implemented)", act, raw.ModelType)
		}
	case "nemotron_h":
		if raw.HiddenAct != "" {
			return 0, fmt.Errorf("hidden_act=%q is not used by nemotron_h (use mlp_hidden_act)", raw.HiddenAct)
		}
		switch raw.MLPHiddenAct {
		case "", "relu2":
			return ActReLU2, nil
		default:
			return 0, fmt.Errorf("unsupported mlp_hidden_act %q for nemotron_h (only relu2 is implemented)", raw.MLPHiddenAct)
		}
	case "muse_glimmer":
		act := raw.HiddenActivation
		if act == "" {
			act = raw.HiddenAct
		}
		if act != "" && act != "silu" {
			return 0, fmt.Errorf("unsupported hidden_activation %q for muse_glimmer (only silu is implemented)", act)
		}
		return ActSiLU, nil
	default:
		if raw.HiddenAct != "" && raw.HiddenAct != "silu" {
			return 0, fmt.Errorf("unsupported hidden_act %q (only silu is implemented)", raw.HiddenAct)
		}
		return ActSiLU, nil
	}
}

// resolveAttnOutputGate validates attention output gating (Spark 2.5's
// head-wise sigmoid g_proj and Laguna's per-head/per-element softplus g_proj),
// rejecting gate fields on other families and unsupported gate modes by name.
func resolveAttnOutputGate(raw *rawLlamaConfig) (bool, AttnGateAct, error) {
	if raw.ModelType != "qwen3_next" && raw.ModelType != "qwen3_5" && raw.ModelType != "qwen3_5_moe" && raw.ModelType != "sensenova_loop" && raw.AttnOutputGate != nil {
		return false, AttnGateNone, fmt.Errorf("attn_output_gate is not implemented for %q", raw.ModelType)
	}
	if raw.ModelType != "minicpm5_moe" && raw.UseGatedAttention != nil {
		return false, AttnGateNone, fmt.Errorf("use_gated_attention is not implemented for %q", raw.ModelType)
	}
	if raw.ModelType == "muse_glimmer" {
		return true, AttnGateSigmoid, nil
	}
	if raw.ModelType == "minicpm5_moe" {
		if raw.UseGatedAttention != nil && !*raw.UseGatedAttention {
			return false, AttnGateNone, fmt.Errorf("use_gated_attention=false is not supported for minicpm5_moe")
		}
		return true, AttnGateSigmoid, nil
	}
	if raw.ModelType == "lfm3" {
		// Lfm3Attention always gates each head's output by sigmoid(gate_proj(x));
		// the gate has no config key.
		if raw.HeadwiseAttnOutputGate != nil {
			return false, AttnGateNone, fmt.Errorf("headwise_attn_output_gate is only implemented for spark2_5, not %q", raw.ModelType)
		}
		if raw.GateAttnActMode != "" {
			return false, AttnGateNone, fmt.Errorf("gate_attn_act_mode=%q is only implemented for spark2_5, not %q", raw.GateAttnActMode, raw.ModelType)
		}
		return true, AttnGateSigmoid, nil
	}
	if raw.ModelType == "laguna" {
		if raw.HeadwiseAttnOutputGate != nil && *raw.HeadwiseAttnOutputGate {
			return false, AttnGateNone, fmt.Errorf("headwise_attn_output_gate=true is only implemented for spark2_5, not %q", raw.ModelType)
		}
		if raw.GateAttnActMode != "" {
			return false, AttnGateNone, fmt.Errorf("gate_attn_act_mode=%q is only implemented for spark2_5, not %q", raw.GateAttnActMode, raw.ModelType)
		}
		act, err := resolveLagunaGating(raw)
		if err != nil {
			return false, AttnGateNone, err
		}
		return act != AttnGateNone, act, nil
	}
	if raw.ModelType == "qwen3_next" || raw.ModelType == "qwen3_5" || raw.ModelType == "qwen3_5_moe" || raw.ModelType == "sensenova_loop" || raw.ModelType == "bailing_hybrid" {
		if raw.HeadwiseAttnOutputGate != nil && *raw.HeadwiseAttnOutputGate {
			return false, AttnGateNone, fmt.Errorf("headwise_attn_output_gate=true is only implemented for spark2_5, not %q", raw.ModelType)
		}
		if raw.GateAttnActMode != "" {
			return false, AttnGateNone, fmt.Errorf("gate_attn_act_mode=%q is only implemented for spark2_5, not %q", raw.GateAttnActMode, raw.ModelType)
		}
		if raw.ModelType == "bailing_hybrid" {
			switch raw.GatedAttnProjGranularityType {
			case "", "none":
				return false, AttnGateNone, nil
			case "head_wise":
				return true, AttnGateSigmoid, nil
			default:
				return false, AttnGateNone, fmt.Errorf("gated_attention_proj_granularity_type=%q is not implemented for bailing_hybrid (only head_wise or none)", raw.GatedAttnProjGranularityType)
			}
		}
		if raw.AttnOutputGate != nil && !*raw.AttnOutputGate {
			return false, AttnGateNone, fmt.Errorf("attn_output_gate=false is not implemented for %s", raw.ModelType)
		}
		return true, AttnGateSigmoid, nil
	}
	if raw.ModelType != "spark2_5" {
		if raw.HeadwiseAttnOutputGate != nil && *raw.HeadwiseAttnOutputGate {
			return false, AttnGateNone, fmt.Errorf("headwise_attn_output_gate=true is only implemented for spark2_5, not %q", raw.ModelType)
		}
		if raw.GateAttnActMode != "" {
			return false, AttnGateNone, fmt.Errorf("gate_attn_act_mode=%q is only implemented for spark2_5, not %q", raw.GateAttnActMode, raw.ModelType)
		}
		return false, AttnGateNone, nil
	}
	gated := raw.HeadwiseAttnOutputGate != nil && *raw.HeadwiseAttnOutputGate
	if gated && raw.GateAttnActMode != "" && raw.GateAttnActMode != "sigmoid" {
		return false, AttnGateNone, fmt.Errorf("gate_attn_act_mode=%q is not implemented (only sigmoid)", raw.GateAttnActMode)
	}
	if !gated {
		return false, AttnGateNone, nil
	}
	return true, AttnGateSigmoid, nil
}

// resolveGraniteScalars returns granite's four multipliers, defaulting each to 1.0 as
// HF's GraniteConfig does (so granite's default attention scale is 1.0, not
// 1/sqrt(head_dim)). For other families it returns attnScale 0, which Parse replaces
// with the standard scale, and rejects any multiplier the config sets.
func resolveGraniteScalars(raw *rawLlamaConfig) (embMul, attnScale, residMul, logitsScale float64, err error) {
	if raw.ModelType != "granite" && raw.ModelType != "granitemoehybrid" && raw.ModelType != "granitemoe" {
		if raw.EmbeddingMultiplier != nil {
			return 0, 0, 0, 0, fmt.Errorf("embedding_multiplier is only implemented for granite, granitemoe, and granitemoehybrid, not %q", raw.ModelType)
		}
		if raw.AttentionMultiplier != nil {
			return 0, 0, 0, 0, fmt.Errorf("attention_multiplier is only implemented for granite, granitemoe, and granitemoehybrid, not %q", raw.ModelType)
		}
		if raw.ResidualMultiplier != nil {
			return 0, 0, 0, 0, fmt.Errorf("residual_multiplier is only implemented for granite, granitemoe, and granitemoehybrid, not %q", raw.ModelType)
		}
		if raw.LogitsScaling != nil {
			return 0, 0, 0, 0, fmt.Errorf("logits_scaling is only implemented for granite, granitemoe, and granitemoehybrid, not %q", raw.ModelType)
		}
		return 1.0, 0, 1.0, 1.0, nil
	}

	embMul = 1.0
	if raw.EmbeddingMultiplier != nil {
		embMul = *raw.EmbeddingMultiplier
	}
	attnScale = 1.0
	if raw.AttentionMultiplier != nil {
		attnScale = *raw.AttentionMultiplier
	}
	residMul = 1.0
	if raw.ResidualMultiplier != nil {
		residMul = *raw.ResidualMultiplier
	}
	logitsScale = 1.0
	if raw.LogitsScaling != nil {
		logitsScale = *raw.LogitsScaling
	}

	for _, sc := range []struct {
		name string
		val  float64
	}{
		{"embedding_multiplier", embMul},
		{"attention_multiplier", attnScale},
		{"residual_multiplier", residMul},
		{"logits_scaling", logitsScale},
	} {
		if math.IsNaN(sc.val) || math.IsInf(sc.val, 0) || sc.val <= 0 {
			return 0, 0, 0, 0, fmt.Errorf("%s must be a positive finite number, got %g", sc.name, sc.val)
		}
	}
	return embMul, attnScale, residMul, logitsScale, nil
}
