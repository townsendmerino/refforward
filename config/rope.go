// RoPE resolution: theta, the scaling kind, YaRN's parameters, and the places
// HF configs may state them (top level, rope_scaling, rope_parameters).

package config

import (
	"bytes"
	"cmp"
	"encoding/json"
	"fmt"
	"math"

	"github.com/townsendmerino/refforward/internal/fmath"
)

// parseRopeParameters decodes rope_parameters, which is either a single flat
// rope object (most families) or a map keyed by layer type (olmo3).
func parseRopeParameters(modelType string, rawJSON json.RawMessage) (flat *rawRopeCfg, byLayer map[string]*rawRopeCfg, topTruncate *bool, err error) {
	trimmed := bytes.TrimSpace(rawJSON)
	if len(trimmed) == 0 || bytes.Equal(trimmed, []byte("null")) {
		return nil, nil, nil, nil
	}

	var entries map[string]json.RawMessage
	if err := json.Unmarshal(trimmed, &entries); err != nil {
		return nil, nil, nil, fmt.Errorf("parse rope_parameters: %w", err)
	}

	nested := false
	for k, v := range entries {
		tv := bytes.TrimSpace(v)
		if (len(tv) > 0 && tv[0] == '{') || k == "full_attention" || k == "sliding_attention" {
			nested = true
			break
		}
	}
	if !nested {
		var rc rawRopeCfg
		if err := json.Unmarshal(trimmed, &rc); err != nil {
			return nil, nil, nil, fmt.Errorf("parse rope_parameters: %w", err)
		}
		return &rc, nil, nil, nil
	}

	if modelType != "olmo3" && modelType != "spark2_5" && modelType != "laguna" && modelType != "gemma3" && modelType != "gemma4" && modelType != "aion_instruct" {
		return nil, nil, nil, fmt.Errorf("per-layer-type rope_parameters is not implemented for %q", modelType)
	}

	byLayer = make(map[string]*rawRopeCfg, len(entries))
	for k, v := range entries {
		tv := bytes.TrimSpace(v)
		switch k {
		case "full_attention", "sliding_attention":
			if bytes.Equal(tv, []byte("null")) {
				continue
			}
			var rc rawRopeCfg
			if err := json.Unmarshal(tv, &rc); err != nil {
				return nil, nil, nil, fmt.Errorf("parse rope_parameters.%s: %w", k, err)
			}
			byLayer[k] = &rc
		case "truncate":
			var b bool
			if err := json.Unmarshal(tv, &b); err != nil {
				return nil, nil, nil, fmt.Errorf("parse rope_parameters.truncate: %w", err)
			}
			topTruncate = &b
		case "rope_theta", "rope_type":
			// Laguna checkpoints saved by HF transformers 5.x serialize default
			// flat rope_theta/rope_type alongside per-layer-type dicts.
			if modelType != "laguna" {
				return nil, nil, nil, fmt.Errorf("rope_parameters key %q is not implemented", k)
			}
		default:
			return nil, nil, nil, fmt.Errorf("rope_parameters key %q is not implemented", k)
		}
	}
	return nil, byLayer, topTruncate, nil
}

// resolvePerLayerRoPE resolves separate RoPE configurations for full_attention
// and sliding_attention layers on families that carry per-layer-type
// rope_parameters (olmo3, spark2_5, laguna, aion_instruct).
func resolvePerLayerRoPE(raw *rawLlamaConfig, flat *rawRopeCfg, byLayer map[string]*rawRopeCfg, topTruncate *bool, headDim int) (map[string]RoPE, error) {
	if (flat != nil || byLayer != nil) && raw.RopeScaling != nil {
		return nil, fmt.Errorf("%s config sets both rope_parameters and rope_scaling", raw.ModelType)
	}
	fullRaw := byLayer["full_attention"]
	slidingRaw := byLayer["sliding_attention"]
	if fullRaw == nil {
		if raw.RopeScaling != nil {
			fullRaw = raw.RopeScaling
		} else if flat != nil {
			fullRaw = flat
		} else if raw.ModelType == "laguna" {
			theta := 500000.0
			partial := 0.5
			fullRaw = &rawRopeCfg{RopeType: "default", RopeTheta: &theta, PartialRotaryFactor: &partial}
		} else if raw.ModelType == "aion_instruct" && byLayer == nil {
			// AionInstructConfig.convert_rope_params_to_dict: with no rope_parameters
			// at all, full-attention layers default to YaRN.
			factor, origMaxPos, betaFast, betaSlow := 16.0, 2048, 32.0, 1.0
			fullRaw = &rawRopeCfg{RopeType: "yarn", Factor: &factor, OriginalMaxPositionEmbeddings: &origMaxPos, BetaFast: &betaFast, BetaSlow: &betaSlow}
		}
	}
	if slidingRaw == nil {
		// A flat rope_parameters / rope_scaling object applies to every layer type
		// (Spark 2.5; Aion Instruct when no per-layer-type keys are given).
		if raw.ModelType == "spark2_5" || (raw.ModelType == "aion_instruct" && byLayer == nil) {
			if raw.RopeScaling != nil {
				slidingRaw = raw.RopeScaling
			} else if flat != nil {
				slidingRaw = flat
			}
		} else if raw.ModelType == "laguna" {
			if raw.SWARopeParameters != nil {
				slidingRaw = raw.SWARopeParameters
			} else {
				theta := 10000.0
				partial := 1.0
				slidingRaw = &rawRopeCfg{RopeType: "default", RopeTheta: &theta, PartialRotaryFactor: &partial}
			}
		}
	}

	fullRoPE, _, _, err := buildRoPE(raw.ModelType, "rope_parameters.full_attention", fullRaw, nil, raw.RopeTheta, raw.PartialRotaryFactor, headDim, raw.MaxPositionEmbeddings, topTruncate)
	if err != nil {
		return nil, err
	}
	slidingRoPE, _, _, err := buildRoPE(raw.ModelType, "rope_parameters.sliding_attention", slidingRaw, nil, raw.RopeTheta, raw.PartialRotaryFactor, headDim, raw.MaxPositionEmbeddings, topTruncate)
	if err != nil {
		return nil, err
	}
	return map[string]RoPE{
		"full_attention":    fullRoPE,
		"sliding_attention": slidingRoPE,
	}, nil
}

// resolveUniformRoPE resolves the shared RoPE config (and Ministral 3's optional
// query scaling) for families whose RoPE layers all share one parameter set.
func resolveUniformRoPE(raw *rawLlamaConfig, flatParams *rawRopeCfg, headDim int) (RoPE, float64, int, error) {
	if raw.ModelType == "ministral3" && flatParams == nil && raw.RopeScaling == nil {
		if raw.PartialRotaryFactor != nil && *raw.PartialRotaryFactor != 1.0 {
			return RoPE{}, 0, 0, fmt.Errorf("partial_rotary_factor=%g is not implemented for %q", *raw.PartialRotaryFactor, raw.ModelType)
		}
		// HF's Ministral3Config.__post_init__ populates these defaults when
		// rope_parameters is omitted.
		theta := defaultRopeTheta("ministral3")
		if raw.RopeTheta != nil {
			theta = *raw.RopeTheta
		}
		if math.IsNaN(theta) || math.IsInf(theta, 0) || theta <= 0 {
			return RoPE{}, 0, 0, fmt.Errorf("rope_theta must be positive, got %g", theta)
		}
		r := RoPE{
			Type:         "yarn",
			Theta:        theta,
			RotaryDim:    headDim,
			Factor:       16.0,
			OrigMaxPos:   16384,
			BetaFast:     32.0,
			BetaSlow:     1.0,
			MScale:       1.0,
			MScaleAllDim: 1.0,
			Truncate:     true,
		}
		return r, 0.1, 16384, nil
	}
	return buildRoPE(raw.ModelType, "rope_parameters", flatParams, raw.RopeScaling, raw.RopeTheta, raw.PartialRotaryFactor, headDim, raw.MaxPositionEmbeddings, nil)
}

// buildRoPE validates and merges a primary rope_parameters object and an optional
// legacy rope_scaling object into a resolved RoPE config. Values that disagree
// between sources are an error rather than a silent choice.
func buildRoPE(modelType, primaryField string, primary, legacy *rawRopeCfg, topTheta, topPartial *float64, headDim, maxPos int, topTruncate *bool) (RoPE, float64, int, error) {
	if err := checkRopeFields(primaryField, modelType, primary); err != nil {
		return RoPE{}, 0, 0, err
	}
	if err := checkRopeFields("rope_scaling", modelType, legacy); err != nil {
		return RoPE{}, 0, 0, err
	}

	kindPrimary := normalizeRopeKind(modelType, ropeKindOf(primary))
	kindLegacy := normalizeRopeKind(modelType, ropeKindOf(legacy))
	if kindPrimary != "" && kindLegacy != "" && kindPrimary != kindLegacy {
		return RoPE{}, 0, 0, fmt.Errorf("conflicting rope_scaling kind %q and %s kind %q", kindLegacy, primaryField, kindPrimary)
	}
	kind := cmp.Or(kindPrimary, kindLegacy, "default")

	theta, err := resolveTheta(modelType, primaryField, primary, legacy, topTheta)
	if err != nil {
		return RoPE{}, 0, 0, err
	}

	if kind == "proportional" {
		if modelType != "gemma4" {
			return RoPE{}, 0, 0, fmt.Errorf("%s kind %q is only implemented for gemma4, not %q", primaryField, kind, modelType)
		}
		src := primary
		srcField := primaryField
		if src == nil || (kindPrimary == "" && kindLegacy != "") {
			src = legacy
			srcField = "rope_scaling"
		}
		if topPartial != nil && (src == nil || src.PartialRotaryFactor == nil) {
			cp := cloneRawRope(src)
			if cp == nil {
				cp = &rawRopeCfg{}
			}
			cp.PartialRotaryFactor = topPartial
			src = cp
		}
		r, err := buildProportionalRoPE(srcField, src, theta, headDim)
		if err != nil {
			return RoPE{}, 0, 0, err
		}
		return r, 0, 0, nil
	}

	rotaryDim, err := resolveRotaryDim(modelType, primaryField, primary, legacy, topPartial, headDim)
	if err != nil {
		return RoPE{}, 0, 0, err
	}

	mropeLayout, mropeSection, err := resolveMRoPE(modelType, primaryField, primary, legacy, rotaryDim)
	if err != nil {
		return RoPE{}, 0, 0, err
	}

	src := primary
	srcField := primaryField
	if src == nil || (kindPrimary == "" && kindLegacy != "") {
		src = legacy
		srcField = "rope_scaling"
	}

	queryBeta, err := resolveLlama4ScalingBeta(primary, legacy)
	if err != nil {
		return RoPE{}, 0, 0, err
	}
	var queryOrigPos int
	if src != nil && src.OriginalMaxPositionEmbeddings != nil {
		queryOrigPos = *src.OriginalMaxPositionEmbeddings
	}
	if queryBeta > 0 && queryOrigPos <= 0 {
		return RoPE{}, 0, 0, fmt.Errorf("llama_4_scaling_beta=%g requires positive original_max_position_embeddings", queryBeta)
	}

	switch kind {
	case "default":
		return RoPE{
			Type:         "default",
			Theta:        theta,
			RotaryDim:    rotaryDim,
			MRoPELayout:  mropeLayout,
			MRoPESection: mropeSection,
		}, queryBeta, queryOrigPos, nil

	case "linear":
		if src == nil || src.Factor == nil || math.IsNaN(*src.Factor) || math.IsInf(*src.Factor, 0) || *src.Factor <= 0 {
			return RoPE{}, 0, 0, fmt.Errorf("%s kind %q requires positive factor", srcField, kind)
		}
		return RoPE{
			Type:         "linear",
			Theta:        theta,
			RotaryDim:    rotaryDim,
			MRoPELayout:  mropeLayout,
			MRoPESection: mropeSection,
			Factor:       *src.Factor,
		}, queryBeta, queryOrigPos, nil

	case "dynamic":
		if maxPos <= 0 {
			return RoPE{}, 0, 0, fmt.Errorf("%s kind %q requires positive max_position_embeddings, got %d", srcField, kind, maxPos)
		}
		if src == nil || src.Factor == nil || math.IsNaN(*src.Factor) || math.IsInf(*src.Factor, 0) || *src.Factor <= 0 {
			return RoPE{}, 0, 0, fmt.Errorf("%s kind %q requires positive factor", srcField, kind)
		}
		theta, err = hunyuanAlphaTheta(modelType, srcField, src, theta, headDim)
		if err != nil {
			return RoPE{}, 0, 0, err
		}
		return RoPE{
			Type:         "dynamic",
			Theta:        theta,
			RotaryDim:    rotaryDim,
			MRoPELayout:  mropeLayout,
			MRoPESection: mropeSection,
			Factor:       *src.Factor,
		}, queryBeta, queryOrigPos, nil

	case "yarn":
		r, err := buildYaRN(srcField, src, theta, maxPos, topTruncate)
		if err != nil {
			return RoPE{}, 0, 0, err
		}
		r.RotaryDim = rotaryDim
		r.MRoPELayout = mropeLayout
		r.MRoPESection = mropeSection
		return r, queryBeta, r.OrigMaxPos, nil

	case "llama3":
		if src == nil || src.Factor == nil || math.IsNaN(*src.Factor) || math.IsInf(*src.Factor, 0) || *src.Factor <= 0 {
			return RoPE{}, 0, 0, fmt.Errorf("%s kind %q requires positive factor", srcField, kind)
		}
		if src.LowFreqFactor == nil || math.IsNaN(*src.LowFreqFactor) || math.IsInf(*src.LowFreqFactor, 0) || *src.LowFreqFactor <= 0 {
			return RoPE{}, 0, 0, fmt.Errorf("%s kind %q requires positive low_freq_factor", srcField, kind)
		}
		if src.HighFreqFactor == nil || math.IsNaN(*src.HighFreqFactor) || math.IsInf(*src.HighFreqFactor, 0) || *src.HighFreqFactor <= 0 {
			return RoPE{}, 0, 0, fmt.Errorf("%s kind %q requires positive high_freq_factor", srcField, kind)
		}
		if *src.LowFreqFactor > *src.HighFreqFactor {
			return RoPE{}, 0, 0, fmt.Errorf("%s kind %q requires low_freq_factor (%g) <= high_freq_factor (%g)", srcField, kind, *src.LowFreqFactor, *src.HighFreqFactor)
		}
		if src.OriginalMaxPositionEmbeddings == nil || *src.OriginalMaxPositionEmbeddings <= 0 {
			return RoPE{}, 0, 0, fmt.Errorf("%s kind %q requires positive original_max_position_embeddings", srcField, kind)
		}
		return RoPE{
			Type:           "llama3",
			Theta:          theta,
			RotaryDim:      rotaryDim,
			MRoPELayout:    mropeLayout,
			MRoPESection:   mropeSection,
			Factor:         *src.Factor,
			OrigMaxPos:     *src.OriginalMaxPositionEmbeddings,
			LowFreqFactor:  *src.LowFreqFactor,
			HighFreqFactor: *src.HighFreqFactor,
		}, queryBeta, *src.OriginalMaxPositionEmbeddings, nil

	default:
		return RoPE{}, 0, 0, fmt.Errorf("%s kind %q is not implemented", srcField, kind)
	}
}

func ropeKindOf(rc *rawRopeCfg) string {
	if rc == nil {
		return ""
	}
	return cmp.Or(rc.RopeType, rc.Type)
}

// normalizeRopeKind maps HF's legacy type="mrope" onto "default" for M-RoPE
// families (matching Qwen2_5_VLTextConfig.convert_rope_params_to_dict), while
// leaving "mrope" untouched on 1D-RoPE families so buildRoPE rejects it by name.
func normalizeRopeKind(modelType, kind string) string {
	if kind == "mrope" && mropeLayoutFor(modelType) != MRoPENone {
		return "default"
	}
	return kind
}

func checkRopeFields(field, modelType string, rc *rawRopeCfg) error {
	if rc == nil {
		return nil
	}
	if rc.Alpha != nil && *rc.Alpha != 0 {
		if modelType != "hunyuan_v1_dense" && modelType != "hunyuan_v1_moe" {
			return fmt.Errorf("%s.alpha is only implemented for hunyuan_v1_dense and hunyuan_v1_moe, not %q", field, modelType)
		}
		if a := *rc.Alpha; math.IsNaN(a) || math.IsInf(a, 0) || a < 0 {
			return fmt.Errorf("%s.alpha must be finite and non-negative, got %g", field, a)
		}
		if kind := ropeKindOf(rc); kind != "dynamic" {
			return fmt.Errorf("%s.alpha is only implemented for kind \"dynamic\", not %q", field, kind)
		}
	}
	if len(rc.ShortFactor) > 0 || len(rc.LongFactor) > 0 {
		return fmt.Errorf("%s longrope short_factor/long_factor is not implemented", field)
	}
	if rc.Llama4ScalingBeta != nil {
		if modelType != "ministral3" {
			return fmt.Errorf("llama_4_scaling_beta is only implemented for ministral3, not %q", modelType)
		}
		b := *rc.Llama4ScalingBeta
		if math.IsNaN(b) || math.IsInf(b, 0) || b < 0 {
			return fmt.Errorf("%s.llama_4_scaling_beta must be finite and non-negative, got %g", field, b)
		}
	}
	return nil
}

// hunyuanAlphaTheta is HunYuan V1's DynamicNTKAlphaRotary: a "dynamic" rope object with a non-zero alpha replaces the
// base with theta * alpha^(head_dim/(head_dim-2)), once, for every sequence length inside max_position_embeddings (the
// released hunyuan_v1_dense and hunyuan_v1_moe configs all set alpha). Without alpha the base is theta.
func hunyuanAlphaTheta(modelType, srcField string, src *rawRopeCfg, theta float64, headDim int) (float64, error) {
	if src == nil || src.Alpha == nil || *src.Alpha == 0 {
		return theta, nil
	}
	if headDim <= 2 {
		return 0, fmt.Errorf("%s.alpha requires head_dim > 2 for %s, got %d", srcField, modelType, headDim)
	}
	return theta * fmath.Pow(*src.Alpha, float64(headDim)/float64(headDim-2)), nil
}

// resolveRotaryDim resolves partial_rotary_factor into the leading number of
// head_dim channels rotated by RoPE. Only families whose HF modeling code
// implements partial rotary (spark2_5, glm_ocr) allow a factor below 1.0.
func resolveRotaryDim(modelType, primaryField string, primary, legacy *rawRopeCfg, topPartial *float64, headDim int) (int, error) {
	factor := 1.0
	has := false
	set := func(src string, f *float64) error {
		if f == nil {
			return nil
		}
		if has && *f != factor {
			return fmt.Errorf("conflicting partial_rotary_factor (%g and %s=%g)", factor, src, *f)
		}
		factor = *f
		has = true
		return nil
	}
	if err := set("partial_rotary_factor", topPartial); err != nil {
		return 0, err
	}
	if primary != nil {
		if err := set(primaryField+".partial_rotary_factor", primary.PartialRotaryFactor); err != nil {
			return 0, err
		}
	}
	if legacy != nil {
		if err := set("rope_scaling.partial_rotary_factor", legacy.PartialRotaryFactor); err != nil {
			return 0, err
		}
	}
	if !has {
		switch modelType {
		case "glm4_moe":
			// Glm4MoeConfig.__post_init__ defaults partial_rotary_factor to 0.5.
			factor = 0.5
			has = true
		case "glm", "glm4":
			// GlmConfig and Glm4Config default partial_rotary_factor to 0.5.
			factor = 0.5
			has = true
		case "qwen3_next", "qwen3_5", "qwen3_5_moe", "stablelm":
			// Qwen3-Next, Qwen3.5, and StableLM default partial_rotary_factor to 0.25.
			factor = 0.25
			has = true
		default:
			return headDim, nil
		}
	}
	if factor == 1.0 {
		return headDim, nil
	}
	switch modelType {
	case "spark2_5", "glm_ocr", "glm4_moe", "laguna", "qwen3_next", "qwen3_5", "qwen3_5_moe",
		"glm", "glm4", "stablelm", "qwen":
	default:
		return 0, fmt.Errorf("partial_rotary_factor=%g is not implemented for %q", factor, modelType)
	}
	if math.IsNaN(factor) || math.IsInf(factor, 0) || factor <= 0 || factor > 1.0 {
		return 0, fmt.Errorf("partial_rotary_factor must be in (0, 1], got %g", factor)
	}
	rotaryDim := int(float64(headDim) * factor)
	if rotaryDim <= 0 || rotaryDim%2 != 0 || rotaryDim > headDim {
		return 0, fmt.Errorf("partial_rotary_factor=%g with head_dim=%d yields invalid rotary_dim=%d (must be positive even <= head_dim)", factor, headDim, rotaryDim)
	}
	return rotaryDim, nil
}

func resolveTheta(modelType, primaryField string, primary, legacy *rawRopeCfg, topTheta *float64) (float64, error) {
	theta := defaultRopeTheta(modelType)
	if topTheta != nil {
		theta = *topTheta
	}
	if primary != nil && primary.RopeTheta != nil {
		if topTheta != nil && *topTheta != *primary.RopeTheta {
			return 0, fmt.Errorf("conflicting rope_theta (%g) and %s.rope_theta (%g)", *topTheta, primaryField, *primary.RopeTheta)
		}
		theta = *primary.RopeTheta
	}
	if legacy != nil && legacy.RopeTheta != nil {
		if (topTheta != nil && *topTheta != *legacy.RopeTheta) ||
			(primary != nil && primary.RopeTheta != nil && *primary.RopeTheta != *legacy.RopeTheta) {
			return 0, fmt.Errorf("conflicting rope_theta (%g) and rope_scaling.rope_theta (%g)", theta, *legacy.RopeTheta)
		}
		theta = *legacy.RopeTheta
	}
	if math.IsNaN(theta) || math.IsInf(theta, 0) || theta <= 0 {
		return 0, fmt.Errorf("rope_theta must be positive, got %g", theta)
	}
	return theta, nil
}

func resolveLlama4ScalingBeta(primary, legacy *rawRopeCfg) (float64, error) {
	var beta float64
	hasPrimary := primary != nil && primary.Llama4ScalingBeta != nil
	hasLegacy := legacy != nil && legacy.Llama4ScalingBeta != nil
	if hasPrimary && hasLegacy && *primary.Llama4ScalingBeta != *legacy.Llama4ScalingBeta {
		return 0, fmt.Errorf("conflicting llama_4_scaling_beta (%g vs %g)", *primary.Llama4ScalingBeta, *legacy.Llama4ScalingBeta)
	}
	if hasPrimary {
		beta = *primary.Llama4ScalingBeta
	} else if hasLegacy {
		beta = *legacy.Llama4ScalingBeta
	}
	return beta, nil
}
