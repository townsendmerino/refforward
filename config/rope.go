// RoPE resolution: theta, the scaling kind, YaRN's parameters, and the places
// HF configs may state them (top level, rope_scaling, rope_parameters).

package config

import (
	"bytes"
	"cmp"
	"encoding/json"
	"fmt"
	"math"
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

	if modelType != "olmo3" {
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
		default:
			return nil, nil, nil, fmt.Errorf("rope_parameters key %q is not implemented", k)
		}
	}
	return nil, byLayer, topTruncate, nil
}

// resolveOlmo3RoPE resolves Olmo 3's separate RoPE configurations for
// full_attention and sliding_attention layers.
func resolveOlmo3RoPE(raw *rawLlamaConfig, flat *rawRopeCfg, byLayer map[string]*rawRopeCfg, topTruncate *bool) (map[string]RoPE, error) {
	if (flat != nil || byLayer != nil) && raw.RopeScaling != nil {
		return nil, fmt.Errorf("olmo3 config sets both rope_parameters and rope_scaling")
	}
	fullRaw := byLayer["full_attention"]
	slidingRaw := byLayer["sliding_attention"]
	if fullRaw == nil {
		if raw.RopeScaling != nil {
			fullRaw = raw.RopeScaling
		} else if flat != nil {
			fullRaw = flat
		}
	}

	fullRoPE, _, _, err := buildRoPE(raw.ModelType, "rope_parameters.full_attention", fullRaw, nil, raw.RopeTheta, raw.MaxPositionEmbeddings, topTruncate)
	if err != nil {
		return nil, err
	}
	slidingRoPE, _, _, err := buildRoPE(raw.ModelType, "rope_parameters.sliding_attention", slidingRaw, nil, raw.RopeTheta, raw.MaxPositionEmbeddings, topTruncate)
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
func resolveUniformRoPE(raw *rawLlamaConfig, flatParams *rawRopeCfg) (RoPE, float64, int, error) {
	if raw.ModelType == "ministral3" && flatParams == nil && raw.RopeScaling == nil {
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
	return buildRoPE(raw.ModelType, "rope_parameters", flatParams, raw.RopeScaling, raw.RopeTheta, raw.MaxPositionEmbeddings, nil)
}

// buildRoPE validates and merges a primary rope_parameters object and an optional
// legacy rope_scaling object into a resolved RoPE config. Values that disagree
// between sources are an error rather than a silent choice.
func buildRoPE(modelType, primaryField string, primary, legacy *rawRopeCfg, topTheta *float64, maxPos int, topTruncate *bool) (RoPE, float64, int, error) {
	if err := checkRopeFields(primaryField, modelType, primary); err != nil {
		return RoPE{}, 0, 0, err
	}
	if err := checkRopeFields("rope_scaling", modelType, legacy); err != nil {
		return RoPE{}, 0, 0, err
	}

	kindPrimary := ropeKindOf(primary)
	kindLegacy := ropeKindOf(legacy)
	if kindPrimary != "" && kindLegacy != "" && kindPrimary != kindLegacy {
		return RoPE{}, 0, 0, fmt.Errorf("conflicting rope_scaling kind %q and %s kind %q", kindLegacy, primaryField, kindPrimary)
	}
	kind := cmp.Or(kindPrimary, kindLegacy, "default")

	theta, err := resolveTheta(modelType, primaryField, primary, legacy, topTheta)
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
		return RoPE{Type: "default", Theta: theta}, queryBeta, queryOrigPos, nil

	case "dynamic":
		if maxPos <= 0 {
			return RoPE{}, 0, 0, fmt.Errorf("%s kind %q requires positive max_position_embeddings, got %d", srcField, kind, maxPos)
		}
		if src == nil || src.Factor == nil || math.IsNaN(*src.Factor) || math.IsInf(*src.Factor, 0) || *src.Factor <= 0 {
			return RoPE{}, 0, 0, fmt.Errorf("%s kind %q requires positive factor", srcField, kind)
		}
		return RoPE{Type: "dynamic", Theta: theta, Factor: *src.Factor}, queryBeta, queryOrigPos, nil

	case "yarn":
		r, err := buildYaRN(srcField, src, theta, maxPos, topTruncate)
		if err != nil {
			return RoPE{}, 0, 0, err
		}
		return r, queryBeta, r.OrigMaxPos, nil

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

func checkRopeFields(field, modelType string, rc *rawRopeCfg) error {
	if rc == nil {
		return nil
	}
	if rc.PartialRotaryFactor != nil && *rc.PartialRotaryFactor != 1.0 {
		return fmt.Errorf("%s.partial_rotary_factor=%g is not implemented", field, *rc.PartialRotaryFactor)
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

func buildYaRN(field string, rc *rawRopeCfg, theta float64, maxPos int, topTruncate *bool) (RoPE, error) {
	if rc == nil || rc.OriginalMaxPositionEmbeddings == nil || *rc.OriginalMaxPositionEmbeddings <= 0 {
		return RoPE{}, fmt.Errorf("%s kind \"yarn\" requires positive original_max_position_embeddings", field)
	}
	origMaxPos := *rc.OriginalMaxPositionEmbeddings

	var factor float64
	if rc.Factor != nil {
		factor = *rc.Factor
	} else if maxPos > 0 {
		factor = float64(maxPos) / float64(origMaxPos)
	} else {
		return RoPE{}, fmt.Errorf("%s kind \"yarn\" requires positive factor or max_position_embeddings", field)
	}
	if math.IsNaN(factor) || math.IsInf(factor, 0) || factor <= 0 {
		return RoPE{}, fmt.Errorf("%s.factor must be positive, got %g", field, factor)
	}

	// HF's _compute_yarn_parameters treats missing or 0 beta_fast/beta_slow as 32/1.
	betaFast := 32.0
	if rc.BetaFast != nil && *rc.BetaFast != 0 {
		betaFast = *rc.BetaFast
	}
	if math.IsNaN(betaFast) || math.IsInf(betaFast, 0) || betaFast <= 0 {
		return RoPE{}, fmt.Errorf("%s.beta_fast must be positive, got %g", field, betaFast)
	}
	betaSlow := 1.0
	if rc.BetaSlow != nil && *rc.BetaSlow != 0 {
		betaSlow = *rc.BetaSlow
	}
	if math.IsNaN(betaSlow) || math.IsInf(betaSlow, 0) || betaSlow <= 0 {
		return RoPE{}, fmt.Errorf("%s.beta_slow must be positive, got %g", field, betaSlow)
	}

	var attnFactor float64
	if rc.AttentionFactor != nil {
		attnFactor = *rc.AttentionFactor
		if math.IsNaN(attnFactor) || math.IsInf(attnFactor, 0) || attnFactor <= 0 {
			return RoPE{}, fmt.Errorf("%s.attention_factor must be positive, got %g", field, attnFactor)
		}
	}
	var mscale float64
	if rc.MScale != nil {
		mscale = *rc.MScale
		if math.IsNaN(mscale) || math.IsInf(mscale, 0) || mscale < 0 {
			return RoPE{}, fmt.Errorf("%s.mscale must be finite and non-negative, got %g", field, mscale)
		}
	}
	var mscaleAllDim float64
	if rc.MScaleAllDim != nil {
		mscaleAllDim = *rc.MScaleAllDim
		if math.IsNaN(mscaleAllDim) || math.IsInf(mscaleAllDim, 0) || mscaleAllDim < 0 {
			return RoPE{}, fmt.Errorf("%s.mscale_all_dim must be finite and non-negative, got %g", field, mscaleAllDim)
		}
	}

	truncate := true
	if rc.Truncate != nil {
		truncate = *rc.Truncate
	} else if topTruncate != nil {
		truncate = *topTruncate
	}

	return RoPE{
		Type:            "yarn",
		Theta:           theta,
		Factor:          factor,
		OrigMaxPos:      origMaxPos,
		BetaFast:        betaFast,
		BetaSlow:        betaSlow,
		AttentionFactor: attnFactor,
		MScale:          mscale,
		MScaleAllDim:    mscaleAllDim,
		Truncate:        truncate,
	}, nil
}
