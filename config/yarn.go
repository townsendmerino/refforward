// YaRN rotary scaling parameter validation and defaults.

package config

import (
	"fmt"
	"math"
)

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
