// Rotary position embeddings: standard 1D RoPE, YaRN frequency blending, partial
// rotary prefixes, and three-stream M-RoPE (chunked, interleaved, and pairwise).

package forward

import (
	"math"

	"github.com/townsendmerino/refforward/config"
	"github.com/townsendmerino/refforward/internal/fmath"
)

// ropeInvFreq returns RoPE's per-pair rotation rates, theta^(-2i/rotaryDim) for
// i in [0, rotaryDim/2): pair 0 turns one radian per position, later pairs ever
// slower. For partial RoPE (rotaryDim < headDim), the denominator is rotaryDim,
// matching HF's compute_default_rope_parameters and Spark 2.5's compute_rope_cos_sin.
func ropeInvFreq(rotaryDim int, theta float64) []float64 {
	half := rotaryDim / 2
	inv := make([]float64, half)
	for i := range half {
		inv[i] = 1.0 / fmath.Pow(theta, float64(2*i)/float64(rotaryDim))
	}
	return inv
}

// linearInvFreq returns linearly scaled RoPE inverse frequencies
// (_compute_linear_scaling_rope_parameters in HF modeling_rope_utils.py):
// default inverse frequencies divided by factor.
func linearInvFreq(rotaryDim int, theta, factor float64) []float64 {
	inv := ropeInvFreq(rotaryDim, theta)
	for i := range inv {
		inv[i] /= factor
	}
	return inv
}

// llama3InvFreq returns Llama 3 / Llama 4 smooth-frequency RoPE inverse frequencies
// (_compute_llama3_parameters in HF modeling_rope_utils.py).
// When LowFreqFactor == HighFreqFactor (Llama 4 Scout), the smooth band is empty:
// wavelengths strictly greater than OrigMaxPos/LowFreqFactor are divided by Factor,
// and all others are unchanged.
func llama3InvFreq(rotaryDim int, r config.RoPE) []float64 {
	inv := ropeInvFreq(rotaryDim, r.Theta)
	oldCtx := float64(r.OrigMaxPos)
	lowWavelen := oldCtx / r.LowFreqFactor
	highWavelen := oldCtx / r.HighFreqFactor
	for i, f := range inv {
		wavelen := 2 * math.Pi / f
		switch {
		case wavelen > lowWavelen:
			inv[i] = f / r.Factor
		case wavelen < highWavelen || r.HighFreqFactor == r.LowFreqFactor:
			// high frequency: unchanged
		default:
			smooth := (oldCtx/wavelen - r.LowFreqFactor) / (r.HighFreqFactor - r.LowFreqFactor)
			inv[i] = float64((1-smooth)*(f/r.Factor)) + float64(smooth*f)
		}
	}
	return inv
}

// proportionalInvFreq returns Gemma 4's proportional partial RoPE inverse
// frequencies (_compute_proportional_rope_parameters in HF modeling_rope_utils.py).
// Unlike standard partial RoPE, the exponent denominator is the full headDim,
// the returned slice spans all headDim/2 pairs (so NeoX rotate_half pairs
// (i, i+headDim/2) across the full head), and trailing pairs past ropeAngles
// carry zero frequency (identity rotation).
func proportionalInvFreq(headDim int, r config.RoPE) []float64 {
	half := headDim / 2
	ropeAngles := r.RotaryDim / 2
	factor := r.Factor
	if factor == 0 {
		factor = 1.0
	}
	inv := make([]float64, half)
	for i := range ropeAngles {
		inv[i] = (1.0 / fmath.Pow(r.Theta, float64(2*i)/float64(headDim))) / factor
	}
	return inv
}

// yarnMScale computes YaRN's temperature factor, 0.1*mscale*ln(scale) + 1.0
// (or 1.0 when scale <= 1), from Peng et al. (2023) as implemented in Hugging
// Face's modeling_rope_utils._compute_yarn_parameters.
func yarnMScale(scale, mscale float64) float64 {
	if scale <= 1 {
		return 1.0
	}
	return float64(0.1*mscale*fmath.Log(scale)) + 1.0
}

// yarnAttentionFactor returns the cos/sin amplitude multiplier for YaRN RoPE.
// An explicit attention_factor in config wins; otherwise, when both mscale and
// mscale_all_dim are non-zero (Ministral 3), HF uses the ratio
// get_mscale(factor, mscale) / get_mscale(factor, mscale_all_dim); otherwise it
// falls back to get_mscale(factor, 1).
func yarnAttentionFactor(r config.RoPE) float64 {
	if r.AttentionFactor > 0 {
		return r.AttentionFactor
	}
	if r.MScale != 0 && r.MScaleAllDim != 0 {
		return yarnMScale(r.Factor, r.MScale) / yarnMScale(r.Factor, r.MScaleAllDim)
	}
	return yarnMScale(r.Factor, 1.0)
}

// yarnInvFreq returns YaRN's blended per-pair inverse frequencies and cos/sin
// attention factor, matching Hugging Face's _compute_yarn_parameters.
//
// Each dimension pair completes OrigMaxPos / (2*pi*theta^(2i/rotaryDim)) full
// rotations across the pretrained context. High-frequency pairs above BetaFast
// rotations keep their original extrapolation frequencies (1 / base^(2i/d));
// low-frequency pairs below BetaSlow rotations are linearly interpolated
// (divided by Factor); intermediate pairs ramp linearly between the two.
func yarnInvFreq(rotaryDim int, r config.RoPE) ([]float64, float64) {
	dim := float64(rotaryDim)
	half := rotaryDim / 2
	base := r.Theta
	factor := r.Factor
	origMaxPos := float64(r.OrigMaxPos)

	// Inverse of the rotation-count formula: pair index where a frequency makes
	// numRotations full turns over origMaxPos tokens.
	findCorrectionDim := func(numRotations float64) float64 {
		return (dim * fmath.Log(origMaxPos/(numRotations*2*math.Pi))) / (2 * fmath.Log(base))
	}
	low := findCorrectionDim(r.BetaFast)
	high := findCorrectionDim(r.BetaSlow)
	if r.Truncate {
		low = math.Floor(low)
		high = math.Ceil(high)
	}
	low = max(low, 0)
	high = min(high, dim-1)
	if low == high {
		high += 0.001 // prevent division by zero in the ramp, matching HF
	}

	inv := make([]float64, half)
	for i := range half {
		posFreq := fmath.Pow(base, float64(2*i)/dim)
		invExtrap := 1.0 / posFreq
		invInterp := 1.0 / (factor * posFreq)
		ramp := min(max((float64(i)-low)/(high-low), 0), 1)
		extrapFactor := 1.0 - ramp
		inv[i] = float64(invInterp*(1.0-extrapFactor)) + float64(invExtrap*extrapFactor)
	}
	return inv, yarnAttentionFactor(r)
}

// mropeStreamMap returns the position-stream index (0=temporal, 1=height, 2=width)
// assigned to each rotary frequency pair i in [0, half).
//
//   - MRoPEChunked (Qwen2.5-VL, apply_multimodal_rotary_pos_emb) and MRoPEPairwise
//     (GLM-OCR, GlmOcrTextRotaryEmbedding.apply_mrope): contiguous bands matching
//     freqs.split(mrope_section, dim=-1):
//     [0, s0)            -> stream 0 (T, highest frequencies)
//     [s0, s0+s1)        -> stream 1 (H, middle frequencies)
//     [s0+s1, s0+s1+s2)  -> stream 2 (W, lowest frequencies)
//     Chunked rotates NeoX pairs (i, i+half); Pairwise rotates adjacent pairs (2i, 2i+1).
//
//   - MRoPEInterleaved (Qwen3-VL, Qwen3VLTextRotaryEmbedding.apply_interleaved_mrope):
//     reorganizes the bands into [T, H, W, T, H, W, ..., T, T] so all three streams
//     span the frequency spectrum. Starting from all stream 0 (T), it overwrites
//     slice(1, 3*s1, 3) with stream 1 (H) and slice(2, 3*s2, 3) with stream 2 (W),
//     leaving every other index (k%3==0 and any tail past 3*s1 / 3*s2) on stream 0 (T).
func mropeStreamMap(layout config.MRoPELayout, section [3]int, half int) []int {
	// 1D RoPE (MRoPENone, or MRoPEPairwise with zero section for GPT-J interleaved
	// RoPE on Cohere/Cohere2) uses scalar position stream 0 on every pair.
	if layout == config.MRoPENone || section == [3]int{} {
		return nil
	}
	streams := make([]int, half)
	switch layout {
	case config.MRoPEChunked, config.MRoPEPairwise:
		s0, s1 := section[0], section[1]
		for i := range half {
			switch {
			case i < s0:
				streams[i] = 0
			case i < s0+s1:
				streams[i] = 1
			default:
				streams[i] = 2
			}
		}
	case config.MRoPEInterleaved:
		// All indices start at 0 (T); overwrite H at 1,4,7,... and W at 2,5,8,...
		for k := 1; k < section[1]*3 && k < half; k += 3 {
			streams[k] = 1
		}
		for k := 2; k < section[2]*3 && k < half; k += 3 {
			streams[k] = 2
		}
	}
	return streams
}

// applyRoPE rotates the leading 2*len(invFreq) channels of each head in place
// using the 3-stream position pos (temporal, height, width), scaling cos and sin
// by attnFactor (1.0 except YaRN). Trailing channels beyond 2*len(invFreq) are
// left untouched (partial RoPE, e.g. Spark 2.5 full_attention layers).
//
// For 1D RoPE (layout == MRoPENone), every pair uses pos[0]. For M-RoPE,
// frequency pair i uses pos[streams[i]] (see mropeStreamMap).
//
// Channel pairing depends on layout:
//   - MRoPEPairwise (GLM-OCR, rotate_half_llm): adjacent elements (2i, 2i+1).
//   - All other layouts (NeoX rotate_half): half-split elements (i, i+half) within
//     the rotary prefix head[:2*half].
func applyRoPE(vec []float64, nHeads, headDim int, pos [3]int, invFreq []float64, attnFactor float64, layout config.MRoPELayout, streams []int) {
	half := len(invFreq)
	for h := range nHeads {
		head := vec[h*headDim : (h+1)*headDim]
		for i := range half {
			p := pos[0]
			if streams != nil {
				p = pos[streams[i]]
			}
			angle := float64(p) * invFreq[i]
			c, s := fmath.Cos(angle)*attnFactor, fmath.Sin(angle)*attnFactor
			var i1, i2 int
			if layout == config.MRoPEPairwise {
				i1, i2 = 2*i, 2*i+1
			} else {
				i1, i2 = i, i+half
			}
			x1 := head[i1]
			x2 := head[i2]
			head[i1] = float64(x1*c) - float64(x2*s)
			head[i2] = float64(x2*c) + float64(x1*s)
		}
	}
}

// applyRoPEInterleave implements DeepSeek V3 / Kimi K2's interleaved RoPE
// (apply_rotary_pos_emb_interleave in modeling_deepseek_v3.py when
// rope_interleave=True): adjacent input pairs (2i, 2i+1) are rotated by angle
// pos[0]*invFreq[i] and written out in half-split NeoX order (i, i+half).
func applyRoPEInterleave(vec []float64, nHeads, headDim int, pos [3]int, invFreq []float64, attnFactor float64) {
	half := len(invFreq)
	tmp := make([]float64, 2*half)
	for h := range nHeads {
		head := vec[h*headDim : (h+1)*headDim]
		for i := range half {
			angle := float64(pos[0]) * invFreq[i]
			c, s := fmath.Cos(angle)*attnFactor, fmath.Sin(angle)*attnFactor
			x1 := head[2*i]
			x2 := head[2*i+1]
			tmp[i] = float64(x1*c) - float64(x2*s)
			tmp[i+half] = float64(x2*c) + float64(x1*s)
		}
		copy(head[:2*half], tmp)
	}
}
