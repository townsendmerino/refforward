package forward

import (
	"math"
	"runtime"
	"sync"

	"github.com/townsendmerino/refforward/config"
	"github.com/townsendmerino/refforward/safetensors"
)

// rmsNorm computes y_i = (x_i / sqrt(mean(x^2) + eps)) * w_i.
func rmsNorm(x, w []float64, eps float64) []float64 {
	var sumSq float64
	for _, v := range x {
		sumSq += v * v
	}
	invRMS := 1.0 / math.Sqrt(sumSq/float64(len(x))+eps)
	y := make([]float64, len(x))
	for i := range x {
		y[i] = x[i] * invRMS * w[i]
	}
	return y
}

// weightMatrix presents rows of a stored tensor as a logical [outDim, inDim]
// matrix without copying them.
//
// A contiguous matrix (blockRows == 0) maps logical row r to stored row r. A grouped
// matrix picks rows out of a fused tensor laid out in repeating groups of
// strideRows rows: it takes blockRows consecutive rows starting groupOffset rows into
// each group. Logical row r is block r/blockRows, row r%blockRows within it, so its
// stored row is (r/blockRows)*strideRows + groupOffset + r%blockRows.
type weightMatrix struct {
	view        safetensors.View
	blockRows   int
	strideRows  int
	groupOffset int
}

// contigMatrix uses v's rows in order.
func contigMatrix(v safetensors.View) weightMatrix {
	return weightMatrix{view: v}
}

// groupedMatrix takes blockRows rows at groupOffset out of every strideRows rows of v.
func groupedMatrix(v safetensors.View, blockRows, strideRows, groupOffset int) weightMatrix {
	return weightMatrix{
		view:        v,
		blockRows:   blockRows,
		strideRows:  strideRows,
		groupOffset: groupOffset,
	}
}

// decodeRow converts logical row r (inDim elements) to float64 in dst.
func (m weightMatrix) decodeRow(dst []float64, r, inDim int) error {
	srcRow := r
	if m.blockRows > 0 {
		srcRow = (r/m.blockRows)*m.strideRows + m.groupOffset + (r % m.blockRows)
	}
	return m.view.DecodeFloat64(dst, srcRow*inDim)
}

// linear computes y = x * W^T + bias for a single input vector. bias may be nil.
func linear(x []float64, w weightMatrix, bias []float64, outDim, inDim int) []float64 {
	return linearBatch([][]float64{x}, w, bias, outDim, inDim)[0]
}

// linearBatch computes y[pos] = xs[pos] * W^T + bias for every position in xs
// and row-major W of shape [outDim, inDim], splitting output rows into
// contiguous blocks across runtime.GOMAXPROCS(0) workers. Each weight row is
// decoded once into a worker's buffer and dotted against every input vector in
// sequential index order, so each output element is bit-identical to a
// per-position serial matvec. bias may be nil.
func linearBatch(xs [][]float64, w weightMatrix, bias []float64, outDim, inDim int) [][]float64 {
	return linearBatchParallel(xs, w, bias, outDim, inDim, runtime.GOMAXPROCS(0))
}

// linearBatchParallel is linearBatch with an explicit worker count, so tests can
// compare worker counts bit for bit.
func linearBatchParallel(xs [][]float64, w weightMatrix, bias []float64, outDim, inDim, workers int) [][]float64 {
	seqLen := len(xs)
	ys := make([][]float64, seqLen)
	for pos := range seqLen {
		ys[pos] = make([]float64, outDim)
	}
	if seqLen == 0 || outDim == 0 {
		return ys
	}

	runRows := func(start, end int) {
		rowBuf := make([]float64, inDim)
		for r := start; r < end; r++ {
			// The loaders checked every matrix's shape against the config, so a
			// row out of range here is a bug in this package, not bad input.
			if err := w.decodeRow(rowBuf, r, inDim); err != nil {
				panic(err)
			}
			for pos, x := range xs {
				var sum float64
				for c := range inDim {
					sum += rowBuf[c] * x[c]
				}
				if bias != nil {
					sum += bias[r]
				}
				ys[pos][r] = sum
			}
		}
	}

	if workers <= 1 || outDim == 1 {
		runRows(0, outDim)
		return ys
	}
	workers = min(workers, outDim)

	base := outDim / workers
	rem := outDim % workers

	var wg sync.WaitGroup
	start := 0
	for worker := range workers {
		n := base
		if worker < rem {
			n++
		}
		lo, hi := start, start+n
		wg.Go(func() { runRows(lo, hi) })
		start = hi
	}
	wg.Wait()
	return ys
}

// ropeInvFreq returns RoPE's per-pair rotation rates, theta^(-2i/headDim) for
// i in [0, headDim/2): pair 0 turns one radian per position, later pairs ever slower.
func ropeInvFreq(headDim int, theta float64) []float64 {
	half := headDim / 2
	inv := make([]float64, half)
	for i := range half {
		inv[i] = 1.0 / math.Pow(theta, float64(2*i)/float64(headDim))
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
	return 0.1*mscale*math.Log(scale) + 1.0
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
// Each dimension pair completes OrigMaxPos / (2*pi*theta^(2i/headDim)) full
// rotations across the pretrained context. High-frequency pairs above BetaFast
// rotations keep their original extrapolation frequencies (1 / base^(2i/d));
// low-frequency pairs below BetaSlow rotations are linearly interpolated
// (divided by Factor); intermediate pairs ramp linearly between the two.
func yarnInvFreq(headDim int, r config.RoPE) ([]float64, float64) {
	dim := float64(headDim)
	half := headDim / 2
	base := r.Theta
	factor := r.Factor
	origMaxPos := float64(r.OrigMaxPos)

	// Inverse of the rotation-count formula: pair index where a frequency makes
	// numRotations full turns over origMaxPos tokens.
	findCorrectionDim := func(numRotations float64) float64 {
		return (dim * math.Log(origMaxPos/(numRotations*2*math.Pi))) / (2 * math.Log(base))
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
		posFreq := math.Pow(base, float64(2*i)/dim)
		invExtrap := 1.0 / posFreq
		invInterp := 1.0 / (factor * posFreq)
		ramp := min(max((float64(i)-low)/(high-low), 0), 1)
		extrapFactor := 1.0 - ramp
		inv[i] = invInterp*(1.0-extrapFactor) + invExtrap*extrapFactor
	}
	return inv, yarnAttentionFactor(r)
}

// applyRoPE rotates each head's vector in place by its position pos, scaling
// cos and sin by attnFactor (1.0 for standard RoPE; YaRN's temperature factor
// scales both Q and K through cos/sin so q·k is scaled by attnFactor^2).
//
// Element i is paired with element i+headDim/2 (Hugging Face's rotate_half, the
// "NeoX" layout), and the pair is rotated by the angle pos*invFreq[i]. The other
// common layout pairs adjacent elements (2i, 2i+1); using the wrong one still gives
// plausible output, which is why the anchors bound the absolute error.
func applyRoPE(vec []float64, nHeads, headDim, pos int, invFreq []float64, attnFactor float64) {
	half := headDim / 2
	p := float64(pos)
	for h := range nHeads {
		head := vec[h*headDim : (h+1)*headDim]
		for i := range half {
			angle := p * invFreq[i]
			c, s := math.Cos(angle)*attnFactor, math.Sin(angle)*attnFactor
			x1 := head[i]
			x2 := head[i+half]
			head[i] = x1*c - x2*s
			head[i+half] = x2*c + x1*s
		}
	}
}

// applyQKNorm applies RMSNorm to projected Q or K vectors before RoPE:
//   - QKNormPerHead (Qwen3): each head of width headDim is normalized
//     independently using the shared [headDim] weight w.
//   - QKNormWhole (Olmo 3): the entire projected vector across all heads is
//     normalized once using the [nHeads*headDim] weight w.
//   - QKNormNone: leaves vecs unchanged.
func applyQKNorm(vecs [][]float64, w []float64, kind config.QKNormKind, nHeads, headDim int, eps float64) {
	switch kind {
	case config.QKNormNone:
		return
	case config.QKNormPerHead:
		for pos := range vecs {
			for h := range nHeads {
				lo := h * headDim
				copy(vecs[pos][lo:lo+headDim], rmsNorm(vecs[pos][lo:lo+headDim], w, eps))
			}
		}
	case config.QKNormWhole:
		for pos := range vecs {
			vecs[pos] = rmsNorm(vecs[pos], w, eps)
		}
	}
}

// scaleQueriesByPosition applies Ministral 3's Llama-4-style query temperature
// scaling after RoPE: each query vector at position pos is multiplied by
// 1 + beta*ln(1 + floor(pos/origMaxPos)), matching HF's get_llama_4_attn_scale.
// Positions below origMaxPos receive a factor of 1.0; beta == 0 is a no-op.
func scaleQueriesByPosition(qs [][]float64, beta float64, origMaxPos int) {
	if beta == 0 {
		return
	}
	denom := float64(origMaxPos)
	for pos := range qs {
		scale := 1.0 + beta*math.Log(1.0+math.Floor(float64(pos)/denom))
		if scale == 1.0 {
			continue
		}
		for i := range qs[pos] {
			qs[pos][i] *= scale
		}
	}
}

// causalWindowStart returns the earliest key position visible to query position
// pos under a causal sliding window of width window, or 0 when window == 0
// (full causal attention). Matches HF's sliding_window_overlay:
// kv_idx > q_idx - sliding_window, i.e. kv_idx >= max(0, pos - window + 1).
func causalWindowStart(pos, window int) int {
	if window <= 0 || pos < window {
		return 0
	}
	return pos - window + 1
}

// dot returns the sum of a[i]*b[i], summed in index order.
func dot(a, b []float64) float64 {
	var sum float64
	for i := range a {
		sum += a[i] * b[i]
	}
	return sum
}

// softmaxInPlace replaces x with softmax(x). It subtracts the maximum first so the
// exponentials cannot overflow; the result is mathematically unchanged.
func softmaxInPlace(x []float64) {
	m := x[0]
	for _, v := range x[1:] {
		m = max(m, v)
	}
	var sum float64
	for i, v := range x {
		e := math.Exp(v - m)
		x[i] = e
		sum += e
	}
	for i := range x {
		x[i] /= sum
	}
}

// silu is x * sigmoid(x), the activation in SwiGLU's gate.
func silu(x float64) float64 {
	return x / (1.0 + math.Exp(-x))
}

// Argmax returns the lowest index with the maximum value in xs.
func Argmax(xs []float64) int {
	bestIdx := 0
	bestVal := xs[0]
	for i := 1; i < len(xs); i++ {
		if xs[i] > bestVal {
			bestVal = xs[i]
			bestIdx = i
		}
	}
	return bestIdx
}
