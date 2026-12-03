package forward

import (
	"math"
	"runtime"
	"sync"

	"github.com/townsendmerino/refforward/config"
	"github.com/townsendmerino/refforward/internal/fmath"
	"github.com/townsendmerino/refforward/safetensors"
)

// rmsNorm computes y_i = (x_i / sqrt(mean(x^2) + eps)) * w_i.
func rmsNorm(x, w []float64, eps float64) []float64 {
	var sumSq float64
	for _, v := range x {
		sumSq += float64(v * v)
	}
	invRMS := 1.0 / math.Sqrt(sumSq/float64(len(x))+eps)
	y := make([]float64, len(x))
	for i := range x {
		y[i] = x[i] * invRMS * w[i]
	}
	return y
}

// rmsNormAddOne computes Gemma 1/2/3's zero-centered RMSNorm:
// y_i = (x_i / sqrt(mean(x^2) + eps)) * (1.0 + w_i).
func rmsNormAddOne(x, w []float64, eps float64) []float64 {
	var sumSq float64
	for _, v := range x {
		sumSq += float64(v * v)
	}
	invRMS := 1.0 / math.Sqrt(sumSq/float64(len(x))+eps)
	y := make([]float64, len(x))
	for i := range x {
		y[i] = x[i] * invRMS * (1.0 + w[i])
	}
	return y
}

// rmsNormNoScale computes weightless RMSNorm: y_i = x_i / sqrt(mean(x^2) + eps)
// (Gemma 4 v_norm and router.norm).
func rmsNormNoScale(x []float64, eps float64) []float64 {
	var sumSq float64
	for _, v := range x {
		sumSq += float64(v * v)
	}
	invRMS := 1.0 / math.Sqrt(sumSq/float64(len(x))+eps)
	y := make([]float64, len(x))
	for i := range x {
		y[i] = x[i] * invRMS
	}
	return y
}

// softcapInPlace applies cap * tanh(v / cap) to every element of xs when cap > 0
// (Gemma 2 attention softcap and Gemma 2/3/4 final logit softcap).
func softcapInPlace(xs []float64, cap float64) {
	if cap <= 0 {
		return
	}
	for i, v := range xs {
		xs[i] = fmath.Tanh(v/cap) * cap
	}
}

// layerNorm computes y_i = ((x_i - mean(x)) / sqrt(var(x) + eps)) * w_i + b_i,
// matching PyTorch nn.LayerNorm (population variance over the last dimension).
// w and b may be nil (meaning ones and zeros respectively).
func layerNorm(x, w, b []float64, eps float64) []float64 {
	n := float64(len(x))
	var sum float64
	for _, v := range x {
		sum += v
	}
	mean := sum / n
	var varSum float64
	for _, v := range x {
		d := v - mean
		varSum += float64(d * d)
	}
	invStd := 1.0 / math.Sqrt(varSum/n+eps)
	y := make([]float64, len(x))
	for i, v := range x {
		val := (v - mean) * invStd
		if w != nil {
			val *= w[i]
		}
		if b != nil {
			val += b[i]
		}
		y[i] = val
	}
	return y
}

// weightMatrix presents rows of a stored tensor as a logical [outDim, inDim]
// matrix without copying them.
//
// Three layouts are supported:
//   - Contiguous (blockRows == 0 && !transposed): logical row r is stored row r.
//   - Grouped (blockRows > 0): picks blockRows consecutive rows starting
//     groupOffset rows into each strideRows-row group. Logical row r maps to
//     stored row (r/blockRows)*strideRows + groupOffset + r%blockRows.
//   - Transposed (transposed): the underlying tensor is stored row-major as
//     [inDim, storedCols] (e.g. GPT-2 Conv1D); logical row r is stored column
//     colOffset + r, read without transposing in memory.
type loraTerm struct {
	a     safetensors.View // [rank, inDim]
	b     weightMatrix     // [outDim, rank]
	rank  int
	scale float64
}

type weightMatrix struct {
	view        safetensors.View
	blockRows   int
	strideRows  int
	groupOffset int
	transposed  bool
	storedCols  int
	colOffset   int
	lora        *loraTerm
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

// transposedMatrix presents columns [colOffset, colOffset+outDim) of a stored
// [inDim, storedCols] tensor as a logical [outDim, inDim] weight matrix without
// copying or transposing in memory.
func transposedMatrix(v safetensors.View, storedCols, colOffset int) weightMatrix {
	return weightMatrix{
		view:       v,
		transposed: true,
		storedCols: storedCols,
		colOffset:  colOffset,
	}
}

// decodeRow converts logical row r (inDim elements) to float64 in dst.
func (m weightMatrix) decodeRow(dst []float64, r, inDim int) error {
	if m.transposed {
		col := m.colOffset + r
		for c := range inDim {
			if err := m.view.DecodeFloat64(dst[c:c+1], c*m.storedCols+col); err != nil {
				return err
			}
		}
		return nil
	}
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
		if w.transposed {
			// W is stored row-major as [inDim, storedCols]. Decode the contiguous
			// slice [colOffset+start, colOffset+end) of each stored row c once and
			// accumulate in ascending c order so outputs are bit-identical across
			// worker counts and match per-row dot products.
			width := end - start
			rowBuf := make([]float64, width)
			for c := range inDim {
				if err := w.view.DecodeFloat64(rowBuf, c*w.storedCols+w.colOffset+start); err != nil {
					panic(err)
				}
				for pos, x := range xs {
					xc := x[c]
					y := ys[pos]
					for j := range width {
						y[start+j] += float64(rowBuf[j] * xc)
					}
				}
			}
			if bias != nil {
				for pos := range xs {
					y := ys[pos]
					for r := start; r < end; r++ {
						y[r] += bias[r]
					}
				}
			}
			return
		}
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
					sum += float64(rowBuf[c] * x[c])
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
	} else {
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
	}
	if w.lora != nil {
		applyLoRATerm(xs, ys, w.lora, outDim, inDim, workers)
	}
	return ys
}

func applyLoRATerm(xs, ys [][]float64, lt *loraTerm, outDim, inDim, workers int) {
	lat := linearBatchParallel(xs, contigMatrix(lt.a), nil, lt.rank, inDim, 1)
	delta := linearBatchParallel(lat, lt.b, nil, outDim, lt.rank, workers)
	sc := lt.scale
	for pos := range ys {
		y := ys[pos]
		d := delta[pos]
		for r := range outDim {
			y[r] += float64(sc * d[r])
		}
	}
}

// dot returns the sum of a[i]*b[i], summed in index order.
func dot(a, b []float64) float64 {
	var sum float64
	for i := range a {
		sum += float64(a[i] * b[i])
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
		e := fmath.Exp(v - m)
		x[i] = e
		sum += e
	}
	for i := range x {
		x[i] /= sum
	}
}

// silu is x * sigmoid(x), the activation in SwiGLU's gate.
func silu(x float64) float64 {
	return x / (1.0 + fmath.Exp(-x))
}

// sigmoid is 1 / (1 + exp(-x)), used for Spark 2.5's head-wise attention gate.
func sigmoid(x float64) float64 {
	return 1.0 / (1.0 + fmath.Exp(-x))
}

// gelu is the exact-erf GELU activation, 0.5 * x * (1 + erf(x / sqrt(2))),
// matching PyTorch nn.functional.gelu(x, approximate="none") and HF's
// ACT2FN["gelu"] (Spark 2.5 GeGLU MLP).
func gelu(x float64) float64 {
	return 0.5 * x * (1.0 + fmath.Erf(x/math.Sqrt2))
}

// geluNew is the OpenAI/Hendrycks tanh GELU approximation used by GPT-2:
// 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3))), matching HF's
// NewGELUActivation (ACT2FN["gelu_new"]).
func geluNew(x float64) float64 {
	x3 := x * x * x
	inner := math.Sqrt(2.0/math.Pi) * (x + float64(0.044715*x3))
	return 0.5 * x * (1.0 + fmath.Tanh(inner))
}

// relu2 is squared ReLU: max(0, x)^2, matching HF's ACT2FN["relu2"]
// (ReLUSquaredActivation, used by Nemotron-H MLPs and MoE experts).
func relu2(x float64) float64 {
	if x <= 0 {
		return 0
	}
	return x * x
}

// applyAct evaluates the configured MLP activation function at x.
func applyAct(x float64, act config.Activation) float64 {
	switch act {
	case config.ActGELU:
		return gelu(x)
	case config.ActGELUNew:
		return geluNew(x)
	case config.ActReLU2:
		return relu2(x)
	default:
		return silu(x)
	}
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
