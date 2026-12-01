package forward

import (
	"math"
	"runtime"
	"sync"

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

// applyRoPE rotates each head's vector in place by its position pos.
//
// Element i is paired with element i+headDim/2 (Hugging Face's rotate_half, the
// "NeoX" layout), and the pair is rotated by the angle pos*invFreq[i]. The other
// common layout pairs adjacent elements (2i, 2i+1); using the wrong one still gives
// plausible output, which is why the anchors bound the absolute error.
func applyRoPE(vec []float64, nHeads, headDim, pos int, invFreq []float64) {
	half := headDim / 2
	p := float64(pos)
	for h := range nHeads {
		head := vec[h*headDim : (h+1)*headDim]
		for i := range half {
			angle := p * invFreq[i]
			c, s := math.Cos(angle), math.Sin(angle)
			x1 := head[i]
			x2 := head[i+half]
			head[i] = x1*c - x2*s
			head[i+half] = x2*c + x1*s
		}
	}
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
