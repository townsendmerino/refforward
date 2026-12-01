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

// linear computes y = x * W^T + bias for row-major W of shape [outDim, inDim],
// splitting output rows into contiguous blocks across runtime.GOMAXPROCS(0)
// workers. Each output element is accumulated sequentially in index order, so
// the result is bit-identical to linearSerial. bias may be nil.
func linear(x []float64, w safetensors.View, bias []float64, outDim, inDim int) []float64 {
	return linearParallel(x, w, bias, outDim, inDim, runtime.GOMAXPROCS(0))
}

func linearParallel(x []float64, w safetensors.View, bias []float64, outDim, inDim, workers int) []float64 {
	if outDim == 0 {
		return []float64{}
	}
	if workers <= 1 || outDim == 1 {
		return linearSerial(x, w, bias, outDim, inDim)
	}
	workers = min(workers, outDim)

	y := make([]float64, outDim)
	base := outDim / workers
	rem := outDim % workers

	var wg sync.WaitGroup
	wg.Add(workers)
	start := 0
	for worker := range workers {
		n := base
		if worker < rem {
			n++
		}
		end := start + n
		go func(start, end int) {
			defer wg.Done()
			rowBuf := make([]float64, inDim)
			for r := start; r < end; r++ {
				if err := w.DecodeFloat64(rowBuf, r*inDim); err != nil {
					panic(err)
				}
				var sum float64
				for c := range inDim {
					sum += rowBuf[c] * x[c]
				}
				if bias != nil {
					sum += bias[r]
				}
				y[r] = sum
			}
		}(start, end)
		start = end
	}
	wg.Wait()
	return y
}

// linearSerial computes y = x * W^T + bias sequentially, converting one weight
// row at a time into a reusable float64 buffer. bias may be nil.
func linearSerial(x []float64, w safetensors.View, bias []float64, outDim, inDim int) []float64 {
	y := make([]float64, outDim)
	rowBuf := make([]float64, inDim)
	for r := range outDim {
		if err := w.DecodeFloat64(rowBuf, r*inDim); err != nil {
			panic(err)
		}
		var sum float64
		for c := range inDim {
			sum += rowBuf[c] * x[c]
		}
		if bias != nil {
			sum += bias[r]
		}
		y[r] = sum
	}
	return y
}

// ropeInvFreq returns the half-width inverse frequencies theta^(-2i/headDim).
func ropeInvFreq(headDim int, theta float64) []float64 {
	half := headDim / 2
	inv := make([]float64, half)
	for i := range half {
		inv[i] = 1.0 / math.Pow(theta, float64(2*i)/float64(headDim))
	}
	return inv
}

// applyRoPE applies rotary position embeddings in-place using Hugging Face's
// rotate_half convention, pairing (i, i + headDim/2).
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

func dot(a, b []float64) float64 {
	var sum float64
	for i := range a {
		sum += a[i] * b[i]
	}
	return sum
}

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
