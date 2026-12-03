// Pure-Go float64 tensor math and safetensors loading helpers shared across
// auxiliary heads and speculative drafters in this package.

package heads

import (
	"fmt"
	"math"
	"runtime"
	"slices"
	"sync"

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
		y[i] = float64(x[i]*invRMS) * w[i]
	}
	return y
}

// layerNorm computes y_i = ((x_i - mean(x)) / sqrt(var(x) + eps)) * w_i + b_i,
// matching PyTorch nn.LayerNorm over the last dimension. w and b may be nil.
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
		val := float64((v - mean) * invStd)
		if w != nil {
			val = float64(val * w[i])
		}
		if b != nil {
			val += b[i]
		}
		y[i] = val
	}
	return y
}

// l2Normalize divides x by max(||x||_2, eps), matching PyTorch
// torch.nn.functional.normalize(x, p=2, dim=-1, eps=eps).
func l2Normalize(x []float64, eps float64) []float64 {
	var sumSq float64
	for _, v := range x {
		sumSq += float64(v * v)
	}
	denom := max(math.Sqrt(sumSq), eps)
	y := make([]float64, len(x))
	for i, v := range x {
		y[i] = v / denom
	}
	return y
}

// dot returns the sum of a[i]*b[i] accumulated in ascending index order.
func dot(a, b []float64) float64 {
	var sum float64
	for i := range a {
		sum += float64(a[i] * b[i])
	}
	return sum
}

// linear computes y = x * W^T + bias for a single input vector. bias may be nil.
func linear(x []float64, w safetensors.View, bias []float64, outDim, inDim int) []float64 {
	return linearBatch([][]float64{x}, w, bias, outDim, inDim)[0]
}

// linearBatch computes y[pos] = xs[pos] * W^T + bias for every position in xs
// and row-major W of shape [outDim, inDim]. Output rows are split into
// contiguous blocks across runtime.GOMAXPROCS(0) workers, decoding each row
// once and accumulating in ascending column order for bit-identical outputs.
func linearBatch(xs [][]float64, w safetensors.View, bias []float64, outDim, inDim int) [][]float64 {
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
			if err := w.DecodeFloat64(rowBuf, r*inDim); err != nil {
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

	workers := min(runtime.GOMAXPROCS(0), outDim)
	if workers <= 1 {
		runRows(0, outDim)
		return ys
	}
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

// softmaxInPlace replaces x with softmax(x), subtracting the maximum first for
// numerical stability.
func softmaxInPlace(x []float64) {
	if len(x) == 0 {
		return
	}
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

// silu computes x / (1 + exp(-x)).
func silu(x float64) float64 {
	return x / (1.0 + fmath.Exp(-x))
}

// sigmoid computes 1 / (1 + exp(-x)).
func sigmoid(x float64) float64 {
	return 1.0 / (1.0 + fmath.Exp(-x))
}

// gelu computes exact-erf GELU: 0.5 * x * (1 + erf(x / sqrt(2))), matching
// PyTorch nn.functional.gelu(x, approximate="none").
func gelu(x float64) float64 {
	return 0.5 * x * (1.0 + fmath.Erf(x/math.Sqrt2))
}

// ropeInvFreq returns NeoX RoPE inverse frequencies theta^(-2i/rotaryDim) for
// i in [0, rotaryDim/2).
func ropeInvFreq(rotaryDim int, theta float64) []float64 {
	half := rotaryDim / 2
	inv := make([]float64, half)
	for i := range half {
		inv[i] = 1.0 / fmath.Pow(theta, float64(2*i)/float64(rotaryDim))
	}
	return inv
}

// applyRoPEAt rotates each head's leading 2*len(invFreq) channels in place at
// integer position pos using half-split NeoX pairing (i, i+half).
func applyRoPEAt(vec []float64, nHeads, headDim, pos int, invFreq []float64) {
	half := len(invFreq)
	p := float64(pos)
	for h := range nHeads {
		head := vec[h*headDim : (h+1)*headDim]
		for i := range half {
			angle := p * invFreq[i]
			c, s := fmath.Cos(angle), fmath.Sin(angle)
			x1 := head[i]
			x2 := head[i+half]
			head[i] = float64(x1*c) - float64(x2*s)
			head[i+half] = float64(x2*c) + float64(x1*s)
		}
	}
}

// attendNonCausal runs full (unmasked) grouped-query scaled dot-product
// attention over qs ([qLen][nHeads*headDim]) and ks/vs ([kvLen][nKV*headDim]),
// returning concatenated head outputs of shape [qLen][nHeads*headDim].
func attendNonCausal(qs, ks, vs [][]float64, nHeads, nKV, headDim int) [][]float64 {
	groupSize := nHeads / nKV
	scale := 1.0 / math.Sqrt(float64(headDim))
	kvLen := len(ks)
	out := make([][]float64, len(qs))
	for pos := range qs {
		attnOut := make([]float64, nHeads*headDim)
		scores := make([]float64, kvLen)
		for hd := range nHeads {
			kvIdx := hd / groupSize
			kvLo := kvIdx * headDim
			qHead := qs[pos][hd*headDim : (hd+1)*headDim]
			for k := range kvLen {
				scores[k] = dot(qHead, ks[k][kvLo:kvLo+headDim]) * scale
			}
			softmaxInPlace(scores)
			outHead := attnOut[hd*headDim : (hd+1)*headDim]
			for k, w := range scores {
				vHead := vs[k][kvLo : kvLo+headDim]
				for d := range headDim {
					outHead[d] += float64(w * vHead[d])
				}
			}
		}
		out[pos] = attnOut
	}
	return out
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

func viewTensor(store *safetensors.Store, name string, wantShape ...int) (safetensors.View, error) {
	v, err := store.View(name)
	if err != nil {
		return safetensors.View{}, err
	}
	if !slices.Equal(v.Shape, wantShape) {
		return safetensors.View{}, fmt.Errorf("tensor %q: shape %v, want %v", name, v.Shape, wantShape)
	}
	return v, nil
}

func readTensor(store *safetensors.Store, name string, wantShape ...int) ([]float64, error) {
	v, err := viewTensor(store, name, wantShape...)
	if err != nil {
		return nil, err
	}
	return v.Float64()
}

func readScalar(store *safetensors.Store, name string) (float64, error) {
	v, err := store.View(name)
	if err != nil {
		return 0, err
	}
	if len(v.Shape) != 0 && !(len(v.Shape) == 1 && v.Shape[0] == 1) {
		return 0, fmt.Errorf("tensor %q: shape %v, want scalar [] or [1]", name, v.Shape)
	}
	vals, err := v.Float64()
	if err != nil {
		return 0, err
	}
	if len(vals) != 1 {
		return 0, fmt.Errorf("tensor %q: got %d elements, want 1", name, len(vals))
	}
	return vals[0], nil
}

func cloneRows(xs [][]float64) [][]float64 {
	out := make([][]float64, len(xs))
	for i, row := range xs {
		out[i] = slices.Clone(row)
	}
	return out
}
