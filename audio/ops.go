// Core float64 math primitives and safetensors tensor loaders shared across
// package audio.

package audio

import (
	"fmt"
	"math"
	"runtime"
	"slices"
	"sync"

	"github.com/townsendmerino/refforward/internal/fmath"
	"github.com/townsendmerino/refforward/safetensors"
)

const defaultLayerNormEps = 1e-5

// weightMatrix presents a row-major [outDim, inDim] safetensors view for
// row-at-a-time float64 decoding during linear projections.
type weightMatrix struct {
	view safetensors.View
}

func contigMatrix(v safetensors.View) weightMatrix {
	return weightMatrix{view: v}
}

// linearBatch computes y[pos] = xs[pos] * W^T + bias for every position in xs
// and row-major W of shape [outDim, inDim], splitting output rows across
// runtime.GOMAXPROCS(0) workers. Each weight row is decoded once per worker
// and dotted in ascending index order, so outputs are bit-identical regardless
// of worker count. bias may be nil.
func linearBatch(xs [][]float64, w weightMatrix, bias []float64, outDim, inDim int) [][]float64 {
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
			if err := w.view.DecodeFloat64(rowBuf, r*inDim); err != nil {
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

	workers := runtime.GOMAXPROCS(0)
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

// layerNorm computes y_i = ((x_i - mean(x)) / sqrt(var(x) + eps)) * w_i + b_i,
// matching PyTorch nn.LayerNorm (population variance over the last dimension).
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

// layerNormBatch applies layerNorm to every row of xs.
func layerNormBatch(xs [][]float64, w, b []float64, eps float64) [][]float64 {
	out := make([][]float64, len(xs))
	for pos, row := range xs {
		out[pos] = layerNorm(row, w, b, eps)
	}
	return out
}

// addResidual returns a[pos][i] + b[pos][i] as a newly allocated slice.
func addResidual(a, b [][]float64) [][]float64 {
	out := make([][]float64, len(a))
	for pos := range a {
		row := make([]float64, len(a[pos]))
		for i := range row {
			row[i] = a[pos][i] + b[pos][i]
		}
		out[pos] = row
	}
	return out
}

// dot returns sum_i a[i]*b[i] in ascending index order without FMA fusion.
func dot(a, b []float64) float64 {
	var sum float64
	for i := range a {
		sum += float64(a[i] * b[i])
	}
	return sum
}

// softmaxInPlace replaces x with softmax(x) in place.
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

// gelu is exact-erf GELU: 0.5 * x * (1 + erf(x / sqrt(2))), matching
// torch.nn.functional.gelu(x, approximate="none") and HF ACT2FN["gelu"].
func gelu(x float64) float64 {
	return float64(0.5 * x * (1.0 + fmath.Erf(x/math.Sqrt2)))
}

// geluTanh is the tanh GELU approximation used by HF ACT2FN["gelu_new"] and
// ACT2FN["gelu_pytorch_tanh"].
func geluTanh(x float64) float64 {
	x3 := x * x * x
	inner := math.Sqrt(2.0/math.Pi) * (x + float64(0.044715*x3))
	return float64(0.5 * x * (1.0 + fmath.Tanh(inner)))
}

// quickGELU is x * sigmoid(1.702 * x), matching HF ACT2FN["quick_gelu"].
func quickGELU(x float64) float64 {
	return x / (1.0 + fmath.Exp(-float64(1.702*x)))
}

// silu is x * sigmoid(x), matching HF ACT2FN["silu"].
func silu(x float64) float64 {
	return x / (1.0 + fmath.Exp(-x))
}

// validateActivation verifies that act is supported by applyAct.
func validateActivation(act string) error {
	switch act {
	case "gelu", "gelu_new", "gelu_pytorch_tanh", "quick_gelu", "silu", "relu":
		return nil
	default:
		return fmt.Errorf("unsupported activation_function %q", act)
	}
}

// applyAct evaluates the named HF activation function at x.
func applyAct(x float64, act string) float64 {
	switch act {
	case "gelu":
		return gelu(x)
	case "gelu_new", "gelu_pytorch_tanh":
		return geluTanh(x)
	case "quick_gelu":
		return quickGELU(x)
	case "silu":
		return silu(x)
	case "relu":
		return max(0.0, x)
	default:
		panic(fmt.Sprintf("audio: unsupported activation %q", act))
	}
}

// conv1d evaluates a standard 1D convolution over in ([inCh][inLen]) with
// weight of flattened shape [outCh, inCh, kernelSize] and optional bias
// [outCh], returning [outCh][outLen] where
// outLen = (inLen + 2*padding - kernelSize)/stride + 1.
func conv1d(in [][]float64, weight, bias []float64, outCh, inCh, kernelSize, stride, padding int) [][]float64 {
	inLen := len(in[0])
	outLen := (inLen+2*padding-kernelSize)/stride + 1
	out := make([][]float64, outCh)
	for oc := range outCh {
		out[oc] = make([]float64, outLen)
	}
	if outLen <= 0 || outCh == 0 {
		return out
	}

	runChannels := func(start, end int) {
		for oc := start; oc < end; oc++ {
			ocBase := oc * inCh * kernelSize
			dst := out[oc]
			for oPos := range outLen {
				inBase := oPos*stride - padding
				var sum float64
				for ic := range inCh {
					inRow := in[ic]
					wBase := ocBase + ic*kernelSize
					for k := range kernelSize {
						inPos := inBase + k
						if inPos < 0 || inPos >= inLen {
							continue
						}
						sum += float64(inRow[inPos] * weight[wBase+k])
					}
				}
				if bias != nil {
					sum += bias[oc]
				}
				dst[oPos] = sum
			}
		}
	}

	workers := runtime.GOMAXPROCS(0)
	if workers <= 1 || outCh == 1 {
		runChannels(0, outCh)
		return out
	}
	workers = min(workers, outCh)
	base := outCh / workers
	rem := outCh % workers
	var wg sync.WaitGroup
	start := 0
	for worker := range workers {
		n := base
		if worker < rem {
			n++
		}
		lo, hi := start, start+n
		wg.Go(func() { runChannels(lo, hi) })
		start = hi
	}
	wg.Wait()
	return out
}

// conv2d evaluates a standard 2D convolution over in ([inCh][inH][inW]) with
// weight of flattened shape [outCh, inCh, kH, kW] and optional bias [outCh],
// returning [outCh][outH][outW].
func conv2d(in [][][]float64, weight, bias []float64, outCh, inCh, kH, kW, sH, sW, pH, pW int) [][][]float64 {
	inH := len(in[0])
	inW := len(in[0][0])
	outH := (inH+2*pH-kH)/sH + 1
	outW := (inW+2*pW-kW)/sW + 1
	out := make([][][]float64, outCh)
	for oc := range outCh {
		plane := make([][]float64, outH)
		for oh := range outH {
			plane[oh] = make([]float64, outW)
		}
		out[oc] = plane
	}
	if outCh == 0 || outH <= 0 || outW <= 0 {
		return out
	}

	runChannels := func(start, end int) {
		for oc := start; oc < end; oc++ {
			ocBase := oc * inCh * kH * kW
			dstPlane := out[oc]
			for oh := range outH {
				ihBase := oh*sH - pH
				dstRow := dstPlane[oh]
				for ow := range outW {
					iwBase := ow*sW - pW
					var sum float64
					for ic := range inCh {
						icPlane := in[ic]
						icBase := ocBase + ic*kH*kW
						for kh := range kH {
							ih := ihBase + kh
							if ih < 0 || ih >= inH {
								continue
							}
							inRow := icPlane[ih]
							wBase := icBase + kh*kW
							for kw := range kW {
								iw := iwBase + kw
								if iw < 0 || iw >= inW {
									continue
								}
								sum += float64(inRow[iw] * weight[wBase+kw])
							}
						}
					}
					if bias != nil {
						sum += bias[oc]
					}
					dstRow[ow] = sum
				}
			}
		}
	}

	workers := runtime.GOMAXPROCS(0)
	if workers <= 1 || outCh == 1 {
		runChannels(0, outCh)
		return out
	}
	workers = min(workers, outCh)
	base := outCh / workers
	rem := outCh % workers
	var wg sync.WaitGroup
	start := 0
	for worker := range workers {
		n := base
		if worker < rem {
			n++
		}
		lo, hi := start, start+n
		wg.Go(func() { runChannels(lo, hi) })
		start = hi
	}
	wg.Wait()
	return out
}

// Sinusoids computes Whisper / Qwen3-ASR sinusoidal positional embeddings of
// shape [length][channels], matching HF's sinusoids(length, channels, max_timescale):
//
//	logInc = log(maxTimescale) / (channels/2 - 1)
//	inv[j] = exp(-logInc * j)
//	out[p][j] = sin(p * inv[j]), out[p][channels/2 + j] = cos(p * inv[j])
func Sinusoids(length, channels int, maxTimescale float64) ([][]float64, error) {
	if length < 0 {
		return nil, fmt.Errorf("sinusoids: negative length %d", length)
	}
	if channels <= 0 || channels%2 != 0 {
		return nil, fmt.Errorf("sinusoids: channels must be a positive even integer, got %d", channels)
	}
	if channels < 4 {
		return nil, fmt.Errorf("sinusoids: channels must be >= 4 (need channels/2 - 1 > 0), got %d", channels)
	}
	if math.IsNaN(maxTimescale) || math.IsInf(maxTimescale, 0) || maxTimescale <= 0 {
		return nil, fmt.Errorf("sinusoids: maxTimescale must be positive finite, got %g", maxTimescale)
	}
	half := channels / 2
	logInc := fmath.Log(maxTimescale) / float64(half-1)
	inv := make([]float64, half)
	for j := range half {
		inv[j] = fmath.Exp(-logInc * float64(j))
	}
	out := make([][]float64, length)
	for pos := range length {
		row := make([]float64, channels)
		p := float64(pos)
		for j := range half {
			angle := p * inv[j]
			row[j] = fmath.Sin(angle)
			row[half+j] = fmath.Cos(angle)
		}
		out[pos] = row
	}
	return out, nil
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

func readMatrix2D(store *safetensors.Store, name string, rows, cols int) ([][]float64, error) {
	flat, err := readTensor(store, name, rows, cols)
	if err != nil {
		return nil, err
	}
	out := make([][]float64, rows)
	for r := range rows {
		out[r] = flat[r*cols : (r+1)*cols]
	}
	return out, nil
}
