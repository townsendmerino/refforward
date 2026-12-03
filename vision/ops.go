// Shared float64 math primitives and safetensors loading helpers for vision
// encoders and multimodal projectors.

package vision

import (
	"fmt"
	"math"
	"runtime"
	"slices"
	"sync"

	"github.com/townsendmerino/refforward/internal/fmath"
	"github.com/townsendmerino/refforward/safetensors"
)

// Activation selects an elementwise MLP or projector nonlinearity.
type Activation int

const (
	ActGELUTanh  Activation = iota // PyTorch tanh-approximated GELU ("gelu_pytorch_tanh", "gelu_new")
	ActGELU                        // exact erf GELU ("gelu")
	ActSiLU                        // x * sigmoid(x) ("silu")
	ActQuickGELU                   // x * sigmoid(1.702 * x) ("quick_gelu")
)

// parseActivation maps a Hugging Face hidden_act / projector_hidden_act string
// to an Activation value.
func parseActivation(name string) (Activation, error) {
	switch name {
	case "gelu_pytorch_tanh", "gelu_new":
		return ActGELUTanh, nil
	case "gelu":
		return ActGELU, nil
	case "silu":
		return ActSiLU, nil
	case "quick_gelu":
		return ActQuickGELU, nil
	default:
		return 0, fmt.Errorf("unsupported vision activation %q", name)
	}
}

// applyAct evaluates act at x using architecture-independent fmath calls.
func applyAct(x float64, act Activation) float64 {
	switch act {
	case ActGELUTanh:
		x3 := x * x * x
		inner := math.Sqrt(2.0/math.Pi) * (x + float64(0.044715*x3))
		return 0.5 * x * (1.0 + fmath.Tanh(inner))
	case ActGELU:
		return 0.5 * x * (1.0 + fmath.Erf(x/math.Sqrt2))
	case ActSiLU:
		return x / (1.0 + fmath.Exp(-x))
	case ActQuickGELU:
		return x / (1.0 + fmath.Exp(-1.702*x))
	default:
		panic(fmt.Sprintf("vision: unknown activation %d", act))
	}
}

// weightMatrix presents a row-major [outDim, inDim] linear weight backed by
// either a zero-copy safetensors.View or an in-memory float64 slice.
type weightMatrix struct {
	view safetensors.View
	data []float64 // non-nil when backed by in-memory float64 values
}

func matrixFromView(v safetensors.View) weightMatrix {
	return weightMatrix{view: v}
}

func matrixFromSlice(data []float64) weightMatrix {
	return weightMatrix{data: data}
}

func (m weightMatrix) decodeRow(dst []float64, r, inDim int) error {
	if m.data != nil {
		copy(dst, m.data[r*inDim:(r+1)*inDim])
		return nil
	}
	return m.view.DecodeFloat64(dst, r*inDim)
}

// linearBatch computes y[pos] = xs[pos] * W^T + bias for every position in xs
// and row-major W of shape [outDim, inDim]. bias may be nil. Output rows are
// partitioned across workers, each decoding a row once and dotting in ascending
// index order so results are bit-identical across worker counts.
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

// dot returns the inner product of a and b, summed in ascending index order
// without FMA fusion.
func dot(a, b []float64) float64 {
	var sum float64
	for i := range a {
		sum += float64(a[i] * b[i])
	}
	return sum
}

// layerNorm computes y_i = ((x_i - mean(x)) / sqrt(var(x) + eps)) * w_i + b_i,
// matching PyTorch nn.LayerNorm (population variance over the last dimension).
// w and b may be nil.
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

// rmsNorm computes y_i = (x_i / sqrt(mean(x^2) + eps)) * w_i. w may be nil
// for weightless RMSNorm (for example Gemma 4 vision v_norm and embedder norm).
func rmsNorm(x, w []float64, eps float64) []float64 {
	var sumSq float64
	for _, v := range x {
		sumSq += float64(v * v)
	}
	invRMS := 1.0 / math.Sqrt(sumSq/float64(len(x))+eps)
	y := make([]float64, len(x))
	for i, v := range x {
		val := v * invRMS
		if w != nil {
			val *= w[i]
		}
		y[i] = val
	}
	return y
}

// softmaxInPlace replaces x with softmax(x), subtracting max(x) for stability.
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

// attnSpec configures attendHeads for bidirectional self-attention, masked
// NaFlex attention, block-diagonal multi-image attention, and cross-attention.
type attnSpec struct {
	nHeads   int
	nKVHeads int // optional; 0 defaults to nHeads (MHA)
	headDim  int
	scale    float64
	keyMask  []bool                    // optional [kvLen]: false keys are masked (-inf)
	keyRange func(qPos int) (int, int) // optional half-open key range [start, end); nil means [0, len(ks))
}

// attendHeads computes multi-head or grouped-query scaled dot-product attention
// over prepared queries [qLen][nHeads*headDim] and keys/values
// [kvLen][nKVHeads*headDim]. Returns concatenated head outputs
// [qLen][nHeads*headDim].
func attendHeads(qs, ks, vs [][]float64, spec attnSpec) [][]float64 {
	qLen := len(qs)
	kvLen := len(ks)
	nHeads := spec.nHeads
	nKVHeads := spec.nKVHeads
	if nKVHeads == 0 {
		nKVHeads = nHeads
	}
	kvGroup := nHeads / nKVHeads
	headDim := spec.headDim
	out := make([][]float64, qLen)

	for pos := range qLen {
		start, end := 0, kvLen
		if spec.keyRange != nil {
			start, end = spec.keyRange(pos)
		}
		attnOut := make([]float64, nHeads*headDim)
		span := end - start
		scores := make([]float64, span)
		for hd := range nHeads {
			lo := hd * headDim
			kvLo := (hd / kvGroup) * headDim
			qHead := qs[pos][lo : lo+headDim]
			valid := 0
			for k := range span {
				if spec.keyMask != nil && !spec.keyMask[start+k] {
					scores[k] = math.Inf(-1)
					continue
				}
				scores[k] = dot(qHead, ks[start+k][kvLo:kvLo+headDim]) * spec.scale
				valid++
			}
			if valid == 0 {
				continue
			}
			softmaxInPlace(scores)
			outHead := attnOut[lo : lo+headDim]
			for k, w := range scores {
				if w == 0 {
					continue
				}
				vHead := vs[start+k][kvLo : kvLo+headDim]
				for d := range headDim {
					outHead[d] += float64(w * vHead[d])
				}
			}
		}
		out[pos] = attnOut
	}
	return out
}

// mlpWeights holds weights for a non-gated two-layer MLP: fc2(act(fc1(x))).
type mlpWeights struct {
	fc1Weight weightMatrix
	fc1Bias   []float64
	fc2Weight weightMatrix
	fc2Bias   []float64
	hiddenDim int
	interDim  int
	act       Activation
}

// evalMLP runs fc2(act(fc1(h))) over all positions in h.
func evalMLP(h [][]float64, m *mlpWeights) [][]float64 {
	mid := linearBatch(h, m.fc1Weight, m.fc1Bias, m.interDim, m.hiddenDim)
	for pos := range mid {
		for i, v := range mid[pos] {
			mid[pos][i] = applyAct(v, m.act)
		}
	}
	return linearBatch(mid, m.fc2Weight, m.fc2Bias, m.hiddenDim, m.interDim)
}

// gatedMLPWeights holds weights for a gated MLP: down(act(gate(x)) * up(x)).
type gatedMLPWeights struct {
	gateWeight weightMatrix
	gateBias   []float64
	upWeight   weightMatrix
	upBias     []float64
	downWeight weightMatrix
	downBias   []float64
	hiddenDim  int
	interDim   int
	act        Activation
}

// evalGatedMLP runs down(act(gate(h)) * up(h)) over all positions in h.
func evalGatedMLP(h [][]float64, m *gatedMLPWeights) [][]float64 {
	gate := linearBatch(h, m.gateWeight, m.gateBias, m.interDim, m.hiddenDim)
	up := linearBatch(h, m.upWeight, m.upBias, m.interDim, m.hiddenDim)
	for pos := range gate {
		for i := range m.interDim {
			gate[pos][i] = applyAct(gate[pos][i], m.act) * up[pos][i]
		}
	}
	return linearBatch(gate, m.downWeight, m.downBias, m.hiddenDim, m.interDim)
}

// conv2dPatch applies a valid non-overlapping Conv2d (kernel=[kH, kW],
// stride=[kH, kW]) to a CHW image [inC, H, W] using weight [outC, inC, kH, kW]
// and optional bias [outC]. Returns patches in row-major spatial order
// [(H/kH)*(W/kW)][outC], matching patch_embeds.flatten(2).transpose(1, 2).
func conv2dPatch(img []float64, inC, height, width int, weight, bias []float64, outC, kH, kW int) [][]float64 {
	gridH := height / kH
	gridW := width / kW
	nPatches := gridH * gridW
	out := make([][]float64, nPatches)
	for p := range nPatches {
		out[p] = make([]float64, outC)
	}
	kArea := kH * kW
	wStrideOut := inC * kArea
	imgStrideC := height * width

	for py := range gridH {
		y0 := py * kH
		for px := range gridW {
			x0 := px * kW
			dst := out[py*gridW+px]
			for oc := range outC {
				wBase := oc * wStrideOut
				var sum float64
				for ic := range inC {
					imgC := ic * imgStrideC
					wC := wBase + ic*kArea
					for ky := range kH {
						imgRow := imgC + (y0+ky)*width + x0
						wRow := wC + ky*kW
						for kx := range kW {
							sum += float64(img[imgRow+kx] * weight[wRow+kx])
						}
					}
				}
				if bias != nil {
					sum += bias[oc]
				}
				dst[oc] = sum
			}
		}
	}
	return out
}

// addResidual adds delta into dst elementwise in place.
func addResidual(dst, delta [][]float64) {
	for pos := range dst {
		for i := range dst[pos] {
			dst[pos][i] += delta[pos][i]
		}
	}
}

// flatten2D concatenates rows of a [n][d] matrix into a flat slice.
func flatten2D(rows [][]float64) []float64 {
	if len(rows) == 0 {
		return nil
	}
	d := len(rows[0])
	out := make([]float64, 0, len(rows)*d)
	for _, r := range rows {
		out = append(out, r...)
	}
	return out
}

// checkShape verifies a tensor's shape matches want.
func checkShape(name string, got []int, want ...int) error {
	if !slices.Equal(got, want) {
		return fmt.Errorf("tensor %q: shape %v, want %v", name, got, want)
	}
	return nil
}

// readTensor decodes a named tensor to float64 and verifies its shape.
func readTensor(store *safetensors.Store, name string, wantShape ...int) ([]float64, error) {
	t, err := store.Read(name)
	if err != nil {
		return nil, err
	}
	if err := checkShape(name, t.Shape, wantShape...); err != nil {
		return nil, err
	}
	return t.Data, nil
}

// viewTensor returns a zero-copy View for a named tensor after verifying its shape.
func viewTensor(store *safetensors.Store, name string, wantShape ...int) (safetensors.View, error) {
	v, err := store.View(name)
	if err != nil {
		return safetensors.View{}, err
	}
	if err := checkShape(name, v.Shape, wantShape...); err != nil {
		return safetensors.View{}, err
	}
	return v, nil
}

// detectPrefix returns the first prefix in candidates for which store.Has(prefix+probe) is true.
func detectPrefix(store *safetensors.Store, probe string, candidates ...string) (string, error) {
	for _, pfx := range candidates {
		if store.Has(pfx + probe) {
			return pfx, nil
		}
	}
	return "", fmt.Errorf("could not find tensor %q under any prefix %v", probe, candidates)
}

func optInt(p *int, def int) int {
	if p == nil {
		return def
	}
	return *p
}

func optFloat(p *float64, def float64) float64 {
	if p == nil {
		return def
	}
	return *p
}

func optStr(p *string, def string) string {
	if p == nil {
		return def
	}
	return *p
}
