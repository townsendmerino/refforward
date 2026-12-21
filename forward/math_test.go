package forward

import (
	"encoding/binary"
	"fmt"
	"math"
	"math/rand/v2"
	"testing"

	"github.com/townsendmerino/refforward/config"
	"github.com/townsendmerino/refforward/safetensors"
)

func makeRandomView(rng *rand.Rand, dtype string, rows, cols int) safetensors.View {
	n := rows * cols
	var raw []byte
	switch dtype {
	case "F32":
		raw = make([]byte, n*4)
		for i := range n {
			v := float32(rng.NormFloat64())
			binary.LittleEndian.PutUint32(raw[i*4:], math.Float32bits(v))
		}
	case "BF16":
		raw = make([]byte, n*2)
		for i := range n {
			v := float32(rng.NormFloat64())
			bits := uint16(math.Float32bits(v) >> 16)
			binary.LittleEndian.PutUint16(raw[i*2:], bits)
		}
	case "F16":
		raw = make([]byte, n*2)
		for i := range n {
			// Generate finite binary16 bit patterns (normal and subnormal, both signs).
			sign := uint16(rng.IntN(2)) << 15
			exp := uint16(rng.IntN(30)) << 10 // 0..29 avoids Inf/NaN (31) and keeps values moderate
			frac := uint16(rng.IntN(1 << 10))
			binary.LittleEndian.PutUint16(raw[i*2:], sign|exp|frac)
		}
	default:
		panic("unexpected dtype: " + dtype)
	}
	return safetensors.View{
		Name:  "w",
		DType: dtype,
		Shape: []int{rows, cols},
		Raw:   raw,
	}
}

func linearSerial(x []float64, w safetensors.View, bias []float64, outDim, inDim int) []float64 {
	y := make([]float64, outDim)
	rowBuf := make([]float64, inDim)
	for r := range outDim {
		if err := w.DecodeFloat64(rowBuf, r*inDim); err != nil {
			panic(err)
		}
		var sum float64
		for c := range inDim {
			sum += float64(rowBuf[c] * x[c])
		}
		if bias != nil {
			sum += bias[r]
		}
		y[r] = sum
	}
	return y
}

func TestLinearBatchBitIdentical(t *testing.T) {
	t.Parallel()

	rng := rand.New(rand.NewPCG(42, 99))
	dtypes := []string{"F32", "BF16", "F16"}

	type shapeCase struct {
		seqLen  int
		outDim  int
		inDim   int
		workers int
		dtype   string
		bias    bool
	}

	cases := []shapeCase{
		// Empty batch and empty output rows.
		{seqLen: 0, outDim: 7, inDim: 5, workers: 8, dtype: "F32", bias: true},
		{seqLen: 1, outDim: 0, inDim: 7, workers: 8, dtype: "F32", bias: false},
		{seqLen: 4, outDim: 0, inDim: 7, workers: 8, dtype: "BF16", bias: true},
		// S = 1 with fewer rows than workers, including 1 row.
		{seqLen: 1, outDim: 1, inDim: 1, workers: 8, dtype: "F32", bias: true},
		{seqLen: 1, outDim: 1, inDim: 13, workers: 8, dtype: "BF16", bias: false},
		{seqLen: 1, outDim: 2, inDim: 19, workers: 8, dtype: "F16", bias: true},
		{seqLen: 1, outDim: 7, inDim: 11, workers: 8, dtype: "BF16", bias: false},
		{seqLen: 1, outDim: 9, inDim: 23, workers: 8, dtype: "F32", bias: true},
		// Batched with fewer rows than workers, equal, and +1.
		{seqLen: 5, outDim: 1, inDim: 13, workers: 8, dtype: "F32", bias: true},
		{seqLen: 3, outDim: 3, inDim: 17, workers: 8, dtype: "F32", bias: true},
		{seqLen: 6, outDim: 7, inDim: 11, workers: 8, dtype: "BF16", bias: false},
		{seqLen: 4, outDim: 8, inDim: 15, workers: 8, dtype: "F16", bias: true},
		{seqLen: 7, outDim: 9, inDim: 23, workers: 8, dtype: "F32", bias: false},
		// Explicit single worker.
		{seqLen: 5, outDim: 17, inDim: 19, workers: 1, dtype: "F16", bias: true},
		// Odd sizes.
		{seqLen: 3, outDim: 17, inDim: 31, workers: 4, dtype: "F32", bias: true},
		{seqLen: 11, outDim: 63, inDim: 19, workers: 6, dtype: "BF16", bias: true},
		{seqLen: 9, outDim: 129, inDim: 65, workers: 11, dtype: "F16", bias: false},
	}

	// Random shapes across sequence lengths, dtypes, worker counts, and optional bias.
	for range 40 {
		seqLen := 1 + rng.IntN(16)
		outDim := 1 + rng.IntN(200)
		inDim := 1 + rng.IntN(150)
		workers := 1 + rng.IntN(16)
		dtype := dtypes[rng.IntN(len(dtypes))]
		bias := rng.IntN(2) == 1
		cases = append(cases, shapeCase{
			seqLen:  seqLen,
			outDim:  outDim,
			inDim:   inDim,
			workers: workers,
			dtype:   dtype,
			bias:    bias,
		})
	}

	for idx, tc := range cases {
		name := fmt.Sprintf("case_%02d_%s_s%d_%dx%d_w%d_bias%v", idx, tc.dtype, tc.seqLen, tc.outDim, tc.inDim, tc.workers, tc.bias)
		t.Run(name, func(t *testing.T) {
			xs := make([][]float64, tc.seqLen)
			for pos := range tc.seqLen {
				x := make([]float64, tc.inDim)
				for i := range x {
					x[i] = rng.NormFloat64()
				}
				xs[pos] = x
			}
			var bias []float64
			if tc.bias {
				bias = make([]float64, tc.outDim)
				for i := range bias {
					bias[i] = rng.NormFloat64()
				}
			}
			w := makeRandomView(rng, tc.dtype, tc.outDim, tc.inDim)

			want := make([][]float64, tc.seqLen)
			for pos, x := range xs {
				want[pos] = linearSerial(x, w, bias, tc.outDim, tc.inDim)
			}
			gotExplicit := linearBatchParallel(xs, contigMatrix(w), bias, tc.outDim, tc.inDim, tc.workers)
			gotDefault := linearBatch(xs, contigMatrix(w), bias, tc.outDim, tc.inDim)

			if len(gotExplicit) != len(want) || len(gotDefault) != len(want) {
				t.Fatalf("batch length mismatch: explicit=%d default=%d want=%d", len(gotExplicit), len(gotDefault), len(want))
			}
			for pos := range want {
				if len(gotExplicit[pos]) != len(want[pos]) || len(gotDefault[pos]) != len(want[pos]) {
					t.Fatalf("pos %d length mismatch: explicit=%d default=%d want=%d", pos, len(gotExplicit[pos]), len(gotDefault[pos]), len(want[pos]))
				}
				for r := range want[pos] {
					wb := math.Float64bits(want[pos][r])
					if gb := math.Float64bits(gotExplicit[pos][r]); gb != wb {
						t.Fatalf("linearBatchParallel[%d][%d] = %g (0x%016x), want %g (0x%016x)", pos, r, gotExplicit[pos][r], gb, want[pos][r], wb)
					}
					if gb := math.Float64bits(gotDefault[pos][r]); gb != wb {
						t.Fatalf("linearBatch[%d][%d] = %g (0x%016x), want %g (0x%016x)", pos, r, gotDefault[pos][r], gb, want[pos][r], wb)
					}
				}
			}
			if tc.seqLen == 1 {
				gotSingle := linear(xs[0], contigMatrix(w), bias, tc.outDim, tc.inDim)
				if len(gotSingle) != len(want[0]) {
					t.Fatalf("linear length mismatch: got=%d want=%d", len(gotSingle), len(want[0]))
				}
				for r := range want[0] {
					wb := math.Float64bits(want[0][r])
					if gb := math.Float64bits(gotSingle[r]); gb != wb {
						t.Fatalf("linear[%d] = %g (0x%016x), want %g (0x%016x)", r, gotSingle[r], gb, want[0][r], wb)
					}
				}
			}
		})
	}
}

func TestYaRNInvFreqAndAttentionFactor(t *testing.T) {
	t.Parallel()

	// Explicit attention_factor overrides mscale/factor calculation (Olmo 3).
	explicit := config.RoPE{
		Type: "yarn", Theta: 500000.0, Factor: 4.0, OrigMaxPos: 8,
		BetaFast: 32.0, BetaSlow: 1.0, AttentionFactor: 1.1, Truncate: true,
	}
	invExp, afExp := yarnInvFreq(8, explicit)
	if afExp != 1.1 {
		t.Fatalf("explicit attention_factor = %g, want 1.1", afExp)
	}
	if len(invExp) != 4 {
		t.Fatalf("len(invFreq) = %d, want 4", len(invExp))
	}

	// mscale / mscale_all_dim ratio (Ministral 3).
	ratio := config.RoPE{
		Type: "yarn", Theta: 1000000.0, Factor: 4.0, OrigMaxPos: 8,
		BetaFast: 32.0, BetaSlow: 1.0, MScale: 0.5, MScaleAllDim: 0.8, Truncate: true,
	}
	invRatio, afRatio := yarnInvFreq(8, ratio)
	wantAF := (0.1*0.5*math.Log(4.0) + 1.0) / (0.1*0.8*math.Log(4.0) + 1.0)
	if math.Abs(afRatio-wantAF) > 1e-12 {
		t.Fatalf("mscale ratio attention_factor = %.12f, want %.12f", afRatio, wantAF)
	}
	// For headDim=8, base=1e6, origMaxPos=8, betaFast=32, betaSlow=1, truncate=true:
	// low=0, high=1, so i=0 is unscaled extrapolation (1.0) and i=1..3 are interpolated (/4).
	if math.Abs(invRatio[0]-1.0) > 1e-12 {
		t.Fatalf("invRatio[0] = %.12f, want 1.0 (unscaled extrapolation)", invRatio[0])
	}
	wantI1 := 1.0 / (4.0 * math.Pow(1000000.0, 2.0/8.0))
	if math.Abs(invRatio[1]-wantI1) > 1e-12 {
		t.Fatalf("invRatio[1] = %.12e, want %.12e (interpolated)", invRatio[1], wantI1)
	}

	// Default YaRN attention_factor (no explicit override, no mscale pair): 0.1*ln(factor) + 1.
	def := config.RoPE{
		Type: "yarn", Theta: 10000.0, Factor: 4.0, OrigMaxPos: 2048,
		BetaFast: 32.0, BetaSlow: 1.0, Truncate: true,
	}
	_, afDef := yarnInvFreq(64, def)
	wantDef := 0.1*math.Log(4.0) + 1.0
	if math.Abs(afDef-wantDef) > 1e-12 {
		t.Fatalf("default YaRN attention_factor = %.12f, want %.12f", afDef, wantDef)
	}

	// scale <= 1 yields attention_factor == 1.0.
	unit := def
	unit.Factor = 1.0
	if _, af := yarnInvFreq(64, unit); af != 1.0 {
		t.Fatalf("factor=1.0 attention_factor = %g, want 1.0", af)
	}
}

func TestLlama3InvFreq(t *testing.T) {
	t.Parallel()

	// Llama-3.2 smooth-frequency params exercise all three bands (high, smooth, low).
	r := config.RoPE{
		Type: "llama3", Theta: 500000.0, Factor: 32.0, OrigMaxPos: 8192,
		LowFreqFactor: 1.0, HighFreqFactor: 4.0,
	}
	plain := ropeInvFreq(64, r.Theta)
	got := llama3InvFreq(64, r)
	lowW, highW := 8192.0/1.0, 8192.0/4.0
	sawHigh, sawSmooth, sawLow := false, false, false
	for i, f := range plain {
		w := 2 * math.Pi / f
		var want float64
		switch {
		case w > lowW:
			want, sawLow = f/r.Factor, true
		case w < highW:
			want, sawHigh = f, true
		default:
			s := (8192.0/w - 1.0) / (4.0 - 1.0)
			want, sawSmooth = (1-s)*(f/r.Factor)+s*f, true
		}
		if math.Abs(got[i]-want) > 1e-12 {
			t.Fatalf("llama3[%d] = %.12e, want %.12e", i, got[i], want)
		}
	}
	if !sawHigh || !sawSmooth || !sawLow {
		t.Fatalf("expected all 3 bands, got high=%v smooth=%v low=%v", sawHigh, sawSmooth, sawLow)
	}

	// Llama 4 Scout sets low_freq_factor == high_freq_factor == 1.0 (empty smooth band, no NaN).
	scout := config.RoPE{
		Type: "llama3", Theta: 500000.0, Factor: 16.0, OrigMaxPos: 8192,
		LowFreqFactor: 1.0, HighFreqFactor: 1.0,
	}
	gotScout := llama3InvFreq(128, scout)
	for i, v := range gotScout {
		if math.IsNaN(v) || math.IsInf(v, 0) || v <= 0 {
			t.Fatalf("scout[%d] = %g, want finite positive", i, v)
		}
	}
}

func TestLayerNorm(t *testing.T) {
	t.Parallel()

	x := []float64{1.0, 2.0, 3.0, 4.0}
	w := []float64{2.0, 0.5, 1.5, -1.0}
	b := []float64{0.1, -0.2, 0.3, 0.4}
	eps := 1e-12

	// mean = 2.5, var = ((1.5^2 + 0.5^2)*2)/4 = 1.25, invStd = 1/sqrt(1.25 + eps).
	invStd := 1.0 / math.Sqrt(1.25+eps)
	got := layerNorm(x, w, b, eps)
	for i := range x {
		want := (x[i]-2.5)*invStd*w[i] + b[i]
		if math.Abs(got[i]-want) > 1e-14 {
			t.Errorf("layerNorm[%d] = %.15g, want %.15g", i, got[i], want)
		}
	}

	// Shift invariance: adding a constant to x does not change LayerNorm output.
	shifted := make([]float64, len(x))
	for i, v := range x {
		shifted[i] = v + 100.0
	}
	gotShifted := layerNorm(shifted, w, b, eps)
	if diff := maxAbsDiff(got, gotShifted); diff > 1e-12 {
		t.Errorf("shift invariance max_abs_diff = %.3e > 1e-12", diff)
	}
}
