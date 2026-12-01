package forward

import (
	"encoding/binary"
	"fmt"
	"math"
	"math/rand/v2"
	"testing"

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
			sum += rowBuf[c] * x[c]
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
