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

func TestLinearParallelBitIdentical(t *testing.T) {
	t.Parallel()

	rng := rand.New(rand.NewPCG(42, 99))
	dtypes := []string{"F32", "BF16", "F16"}

	type shapeCase struct {
		outDim  int
		inDim   int
		workers int
		dtype   string
		bias    bool
	}

	cases := []shapeCase{
		// Rows fewer than workers, including 0 and 1.
		{outDim: 0, inDim: 7, workers: 8, dtype: "F32", bias: false},
		{outDim: 1, inDim: 1, workers: 8, dtype: "F32", bias: true},
		{outDim: 1, inDim: 13, workers: 8, dtype: "BF16", bias: false},
		{outDim: 2, inDim: 19, workers: 8, dtype: "F16", bias: true},
		{outDim: 3, inDim: 17, workers: 8, dtype: "F32", bias: true},
		{outDim: 7, inDim: 11, workers: 8, dtype: "BF16", bias: false},
		{outDim: 8, inDim: 15, workers: 8, dtype: "F16", bias: true},
		{outDim: 9, inDim: 23, workers: 8, dtype: "F32", bias: false},
		// Odd sizes.
		{outDim: 17, inDim: 31, workers: 4, dtype: "F32", bias: true},
		{outDim: 63, inDim: 19, workers: 6, dtype: "BF16", bias: true},
		{outDim: 129, inDim: 65, workers: 11, dtype: "F16", bias: false},
	}

	// Random shapes across dtypes, worker counts, and optional bias.
	for range 30 {
		outDim := 1 + rng.IntN(200)
		inDim := 1 + rng.IntN(150)
		workers := 1 + rng.IntN(16)
		dtype := dtypes[rng.IntN(len(dtypes))]
		bias := rng.IntN(2) == 1
		cases = append(cases, shapeCase{
			outDim:  outDim,
			inDim:   inDim,
			workers: workers,
			dtype:   dtype,
			bias:    bias,
		})
	}

	for idx, tc := range cases {
		name := fmt.Sprintf("case_%02d_%s_%dx%d_w%d_bias%v", idx, tc.dtype, tc.outDim, tc.inDim, tc.workers, tc.bias)
		t.Run(name, func(t *testing.T) {
			x := make([]float64, tc.inDim)
			for i := range x {
				x[i] = rng.NormFloat64()
			}
			var bias []float64
			if tc.bias {
				bias = make([]float64, tc.outDim)
				for i := range bias {
					bias[i] = rng.NormFloat64()
				}
			}
			w := makeRandomView(rng, tc.dtype, tc.outDim, tc.inDim)

			want := linearSerial(x, w, bias, tc.outDim, tc.inDim)
			gotExplicit := linearParallel(x, w, bias, tc.outDim, tc.inDim, tc.workers)
			gotDefault := linear(x, w, bias, tc.outDim, tc.inDim)

			if len(gotExplicit) != len(want) || len(gotDefault) != len(want) {
				t.Fatalf("length mismatch: explicit=%d default=%d want=%d", len(gotExplicit), len(gotDefault), len(want))
			}
			for i := range want {
				wb := math.Float64bits(want[i])
				if gb := math.Float64bits(gotExplicit[i]); gb != wb {
					t.Fatalf("linearParallel[%d] = %g (0x%016x), want %g (0x%016x)", i, gotExplicit[i], gb, want[i], wb)
				}
				if gb := math.Float64bits(gotDefault[i]); gb != wb {
					t.Fatalf("linear[%d] = %g (0x%016x), want %g (0x%016x)", i, gotDefault[i], gb, want[i], wb)
				}
			}
		})
	}
}
