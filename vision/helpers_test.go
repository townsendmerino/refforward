package vision

import (
	"encoding/binary"
	"encoding/json"
	"math"
	"math/rand/v2"
	"os"
	"path/filepath"
	"testing"
)

func cosine(a, b []float64) float64 {
	var dotVal, na, nb float64
	for i := range a {
		dotVal += a[i] * b[i]
		na += a[i] * a[i]
		nb += b[i] * b[i]
	}
	if na == 0 || nb == 0 {
		return 0
	}
	return dotVal / (math.Sqrt(na) * math.Sqrt(nb))
}

func maxAbsDiff(a, b []float64) float64 {
	var m float64
	for i := range a {
		m = max(m, math.Abs(a[i]-b[i]))
	}
	return m
}

func checkAnchorBar(t *testing.T, label string, got, want []float64) (cos, diff float64) {
	t.Helper()
	return checkAnchorBarAt(t, label, got, want, 1e-5)
}

// checkAnchorBarAt is checkAnchorBar with an explicit max-abs-diff bar, for a float32 golden
// whose own rounding exceeds 1e-5 (docs/anchors.md, "Float32 goldens that exceed 1e-5").
func checkAnchorBarAt(t *testing.T, label string, got, want []float64, maxDiff float64) (cos, diff float64) {
	t.Helper()
	if len(got) != len(want) {
		t.Fatalf("%s: len(got)=%d != len(want)=%d", label, len(got), len(want))
	}
	cos = cosine(got, want)
	diff = maxAbsDiff(got, want)
	t.Logf("%s: len=%d cosine=%.10f max_abs_diff=%.3e", label, len(got), cos, diff)
	const minCos = 0.99999
	if cos < minCos {
		t.Errorf("%s: cosine=%.10f < %.5f (max_abs_diff=%.3e)", label, cos, minCos, diff)
	}
	if diff > maxDiff {
		t.Errorf("%s: max_abs_diff=%.3e > %.0e (cosine=%.10f)", label, diff, maxDiff, cos)
	}
	return cos, diff
}

type synthTensor struct {
	name  string
	shape []int
	data  []float32
}

func randF32(rng *rand.Rand, n int, mean, std float64) []float32 {
	out := make([]float32, n)
	for i := range out {
		out[i] = float32(mean + std*rng.NormFloat64())
	}
	return out
}

func writeSynthCheckpoint(t *testing.T, dir, configJSON string, tensors []synthTensor) {
	t.Helper()
	if err := os.WriteFile(filepath.Join(dir, "config.json"), []byte(configJSON), 0o644); err != nil {
		t.Fatalf("write config.json: %v", err)
	}
	type headerEntry struct {
		DType       string   `json:"dtype"`
		Shape       []int    `json:"shape"`
		DataOffsets []uint64 `json:"data_offsets"`
	}
	header := make(map[string]headerEntry, len(tensors))
	var payload []byte
	for _, ts := range tensors {
		start := uint64(len(payload))
		buf := make([]byte, len(ts.data)*4)
		for i, v := range ts.data {
			binary.LittleEndian.PutUint32(buf[i*4:], math.Float32bits(v))
		}
		payload = append(payload, buf...)
		header[ts.name] = headerEntry{
			DType:       "F32",
			Shape:       ts.shape,
			DataOffsets: []uint64{start, uint64(len(payload))},
		}
	}
	hdrBytes, err := json.Marshal(header)
	if err != nil {
		t.Fatalf("marshal safetensors header: %v", err)
	}
	var out []byte
	out = binary.LittleEndian.AppendUint64(out, uint64(len(hdrBytes)))
	out = append(out, hdrBytes...)
	out = append(out, payload...)
	if err := os.WriteFile(filepath.Join(dir, "model.safetensors"), out, 0o644); err != nil {
		t.Fatalf("write model.safetensors: %v", err)
	}
}
