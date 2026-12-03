package heads

import (
	"encoding/binary"
	"encoding/json"
	"fmt"
	"math"
	"math/rand/v2"
	"os"
	"path/filepath"
	"testing"

	"github.com/townsendmerino/refforward/safetensors"
)

func cosine(a, b []float64) float64 {
	var dotAB, normA, normB float64
	for i := range a {
		dotAB += a[i] * b[i]
		normA += a[i] * a[i]
		normB += b[i] * b[i]
	}
	return dotAB / (math.Sqrt(normA) * math.Sqrt(normB))
}

func maxAbsDiff(a, b []float64) float64 {
	var worst float64
	for i := range a {
		if d := math.Abs(a[i] - b[i]); d > worst {
			worst = d
		}
	}
	return worst
}

func flatten2D(xs [][]float64) []float64 {
	if len(xs) == 0 {
		return nil
	}
	out := make([]float64, 0, len(xs)*len(xs[0]))
	for _, row := range xs {
		out = append(out, row...)
	}
	return out
}

func readMatrix2D(store *safetensors.Store, name string) ([][]float64, error) {
	t, err := store.Read(name)
	if err != nil {
		return nil, err
	}
	if len(t.Shape) != 2 {
		return nil, fmt.Errorf("tensor %q: shape %v, want 2D", name, t.Shape)
	}
	rows, cols := t.Shape[0], t.Shape[1]
	out := make([][]float64, rows)
	for r := range rows {
		out[r] = t.Data[r*cols : (r+1)*cols]
	}
	return out, nil
}

func requireModelDir(t *testing.T, name string) string {
	t.Helper()
	root := os.Getenv("REFFORWARD_MODELS_DIR")
	if root == "" {
		t.Skipf("REFFORWARD_MODELS_DIR not set (need %s)", name)
	}
	dir := filepath.Join(root, name)
	if _, err := os.Stat(filepath.Join(dir, "config.json")); err != nil {
		t.Skipf("model %s not found at %s: %v", name, dir, err)
	}
	return dir
}

type synthTensor struct {
	name  string
	shape []int
	data  []float32
}

func randF32(rng *rand.Rand, n int, mean, std float64) []float32 {
	out := make([]float32, n)
	for i := range n {
		out[i] = float32(mean + std*rng.NormFloat64())
	}
	return out
}

func writeSafetensorsFile(t *testing.T, path string, tensors []synthTensor) {
	t.Helper()
	type hdrEntry struct {
		DType       string   `json:"dtype"`
		Shape       []int    `json:"shape"`
		DataOffsets []uint64 `json:"data_offsets"`
	}
	header := make(map[string]hdrEntry, len(tensors))
	var offset uint64
	var payload []byte
	for _, ts := range tensors {
		nBytes := uint64(len(ts.data)) * 4
		header[ts.name] = hdrEntry{
			DType:       "F32",
			Shape:       ts.shape,
			DataOffsets: []uint64{offset, offset + nBytes},
		}
		offset += nBytes
		buf := make([]byte, nBytes)
		for i, v := range ts.data {
			binary.LittleEndian.PutUint32(buf[i*4:], math.Float32bits(v))
		}
		payload = append(payload, buf...)
	}
	hdrJSON, err := json.Marshal(header)
	if err != nil {
		t.Fatalf("marshal safetensors header: %v", err)
	}
	out := make([]byte, 8+len(hdrJSON)+len(payload))
	binary.LittleEndian.PutUint64(out[:8], uint64(len(hdrJSON)))
	copy(out[8:], hdrJSON)
	copy(out[8+len(hdrJSON):], payload)
	if err := os.WriteFile(path, out, 0o644); err != nil {
		t.Fatalf("write %s: %v", path, err)
	}
}

func writeSynthCheckpoint(t *testing.T, dir, cfgJSON string, tensors []synthTensor) {
	t.Helper()
	if err := os.WriteFile(filepath.Join(dir, "config.json"), []byte(cfgJSON), 0o644); err != nil {
		t.Fatalf("write config.json: %v", err)
	}
	writeSafetensorsFile(t, filepath.Join(dir, "model.safetensors"), tensors)
}

func f32To64(s []float32) []float64 {
	out := make([]float64, len(s))
	for i, v := range s {
		out[i] = float64(v)
	}
	return out
}

func refMatVec(w, b []float32, rows, cols int, x []float64) []float64 {
	out := make([]float64, rows)
	for r := range rows {
		var s float64
		for c := range cols {
			s += float64(w[r*cols+c]) * x[c]
		}
		if b != nil {
			s += float64(b[r])
		}
		out[r] = s
	}
	return out
}

func refRMSNorm(x, w []float64, eps float64) []float64 {
	var sq float64
	for _, v := range x {
		sq += v * v
	}
	inv := 1.0 / math.Sqrt(sq/float64(len(x))+eps)
	y := make([]float64, len(x))
	for i := range x {
		y[i] = x[i] * inv * w[i]
	}
	return y
}
