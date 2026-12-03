package audio

import (
	"archive/zip"
	"encoding/binary"
	"encoding/json"
	"io"
	"math"
	"os"
	"path/filepath"
	"slices"
	"testing"
)

func cosine(a, b []float64) float64 {
	var dotAB, normA, normB float64
	for i := range a {
		dotAB += a[i] * b[i]
		normA += a[i] * a[i]
		normB += b[i] * b[i]
	}
	if normA == 0 || normB == 0 {
		return 0
	}
	return dotAB / (math.Sqrt(normA) * math.Sqrt(normB))
}

func maxAbsDiff(a, b []float64) float64 {
	var m float64
	for i := range a {
		d := math.Abs(a[i] - b[i])
		if d > m {
			m = d
		}
	}
	return m
}

func flatten2D(x [][]float64) []float64 {
	var total int
	for _, row := range x {
		total += len(row)
	}
	out := make([]float64, 0, total)
	for _, row := range x {
		out = append(out, row...)
	}
	return out
}

func readZipBytes(t *testing.T, zr *zip.Reader, name string) []byte {
	t.Helper()
	for _, f := range zr.File {
		if f.Name == name {
			rc, err := f.Open()
			if err != nil {
				t.Fatalf("open %s in zip: %v", name, err)
			}
			defer rc.Close()
			b, err := io.ReadAll(rc)
			if err != nil {
				t.Fatalf("read %s in zip: %v", name, err)
			}
			return b
		}
	}
	t.Fatalf("entry %q not found in zip", name)
	return nil
}

func readZipF32(t *testing.T, zr *zip.Reader, name string) []float64 {
	t.Helper()
	raw := readZipBytes(t, zr, name)
	if len(raw)%4 != 0 {
		t.Fatalf("%s: byte length %d not divisible by 4", name, len(raw))
	}
	n := len(raw) / 4
	out := make([]float64, n)
	for i := range n {
		bits := binary.LittleEndian.Uint32(raw[i*4 : i*4+4])
		out[i] = float64(math.Float32frombits(bits))
	}
	return out
}

func readZipJSON(t *testing.T, zr *zip.Reader, name string, dst any) {
	t.Helper()
	raw := readZipBytes(t, zr, name)
	if err := json.Unmarshal(raw, dst); err != nil {
		t.Fatalf("unmarshal %s: %v", name, err)
	}
}

func reshape2D(flat []float64, rows, cols int) [][]float64 {
	out := make([][]float64, rows)
	for r := range rows {
		out[r] = flat[r*cols : (r+1)*cols]
	}
	return out
}

type synthTensor struct {
	shape []int
	data  []float64
}

func writeSynthCheckpoint(t *testing.T, cfgJSON string, tensors map[string]synthTensor) string {
	t.Helper()
	dir := t.TempDir()
	if err := os.WriteFile(filepath.Join(dir, "config.json"), []byte(cfgJSON), 0o600); err != nil {
		t.Fatalf("write config.json: %v", err)
	}

	names := make([]string, 0, len(tensors))
	for k := range tensors {
		names = append(names, k)
	}
	slices.Sort(names)

	header := make(map[string]any, len(names))
	var payload []byte
	for _, name := range names {
		st := tensors[name]
		start := len(payload)
		for _, v := range st.data {
			var buf [8]byte
			binary.LittleEndian.PutUint64(buf[:], math.Float64bits(v))
			payload = append(payload, buf[:]...)
		}
		end := len(payload)
		header[name] = map[string]any{
			"dtype":        "F64",
			"shape":        st.shape,
			"data_offsets": []int{start, end},
		}
	}

	hdrBytes, err := json.Marshal(header)
	if err != nil {
		t.Fatalf("marshal safetensors header: %v", err)
	}
	var file []byte
	var lenBuf [8]byte
	binary.LittleEndian.PutUint64(lenBuf[:], uint64(len(hdrBytes)))
	file = append(file, lenBuf[:]...)
	file = append(file, hdrBytes...)
	file = append(file, payload...)

	if err := os.WriteFile(filepath.Join(dir, "model.safetensors"), file, 0o600); err != nil {
		t.Fatalf("write model.safetensors: %v", err)
	}
	return dir
}
