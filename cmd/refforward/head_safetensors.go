package main

import (
	"bytes"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"slices"

	"github.com/townsendmerino/refforward/safetensors"
)

type safetensorsF32Tensor struct {
	Name  string
	Shape []int
	Data  []float32
}

// writeSafetensorsF32 writes tensors as a deterministic standard safetensors
// file (sorted tensor names, F32 little-endian data, optional __metadata__).
func writeSafetensorsF32(path string, metadata map[string]string, tensors []safetensorsF32Tensor) error {
	sorted := slices.Clone(tensors)
	slices.SortFunc(sorted, func(a, b safetensorsF32Tensor) int {
		if a.Name < b.Name {
			return -1
		}
		if a.Name > b.Name {
			return 1
		}
		return 0
	})

	header := make(orderedObject, 0, len(sorted)+1)
	if len(metadata) > 0 {
		rawMeta, err := json.Marshal(metadata)
		if err != nil {
			return fmt.Errorf("marshal safetensors metadata: %w", err)
		}
		header = append(header, jsonField{Key: "__metadata__", Raw: rawMeta})
	}

	var dataBuf bytes.Buffer
	offset := 0
	for _, ts := range sorted {
		if ts.Name == "" || ts.Name == "__metadata__" {
			return fmt.Errorf("invalid safetensors tensor name %q", ts.Name)
		}
		n := 1
		for _, d := range ts.Shape {
			if d < 0 {
				return fmt.Errorf("tensor %q negative shape %v", ts.Name, ts.Shape)
			}
			n *= d
		}
		if len(ts.Data) != n {
			return fmt.Errorf("tensor %q data len %d != shape %v product %d", ts.Name, len(ts.Data), ts.Shape, n)
		}
		nBytes := n * 4
		entry, err := json.Marshal(struct {
			DType       string `json:"dtype"`
			Shape       []int  `json:"shape"`
			DataOffsets [2]int `json:"data_offsets"`
		}{
			DType:       "F32",
			Shape:       ts.Shape,
			DataOffsets: [2]int{offset, offset + nBytes},
		})
		if err != nil {
			return fmt.Errorf("marshal header entry %q: %w", ts.Name, err)
		}
		header = append(header, jsonField{Key: ts.Name, Raw: entry})
		offset += nBytes
		for _, v := range ts.Data {
			var b [4]byte
			binary.LittleEndian.PutUint32(b[:], math.Float32bits(v))
			dataBuf.Write(b[:])
		}
	}

	headerBytes, err := json.Marshal(header)
	if err != nil {
		return fmt.Errorf("marshal safetensors header: %w", err)
	}
	if dir := filepath.Dir(path); dir != "" && dir != "." {
		if err := os.MkdirAll(dir, 0o755); err != nil {
			return fmt.Errorf("mkdir %s: %w", dir, err)
		}
	}
	var fileBuf bytes.Buffer
	var lenBuf [8]byte
	binary.LittleEndian.PutUint64(lenBuf[:], uint64(len(headerBytes)))
	fileBuf.Write(lenBuf[:])
	fileBuf.Write(headerBytes)
	fileBuf.Write(dataBuf.Bytes())
	if err := os.WriteFile(path, fileBuf.Bytes(), 0o644); err != nil {
		return fmt.Errorf("write %s: %w", path, err)
	}
	return nil
}

func readSafetensorsMatrix2D(store *safetensors.Store, name string) ([][]float64, error) {
	ts, err := store.Read(name)
	if err != nil {
		return nil, err
	}
	if len(ts.Shape) != 2 {
		return nil, fmt.Errorf("tensor %q has shape %v, want 2D", name, ts.Shape)
	}
	rows, cols := ts.Shape[0], ts.Shape[1]
	out := make([][]float64, rows)
	for r := range rows {
		out[r] = ts.Data[r*cols : (r+1)*cols]
	}
	return out, nil
}

func flatten2DF32(mat [][]float64) ([]int, []float32) {
	rows := len(mat)
	cols := 0
	if rows > 0 {
		cols = len(mat[0])
	}
	out := make([]float32, 0, rows*cols)
	for _, row := range mat {
		for _, v := range row {
			out = append(out, float32(v))
		}
	}
	return []int{rows, cols}, out
}

func slice1DF32(vec []float64) ([]int, []float32) {
	out := make([]float32, len(vec))
	for i, v := range vec {
		out[i] = float32(v)
	}
	return []int{len(vec)}, out
}

func readF32MatrixFile(path string, rows, cols int) ([][]float64, error) {
	b, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	want := rows * cols * 4
	if len(b) != want {
		return nil, fmt.Errorf("%s: %d bytes, want %d ([%d, %d] float32)", path, len(b), want, rows, cols)
	}
	out := make([][]float64, rows)
	for r := range rows {
		row := make([]float64, cols)
		for c := range cols {
			bits := binary.LittleEndian.Uint32(b[(r*cols+c)*4:])
			row[c] = float64(math.Float32frombits(bits))
		}
		out[r] = row
	}
	return out, nil
}

func writeF32MatrixFile(path string, mat [][]float64) error {
	if dir := filepath.Dir(path); dir != "" && dir != "." {
		if err := os.MkdirAll(dir, 0o755); err != nil {
			return fmt.Errorf("mkdir %s: %w", dir, err)
		}
	}
	rows := len(mat)
	cols := 0
	if rows > 0 {
		cols = len(mat[0])
	}
	buf := make([]byte, rows*cols*4)
	off := 0
	for _, row := range mat {
		for _, v := range row {
			binary.LittleEndian.PutUint32(buf[off:], math.Float32bits(float32(v)))
			off += 4
		}
	}
	return os.WriteFile(path, buf, 0o644)
}
