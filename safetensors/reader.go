// Package safetensors reads single-file and sharded Hugging Face safetensors
// checkpoints into float64 slices, validating header structure and byte ranges.
package safetensors

import (
	"encoding/binary"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"maps"
	"math"
	"os"
	"path/filepath"
	"slices"
	"strings"
)

const (
	// maxHeaderBytes caps the JSON header size to avoid excessive allocations
	// on corrupt files whose leading uint64 length is garbage.
	maxHeaderBytes = 100 << 20

	indexFileName  = "model.safetensors.index.json"
	singleFileName = "model.safetensors"
)

// Meta describes a tensor's dtype and shape without loading its payload.
type Meta struct {
	DType string
	Shape []int
}

// Tensor holds a named tensor decoded to row-major float64 values.
type Tensor struct {
	Name  string
	DType string
	Shape []int
	Data  []float64
}

type tensorEntry struct {
	shardPath  string
	dataOrigin int64
	dtype      string
	shape      []int
	start      uint64
	end        uint64
	numElems   int
}

// Store indexes one or more validated safetensors files.
type Store struct {
	tensors map[string]tensorEntry
}

// OpenDir opens a checkpoint directory containing either a sharded index
// (model.safetensors.index.json) or a single model.safetensors file.
func OpenDir(dir string) (*Store, error) {
	indexPath := filepath.Join(dir, indexFileName)
	if _, err := os.Stat(indexPath); err == nil {
		return openSharded(dir, indexPath)
	} else if !errors.Is(err, os.ErrNotExist) {
		return nil, fmt.Errorf("stat %s: %w", indexPath, err)
	}
	return OpenFile(filepath.Join(dir, singleFileName))
}

// OpenFile opens and validates a single safetensors file.
func OpenFile(path string) (*Store, error) {
	entries, err := parseHeader(path)
	if err != nil {
		return nil, err
	}
	return &Store{tensors: entries}, nil
}

type indexFile struct {
	WeightMap map[string]string `json:"weight_map"`
}

func openSharded(dir, indexPath string) (*Store, error) {
	raw, err := os.ReadFile(indexPath)
	if err != nil {
		return nil, fmt.Errorf("read %s: %w", indexPath, err)
	}
	var idx indexFile
	if err := json.Unmarshal(raw, &idx); err != nil {
		return nil, fmt.Errorf("parse %s: %w", indexPath, err)
	}
	if len(idx.WeightMap) == 0 {
		return nil, fmt.Errorf("%s: empty weight_map", indexPath)
	}

	absDir, err := filepath.Abs(dir)
	if err != nil {
		return nil, fmt.Errorf("resolve %s: %w", dir, err)
	}

	// Collect unique shard files and parse each once.
	shardNames := make(map[string]struct{})
	for _, shard := range idx.WeightMap {
		shardNames[shard] = struct{}{}
	}

	shardEntries := make(map[string]map[string]tensorEntry, len(shardNames))
	for _, shard := range slices.Sorted(maps.Keys(shardNames)) {
		shardPath, err := safeShardPath(absDir, shard)
		if err != nil {
			return nil, fmt.Errorf("%s: shard %q: %w", indexPath, shard, err)
		}
		entries, err := parseHeader(shardPath)
		if err != nil {
			return nil, err
		}
		shardEntries[shard] = entries
	}

	combined := make(map[string]tensorEntry, len(idx.WeightMap))
	for _, name := range slices.Sorted(maps.Keys(idx.WeightMap)) {
		shard := idx.WeightMap[name]
		entry, ok := shardEntries[shard][name]
		if !ok {
			return nil, fmt.Errorf("%s: tensor %q listed in shard %q not found in header", indexPath, name, shard)
		}
		combined[name] = entry
	}
	return &Store{tensors: combined}, nil
}

func safeShardPath(absDir, shard string) (string, error) {
	if shard == "" || filepath.IsAbs(shard) {
		return "", errors.New("shard path must be relative")
	}
	joined := filepath.Join(absDir, shard)
	rel, err := filepath.Rel(absDir, joined)
	if err != nil || rel == ".." || strings.HasPrefix(rel, ".."+string(os.PathSeparator)) {
		return "", errors.New("shard path escapes checkpoint directory")
	}
	return joined, nil
}

type rawTensorHeader struct {
	DType       string   `json:"dtype"`
	Shape       []int    `json:"shape"`
	DataOffsets []uint64 `json:"data_offsets"`
}

func parseHeader(path string) (map[string]tensorEntry, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, fmt.Errorf("open %s: %w", path, err)
	}
	defer f.Close()

	info, err := f.Stat()
	if err != nil {
		return nil, fmt.Errorf("stat %s: %w", path, err)
	}
	fileSize := info.Size()
	if fileSize < 8 {
		return nil, fmt.Errorf("%s: file too small (%d bytes)", path, fileSize)
	}

	var lenBuf [8]byte
	if _, err := io.ReadFull(f, lenBuf[:]); err != nil {
		return nil, fmt.Errorf("%s: read header length: %w", path, err)
	}
	headerLen := binary.LittleEndian.Uint64(lenBuf[:])
	if headerLen == 0 {
		return nil, fmt.Errorf("%s: empty header", path)
	}
	if headerLen > maxHeaderBytes {
		return nil, fmt.Errorf("%s: header length %d exceeds limit %d", path, headerLen, maxHeaderBytes)
	}
	dataLen := uint64(fileSize - 8)
	if headerLen > dataLen {
		return nil, fmt.Errorf("%s: header length %d exceeds file size %d", path, headerLen, fileSize)
	}
	payloadLen := dataLen - headerLen
	dataOrigin := int64(8 + headerLen)

	headerBytes := make([]byte, headerLen)
	if _, err := io.ReadFull(f, headerBytes); err != nil {
		return nil, fmt.Errorf("%s: read header: %w", path, err)
	}

	var rawMap map[string]json.RawMessage
	if err := json.Unmarshal(headerBytes, &rawMap); err != nil {
		return nil, fmt.Errorf("%s: parse header JSON: %w", path, err)
	}
	if rawMap == nil {
		return nil, fmt.Errorf("%s: header JSON must be an object", path)
	}

	entries := make(map[string]tensorEntry, len(rawMap))
	for name, rawVal := range rawMap {
		if name == "__metadata__" {
			continue
		}
		var h rawTensorHeader
		if err := json.Unmarshal(rawVal, &h); err != nil {
			return nil, fmt.Errorf("%s: tensor %q: %w", path, name, err)
		}
		elemBytes, ok := dtypeSize(h.DType)
		if !ok {
			return nil, fmt.Errorf("%s: tensor %q: unknown dtype %q", path, name, h.DType)
		}
		if len(h.DataOffsets) != 2 {
			return nil, fmt.Errorf("%s: tensor %q: data_offsets must have 2 elements, got %d", path, name, len(h.DataOffsets))
		}
		start, end := h.DataOffsets[0], h.DataOffsets[1]
		if start > end {
			return nil, fmt.Errorf("%s: tensor %q: data_offsets [%d, %d] out of order", path, name, start, end)
		}
		if end > payloadLen {
			return nil, fmt.Errorf("%s: tensor %q: data_offsets [%d, %d] exceed payload size %d", path, name, start, end, payloadLen)
		}

		numElems, err := shapeElements(h.Shape)
		if err != nil {
			return nil, fmt.Errorf("%s: tensor %q: %w", path, name, err)
		}
		if uint64(numElems) > math.MaxUint64/uint64(elemBytes) {
			return nil, fmt.Errorf("%s: tensor %q: byte size overflows uint64", path, name)
		}
		wantBytes := uint64(numElems) * uint64(elemBytes)
		if end-start != wantBytes {
			return nil, fmt.Errorf("%s: tensor %q: byte range %d != dtype %s x shape %v (%d bytes)", path, name, end-start, h.DType, h.Shape, wantBytes)
		}

		entries[name] = tensorEntry{
			shardPath:  path,
			dataOrigin: dataOrigin,
			dtype:      h.DType,
			shape:      h.Shape,
			start:      start,
			end:        end,
			numElems:   numElems,
		}
	}
	return entries, nil
}

func dtypeSize(dtype string) (int, bool) {
	switch dtype {
	case "F64", "I64", "U64":
		return 8, true
	case "F32", "I32", "U32":
		return 4, true
	case "F16", "BF16", "I16", "U16":
		return 2, true
	case "I8", "U8", "BOOL":
		return 1, true
	default:
		return 0, false
	}
}

func shapeElements(shape []int) (int, error) {
	n := 1
	for _, d := range shape {
		if d < 0 {
			return 0, fmt.Errorf("negative dimension %d in shape %v", d, shape)
		}
		if d == 0 {
			return 0, nil
		}
		if n > math.MaxInt/d {
			return 0, fmt.Errorf("shape %v overflows int", shape)
		}
		n *= d
	}
	return n, nil
}

// Names returns all tensor names in sorted order.
func (s *Store) Names() []string {
	return slices.Sorted(maps.Keys(s.tensors))
}

// Has reports whether the named tensor exists in the store.
func (s *Store) Has(name string) bool {
	_, ok := s.tensors[name]
	return ok
}

// Meta returns the dtype and a copy of the shape for the named tensor.
func (s *Store) Meta(name string) (Meta, bool) {
	e, ok := s.tensors[name]
	if !ok {
		return Meta{}, false
	}
	return Meta{DType: e.dtype, Shape: slices.Clone(e.shape)}, true
}

// Read decodes the named tensor (F32, BF16, or F16) into float64 values.
func (s *Store) Read(name string) (Tensor, error) {
	e, ok := s.tensors[name]
	if !ok {
		return Tensor{}, fmt.Errorf("tensor %q not found", name)
	}
	switch e.dtype {
	case "F32", "BF16", "F16":
	default:
		return Tensor{}, fmt.Errorf("tensor %q: unsupported dtype %q (want F32, BF16, or F16)", name, e.dtype)
	}

	raw := make([]byte, e.end-e.start)
	if len(raw) > 0 {
		f, err := os.Open(e.shardPath)
		if err != nil {
			return Tensor{}, fmt.Errorf("open %s: %w", e.shardPath, err)
		}
		defer f.Close()

		offset := e.dataOrigin + int64(e.start)
		if _, err := f.ReadAt(raw, offset); err != nil {
			return Tensor{}, fmt.Errorf("read %q from %s: %w", name, e.shardPath, err)
		}
	}

	data := make([]float64, e.numElems)
	switch e.dtype {
	case "F32":
		for i := range e.numElems {
			bits := binary.LittleEndian.Uint32(raw[i*4 : i*4+4])
			data[i] = F32ToFloat64(bits)
		}
	case "BF16":
		for i := range e.numElems {
			bits := binary.LittleEndian.Uint16(raw[i*2 : i*2+2])
			data[i] = BF16ToFloat64(bits)
		}
	case "F16":
		for i := range e.numElems {
			bits := binary.LittleEndian.Uint16(raw[i*2 : i*2+2])
			data[i] = F16ToFloat64(bits)
		}
	}

	return Tensor{
		Name:  name,
		DType: e.dtype,
		Shape: slices.Clone(e.shape),
		Data:  data,
	}, nil
}
