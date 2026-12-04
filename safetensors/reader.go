// Package safetensors reads single-file and sharded Hugging Face safetensors
// checkpoints, validating header structure and byte ranges and exposing zero-copy
// views over raw tensor bytes as well as float64 decoding.
package safetensors

import (
	"encoding/binary"
	"encoding/json"
	"errors"
	"fmt"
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

// View is a read-only view over a tensor's raw bytes in its stored dtype.
// Its backing memory is owned by the Store and remains valid until Store.Close.
type View struct {
	Name  string
	DType string
	Shape []int
	Raw   []byte
}

// DecodeFloat64 decodes len(dst) elements starting at element index elemOffset
// into dst. Only F64, F32, BF16, and F16 views are supported.
func (v View) DecodeFloat64(dst []float64, elemOffset int) error {
	elemBytes, ok := floatDTypeSize(v.DType)
	if !ok {
		return fmt.Errorf("tensor %q: unsupported dtype %q (want F64, F32, BF16, or F16)", v.Name, v.DType)
	}
	if elemOffset < 0 {
		return fmt.Errorf("tensor %q: negative element offset %d", v.Name, elemOffset)
	}
	if elemOffset > math.MaxInt/elemBytes || len(dst) > math.MaxInt/elemBytes {
		return fmt.Errorf("tensor %q: decode range overflows int", v.Name)
	}
	byteStart := elemOffset * elemBytes
	byteLen := len(dst) * elemBytes
	if byteStart > len(v.Raw) || byteLen > len(v.Raw)-byteStart {
		return fmt.Errorf("tensor %q: decode range [%d, %d) exceeds %d raw bytes", v.Name, byteStart, byteStart+byteLen, len(v.Raw))
	}
	raw := v.Raw[byteStart : byteStart+byteLen]
	switch v.DType {
	case "F64":
		for i := range dst {
			bits := binary.LittleEndian.Uint64(raw[i*8 : i*8+8])
			dst[i] = math.Float64frombits(bits)
		}
	case "F32":
		for i := range dst {
			bits := binary.LittleEndian.Uint32(raw[i*4 : i*4+4])
			dst[i] = F32ToFloat64(bits)
		}
	case "BF16":
		for i := range dst {
			bits := binary.LittleEndian.Uint16(raw[i*2 : i*2+2])
			dst[i] = BF16ToFloat64(bits)
		}
	case "F16":
		for i := range dst {
			bits := binary.LittleEndian.Uint16(raw[i*2 : i*2+2])
			dst[i] = F16ToFloat64(bits)
		}
	}
	return nil
}

// SliceRows returns a zero-copy sub-view covering leading-axis rows [rowStart, rowEnd).
// The returned View shares the same backing byte slice (no copy is made).
func (v View) SliceRows(rowStart, rowEnd int) (View, error) {
	if len(v.Shape) == 0 {
		return View{}, fmt.Errorf("tensor %q: cannot slice rows of scalar tensor", v.Name)
	}
	rows := v.Shape[0]
	if rowStart < 0 || rowEnd < rowStart || rowEnd > rows {
		return View{}, fmt.Errorf("tensor %q: row range [%d, %d) out of bounds for %d rows", v.Name, rowStart, rowEnd, rows)
	}
	elemBytes, ok := dtypeSize(v.DType)
	if !ok {
		return View{}, fmt.Errorf("tensor %q: unknown dtype %q", v.Name, v.DType)
	}
	rowElems, err := shapeElements(v.Shape[1:])
	if err != nil {
		return View{}, fmt.Errorf("tensor %q: %w", v.Name, err)
	}
	if rowElems > math.MaxInt/elemBytes {
		return View{}, fmt.Errorf("tensor %q: row byte size overflows int", v.Name)
	}
	rowBytes := rowElems * elemBytes
	if rowBytes > 0 && rowEnd > math.MaxInt/rowBytes {
		return View{}, fmt.Errorf("tensor %q: row slice byte offset overflows int", v.Name)
	}
	byteStart := rowStart * rowBytes
	byteEnd := rowEnd * rowBytes
	if byteEnd > len(v.Raw) {
		return View{}, fmt.Errorf("tensor %q: row range [%d, %d) byte range [%d, %d) exceeds %d raw bytes", v.Name, rowStart, rowEnd, byteStart, byteEnd, len(v.Raw))
	}
	subShape := slices.Clone(v.Shape)
	subShape[0] = rowEnd - rowStart
	return View{
		Name:  fmt.Sprintf("%s[%d:%d]", v.Name, rowStart, rowEnd),
		DType: v.DType,
		Shape: subShape,
		Raw:   v.Raw[byteStart:byteEnd:byteEnd],
	}, nil
}

// Float64 decodes the entire view into a newly allocated float64 slice.
func (v View) Float64() ([]float64, error) {
	elemBytes, ok := floatDTypeSize(v.DType)
	if !ok {
		return nil, fmt.Errorf("tensor %q: unsupported dtype %q (want F64, F32, BF16, or F16)", v.Name, v.DType)
	}
	if len(v.Raw)%elemBytes != 0 {
		return nil, fmt.Errorf("tensor %q: raw byte length %d not divisible by %d", v.Name, len(v.Raw), elemBytes)
	}
	data := make([]float64, len(v.Raw)/elemBytes)
	if err := v.DecodeFloat64(data, 0); err != nil {
		return nil, err
	}
	return data, nil
}

// Int64 decodes an I64 tensor view into a newly allocated int64 slice.
func (v View) Int64() ([]int64, error) {
	if v.DType != "I64" {
		return nil, fmt.Errorf("tensor %q: unsupported dtype %q (want I64)", v.Name, v.DType)
	}
	if len(v.Raw)%8 != 0 {
		return nil, fmt.Errorf("tensor %q: raw byte length %d not divisible by 8", v.Name, len(v.Raw))
	}
	n := len(v.Raw) / 8
	data := make([]int64, n)
	for i := range n {
		data[i] = int64(binary.LittleEndian.Uint64(v.Raw[i*8 : i*8+8]))
	}
	return data, nil
}

// Tensor holds a named tensor decoded to row-major float64 values.
type Tensor struct {
	Name  string
	DType string
	Shape []int
	Data  []float64
}

type tensorEntry struct {
	dtype string
	shape []int
	raw   []byte
}

type mappedFile struct {
	data   []byte
	mapped bool
}

// Store indexes one or more validated safetensors files. Call Close when done
// to unmap any memory-mapped files.
type Store struct {
	tensors map[string]tensorEntry
	files   []mappedFile
	closed  bool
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
	data, mapped, err := mapFile(path)
	if err != nil {
		return nil, err
	}
	entries, err := parseHeader(path, data)
	if err != nil {
		if mapped {
			_ = unmapFile(data)
		}
		return nil, err
	}
	return &Store{
		tensors: entries,
		files:   []mappedFile{{data: data, mapped: mapped}},
	}, nil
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

	store := &Store{}
	ok := false
	defer func() {
		if !ok {
			_ = store.Close()
		}
	}()

	allEntries := make(map[string]tensorEntry, len(idx.WeightMap))
	owners := make(map[string][]string, len(idx.WeightMap))
	for _, shard := range slices.Sorted(maps.Keys(shardNames)) {
		shardPath, err := safeShardPath(absDir, shard)
		if err != nil {
			return nil, fmt.Errorf("%s: shard %q: %w", indexPath, shard, err)
		}
		data, mapped, err := mapFile(shardPath)
		if err != nil {
			return nil, err
		}
		store.files = append(store.files, mappedFile{data: data, mapped: mapped})
		entries, err := parseHeader(shardPath, data)
		if err != nil {
			return nil, err
		}
		for name, entry := range entries {
			owners[name] = append(owners[name], shard)
			allEntries[name] = entry
		}
	}

	combined := make(map[string]tensorEntry, len(idx.WeightMap))
	for _, name := range slices.Sorted(maps.Keys(idx.WeightMap)) {
		shards := owners[name]
		switch len(shards) {
		case 0:
			return nil, fmt.Errorf("%s: tensor %q listed in shard %q not found in any indexed shard", indexPath, name, idx.WeightMap[name])
		case 1:
			combined[name] = allEntries[name]
		default:
			return nil, fmt.Errorf("%s: tensor %q duplicated across indexed shards %v", indexPath, name, shards)
		}
	}
	store.tensors = combined
	ok = true
	return store, nil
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

func parseHeader(path string, data []byte) (map[string]tensorEntry, error) {
	fileSize := len(data)
	if fileSize < 8 {
		return nil, fmt.Errorf("%s: file too small (%d bytes)", path, fileSize)
	}

	headerLen := binary.LittleEndian.Uint64(data[:8])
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
	dataOrigin := 8 + headerLen

	var rawMap map[string]json.RawMessage
	if err := json.Unmarshal(data[8:dataOrigin], &rawMap); err != nil {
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

		absStart := dataOrigin + start
		absEnd := dataOrigin + end
		if absEnd > uint64(len(data)) {
			return nil, fmt.Errorf("%s: tensor %q: byte range [%d, %d) exceeds file size %d", path, name, absStart, absEnd, len(data))
		}

		entries[name] = tensorEntry{
			dtype: h.DType,
			shape: h.Shape,
			raw:   data[absStart:absEnd:absEnd],
		}
	}
	return entries, nil
}

func floatDTypeSize(dtype string) (int, bool) {
	switch dtype {
	case "F64":
		return 8, true
	case "F32":
		return 4, true
	case "BF16", "F16":
		return 2, true
	default:
		return 0, false
	}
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

// Close releases any memory mappings held by the Store. Calling Close more than
// once is a no-op. Any Views obtained from the Store must not be used after Close.
func (s *Store) Close() error {
	if s == nil || s.closed {
		return nil
	}
	s.closed = true
	s.tensors = nil
	var firstErr error
	for _, f := range s.files {
		if f.mapped {
			if err := unmapFile(f.data); err != nil && firstErr == nil {
				firstErr = err
			}
		}
	}
	s.files = nil
	return firstErr
}

// View returns a zero-copy view over the named tensor's raw bytes.
func (s *Store) View(name string) (View, error) {
	if s.closed {
		return View{}, fmt.Errorf("store is closed")
	}
	e, ok := s.tensors[name]
	if !ok {
		return View{}, fmt.Errorf("tensor %q not found", name)
	}
	return View{
		Name:  name,
		DType: e.dtype,
		Shape: slices.Clone(e.shape),
		Raw:   e.raw,
	}, nil
}

// Read decodes the named tensor (F64, F32, BF16, or F16) into float64 values.
func (s *Store) Read(name string) (Tensor, error) {
	v, err := s.View(name)
	if err != nil {
		return Tensor{}, err
	}
	data, err := v.Float64()
	if err != nil {
		return Tensor{}, err
	}
	return Tensor{
		Name:  v.Name,
		DType: v.DType,
		Shape: v.Shape,
		Data:  data,
	}, nil
}
