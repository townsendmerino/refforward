package safetensors

import (
	"encoding/binary"
	"encoding/json"
	"math"
	"os"
	"path/filepath"
	"runtime"
	"slices"
	"testing"
)

type testTensorSpec struct {
	name  string
	dtype string
	shape []int
	raw   []byte
}

func writeTestSafetensors(t *testing.T, path string, specs []testTensorSpec) {
	t.Helper()
	hdr := make(map[string]any, len(specs)+1)
	hdr["__metadata__"] = map[string]string{"format": "pt"}
	var payload []byte
	for _, sp := range specs {
		start := len(payload)
		payload = append(payload, sp.raw...)
		end := len(payload)
		hdr[sp.name] = map[string]any{
			"dtype":        sp.dtype,
			"shape":        sp.shape,
			"data_offsets": []int{start, end},
		}
	}
	hdrBytes, err := json.Marshal(hdr)
	if err != nil {
		t.Fatalf("marshal header: %v", err)
	}
	buf := make([]byte, 8+len(hdrBytes)+len(payload))
	binary.LittleEndian.PutUint64(buf[:8], uint64(len(hdrBytes)))
	copy(buf[8:], hdrBytes)
	copy(buf[8+len(hdrBytes):], payload)
	if err := os.WriteFile(path, buf, 0o644); err != nil {
		t.Fatalf("write %s: %v", path, err)
	}
}

func u16Bytes(vals ...uint16) []byte {
	b := make([]byte, 2*len(vals))
	for i, v := range vals {
		binary.LittleEndian.PutUint16(b[2*i:], v)
	}
	return b
}

func f32Bytes(vals ...float32) []byte {
	b := make([]byte, 4*len(vals))
	for i, v := range vals {
		binary.LittleEndian.PutUint32(b[4*i:], math.Float32bits(v))
	}
	return b
}

func TestReadSingleDTypes(t *testing.T) {
	t.Parallel()
	dir := t.TempDir()

	// F32 file.
	f32Path := filepath.Join(dir, "f32.safetensors")
	writeTestSafetensors(t, f32Path, []testTensorSpec{
		{name: "w", dtype: "F32", shape: []int{2, 2}, raw: f32Bytes(1.5, -2.25, 0.0, 4.0)},
	})
	st, err := OpenFile(f32Path)
	if err != nil {
		t.Fatalf("OpenFile(f32): %v", err)
	}
	defer st.Close()
	got, err := st.Read("w")
	if err != nil {
		t.Fatalf("Read(w): %v", err)
	}
	wantF32 := []float64{1.5, -2.25, 0.0, 4.0}
	if got.DType != "F32" || !slices.Equal(got.Shape, []int{2, 2}) || !slices.Equal(got.Data, wantF32) {
		t.Fatalf("F32 tensor = %+v, want shape [2 2] data %v", got, wantF32)
	}

	// BF16 file.
	bf16Path := filepath.Join(dir, "bf16.safetensors")
	writeTestSafetensors(t, bf16Path, []testTensorSpec{
		{name: "b", dtype: "BF16", shape: []int{3}, raw: u16Bytes(0x3f80, 0xc000, 0x3fc0)},
	})
	stBF16, err := OpenFile(bf16Path)
	if err != nil {
		t.Fatalf("OpenFile(bf16): %v", err)
	}
	defer stBF16.Close()
	got, err = stBF16.Read("b")
	if err != nil {
		t.Fatalf("Read(b): %v", err)
	}
	wantBF16 := []float64{1.0, -2.0, 1.5}
	if got.DType != "BF16" || !slices.Equal(got.Shape, []int{3}) || !slices.Equal(got.Data, wantBF16) {
		t.Fatalf("BF16 tensor = %+v, want shape [3] data %v", got, wantBF16)
	}

	// F16 file.
	f16Path := filepath.Join(dir, "f16.safetensors")
	writeTestSafetensors(t, f16Path, []testTensorSpec{
		{name: "h", dtype: "F16", shape: []int{1, 3}, raw: u16Bytes(0x3c00, 0xbc00, 0x3e00)},
	})
	stF16, err := OpenFile(f16Path)
	if err != nil {
		t.Fatalf("OpenFile(f16): %v", err)
	}
	defer stF16.Close()
	got, err = stF16.Read("h")
	if err != nil {
		t.Fatalf("Read(h): %v", err)
	}
	wantF16 := []float64{1.0, -1.0, 1.5}
	if got.DType != "F16" || !slices.Equal(got.Shape, []int{1, 3}) || !slices.Equal(got.Data, wantF16) {
		t.Fatalf("F16 tensor = %+v, want shape [1 3] data %v", got, wantF16)
	}

	// F64 + I64 file (e.g. Model2Vec weights and mapping).
	f64Buf := make([]byte, 16)
	binary.LittleEndian.PutUint64(f64Buf[0:8], math.Float64bits(0.125))
	binary.LittleEndian.PutUint64(f64Buf[8:16], math.Float64bits(-3.75))
	i64Buf := make([]byte, 16)
	binary.LittleEndian.PutUint64(i64Buf[0:8], 42)
	binary.LittleEndian.PutUint64(i64Buf[8:16], ^uint64(6)) // -7 in two's complement
	f64Path := filepath.Join(dir, "f64_i64.safetensors")
	writeTestSafetensors(t, f64Path, []testTensorSpec{
		{name: "d", dtype: "F64", shape: []int{2}, raw: f64Buf},
		{name: "m", dtype: "I64", shape: []int{2}, raw: i64Buf},
	})
	stF64, err := OpenFile(f64Path)
	if err != nil {
		t.Fatalf("OpenFile(f64_i64): %v", err)
	}
	defer stF64.Close()
	got, err = stF64.Read("d")
	if err != nil {
		t.Fatalf("Read(d): %v", err)
	}
	wantF64 := []float64{0.125, -3.75}
	if got.DType != "F64" || !slices.Equal(got.Shape, []int{2}) || !slices.Equal(got.Data, wantF64) {
		t.Fatalf("F64 tensor = %+v, want shape [2] data %v", got, wantF64)
	}
	vm, err := stF64.View("m")
	if err != nil {
		t.Fatalf("View(m): %v", err)
	}
	gotI64, err := vm.Int64()
	if err != nil {
		t.Fatalf("Int64(m): %v", err)
	}
	wantI64 := []int64{42, -7}
	if !slices.Equal(gotI64, wantI64) {
		t.Fatalf("I64 data = %v, want %v", gotI64, wantI64)
	}
	vd, _ := stF64.View("d")
	if _, err := vd.Int64(); err == nil {
		t.Fatalf("Int64 on F64 tensor succeeded, want error")
	}
}

func TestOpenDirSharded(t *testing.T) {
	t.Parallel()
	dir := t.TempDir()

	writeTestSafetensors(t, filepath.Join(dir, "model-00001-of-00002.safetensors"), []testTensorSpec{
		{name: "a", dtype: "F32", shape: []int{2}, raw: f32Bytes(1.0, 2.0)},
	})
	writeTestSafetensors(t, filepath.Join(dir, "model-00002-of-00002.safetensors"), []testTensorSpec{
		{name: "b", dtype: "BF16", shape: []int{2}, raw: u16Bytes(0x4040, 0xc080)}, // 3.0, -4.0
	})
	idx := map[string]any{
		"weight_map": map[string]string{
			"a": "model-00001-of-00002.safetensors",
			"b": "model-00002-of-00002.safetensors",
		},
	}
	idxBytes, _ := json.Marshal(idx)
	if err := os.WriteFile(filepath.Join(dir, indexFileName), idxBytes, 0o644); err != nil {
		t.Fatal(err)
	}

	st, err := OpenDir(dir)
	if err != nil {
		t.Fatalf("OpenDir(sharded): %v", err)
	}
	defer st.Close()
	if !slices.Equal(st.Names(), []string{"a", "b"}) {
		t.Fatalf("Names() = %v, want [a b]", st.Names())
	}
	ta, err := st.Read("a")
	if err != nil || !slices.Equal(ta.Data, []float64{1.0, 2.0}) {
		t.Fatalf("Read(a) = %v, err=%v", ta.Data, err)
	}
	tb, err := st.Read("b")
	if err != nil || !slices.Equal(tb.Data, []float64{3.0, -4.0}) {
		t.Fatalf("Read(b) = %v, err=%v", tb.Data, err)
	}
}

func TestOpenDirShardedMismatchedIndex(t *testing.T) {
	t.Parallel()

	t.Run("swapped_shards_accepted", func(t *testing.T) {
		t.Parallel()
		dir := t.TempDir()
		writeTestSafetensors(t, filepath.Join(dir, "model-00001-of-00002.safetensors"), []testTensorSpec{
			{name: "b", dtype: "F32", shape: []int{2}, raw: f32Bytes(3.0, -4.0)},
		})
		writeTestSafetensors(t, filepath.Join(dir, "model-00002-of-00002.safetensors"), []testTensorSpec{
			{name: "a", dtype: "F32", shape: []int{2}, raw: f32Bytes(1.0, 2.0)},
		})
		idx := map[string]any{
			"weight_map": map[string]string{
				"a": "model-00001-of-00002.safetensors",
				"b": "model-00002-of-00002.safetensors",
			},
		}
		idxBytes, _ := json.Marshal(idx)
		if err := os.WriteFile(filepath.Join(dir, indexFileName), idxBytes, 0o644); err != nil {
			t.Fatal(err)
		}

		st, err := OpenDir(dir)
		if err != nil {
			t.Fatalf("OpenDir(swapped): %v", err)
		}
		defer st.Close()
		ta, err := st.Read("a")
		if err != nil || !slices.Equal(ta.Data, []float64{1.0, 2.0}) {
			t.Fatalf("Read(a) = %v, err=%v", ta.Data, err)
		}
		tb, err := st.Read("b")
		if err != nil || !slices.Equal(tb.Data, []float64{3.0, -4.0}) {
			t.Fatalf("Read(b) = %v, err=%v", tb.Data, err)
		}
	})

	t.Run("missing_tensor_rejected", func(t *testing.T) {
		t.Parallel()
		dir := t.TempDir()
		writeTestSafetensors(t, filepath.Join(dir, "model-00001-of-00002.safetensors"), []testTensorSpec{
			{name: "a", dtype: "F32", shape: []int{1}, raw: f32Bytes(1.0)},
		})
		writeTestSafetensors(t, filepath.Join(dir, "model-00002-of-00002.safetensors"), []testTensorSpec{
			{name: "other", dtype: "F32", shape: []int{1}, raw: f32Bytes(2.0)},
		})
		idx := map[string]any{
			"weight_map": map[string]string{
				"a": "model-00001-of-00002.safetensors",
				"b": "model-00002-of-00002.safetensors",
			},
		}
		idxBytes, _ := json.Marshal(idx)
		if err := os.WriteFile(filepath.Join(dir, indexFileName), idxBytes, 0o644); err != nil {
			t.Fatal(err)
		}
		if _, err := OpenDir(dir); err == nil {
			t.Fatal("OpenDir with missing tensor succeeded, want error")
		}
	})

	t.Run("duplicate_tensor_rejected", func(t *testing.T) {
		t.Parallel()
		dir := t.TempDir()
		writeTestSafetensors(t, filepath.Join(dir, "model-00001-of-00002.safetensors"), []testTensorSpec{
			{name: "a", dtype: "F32", shape: []int{1}, raw: f32Bytes(1.0)},
		})
		writeTestSafetensors(t, filepath.Join(dir, "model-00002-of-00002.safetensors"), []testTensorSpec{
			{name: "a", dtype: "F32", shape: []int{1}, raw: f32Bytes(2.0)},
			{name: "b", dtype: "F32", shape: []int{1}, raw: f32Bytes(3.0)},
		})
		idx := map[string]any{
			"weight_map": map[string]string{
				"a": "model-00001-of-00002.safetensors",
				"b": "model-00002-of-00002.safetensors",
			},
		}
		idxBytes, _ := json.Marshal(idx)
		if err := os.WriteFile(filepath.Join(dir, indexFileName), idxBytes, 0o644); err != nil {
			t.Fatal(err)
		}
		if _, err := OpenDir(dir); err == nil {
			t.Fatal("OpenDir with duplicated tensor across shards succeeded, want error")
		}
	})
}

func TestMalformedHeadersReturnErrors(t *testing.T) {
	t.Parallel()
	dir := t.TempDir()

	makeRaw := func(hdr string, payload []byte) []byte {
		b := make([]byte, 8+len(hdr)+len(payload))
		binary.LittleEndian.PutUint64(b[:8], uint64(len(hdr)))
		copy(b[8:], hdr)
		copy(b[8+len(hdr):], payload)
		return b
	}

	tooBigLen := make([]byte, 16)
	binary.LittleEndian.PutUint64(tooBigLen[:8], 9999)

	zeroLen := make([]byte, 16)
	binary.LittleEndian.PutUint64(zeroLen[:8], 0)

	cases := []struct {
		name string
		raw  []byte
	}{
		{"too_small", []byte{1, 2, 3}},
		{"zero_header_len", zeroLen},
		{"header_past_eof", tooBigLen},
		{"bad_json", makeRaw("{not-json", nil)},
		{"null_json", makeRaw("null", nil)},
		{"non_object_tensor", makeRaw(`{"a": 123}`, nil)},
		{"unknown_dtype", makeRaw(`{"a":{"dtype":"BOGUS","shape":[1],"data_offsets":[0,4]}}`, make([]byte, 4))},
		{"offsets_wrong_len", makeRaw(`{"a":{"dtype":"F32","shape":[1],"data_offsets":[0]}}`, make([]byte, 4))},
		{"offsets_reversed", makeRaw(`{"a":{"dtype":"F32","shape":[1],"data_offsets":[4,0]}}`, make([]byte, 4))},
		{"offsets_past_eof", makeRaw(`{"a":{"dtype":"F32","shape":[1],"data_offsets":[0,8]}}`, make([]byte, 4))},
		{"size_mismatch", makeRaw(`{"a":{"dtype":"F32","shape":[2],"data_offsets":[0,4]}}`, make([]byte, 4))},
		{"negative_shape", makeRaw(`{"a":{"dtype":"F32","shape":[-1],"data_offsets":[0,4]}}`, make([]byte, 4))},
		{"shape_overflow", makeRaw(`{"a":{"dtype":"F32","shape":[1073741824,1073741824,1073741824],"data_offsets":[0,4]}}`, make([]byte, 4))},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			p := filepath.Join(dir, tc.name+".safetensors")
			if err := os.WriteFile(p, tc.raw, 0o644); err != nil {
				t.Fatal(err)
			}
			if _, err := OpenFile(p); err == nil {
				t.Fatalf("OpenFile(%s) succeeded, want error", tc.name)
			}
		})
	}

	// Unsupported dtype at Read time (valid safetensors I64 tensor).
	i64Path := filepath.Join(dir, "i64.safetensors")
	writeTestSafetensors(t, i64Path, []testTensorSpec{
		{name: "idx", dtype: "I64", shape: []int{1}, raw: make([]byte, 8)},
	})
	st, err := OpenFile(i64Path)
	if err != nil {
		t.Fatalf("OpenFile(i64): %v", err)
	}
	defer st.Close()
	if _, err := st.Read("idx"); err == nil {
		t.Fatalf("Read(I64) succeeded, want unsupported dtype error")
	}

	// Sharded path traversal rejection.
	badDir := filepath.Join(dir, "bad-shard")
	if err := os.MkdirAll(badDir, 0o755); err != nil {
		t.Fatal(err)
	}
	badIdx := `{"weight_map":{"w":"../escape.safetensors"}}`
	if err := os.WriteFile(filepath.Join(badDir, indexFileName), []byte(badIdx), 0o644); err != nil {
		t.Fatal(err)
	}
	if _, err := OpenDir(badDir); err == nil {
		t.Fatalf("OpenDir with ../ shard succeeded, want error")
	}
}

func TestViewDecodeAndClose(t *testing.T) {
	t.Parallel()
	dir := t.TempDir()
	path := filepath.Join(dir, "views.safetensors")

	writeTestSafetensors(t, path, []testTensorSpec{
		{name: "f32", dtype: "F32", shape: []int{2, 3}, raw: f32Bytes(1, 2, 3, -4, 5.5, 6)},
		{name: "bf16", dtype: "BF16", shape: []int{2, 2}, raw: u16Bytes(0x3f80, 0x4000, 0xc040, 0x3fc0)}, // 1, 2, -3, 1.5
		{name: "f16", dtype: "F16", shape: []int{2, 2}, raw: u16Bytes(0x3c00, 0x4000, 0xc200, 0x3e00)},   // 1, 2, -3, 1.5
		{name: "i64", dtype: "I64", shape: []int{1}, raw: make([]byte, 8)},
	})

	st, err := OpenFile(path)
	if err != nil {
		t.Fatalf("OpenFile: %v", err)
	}

	if runtime.GOOS == "darwin" || runtime.GOOS == "linux" {
		if len(st.files) != 1 || !st.files[0].mapped {
			t.Fatalf("expected file to be memory-mapped on %s", runtime.GOOS)
		}
	}

	// Verify view bounds (cap == len so it cannot extend past its byte range or mapping).
	vf32, err := st.View("f32")
	if err != nil {
		t.Fatalf("View(f32): %v", err)
	}
	if len(vf32.Raw) != 24 || cap(vf32.Raw) != 24 {
		t.Fatalf("f32 Raw len=%d cap=%d, want 24/24", len(vf32.Raw), cap(vf32.Raw))
	}

	row := make([]float64, 3)
	if err := vf32.DecodeFloat64(row, 3); err != nil {
		t.Fatalf("DecodeFloat64(f32 row 1): %v", err)
	}
	if !slices.Equal(row, []float64{-4, 5.5, 6}) {
		t.Fatalf("f32 row 1 = %v, want [-4 5.5 6]", row)
	}
	// Out-of-bounds and negative offsets must fail.
	if err := vf32.DecodeFloat64(row, 4); err == nil {
		t.Fatalf("DecodeFloat64 past end succeeded, want error")
	}
	if err := vf32.DecodeFloat64(row, -1); err == nil {
		t.Fatalf("DecodeFloat64 negative offset succeeded, want error")
	}

	vbf16, err := st.View("bf16")
	if err != nil {
		t.Fatalf("View(bf16): %v", err)
	}
	row2 := make([]float64, 2)
	if err := vbf16.DecodeFloat64(row2, 2); err != nil {
		t.Fatalf("DecodeFloat64(bf16 row 1): %v", err)
	}
	if !slices.Equal(row2, []float64{-3, 1.5}) {
		t.Fatalf("bf16 row 1 = %v, want [-3 1.5]", row2)
	}

	vf16, err := st.View("f16")
	if err != nil {
		t.Fatalf("View(f16): %v", err)
	}
	if err := vf16.DecodeFloat64(row2, 2); err != nil {
		t.Fatalf("DecodeFloat64(f16 row 1): %v", err)
	}
	if !slices.Equal(row2, []float64{-3, 1.5}) {
		t.Fatalf("f16 row 1 = %v, want [-3 1.5]", row2)
	}

	vi64, err := st.View("i64")
	if err != nil {
		t.Fatalf("View(i64): %v", err)
	}
	if err := vi64.DecodeFloat64(make([]float64, 1), 0); err == nil {
		t.Fatalf("DecodeFloat64(i64) succeeded, want unsupported dtype error")
	}

	// Close is idempotent and prevents further View/Read calls.
	if err := st.Close(); err != nil {
		t.Fatalf("Close(): %v", err)
	}
	if err := st.Close(); err != nil {
		t.Fatalf("second Close(): %v", err)
	}
	if _, err := st.View("f32"); err == nil {
		t.Fatalf("View after Close succeeded, want error")
	}
	if _, err := st.Read("f32"); err == nil {
		t.Fatalf("Read after Close succeeded, want error")
	}
}

func TestViewSliceRows(t *testing.T) {
	t.Parallel()
	dir := t.TempDir()
	path := filepath.Join(dir, "slice.safetensors")

	writeTestSafetensors(t, path, []testTensorSpec{
		{name: "w", dtype: "F32", shape: []int{4, 2}, raw: f32Bytes(1, 2, 3, 4, 5, 6, 7, 8)},
		{name: "s", dtype: "F32", shape: []int{}, raw: f32Bytes(9)},
	})

	st, err := OpenFile(path)
	if err != nil {
		t.Fatalf("OpenFile: %v", err)
	}
	defer st.Close()

	v, err := st.View("w")
	if err != nil {
		t.Fatalf("View(w): %v", err)
	}

	sub, err := v.SliceRows(1, 3)
	if err != nil {
		t.Fatalf("SliceRows(1, 3): %v", err)
	}
	if !slices.Equal(sub.Shape, []int{2, 2}) {
		t.Fatalf("sub.Shape = %v, want [2 2]", sub.Shape)
	}
	// Must share backing memory with the parent view (zero-copy) and cap == len.
	if len(sub.Raw) != 16 || cap(sub.Raw) != 16 {
		t.Fatalf("sub.Raw len=%d cap=%d, want 16/16", len(sub.Raw), cap(sub.Raw))
	}
	if &sub.Raw[0] != &v.Raw[8] {
		t.Fatalf("SliceRows copied backing bytes: &sub.Raw[0]=%p != &v.Raw[8]=%p", &sub.Raw[0], &v.Raw[8])
	}
	got, err := sub.Float64()
	if err != nil {
		t.Fatalf("sub.Float64(): %v", err)
	}
	if !slices.Equal(got, []float64{3, 4, 5, 6}) {
		t.Fatalf("sub data = %v, want [3 4 5 6]", got)
	}

	// Out-of-bounds and scalar slicing must fail.
	for _, tc := range [][2]int{{-1, 1}, {3, 2}, {0, 5}} {
		if _, err := v.SliceRows(tc[0], tc[1]); err == nil {
			t.Errorf("SliceRows(%d, %d) succeeded, want error", tc[0], tc[1])
		}
	}
	vs, err := st.View("s")
	if err != nil {
		t.Fatalf("View(s): %v", err)
	}
	if _, err := vs.SliceRows(0, 1); err == nil {
		t.Errorf("SliceRows on scalar succeeded, want error")
	}
}
