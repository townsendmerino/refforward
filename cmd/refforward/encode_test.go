package main

import (
	"bytes"
	"compress/gzip"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"io"
	"math"
	"os"
	"path/filepath"
	"reflect"
	"slices"
	"strings"
	"testing"

	"github.com/townsendmerino/refforward/config"
	"github.com/townsendmerino/refforward/forward"
)

func TestEncodeRequiresFlags(t *testing.T) {
	t.Parallel()
	var stderr bytes.Buffer
	err := runEncode([]string{"-ckpt", "x"}, &stderr)
	if err == nil || !strings.Contains(err.Error(), "required") {
		t.Fatalf("runEncode without -inputs/-out: err = %v, want a required-flags error", err)
	}
}

func TestEncodeRejectsEmptyInputs(t *testing.T) {
	t.Parallel()
	dir := t.TempDir()
	in := filepath.Join(dir, "in.json")
	if err := os.WriteFile(in, []byte(`{"model":"m","cases":[]}`), 0o644); err != nil {
		t.Fatal(err)
	}
	var stderr bytes.Buffer
	err := runEncode([]string{"-ckpt", dir, "-inputs", in, "-out", filepath.Join(dir, "out.json")}, &stderr)
	if err == nil || !strings.Contains(err.Error(), "no cases") {
		t.Fatalf("runEncode with no cases: err = %v, want a no-cases error", err)
	}
}

func TestParseEmitSpec(t *testing.T) {
	t.Parallel()

	t.Run("valid", func(t *testing.T) {
		cases := []struct {
			in   string
			want []emitSpec
		}{
			{
				defaultEncodeEmit,
				[]emitSpec{
					{Name: "L", Quantity: qtyLen},
					{Name: "hidden", Quantity: qtyHidden},
					{Name: "embedding", Quantity: qtyPooled},
				},
			},
			{
				" embedding = cls_raw , embedding_l2 = cls_norm ",
				[]emitSpec{
					{Name: "embedding", Quantity: qtyCLSRaw},
					{Name: "embedding_l2", Quantity: qtyCLSNorm},
				},
			},
			{
				"score=score",
				[]emitSpec{{Name: "score", Quantity: qtyScore}},
			},
			{
				"terms=splade_terms,weights=splade_weights",
				[]emitSpec{
					{Name: "terms", Quantity: qtySPLADETerms},
					{Name: "weights", Quantity: qtySPLADEWeights},
				},
			},
			{
				"a=pooled_raw,b=pooled_l2,c=pooled_norm,d=cls_l2,e=mean_raw,f=mean_l2,g=mean_norm,h=cls_raw",
				[]emitSpec{
					{Name: "a", Quantity: qtyPooledRaw},
					{Name: "b", Quantity: qtyPooledL2},
					{Name: "c", Quantity: qtyPooledNorm},
					{Name: "d", Quantity: qtyCLSL2},
					{Name: "e", Quantity: qtyMeanRaw},
					{Name: "f", Quantity: qtyMeanL2},
					{Name: "g", Quantity: qtyMeanNorm},
					{Name: "h", Quantity: qtyCLSRaw},
				},
			},
		}
		for _, tc := range cases {
			got, err := parseEmitSpec(tc.in)
			if err != nil {
				t.Errorf("parseEmitSpec(%q): unexpected error: %v", tc.in, err)
				continue
			}
			if !slices.Equal(got, tc.want) {
				t.Errorf("parseEmitSpec(%q) = %+v, want %+v", tc.in, got, tc.want)
			}
		}
	})

	t.Run("invalid", func(t *testing.T) {
		bad := []struct {
			in      string
			wantSub string
		}{
			{"", "at least one"},
			{"   ", "at least one"},
			{"L=len,", "empty entry"},
			{"L=len,,hidden=hidden", "empty entry"},
			{"L", "expected name=quantity"},
			{"=len", "empty field name"},
			{"L=", "empty quantity"},
			{"L=bogus", "unknown -emit quantity"},
			{"emb=cls_raw,emb=cls_l2", "duplicate field name"},
		}
		for _, tc := range bad {
			_, err := parseEmitSpec(tc.in)
			if err == nil || !strings.Contains(err.Error(), tc.wantSub) {
				t.Errorf("parseEmitSpec(%q): err = %v, want substring %q", tc.in, err, tc.wantSub)
			}
		}
	})
}

// TestEncodeNoMetaByteIdenticalToV040 pins the v0.4.0 legacy no-meta MiniLM
// format against an independent v0.4.0 EncodeGolden serialization on a committed
// synthetic BERT checkpoint.
func TestEncodeNoMetaByteIdenticalToV040(t *testing.T) {
	t.Parallel()
	ckpt := t.TempDir()
	buildSynthEncodeCheckpoint(t, ckpt, synthCkptOpts{
		pooling:   "mean",
		normalize: true,
	})

	var in EncodeInputs
	in.Model = "synth/all-MiniLM-L6-v2"
	in.Cases = []struct {
		Text     string `json:"text"`
		InputIDs []int  `json:"input_ids"`
	}{
		{Text: "hello <world> & friends", InputIDs: []int{1, 2, 3, 4}},
		{Text: "", InputIDs: []int{1, 2}},
	}
	inRaw, err := json.Marshal(in)
	if err != nil {
		t.Fatal(err)
	}

	// Build the exact v0.4.0 reference bytes using forward.LoadEncoder directly.
	enc, err := forward.LoadEncoder(ckpt)
	if err != nil {
		t.Fatal(err)
	}
	defer enc.Close()
	cfg := enc.Config()

	for _, noteVal := range []string{"", "pinned-v0.4.0-note"} {
		wantNote := noteVal
		if wantNote == "" {
			wantNote = fmt.Sprintf("refforward float64 encoder (%s)", cfg.ModelType)
		}
		want := EncodeGolden{
			Model:        in.Model,
			Note:         wantNote,
			Hidden:       cfg.HiddenSize,
			Layers:       cfg.NumHiddenLayers,
			Heads:        cfg.NumAttentionHeads,
			Intermediate: cfg.IntermediateSize,
			MaxPos:       cfg.MaxPositionEmbeddings,
			TypeVocab:    cfg.TypeVocabSize,
			LNEps:        cfg.LayerNormEps,
		}
		for _, c := range in.Cases {
			h, err := enc.HiddenStates(c.InputIDs)
			if err != nil {
				t.Fatal(err)
			}
			emb, err := enc.Embed(c.InputIDs)
			if err != nil {
				t.Fatal(err)
			}
			want.Cases = append(want.Cases, EncodeCase{
				Text: c.Text, InputIDs: c.InputIDs, L: len(h), Hidden: flattenHidden(h, cfg.HiddenSize), Embedding: emb,
			})
		}
		var wantBuf bytes.Buffer
		if err := json.NewEncoder(&wantBuf).Encode(want); err != nil {
			t.Fatal(err)
		}

		dir := t.TempDir()
		inPath := filepath.Join(dir, "inputs.json")
		outPath := filepath.Join(dir, "golden.json")
		if err := os.WriteFile(inPath, inRaw, 0o644); err != nil {
			t.Fatal(err)
		}
		args := []string{"-ckpt", ckpt, "-inputs", inPath, "-out", outPath}
		if noteVal != "" {
			args = append(args, "-note", noteVal)
		}
		var stderr bytes.Buffer
		if err := runEncode(args, &stderr); err != nil {
			t.Fatalf("runEncode(note=%q): %v\n%s", noteVal, err, stderr.String())
		}
		gotBytes, err := os.ReadFile(outPath)
		if err != nil {
			t.Fatal(err)
		}
		if !bytes.Equal(gotBytes, wantBuf.Bytes()) {
			t.Fatalf("no-meta output (note=%q) is not byte-identical to v0.4.0:\ngot:  %s\nwant: %s",
				noteVal, string(gotBytes), wantBuf.String())
		}
	}
}

// TestEncodeKeyOrderAndPassthrough verifies that `meta` keys keep input order
// followed by `cases`, per-case keys keep input order followed by `-emit` order,
// and passthrough values survive untouched.
func TestEncodeKeyOrderAndPassthrough(t *testing.T) {
	t.Parallel()
	ckpt := t.TempDir()
	buildSynthEncodeCheckpoint(t, ckpt, synthCkptOpts{
		pooling:   "cls",
		normalize: false,
	})

	inJSON := `{
		"meta": {
			"z_tag": "keep-first",
			"model_id": "synth/ordered",
			"embedding_dim": 4,
			"n_cases": 2,
			"a_flag": true,
			"nested": {"k2": 2, "k1": 1}
		},
		"ids_field": "token_ids",
		"cases": [
			{
				"zebra": "row-0",
				"is_query": true,
				"token_ids": [1, 3, 5],
				"alpha": 42
			},
			{
				"zebra": "row-1",
				"is_query": false,
				"token_ids": [2, 4],
				"alpha": null
			}
		]
	}`

	dir := t.TempDir()
	inPath := filepath.Join(dir, "in.json")
	outPath := filepath.Join(dir, "out.json")
	if err := os.WriteFile(inPath, []byte(inJSON), 0o644); err != nil {
		t.Fatal(err)
	}

	var stderr bytes.Buffer
	err := runEncode([]string{
		"-ckpt", ckpt,
		"-inputs", inPath,
		"-out", outPath,
		"-emit", "z_len=len,a_cls=cls_raw,m_norm=cls_norm,b_l2=cls_l2",
	}, &stderr)
	if err != nil {
		t.Fatalf("runEncode: %v\n%s", err, stderr.String())
	}

	outRaw, err := os.ReadFile(outPath)
	if err != nil {
		t.Fatal(err)
	}
	var top orderedObject
	if err := json.Unmarshal(outRaw, &top); err != nil {
		t.Fatalf("parse output: %v", err)
	}
	wantTopKeys := []string{"z_tag", "model_id", "embedding_dim", "n_cases", "a_flag", "nested", "cases"}
	if got := top.keys(); !slices.Equal(got, wantTopKeys) {
		t.Fatalf("top-level key order = %v, want %v", got, wantTopKeys)
	}
	// Verify nested passthrough object also preserved key order.
	nestedRaw, _ := top.get("nested")
	var nested orderedObject
	if err := json.Unmarshal(nestedRaw, &nested); err != nil {
		t.Fatal(err)
	}
	if got := nested.keys(); !slices.Equal(got, []string{"k2", "k1"}) {
		t.Fatalf("nested key order = %v, want [k2 k1]", got)
	}

	casesRaw, _ := top.get("cases")
	var cases []orderedObject
	if err := json.Unmarshal(casesRaw, &cases); err != nil {
		t.Fatal(err)
	}
	if len(cases) != 2 {
		t.Fatalf("len(cases) = %d, want 2", len(cases))
	}
	wantCaseKeys := []string{"zebra", "is_query", "token_ids", "alpha", "z_len", "a_cls", "m_norm", "b_l2"}
	for i, c := range cases {
		if got := c.keys(); !slices.Equal(got, wantCaseKeys) {
			t.Fatalf("case[%d] key order = %v, want %v", i, got, wantCaseKeys)
		}
	}
	// Spot-check passthrough values.
	var z0 string
	if raw, _ := cases[0].get("zebra"); json.Unmarshal(raw, &z0) != nil || z0 != "row-0" {
		t.Fatalf("case[0].zebra = %q, want %q", z0, "row-0")
	}
	if raw, _ := cases[1].get("alpha"); string(bytes.TrimSpace(raw)) != "null" {
		t.Fatalf("case[1].alpha = %s, want null", string(raw))
	}
}

// TestEncodeAllQuantitiesSynthetic verifies every -emit quantity (len, hidden,
// pooled*, cls*, mean*, score, splade_*) and .gz output on synthetic checkpoints.
func TestEncodeAllQuantitiesSynthetic(t *testing.T) {
	t.Parallel()
	ckpt := t.TempDir()
	buildSynthEncodeCheckpoint(t, ckpt, synthCkptOpts{
		pooling:        "mean",
		normalize:      false,
		withClassifier: true,
		withMLM:        true,
	})

	enc, err := forward.LoadEncoder(ckpt)
	if err != nil {
		t.Fatal(err)
	}
	defer enc.Close()

	ids := []int{1, 4, 7}
	tt := []int{0, 0, 1}

	// 1. All hidden/pooling/score quantities with token_type_ids, written gzipped.
	dir := t.TempDir()
	inPath := filepath.Join(dir, "in.json")
	outPath := filepath.Join(dir, "out.json.gz")
	inJSON := `{"meta":{"model":"synth","hidden":4,"layers":1,"labels":1,"vocab":12},"cases":[{"input_ids":[1,4,7],"token_type_ids":[0,0,1]}]}`
	if err := os.WriteFile(inPath, []byte(inJSON), 0o644); err != nil {
		t.Fatal(err)
	}
	emitAll := strings.Join([]string{
		"L=len",
		"h=hidden",
		"p=pooled",
		"p_raw=pooled_raw",
		"p_l2=pooled_l2",
		"p_norm=pooled_norm",
		"c_raw=cls_raw",
		"c_l2=cls_l2",
		"c_norm=cls_norm",
		"m_raw=mean_raw",
		"m_l2=mean_l2",
		"m_norm=mean_norm",
		"sc=score",
	}, ",")
	var stderr bytes.Buffer
	if err := runEncode([]string{"-ckpt", ckpt, "-inputs", inPath, "-out", outPath, "-emit", emitAll}, &stderr); err != nil {
		t.Fatalf("runEncode(all): %v\n%s", err, stderr.String())
	}

	raw := readGzip(t, outPath)
	var out struct {
		Cases []struct {
			L     int       `json:"L"`
			H     []float64 `json:"h"`
			P     []float64 `json:"p"`
			PRaw  []float64 `json:"p_raw"`
			PL2   []float64 `json:"p_l2"`
			PNorm float64   `json:"p_norm"`
			CRaw  []float64 `json:"c_raw"`
			CL2   []float64 `json:"c_l2"`
			CNorm float64   `json:"c_norm"`
			MRaw  []float64 `json:"m_raw"`
			ML2   []float64 `json:"m_l2"`
			MNorm float64   `json:"m_norm"`
			Sc    []float64 `json:"sc"`
		} `json:"cases"`
	}
	if err := json.Unmarshal(raw, &out); err != nil {
		t.Fatal(err)
	}
	got := out.Cases[0]

	wantH, err := enc.HiddenStatesWithTokenTypes(ids, tt)
	if err != nil {
		t.Fatal(err)
	}
	wantFlat := flattenHidden(wantH, 4)
	wantMeanRaw, _ := forward.PoolHiddenStates(wantH, config.PoolMean, false)
	wantMeanL2, _ := forward.PoolHiddenStates(wantH, config.PoolMean, true)
	wantCLSRaw, _ := forward.PoolHiddenStates(wantH, config.PoolCLS, false)
	wantCLSL2, _ := forward.PoolHiddenStates(wantH, config.PoolCLS, true)
	wantScore, err := enc.Classify(ids, tt)
	if err != nil {
		t.Fatal(err)
	}

	if got.L != len(ids) {
		t.Errorf("L = %d, want %d", got.L, len(ids))
	}
	if !slices.Equal(got.H, wantFlat) {
		t.Errorf("hidden mismatch")
	}
	// Checkpoint has pooling=mean, normalize=false, so pooled == pooled_raw == mean_raw.
	if !slices.Equal(got.P, wantMeanRaw) || !slices.Equal(got.PRaw, wantMeanRaw) || !slices.Equal(got.MRaw, wantMeanRaw) {
		t.Errorf("pooled/pooled_raw/mean_raw mismatch")
	}
	if !slices.Equal(got.PL2, wantMeanL2) || !slices.Equal(got.ML2, wantMeanL2) {
		t.Errorf("pooled_l2/mean_l2 mismatch")
	}
	if got.PNorm != l2Norm(wantMeanRaw) || got.MNorm != l2Norm(wantMeanRaw) {
		t.Errorf("pooled_norm/mean_norm mismatch: got %g/%g want %g", got.PNorm, got.MNorm, l2Norm(wantMeanRaw))
	}
	if !slices.Equal(got.CRaw, wantCLSRaw) || !slices.Equal(got.CL2, wantCLSL2) {
		t.Errorf("cls_raw/cls_l2 mismatch")
	}
	if got.CNorm != l2Norm(wantCLSRaw) {
		t.Errorf("cls_norm = %g, want %g", got.CNorm, l2Norm(wantCLSRaw))
	}
	if !slices.Equal(got.Sc, wantScore) {
		t.Errorf("score = %v, want %v", got.Sc, wantScore)
	}

	// 2. SPLADE terms + weights.
	inPathS := filepath.Join(dir, "in_splade.json")
	outPathS := filepath.Join(dir, "out_splade.json")
	if err := os.WriteFile(inPathS, []byte(`{"meta":{"model":"synth","vocab":12},"cases":[{"text":"t","input_ids":[1,4,7]}]}`), 0o644); err != nil {
		t.Fatal(err)
	}
	stderr.Reset()
	if err := runEncode([]string{"-ckpt", ckpt, "-inputs", inPathS, "-out", outPathS, "-emit", "terms=splade_terms,weights=splade_weights"}, &stderr); err != nil {
		t.Fatalf("runEncode(splade): %v\n%s", err, stderr.String())
	}
	rawS, err := os.ReadFile(outPathS)
	if err != nil {
		t.Fatal(err)
	}
	var outS struct {
		Cases []struct {
			Terms   []int     `json:"terms"`
			Weights []float64 `json:"weights"`
		} `json:"cases"`
	}
	if err := json.Unmarshal(rawS, &outS); err != nil {
		t.Fatal(err)
	}
	wantTerms, wantWeights, err := enc.SPLADE(ids)
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(outS.Cases[0].Terms, wantTerms) || !slices.Equal(outS.Cases[0].Weights, wantWeights) {
		t.Fatalf("SPLADE mismatch: got (%v, %v), want (%v, %v)", outS.Cases[0].Terms, outS.Cases[0].Weights, wantTerms, wantWeights)
	}
}

func TestEncodeMetaValidation(t *testing.T) {
	t.Parallel()
	ckpt := t.TempDir()
	buildSynthEncodeCheckpoint(t, ckpt, synthCkptOpts{
		pooling:   "cls",
		normalize: true,
	})

	// All matching meta fields pass.
	goodMeta := `{
		"model": "synth",
		"hidden": 4,
		"embedding_dim": 4,
		"layers": 1,
		"heads": 2,
		"intermediate": 6,
		"max_pos": 16,
		"type_vocab": 2,
		"ln_eps": 1e-12,
		"pad_token_id": 0,
		"pos_offset": 0,
		"model_type": "bert",
		"labels": 1,
		"vocab": 12,
		"vocab_size": 10,
		"n_cases": 1,
		"pooling": "cls",
		"act": "gelu",
		"pos": "absolute"
	}`
	runWithMeta := func(metaJSON string) error {
		dir := t.TempDir()
		inPath := filepath.Join(dir, "in.json")
		outPath := filepath.Join(dir, "out.json")
		payload := fmt.Sprintf(`{"meta":%s,"cases":[{"input_ids":[1,2]}]}`, metaJSON)
		if err := os.WriteFile(inPath, []byte(payload), 0o644); err != nil {
			t.Fatal(err)
		}
		var stderr bytes.Buffer
		return runEncode([]string{"-ckpt", ckpt, "-inputs", inPath, "-out", outPath, "-emit", "L=len"}, &stderr)
	}
	if err := runWithMeta(goodMeta); err != nil {
		t.Fatalf("valid meta failed: %v", err)
	}

	mismatches := []struct {
		name string
		meta string
		sub  string
	}{
		{"hidden", `{"hidden": 8}`, "meta.hidden"},
		{"embedding_dim", `{"embedding_dim": 8}`, "meta.embedding_dim"},
		{"layers", `{"layers": 2}`, "meta.layers"},
		{"heads", `{"heads": 4}`, "meta.heads"},
		{"intermediate", `{"intermediate": 12}`, "meta.intermediate"},
		{"max_pos", `{"max_pos": 512}`, "meta.max_pos"},
		{"type_vocab", `{"type_vocab": 1}`, "meta.type_vocab"},
		{"ln_eps", `{"ln_eps": 1e-5}`, "meta.ln_eps"},
		{"pad_token_id", `{"pad_token_id": 1}`, "meta.pad_token_id"},
		{"pos_offset", `{"pos_offset": 2}`, "meta.pos_offset"},
		{"model_type", `{"model_type": "roberta"}`, "meta.model_type"},
		{"labels", `{"labels": 2}`, "meta.labels"},
		{"vocab", `{"vocab": 30522}`, "meta.vocab"},
		{"vocab_size_too_big", `{"vocab_size": 13}`, "meta.vocab_size"},
		{"n_cases", `{"n_cases": 2}`, "meta.n_cases"},
		{"pooling", `{"pooling": "mean"}`, "meta.pooling"},
		{"act", `{"act": "swiglu"}`, "meta.act"},
		{"pos", `{"pos": "rope"}`, "meta.pos"},
		{"rotary_base", `{"rotary_base": 1000}`, "meta.rotary_base"},
		{"rope_theta", `{"rope_theta": 10000}`, "meta.rope_theta"},
		{"num_experts", `{"num_experts": 8}`, "meta.num_experts"},
		{"moe_top_k", `{"moe_top_k": 2}`, "meta.moe_top_k"},
		{"moe_every_n_layers", `{"moe_every_n_layers": 2}`, "meta.moe_every_n_layers"},
	}
	for _, tc := range mismatches {
		err := runWithMeta(tc.meta)
		if err == nil || !strings.Contains(err.Error(), tc.sub) {
			t.Errorf("%s: err = %v, want substring %q", tc.name, err, tc.sub)
		}
	}
}

func TestEncodeInputErrors(t *testing.T) {
	t.Parallel()
	ckpt := t.TempDir()
	buildSynthEncodeCheckpoint(t, ckpt, synthCkptOpts{
		pooling: "", // bare LM: no pooling head
		withMLM: true,
	})

	cases := []struct {
		name    string
		inJSON  string
		emit    string
		wantSub string
	}{
		{
			"emitted_collides_with_input",
			`{"meta":{},"cases":[{"input_ids":[1,2],"L":2}]}`,
			"L=len",
			"collides with input field",
		},
		{
			"cases_in_meta",
			`{"meta":{"cases":[]},"cases":[{"input_ids":[1,2]}]}`,
			"L=len",
			"reserved key",
		},
		{
			"meta_null",
			`{"meta":null,"cases":[{"input_ids":[1,2]}]}`,
			"L=len",
			"got null",
		},
		{
			"unknown_top_key",
			`{"meta":{},"id_field":"token_ids","cases":[{"input_ids":[1,2]}]}`,
			"L=len",
			"unknown top-level key",
		},
		{
			"model_and_meta",
			`{"model":"m","meta":{},"cases":[{"input_ids":[1,2]}]}`,
			"L=len",
			"not allowed when",
		},
		{
			"missing_ids_field",
			`{"meta":{},"ids_field":"token_ids","cases":[{"input_ids":[1,2]}]}`,
			"L=len",
			`missing "token_ids"`,
		},
		{
			"empty_ids",
			`{"meta":{},"cases":[{"input_ids":[]}]}`,
			"L=len",
			"is empty",
		},
		{
			"token_type_ids_len_mismatch",
			`{"meta":{},"cases":[{"input_ids":[1,2],"token_type_ids":[0]}]}`,
			"hidden=hidden",
			"token_type_ids length",
		},
		{
			"token_type_ids_with_splade",
			`{"meta":{},"cases":[{"input_ids":[1,2],"token_type_ids":[0,1]}]}`,
			"terms=splade_terms",
			"not supported with SPLADE",
		},
		{
			"pooled_without_pooling_head",
			`{"meta":{},"cases":[{"input_ids":[1,2]}]}`,
			"embedding=pooled",
			"requires checkpoint mean or cls pooling",
		},
		{
			"duplicate_key_in_case",
			`{"meta":{},"cases":[{"input_ids":[1,2],"input_ids":[3,4]}]}`,
			"L=len",
			"duplicate JSON key",
		},
	}
	for _, tc := range cases {
		dir := t.TempDir()
		inPath := filepath.Join(dir, "in.json")
		outPath := filepath.Join(dir, "out.json")
		if err := os.WriteFile(inPath, []byte(tc.inJSON), 0o644); err != nil {
			t.Fatal(err)
		}
		var stderr bytes.Buffer
		err := runEncode([]string{"-ckpt", ckpt, "-inputs", inPath, "-out", outPath, "-emit", tc.emit}, &stderr)
		if err == nil || !strings.Contains(err.Error(), tc.wantSub) {
			t.Errorf("%s: err = %v, want substring %q", tc.name, err, tc.wantSub)
		}
	}
}

// --- Synthetic checkpoint builder for committed CLI tests ---

type synthCkptOpts struct {
	pooling        string // "", "mean", "cls"
	normalize      bool
	withClassifier bool
	withMLM        bool
}

func buildSynthEncodeCheckpoint(t *testing.T, dir string, opts synthCkptOpts) {
	t.Helper()
	const (
		vocab = 12
		hid   = 4
		heads = 2
		inter = 6
		maxP  = 16
	)
	cfgJSON := fmt.Sprintf(`{
		"model_type": "bert",
		"vocab_size": %d,
		"hidden_size": %d,
		"num_hidden_layers": 1,
		"num_attention_heads": %d,
		"intermediate_size": %d,
		"max_position_embeddings": %d,
		"type_vocab_size": 2,
		"layer_norm_eps": 1e-12,
		"hidden_act": "gelu",
		"pad_token_id": 0,
		"position_embedding_type": "absolute",
		"id2label": {"0": "LABEL_0"}
	}`, vocab, hid, heads, inter, maxP)
	if err := os.WriteFile(filepath.Join(dir, "config.json"), []byte(cfgJSON), 0o644); err != nil {
		t.Fatal(err)
	}
	if opts.pooling == "mean" || opts.pooling == "cls" {
		mods := []map[string]any{
			{"idx": 0, "name": "0", "path": "", "type": "sentence_transformers.models.Transformer"},
			{"idx": 1, "name": "1", "path": "1_Pooling", "type": "sentence_transformers.models.Pooling"},
		}
		if opts.normalize {
			mods = append(mods, map[string]any{"idx": 2, "name": "2", "path": "2_Normalize", "type": "sentence_transformers.models.Normalize"})
		}
		mb, _ := json.Marshal(mods)
		if err := os.WriteFile(filepath.Join(dir, "modules.json"), mb, 0o644); err != nil {
			t.Fatal(err)
		}
		if err := os.MkdirAll(filepath.Join(dir, "1_Pooling"), 0o755); err != nil {
			t.Fatal(err)
		}
		pc := fmt.Sprintf(`{
			"word_embedding_dimension": %d,
			"pooling_mode_cls_token": %v,
			"pooling_mode_mean_tokens": %v,
			"pooling_mode_max_tokens": false,
			"pooling_mode_mean_sqrt_len_tokens": false
		}`, hid, opts.pooling == "cls", opts.pooling == "mean")
		if err := os.WriteFile(filepath.Join(dir, "1_Pooling", "config.json"), []byte(pc), 0o644); err != nil {
			t.Fatal(err)
		}
	}

	fill := func(n, seed int, scale float32) []float32 {
		v := make([]float32, n)
		for i := range n {
			v[i] = float32((((i+1)*seed+3)%13)-6) * scale
		}
		return v
	}
	lnW := func(n int) []float32 {
		v := make([]float32, n)
		for i := range n {
			v[i] = 1.0 + float32(i)*0.1
		}
		return v
	}
	lnB := func(n int) []float32 {
		v := make([]float32, n)
		for i := range n {
			v[i] = float32(i-1) * 0.05
		}
		return v
	}

	type tensorSpec struct {
		name  string
		shape []int
		vals  []float32
	}
	lpfx := "encoder.layer.0."
	specs := []tensorSpec{
		{"embeddings.word_embeddings.weight", []int{vocab, hid}, fill(vocab*hid, 3, 0.25)},
		{"embeddings.position_embeddings.weight", []int{maxP, hid}, fill(maxP*hid, 5, 0.07)},
		{"embeddings.token_type_embeddings.weight", []int{2, hid}, fill(2*hid, 11, 0.15)},
		{"embeddings.LayerNorm.weight", []int{hid}, lnW(hid)},
		{"embeddings.LayerNorm.bias", []int{hid}, lnB(hid)},

		{lpfx + "attention.self.query.weight", []int{hid, hid}, fill(hid*hid, 7, 0.2)},
		{lpfx + "attention.self.query.bias", []int{hid}, fill(hid, 13, 0.1)},
		{lpfx + "attention.self.key.weight", []int{hid, hid}, fill(hid*hid, 17, 0.2)},
		{lpfx + "attention.self.key.bias", []int{hid}, fill(hid, 19, 0.1)},
		{lpfx + "attention.self.value.weight", []int{hid, hid}, fill(hid*hid, 23, 0.2)},
		{lpfx + "attention.self.value.bias", []int{hid}, fill(hid, 29, 0.1)},
		{lpfx + "attention.output.dense.weight", []int{hid, hid}, fill(hid*hid, 31, 0.2)},
		{lpfx + "attention.output.dense.bias", []int{hid}, fill(hid, 37, 0.1)},
		{lpfx + "attention.output.LayerNorm.weight", []int{hid}, lnW(hid)},
		{lpfx + "attention.output.LayerNorm.bias", []int{hid}, lnB(hid)},

		{lpfx + "intermediate.dense.weight", []int{inter, hid}, fill(inter*hid, 41, 0.25)},
		{lpfx + "intermediate.dense.bias", []int{inter}, fill(inter, 43, 0.1)},
		{lpfx + "output.dense.weight", []int{hid, inter}, fill(hid*inter, 47, 0.2)},
		{lpfx + "output.dense.bias", []int{hid}, fill(hid, 53, 0.1)},
		{lpfx + "output.LayerNorm.weight", []int{hid}, lnW(hid)},
		{lpfx + "output.LayerNorm.bias", []int{hid}, lnB(hid)},
	}
	if opts.withClassifier {
		specs = append(specs,
			tensorSpec{"pooler.dense.weight", []int{hid, hid}, fill(hid*hid, 59, 0.2)},
			tensorSpec{"pooler.dense.bias", []int{hid}, fill(hid, 61, 0.1)},
			tensorSpec{"classifier.weight", []int{1, hid}, fill(hid, 67, 0.3)},
			tensorSpec{"classifier.bias", []int{1}, []float32{0.25}},
		)
	}
	if opts.withMLM {
		specs = append(specs,
			tensorSpec{"cls.predictions.transform.dense.weight", []int{hid, hid}, fill(hid*hid, 71, 0.2)},
			tensorSpec{"cls.predictions.transform.dense.bias", []int{hid}, fill(hid, 73, 0.1)},
			tensorSpec{"cls.predictions.transform.LayerNorm.weight", []int{hid}, lnW(hid)},
			tensorSpec{"cls.predictions.transform.LayerNorm.bias", []int{hid}, lnB(hid)},
			tensorSpec{"cls.predictions.bias", []int{vocab}, fill(vocab, 79, 0.3)},
		)
	}

	hdr := make(map[string]any, len(specs))
	var payload []byte
	for _, sp := range specs {
		start := len(payload)
		for _, f := range sp.vals {
			var b [4]byte
			binary.LittleEndian.PutUint32(b[:], math.Float32bits(f))
			payload = append(payload, b[:]...)
		}
		hdr[sp.name] = map[string]any{
			"dtype":        "F32",
			"shape":        sp.shape,
			"data_offsets": []int{start, len(payload)},
		}
	}
	hdrBytes, err := json.Marshal(hdr)
	if err != nil {
		t.Fatal(err)
	}
	buf := make([]byte, 8+len(hdrBytes)+len(payload))
	binary.LittleEndian.PutUint64(buf[:8], uint64(len(hdrBytes)))
	copy(buf[8:], hdrBytes)
	copy(buf[8+len(hdrBytes):], payload)
	if err := os.WriteFile(filepath.Join(dir, "model.safetensors"), buf, 0o644); err != nil {
		t.Fatal(err)
	}
}

func readGzip(t *testing.T, path string) []byte {
	t.Helper()
	f, err := os.Open(path)
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	gr, err := gzip.NewReader(f)
	if err != nil {
		t.Fatal(err)
	}
	defer gr.Close()
	b, err := io.ReadAll(gr)
	if err != nil {
		t.Fatal(err)
	}
	return b
}

func maxAbs(a, b []float64) float64 {
	var m float64
	for i := range a {
		m = max(m, math.Abs(a[i]-b[i]))
	}
	return m
}

func cosineSim(a, b []float64) float64 {
	var dot, na, nb float64
	for i := range a {
		dot += a[i] * b[i]
		na += a[i] * a[i]
		nb += b[i] * b[i]
	}
	if na == 0 || nb == 0 {
		return 0
	}
	return dot / (math.Sqrt(na) * math.Sqrt(nb))
}

func jsonValuesEqual(t *testing.T, a, b json.RawMessage) bool {
	t.Helper()
	var va, vb any
	if err := json.Unmarshal(a, &va); err != nil {
		t.Fatalf("unmarshal a: %v", err)
	}
	if err := json.Unmarshal(b, &vb); err != nil {
		t.Fatalf("unmarshal b: %v", err)
	}
	return reflect.DeepEqual(va, vb)
}

// TestEncodeEmbeddingGemma2Tiny exercises `refforward encode` on the committed
// embeddinggemma2-tiny checkpoint, verifying that meta.hidden (64) and
// meta.embedding_dim (48) validate against their distinct config fields and
// that pooled and L2-normalized outputs match golden.json within 1e-5.
func TestEncodeEmbeddingGemma2Tiny(t *testing.T) {
	t.Parallel()
	ckpt := filepath.Join("..", "..", "testdata", "embeddinggemma2-tiny")
	raw, err := os.ReadFile(filepath.Join(ckpt, "golden.json"))
	if err != nil {
		t.Fatalf("read golden: %v", err)
	}
	var want struct {
		Cases []struct {
			IDs        []int     `json:"ids"`
			Pooled     []float64 `json:"pooled"`
			Normalized []float64 `json:"normalized"`
		} `json:"cases"`
	}
	if err := json.Unmarshal(raw, &want); err != nil {
		t.Fatalf("parse golden: %v", err)
	}

	inCases := make([]map[string]any, len(want.Cases))
	for i, c := range want.Cases {
		inCases[i] = map[string]any{"ids": c.IDs}
	}
	inObj := map[string]any{
		"meta": map[string]any{
			"model_type":    "embedding_gemma2",
			"hidden":        64,
			"embedding_dim": 48,
			"layers":        6,
		},
		"ids_field": "ids",
		"cases":     inCases,
	}
	inBytes, err := json.Marshal(inObj)
	if err != nil {
		t.Fatal(err)
	}

	dir := t.TempDir()
	inPath := filepath.Join(dir, "inputs.json")
	outPath := filepath.Join(dir, "out.json")
	if err := os.WriteFile(inPath, inBytes, 0o644); err != nil {
		t.Fatal(err)
	}

	var stderr bytes.Buffer
	if err := runEncode([]string{
		"-ckpt", ckpt,
		"-inputs", inPath,
		"-out", outPath,
		"-emit", "hidden=hidden,pooled=mean_raw,normalized=mean_l2",
	}, &stderr); err != nil {
		t.Fatalf("runEncode: %v\n%s", err, stderr.String())
	}

	outRaw, err := os.ReadFile(outPath)
	if err != nil {
		t.Fatal(err)
	}
	var got struct {
		EmbeddingDim int `json:"embedding_dim"`
		Cases        []struct {
			IDs        []int     `json:"ids"`
			Hidden     []float64 `json:"hidden"`
			Pooled     []float64 `json:"pooled"`
			Normalized []float64 `json:"normalized"`
		} `json:"cases"`
	}
	if err := json.Unmarshal(outRaw, &got); err != nil {
		t.Fatalf("parse output: %v", err)
	}
	if got.EmbeddingDim != 48 || len(got.Cases) != len(want.Cases) {
		t.Fatalf("embedding_dim=%d cases=%d, want 48 and %d", got.EmbeddingDim, len(got.Cases), len(want.Cases))
	}
	for i, wc := range want.Cases {
		gc := got.Cases[i]
		if len(gc.Hidden) != len(wc.IDs)*48 {
			t.Fatalf("case %d hidden len = %d, want %d", i, len(gc.Hidden), len(wc.IDs)*48)
		}
		if d := maxAbs(gc.Pooled, wc.Pooled); d > 1e-5 {
			t.Errorf("case %d pooled max_abs_diff = %.3e > 1e-5", i, d)
		}
		if d := maxAbs(gc.Normalized, wc.Normalized); d > 1e-5 {
			t.Errorf("case %d normalized max_abs_diff = %.3e > 1e-5", i, d)
		}
	}
}
