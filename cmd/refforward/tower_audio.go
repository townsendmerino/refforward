package main

import (
	"archive/zip"
	"bytes"
	"compress/gzip"
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"strings"

	"github.com/townsendmerino/refforward/audio"
	"github.com/townsendmerino/refforward/forward"
)

type parsedAudioInputs struct {
	meta               orderedObject
	nNew               int
	hasNNew            bool
	keyOrder           []string
	memberOrder        []string
	passthroughMembers []string
	hasPassthrough     bool
	members            map[string][]byte // binary/json members from a .zip inputs archive
	memberNames        []string          // original order of non-manifest members in the .zip inputs archive
}

type zipMember struct {
	Name string
	Data []byte
}

func readAudioInputs(path string) (parsedAudioInputs, error) {
	if strings.HasSuffix(path, ".zip") {
		return readAudioInputsZip(path)
	}
	raw, err := os.ReadFile(path)
	if err != nil {
		return parsedAudioInputs{}, fmt.Errorf("read inputs: %w", err)
	}
	if strings.HasSuffix(path, ".gz") {
		gz, err := gzip.NewReader(bytes.NewReader(raw))
		if err != nil {
			return parsedAudioInputs{}, fmt.Errorf("gzip reader %s: %w", path, err)
		}
		raw, err = io.ReadAll(gz)
		_ = gz.Close()
		if err != nil {
			return parsedAudioInputs{}, fmt.Errorf("gunzip %s: %w", path, err)
		}
	}
	return parseAudioInputsJSON(raw)
}

func readAudioInputsZip(path string) (parsedAudioInputs, error) {
	zr, err := zip.OpenReader(path)
	if err != nil {
		return parsedAudioInputs{}, fmt.Errorf("open inputs zip: %w", err)
	}
	defer func() { _ = zr.Close() }()

	members := make(map[string][]byte, len(zr.File))
	var names []string
	var manifest []byte
	for _, f := range zr.File {
		rc, err := f.Open()
		if err != nil {
			return parsedAudioInputs{}, fmt.Errorf("open zip member %q: %w", f.Name, err)
		}
		b, err := io.ReadAll(rc)
		_ = rc.Close()
		if err != nil {
			return parsedAudioInputs{}, fmt.Errorf("read zip member %q: %w", f.Name, err)
		}
		if f.Name == "inputs.json" {
			manifest = b
			continue
		}
		if _, dup := members[f.Name]; dup {
			return parsedAudioInputs{}, fmt.Errorf("duplicate zip member %q in inputs archive", f.Name)
		}
		members[f.Name] = b
		names = append(names, f.Name)
	}
	if manifest == nil {
		return parsedAudioInputs{}, fmt.Errorf("inputs zip %s missing required %q", path, "inputs.json")
	}
	in, err := parseAudioInputsJSON(manifest)
	if err != nil {
		return parsedAudioInputs{}, fmt.Errorf("inputs.json: %w", err)
	}
	in.members = members
	in.memberNames = names
	return in, nil
}

func parseAudioInputsJSON(raw []byte) (parsedAudioInputs, error) {
	var top orderedObject
	if err := json.Unmarshal(raw, &top); err != nil {
		return parsedAudioInputs{}, err
	}
	var out parsedAudioInputs
	var hasMeta bool
	for _, f := range top {
		switch f.Key {
		case "meta":
			if bytes.Equal(bytes.TrimSpace(f.Raw), []byte("null")) {
				return parsedAudioInputs{}, fmt.Errorf("meta must be a JSON object, got null")
			}
			var meta orderedObject
			if err := json.Unmarshal(f.Raw, &meta); err != nil {
				return parsedAudioInputs{}, fmt.Errorf("meta: %w", err)
			}
			out.meta = meta
			hasMeta = true
		case "n_new":
			if bytes.Equal(bytes.TrimSpace(f.Raw), []byte("null")) {
				return parsedAudioInputs{}, fmt.Errorf("n_new must be an integer, got null")
			}
			var n int
			if err := json.Unmarshal(f.Raw, &n); err != nil {
				return parsedAudioInputs{}, fmt.Errorf("n_new: %w", err)
			}
			if n < 0 {
				return parsedAudioInputs{}, fmt.Errorf("n_new must be non-negative, got %d", n)
			}
			out.nNew = n
			out.hasNNew = true
		case "key_order":
			if bytes.Equal(bytes.TrimSpace(f.Raw), []byte("null")) {
				return parsedAudioInputs{}, fmt.Errorf("key_order must be a string array, got null")
			}
			var order []string
			if err := json.Unmarshal(f.Raw, &order); err != nil {
				return parsedAudioInputs{}, fmt.Errorf("key_order: %w", err)
			}
			out.keyOrder = order
		case "member_order":
			if bytes.Equal(bytes.TrimSpace(f.Raw), []byte("null")) {
				return parsedAudioInputs{}, fmt.Errorf("member_order must be a string array, got null")
			}
			var order []string
			if err := json.Unmarshal(f.Raw, &order); err != nil {
				return parsedAudioInputs{}, fmt.Errorf("member_order: %w", err)
			}
			out.memberOrder = order
		case "passthrough_members":
			if bytes.Equal(bytes.TrimSpace(f.Raw), []byte("null")) {
				return parsedAudioInputs{}, fmt.Errorf("passthrough_members must be a string array, got null")
			}
			var list []string
			if err := json.Unmarshal(f.Raw, &list); err != nil {
				return parsedAudioInputs{}, fmt.Errorf("passthrough_members: %w", err)
			}
			out.passthroughMembers = list
			out.hasPassthrough = true
		default:
			return parsedAudioInputs{}, fmt.Errorf("unknown top-level key %q in inputs file", f.Key)
		}
	}
	if !hasMeta {
		return parsedAudioInputs{}, fmt.Errorf("missing required top-level key %q", "meta")
	}
	return out, nil
}

// runAudio is `refforward audio`: it runs an audio tower, Whisper encoder/decoder,
// or audio+text composition on an inputs JSON or ZIP file, preserves passthrough
// metadata/members and exact ordering, validates known checkpoint-shape fields
// against config.json, and writes the golden JSON (.json / .json.gz) or ZIP file.
func runAudio(args []string, stderr io.Writer) error {
	fs := flag.NewFlagSet("refforward audio", flag.ContinueOnError)
	fs.SetOutput(stderr)
	ckpt := fs.String("ckpt", "", "audio checkpoint directory containing config.json and safetensors")
	kindFlag := fs.String("kind", "", "audio architecture kind: whisper, whisper_decoder, qwen3_asr, voxtral, gemma4_audio (auto-detected from -ckpt/config.json when omitted)")
	inPath := fs.String("inputs", "", "inputs JSON (.json/.json.gz) or ZIP (.zip with inputs.json and binary members)")
	encZip := fs.String("enc-zip", "", "optional encoder golden zip supplying <case>.enc.f32 inputs for whisper_decoder")
	outPath := fs.String("out", "", "output golden path (.zip, .json, or .json.gz)")
	emitFlag := fs.String("emit", "", "comma-separated name=quantity fields/members to compute (defaults per audio kind)")
	note := fs.String("note", "", "optional note override stored in meta")
	if err := fs.Parse(args); err != nil {
		return err
	}
	if *ckpt == "" || *inPath == "" || *outPath == "" {
		return fmt.Errorf("-ckpt, -inputs, and -out are required")
	}

	var emitSet bool
	fs.Visit(func(f *flag.Flag) {
		if f.Name == "emit" {
			emitSet = true
		}
	})

	var kind audioKind
	if *kindFlag != "" {
		kind = audioKind(*kindFlag)
		if !validAudioKinds[kind] {
			return fmt.Errorf("unknown -kind %q", *kindFlag)
		}
	} else {
		var err error
		kind, err = detectAudioKind(*ckpt)
		if err != nil {
			return err
		}
	}

	emitStr := *emitFlag
	if !emitSet {
		emitStr = defaultAudioEmit(kind)
	}
	specs, err := parseAudioEmitSpec(emitStr)
	if err != nil {
		return err
	}

	in, err := readAudioInputs(*inPath)
	if err != nil {
		return fmt.Errorf("parse inputs %s: %w", *inPath, err)
	}
	meta := append(orderedObject(nil), in.meta...)
	if *note != "" {
		nb, err := json.Marshal(*note)
		if err != nil {
			return fmt.Errorf("marshal note: %w", err)
		}
		meta.set("note", nb)
	}

	switch kind {
	case akindGemma4Audio:
		for _, sp := range specs {
			if meta.has(sp.Name) {
				return fmt.Errorf("emitted field %q collides with meta field", sp.Name)
			}
		}
		emitted, err := runAudioGemma4(*ckpt, meta, specs)
		if err != nil {
			return err
		}
		outObj, err := assembleDecodeOutput(meta, emitted, in.keyOrder)
		if err != nil {
			return err
		}
		if err := writeJSON(*outPath, strings.HasSuffix(*outPath, ".gz"), outObj); err != nil {
			return err
		}
	case akindWhisper:
		members, err := runAudioWhisperEncoder(*ckpt, meta, in, specs)
		if err != nil {
			return err
		}
		if err := writeDeterministicZip(*outPath, members); err != nil {
			return err
		}
	case akindWhisperDecoder:
		members, err := runAudioWhisperDecoder(*ckpt, *encZip, meta, in, specs)
		if err != nil {
			return err
		}
		if err := writeDeterministicZip(*outPath, members); err != nil {
			return err
		}
	case akindQwen3ASR:
		members, err := runAudioQwen3ASR(*ckpt, meta, in, specs)
		if err != nil {
			return err
		}
		if err := writeDeterministicZip(*outPath, members); err != nil {
			return err
		}
	case akindVoxtral:
		members, err := runAudioVoxtral(*ckpt, meta, in, specs)
		if err != nil {
			return err
		}
		if err := writeDeterministicZip(*outPath, members); err != nil {
			return err
		}
	default:
		return fmt.Errorf("unsupported audio kind %q", kind)
	}

	fmt.Fprintf(stderr, "wrote %s  kind=%s\n", *outPath, kind)
	return nil
}

func runAudioGemma4(ckptDir string, meta orderedObject, specs []audioEmitSpec) (_ orderedObject, err error) {
	m, err := audio.LoadGemma4Audio(ckptDir)
	if err != nil {
		return nil, fmt.Errorf("load gemma4_audio: %w", err)
	}
	defer func() {
		if cerr := m.Close(); cerr != nil && err == nil {
			err = fmt.Errorf("close checkpoint: %w", cerr)
		}
	}()
	cfg := m.Config()
	if err := validateGemma4AudioMeta(meta, cfg); err != nil {
		return nil, fmt.Errorf("meta validation: %w", err)
	}

	tValid, err := parseMetaInt(meta, "t_valid")
	if err != nil {
		return nil, err
	}
	flatFeats, err := parseMetaFloat64Slice(meta, "features")
	if err != nil {
		return nil, err
	}
	if tValid <= 0 || len(flatFeats) == 0 || len(flatFeats)%tValid != 0 {
		return nil, fmt.Errorf("meta.features len (%d) is not a positive multiple of meta.t_valid (%d)", len(flatFeats), tValid)
	}
	melBins := len(flatFeats) / tValid
	feats, err := reshapeFlatFloat64(flatFeats, tValid, melBins)
	if err != nil {
		return nil, fmt.Errorf("meta.features: %w", err)
	}
	mask := make([]bool, tValid)
	for i := range mask {
		mask[i] = true
	}

	stages, err := m.EncodeStages(feats, mask)
	if err != nil {
		return nil, fmt.Errorf("gemma4_audio forward: %w", err)
	}

	var needEmbed bool
	for _, sp := range specs {
		if sp.Quantity == aqtyEmbed {
			needEmbed = true
		}
	}
	var embedded [][]float64
	if needEmbed {
		embedded, err = m.Embed(stages.Tower)
		if err != nil {
			return nil, fmt.Errorf("gemma4_audio embed: %w", err)
		}
	}

	emitted := make(orderedObject, 0, len(specs))
	for _, sp := range specs {
		var val any
		switch sp.Quantity {
		case aqtyNSoft:
			val = len(stages.Tower)
		case aqtySub:
			val = flatten2DFloat64(stages.Sub)
		case aqtyBlocks:
			blocks := make([][]float64, len(stages.Blocks))
			for i, b := range stages.Blocks {
				blocks[i] = flatten2DFloat64(b)
			}
			val = blocks
		case aqtyTower:
			val = flatten2DFloat64(stages.Tower)
		case aqtyEmbed:
			val = flatten2DFloat64(embedded)
		default:
			return nil, fmt.Errorf("quantity %q is not supported for gemma4_audio", sp.Quantity)
		}
		raw, err := json.Marshal(val)
		if err != nil {
			return nil, fmt.Errorf("marshal %s: %w", sp.Name, err)
		}
		emitted = append(emitted, jsonField{Key: sp.Name, Raw: raw})
	}
	return emitted, nil
}

func runAudioWhisperEncoder(ckptDir string, meta orderedObject, in parsedAudioInputs, specs []audioEmitSpec) (_ []zipMember, err error) {
	m, err := audio.LoadWhisper(ckptDir)
	if err != nil {
		return nil, fmt.Errorf("load whisper: %w", err)
	}
	defer func() {
		if cerr := m.Close(); cerr != nil && err == nil {
			err = fmt.Errorf("close checkpoint: %w", cerr)
		}
	}()
	cfg := m.Config()
	if err := validateWhisperMeta(meta, cfg); err != nil {
		return nil, fmt.Errorf("meta validation: %w", err)
	}
	for _, sp := range specs {
		if sp.Quantity != aqtyEnc {
			return nil, fmt.Errorf("quantity %q is not supported for whisper", sp.Quantity)
		}
	}

	cases, err := parseMetaCases(meta)
	if err != nil {
		return nil, err
	}

	var computed []zipMember
	for _, c := range cases {
		featsRaw, ok := in.members[c.name+".feats.f32"]
		if !ok {
			return nil, fmt.Errorf("inputs zip missing required %q", c.name+".feats.f32")
		}
		featsFlat, err := decodeF32LE(featsRaw)
		if err != nil {
			return nil, fmt.Errorf("%s.feats.f32: %w", c.name, err)
		}
		feats, err := reshapeFlatFloat64(featsFlat, cfg.NumMelBins, cfg.MaxSourcePositions*2)
		if err != nil {
			return nil, fmt.Errorf("%s.feats.f32: %w", c.name, err)
		}
		enc, err := m.Encode(feats)
		if err != nil {
			return nil, fmt.Errorf("whisper encode %s: %w", c.name, err)
		}
		encWidth := 0
		if len(enc) > 0 {
			encWidth = len(enc[0])
		}
		if len(enc) != cfg.MaxSourcePositions || encWidth != cfg.DModel {
			return nil, fmt.Errorf("whisper encode %s: output shape [%d][%d] != [%d][%d]",
				c.name, len(enc), encWidth, cfg.MaxSourcePositions, cfg.DModel)
		}
		if err := validateWhisperEncoderCaseMeta(c.name, c.obj, len(enc), encWidth); err != nil {
			return nil, fmt.Errorf("meta validation: %w", err)
		}
		for _, sp := range specs {
			computed = append(computed, zipMember{
				Name: c.name + "." + sp.Name,
				Data: encodeF32LE(flatten2DFloat64(enc)),
			})
		}
	}

	metaBytes, err := marshalOrderedMeta(meta, in.keyOrder)
	if err != nil {
		return nil, err
	}
	return assembleZipMembers(in, true, computed, metaBytes)
}

func runAudioWhisperDecoder(ckptDir, encZipPath string, meta orderedObject, in parsedAudioInputs, specs []audioEmitSpec) (_ []zipMember, err error) {
	m, err := audio.LoadWhisper(ckptDir)
	if err != nil {
		return nil, fmt.Errorf("load whisper: %w", err)
	}
	defer func() {
		if cerr := m.Close(); cerr != nil && err == nil {
			err = fmt.Errorf("close checkpoint: %w", cerr)
		}
	}()
	cfg := m.Config()
	if err := validateWhisperMeta(meta, cfg); err != nil {
		return nil, fmt.Errorf("meta validation: %w", err)
	}

	var needLogits, needGreedy bool
	for _, sp := range specs {
		switch sp.Quantity {
		case aqtyLogits, aqtyLogitRMS, aqtyLogitAbsMax:
			needLogits = true
		case aqtyGreedy:
			needGreedy = true
		default:
			return nil, fmt.Errorf("quantity %q is not supported for whisper_decoder", sp.Quantity)
		}
	}

	var ids []int
	if needLogits {
		idsRaw, ok := meta.get("ids")
		if !ok {
			return nil, fmt.Errorf("meta missing required %q", "ids")
		}
		if err := json.Unmarshal(idsRaw, &ids); err != nil {
			return nil, fmt.Errorf("meta.ids: %w", err)
		}
		if len(ids) == 0 {
			return nil, fmt.Errorf("meta.ids must be non-empty")
		}
	}

	startID := cfg.DecoderStartTokenID
	if startRaw, ok := meta.get("start"); ok {
		if err := json.Unmarshal(startRaw, &startID); err != nil {
			return nil, fmt.Errorf("meta.start: %w", err)
		}
	}
	if needGreedy && !in.hasNNew {
		return nil, fmt.Errorf("inputs file missing required %q for greedy continuation", "n_new")
	}

	var extEnc map[string][]byte
	if encZipPath != "" {
		extEnc, err = readRawZipMembers(encZipPath)
		if err != nil {
			return nil, fmt.Errorf("read -enc-zip %s: %w", encZipPath, err)
		}
	}

	cases, err := parseMetaCases(meta)
	if err != nil {
		return nil, err
	}

	var computed []zipMember
	outCases := make([]orderedObject, 0, len(cases))
	for _, c := range cases {
		encName := c.name + ".enc.f32"
		encRaw, ok := in.members[encName]
		if !ok && extEnc != nil {
			encRaw, ok = extEnc[encName]
		}
		if !ok {
			return nil, fmt.Errorf("missing required encoder states %q (supply in -inputs zip or -enc-zip)", encName)
		}
		encFlat, err := decodeF32LE(encRaw)
		if err != nil {
			return nil, fmt.Errorf("%s: %w", encName, err)
		}
		enc, err := reshapeFlatFloat64(encFlat, cfg.MaxSourcePositions, cfg.DModel)
		if err != nil {
			return nil, fmt.Errorf("%s: %w", encName, err)
		}

		var logitsFlat []float64
		var logitsRows int
		if needLogits {
			logits2D, err := m.DecodeLogits(ids, enc)
			if err != nil {
				return nil, fmt.Errorf("whisper decode logits %s: %w", c.name, err)
			}
			logitsRows = len(logits2D)
			logitsWidth := 0
			if logitsRows > 0 {
				logitsWidth = len(logits2D[0])
			}
			if logitsRows != len(ids) || logitsWidth != cfg.VocabSize {
				return nil, fmt.Errorf("whisper decode logits %s: output shape [%d][%d] != [%d][%d]",
					c.name, logitsRows, logitsWidth, len(ids), cfg.VocabSize)
			}
			logitsFlat = flatten2DFloat64(logits2D)
		}
		var greedy []int
		if needGreedy {
			greedy, err = m.GreedyContinue([]int{startID}, enc, in.nNew)
			if err != nil {
				return nil, fmt.Errorf("whisper greedy continue %s: %w", c.name, err)
			}
			if len(greedy) != in.nNew {
				return nil, fmt.Errorf("whisper greedy continue %s: produced %d tokens, want %d", c.name, len(greedy), in.nNew)
			}
		}
		encWidth := 0
		if len(enc) > 0 {
			encWidth = len(enc[0])
		}
		if err := validateWhisperDecoderCaseMeta(c.name, c.obj, len(enc), encWidth, logitsRows, needLogits); err != nil {
			return nil, fmt.Errorf("meta validation: %w", err)
		}

		cOut := append(orderedObject(nil), c.obj...)
		for _, sp := range specs {
			switch sp.Quantity {
			case aqtyLogits:
				computed = append(computed, zipMember{
					Name: c.name + "." + sp.Name,
					Data: encodeF32LE(logitsFlat),
				})
			case aqtyGreedy:
				gb, err := json.Marshal(greedy)
				if err != nil {
					return nil, err
				}
				computed = append(computed, zipMember{
					Name: c.name + "." + sp.Name,
					Data: gb,
				})
			case aqtyLogitRMS:
				if cOut.has(sp.Name) {
					return nil, fmt.Errorf("cases.%s: input case must not already contain computed key %q", c.name, sp.Name)
				}
				rb, err := json.Marshal(rmsFloat64(logitsFlat))
				if err != nil {
					return nil, err
				}
				cOut = append(cOut, jsonField{Key: sp.Name, Raw: rb})
			case aqtyLogitAbsMax:
				if cOut.has(sp.Name) {
					return nil, fmt.Errorf("cases.%s: input case must not already contain computed key %q", c.name, sp.Name)
				}
				mb, err := json.Marshal(absMaxFloat64(logitsFlat))
				if err != nil {
					return nil, err
				}
				cOut = append(cOut, jsonField{Key: sp.Name, Raw: mb})
			}
		}
		outCases = append(outCases, cOut)
	}

	casesRaw, err := json.Marshal(outCases)
	if err != nil {
		return nil, err
	}
	meta.set("cases", casesRaw)
	metaBytes, err := marshalOrderedMeta(meta, in.keyOrder)
	if err != nil {
		return nil, err
	}
	return assembleZipMembers(in, false, computed, metaBytes)
}

func runAudioQwen3ASR(ckptDir string, meta orderedObject, in parsedAudioInputs, specs []audioEmitSpec) (_ []zipMember, err error) {
	am, err := audio.LoadQwen3ASRAudio(ckptDir)
	if err != nil {
		return nil, fmt.Errorf("load qwen3_asr audio: %w", err)
	}
	defer func() {
		if cerr := am.Close(); cerr != nil && err == nil {
			err = fmt.Errorf("close audio checkpoint: %w", cerr)
		}
	}()
	cfg := am.Config()
	if err := validateQwen3ASRMeta(meta, cfg); err != nil {
		return nil, fmt.Errorf("meta validation: %w", err)
	}

	var needProj, needText, needClipText, needCont bool
	for _, sp := range specs {
		switch sp.Quantity {
		case aqtyTower:
		case aqtyOut:
			needProj = true
		case aqtyTextLogits:
			needText = true
		case aqtyTextCont:
			needText = true
			needCont = true
		case aqtyClipLogits:
			needProj = true
			needClipText = true
		case aqtyClipCont:
			needProj = true
			needClipText = true
			needCont = true
		default:
			return nil, fmt.Errorf("quantity %q is not supported for qwen3_asr", sp.Quantity)
		}
	}
	if needCont && !in.hasNNew {
		return nil, fmt.Errorf("inputs file missing required %q for continuation", "n_new")
	}

	var tm *forward.Model
	var audioTokID int
	if needText || needClipText {
		tm, err = forward.Load(ckptDir)
		if err != nil {
			return nil, fmt.Errorf("load qwen3_asr text decoder: %w", err)
		}
		defer func() {
			if cerr := tm.Close(); cerr != nil && err == nil {
				err = fmt.Errorf("close text checkpoint: %w", cerr)
			}
		}()
		if needClipText {
			var ok bool
			audioTokID, ok, err = readAudioTokenID(ckptDir)
			if err != nil {
				return nil, err
			}
			if !ok {
				return nil, fmt.Errorf("qwen3_asr config.json missing audio_token_id")
			}
		}
	}

	cases, err := parseMetaCases(meta)
	if err != nil {
		return nil, err
	}

	type clipResult struct {
		name  string
		tower [][]float64
		out   [][]float64
	}
	clipResults := make([]clipResult, 0, len(cases))
	var computed []zipMember

	for _, c := range cases {
		featsRaw, ok := in.members[c.name+".feats.f32"]
		if !ok {
			return nil, fmt.Errorf("inputs zip missing required %q", c.name+".feats.f32")
		}
		maskRaw, ok := in.members[c.name+".mask.u8"]
		if !ok {
			return nil, fmt.Errorf("inputs zip missing required %q", c.name+".mask.u8")
		}
		tLen := len(maskRaw)
		if tLen == 0 {
			return nil, fmt.Errorf("%s.mask.u8 is empty", c.name)
		}
		featsFlat, err := decodeF32LE(featsRaw)
		if err != nil {
			return nil, fmt.Errorf("%s.feats.f32: %w", c.name, err)
		}
		feats, err := reshapeFlatFloat64(featsFlat, cfg.NumMelBins, tLen)
		if err != nil {
			return nil, fmt.Errorf("%s.feats.f32: %w", c.name, err)
		}
		mask := make([]bool, tLen)
		valid := 0
		for i, b := range maskRaw {
			if b != 0 {
				mask[i] = true
				valid++
			}
		}

		tower, err := am.Encode(feats, mask)
		if err != nil {
			return nil, fmt.Errorf("qwen3_asr encode %s: %w", c.name, err)
		}
		if err := validateQwen3ASRCaseMeta(c.name, c.obj, cfg, tLen, valid, len(tower)); err != nil {
			return nil, fmt.Errorf("meta validation: %w", err)
		}
		var out [][]float64
		if needProj {
			out, err = am.Project(tower)
			if err != nil {
				return nil, fmt.Errorf("qwen3_asr project %s: %w", c.name, err)
			}
		}
		clipResults = append(clipResults, clipResult{name: c.name, tower: tower, out: out})

		for _, sp := range specs {
			switch sp.Quantity {
			case aqtyTower:
				computed = append(computed, zipMember{
					Name: c.name + "." + sp.Name,
					Data: encodeF32LE(flatten2DFloat64(tower)),
				})
			case aqtyOut:
				computed = append(computed, zipMember{
					Name: c.name + "." + sp.Name,
					Data: encodeF32LE(flatten2DFloat64(out)),
				})
			}
		}
	}

	if needText {
		idsRaw, ok := in.members["text.ids.json"]
		if !ok {
			return nil, fmt.Errorf("inputs zip missing required %q", "text.ids.json")
		}
		var textIDs []int
		if err := json.Unmarshal(idsRaw, &textIDs); err != nil {
			return nil, fmt.Errorf("text.ids.json: %w", err)
		}
		nNew := 0
		if needCont {
			nNew = in.nNew
		}
		logits, cont, err := tm.GreedyContinue(textIDs, nNew)
		if err != nil {
			return nil, fmt.Errorf("qwen3_asr text forward: %w", err)
		}
		for _, sp := range specs {
			switch sp.Quantity {
			case aqtyTextLogits:
				computed = append(computed, zipMember{
					Name: sp.Name,
					Data: encodeF32LE(logits),
				})
			case aqtyTextCont:
				cb, err := json.Marshal(cont)
				if err != nil {
					return nil, err
				}
				computed = append(computed, zipMember{
					Name: sp.Name,
					Data: cb,
				})
			}
		}
	}

	if needClipText {
		nNew := 0
		if needCont {
			nNew = in.nNew
		}
		for _, cr := range clipResults {
			promptRaw, ok := in.members[cr.name+".prompt.json"]
			if !ok {
				return nil, fmt.Errorf("inputs zip missing required %q", cr.name+".prompt.json")
			}
			var promptIDs []int
			if err := json.Unmarshal(promptRaw, &promptIDs); err != nil {
				return nil, fmt.Errorf("%s.prompt.json: %w", cr.name, err)
			}
			patches, err := buildPlaceholderPatches(promptIDs, audioTokID, cr.out)
			if err != nil {
				return nil, fmt.Errorf("%s audio splice: %w", cr.name, err)
			}
			logits, cont, err := tm.GreedyContinueWithEmbeds(promptIDs, nil, patches, nNew, nil)
			if err != nil {
				return nil, fmt.Errorf("qwen3_asr clip %s forward: %w", cr.name, err)
			}
			for _, sp := range specs {
				switch sp.Quantity {
				case aqtyClipLogits:
					computed = append(computed, zipMember{
						Name: cr.name + "." + sp.Name,
						Data: encodeF32LE(logits),
					})
				case aqtyClipCont:
					cb, err := json.Marshal(cont)
					if err != nil {
						return nil, err
					}
					computed = append(computed, zipMember{
						Name: cr.name + "." + sp.Name,
						Data: cb,
					})
				}
			}
		}
	}

	metaBytes, err := marshalOrderedMeta(meta, in.keyOrder)
	if err != nil {
		return nil, err
	}
	return assembleZipMembers(in, true, computed, metaBytes)
}

func runAudioVoxtral(ckptDir string, meta orderedObject, in parsedAudioInputs, specs []audioEmitSpec) (_ []zipMember, err error) {
	am, err := audio.LoadVoxtralAudio(ckptDir)
	if err != nil {
		return nil, fmt.Errorf("load voxtral audio: %w", err)
	}
	defer func() {
		if cerr := am.Close(); cerr != nil && err == nil {
			err = fmt.Errorf("close audio checkpoint: %w", cerr)
		}
	}()
	cfg := am.Config()
	audioTokID, hasAudioTok, err := readAudioTokenID(ckptDir)
	if err != nil {
		return nil, err
	}
	if err := validateVoxtralMeta(meta, cfg, audioTokID, hasAudioTok); err != nil {
		return nil, fmt.Errorf("meta validation: %w", err)
	}

	var needEnc, needEmbeds, needText, needClipText, needCont bool
	for _, sp := range specs {
		switch sp.Quantity {
		case aqtyEnc:
			needEnc = true
		case aqtyEmbeds, aqtyEmbedRMS:
			needEmbeds = true
		case aqtyTextLogits:
			needText = true
		case aqtyTextCont:
			needText = true
			needCont = true
		case aqtyClipLogits:
			needEmbeds = true
			needClipText = true
		case aqtyClipCont:
			needEmbeds = true
			needClipText = true
			needCont = true
		default:
			return nil, fmt.Errorf("quantity %q is not supported for voxtral", sp.Quantity)
		}
	}
	if needCont && !in.hasNNew {
		return nil, fmt.Errorf("inputs file missing required %q for continuation", "n_new")
	}

	var tm *forward.Model
	if needText || needClipText {
		tm, err = forward.Load(ckptDir)
		if err != nil {
			return nil, fmt.Errorf("load voxtral text decoder: %w", err)
		}
		defer func() {
			if cerr := tm.Close(); cerr != nil && err == nil {
				err = fmt.Errorf("close text checkpoint: %w", cerr)
			}
		}()
		if needClipText && !hasAudioTok {
			return nil, fmt.Errorf("voxtral config.json missing audio_token_id")
		}
	}

	var computed []zipMember
	if needText {
		idsRaw, ok := in.members["text.ids.json"]
		if !ok {
			return nil, fmt.Errorf("inputs zip missing required %q", "text.ids.json")
		}
		var textIDs []int
		if err := json.Unmarshal(idsRaw, &textIDs); err != nil {
			return nil, fmt.Errorf("text.ids.json: %w", err)
		}
		nNew := 0
		if needCont {
			nNew = in.nNew
		}
		logits, cont, err := tm.GreedyContinue(textIDs, nNew)
		if err != nil {
			return nil, fmt.Errorf("voxtral text forward: %w", err)
		}
		for _, sp := range specs {
			switch sp.Quantity {
			case aqtyTextLogits:
				computed = append(computed, zipMember{Name: sp.Name, Data: encodeF32LE(logits)})
			case aqtyTextCont:
				cb, err := json.Marshal(cont)
				if err != nil {
					return nil, err
				}
				computed = append(computed, zipMember{Name: sp.Name, Data: cb})
			}
		}
	}

	cases, err := parseMetaCases(meta)
	if err != nil {
		return nil, err
	}
	winElem := cfg.NumMelBins * cfg.MaxSourcePositions * 2
	outCases := make([]orderedObject, 0, len(cases))

	for _, c := range cases {
		featsRaw, ok := in.members[c.name+".feats.f32"]
		if !ok {
			return nil, fmt.Errorf("inputs zip missing required %q (voxtral requires pre-extracted log-mel windows)", c.name+".feats.f32")
		}
		featsFlat, err := decodeF32LE(featsRaw)
		if err != nil {
			return nil, fmt.Errorf("%s.feats.f32: %w", c.name, err)
		}
		if len(featsFlat) == 0 || len(featsFlat)%winElem != 0 {
			return nil, fmt.Errorf("%s.feats.f32 len %d is not a positive multiple of %d (%d*%d)",
				c.name, len(featsFlat), winElem, cfg.NumMelBins, cfg.MaxSourcePositions*2)
		}
		nWin := len(featsFlat) / winElem
		windows := make([][][]float64, nWin)
		for w := range nWin {
			win, err := reshapeFlatFloat64(featsFlat[w*winElem:(w+1)*winElem], cfg.NumMelBins, cfg.MaxSourcePositions*2)
			if err != nil {
				return nil, err
			}
			windows[w] = win
		}

		var encAll [][]float64
		encRows := nWin * cfg.MaxSourcePositions
		if needEnc {
			for w, win := range windows {
				enc, err := am.EncodeWindow(win)
				if err != nil {
					return nil, fmt.Errorf("voxtral encode %s window %d: %w", c.name, w, err)
				}
				encAll = append(encAll, enc...)
			}
			encWidth := 0
			if len(encAll) > 0 {
				encWidth = len(encAll[0])
			}
			if len(encAll) != nWin*cfg.MaxSourcePositions || encWidth != cfg.AudioHiddenSize {
				return nil, fmt.Errorf("voxtral encode %s: output shape [%d][%d] != [%d][%d]",
					c.name, len(encAll), encWidth, nWin*cfg.MaxSourcePositions, cfg.AudioHiddenSize)
			}
			encRows = len(encAll)
		}
		tokensPerWin := (cfg.MaxSourcePositions * cfg.AudioHiddenSize) / cfg.AudioInterSize
		audioTokens := nWin * tokensPerWin
		var embeds [][]float64
		var embedsFlat []float64
		if needEmbeds {
			embeds, err = am.AudioFeatures(windows)
			if err != nil {
				return nil, fmt.Errorf("voxtral audio features %s: %w", c.name, err)
			}
			embWidth := 0
			if len(embeds) > 0 {
				embWidth = len(embeds[0])
			}
			if len(embeds) != nWin*tokensPerWin || embWidth != cfg.TextHiddenSize {
				return nil, fmt.Errorf("voxtral audio features %s: output shape [%d][%d] != [%d][%d]",
					c.name, len(embeds), embWidth, nWin*tokensPerWin, cfg.TextHiddenSize)
			}
			audioTokens = len(embeds)
			embedsFlat = flatten2DFloat64(embeds)
		}
		if err := validateVoxtralCaseMeta(c.name, c.obj, nWin, encRows, audioTokens); err != nil {
			return nil, fmt.Errorf("meta validation: %w", err)
		}

		var clipLogits []float64
		var clipCont []int
		if needClipText {
			promptRaw, ok := in.members[c.name+".prompt.json"]
			if !ok {
				return nil, fmt.Errorf("inputs zip missing required %q", c.name+".prompt.json")
			}
			var promptIDs []int
			if err := json.Unmarshal(promptRaw, &promptIDs); err != nil {
				return nil, fmt.Errorf("%s.prompt.json: %w", c.name, err)
			}
			patches, err := buildPlaceholderPatches(promptIDs, audioTokID, embeds)
			if err != nil {
				return nil, fmt.Errorf("%s audio splice: %w", c.name, err)
			}
			nNew := 0
			if needCont {
				nNew = in.nNew
			}
			clipLogits, clipCont, err = tm.GreedyContinueWithEmbeds(promptIDs, nil, patches, nNew, nil)
			if err != nil {
				return nil, fmt.Errorf("voxtral clip %s forward: %w", c.name, err)
			}
		}

		cOut := append(orderedObject(nil), c.obj...)
		for _, sp := range specs {
			switch sp.Quantity {
			case aqtyEnc:
				computed = append(computed, zipMember{Name: c.name + "." + sp.Name, Data: encodeF32LE(flatten2DFloat64(encAll))})
			case aqtyEmbeds:
				computed = append(computed, zipMember{Name: c.name + "." + sp.Name, Data: encodeF32LE(embedsFlat)})
			case aqtyEmbedRMS:
				if cOut.has(sp.Name) {
					return nil, fmt.Errorf("cases.%s: input case must not already contain computed key %q", c.name, sp.Name)
				}
				rb, err := json.Marshal(rmsFloat64(embedsFlat))
				if err != nil {
					return nil, err
				}
				cOut = append(cOut, jsonField{Key: sp.Name, Raw: rb})
			case aqtyClipLogits:
				computed = append(computed, zipMember{Name: c.name + "." + sp.Name, Data: encodeF32LE(clipLogits)})
			case aqtyClipCont:
				cb, err := json.Marshal(clipCont)
				if err != nil {
					return nil, err
				}
				computed = append(computed, zipMember{Name: c.name + "." + sp.Name, Data: cb})
			}
		}
		outCases = append(outCases, cOut)
	}

	casesRaw, err := json.Marshal(outCases)
	if err != nil {
		return nil, err
	}
	meta.set("cases", casesRaw)
	metaBytes, err := marshalOrderedMeta(meta, in.keyOrder)
	if err != nil {
		return nil, err
	}
	return assembleZipMembers(in, true, computed, metaBytes)
}

type parsedCase struct {
	name string
	obj  orderedObject
}

func parseMetaCases(meta orderedObject) ([]parsedCase, error) {
	raw, ok := meta.get("cases")
	if !ok {
		return nil, fmt.Errorf("meta missing required %q", "cases")
	}
	var objs []orderedObject
	if err := json.Unmarshal(raw, &objs); err != nil {
		return nil, fmt.Errorf("meta.cases: %w", err)
	}
	if len(objs) == 0 {
		return nil, fmt.Errorf("meta.cases is empty")
	}
	out := make([]parsedCase, 0, len(objs))
	seen := make(map[string]bool, len(objs))
	for i, obj := range objs {
		nameRaw, ok := obj.get("name")
		if !ok {
			return nil, fmt.Errorf("meta.cases[%d] missing %q", i, "name")
		}
		var name string
		if err := json.Unmarshal(nameRaw, &name); err != nil {
			return nil, fmt.Errorf("meta.cases[%d].name: %w", i, err)
		}
		if name == "" {
			return nil, fmt.Errorf("meta.cases[%d].name must be non-empty", i)
		}
		if seen[name] {
			return nil, fmt.Errorf("duplicate case name %q in meta.cases", name)
		}
		seen[name] = true
		out = append(out, parsedCase{name: name, obj: obj})
	}
	return out, nil
}

// buildPlaceholderPatches maps every contiguous run of placeholderID in ids
// onto successive slices of vectors, verifying that the total placeholder count
// matches len(vectors).
func buildPlaceholderPatches(ids []int, placeholderID int, vectors [][]float64) ([]forward.EmbedPatch, error) {
	var patches []forward.EmbedPatch
	off := 0
	for i := 0; i < len(ids); {
		if ids[i] != placeholderID {
			i++
			continue
		}
		start := i
		for i < len(ids) && ids[i] == placeholderID {
			i++
		}
		n := i - start
		if off+n > len(vectors) {
			return nil, fmt.Errorf("prompt has more placeholder tokens (%d+) than audio vectors (%d)", off+n, len(vectors))
		}
		patches = append(patches, forward.EmbedPatch{
			Start:   start,
			Vectors: vectors[off : off+n],
		})
		off += n
	}
	if off != len(vectors) {
		return nil, fmt.Errorf("prompt has %d placeholder tokens (id=%d), audio produced %d vectors", off, placeholderID, len(vectors))
	}
	return patches, nil
}

func marshalOrderedMeta(meta orderedObject, keyOrder []string) ([]byte, error) {
	obj, err := assembleDecodeOutput(meta, nil, keyOrder)
	if err != nil {
		return nil, err
	}
	return json.Marshal(obj)
}

func assembleZipMembers(in parsedAudioInputs, defaultPassthrough bool, computed []zipMember, metaBytes []byte) ([]zipMember, error) {
	byName := make(map[string][]byte, len(computed)+len(in.memberNames)+1)
	var defaultOrder []string

	var passList []string
	if in.hasPassthrough {
		passList = in.passthroughMembers
	} else if defaultPassthrough {
		passList = in.memberNames
	}

	for _, name := range passList {
		data, ok := in.members[name]
		if !ok {
			return nil, fmt.Errorf("passthrough_members references missing zip member %q", name)
		}
		if _, dup := byName[name]; dup {
			return nil, fmt.Errorf("duplicate passthrough member %q", name)
		}
		byName[name] = data
		defaultOrder = append(defaultOrder, name)
	}

	for _, cm := range computed {
		if cm.Name == "meta.json" {
			return nil, fmt.Errorf("computed member name collides with %q", "meta.json")
		}
		if _, dup := byName[cm.Name]; dup {
			return nil, fmt.Errorf("computed member %q collides with existing member", cm.Name)
		}
		byName[cm.Name] = cm.Data
		defaultOrder = append(defaultOrder, cm.Name)
	}

	if _, dup := byName["meta.json"]; dup {
		return nil, fmt.Errorf("passthrough members must not contain %q", "meta.json")
	}
	byName["meta.json"] = metaBytes
	defaultOrder = append(defaultOrder, "meta.json")

	order := defaultOrder
	if len(in.memberOrder) > 0 {
		if len(in.memberOrder) != len(byName) {
			return nil, fmt.Errorf("member_order has %d entries, output has %d members", len(in.memberOrder), len(byName))
		}
		seen := make(map[string]bool, len(in.memberOrder))
		for _, name := range in.memberOrder {
			if seen[name] {
				return nil, fmt.Errorf("duplicate entry %q in member_order", name)
			}
			if _, ok := byName[name]; !ok {
				return nil, fmt.Errorf("member_order references unknown member %q", name)
			}
			seen[name] = true
		}
		order = in.memberOrder
	}

	out := make([]zipMember, 0, len(order))
	for _, name := range order {
		out = append(out, zipMember{Name: name, Data: byName[name]})
	}
	return out, nil
}

// writeDeterministicZip writes members to path as a deflate-compressed zip
// archive with zeroed timestamps so repeated runs produce byte-identical output.
func writeDeterministicZip(path string, members []zipMember) error {
	if dir := filepath.Dir(path); dir != "" && dir != "." {
		if err := os.MkdirAll(dir, 0o755); err != nil {
			return fmt.Errorf("mkdir %s: %w", dir, err)
		}
	}
	f, err := os.Create(path)
	if err != nil {
		return fmt.Errorf("create %s: %w", path, err)
	}
	zw := zip.NewWriter(f)
	var writeErr error
	for _, m := range members {
		hdr := &zip.FileHeader{
			Name:   m.Name,
			Method: zip.Deflate,
		}
		w, err := zw.CreateHeader(hdr)
		if err != nil {
			writeErr = fmt.Errorf("zip create %q: %w", m.Name, err)
			break
		}
		if _, err := w.Write(m.Data); err != nil {
			writeErr = fmt.Errorf("zip write %q: %w", m.Name, err)
			break
		}
	}
	zwErr := zw.Close()
	fErr := f.Close()
	if writeErr != nil {
		return writeErr
	}
	if zwErr != nil {
		return fmt.Errorf("close zip %s: %w", path, zwErr)
	}
	if fErr != nil {
		return fmt.Errorf("close %s: %w", path, fErr)
	}
	return nil
}

func readRawZipMembers(path string) (map[string][]byte, error) {
	zr, err := zip.OpenReader(path)
	if err != nil {
		return nil, err
	}
	defer func() { _ = zr.Close() }()
	out := make(map[string][]byte, len(zr.File))
	for _, f := range zr.File {
		rc, err := f.Open()
		if err != nil {
			return nil, fmt.Errorf("open %q: %w", f.Name, err)
		}
		b, err := io.ReadAll(rc)
		_ = rc.Close()
		if err != nil {
			return nil, fmt.Errorf("read %q: %w", f.Name, err)
		}
		out[f.Name] = b
	}
	return out, nil
}
