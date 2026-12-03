package main

import (
	"bytes"
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"math"
	"os"
	"strings"

	"github.com/townsendmerino/refforward/vision"
)

const defaultVisionGridField = "grid_thw"

type parsedVisionInputs struct {
	meta         orderedObject
	tilesRaw     json.RawMessage
	hasTiles     bool
	floatsRaw    json.RawMessage
	hasFloats    bool
	gridField    string
	hasGridField bool
	keyOrder     []string
}

func parseVisionInputs(raw []byte) (parsedVisionInputs, error) {
	var top orderedObject
	if err := json.Unmarshal(raw, &top); err != nil {
		return parsedVisionInputs{}, err
	}
	var out parsedVisionInputs
	out.gridField = defaultVisionGridField

	var hasMeta bool
	for _, f := range top {
		switch f.Key {
		case "meta":
			if bytes.Equal(bytes.TrimSpace(f.Raw), []byte("null")) {
				return parsedVisionInputs{}, fmt.Errorf("meta must be a JSON object, got null")
			}
			var meta orderedObject
			if err := json.Unmarshal(f.Raw, &meta); err != nil {
				return parsedVisionInputs{}, fmt.Errorf("meta: %w", err)
			}
			out.meta = meta
			hasMeta = true
		case "tiles":
			if bytes.Equal(bytes.TrimSpace(f.Raw), []byte("null")) {
				return parsedVisionInputs{}, fmt.Errorf("tiles must be a JSON object or array, got null")
			}
			out.tilesRaw = f.Raw
			out.hasTiles = true
		case "floats":
			if bytes.Equal(bytes.TrimSpace(f.Raw), []byte("null")) {
				return parsedVisionInputs{}, fmt.Errorf("floats must be a JSON array, got null")
			}
			out.floatsRaw = f.Raw
			out.hasFloats = true
		case "grid_field":
			var s string
			if err := json.Unmarshal(f.Raw, &s); err != nil {
				return parsedVisionInputs{}, fmt.Errorf("grid_field: %w", err)
			}
			if s == "" {
				return parsedVisionInputs{}, fmt.Errorf("grid_field must be non-empty")
			}
			out.gridField = s
			out.hasGridField = true
		case "key_order":
			if bytes.Equal(bytes.TrimSpace(f.Raw), []byte("null")) {
				return parsedVisionInputs{}, fmt.Errorf("key_order must be a string array, got null")
			}
			var order []string
			if err := json.Unmarshal(f.Raw, &order); err != nil {
				return parsedVisionInputs{}, fmt.Errorf("key_order: %w", err)
			}
			out.keyOrder = order
		default:
			return parsedVisionInputs{}, fmt.Errorf("unknown top-level key %q in inputs file", f.Key)
		}
	}
	if !hasMeta {
		return parsedVisionInputs{}, fmt.Errorf("missing required top-level key %q", "meta")
	}
	return out, nil
}

// runVision is `refforward vision`: it runs a vision tower or multimodal
// projector on the inputs JSON file, preserves passthrough metadata and exact
// key ordering, validates known checkpoint-shape metadata against config.json,
// and writes the golden JSON (or .json.gz) file.
func runVision(args []string, stderr io.Writer) error {
	fs := flag.NewFlagSet("refforward vision", flag.ContinueOnError)
	fs.SetOutput(stderr)
	ckpt := fs.String("ckpt", "", "vision checkpoint directory containing config.json (and safetensors unless meta.weights is used)")
	kindFlag := fs.String("kind", "", "vision architecture kind (auto-detected from -ckpt/config.json when omitted)")
	inPath := fs.String("inputs", "", "inputs JSON: {meta, tiles?, floats?, grid_field?, key_order?}")
	outPath := fs.String("out", "", "output golden JSON path (.gz compresses)")
	emitFlag := fs.String("emit", "", "comma-separated name=quantity fields to compute (defaults per vision kind)")
	gridFieldFlag := fs.String("grid-field", "", "grid_thw key inside meta (overrides inputs grid_field; default grid_thw)")
	note := fs.String("note", "", "optional note override stored in the golden")
	if err := fs.Parse(args); err != nil {
		return err
	}
	if *inPath == "" || *outPath == "" {
		return fmt.Errorf("-inputs and -out are required")
	}

	var emitSet, gridFieldSet bool
	fs.Visit(func(f *flag.Flag) {
		switch f.Name {
		case "emit":
			emitSet = true
		case "grid-field":
			gridFieldSet = true
		}
	})

	var kind visionKind
	if *kindFlag != "" {
		kind = visionKind(*kindFlag)
		if !validVisionKinds[kind] {
			return fmt.Errorf("unknown -kind %q", *kindFlag)
		}
	} else {
		if *ckpt == "" {
			return fmt.Errorf("-ckpt is required unless -kind is set for an embedded-weight projector")
		}
		var err error
		kind, err = detectVisionKind(*ckpt)
		if err != nil {
			return err
		}
	}

	emitStr := *emitFlag
	if !emitSet {
		emitStr = defaultVisionEmit(kind)
	}
	specs, err := parseVisionEmitSpec(emitStr)
	if err != nil {
		return err
	}

	raw, err := os.ReadFile(*inPath)
	if err != nil {
		return fmt.Errorf("read inputs: %w", err)
	}
	in, err := parseVisionInputs(raw)
	if err != nil {
		return fmt.Errorf("parse inputs %s: %w", *inPath, err)
	}

	gridField, err := resolveVisionGridField(gridFieldSet, *gridFieldFlag, in.hasGridField, in.gridField)
	if err != nil {
		return err
	}

	meta := append(orderedObject(nil), in.meta...)
	if *note != "" {
		nb, err := json.Marshal(*note)
		if err != nil {
			return fmt.Errorf("marshal note: %w", err)
		}
		meta.set("note", nb)
	}
	for _, sp := range specs {
		if meta.has(sp.Name) {
			return fmt.Errorf("emitted field %q collides with meta field", sp.Name)
		}
	}

	var emitted orderedObject
	switch kind {
	case vkindSiglip:
		emitted, err = runVisionSiglip(*ckpt, meta, specs)
	case vkindSiglip2:
		emitted, err = runVisionSiglip2(*ckpt, meta, in, specs)
	case vkindPixtral:
		emitted, err = runVisionPixtral(*ckpt, meta, specs)
	case vkindPixtralProjector:
		emitted, err = runVisionPixtralProjector(*ckpt, meta, specs)
	case vkindLFM2VLProjector:
		emitted, err = runVisionLFM2VLProjector(*ckpt, meta, in, specs)
	case vkindQwen25VL:
		emitted, err = runVisionQwen25VL(*ckpt, meta, gridField, specs)
	case vkindQwen3VL:
		emitted, err = runVisionQwen3VL(*ckpt, meta, gridField, specs)
	case vkindGlmOcr:
		emitted, err = runVisionGlmOcr(*ckpt, meta, gridField, specs)
	case vkindGemma4:
		emitted, err = runVisionGemma4(*ckpt, meta, specs)
	default:
		return fmt.Errorf("unsupported vision kind %q", kind)
	}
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
	fmt.Fprintf(stderr, "wrote %s  kind=%s\n", *outPath, kind)
	return nil
}

func resolveVisionGridField(flagSet bool, flagVal string, inSet bool, inVal string) (string, error) {
	if flagSet {
		if flagVal == "" {
			return "", fmt.Errorf("-grid-field must be non-empty")
		}
		if inSet && inVal != flagVal {
			return "", fmt.Errorf("-grid-field %q disagrees with inputs grid_field %q", flagVal, inVal)
		}
		return flagVal, nil
	}
	if inSet {
		return inVal, nil
	}
	return defaultVisionGridField, nil
}

func marshalVisionFields(specs []visionEmitSpec, compute func(visionQuantity) (any, error)) (orderedObject, error) {
	emitted := make(orderedObject, 0, len(specs))
	for _, sp := range specs {
		val, err := compute(sp.Quantity)
		if err != nil {
			return nil, fmt.Errorf("compute %s=%s: %w", sp.Name, sp.Quantity, err)
		}
		raw, err := json.Marshal(val)
		if err != nil {
			return nil, fmt.Errorf("marshal %s: %w", sp.Name, err)
		}
		emitted = append(emitted, jsonField{Key: sp.Name, Raw: raw})
	}
	return emitted, nil
}

func parseMetaFloat64Slice(meta orderedObject, key string) ([]float64, error) {
	raw, ok := meta.get(key)
	if !ok {
		return nil, fmt.Errorf("meta missing required %q", key)
	}
	var xs []float64
	if err := json.Unmarshal(raw, &xs); err != nil {
		return nil, fmt.Errorf("meta.%s: %w", key, err)
	}
	return xs, nil
}

func parseMetaGridTHW(meta orderedObject, key string) ([][3]int, error) {
	raw, ok := meta.get(key)
	if !ok {
		return nil, fmt.Errorf("meta missing required %q", key)
	}
	var grids [][3]int
	if err := json.Unmarshal(raw, &grids); err != nil {
		return nil, fmt.Errorf("meta.%s: %w", key, err)
	}
	if len(grids) == 0 {
		return nil, fmt.Errorf("meta.%s is empty", key)
	}
	return grids, nil
}

func sumGridPatches(grids [][3]int) int {
	n := 0
	for _, g := range grids {
		n += g[0] * g[1] * g[2]
	}
	return n
}

func runVisionSiglip(ckptDir string, meta orderedObject, specs []visionEmitSpec) (_ orderedObject, err error) {
	if ckptDir == "" {
		return nil, fmt.Errorf("siglip requires -ckpt")
	}
	m, err := vision.LoadSiglip(ckptDir)
	if err != nil {
		return nil, fmt.Errorf("load siglip: %w", err)
	}
	defer func() {
		if cerr := m.Close(); cerr != nil && err == nil {
			err = fmt.Errorf("close checkpoint: %w", cerr)
		}
	}()
	cfg := m.Config()
	if err := validateSiglipMeta(meta, cfg); err != nil {
		return nil, fmt.Errorf("meta validation: %w", err)
	}
	pv, err := parseMetaFloat64Slice(meta, "pixel_values")
	if err != nil {
		return nil, err
	}
	h, w := cfg.ImageSize, cfg.ImageSize
	if shapeRaw, ok := meta.get("pixel_values_shape"); ok {
		var shape []int
		if err := json.Unmarshal(shapeRaw, &shape); err != nil {
			return nil, fmt.Errorf("meta.pixel_values_shape: %w", err)
		}
		if len(shape) != 4 || shape[0] != 1 || shape[1] != cfg.NumChannels {
			return nil, fmt.Errorf("meta.pixel_values_shape = %v, want [1, %d, H, W]", shape, cfg.NumChannels)
		}
		h, w = shape[2], shape[3]
	}

	out, err := m.Forward(pv, h, w)
	if err != nil {
		return nil, fmt.Errorf("siglip forward: %w", err)
	}
	return marshalVisionFields(specs, func(qty visionQuantity) (any, error) {
		switch qty {
		case vqtyEmbeddings:
			return flatten2DFloat64(out.Embeddings), nil
		case vqtyLastHiddenState:
			return flatten2DFloat64(out.LastHiddenState), nil
		case vqtyLastHiddenStateShape:
			return []int{1, len(out.LastHiddenState), cfg.HiddenSize}, nil
		case vqtyPoolerOutput:
			if out.PoolerOutput == nil {
				return nil, fmt.Errorf("checkpoint has no pooling head")
			}
			return out.PoolerOutput, nil
		case vqtyPoolerOutputShape:
			if out.PoolerOutput == nil {
				return nil, fmt.Errorf("checkpoint has no pooling head")
			}
			return []int{1, cfg.HiddenSize}, nil
		default:
			return nil, fmt.Errorf("quantity %q is not supported for siglip", qty)
		}
	})
}

func runVisionSiglip2(ckptDir string, meta orderedObject, in parsedVisionInputs, specs []visionEmitSpec) (_ orderedObject, err error) {
	if ckptDir == "" {
		return nil, fmt.Errorf("siglip2 requires -ckpt")
	}
	m, err := vision.LoadSiglip2(ckptDir)
	if err != nil {
		return nil, fmt.Errorf("load siglip2: %w", err)
	}
	defer func() {
		if cerr := m.Close(); cerr != nil && err == nil {
			err = fmt.Errorf("close checkpoint: %w", cerr)
		}
	}()
	cfg := m.Config()
	if err := validateSiglip2Meta(meta, cfg); err != nil {
		return nil, fmt.Errorf("meta validation: %w", err)
	}

	var needTiles, needBatched, needFloats bool
	for _, sp := range specs {
		switch sp.Quantity {
		case vqtyTiles:
			needTiles = true
		case vqtyBatchedMaxAbsDiff:
			needTiles = true
			needBatched = true
		case vqtyFloats:
			needFloats = true
		default:
			return nil, fmt.Errorf("quantity %q is not supported for siglip2", sp.Quantity)
		}
	}

	var outTiles orderedObject
	var batchedMaxDiff float64
	if needTiles {
		if !in.hasTiles {
			return nil, fmt.Errorf("siglip2 requires top-level tiles object in inputs file")
		}
		var inTiles orderedObject
		if err := json.Unmarshal(in.tilesRaw, &inTiles); err != nil {
			return nil, fmt.Errorf("tiles: %w", err)
		}
		if len(inTiles) == 0 {
			return nil, fmt.Errorf("tiles is empty")
		}

		type tileRun struct {
			name    string
			tileObj orderedObject
			gh, gw  int
			patches [][]float64
			out     *vision.SiglipOutput
		}
		runs := make([]tileRun, 0, len(inTiles))
		maxLen := 0
		for _, tf := range inTiles {
			var tobj orderedObject
			if err := json.Unmarshal(tf.Raw, &tobj); err != nil {
				return nil, fmt.Errorf("tiles.%s: %w", tf.Key, err)
			}
			if tobj.has("stages") {
				return nil, fmt.Errorf("tiles.%s: input tile must not already contain computed key %q", tf.Key, "stages")
			}
			gridRaw, ok := tobj.get("grid")
			if !ok {
				return nil, fmt.Errorf("tiles.%s: missing %q", tf.Key, "grid")
			}
			var grid [2]int
			if err := json.Unmarshal(gridRaw, &grid); err != nil {
				return nil, fmt.Errorf("tiles.%s.grid: %w", tf.Key, err)
			}
			patchRaw, ok := tobj.get("patches")
			if !ok {
				return nil, fmt.Errorf("tiles.%s: missing %q", tf.Key, "patches")
			}
			var flatPatches []float64
			if err := json.Unmarshal(patchRaw, &flatPatches); err != nil {
				return nil, fmt.Errorf("tiles.%s.patches: %w", tf.Key, err)
			}
			nValid := grid[0] * grid[1]
			patches, err := reshapeFlatFloat64(flatPatches, nValid, cfg.PatchInputDim)
			if err != nil {
				return nil, fmt.Errorf("tiles.%s.patches: %w", tf.Key, err)
			}
			out, err := m.Forward(patches, grid[0], grid[1], nil)
			if err != nil {
				return nil, fmt.Errorf("siglip2 forward tile %s: %w", tf.Key, err)
			}
			maxLen = max(maxLen, nValid)
			runs = append(runs, tileRun{
				name:    tf.Key,
				tileObj: tobj,
				gh:      grid[0],
				gw:      grid[1],
				patches: patches,
				out:     out,
			})
		}

		outTiles = make(orderedObject, 0, len(runs))
		for _, tr := range runs {
			stages := make(orderedObject, 0, len(tr.out.LayerStates)+2)
			embRaw, err := json.Marshal(flatten2DFloat64(tr.out.Embeddings))
			if err != nil {
				return nil, err
			}
			stages = append(stages, jsonField{Key: "embeddings", Raw: embRaw})
			for l, ls := range tr.out.LayerStates {
				lRaw, err := json.Marshal(flatten2DFloat64(ls))
				if err != nil {
					return nil, err
				}
				stages = append(stages, jsonField{Key: fmt.Sprintf("layer%d", l), Raw: lRaw})
			}
			lastRaw, err := json.Marshal(flatten2DFloat64(tr.out.LastHiddenState))
			if err != nil {
				return nil, err
			}
			stages = append(stages, jsonField{Key: "last", Raw: lastRaw})
			stagesRaw, err := json.Marshal(stages)
			if err != nil {
				return nil, err
			}
			tileOut := append(orderedObject(nil), tr.tileObj...)
			tileOut = append(tileOut, jsonField{Key: "stages", Raw: stagesRaw})
			tileRaw, err := json.Marshal(tileOut)
			if err != nil {
				return nil, err
			}
			outTiles = append(outTiles, jsonField{Key: tr.name, Raw: tileRaw})

			if needBatched {
				nValid := tr.gh * tr.gw
				padded := make([][]float64, maxLen)
				mask := make([]bool, maxLen)
				for i := range nValid {
					padded[i] = tr.patches[i]
					mask[i] = true
				}
				zeroPatch := make([]float64, cfg.PatchInputDim)
				for i := nValid; i < maxLen; i++ {
					padded[i] = zeroPatch
				}
				padOut, err := m.Forward(padded, tr.gh, tr.gw, mask)
				if err != nil {
					return nil, fmt.Errorf("siglip2 padded forward tile %s: %w", tr.name, err)
				}
				for i := range nValid {
					for d := range cfg.HiddenSize {
						batchedMaxDiff = max(batchedMaxDiff, math.Abs(padOut.LastHiddenState[i][d]-tr.out.LastHiddenState[i][d]))
					}
				}
			}
		}
	}

	var outFloats []orderedObject
	if needFloats {
		if !in.hasFloats {
			return nil, fmt.Errorf("-emit requests floats, but inputs file omits top-level floats")
		}
		floatSrc, err := parseMetaFloat64Slice(meta, "float_src")
		if err != nil {
			return nil, err
		}
		srcSizeRaw, ok := meta.get("float_src_size")
		if !ok {
			return nil, fmt.Errorf("meta missing required %q for floats", "float_src_size")
		}
		var srcSize [3]int
		if err := json.Unmarshal(srcSizeRaw, &srcSize); err != nil {
			return nil, fmt.Errorf("meta.float_src_size: %w", err)
		}
		if srcSize[0] <= 0 || srcSize[1] <= 0 || srcSize[2] <= 0 {
			return nil, fmt.Errorf("meta.float_src_size must be positive, got %v", srcSize)
		}
		if len(floatSrc) != srcSize[0]*srcSize[1]*srcSize[2] {
			return nil, fmt.Errorf("meta.float_src len %d != %d*%d*%d", len(floatSrc), srcSize[0], srcSize[1], srcSize[2])
		}
		var inFloats []orderedObject
		if err := json.Unmarshal(in.floatsRaw, &inFloats); err != nil {
			return nil, fmt.Errorf("floats: %w", err)
		}
		outFloats = make([]orderedObject, 0, len(inFloats))
		for i, fobj := range inFloats {
			if fobj.has("out") {
				return nil, fmt.Errorf("floats[%d]: input entry must not already contain %q", i, "out")
			}
			szRaw, ok := fobj.get("size")
			if !ok {
				return nil, fmt.Errorf("floats[%d]: missing %q", i, "size")
			}
			var sz [2]int
			if err := json.Unmarshal(szRaw, &sz); err != nil {
				return nil, fmt.Errorf("floats[%d].size: %w", i, err)
			}
			if sz[0] <= 0 || sz[1] <= 0 {
				return nil, fmt.Errorf("floats[%d].size must be positive, got %v", i, sz)
			}
			resized := vision.ResizeBilinearAA(floatSrc, srcSize[0], srcSize[1], srcSize[2], sz[0], sz[1])
			resRaw, err := json.Marshal(resized)
			if err != nil {
				return nil, err
			}
			entry := append(orderedObject(nil), fobj...)
			entry = append(entry, jsonField{Key: "out", Raw: resRaw})
			outFloats = append(outFloats, entry)
		}
	}

	return marshalVisionFields(specs, func(qty visionQuantity) (any, error) {
		switch qty {
		case vqtyTiles:
			return outTiles, nil
		case vqtyBatchedMaxAbsDiff:
			return batchedMaxDiff, nil
		case vqtyFloats:
			return outFloats, nil
		default:
			return nil, fmt.Errorf("quantity %q is not supported for siglip2", qty)
		}
	})
}

func runVisionPixtral(ckptDir string, meta orderedObject, specs []visionEmitSpec) (_ orderedObject, err error) {
	if ckptDir == "" {
		return nil, fmt.Errorf("pixtral requires -ckpt")
	}
	m, err := vision.LoadPixtral(ckptDir)
	if err != nil {
		return nil, fmt.Errorf("load pixtral: %w", err)
	}
	defer func() {
		if cerr := m.Close(); cerr != nil && err == nil {
			err = fmt.Errorf("close checkpoint: %w", cerr)
		}
	}()
	cfg := m.Config()

	sizesRaw, ok := meta.get("sizes")
	if !ok {
		return nil, fmt.Errorf("meta missing required %q", "sizes")
	}
	var sizes [][2]int
	if err := json.Unmarshal(sizesRaw, &sizes); err != nil {
		return nil, fmt.Errorf("meta.sizes: %w", err)
	}
	imagesRaw, ok := meta.get("images")
	if !ok {
		return nil, fmt.Errorf("meta missing required %q", "images")
	}
	var images [][]float64
	if err := json.Unmarshal(imagesRaw, &images); err != nil {
		return nil, fmt.Errorf("meta.images: %w", err)
	}
	if len(images) == 0 || len(images) != len(sizes) {
		return nil, fmt.Errorf("meta.images len (%d) must match meta.sizes len (%d) and be non-empty", len(images), len(sizes))
	}
	if err := validatePixtralMeta(meta, cfg, sizes); err != nil {
		return nil, fmt.Errorf("meta validation: %w", err)
	}

	imgs := make([]vision.PixtralImage, len(images))
	for i := range images {
		imgs[i] = vision.PixtralImage{
			Pixels: images[i],
			Height: sizes[i][0],
			Width:  sizes[i][1],
		}
	}
	out, err := m.Forward(imgs)
	if err != nil {
		return nil, fmt.Errorf("pixtral forward: %w", err)
	}

	var needAlone bool
	for _, sp := range specs {
		if sp.Quantity == vqtyAlone {
			needAlone = true
		}
	}
	var alone [][]float64
	if needAlone {
		alone = make([][]float64, len(imgs))
		for i, im := range imgs {
			aOut, err := m.Forward([]vision.PixtralImage{im})
			if err != nil {
				return nil, fmt.Errorf("pixtral forward alone[%d]: %w", i, err)
			}
			alone[i] = flatten2DFloat64(aOut.LastHiddenState)
		}
	}

	return marshalVisionFields(specs, func(qty visionQuantity) (any, error) {
		switch qty {
		case vqtyGrids:
			return out.Grids, nil
		case vqtyStages:
			stages := make(orderedObject, 0, len(out.LayerStates)+2)
			convRaw, err := json.Marshal(flatten2DFloat64(out.Conv))
			if err != nil {
				return nil, err
			}
			stages = append(stages, jsonField{Key: "s_conv", Raw: convRaw})
			lnRaw, err := json.Marshal(flatten2DFloat64(out.LNPre))
			if err != nil {
				return nil, err
			}
			stages = append(stages, jsonField{Key: "s_lnpre", Raw: lnRaw})
			for i, ls := range out.LayerStates {
				lRaw, err := json.Marshal(flatten2DFloat64(ls))
				if err != nil {
					return nil, err
				}
				stages = append(stages, jsonField{Key: fmt.Sprintf("s_layer%d", i), Raw: lRaw})
			}
			return stages, nil
		case vqtyAlone:
			return alone, nil
		case vqtyLastHiddenState:
			return flatten2DFloat64(out.LastHiddenState), nil
		default:
			return nil, fmt.Errorf("quantity %q is not supported for pixtral", qty)
		}
	})
}

func runVisionPixtralProjector(ckptDir string, meta orderedObject, specs []visionEmitSpec) (_ orderedObject, err error) {
	p, err := loadPixtralProjectorForCLI(ckptDir, meta)
	if err != nil {
		return nil, fmt.Errorf("load pixtral projector: %w", err)
	}
	defer func() {
		if cerr := p.Close(); cerr != nil && err == nil {
			err = fmt.Errorf("close checkpoint: %w", cerr)
		}
	}()
	cfg := p.Config()
	if err := validatePixtralProjectorMeta(meta, cfg); err != nil {
		return nil, fmt.Errorf("meta validation: %w", err)
	}

	gridsRaw, ok := meta.get("grids")
	if !ok {
		return nil, fmt.Errorf("meta missing required %q", "grids")
	}
	var grids [][2]int
	if err := json.Unmarshal(gridsRaw, &grids); err != nil {
		return nil, fmt.Errorf("meta.grids: %w", err)
	}
	flatIn, err := parseMetaFloat64Slice(meta, "input")
	if err != nil {
		return nil, err
	}
	totalToks := 0
	for _, g := range grids {
		totalToks += g[0] * g[1]
	}
	feats, err := reshapeFlatFloat64(flatIn, totalToks, cfg.VisionHiddenSize)
	if err != nil {
		return nil, fmt.Errorf("meta.input: %w", err)
	}
	out, err := p.Forward(feats, grids)
	if err != nil {
		return nil, fmt.Errorf("pixtral projector forward: %w", err)
	}
	return marshalVisionFields(specs, func(qty visionQuantity) (any, error) {
		switch qty {
		case vqtyOutput:
			return flatten2DFloat64(out), nil
		default:
			return nil, fmt.Errorf("quantity %q is not supported for pixtral_projector", qty)
		}
	})
}

func runVisionLFM2VLProjector(ckptDir string, meta orderedObject, in parsedVisionInputs, specs []visionEmitSpec) (_ orderedObject, err error) {
	p, err := loadLFM2VLProjectorForCLI(ckptDir, meta)
	if err != nil {
		return nil, fmt.Errorf("load lfm2vl projector: %w", err)
	}
	defer func() {
		if cerr := p.Close(); cerr != nil && err == nil {
			err = fmt.Errorf("close checkpoint: %w", cerr)
		}
	}()
	cfg := p.Config()
	if err := validateLFM2VLProjectorMeta(meta, cfg); err != nil {
		return nil, fmt.Errorf("meta validation: %w", err)
	}
	if !in.hasTiles {
		return nil, fmt.Errorf("lfm2vl_projector requires top-level tiles array in inputs file")
	}
	var inTiles []orderedObject
	if err := json.Unmarshal(in.tilesRaw, &inTiles); err != nil {
		return nil, fmt.Errorf("tiles: %w", err)
	}
	if len(inTiles) == 0 {
		return nil, fmt.Errorf("tiles is empty")
	}

	outTiles := make([]orderedObject, 0, len(inTiles))
	for i, tobj := range inTiles {
		if tobj.has("output") {
			return nil, fmt.Errorf("tiles[%d]: input tile must not already contain computed key %q", i, "output")
		}
		gridRaw, ok := tobj.get("grid")
		if !ok {
			return nil, fmt.Errorf("tiles[%d]: missing %q", i, "grid")
		}
		var grid [2]int
		if err := json.Unmarshal(gridRaw, &grid); err != nil {
			return nil, fmt.Errorf("tiles[%d].grid: %w", i, err)
		}
		inRaw, ok := tobj.get("input")
		if !ok {
			return nil, fmt.Errorf("tiles[%d]: missing %q", i, "input")
		}
		var flatIn []float64
		if err := json.Unmarshal(inRaw, &flatIn); err != nil {
			return nil, fmt.Errorf("tiles[%d].input: %w", i, err)
		}
		feats, err := reshapeFlatFloat64(flatIn, grid[0]*grid[1], cfg.VisionHiddenSize)
		if err != nil {
			return nil, fmt.Errorf("tiles[%d].input: %w", i, err)
		}
		out, err := p.Forward(feats, grid[0], grid[1])
		if err != nil {
			return nil, fmt.Errorf("lfm2vl projector forward tile %d: %w", i, err)
		}
		outRaw, err := json.Marshal(flatten2DFloat64(out))
		if err != nil {
			return nil, err
		}
		entry := append(orderedObject(nil), tobj...)
		entry = append(entry, jsonField{Key: "output", Raw: outRaw})
		outTiles = append(outTiles, entry)
	}

	return marshalVisionFields(specs, func(qty visionQuantity) (any, error) {
		switch qty {
		case vqtyTiles:
			return outTiles, nil
		default:
			return nil, fmt.Errorf("quantity %q is not supported for lfm2vl_projector", qty)
		}
	})
}

func runVisionQwen25VL(ckptDir string, meta orderedObject, gridField string, specs []visionEmitSpec) (_ orderedObject, err error) {
	if ckptDir == "" {
		return nil, fmt.Errorf("qwen2_5_vl requires -ckpt")
	}
	m, err := vision.LoadQwen25VL(ckptDir)
	if err != nil {
		return nil, fmt.Errorf("load qwen2_5_vl: %w", err)
	}
	defer func() {
		if cerr := m.Close(); cerr != nil && err == nil {
			err = fmt.Errorf("close checkpoint: %w", cerr)
		}
	}()
	cfg := m.Config()
	grids, err := parseMetaGridTHW(meta, gridField)
	if err != nil {
		return nil, err
	}
	nPatches := sumGridPatches(grids)
	nMerged := nPatches / (cfg.SpatialMergeSize * cfg.SpatialMergeSize)
	if err := validateQwen25VLMeta(meta, cfg, nPatches, nMerged); err != nil {
		return nil, fmt.Errorf("meta validation: %w", err)
	}
	flatPV, err := parseMetaFloat64Slice(meta, "pixel_values")
	if err != nil {
		return nil, err
	}
	if shapeRaw, ok := meta.get("pixel_values_shape"); ok {
		var shape []int
		if err := json.Unmarshal(shapeRaw, &shape); err != nil {
			return nil, fmt.Errorf("meta.pixel_values_shape: %w", err)
		}
		if len(shape) != 2 || shape[0] != nPatches || shape[1] != cfg.PatchInputDim {
			return nil, fmt.Errorf("meta.pixel_values_shape = %v, want [%d, %d]", shape, nPatches, cfg.PatchInputDim)
		}
	}
	pixels, err := reshapeFlatFloat64(flatPV, nPatches, cfg.PatchInputDim)
	if err != nil {
		return nil, fmt.Errorf("meta.pixel_values: %w", err)
	}

	out, err := m.Forward(pixels, grids)
	if err != nil {
		return nil, fmt.Errorf("qwen2_5_vl forward: %w", err)
	}
	return marshalVisionFields(specs, func(qty visionQuantity) (any, error) {
		switch qty {
		case vqtyLastHiddenState:
			return flatten2DFloat64(out.LastHiddenState), nil
		case vqtyLastHiddenStateShape:
			return []int{len(out.LastHiddenState), cfg.HiddenSize}, nil
		case vqtyPoolerOutput:
			return flatten2DFloat64(out.PoolerOutput), nil
		case vqtyPoolerOutputShape:
			return []int{len(out.PoolerOutput), cfg.OutHiddenSize}, nil
		default:
			return nil, fmt.Errorf("quantity %q is not supported for qwen2_5_vl", qty)
		}
	})
}

func runVisionQwen3VL(ckptDir string, meta orderedObject, gridField string, specs []visionEmitSpec) (_ orderedObject, err error) {
	if ckptDir == "" {
		return nil, fmt.Errorf("qwen3_vl requires -ckpt")
	}
	m, err := vision.LoadQwen3VL(ckptDir)
	if err != nil {
		return nil, fmt.Errorf("load qwen3_vl: %w", err)
	}
	defer func() {
		if cerr := m.Close(); cerr != nil && err == nil {
			err = fmt.Errorf("close checkpoint: %w", cerr)
		}
	}()
	cfg := m.Config()
	grids, err := parseMetaGridTHW(meta, gridField)
	if err != nil {
		return nil, err
	}
	nPatches := sumGridPatches(grids)
	nMerged := nPatches / (cfg.SpatialMergeSize * cfg.SpatialMergeSize)
	if err := validateQwen3VLMeta(meta, cfg, nPatches, nMerged); err != nil {
		return nil, fmt.Errorf("meta validation: %w", err)
	}
	flatPV, err := parseMetaFloat64Slice(meta, "pixel_values")
	if err != nil {
		return nil, err
	}
	pixels, err := reshapeFlatFloat64(flatPV, nPatches, cfg.PatchInputDim)
	if err != nil {
		return nil, fmt.Errorf("meta.pixel_values: %w", err)
	}

	out, err := m.Forward(pixels, grids)
	if err != nil {
		return nil, fmt.Errorf("qwen3_vl forward: %w", err)
	}
	return marshalVisionFields(specs, func(qty visionQuantity) (any, error) {
		switch qty {
		case vqtyEmbeddings:
			return flatten2DFloat64(out.Embeddings), nil
		case vqtyLastHiddenState:
			return flatten2DFloat64(out.LastHiddenState), nil
		case vqtyLastHiddenStateShape:
			return []int{len(out.LastHiddenState), cfg.HiddenSize}, nil
		case vqtyPoolerOutput:
			return flatten2DFloat64(out.PoolerOutput), nil
		case vqtyPoolerOutputShape:
			return []int{len(out.PoolerOutput), cfg.OutHiddenSize}, nil
		case vqtyDeepstack:
			ds := make([][]float64, len(out.DeepstackFeatures))
			for i, f := range out.DeepstackFeatures {
				ds[i] = flatten2DFloat64(f)
			}
			return ds, nil
		case vqtyInterpIndices:
			return flattenQuadsInt(out.InterpIndices), nil
		case vqtyInterpWeights:
			return flattenQuadsFloat64(out.InterpWeights), nil
		case vqtyPosIDs:
			return flattenPairsInt(out.PosIDs), nil
		default:
			return nil, fmt.Errorf("quantity %q is not supported for qwen3_vl", qty)
		}
	})
}

func runVisionGlmOcr(ckptDir string, meta orderedObject, gridField string, specs []visionEmitSpec) (_ orderedObject, err error) {
	if ckptDir == "" {
		return nil, fmt.Errorf("glm_ocr requires -ckpt")
	}
	m, err := vision.LoadGlmOcr(ckptDir)
	if err != nil {
		return nil, fmt.Errorf("load glm_ocr: %w", err)
	}
	defer func() {
		if cerr := m.Close(); cerr != nil && err == nil {
			err = fmt.Errorf("close checkpoint: %w", cerr)
		}
	}()
	cfg := m.Config()
	grids, err := parseMetaGridTHW(meta, gridField)
	if err != nil {
		return nil, err
	}
	nPatches := sumGridPatches(grids)
	nMerged := nPatches / (cfg.SpatialMergeSize * cfg.SpatialMergeSize)
	if err := validateGlmOcrMeta(meta, cfg, nPatches, nMerged); err != nil {
		return nil, fmt.Errorf("meta validation: %w", err)
	}
	flatPV, err := parseMetaFloat64Slice(meta, "pixel_values")
	if err != nil {
		return nil, err
	}
	pixels, err := reshapeFlatFloat64(flatPV, nPatches, cfg.PatchInputDim)
	if err != nil {
		return nil, fmt.Errorf("meta.pixel_values: %w", err)
	}

	out, err := m.Forward(pixels, grids)
	if err != nil {
		return nil, fmt.Errorf("glm_ocr forward: %w", err)
	}
	return marshalVisionFields(specs, func(qty visionQuantity) (any, error) {
		switch qty {
		case vqtyEmbeddings:
			return flatten2DFloat64(out.PatchEmbed), nil
		case vqtyPostLayerNorm:
			return flatten2DFloat64(out.PostLayerNorm), nil
		case vqtyLastHiddenState:
			return flatten2DFloat64(out.LastHiddenState), nil
		case vqtyLastHiddenStateShape:
			return []int{len(out.LastHiddenState), cfg.OutHiddenSize}, nil
		case vqtyPoolerOutput:
			return flatten2DFloat64(out.PoolerOutput), nil
		case vqtyPoolerOutputShape:
			return []int{len(out.PoolerOutput), cfg.OutHiddenSize}, nil
		case vqtyPosIDs:
			return flattenPairsInt(out.PosIDs), nil
		default:
			return nil, fmt.Errorf("quantity %q is not supported for glm_ocr", qty)
		}
	})
}

func runVisionGemma4(ckptDir string, meta orderedObject, specs []visionEmitSpec) (_ orderedObject, err error) {
	if ckptDir == "" {
		return nil, fmt.Errorf("gemma4 requires -ckpt")
	}
	m, err := vision.LoadGemma4Vision(ckptDir)
	if err != nil {
		return nil, fmt.Errorf("load gemma4 vision: %w", err)
	}
	defer func() {
		if cerr := m.Close(); cerr != nil && err == nil {
			err = fmt.Errorf("close checkpoint: %w", cerr)
		}
	}()
	cfg := m.Config()

	flatPatches, err := parseMetaFloat64Slice(meta, "patches")
	if err != nil {
		return nil, err
	}
	if len(flatPatches) == 0 || len(flatPatches)%cfg.PatchInputDim != 0 {
		return nil, fmt.Errorf("meta.patches len %d not a positive multiple of patch_input_dim %d", len(flatPatches), cfg.PatchInputDim)
	}
	numPatches := len(flatPatches) / cfg.PatchInputDim
	if shapeRaw, ok := meta.get("patches_shape"); ok {
		var shape []int
		if err := json.Unmarshal(shapeRaw, &shape); err != nil {
			return nil, fmt.Errorf("meta.patches_shape: %w", err)
		}
		switch len(shape) {
		case 3:
			if shape[0] != 1 || shape[1] != numPatches || shape[2] != cfg.PatchInputDim {
				return nil, fmt.Errorf("meta.patches_shape = %v, want [1, %d, %d]", shape, numPatches, cfg.PatchInputDim)
			}
		case 2:
			if shape[0] != numPatches || shape[1] != cfg.PatchInputDim {
				return nil, fmt.Errorf("meta.patches_shape = %v, want [%d, %d]", shape, numPatches, cfg.PatchInputDim)
			}
		default:
			return nil, fmt.Errorf("meta.patches_shape = %v, want 2D or 3D shape", shape)
		}
	}
	if err := validateGemma4VisionMeta(meta, cfg, numPatches); err != nil {
		return nil, fmt.Errorf("meta validation: %w", err)
	}

	posRaw, ok := meta.get("position_ids")
	if !ok {
		return nil, fmt.Errorf("meta missing required %q", "position_ids")
	}
	var flatPos []int
	if err := json.Unmarshal(posRaw, &flatPos); err != nil {
		return nil, fmt.Errorf("meta.position_ids: %w", err)
	}
	if len(flatPos) != 2*numPatches {
		return nil, fmt.Errorf("meta.position_ids len %d != 2*%d", len(flatPos), numPatches)
	}
	if shapeRaw, ok := meta.get("position_ids_shape"); ok {
		var shape []int
		if err := json.Unmarshal(shapeRaw, &shape); err != nil {
			return nil, fmt.Errorf("meta.position_ids_shape: %w", err)
		}
		switch len(shape) {
		case 3:
			if shape[0] != 1 || shape[1] != numPatches || shape[2] != 2 {
				return nil, fmt.Errorf("meta.position_ids_shape = %v, want [1, %d, 2]", shape, numPatches)
			}
		case 2:
			if shape[0] != numPatches || shape[1] != 2 {
				return nil, fmt.Errorf("meta.position_ids_shape = %v, want [%d, 2]", shape, numPatches)
			}
		default:
			return nil, fmt.Errorf("meta.position_ids_shape = %v, want 2D or 3D shape", shape)
		}
	}

	patches, err := reshapeFlatFloat64(flatPatches, numPatches, cfg.PatchInputDim)
	if err != nil {
		return nil, err
	}
	posIDs := make([][2]int, numPatches)
	for i := range numPatches {
		posIDs[i] = [2]int{flatPos[2*i], flatPos[2*i+1]}
	}

	out, err := m.Forward(patches, posIDs)
	if err != nil {
		return nil, fmt.Errorf("gemma4 vision forward: %w", err)
	}
	return marshalVisionFields(specs, func(qty visionQuantity) (any, error) {
		switch qty {
		case vqtyLastHiddenState:
			return flatten2DFloat64(out.LastHiddenState), nil
		case vqtyLastHiddenStateShape:
			return []int{len(out.LastHiddenState), cfg.HiddenSize}, nil
		case vqtyProjected:
			if out.Projected == nil {
				return nil, fmt.Errorf("checkpoint has no embed_vision projection")
			}
			return flatten2DFloat64(out.Projected), nil
		case vqtyProjectedShape:
			if out.Projected == nil {
				return nil, fmt.Errorf("checkpoint has no embed_vision projection")
			}
			return []int{len(out.Projected), cfg.TextHiddenSize}, nil
		default:
			return nil, fmt.Errorf("quantity %q is not supported for gemma4", qty)
		}
	})
}
