package main

import (
	"fmt"
	"strings"
)

// visionKind identifies which vision tower or multimodal projector architecture
// `refforward vision` loads and runs.
type visionKind string

const (
	vkindSiglip           visionKind = "siglip"
	vkindSiglip2          visionKind = "siglip2"
	vkindPixtral          visionKind = "pixtral"
	vkindPixtralProjector visionKind = "pixtral_projector"
	vkindLFM2VLProjector  visionKind = "lfm2vl_projector"
	vkindQwen25VL         visionKind = "qwen2_5_vl"
	vkindQwen3VL          visionKind = "qwen3_vl"
	vkindGlmOcr           visionKind = "glm_ocr"
	vkindGemma4           visionKind = "gemma4"
)

var validVisionKinds = map[visionKind]bool{
	vkindSiglip:           true,
	vkindSiglip2:          true,
	vkindPixtral:          true,
	vkindPixtralProjector: true,
	vkindLFM2VLProjector:  true,
	vkindQwen25VL:         true,
	vkindQwen3VL:          true,
	vkindGlmOcr:           true,
	vkindGemma4:           true,
}

// visionQuantity identifies a computed quantity emitted by `refforward vision`.
type visionQuantity string

const (
	vqtyEmbeddings           visionQuantity = "embeddings"
	vqtyPostLayerNorm        visionQuantity = "post_layernorm"
	vqtyLastHiddenState      visionQuantity = "last_hidden_state"
	vqtyLastHiddenStateShape visionQuantity = "last_hidden_state_shape"
	vqtyPoolerOutput         visionQuantity = "pooler_output"
	vqtyPoolerOutputShape    visionQuantity = "pooler_output_shape"
	vqtyProjected            visionQuantity = "projected"
	vqtyProjectedShape       visionQuantity = "projected_shape"
	vqtyDeepstack            visionQuantity = "deepstack"
	vqtyInterpIndices        visionQuantity = "interp_indices"
	vqtyInterpWeights        visionQuantity = "interp_weights"
	vqtyPosIDs               visionQuantity = "pos_ids"
	vqtyGrids                visionQuantity = "grids"
	vqtyStages               visionQuantity = "stages"
	vqtyAlone                visionQuantity = "alone"
	vqtyOutput               visionQuantity = "output"
	vqtyTiles                visionQuantity = "tiles"
	vqtyBatchedMaxAbsDiff    visionQuantity = "batched_max_abs_diff"
	vqtyFloats               visionQuantity = "floats"
)

var validVisionQuantities = map[visionQuantity]bool{
	vqtyEmbeddings:           true,
	vqtyPostLayerNorm:        true,
	vqtyLastHiddenState:      true,
	vqtyLastHiddenStateShape: true,
	vqtyPoolerOutput:         true,
	vqtyPoolerOutputShape:    true,
	vqtyProjected:            true,
	vqtyProjectedShape:       true,
	vqtyDeepstack:            true,
	vqtyInterpIndices:        true,
	vqtyInterpWeights:        true,
	vqtyPosIDs:               true,
	vqtyGrids:                true,
	vqtyStages:               true,
	vqtyAlone:                true,
	vqtyOutput:               true,
	vqtyTiles:                true,
	vqtyBatchedMaxAbsDiff:    true,
	vqtyFloats:               true,
}

func defaultVisionEmit(kind visionKind) string {
	switch kind {
	case vkindSiglip:
		return "last_hidden_state_shape=last_hidden_state_shape,last_hidden_state=last_hidden_state"
	case vkindSiglip2:
		return "tiles=tiles,batched_max_abs_diff=batched_max_abs_diff"
	case vkindPixtral:
		return "stages=stages,alone=alone"
	case vkindPixtralProjector:
		return "output=output"
	case vkindLFM2VLProjector:
		return "tiles=tiles"
	case vkindQwen25VL:
		return "vit_hidden_shape=last_hidden_state_shape,vit_hidden=last_hidden_state,image_features_shape=pooler_output_shape,image_features=pooler_output"
	case vkindQwen3VL:
		return "merged=pooler_output,deepstack=deepstack"
	case vkindGlmOcr:
		return "s1=embeddings,s2=post_layernorm,s3=last_hidden_state,s4=pooler_output,pos_ids=pos_ids"
	case vkindGemma4:
		return "pooled_shape=last_hidden_state_shape,pooled=last_hidden_state,projected_shape=projected_shape,projected=projected"
	default:
		return ""
	}
}

// visionEmitSpec maps one output JSON field name to the vision quantity to compute.
type visionEmitSpec struct {
	Name     string
	Quantity visionQuantity
}

// parseVisionEmitSpec parses a comma-separated list of name=quantity pairs for `vision -emit`.
func parseVisionEmitSpec(s string) ([]visionEmitSpec, error) {
	if strings.TrimSpace(s) == "" {
		return nil, fmt.Errorf("-emit must specify at least one name=quantity pair")
	}
	seen := make(map[string]bool)
	var specs []visionEmitSpec
	for part := range strings.SplitSeq(s, ",") {
		part = strings.TrimSpace(part)
		if part == "" {
			return nil, fmt.Errorf("empty entry in -emit %q", s)
		}
		name, rawQty, ok := strings.Cut(part, "=")
		if !ok {
			return nil, fmt.Errorf("invalid -emit entry %q: expected name=quantity", part)
		}
		name = strings.TrimSpace(name)
		qty := visionQuantity(strings.TrimSpace(rawQty))
		if name == "" {
			return nil, fmt.Errorf("empty field name in -emit entry %q", part)
		}
		if qty == "" {
			return nil, fmt.Errorf("empty quantity in -emit entry %q", part)
		}
		if seen[name] {
			return nil, fmt.Errorf("duplicate field name %q in -emit", name)
		}
		if !validVisionQuantities[qty] {
			return nil, fmt.Errorf("unknown -emit quantity %q for field %q", qty, name)
		}
		seen[name] = true
		specs = append(specs, visionEmitSpec{Name: name, Quantity: qty})
	}
	return specs, nil
}

func flatten2DFloat64(rows [][]float64) []float64 {
	total := 0
	for _, r := range rows {
		total += len(r)
	}
	out := make([]float64, 0, total)
	for _, r := range rows {
		out = append(out, r...)
	}
	return out
}

func reshapeFlatFloat64(flat []float64, rows, cols int) ([][]float64, error) {
	if rows <= 0 || cols <= 0 {
		return nil, fmt.Errorf("invalid matrix shape [%d, %d]", rows, cols)
	}
	if len(flat) != rows*cols {
		return nil, fmt.Errorf("flat tensor len %d != %d*%d (%d)", len(flat), rows, cols, rows*cols)
	}
	out := make([][]float64, rows)
	for i := range rows {
		out[i] = flat[i*cols : (i+1)*cols]
	}
	return out, nil
}

func flattenPairsInt(pairs [][2]int) []int {
	out := make([]int, 0, len(pairs)*2)
	for _, p := range pairs {
		out = append(out, p[0], p[1])
	}
	return out
}

func flattenQuadsInt(quads [][4]int) []int {
	out := make([]int, 0, len(quads)*4)
	for _, q := range quads {
		out = append(out, q[:]...)
	}
	return out
}

func flattenQuadsFloat64(quads [][4]float64) []float64 {
	out := make([]float64, 0, len(quads)*4)
	for _, q := range quads {
		out = append(out, q[:]...)
	}
	return out
}
