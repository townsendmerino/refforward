package main

import (
	"bytes"
	"encoding/json"
	"fmt"
	"math"
	"strings"

	"github.com/townsendmerino/refforward/config"
	"github.com/townsendmerino/refforward/forward"
)

// emitQuantity identifies a computed quantity emitted per case by `refforward encode`.
type emitQuantity string

const (
	qtyLen           emitQuantity = "len"
	qtyHidden        emitQuantity = "hidden"
	qtyPooled        emitQuantity = "pooled"
	qtyPooledRaw     emitQuantity = "pooled_raw"
	qtyPooledL2      emitQuantity = "pooled_l2"
	qtyPooledNorm    emitQuantity = "pooled_norm"
	qtyCLSRaw        emitQuantity = "cls_raw"
	qtyCLSL2         emitQuantity = "cls_l2"
	qtyCLSNorm       emitQuantity = "cls_norm"
	qtyMeanRaw       emitQuantity = "mean_raw"
	qtyMeanL2        emitQuantity = "mean_l2"
	qtyMeanNorm      emitQuantity = "mean_norm"
	qtyScore         emitQuantity = "score"
	qtySPLADETerms   emitQuantity = "splade_terms"
	qtySPLADEWeights emitQuantity = "splade_weights"
)

var validEmitQuantities = map[emitQuantity]bool{
	qtyLen:           true,
	qtyHidden:        true,
	qtyPooled:        true,
	qtyPooledRaw:     true,
	qtyPooledL2:      true,
	qtyPooledNorm:    true,
	qtyCLSRaw:        true,
	qtyCLSL2:         true,
	qtyCLSNorm:       true,
	qtyMeanRaw:       true,
	qtyMeanL2:        true,
	qtyMeanNorm:      true,
	qtyScore:         true,
	qtySPLADETerms:   true,
	qtySPLADEWeights: true,
}

// emitSpec maps one output JSON field name to the quantity to compute for it.
type emitSpec struct {
	Name     string
	Quantity emitQuantity
}

// parseEmitSpec parses a comma-separated list of name=quantity pairs for -emit.
func parseEmitSpec(s string) ([]emitSpec, error) {
	if strings.TrimSpace(s) == "" {
		return nil, fmt.Errorf("-emit must specify at least one name=quantity pair")
	}
	seen := make(map[string]bool)
	var specs []emitSpec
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
		qty := emitQuantity(strings.TrimSpace(rawQty))
		if name == "" {
			return nil, fmt.Errorf("empty field name in -emit entry %q", part)
		}
		if qty == "" {
			return nil, fmt.Errorf("empty quantity in -emit entry %q", part)
		}
		if seen[name] {
			return nil, fmt.Errorf("duplicate field name %q in -emit", name)
		}
		if !validEmitQuantities[qty] {
			return nil, fmt.Errorf("unknown -emit quantity %q for field %q", qty, name)
		}
		seen[name] = true
		specs = append(specs, emitSpec{Name: name, Quantity: qty})
	}
	return specs, nil
}

func encodeCase(enc *forward.Encoder, cfg config.Encoder, idx int, inCase orderedObject, idsField string, specs []emitSpec) (orderedObject, int, error) {
	idsRaw, ok := inCase.get(idsField)
	if !ok {
		return nil, 0, fmt.Errorf("case %d: missing %q", idx, idsField)
	}
	var ids []int
	if err := json.Unmarshal(idsRaw, &ids); err != nil {
		return nil, 0, fmt.Errorf("case %d: parse %q: %w", idx, idsField, err)
	}
	if len(ids) == 0 {
		return nil, 0, fmt.Errorf("case %d: %q is empty", idx, idsField)
	}

	var tokenTypeIDs []int
	if ttRaw, ok := inCase.get("token_type_ids"); ok && !bytes.Equal(bytes.TrimSpace(ttRaw), []byte("null")) {
		if err := json.Unmarshal(ttRaw, &tokenTypeIDs); err != nil {
			return nil, 0, fmt.Errorf("case %d: parse token_type_ids: %w", idx, err)
		}
		if len(tokenTypeIDs) != len(ids) {
			return nil, 0, fmt.Errorf("case %d: token_type_ids length (%d) != %s length (%d)", idx, len(tokenTypeIDs), idsField, len(ids))
		}
	}

	for _, sp := range specs {
		if inCase.has(sp.Name) {
			return nil, 0, fmt.Errorf("case %d: emitted field %q collides with input field", idx, sp.Name)
		}
	}

	var needHidden, needScore, needSPLADE bool
	for _, sp := range specs {
		switch sp.Quantity {
		case qtyHidden, qtyPooled, qtyPooledRaw, qtyPooledL2, qtyPooledNorm,
			qtyCLSRaw, qtyCLSL2, qtyCLSNorm, qtyMeanRaw, qtyMeanL2, qtyMeanNorm:
			needHidden = true
		case qtyScore:
			needScore = true
		case qtySPLADETerms, qtySPLADEWeights:
			needSPLADE = true
		}
	}

	var (
		hidden        [][]float64
		score         []float64
		spladeTerms   []int
		spladeWeights []float64
		err           error
	)
	if needHidden {
		hidden, err = enc.HiddenStatesWithTokenTypes(ids, tokenTypeIDs)
		if err != nil {
			return nil, 0, fmt.Errorf("case %d: %w", idx, err)
		}
	}
	if needScore {
		score, err = enc.Classify(ids, tokenTypeIDs)
		if err != nil {
			return nil, 0, fmt.Errorf("case %d: %w", idx, err)
		}
	}
	if needSPLADE {
		if tokenTypeIDs != nil {
			return nil, 0, fmt.Errorf("case %d: token_type_ids is not supported with SPLADE quantities", idx)
		}
		spladeTerms, spladeWeights, err = enc.SPLADE(ids)
		if err != nil {
			return nil, 0, fmt.Errorf("case %d: %w", idx, err)
		}
		if spladeTerms == nil {
			spladeTerms = []int{}
		}
		if spladeWeights == nil {
			spladeWeights = []float64{}
		}
	}

	outCase := make(orderedObject, 0, len(inCase)+len(specs))
	outCase = append(outCase, inCase...)

	for _, sp := range specs {
		var val any
		switch sp.Quantity {
		case qtyLen:
			val = len(ids)
		case qtyHidden:
			val = flattenHidden(hidden, cfg.OutputDim())
		case qtyPooled:
			val, err = forward.PoolHiddenStates(hidden, cfg.Pooling, cfg.Normalize)
		case qtyPooledRaw:
			val, err = forward.PoolHiddenStates(hidden, cfg.Pooling, false)
		case qtyPooledL2:
			val, err = forward.PoolHiddenStates(hidden, cfg.Pooling, true)
		case qtyPooledNorm:
			var v []float64
			v, err = forward.PoolHiddenStates(hidden, cfg.Pooling, false)
			if err == nil {
				val = l2Norm(v)
			}
		case qtyCLSRaw:
			val, err = forward.PoolHiddenStates(hidden, config.PoolCLS, false)
		case qtyCLSL2:
			val, err = forward.PoolHiddenStates(hidden, config.PoolCLS, true)
		case qtyCLSNorm:
			var v []float64
			v, err = forward.PoolHiddenStates(hidden, config.PoolCLS, false)
			if err == nil {
				val = l2Norm(v)
			}
		case qtyMeanRaw:
			val, err = forward.PoolHiddenStates(hidden, config.PoolMean, false)
		case qtyMeanL2:
			val, err = forward.PoolHiddenStates(hidden, config.PoolMean, true)
		case qtyMeanNorm:
			var v []float64
			v, err = forward.PoolHiddenStates(hidden, config.PoolMean, false)
			if err == nil {
				val = l2Norm(v)
			}
		case qtyScore:
			val = score
		case qtySPLADETerms:
			val = spladeTerms
		case qtySPLADEWeights:
			val = spladeWeights
		}
		if err != nil {
			return nil, 0, fmt.Errorf("case %d (%s=%s): %w", idx, sp.Name, sp.Quantity, err)
		}
		rawVal, err := json.Marshal(val)
		if err != nil {
			return nil, 0, fmt.Errorf("case %d: marshal %s: %w", idx, sp.Name, err)
		}
		outCase = append(outCase, jsonField{Key: sp.Name, Raw: rawVal})
	}
	return outCase, len(ids), nil
}

func flattenHidden(hidden [][]float64, hiddenSize int) []float64 {
	flat := make([]float64, 0, len(hidden)*hiddenSize)
	for _, row := range hidden {
		flat = append(flat, row...)
	}
	return flat
}

// l2Norm returns ||v||_2 without FMA fusion so results are bit-identical across architectures.
func l2Norm(v []float64) float64 {
	var sum float64
	for _, x := range v {
		sum += float64(x * x)
	}
	return math.Sqrt(sum)
}
