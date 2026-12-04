package main

import (
	"fmt"
	"math"
	"strings"
)

// headKind identifies an auxiliary head or speculative drafter family handled
// by `refforward head`.
type headKind string

const (
	hkindDFlash headKind = "dflash"
	hkindDSpark headKind = "dspark"
	hkindClef   headKind = "clef"
	hkindJEV    headKind = "jev"
)

var validHeadKinds = map[headKind]bool{
	hkindDFlash: true,
	hkindDSpark: true,
	hkindClef:   true,
	hkindJEV:    true,
}

// headQuantity identifies a computed per-item quantity emitted by `refforward head`.
type headQuantity string

const (
	hqtyLogits                 headQuantity = "logits"
	hqtyProbs                  headQuantity = "probs"
	hqtyNTokens                headQuantity = "n_tokens"
	hqtyTemperature            headQuantity = "temperature"
	hqtyTensors                headQuantity = "tensors"
	hqtyDraftedIDs             headQuantity = "drafted_ids"
	hqtyDraftLogitsTopK        headQuantity = "draft_logits_topk"
	hqtyDraftLogitsPos0First64 headQuantity = "draft_logits_pos0_first64"
	hqtyConfidenceLogits       headQuantity = "confidence_logits"
	hqtyMarkovTopK             headQuantity = "markov_topk"
	hqtyBaseLogitsPos0First64  headQuantity = "base_logits_pos0_first64"
)

var allowedHeadQuantities = map[headKind]map[headQuantity]bool{
	hkindClef: {
		hqtyLogits:  true,
		hqtyProbs:   true,
		hqtyNTokens: true,
	},
	hkindJEV: {
		hqtyLogits:      true,
		hqtyProbs:       true,
		hqtyTemperature: true,
	},
	hkindDFlash: {
		hqtyTensors:                true,
		hqtyDraftedIDs:             true,
		hqtyDraftLogitsTopK:        true,
		hqtyDraftLogitsPos0First64: true,
	},
	hkindDSpark: {
		hqtyTensors:               true,
		hqtyDraftedIDs:            true,
		hqtyConfidenceLogits:      true,
		hqtyMarkovTopK:            true,
		hqtyBaseLogitsPos0First64: true,
	},
}

// reservedHeadComputedKeys lists item/case/trace keys that represent computed
// head outputs for each kind. Keeping them in the inputs file as passthrough
// fields is rejected even when a narrower -emit omits them, so stale golden
// values can never be silently echoed into a regenerated golden.
var reservedHeadComputedKeys = map[headKind]map[string]bool{
	hkindClef: {
		"logits":   true,
		"probs":    true,
		"n_tokens": true,
	},
	hkindJEV: {
		"logits":      true,
		"T":           true,
		"temperature": true,
		"p":           true,
		"probs":       true,
	},
	hkindDFlash: {
		"tensors":                   true,
		"drafted_ids":               true,
		"draft_logits_topk":         true,
		"draft_logits_pos0_first64": true,
	},
	hkindDSpark: {
		"tensors":                  true,
		"drafted_ids":              true,
		"confidence_logits":        true,
		"markov_topk":              true,
		"base_logits_pos0_first64": true,
	},
}

func rejectStaleComputedItemFields(pass orderedObject, kind headKind, allowLogitsInput bool) error {
	reserved := reservedHeadComputedKeys[kind]
	for _, f := range pass {
		if !reserved[f.Key] {
			continue
		}
		if allowLogitsInput && f.Key == "logits" {
			continue
		}
		return fmt.Errorf("passthrough field %q is a computed %s output; strip it from inputs (and include it in -emit if desired)", f.Key, kind)
	}
	return nil
}

func defaultHeadEmit(kind headKind) string {
	switch kind {
	case hkindClef:
		return "logits=logits,probs=probs"
	case hkindJEV:
		return "logits=logits,T=temperature,p=probs"
	case hkindDFlash:
		return "tensors=tensors,drafted_ids=drafted_ids,draft_logits_topk=draft_logits_topk,draft_logits_pos0_first64=draft_logits_pos0_first64"
	case hkindDSpark:
		return "tensors=tensors,drafted_ids=drafted_ids,confidence_logits=confidence_logits,markov_topk=markov_topk,base_logits_pos0_first64=base_logits_pos0_first64"
	default:
		return ""
	}
}

// headEmitSpec maps one per-item output JSON field name to the head quantity to compute.
type headEmitSpec struct {
	Name     string
	Quantity headQuantity
}

func parseHeadEmitSpec(s string, kind headKind) ([]headEmitSpec, error) {
	if strings.TrimSpace(s) == "" {
		return nil, fmt.Errorf("-emit must specify at least one name=quantity pair")
	}
	allowed := allowedHeadQuantities[kind]
	seen := make(map[string]bool)
	var specs []headEmitSpec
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
		qty := headQuantity(strings.TrimSpace(rawQty))
		if name == "" {
			return nil, fmt.Errorf("empty field name in -emit entry %q", part)
		}
		if qty == "" {
			return nil, fmt.Errorf("empty quantity in -emit entry %q", part)
		}
		if seen[name] {
			return nil, fmt.Errorf("duplicate field name %q in -emit", name)
		}
		if !allowed[qty] {
			return nil, fmt.Errorf("quantity %q is not supported for head kind %q (field %q)", qty, kind, name)
		}
		seen[name] = true
		specs = append(specs, headEmitSpec{Name: name, Quantity: qty})
	}
	return specs, nil
}

// headTensorStats matches the per-tensor summary block emitted by
// pin_dflash_trace.py and pin_dspark_trace.py.
type headTensorStats struct {
	Shape  []int     `json:"shape"`
	Mean   float64   `json:"mean"`
	Std    float64   `json:"std"`
	Min    float64   `json:"min"`
	Max    float64   `json:"max"`
	First8 []float64 `json:"first8"`
}

// computeHeadTensorStats computes shape, mean, sample standard deviation
// (Bessel's correction N-1, matching torch.Tensor.double().std()), min, max,
// and first up to 8 elements without FMA fusion.
func computeHeadTensorStats(mat [][]float64) headTensorStats {
	rows := len(mat)
	cols := 0
	if rows > 0 {
		cols = len(mat[0])
	}
	n := rows * cols
	if n == 0 {
		return headTensorStats{Shape: []int{rows, cols}, First8: []float64{}}
	}
	minV := mat[0][0]
	maxV := mat[0][0]
	var sum float64
	first8 := make([]float64, 0, min(8, n))
	for _, row := range mat {
		for _, v := range row {
			minV = min(minV, v)
			maxV = max(maxV, v)
			sum += v
			if len(first8) < 8 {
				first8 = append(first8, v)
			}
		}
	}
	mean := sum / float64(n)
	var sq float64
	for _, row := range mat {
		for _, v := range row {
			d := v - mean
			sq += float64(d * d)
		}
	}
	var std float64
	if n > 1 {
		std = math.Sqrt(sq / float64(n-1))
	}
	return headTensorStats{
		Shape:  []int{rows, cols},
		Mean:   mean,
		Std:    std,
		Min:    minV,
		Max:    maxV,
		First8: first8,
	}
}
