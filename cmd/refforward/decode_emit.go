package main

import (
	"bytes"
	"encoding/json"
	"fmt"
	"math"
	"slices"
	"strconv"
	"strings"
)

// decodeQuantity identifies a computed quantity emitted by `refforward decode`.
type decodeQuantity string

const (
	dqtyArgmax                    decodeQuantity = "argmax"
	dqtyVocabSize                 decodeQuantity = "vocab_size"
	dqtyLastLogits                decodeQuantity = "last_logits"
	dqtyNNew                      decodeQuantity = "n_new"
	dqtyContinuationIDs           decodeQuantity = "continuation_ids"
	dqtyStats                     decodeQuantity = "stats"
	dqtyTopK                      decodeQuantity = "top_k"
	dqtySample                    decodeQuantity = "sample"
	dqtyScalarPositionLogitsCosin decodeQuantity = "scalar_position_logits_cosine"
	dqtyAllArgmax                 decodeQuantity = "all_argmax"
	dqtyAllLogits                 decodeQuantity = "all_logits"
	dqtyPLEInputs                 decodeQuantity = "ple_inputs"
	dqtyCausalOnlyArgmax          decodeQuantity = "causal_only_argmax"
	dqtyCausalOnlyLastLogits      decodeQuantity = "causal_only_last_logits"
)

var validDecodeQuantities = map[decodeQuantity]bool{
	dqtyArgmax:                    true,
	dqtyVocabSize:                 true,
	dqtyLastLogits:                true,
	dqtyNNew:                      true,
	dqtyContinuationIDs:           true,
	dqtyStats:                     true,
	dqtyTopK:                      true,
	dqtySample:                    true,
	dqtyScalarPositionLogitsCosin: true,
	dqtyAllArgmax:                 true,
	dqtyAllLogits:                 true,
	dqtyPLEInputs:                 true,
	dqtyCausalOnlyArgmax:          true,
	dqtyCausalOnlyLastLogits:      true,
}

// decodeEmitSpec maps one output JSON field name to the decoder quantity to compute.
type decodeEmitSpec struct {
	Name     string
	Quantity decodeQuantity
}

// parseDecodeEmitSpec parses a comma-separated list of name=quantity pairs for `decode -emit`.
func parseDecodeEmitSpec(s string) ([]decodeEmitSpec, error) {
	if strings.TrimSpace(s) == "" {
		return nil, fmt.Errorf("-emit must specify at least one name=quantity pair")
	}
	seen := make(map[string]bool)
	var specs []decodeEmitSpec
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
		qty := decodeQuantity(strings.TrimSpace(rawQty))
		if name == "" {
			return nil, fmt.Errorf("empty field name in -emit entry %q", part)
		}
		if qty == "" {
			return nil, fmt.Errorf("empty quantity in -emit entry %q", part)
		}
		if seen[name] {
			return nil, fmt.Errorf("duplicate field name %q in -emit", name)
		}
		if !validDecodeQuantities[qty] {
			return nil, fmt.Errorf("unknown -emit quantity %q for field %q", qty, name)
		}
		seen[name] = true
		specs = append(specs, decodeEmitSpec{Name: name, Quantity: qty})
	}
	return specs, nil
}

// decodeStats matches the summary stats object written by goinfer's forward goldens.
type decodeStats struct {
	N     int     `json:"n"`
	Sum   float64 `json:"sum"`
	SumSq float64 `json:"sum_sq"`
	Min   float64 `json:"min"`
	Max   float64 `json:"max"`
}

// computeDecodeStats computes summary statistics over logits without FMA fusion
// so results are bit-identical across architectures.
func computeDecodeStats(logits []float64) decodeStats {
	minV, maxV := logits[0], logits[0]
	var sum, sumSq float64
	for _, v := range logits {
		minV = min(minV, v)
		maxV = max(maxV, v)
		sum += v
		sumSq += float64(v * v)
	}
	return decodeStats{
		N:     len(logits),
		Sum:   sum,
		SumSq: sumSq,
		Min:   minV,
		Max:   maxV,
	}
}

// idValuePair marshals as a two-element JSON array [id, value] with an exact
// integer token id and full-precision float64 value.
type idValuePair struct {
	ID  int
	Val float64
}

func (p idValuePair) MarshalJSON() ([]byte, error) {
	valBytes, err := json.Marshal(p.Val)
	if err != nil {
		return nil, err
	}
	var buf bytes.Buffer
	buf.WriteByte('[')
	buf.WriteString(strconv.Itoa(p.ID))
	buf.WriteByte(',')
	buf.Write(valBytes)
	buf.WriteByte(']')
	return buf.Bytes(), nil
}

// computeTopK returns the top k (id, logit) pairs sorted descending by logit,
// breaking ties by ascending token id.
func computeTopK(logits []float64, k int) ([]idValuePair, error) {
	if k <= 0 {
		return nil, fmt.Errorf("-top-k must be positive, got %d", k)
	}
	if k > len(logits) {
		return nil, fmt.Errorf("-top-k %d exceeds vocab size %d", k, len(logits))
	}
	order := make([]int, len(logits))
	for i := range order {
		order[i] = i
	}
	slices.SortFunc(order, func(a, b int) int {
		if logits[a] > logits[b] {
			return -1
		}
		if logits[a] < logits[b] {
			return 1
		}
		return a - b
	})
	out := make([]idValuePair, k)
	for i := range k {
		id := order[i]
		out[i] = idValuePair{ID: id, Val: logits[id]}
	}
	return out, nil
}

// computeSample returns (id, logit) pairs for each requested vocabulary index
// in the exact order of indices.
func computeSample(logits []float64, indices []int) ([]idValuePair, error) {
	out := make([]idValuePair, len(indices))
	for i, id := range indices {
		if id < 0 || id >= len(logits) {
			return nil, fmt.Errorf("sample_ids[%d] = %d out of range [0, %d)", i, id, len(logits))
		}
		out[i] = idValuePair{ID: id, Val: logits[id]}
	}
	return out, nil
}

// cosineSimNoFMA returns the cosine similarity of a and b without FMA fusion
// so results are bit-identical across architectures.
func cosineSimNoFMA(a, b []float64) float64 {
	var ab, aa, bb float64
	for i := range a {
		ab += float64(a[i] * b[i])
		aa += float64(a[i] * a[i])
		bb += float64(b[i] * b[i])
	}
	return ab / (math.Sqrt(aa) * math.Sqrt(bb))
}

// assembleDecodeOutput combines passthrough meta fields and emitted fields.
// When keyOrder is empty, meta fields come first in input order followed by
// emitted fields in -emit order. When keyOrder is non-empty, it must be an
// exact permutation of the combined keys.
func assembleDecodeOutput(meta, emitted orderedObject, keyOrder []string) (orderedObject, error) {
	if len(keyOrder) == 0 {
		out := make(orderedObject, 0, len(meta)+len(emitted))
		out = append(out, meta...)
		out = append(out, emitted...)
		return out, nil
	}
	byKey := make(map[string]json.RawMessage, len(meta)+len(emitted))
	for _, f := range meta {
		byKey[f.Key] = f.Raw
	}
	for _, f := range emitted {
		if _, dup := byKey[f.Key]; dup {
			return nil, fmt.Errorf("emitted field %q collides with meta field", f.Key)
		}
		byKey[f.Key] = f.Raw
	}
	seen := make(map[string]bool, len(keyOrder))
	out := make(orderedObject, 0, len(keyOrder))
	for _, k := range keyOrder {
		if seen[k] {
			return nil, fmt.Errorf("key_order contains duplicate key %q", k)
		}
		raw, ok := byKey[k]
		if !ok {
			return nil, fmt.Errorf("key_order names unknown key %q (not in meta or -emit)", k)
		}
		seen[k] = true
		out = append(out, jsonField{Key: k, Raw: raw})
	}
	if len(seen) != len(byKey) {
		var missing []string
		for _, f := range meta {
			if !seen[f.Key] {
				missing = append(missing, f.Key)
			}
		}
		for _, f := range emitted {
			if !seen[f.Key] {
				missing = append(missing, f.Key)
			}
		}
		return nil, fmt.Errorf("key_order omits keys %v", missing)
	}
	return out, nil
}
