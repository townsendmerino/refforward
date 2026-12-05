package config

import (
	"encoding/json"
	"fmt"
)

// dropNemotronHUnusedFields clears three settings the released Nemotron-3-Nano config
// carries that its modeling code does not use: rope_theta (its attention has no rotary
// embedding), partial_rotary_factor=1 and norm_eps (norms read layer_norm_epsilon).
// A norm_eps that differs from layer_norm_epsilon is left in place and rejected.
func dropNemotronHUnusedFields(raw *rawLlamaConfig) {
	if raw.ModelType != "nemotron_h" {
		return
	}
	raw.RopeTheta = nil
	if p := raw.PartialRotaryFactor; p != nil && *p == 1.0 {
		raw.PartialRotaryFactor = nil
	}
	if e := raw.NormEps; e != nil && raw.LayerNormEpsilon != nil && *e == *raw.LayerNormEpsilon {
		raw.NormEps = nil
	}
}

// dropLagunaUnusedFields clears two duplicates in the released Laguna XS.2 config: an
// original_max_position_embeddings beside the per-layer-type rope_parameters that repeats
// full_attention's, and a top-level partial_rotary_factor that both layer types override.
func dropLagunaUnusedFields(raw *rawLlamaConfig) error {
	if raw.ModelType != "laguna" || !hasJSONValue(raw.RopeParameters) {
		return nil
	}
	var entries map[string]json.RawMessage
	if err := json.Unmarshal(raw.RopeParameters, &entries); err != nil {
		return fmt.Errorf("parse rope_parameters: %w", err)
	}
	var full, sliding *rawRopeCfg
	for key, dst := range map[string]**rawRopeCfg{"full_attention": &full, "sliding_attention": &sliding} {
		if v, ok := entries[key]; ok {
			if err := json.Unmarshal(v, dst); err != nil {
				return fmt.Errorf("parse rope_parameters.%s: %w", key, err)
			}
		}
	}
	if full == nil || sliding == nil {
		return nil
	}
	if full.PartialRotaryFactor != nil && sliding.PartialRotaryFactor != nil {
		raw.PartialRotaryFactor = nil
	}
	const key = "original_max_position_embeddings"
	stray, ok := entries[key]
	if !ok {
		return nil
	}
	var fullEntries map[string]json.RawMessage
	if err := json.Unmarshal(entries["full_attention"], &fullEntries); err != nil {
		return fmt.Errorf("parse rope_parameters.full_attention: %w", err)
	}
	if string(fullEntries[key]) != string(stray) {
		return fmt.Errorf("rope_parameters.%s (%s) differs from full_attention's", key, stray)
	}
	delete(entries, key)
	out, err := json.Marshal(entries)
	if err != nil {
		return fmt.Errorf("rewrite rope_parameters: %w", err)
	}
	raw.RopeParameters = out
	return nil
}
