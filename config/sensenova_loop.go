package config

import (
	"encoding/json"
	"fmt"
	"math"
)

// SenseNovaMHCConfig holds the validated Manifold-Constrained Hyper-Connections
// settings for sensenova_loop (e.g. SenseNova-Loop-9B-Preview).
type SenseNovaMHCConfig struct {
	Enabled       bool
	Start         int
	End           int
	Streams       int
	Iterations    int
	FixedIdentity bool
	PreScale      float64
}

type rawSenseNovaOuter struct {
	LoopSettings *struct {
		Counts    []int `json:"counts"`
		Start     *int  `json:"start"`
		End       *int  `json:"end"`
		EvalCount *int  `json:"eval_count"`
	} `json:"loop_settings"`
	MHC *struct {
		Start         *int     `json:"start"`
		End           *int     `json:"end"`
		Streams       *int     `json:"streams"`
		Iterations    *int     `json:"iterations"`
		FixedIdentity *bool    `json:"fixed_identity"`
		PreScale      *float64 `json:"pre_scale"`
	} `json:"mhc"`
}

func parseSenseNovaLoop(data []byte, numLayers int) ([]int, SenseNovaMHCConfig, error) {
	var outer rawSenseNovaOuter
	if err := json.Unmarshal(data, &outer); err != nil {
		return nil, SenseNovaMHCConfig{}, fmt.Errorf("sensenova_loop: parse outer config: %w", err)
	}
	ls := outer.LoopSettings
	if ls == nil || ls.Start == nil || ls.End == nil || ls.EvalCount == nil {
		return nil, SenseNovaMHCConfig{}, fmt.Errorf("sensenova_loop: loop_settings (start, end, eval_count) required")
	}
	start, end, count := *ls.Start, *ls.End, *ls.EvalCount
	if start < 0 || start >= end || end > numLayers || count < 1 {
		return nil, SenseNovaMHCConfig{}, fmt.Errorf("sensenova_loop: invalid loop_settings start=%d end=%d eval_count=%d (num_hidden_layers=%d)", start, end, count, numLayers)
	}
	if len(ls.Counts) != 1 || ls.Counts[0] != count {
		return nil, SenseNovaMHCConfig{}, fmt.Errorf("sensenova_loop: only fixed-count loop_settings supported (counts=%v, eval_count=%d)", ls.Counts, count)
	}

	plan := make([]int, 0, start+(end-start)*count+(numLayers-end))
	for i := range start {
		plan = append(plan, i)
	}
	for range count {
		for i := start; i < end; i++ {
			plan = append(plan, i)
		}
	}
	for i := end; i < numLayers; i++ {
		plan = append(plan, i)
	}

	var mhc SenseNovaMHCConfig
	if outer.MHC != nil {
		m := outer.MHC
		if m.Start == nil || m.End == nil || m.Streams == nil || m.Iterations == nil || m.FixedIdentity == nil {
			return nil, SenseNovaMHCConfig{}, fmt.Errorf("sensenova_loop: mhc requires start, end, streams, iterations, fixed_identity")
		}
		ms, me, streams, iters := *m.Start, *m.End, *m.Streams, *m.Iterations
		if ms < 0 || ms >= me || me > numLayers || (streams != 2 && streams != 4) || iters < 1 {
			return nil, SenseNovaMHCConfig{}, fmt.Errorf("sensenova_loop: invalid mhc start=%d end=%d streams=%d iterations=%d", ms, me, streams, iters)
		}
		preScale := 1.0
		if m.PreScale != nil {
			preScale = *m.PreScale
		}
		if math.IsNaN(preScale) || math.IsInf(preScale, 0) || preScale <= 0 {
			return nil, SenseNovaMHCConfig{}, fmt.Errorf("sensenova_loop: invalid mhc pre_scale=%v", preScale)
		}
		// MHC cannot cross a loop phase boundary: [0, start], [start, end], or [end, numLayers].
		inPhase := (0 <= ms && me <= start) || (start <= ms && me <= end) || (end <= ms && me <= numLayers)
		if !inPhase {
			return nil, SenseNovaMHCConfig{}, fmt.Errorf("sensenova_loop: mhc [%d,%d) crosses loop phase boundary (0, %d, %d, %d)", ms, me, start, end, numLayers)
		}
		mhc = SenseNovaMHCConfig{
			Enabled:       true,
			Start:         ms,
			End:           me,
			Streams:       streams,
			Iterations:    iters,
			FixedIdentity: *m.FixedIdentity,
			PreScale:      preScale,
		}
	}
	return plan, mhc, nil
}
