// JEV calibrated 24-slot linear decision head and unmerged PEFT LoRA adapter
// loader/evaluator (autotrust/JEV-9B and judge-tiny).

package heads

import (
	"bytes"
	"encoding/json"
	"fmt"
	"maps"
	"math"
	"os"
	"path/filepath"
	"regexp"
	"slices"
	"strings"

	"github.com/townsendmerino/refforward/safetensors"
)

// JEVConfig holds the resolved judge_config.json and calibration.json settings.
type JEVConfig struct {
	HiddenSize       int
	NumSlots         int
	Ranges           map[string][2]int
	Kinds            []string
	TemplateVersion  string
	WeightsMode      string
	AdapterSubfolder string
	Temperatures     map[string]float64
}

type rawJEVJudgeConfig struct {
	HiddenSize int `json:"hidden_size"`
	Slots      struct {
		NumSlots        int               `json:"num_slots"`
		Ranges          map[string][2]int `json:"ranges"`
		Verbalizers     []string          `json:"verbalizers"`
		TemplateVersion string            `json:"template_version"`
	} `json:"slots"`
	Kinds            []string `json:"kinds"`
	WeightsMode      string   `json:"weights_mode"`
	AdapterSubfolder string   `json:"adapter_subfolder"`
	Softcap          *float64 `json:"softcap"`
}

type rawJEVCalibration struct {
	Version       int                           `json:"version"`
	PerKind       map[string]float64            `json:"per_kind"`
	PerKindFamily map[string]map[string]float64 `json:"per_kind_family"`
}

// JEVHead holds a loaded JEV decision head (head.safetensors) and its per-kind
// slot layout and calibration temperatures.
type JEVHead struct {
	store *safetensors.Store
	cfg   JEVConfig

	projWeight safetensors.View // [numSlots, hiddenSize]
	projBias   []float64        // [numSlots]
}

// LoadJEVHead loads judge_config.json, calibration.json, and head.safetensors
// from dir. Call Close when finished.
func LoadJEVHead(dir string) (*JEVHead, error) {
	cfgBytes, err := os.ReadFile(filepath.Join(dir, "judge_config.json"))
	if err != nil {
		return nil, fmt.Errorf("read judge_config.json: %w", err)
	}
	var raw rawJEVJudgeConfig
	if err := json.Unmarshal(cfgBytes, &raw); err != nil {
		return nil, fmt.Errorf("parse judge_config.json: %w", err)
	}
	if raw.HiddenSize <= 0 || raw.Slots.NumSlots <= 0 {
		return nil, fmt.Errorf("invalid jev config: hidden_size=%d num_slots=%d", raw.HiddenSize, raw.Slots.NumSlots)
	}
	if raw.Softcap != nil {
		return nil, fmt.Errorf("jev softcap=%g is not implemented", *raw.Softcap)
	}
	if len(raw.Slots.Ranges) == 0 {
		return nil, fmt.Errorf("jev config: empty slots.ranges")
	}
	for kind, rng := range raw.Slots.Ranges {
		if rng[0] < 0 || rng[1] <= rng[0] || rng[1] > raw.Slots.NumSlots {
			return nil, fmt.Errorf("jev config: kind %q range %v out of [0, %d]", kind, rng, raw.Slots.NumSlots)
		}
	}

	calBytes, err := os.ReadFile(filepath.Join(dir, "calibration.json"))
	if err != nil {
		return nil, fmt.Errorf("read calibration.json: %w", err)
	}
	var cal rawJEVCalibration
	if err := json.Unmarshal(calBytes, &cal); err != nil {
		return nil, fmt.Errorf("parse calibration.json: %w", err)
	}
	if cal.Version != 1 {
		return nil, fmt.Errorf("jev calibration version %d is not implemented (want 1)", cal.Version)
	}
	if len(cal.PerKindFamily) > 0 {
		return nil, fmt.Errorf("jev calibration per_kind_family is not implemented")
	}
	for kind := range raw.Slots.Ranges {
		t, ok := cal.PerKind[kind]
		if !ok {
			return nil, fmt.Errorf("jev calibration missing temperature for kind %q", kind)
		}
		if t <= 0 || math.IsNaN(t) || math.IsInf(t, 0) {
			return nil, fmt.Errorf("jev calibration kind %q temperature must be positive and finite, got %g", kind, t)
		}
	}

	store, err := safetensors.OpenFile(filepath.Join(dir, "head.safetensors"))
	if err != nil {
		return nil, fmt.Errorf("open head.safetensors: %w", err)
	}
	ok := false
	defer func() {
		if !ok {
			_ = store.Close()
		}
	}()

	w, err := viewTensor(store, "proj.weight", raw.Slots.NumSlots, raw.HiddenSize)
	if err != nil {
		return nil, err
	}
	b, err := readTensor(store, "proj.bias", raw.Slots.NumSlots)
	if err != nil {
		return nil, err
	}
	for _, name := range store.Names() {
		if name != "proj.weight" && name != "proj.bias" {
			return nil, fmt.Errorf("unexpected tensor %q in head.safetensors", name)
		}
	}

	ranges := make(map[string][2]int, len(raw.Slots.Ranges))
	maps.Copy(ranges, raw.Slots.Ranges)
	temps := make(map[string]float64, len(cal.PerKind))
	maps.Copy(temps, cal.PerKind)

	ok = true
	return &JEVHead{
		store: store,
		cfg: JEVConfig{
			HiddenSize:       raw.HiddenSize,
			NumSlots:         raw.Slots.NumSlots,
			Ranges:           ranges,
			Kinds:            slices.Clone(raw.Kinds),
			TemplateVersion:  raw.Slots.TemplateVersion,
			WeightsMode:      raw.WeightsMode,
			AdapterSubfolder: raw.AdapterSubfolder,
			Temperatures:     temps,
		},
		projWeight: w,
		projBias:   b,
	}, nil
}

// Close releases the underlying safetensors memory mapping.
func (j *JEVHead) Close() error {
	if j == nil || j.store == nil {
		return nil
	}
	return j.store.Close()
}

// Config returns the resolved JEVHead configuration.
func (j *JEVHead) Config() JEVConfig {
	return j.cfg
}

// Forward projects the last token's post-final-norm hidden state h ([hiddenSize])
// through W @ h + b, slices the first nOptions active slots for kind, and
// applies temperature calibration softmax(logits / T[kind]).
func (j *JEVHead) Forward(h []float64, kind string, nOptions int) (logits, probs []float64, temperature float64, err error) {
	if len(h) != j.cfg.HiddenSize {
		return nil, nil, 0, fmt.Errorf("jev Forward: hidden width %d, want %d", len(h), j.cfg.HiddenSize)
	}
	rng, ok := j.cfg.Ranges[kind]
	if !ok {
		return nil, nil, 0, fmt.Errorf("jev Forward: unknown kind %q", kind)
	}
	maxOpts := rng[1] - rng[0]
	if nOptions <= 0 || nOptions > maxOpts {
		return nil, nil, 0, fmt.Errorf("jev Forward: kind %q nOptions %d out of [1, %d]", kind, nOptions, maxOpts)
	}
	subW, err := j.projWeight.SliceRows(rng[0], rng[0]+nOptions)
	if err != nil {
		return nil, nil, 0, err
	}
	logits = linear(h, subW, j.projBias[rng[0]:rng[0]+nOptions], nOptions, j.cfg.HiddenSize)
	probs, temperature, err = j.Calibrate(logits, kind)
	if err != nil {
		return nil, nil, 0, err
	}
	return logits, probs, temperature, nil
}

// Calibrate divides logits by the calibrated temperature T for kind and returns
// softmax(logits / T) along with T.
func (j *JEVHead) Calibrate(logits []float64, kind string) (probs []float64, temperature float64, err error) {
	if len(logits) == 0 {
		return nil, 0, fmt.Errorf("jev Calibrate: empty logits")
	}
	t, ok := j.cfg.Temperatures[kind]
	if !ok {
		return nil, 0, fmt.Errorf("jev Calibrate: unknown kind %q", kind)
	}
	probs = make([]float64, len(logits))
	for i, z := range logits {
		probs[i] = z / t
	}
	softmaxInPlace(probs)
	return probs, t, nil
}

// LoRAModule holds one unmerged PEFT LoRA low-rank pair (A: [r, inDim],
// B: [outDim, r]) and its resolved scaling factor.
type LoRAModule struct {
	Name   string
	Rank   int
	InDim  int
	OutDim int
	Scale  float64
	A      safetensors.View // [r, inDim]
	B      safetensors.View // [outDim, r]
}

// LoRAAdapter holds an unmerged PEFT LoRA adapter loaded from adapter_config.json
// and adapter_model.safetensors.
type LoRAAdapter struct {
	store   *safetensors.Store
	modules map[string]LoRAModule
}

type rawLoRAConfig struct {
	PeftType     string          `json:"peft_type"`
	R            int             `json:"r"`
	LoRAAlpha    float64         `json:"lora_alpha"`
	UseRSLoRA    bool            `json:"use_rslora"`
	UseDoRA      bool            `json:"use_dora"`
	FanInFanOut  bool            `json:"fan_in_fan_out"`
	Bias         string          `json:"bias"`
	LoRABias     bool            `json:"lora_bias"`
	RankPattern  json.RawMessage `json:"rank_pattern"`
	AlphaPattern json.RawMessage `json:"alpha_pattern"`
}

type loraPatternEntry[T any] struct {
	pattern string
	re      *regexp.Regexp
	val     T
}

func parseOrderedPattern[T any](field string, raw json.RawMessage) ([]loraPatternEntry[T], error) {
	trimmed := bytes.TrimSpace(raw)
	if len(trimmed) == 0 || bytes.Equal(trimmed, []byte("null")) {
		return nil, nil
	}
	dec := json.NewDecoder(bytes.NewReader(trimmed))
	tok, err := dec.Token()
	if err != nil {
		return nil, fmt.Errorf("%s: %w", field, err)
	}
	if delim, ok := tok.(json.Delim); !ok || delim != '{' {
		return nil, fmt.Errorf("%s: expected JSON object", field)
	}
	var entries []loraPatternEntry[T]
	for dec.More() {
		ktok, err := dec.Token()
		if err != nil {
			return nil, fmt.Errorf("%s: %w", field, err)
		}
		pat, ok := ktok.(string)
		if !ok {
			return nil, fmt.Errorf("%s: expected string key", field)
		}
		var val T
		if err := dec.Decode(&val); err != nil {
			return nil, fmt.Errorf("%s[%q]: %w", field, pat, err)
		}
		re, err := regexp.Compile("^(?:.*\\.)?(?:" + pat + ")$")
		if err != nil {
			return nil, fmt.Errorf("%s[%q]: invalid regex: %w", field, pat, err)
		}
		entries = append(entries, loraPatternEntry[T]{pattern: pat, re: re, val: val})
	}
	if _, err := dec.Token(); err != nil {
		return nil, fmt.Errorf("%s: %w", field, err)
	}
	return entries, nil
}

func lookupOrderedPattern[T any](entries []loraPatternEntry[T], key string) (T, bool) {
	for _, e := range entries {
		if e.re.MatchString(key) {
			return e.val, true
		}
	}
	var zero T
	return zero, false
}

// LoadLoRAAdapter loads a PEFT LoRA adapter directory containing
// adapter_config.json and adapter_model.safetensors. Call Close when finished.
func LoadLoRAAdapter(dir string) (*LoRAAdapter, error) {
	cfgBytes, err := os.ReadFile(filepath.Join(dir, "adapter_config.json"))
	if err != nil {
		return nil, fmt.Errorf("read adapter_config.json: %w", err)
	}
	var raw rawLoRAConfig
	if err := json.Unmarshal(cfgBytes, &raw); err != nil {
		return nil, fmt.Errorf("parse adapter_config.json: %w", err)
	}
	if raw.PeftType != "LORA" {
		return nil, fmt.Errorf("adapter peft_type %q is not implemented (want LORA)", raw.PeftType)
	}
	if raw.R <= 0 || raw.LoRAAlpha <= 0 {
		return nil, fmt.Errorf("invalid LoRA r=%d alpha=%g", raw.R, raw.LoRAAlpha)
	}
	if raw.UseDoRA {
		return nil, fmt.Errorf("use_dora=true is not implemented")
	}
	if raw.FanInFanOut {
		return nil, fmt.Errorf("fan_in_fan_out=true is not implemented")
	}
	if raw.Bias != "" && raw.Bias != "none" {
		return nil, fmt.Errorf("lora bias=%q is not implemented (want none)", raw.Bias)
	}
	if raw.LoRABias {
		return nil, fmt.Errorf("lora_bias=true is not implemented")
	}
	rankPatterns, err := parseOrderedPattern[int]("rank_pattern", raw.RankPattern)
	if err != nil {
		return nil, err
	}
	alphaPatterns, err := parseOrderedPattern[float64]("alpha_pattern", raw.AlphaPattern)
	if err != nil {
		return nil, err
	}

	store, err := safetensors.OpenFile(filepath.Join(dir, "adapter_model.safetensors"))
	if err != nil {
		return nil, fmt.Errorf("open adapter_model.safetensors: %w", err)
	}
	ok := false
	defer func() {
		if !ok {
			_ = store.Close()
		}
	}()

	names := store.Names()
	aViews := make(map[string]safetensors.View)
	bViews := make(map[string]safetensors.View)
	for _, name := range names {
		switch {
		case strings.HasSuffix(name, ".lora_A.weight"):
			key := strings.TrimSuffix(name, ".lora_A.weight")
			v, err := store.View(name)
			if err != nil {
				return nil, err
			}
			aViews[key] = v
		case strings.HasSuffix(name, ".lora_B.weight"):
			key := strings.TrimSuffix(name, ".lora_B.weight")
			v, err := store.View(name)
			if err != nil {
				return nil, err
			}
			bViews[key] = v
		default:
			return nil, fmt.Errorf("unexpected tensor %q in adapter_model.safetensors", name)
		}
	}
	if len(aViews) != len(bViews) {
		return nil, fmt.Errorf("mismatched lora_A (%d) and lora_B (%d) tensor counts", len(aViews), len(bViews))
	}

	modules := make(map[string]LoRAModule, len(aViews))
	for _, key := range slices.Sorted(maps.Keys(aViews)) {
		a := aViews[key]
		b, exists := bViews[key]
		if !exists {
			return nil, fmt.Errorf("lora module %q missing lora_B.weight", key)
		}
		if len(a.Shape) != 2 || len(b.Shape) != 2 {
			return nil, fmt.Errorf("lora module %q: non-2D shapes A=%v B=%v", key, a.Shape, b.Shape)
		}
		r := raw.R
		if pr, ok := lookupOrderedPattern(rankPatterns, key); ok {
			r = pr
		}
		alpha := raw.LoRAAlpha
		if pa, ok := lookupOrderedPattern(alphaPatterns, key); ok {
			alpha = pa
		}
		if r <= 0 || alpha <= 0 || math.IsNaN(alpha) || math.IsInf(alpha, 0) {
			return nil, fmt.Errorf("lora module %q: invalid rank=%d alpha=%g", key, r, alpha)
		}
		if a.Shape[0] != r || b.Shape[1] != r {
			return nil, fmt.Errorf("lora module %q: A=%v B=%v incompatible with rank %d", key, a.Shape, b.Shape, r)
		}
		scale := alpha / float64(r)
		if raw.UseRSLoRA {
			scale = alpha / math.Sqrt(float64(r))
		}
		modules[key] = LoRAModule{
			Name:   key,
			Rank:   r,
			InDim:  a.Shape[1],
			OutDim: b.Shape[0],
			Scale:  scale,
			A:      a,
			B:      b,
		}
	}

	ok = true
	return &LoRAAdapter{store: store, modules: modules}, nil
}

// Close releases the underlying safetensors memory mapping.
func (a *LoRAAdapter) Close() error {
	if a == nil || a.store == nil {
		return nil
	}
	return a.store.Close()
}

// ModuleNames returns the sorted list of adapted module prefixes.
func (a *LoRAAdapter) ModuleNames() []string {
	return slices.Sorted(maps.Keys(a.modules))
}

// Modules returns all adapted modules in sorted name order.
func (a *LoRAAdapter) Modules() []LoRAModule {
	names := a.ModuleNames()
	out := make([]LoRAModule, len(names))
	for i, name := range names {
		out[i] = a.modules[name]
	}
	return out
}

// Delta computes the unmerged LoRA residual scale * ((x @ A^T) @ B^T) for each
// row of xs ([seqLen][inDim]) on the named module.
func (a *LoRAAdapter) Delta(module string, xs [][]float64) ([][]float64, error) {
	mod, ok := a.modules[module]
	if !ok {
		return nil, fmt.Errorf("lora module %q not found", module)
	}
	for i, x := range xs {
		if len(x) != mod.InDim {
			return nil, fmt.Errorf("lora Delta(%q): row %d width %d, want %d", module, i, len(x), mod.InDim)
		}
	}
	mid := linearBatch(xs, mod.A, nil, mod.Rank, mod.InDim)
	out := linearBatch(mid, mod.B, nil, mod.OutDim, mod.Rank)
	for pos := range out {
		for d := range mod.OutDim {
			out[pos][d] *= mod.Scale
		}
	}
	return out, nil
}
