// Progress reporting and greedy autoregressive decoding for causal decoders.

package forward

import (
	"fmt"
	"slices"
	"time"
)

// ProgressKind identifies the granularity of a Progress event.
type ProgressKind int

const (
	// ProgressLayer is emitted after each transformer layer completes.
	ProgressLayer ProgressKind = iota
	// ProgressStep is emitted after each full-sequence forward pass completes.
	ProgressStep
)

// Progress describes forward-pass progress reported to an optional callback.
type Progress struct {
	Kind        ProgressKind
	Step        int           // 1-based forward pass index
	TotalSteps  int           // total forward passes in this call
	Layer       int           // 1-based layer index
	TotalLayers int           // total layers in the model
	SeqLen      int           // sequence length of the current forward pass
	Elapsed     time.Duration // elapsed time since the call began
}

// ProgressFunc is an optional callback invoked as forward passes progress.
type ProgressFunc func(Progress)

// EmbedPatch replaces a contiguous span of token embeddings starting at Start
// with pre-computed feature vectors (for example, vision features spliced into
// a multimodal text decoder's placeholder run). When Bidirectional is true,
// positions inside [Start, Start+len(Vectors)) attend bidirectionally to every
// position in the span (widening sliding-window masks back to Start if needed).
// When DeepStack is non-empty, DeepStack[l] (of shape [len(Vectors)][hiddenSize])
// is added to x[Start : Start+len(Vectors)] immediately after decoder layer l.
type EmbedPatch struct {
	Start         int
	Vectors       [][]float64
	Bidirectional bool
	DeepStack     [][][]float64
}

func bidirectionalSpans(patches []EmbedPatch) [][2]int {
	var spans [][2]int
	for _, p := range patches {
		if p.Bidirectional && len(p.Vectors) > 0 {
			spans = append(spans, [2]int{p.Start, p.Start + len(p.Vectors)})
		}
	}
	return spans
}

// LastLogitsWithEmbeds runs one full-sequence forward pass on inputIDs after
// splicing patches into the token embeddings. A nil positions slice defaults
// to scalar positions [i, i, i].
func (m *Model) LastLogitsWithEmbeds(inputIDs []int, positions [][3]int, patches []EmbedPatch, onProgress ProgressFunc) ([]float64, error) {
	pos, err := resolvePositions(len(inputIDs), positions)
	if err != nil {
		return nil, err
	}
	x, err := m.embedWithPatches(inputIDs, patches)
	if err != nil {
		return nil, err
	}
	return m.forwardEmbedsWithIDs(x, inputIDs, pos, bidirectionalSpans(patches), patches, 1, 1, time.Now(), onProgress)
}

// AllLogitsWithEmbeds runs one full-sequence forward pass on inputIDs with
// explicit 3-stream positions and spliced embedding patches (including optional
// bidirectional spans and DeepStack injections), returning logits for every
// sequence position [len(inputIDs)][vocab_size].
func (m *Model) AllLogitsWithEmbeds(inputIDs []int, positions [][3]int, patches []EmbedPatch, onProgress ProgressFunc) ([][]float64, error) {
	pos, err := resolvePositions(len(inputIDs), positions)
	if err != nil {
		return nil, err
	}
	x, err := m.embedWithPatches(inputIDs, patches)
	if err != nil {
		return nil, err
	}
	hidden, err := m.forwardHidden(x, inputIDs, pos, bidirectionalSpans(patches), patches, 1, 1, time.Now(), onProgress)
	if err != nil {
		return nil, err
	}
	out := make([][]float64, len(hidden))
	for i := range hidden {
		out[i] = m.projectLogits(hidden[i])
	}
	return out, nil
}

// GreedyContinueWithEmbeds computes promptIDs' last-position logits under
// explicit 3-stream positions and spliced embedding patches, then generates
// nNew greedy tokens by re-running the full sequence with scalar positions
// resuming one past max(lastPos) for each appended token. A nil positions
// slice defaults to scalar positions [i, i, i].
func (m *Model) GreedyContinueWithEmbeds(promptIDs []int, positions [][3]int, patches []EmbedPatch, nNew int, onProgress ProgressFunc) ([]float64, []int, error) {
	if nNew < 0 {
		return nil, nil, fmt.Errorf("nNew must be non-negative, got %d", nNew)
	}
	pos, err := resolvePositions(len(promptIDs), positions)
	if err != nil {
		return nil, nil, err
	}
	start := time.Now()
	totalSteps := max(1, nNew)

	bidirSpans := bidirectionalSpans(patches)
	x, err := m.embedWithPatches(promptIDs, patches)
	if err != nil {
		return nil, nil, err
	}
	lastLogits, err := m.forwardEmbedsWithIDs(x, promptIDs, pos, bidirSpans, patches, 1, totalSteps, start, onProgress)
	if err != nil {
		return nil, nil, err
	}
	cont := make([]int, 0, nNew)
	if nNew == 0 {
		return lastLogits, cont, nil
	}

	last := pos[len(pos)-1]
	basePos := max(last[0], last[1], last[2])
	curIDs := slices.Clone(promptIDs)
	curPos := slices.Clone(pos)

	next := Argmax(lastLogits)
	cont = append(cont, next)
	curIDs = append(curIDs, next)

	for step := 2; step <= nNew; step++ {
		p := basePos + step - 1
		curPos = append(curPos, [3]int{p, p, p})
		xStep, err := m.embedWithPatches(curIDs, patches)
		if err != nil {
			return nil, nil, err
		}
		logits, err := m.forwardEmbedsWithIDs(xStep, curIDs, curPos, bidirSpans, patches, step, totalSteps, start, onProgress)
		if err != nil {
			return nil, nil, err
		}
		next = Argmax(logits)
		cont = append(cont, next)
		curIDs = append(curIDs, next)
	}
	return lastLogits, cont, nil
}

func resolvePositions(seqLen int, positions [][3]int) ([][3]int, error) {
	if seqLen == 0 {
		return nil, fmt.Errorf("inputIDs must be non-empty")
	}
	if positions == nil {
		return defaultPositions(seqLen), nil
	}
	if len(positions) != seqLen {
		return nil, fmt.Errorf("positions length (%d) != inputIDs length (%d)", len(positions), seqLen)
	}
	return positions, nil
}

func (m *Model) embedWithPatches(inputIDs []int, patches []EmbedPatch) ([][]float64, error) {
	if m.closed {
		return nil, fmt.Errorf("model is closed")
	}
	if len(inputIDs) == 0 {
		return nil, fmt.Errorf("inputIDs must be non-empty")
	}
	if m.embedNorm != nil && len(patches) > 0 {
		// Olmicro scales and normalizes inputs_embeds like token embeddings; a
		// patch written over the normalized rows would skip both.
		return nil, fmt.Errorf("embed patches are not implemented for %s", m.cfg.ModelType)
	}
	x, err := m.embed(inputIDs)
	if err != nil {
		return nil, err
	}
	for pi, patch := range patches {
		if patch.Start < 0 || patch.Start+len(patch.Vectors) > len(inputIDs) {
			return nil, fmt.Errorf("embed patch %d [%d:%d] out of range for sequence length %d",
				pi, patch.Start, patch.Start+len(patch.Vectors), len(inputIDs))
		}
		for i, vec := range patch.Vectors {
			if len(vec) != m.cfg.HiddenSize {
				return nil, fmt.Errorf("embed patch %d vector %d length (%d) != hidden_size (%d)",
					pi, i, len(vec), m.cfg.HiddenSize)
			}
			copy(x[patch.Start+i], vec)
		}
		for dl, layerVecs := range patch.DeepStack {
			if len(layerVecs) != len(patch.Vectors) {
				return nil, fmt.Errorf("embed patch %d deepstack layer %d length (%d) != vectors length (%d)",
					pi, dl, len(layerVecs), len(patch.Vectors))
			}
			for i, vec := range layerVecs {
				if len(vec) != m.cfg.HiddenSize {
					return nil, fmt.Errorf("embed patch %d deepstack layer %d vector %d length (%d) != hidden_size (%d)",
						pi, dl, i, len(vec), m.cfg.HiddenSize)
				}
			}
		}
	}
	return x, nil
}

// GreedyContinue computes promptIDs' last-position logits and then generates
// nNew greedy tokens by re-running the full-sequence forward at each step.
func (m *Model) GreedyContinue(promptIDs []int, nNew int) ([]float64, []int, error) {
	return m.GreedyContinueWithProgress(promptIDs, nNew, nil)
}

// GreedyContinueWithProgress is like GreedyContinue, invoking onProgress
// (if non-nil) after each layer and each forward pass.
func (m *Model) GreedyContinueWithProgress(promptIDs []int, nNew int, onProgress ProgressFunc) ([]float64, []int, error) {
	if nNew < 0 {
		return nil, nil, fmt.Errorf("nNew must be non-negative, got %d", nNew)
	}
	start := time.Now()
	totalSteps := max(1, nNew)

	lastLogits, err := m.lastLogits(promptIDs, 1, totalSteps, start, onProgress)
	if err != nil {
		return nil, nil, err
	}
	cont := make([]int, 0, nNew)
	if nNew == 0 {
		return lastLogits, cont, nil
	}

	cur := slices.Clone(promptIDs)
	next := Argmax(lastLogits)
	cont = append(cont, next)
	cur = append(cur, next)

	for step := 2; step <= nNew; step++ {
		logits, err := m.lastLogits(cur, step, totalSteps, start, onProgress)
		if err != nil {
			return nil, nil, err
		}
		next = Argmax(logits)
		cont = append(cont, next)
		cur = append(cur, next)
	}
	return lastLogits, cont, nil
}
