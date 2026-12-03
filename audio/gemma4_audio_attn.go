// Chunked local relative-position attention and sinusoidal relative position
// encoding for Gemma4AudioModel (Gemma4AudioRelPositionalEncoding and
// Gemma4AudioAttention in HF modeling_gemma4.py).

package audio

import (
	"math"

	"github.com/townsendmerino/refforward/internal/fmath"
	"github.com/townsendmerino/refforward/safetensors"
)

// gemma4AudioAttn holds the weights and precomputed scalars for one
// Gemma4AudioAttention sub-block.
type gemma4AudioAttn struct {
	qProj       gemma4ClippableLinear
	kProj       gemma4ClippableLinear
	vProj       gemma4ClippableLinear
	post        gemma4ClippableLinear
	relKWeight  weightMatrix
	perDimScale []float64

	hiddenSize    int
	numHeads      int
	headDim       int
	chunkSize     int
	maxPast       int
	maxFuture     int
	contextSize   int
	qScale        float64
	kScale        float64
	softcap       float64
	invalidLogits float64
}

func loadGemma4AudioAttn(store *safetensors.Store, pfx string, cfg Gemma4AudioConfig) (gemma4AudioAttn, error) {
	h := cfg.HiddenSize
	headDim := h / cfg.NumAttentionHeads
	ln2 := fmath.Log(2.0)

	var a gemma4AudioAttn
	a.hiddenSize = h
	a.numHeads = cfg.NumAttentionHeads
	a.headDim = headDim
	a.chunkSize = cfg.AttentionChunkSize
	a.maxPast = cfg.AttentionContextLeft - 1
	a.maxFuture = cfg.AttentionContextRight
	a.contextSize = cfg.contextSize()
	a.qScale = (1.0 / math.Sqrt(float64(headDim))) / ln2
	a.kScale = fmath.Log(1.0+math.E) / ln2
	a.softcap = cfg.AttentionLogitCap
	a.invalidLogits = cfg.AttentionInvalidLogitsValue

	var err error
	if a.qProj, err = loadClippableLinear(store, pfx+"q_proj.", h, h, cfg.UseClippedLinears); err != nil {
		return a, err
	}
	if a.kProj, err = loadClippableLinear(store, pfx+"k_proj.", h, h, cfg.UseClippedLinears); err != nil {
		return a, err
	}
	if a.vProj, err = loadClippableLinear(store, pfx+"v_proj.", h, h, cfg.UseClippedLinears); err != nil {
		return a, err
	}
	if a.post, err = loadClippableLinear(store, pfx+"post.", h, h, cfg.UseClippedLinears); err != nil {
		return a, err
	}
	v, err := viewTensor(store, pfx+"relative_k_proj.weight", h, h)
	if err != nil {
		return a, err
	}
	a.relKWeight = contigMatrix(v)
	if a.perDimScale, err = readTensor(store, pfx+"per_dim_scale", headDim); err != nil {
		return a, err
	}
	return a, nil
}

// gemma4AudioRelPosEmb computes Gemma4AudioRelPositionalEncoding's table of
// shape [contextSize/2 + 1][hiddenSize] with descending position IDs
// [contextSize/2, ..., 0] and concatenated [sin..., cos...] layout.
func gemma4AudioRelPosEmb(cfg Gemma4AudioConfig) [][]float64 {
	numTimescales := cfg.HiddenSize / 2
	denom := float64(max(numTimescales-1, 1))
	logInc := fmath.Log(10000.0) / denom
	inv := make([]float64, numTimescales)
	for j := range numTimescales {
		inv[j] = fmath.Exp(-logInc * float64(j))
	}

	halfCtx := cfg.contextSize() / 2
	posLen := halfCtx + 1
	out := make([][]float64, posLen)
	for i := range posLen {
		p := float64(halfCtx - i)
		row := make([]float64, cfg.HiddenSize)
		for j := range numTimescales {
			angle := p * inv[j]
			row[j] = fmath.Sin(angle)
			row[numTimescales+j] = fmath.Cos(angle)
		}
		out[i] = row
	}
	return out
}

// softplus evaluates PyTorch's F.softplus(x, beta=1, threshold=20):
// log(1 + exp(x)) for x <= 20, and x for x > 20.
func softplus(x float64) float64 {
	if x > 20.0 {
		return x
	}
	return fmath.Log1p(fmath.Exp(x))
}

// gemma4RelShift applies Gemma4AudioAttention._rel_shift to a single
// [blockSize][posLen] matrix for one (head, block): right-pads each row with
// zeros to width (contextSize + 1), flattens row-major, truncates to
// blockSize*contextSize, and reshapes to [blockSize][contextSize].
func gemma4RelShift(raw [][]float64, blockSize, contextSize int) [][]float64 {
	paddedWidth := contextSize + 1
	posLen := len(raw[0])
	out := make([][]float64, blockSize)
	for q := range blockSize {
		row := make([]float64, contextSize)
		qBase := q * contextSize
		for k := range contextSize {
			flatIdx := qBase + k
			srcRow := flatIdx / paddedWidth
			srcCol := flatIdx % paddedWidth
			if srcCol < posLen {
				row[k] = raw[srcRow][srcCol]
			}
		}
		out[q] = row
	}
	return out
}

// gemma4SlidingWindowAllowed evaluates HF's sliding_window_mask_function for
// (leftWindow, rightWindow) = (attention_context_left - 1, attention_context_right):
//
//	dist = qPos - kvPos
//	(dist >= 0 && dist < leftWindow) || (dist < 0 && -dist < rightWindow)
func gemma4SlidingWindowAllowed(qPos, kvPos, leftWindow, rightWindow int) bool {
	dist := qPos - kvPos
	return (dist >= 0 && dist < leftWindow) || (dist < 0 && -dist < rightWindow)
}

// evalGemma4AudioAttn runs Gemma4AudioAttention on h ([seqLen][hiddenSize]),
// using precomputed relPosEmb ([posLen][hiddenSize]) and optional outputMask
// (len == seqLen; nil means all positions valid).
func evalGemma4AudioAttn(h, relPosEmb [][]float64, outputMask []bool, a *gemma4AudioAttn) [][]float64 {
	seqLen := len(h)
	qs := evalClippableLinear(h, &a.qProj)
	ks := evalClippableLinear(h, &a.kProj)
	vs := evalClippableLinear(h, &a.vProj)

	dimScale := make([]float64, a.headDim)
	for d, v := range a.perDimScale {
		dimScale[d] = softplus(v)
	}
	for pos := range seqLen {
		qRow := qs[pos]
		kRow := ks[pos]
		for hd := range a.numHeads {
			base := hd * a.headDim
			for d := range a.headDim {
				idx := base + d
				qRow[idx] = float64(qRow[idx]*a.qScale) * dimScale[d]
				kRow[idx] = float64(kRow[idx] * a.kScale)
			}
		}
	}

	relK := linearBatch(relPosEmb, a.relKWeight, nil, a.hiddenSize, a.hiddenSize)
	posLen := len(relK)
	numBlocks := (seqLen + a.chunkSize - 1) / a.chunkSize

	attnOuts := make([][]float64, seqLen)
	for pos := range seqLen {
		attnOuts[pos] = make([]float64, a.hiddenSize)
	}

	rawBD := make([][]float64, a.chunkSize)
	for q := range a.chunkSize {
		rawBD[q] = make([]float64, posLen)
	}
	scores := make([]float64, a.contextSize)

	for blk := range numBlocks {
		blkStart := blk * a.chunkSize
		ctxStart := blkStart - a.maxPast
		for hd := range a.numHeads {
			lo := hd * a.headDim
			hi := lo + a.headDim

			for q := range a.chunkSize {
				qPos := blkStart + q
				bdRow := rawBD[q]
				if qPos >= seqLen {
					clear(bdRow)
					continue
				}
				qHead := qs[qPos][lo:hi]
				for p := range posLen {
					bdRow[p] = dot(qHead, relK[p][lo:hi])
				}
			}
			bd := gemma4RelShift(rawBD, a.chunkSize, a.contextSize)

			for q := range a.chunkSize {
				qPos := blkStart + q
				if qPos >= seqLen {
					break
				}
				qHead := qs[qPos][lo:hi]
				for k := range a.contextSize {
					kvPos := ctxStart + k
					var ac float64
					if kvPos >= 0 && kvPos < seqLen {
						ac = dot(qHead, ks[kvPos][lo:hi])
					}
					w := ac + bd[q][k]
					w = float64(fmath.Tanh(w/a.softcap) * a.softcap)
					valid := kvPos >= 0 && kvPos < seqLen &&
						(outputMask == nil || outputMask[kvPos]) &&
						gemma4SlidingWindowAllowed(qPos, kvPos, a.maxPast, a.maxFuture)
					if !valid {
						w = a.invalidLogits
					}
					scores[k] = w
				}
				softmaxInPlace(scores)

				outHead := attnOuts[qPos][lo:hi]
				for k, wt := range scores {
					kvPos := ctxStart + k
					if kvPos < 0 || kvPos >= seqLen {
						continue
					}
					vHead := vs[kvPos][lo:hi]
					for d := range a.headDim {
						outHead[d] += float64(wt * vHead[d])
					}
				}
			}
		}
	}

	return evalClippableLinear(attnOuts, &a.post)
}
