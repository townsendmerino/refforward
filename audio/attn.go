// Shared multi-head attention, feed-forward network, and pre-LayerNorm
// transformer block used by Whisper, Voxtral, and Qwen3-ASR.

package audio

import (
	"math"

	"github.com/townsendmerino/refforward/safetensors"
)

// mhaWeights holds the projection weights and biases for one multi-head
// attention sub-block (self-attention or cross-attention).
type mhaWeights struct {
	qWeight   weightMatrix
	qBias     []float64
	kWeight   weightMatrix
	kBias     []float64 // nil for Whisper and Voxtral; non-nil for Qwen3-ASR
	vWeight   weightMatrix
	vBias     []float64
	outWeight weightMatrix
	outBias   []float64
	embedDim  int
	numHeads  int
	headDim   int
	preScaleQ bool // true for Whisper/Voxtral: (q_proj(x) * scale) . k; false: (q . k) * scale
}

func loadMHAWeights(store *safetensors.Store, pfx string, embedDim, numHeads int, hasKBias, preScaleQ bool) (mhaWeights, error) {
	var m mhaWeights
	m.embedDim = embedDim
	m.numHeads = numHeads
	m.headDim = embedDim / numHeads
	m.preScaleQ = preScaleQ

	v, err := viewTensor(store, pfx+"q_proj.weight", embedDim, embedDim)
	if err != nil {
		return m, err
	}
	m.qWeight = contigMatrix(v)
	if m.qBias, err = readTensor(store, pfx+"q_proj.bias", embedDim); err != nil {
		return m, err
	}

	if v, err = viewTensor(store, pfx+"k_proj.weight", embedDim, embedDim); err != nil {
		return m, err
	}
	m.kWeight = contigMatrix(v)
	if hasKBias {
		if m.kBias, err = readTensor(store, pfx+"k_proj.bias", embedDim); err != nil {
			return m, err
		}
	}

	if v, err = viewTensor(store, pfx+"v_proj.weight", embedDim, embedDim); err != nil {
		return m, err
	}
	m.vWeight = contigMatrix(v)
	if m.vBias, err = readTensor(store, pfx+"v_proj.bias", embedDim); err != nil {
		return m, err
	}

	if v, err = viewTensor(store, pfx+"out_proj.weight", embedDim, embedDim); err != nil {
		return m, err
	}
	m.outWeight = contigMatrix(v)
	if m.outBias, err = readTensor(store, pfx+"out_proj.bias", embedDim); err != nil {
		return m, err
	}
	return m, nil
}

// evalMHA evaluates multi-head scaled dot-product attention with queries from
// qIn ([qLen][embedDim]) and keys/values from kvIn ([kvLen][embedDim]).
// keyRange(qPos) returns the half-open [start, end) range of key positions
// visible to query qPos (bidirectional full, causal, cross-attention, or
// windowed block-diagonal).
func evalMHA(qIn, kvIn [][]float64, m *mhaWeights, keyRange func(qPos int) (start, end int)) [][]float64 {
	qs := linearBatch(qIn, m.qWeight, m.qBias, m.embedDim, m.embedDim)
	ks := linearBatch(kvIn, m.kWeight, m.kBias, m.embedDim, m.embedDim)
	vs := linearBatch(kvIn, m.vWeight, m.vBias, m.embedDim, m.embedDim)

	scale := 1.0 / math.Sqrt(float64(m.headDim))
	scoreScale := scale
	if m.preScaleQ {
		for pos := range qs {
			for i := range qs[pos] {
				qs[pos][i] *= scale
			}
		}
		scoreScale = 1.0
	}

	attnOuts := make([][]float64, len(qs))
	for pos := range qs {
		outRow := make([]float64, m.embedDim)
		start, end := keyRange(pos)
		scores := make([]float64, end-start)
		for hd := range m.numHeads {
			lo := hd * m.headDim
			hi := lo + m.headDim
			qHead := qs[pos][lo:hi]
			for k := range scores {
				s := dot(qHead, ks[start+k][lo:hi])
				if scoreScale != 1.0 {
					s *= scoreScale
				}
				scores[k] = s
			}
			softmaxInPlace(scores)
			outHead := outRow[lo:hi]
			for k, w := range scores {
				vHead := vs[start+k][lo:hi]
				for d := range m.headDim {
					outHead[d] += float64(w * vHead[d])
				}
			}
		}
		attnOuts[pos] = outRow
	}
	return linearBatch(attnOuts, m.outWeight, m.outBias, m.embedDim, m.embedDim)
}

// evalFFN computes fc2(act(fc1(h))) for a non-gated two-layer FFN.
func evalFFN(h [][]float64, fc1W weightMatrix, fc1B []float64, fc2W weightMatrix, fc2B []float64, embedDim, ffnDim int, act string) [][]float64 {
	mid := linearBatch(h, fc1W, fc1B, ffnDim, embedDim)
	for pos := range mid {
		row := mid[pos]
		for i, v := range row {
			row[i] = applyAct(v, act)
		}
	}
	return linearBatch(mid, fc2W, fc2B, embedDim, ffnDim)
}

// encoderLayer holds one pre-LayerNorm transformer encoder block shared by
// WhisperEncoderLayer, VoxtralEncoderLayer, and Qwen3ASRAudioEncoderLayer.
type encoderLayer struct {
	selfAttnLNWeight []float64
	selfAttnLNBias   []float64
	selfAttn         mhaWeights
	finalLNWeight    []float64
	finalLNBias      []float64
	fc1Weight        weightMatrix
	fc1Bias          []float64
	fc2Weight        weightMatrix
	fc2Bias          []float64
	embedDim         int
	ffnDim           int
	act              string
}

func loadEncoderLayer(store *safetensors.Store, pfx string, embedDim, numHeads, ffnDim int, hasKBias, preScaleQ bool, act string) (encoderLayer, error) {
	var l encoderLayer
	l.embedDim = embedDim
	l.ffnDim = ffnDim
	l.act = act
	var err error

	if l.selfAttnLNWeight, err = readTensor(store, pfx+"self_attn_layer_norm.weight", embedDim); err != nil {
		return l, err
	}
	if l.selfAttnLNBias, err = readTensor(store, pfx+"self_attn_layer_norm.bias", embedDim); err != nil {
		return l, err
	}
	if l.selfAttn, err = loadMHAWeights(store, pfx+"self_attn.", embedDim, numHeads, hasKBias, preScaleQ); err != nil {
		return l, err
	}
	if l.finalLNWeight, err = readTensor(store, pfx+"final_layer_norm.weight", embedDim); err != nil {
		return l, err
	}
	if l.finalLNBias, err = readTensor(store, pfx+"final_layer_norm.bias", embedDim); err != nil {
		return l, err
	}
	v, err := viewTensor(store, pfx+"fc1.weight", ffnDim, embedDim)
	if err != nil {
		return l, err
	}
	l.fc1Weight = contigMatrix(v)
	if l.fc1Bias, err = readTensor(store, pfx+"fc1.bias", ffnDim); err != nil {
		return l, err
	}
	if v, err = viewTensor(store, pfx+"fc2.weight", embedDim, ffnDim); err != nil {
		return l, err
	}
	l.fc2Weight = contigMatrix(v)
	if l.fc2Bias, err = readTensor(store, pfx+"fc2.bias", embedDim); err != nil {
		return l, err
	}
	return l, nil
}

func evalEncoderLayer(h [][]float64, l *encoderLayer, keyRange func(qPos int) (start, end int)) [][]float64 {
	normed := layerNormBatch(h, l.selfAttnLNWeight, l.selfAttnLNBias, defaultLayerNormEps)
	attnOut := evalMHA(normed, normed, &l.selfAttn, keyRange)
	h = addResidual(h, attnOut)

	normed = layerNormBatch(h, l.finalLNWeight, l.finalLNBias, defaultLayerNormEps)
	ffnOut := evalFFN(normed, l.fc1Weight, l.fc1Bias, l.fc2Weight, l.fc2Bias, l.embedDim, l.ffnDim, l.act)
	return addResidual(h, ffnOut)
}
