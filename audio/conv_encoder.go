// Shared Conv1d + sinusoidal/table-position + bidirectional pre-LN transformer
// audio encoder used by both WhisperEncoder and VoxtralEncoder.

package audio

import (
	"fmt"

	"github.com/townsendmerino/refforward/safetensors"
)

type conv1dEncoderSpec struct {
	numMelBins         int
	embedDim           int
	numLayers          int
	numHeads           int
	ffnDim             int
	maxSourcePositions int
	activation         string
}

type conv1dEncoder struct {
	spec           conv1dEncoderSpec
	conv1Weight    []float64 // [embedDim, numMelBins, 3]
	conv1Bias      []float64 // [embedDim]
	conv2Weight    []float64 // [embedDim, embedDim, 3]
	conv2Bias      []float64 // [embedDim]
	embedPositions [][]float64
	layers         []encoderLayer
	layerNormW     []float64
	layerNormB     []float64
}

func loadConv1dEncoder(store *safetensors.Store, pfx string, spec conv1dEncoderSpec) (*conv1dEncoder, error) {
	enc := &conv1dEncoder{spec: spec}
	var err error

	if enc.conv1Weight, err = readTensor(store, pfx+"conv1.weight", spec.embedDim, spec.numMelBins, 3); err != nil {
		return nil, err
	}
	if enc.conv1Bias, err = readTensor(store, pfx+"conv1.bias", spec.embedDim); err != nil {
		return nil, err
	}
	if enc.conv2Weight, err = readTensor(store, pfx+"conv2.weight", spec.embedDim, spec.embedDim, 3); err != nil {
		return nil, err
	}
	if enc.conv2Bias, err = readTensor(store, pfx+"conv2.bias", spec.embedDim); err != nil {
		return nil, err
	}
	if enc.embedPositions, err = readMatrix2D(store, pfx+"embed_positions.weight", spec.maxSourcePositions, spec.embedDim); err != nil {
		return nil, err
	}

	enc.layers = make([]encoderLayer, spec.numLayers)
	for i := range spec.numLayers {
		lpfx := fmt.Sprintf("%slayers.%d.", pfx, i)
		enc.layers[i], err = loadEncoderLayer(store, lpfx, spec.embedDim, spec.numHeads, spec.ffnDim, false, true, spec.activation)
		if err != nil {
			return nil, err
		}
	}

	if enc.layerNormW, err = readTensor(store, pfx+"layer_norm.weight", spec.embedDim); err != nil {
		return nil, err
	}
	if enc.layerNormB, err = readTensor(store, pfx+"layer_norm.bias", spec.embedDim); err != nil {
		return nil, err
	}
	return enc, nil
}

// encode runs the Whisper/Voxtral Conv1d mel subsampler, position addition,
// bidirectional transformer encoder stack, and final LayerNorm on log-mel
// features of shape [numMelBins][2*maxSourcePositions].
//
// Matching HF WhisperEncoder.forward and VoxtralEncoder.forward, both Conv1d
// layers always apply exact-erf GELU (nn.functional.gelu), while the encoder
// FFN layers use config.activation_function.
func (e *conv1dEncoder) encode(features [][]float64) ([][]float64, error) {
	s := e.spec
	expectedLen := s.maxSourcePositions * 2
	if len(features) != s.numMelBins {
		return nil, fmt.Errorf("input_features mel bins = %d, want %d", len(features), s.numMelBins)
	}
	for b, row := range features {
		if len(row) != expectedLen {
			return nil, fmt.Errorf("input_features[%d] length = %d, want %d (2 * max_source_positions)", b, len(row), expectedLen)
		}
	}

	// Conv1d(numMelBins -> embedDim, k=3, s=1, p=1) + GELU
	c1 := conv1d(features, e.conv1Weight, e.conv1Bias, s.embedDim, s.numMelBins, 3, 1, 1)
	for c := range c1 {
		for t, v := range c1[c] {
			c1[c][t] = gelu(v)
		}
	}

	// Conv1d(embedDim -> embedDim, k=3, s=2, p=1) + GELU
	c2 := conv1d(c1, e.conv2Weight, e.conv2Bias, s.embedDim, s.embedDim, 3, 2, 1)
	seqLen := len(c2[0])
	if seqLen != s.maxSourcePositions {
		return nil, fmt.Errorf("post-conv sequence length = %d, want %d", seqLen, s.maxSourcePositions)
	}

	// Permute [embedDim][seqLen] -> [seqLen][embedDim] and add embed_positions.
	h := make([][]float64, seqLen)
	for pos := range seqLen {
		row := make([]float64, s.embedDim)
		posEmb := e.embedPositions[pos]
		for c := range s.embedDim {
			row[c] = float64(gelu(c2[c][pos])) + posEmb[c]
		}
		h[pos] = row
	}

	fullRange := func(int) (int, int) { return 0, seqLen }
	for i := range e.layers {
		h = evalEncoderLayer(h, &e.layers[i], fullRange)
	}

	return layerNormBatch(h, e.layerNormW, e.layerNormB, defaultLayerNormEps), nil
}
