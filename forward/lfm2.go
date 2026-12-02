// LFM2 / LFM2.5 hybrid decoder loader and short-convolution operator
// (Lfm2ShortConv, Lfm2Attention, Lfm2MLP, Lfm2DecoderLayer in HF
// modeling_lfm2.py). Attention layers reuse Model.attention / attendHeads and
// feed-forward layers reuse Model.mlp / evalGatedMLP.

package forward

import (
	"github.com/townsendmerino/refforward/config"
	"github.com/townsendmerino/refforward/safetensors"
)

// shortConvLayer holds the weights for one LFM2 short-convolution layer.
// Biases are non-nil iff conv_bias is true in config.json.
type shortConvLayer struct {
	inProjWeight  weightMatrix // [3*hidden, hidden] -> [B || C || x]
	inProjBias    []float64    // optional [3*hidden]
	convWeight    []float64    // [hidden, 1, kernelSize] flattened as [c*kernelSize + k]
	convBias      []float64    // optional [hidden]
	outProjWeight weightMatrix // [hidden, hidden]
	outProjBias   []float64    // optional [hidden]
	kernelSize    int          // conv_L_cache (>= 1)
}

// loadLFM2Layer loads one Lfm2DecoderLayer: operator_norm, either
// Lfm2ShortConv (conv.*) or Lfm2Attention (self_attn.* with out_proj and
// per-head q_layernorm/k_layernorm), ffn_norm, and SwiGLU feed_forward.w{1,3,2}.
func loadLFM2Layer(cfg config.Llama, lc config.LayerConfig, store *safetensors.Store, pfx string, l *llamaLayer) error {
	hSize := cfg.HiddenSize
	inter := l.intermediateSize
	var err error

	if l.attnPreNorm, err = readTensor(store, pfx+"operator_norm.weight", hSize); err != nil {
		return err
	}
	if l.mlpPreNorm, err = readTensor(store, pfx+"ffn_norm.weight", hSize); err != nil {
		return err
	}

	if lc.IsShortConv {
		if l.shortConv, err = loadLFM2ShortConv(cfg, store, pfx+"conv."); err != nil {
			return err
		}
	} else {
		if err = loadLFM2Attention(cfg, store, pfx+"self_attn.", l); err != nil {
			return err
		}
	}

	v, err := viewTensor(store, pfx+"feed_forward.w1.weight", inter, hSize)
	if err != nil {
		return err
	}
	l.gateWeight = contigMatrix(v)
	if v, err = viewTensor(store, pfx+"feed_forward.w3.weight", inter, hSize); err != nil {
		return err
	}
	l.upWeight = contigMatrix(v)
	if v, err = viewTensor(store, pfx+"feed_forward.w2.weight", hSize, inter); err != nil {
		return err
	}
	l.downWeight = contigMatrix(v)
	return nil
}

// loadLFM2ShortConv loads Lfm2ShortConv's in_proj, depthwise conv, and out_proj
// tensors (plus their biases when conv_bias is enabled).
func loadLFM2ShortConv(cfg config.Llama, store *safetensors.Store, pfx string) (*shortConvLayer, error) {
	hSize := cfg.HiddenSize
	kSize := cfg.ShortConv.KernelSize

	inView, err := viewTensor(store, pfx+"in_proj.weight", 3*hSize, hSize)
	if err != nil {
		return nil, err
	}
	convW, err := readTensor(store, pfx+"conv.weight", hSize, 1, kSize)
	if err != nil {
		return nil, err
	}
	outView, err := viewTensor(store, pfx+"out_proj.weight", hSize, hSize)
	if err != nil {
		return nil, err
	}

	sc := &shortConvLayer{
		inProjWeight:  contigMatrix(inView),
		convWeight:    convW,
		outProjWeight: contigMatrix(outView),
		kernelSize:    kSize,
	}
	if cfg.ShortConv.Bias {
		if sc.inProjBias, err = readTensor(store, pfx+"in_proj.bias", 3*hSize); err != nil {
			return nil, err
		}
		if sc.convBias, err = readTensor(store, pfx+"conv.bias", hSize); err != nil {
			return nil, err
		}
		if sc.outProjBias, err = readTensor(store, pfx+"out_proj.bias", hSize); err != nil {
			return nil, err
		}
	}
	return sc, nil
}

// loadLFM2Attention loads Lfm2Attention's Q/K/V projections, out_proj, and
// per-head q_layernorm / k_layernorm weights onto l for Model.attention.
func loadLFM2Attention(cfg config.Llama, store *safetensors.Store, pfx string, l *llamaLayer) error {
	hSize := cfg.HiddenSize
	headDim := l.headDim
	qDim := l.numHeads * headDim
	kvDim := l.numKVHeads * headDim

	v, err := viewTensor(store, pfx+"q_proj.weight", qDim, hSize)
	if err != nil {
		return err
	}
	l.qWeight = contigMatrix(v)
	if v, err = viewTensor(store, pfx+"k_proj.weight", kvDim, hSize); err != nil {
		return err
	}
	l.kWeight = contigMatrix(v)
	if v, err = viewTensor(store, pfx+"v_proj.weight", kvDim, hSize); err != nil {
		return err
	}
	l.vWeight = contigMatrix(v)
	if v, err = viewTensor(store, pfx+"out_proj.weight", hSize, qDim); err != nil {
		return err
	}
	l.oWeight = contigMatrix(v)
	if l.qNorm, err = readTensor(store, pfx+"q_layernorm.weight", headDim); err != nil {
		return err
	}
	if l.kNorm, err = readTensor(store, pfx+"k_layernorm.weight", headDim); err != nil {
		return err
	}
	return nil
}

// evalShortConv runs Lfm2ShortConv over the full sequence h ([seqLen][hidden]):
//
//  1. BCx = in_proj(h)              -> split along channels into B, C, x
//  2. bx  = B * x                   -> pre-convolution elementwise gating
//  3. convOut = causalDepthwiseConv1d(bx, conv.weight, conv.bias)
//  4. gated   = C * convOut         -> post-convolution elementwise gating
//  5. out     = out_proj(gated)
func evalShortConv(sc *shortConvLayer, h [][]float64, hiddenSize int) [][]float64 {
	bcx := linearBatch(h, sc.inProjWeight, sc.inProjBias, 3*hiddenSize, hiddenSize)
	bx := gateShortConvInput(bcx, hiddenSize)
	convOut := causalDepthwiseConv1d(bx, sc.convWeight, sc.convBias, hiddenSize, sc.kernelSize)
	gated := gateShortConvOutput(bcx, convOut, hiddenSize)
	return linearBatch(gated, sc.outProjWeight, sc.outProjBias, hiddenSize, hiddenSize)
}

// gateShortConvInput computes B * x from the concatenated [B || C || x]
// projection output at every sequence position.
func gateShortConvInput(bcx [][]float64, hiddenSize int) [][]float64 {
	xOff := 2 * hiddenSize
	out := make([][]float64, len(bcx))
	for pos, row := range bcx {
		bx := make([]float64, hiddenSize)
		for c := range hiddenSize {
			bx[c] = row[c] * row[xOff+c]
		}
		out[pos] = bx
	}
	return out
}

// causalDepthwiseConv1d evaluates a depthwise causal 1D convolution with
// kernelSize-1 zeros padded on the left, matching HF's causal_conv1d_fn:
//
//	F.conv1d(u, weight.unsqueeze(1), bias, padding=kernelSize-1, groups=hiddenSize)[:, :, :seqLen]
//
// For output position pos and channel c, tap k in [0, kernelSize) reads
// unpadded position srcPos = pos + k - (kernelSize - 1), treating srcPos < 0 as
// zero. Thus tap kernelSize-1 multiplies the current token pos, earlier taps
// read past tokens, and positions pos < kernelSize-1 see only the rightmost
// pos+1 taps plus bias (when non-nil).
func causalDepthwiseConv1d(u [][]float64, weight, bias []float64, hiddenSize, kernelSize int) [][]float64 {
	seqLen := len(u)
	out := make([][]float64, seqLen)
	for pos := range seqLen {
		row := make([]float64, hiddenSize)
		for c := range hiddenSize {
			wBase := c * kernelSize
			var sum float64
			for k := range kernelSize {
				srcPos := pos + k - (kernelSize - 1)
				if srcPos < 0 {
					continue
				}
				sum += float64(u[srcPos][c] * weight[wBase+k])
			}
			if bias != nil {
				sum += bias[c]
			}
			row[c] = sum
		}
		out[pos] = row
	}
	return out
}

// gateShortConvOutput computes C * convOut from the C slice of [B || C || x]
// and the causal convolution output at every sequence position.
func gateShortConvOutput(bcx, convOut [][]float64, hiddenSize int) [][]float64 {
	out := make([][]float64, len(convOut))
	for pos := range convOut {
		row := make([]float64, hiddenSize)
		cSlice := bcx[pos][hiddenSize : 2*hiddenSize]
		convRow := convOut[pos]
		for c := range hiddenSize {
			row[c] = cSlice[c] * convRow[c]
		}
		out[pos] = row
	}
	return out
}
