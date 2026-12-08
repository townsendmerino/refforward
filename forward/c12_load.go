// Checkpoint loading for the C12 dense decoders whose tensors do not follow
// Llama's names: GPTBigCode and Qwen 1 (both under transformer.h.N.), plus the
// non-gated MLP that Arcee and StarCoder2 store under their own names.

package forward

import (
	"github.com/townsendmerino/refforward/config"
	"github.com/townsendmerino/refforward/safetensors"
)

// unitWeight returns a norm weight of n ones, for a normalization that has no
// learned scale. Multiplying by 1.0 is exact, so it changes no output bit.
func unitWeight(n int) []float64 {
	w := make([]float64, n)
	for i := range w {
		w[i] = 1.0
	}
	return w
}

// loadNonGatedMLP reads the two projections of down(act(up(x))) under mlpPfx,
// with their biases when cfg.MLPBias is set.
func loadNonGatedMLP(cfg config.Llama, store *safetensors.Store, mlpPfx string, l *llamaLayer) error {
	upName, downName := "up_proj", "down_proj"
	if cfg.ModelType == "starcoder2" {
		upName, downName = "c_fc", "c_proj"
	}
	inter := l.intermediateSize
	v, err := viewTensor(store, mlpPfx+upName+".weight", inter, cfg.HiddenSize)
	if err != nil {
		return err
	}
	l.upWeight = contigMatrix(v)
	if v, err = viewTensor(store, mlpPfx+downName+".weight", cfg.HiddenSize, inter); err != nil {
		return err
	}
	l.downWeight = contigMatrix(v)
	if cfg.MLPBias {
		if l.upBias, err = readTensor(store, mlpPfx+upName+".bias", inter); err != nil {
			return err
		}
		if l.downBias, err = readTensor(store, mlpPfx+downName+".bias", cfg.HiddenSize); err != nil {
			return err
		}
	}
	return nil
}

// loadFusedQKVBias splits a fused [Q | K | V] projection bias the way
// loadFusedQKV splits its weight.
func loadFusedQKVBias(cfg config.Llama, store *safetensors.Store, name string, l *llamaLayer) error {
	qDim := cfg.NumAttentionHeads * cfg.HeadDim
	kvDim := cfg.NumKeyValueHeads * cfg.HeadDim
	b, err := readTensor(store, name, qDim+2*kvDim)
	if err != nil {
		return err
	}
	l.qBias = b[:qDim]
	l.kBias = b[qDim : qDim+kvDim]
	l.vBias = b[qDim+kvDim:]
	return nil
}

// loadGPTBigCodeLayer reads a GPTBigCodeBlock with multi-query attention
// (modeling_gpt_bigcode.py). Unlike GPT-2's Conv1D, every projection is an
// nn.Linear stored [out, in]:
//
//	ln_1, ln_2        LayerNorm with bias
//	attn.c_attn       [hidden + 2*head_dim, hidden]: all query heads, then the one shared K and V head
//	attn.c_proj       [hidden, hidden]
//	mlp.c_fc, c_proj  non-gated MLP, all with biases
func loadGPTBigCodeLayer(cfg config.Llama, store *safetensors.Store, pfx string, l *llamaLayer) error {
	hSize := cfg.HiddenSize
	inter := cfg.IntermediateSize
	var err error

	if l.attnPreNorm, err = readTensor(store, pfx+"ln_1.weight", hSize); err != nil {
		return err
	}
	if l.attnPreNormBias, err = readTensor(store, pfx+"ln_1.bias", hSize); err != nil {
		return err
	}
	if err = loadFusedQKV(cfg, store, pfx+"attn.c_attn.weight", l); err != nil {
		return err
	}
	if err = loadFusedQKVBias(cfg, store, pfx+"attn.c_attn.bias", l); err != nil {
		return err
	}
	v, err := viewTensor(store, pfx+"attn.c_proj.weight", hSize, hSize)
	if err != nil {
		return err
	}
	l.oWeight = contigMatrix(v)
	if l.oBias, err = readTensor(store, pfx+"attn.c_proj.bias", hSize); err != nil {
		return err
	}

	if l.mlpPreNorm, err = readTensor(store, pfx+"ln_2.weight", hSize); err != nil {
		return err
	}
	if l.mlpPreNormBias, err = readTensor(store, pfx+"ln_2.bias", hSize); err != nil {
		return err
	}
	if v, err = viewTensor(store, pfx+"mlp.c_fc.weight", inter, hSize); err != nil {
		return err
	}
	l.upWeight = contigMatrix(v)
	if l.upBias, err = readTensor(store, pfx+"mlp.c_fc.bias", inter); err != nil {
		return err
	}
	if v, err = viewTensor(store, pfx+"mlp.c_proj.weight", hSize, inter); err != nil {
		return err
	}
	l.downWeight = contigMatrix(v)
	if l.downBias, err = readTensor(store, pfx+"mlp.c_proj.bias", hSize); err != nil {
		return err
	}
	return nil
}

// loadQwen1Layer reads a QWenBlock (the remote-code modeling_qwen.py of Qwen 1):
//
//	ln_1, ln_2   RMSNorm, weight only
//	attn.c_attn  [3*hidden, hidden] with bias: Q, then K, then V
//	attn.c_proj  [hidden, hidden], no bias
//	mlp.w1, w2   [intermediate_size/2, hidden] each; the block computes
//	             c_proj(w1(x) * silu(w2(x))), so w2 is the gate and w1 the up projection
//	mlp.c_proj   [hidden, intermediate_size/2]
func loadQwen1Layer(cfg config.Llama, store *safetensors.Store, pfx string, l *llamaLayer) error {
	hSize := cfg.HiddenSize
	inter := cfg.IntermediateSize
	qDim := cfg.NumAttentionHeads * cfg.HeadDim
	var err error

	if l.attnPreNorm, err = readTensor(store, pfx+"ln_1.weight", hSize); err != nil {
		return err
	}
	if err = loadFusedQKV(cfg, store, pfx+"attn.c_attn.weight", l); err != nil {
		return err
	}
	if err = loadFusedQKVBias(cfg, store, pfx+"attn.c_attn.bias", l); err != nil {
		return err
	}
	v, err := viewTensor(store, pfx+"attn.c_proj.weight", hSize, qDim)
	if err != nil {
		return err
	}
	l.oWeight = contigMatrix(v)

	if l.mlpPreNorm, err = readTensor(store, pfx+"ln_2.weight", hSize); err != nil {
		return err
	}
	if v, err = viewTensor(store, pfx+"mlp.w2.weight", inter, hSize); err != nil {
		return err
	}
	l.gateWeight = contigMatrix(v)
	if v, err = viewTensor(store, pfx+"mlp.w1.weight", inter, hSize); err != nil {
		return err
	}
	l.upWeight = contigMatrix(v)
	if v, err = viewTensor(store, pfx+"mlp.c_proj.weight", hSize, inter); err != nil {
		return err
	}
	l.downWeight = contigMatrix(v)
	return nil
}
