// Family-specific decoder layer loaders for checkpoints whose tensor names or
// matrix layouts differ from Llama's standard separate-projection layout
// (Phi-3, InternLM2, Spark 2.5, and GPT-2).

package forward

import (
	"github.com/townsendmerino/refforward/config"
	"github.com/townsendmerino/refforward/safetensors"
)

// loadSpark25Layer reads Spark 2.5's layout: fused self_attn.q_k_v_proj
// ([Q || K || V]), optional head-wise output gate self_attn.g_proj ([nHeads, hidden]),
// self_attn.out_proj, and standard separate MLP weights.
func loadSpark25Layer(cfg config.Llama, store *safetensors.Store, pfx string, l *llamaLayer) error {
	qDim := cfg.NumAttentionHeads * cfg.HeadDim
	var err error

	if l.attnPreNorm, err = readTensor(store, pfx+"input_layernorm.weight", cfg.HiddenSize); err != nil {
		return err
	}
	if err := loadFusedQKV(cfg, store, pfx+"self_attn.q_k_v_proj.weight", l); err != nil {
		return err
	}
	if cfg.AttnOutputGate {
		gv, err := viewTensor(store, pfx+"self_attn.g_proj.weight", cfg.NumAttentionHeads, cfg.HiddenSize)
		if err != nil {
			return err
		}
		l.attnGateWeight = contigMatrix(gv)
		l.attnGateAct = cfg.AttnGateAct
	}
	oView, err := viewTensor(store, pfx+"self_attn.out_proj.weight", cfg.HiddenSize, qDim)
	if err != nil {
		return err
	}
	l.oWeight = contigMatrix(oView)

	if l.mlpPreNorm, err = readTensor(store, pfx+"post_attention_layernorm.weight", cfg.HiddenSize); err != nil {
		return err
	}
	v, err := viewTensor(store, pfx+"mlp.gate_proj.weight", cfg.IntermediateSize, cfg.HiddenSize)
	if err != nil {
		return err
	}
	l.gateWeight = contigMatrix(v)
	if v, err = viewTensor(store, pfx+"mlp.up_proj.weight", cfg.IntermediateSize, cfg.HiddenSize); err != nil {
		return err
	}
	l.upWeight = contigMatrix(v)
	if v, err = viewTensor(store, pfx+"mlp.down_proj.weight", cfg.HiddenSize, cfg.IntermediateSize); err != nil {
		return err
	}
	l.downWeight = contigMatrix(v)
	return nil
}

// loadPhi3Layer splits Phi-3's fused self_attn.qkv_proj ([Q || K || V]) and
// mlp.gate_up_proj ([gate || up]) into zero-copy row-range views.
func loadPhi3Layer(cfg config.Llama, store *safetensors.Store, pfx string, l *llamaLayer) error {
	qDim := cfg.NumAttentionHeads * cfg.HeadDim
	var err error

	if l.attnPreNorm, err = readTensor(store, pfx+"input_layernorm.weight", cfg.HiddenSize); err != nil {
		return err
	}
	if err := loadFusedQKV(cfg, store, pfx+"self_attn.qkv_proj.weight", l); err != nil {
		return err
	}

	oView, err := viewTensor(store, pfx+"self_attn.o_proj.weight", cfg.HiddenSize, qDim)
	if err != nil {
		return err
	}
	l.oWeight = contigMatrix(oView)

	if l.mlpPreNorm, err = readTensor(store, pfx+"post_attention_layernorm.weight", cfg.HiddenSize); err != nil {
		return err
	}
	if err := loadFusedGateUp(cfg, store, pfx+"mlp.gate_up_proj.weight", l); err != nil {
		return err
	}

	downView, err := viewTensor(store, pfx+"mlp.down_proj.weight", cfg.HiddenSize, cfg.IntermediateSize)
	if err != nil {
		return err
	}
	l.downWeight = contigMatrix(downView)
	return nil
}

// loadFusedQKV splits a contiguous [Q || K || V] weight tensor into zero-copy
// row-range views on l.
func loadFusedQKV(cfg config.Llama, store *safetensors.Store, name string, l *llamaLayer) error {
	qDim := cfg.NumAttentionHeads * cfg.HeadDim
	kvDim := cfg.NumKeyValueHeads * cfg.HeadDim
	qkv, err := viewTensor(store, name, qDim+2*kvDim, cfg.HiddenSize)
	if err != nil {
		return err
	}
	qView, err := qkv.SliceRows(0, qDim)
	if err != nil {
		return err
	}
	kView, err := qkv.SliceRows(qDim, qDim+kvDim)
	if err != nil {
		return err
	}
	vView, err := qkv.SliceRows(qDim+kvDim, qDim+2*kvDim)
	if err != nil {
		return err
	}
	l.qWeight = contigMatrix(qView)
	l.kWeight = contigMatrix(kView)
	l.vWeight = contigMatrix(vView)
	return nil
}

// loadFusedGateUp splits a contiguous [gate || up] weight tensor into zero-copy
// row-range views on l.
func loadFusedGateUp(cfg config.Llama, store *safetensors.Store, name string, l *llamaLayer) error {
	gateUp, err := viewTensor(store, name, 2*cfg.IntermediateSize, cfg.HiddenSize)
	if err != nil {
		return err
	}
	gateView, err := gateUp.SliceRows(0, cfg.IntermediateSize)
	if err != nil {
		return err
	}
	upView, err := gateUp.SliceRows(cfg.IntermediateSize, 2*cfg.IntermediateSize)
	if err != nil {
		return err
	}
	l.gateWeight = contigMatrix(gateView)
	l.upWeight = contigMatrix(upView)
	return nil
}

// loadInternLM2Layer reads InternLM2's layout. Its fused attention.wqkv.weight is
// not [all Q | all K | all V]: rows come in one block per key/value head, each
// holding that group's groupSize query heads, then its key head, then its value
// head ([Q_g0... K_g0 V_g0 | Q_g1... K_g1 V_g1 | ...]). Q, K and V are therefore
// strided views over the fused tensor (see groupedMatrix). The other tensors only
// differ from Llama's by name: wo, w1 (gate), w3 (up), w2 (down).
func loadInternLM2Layer(cfg config.Llama, store *safetensors.Store, pfx string, l *llamaLayer) error {
	qDim := cfg.NumAttentionHeads * cfg.HeadDim
	kvDim := cfg.NumKeyValueHeads * cfg.HeadDim
	groupSize := cfg.NumAttentionHeads / cfg.NumKeyValueHeads
	qBlock := groupSize * cfg.HeadDim
	kvBlock := cfg.HeadDim
	groupStride := (groupSize + 2) * cfg.HeadDim
	var err error

	if l.attnPreNorm, err = readTensor(store, pfx+"attention_norm.weight", cfg.HiddenSize); err != nil {
		return err
	}
	wqkv, err := viewTensor(store, pfx+"attention.wqkv.weight", qDim+2*kvDim, cfg.HiddenSize)
	if err != nil {
		return err
	}
	l.qWeight = groupedMatrix(wqkv, qBlock, groupStride, 0)
	l.kWeight = groupedMatrix(wqkv, kvBlock, groupStride, qBlock)
	l.vWeight = groupedMatrix(wqkv, kvBlock, groupStride, qBlock+kvBlock)

	wo, err := viewTensor(store, pfx+"attention.wo.weight", cfg.HiddenSize, qDim)
	if err != nil {
		return err
	}
	l.oWeight = contigMatrix(wo)

	if l.mlpPreNorm, err = readTensor(store, pfx+"ffn_norm.weight", cfg.HiddenSize); err != nil {
		return err
	}
	w1, err := viewTensor(store, pfx+"feed_forward.w1.weight", cfg.IntermediateSize, cfg.HiddenSize)
	if err != nil {
		return err
	}
	l.gateWeight = contigMatrix(w1)
	w3, err := viewTensor(store, pfx+"feed_forward.w3.weight", cfg.IntermediateSize, cfg.HiddenSize)
	if err != nil {
		return err
	}
	l.upWeight = contigMatrix(w3)
	w2, err := viewTensor(store, pfx+"feed_forward.w2.weight", cfg.HiddenSize, cfg.IntermediateSize)
	if err != nil {
		return err
	}
	l.downWeight = contigMatrix(w2)
	return nil
}

// loadGPT2Layer reads GPT-2's pre-LayerNorm block: ln_1/ln_2 (with bias), fused
// Conv1D attn.c_attn ([hidden, 3*hidden]), Conv1D attn.c_proj ([hidden, hidden]),
// and non-gated Conv1D MLP mlp.c_fc ([hidden, inner]) / mlp.c_proj ([inner, hidden]).
// Every Conv1D weight is stored [in, out] and wrapped in transposedMatrix without
// copying or transposing in memory.
func loadGPT2Layer(cfg config.Llama, store *safetensors.Store, pfx string, l *llamaLayer) error {
	hSize := cfg.HiddenSize
	inter := cfg.IntermediateSize
	var err error

	if l.attnPreNorm, err = readTensor(store, pfx+"ln_1.weight", hSize); err != nil {
		return err
	}
	if l.attnPreNormBias, err = readTensor(store, pfx+"ln_1.bias", hSize); err != nil {
		return err
	}

	cAttn, err := viewTensor(store, pfx+"attn.c_attn.weight", hSize, 3*hSize)
	if err != nil {
		return err
	}
	l.qWeight = transposedMatrix(cAttn, 3*hSize, 0)
	l.kWeight = transposedMatrix(cAttn, 3*hSize, hSize)
	l.vWeight = transposedMatrix(cAttn, 3*hSize, 2*hSize)

	cAttnBias, err := readTensor(store, pfx+"attn.c_attn.bias", 3*hSize)
	if err != nil {
		return err
	}
	l.qBias = cAttnBias[0:hSize]
	l.kBias = cAttnBias[hSize : 2*hSize]
	l.vBias = cAttnBias[2*hSize : 3*hSize]

	cProj, err := viewTensor(store, pfx+"attn.c_proj.weight", hSize, hSize)
	if err != nil {
		return err
	}
	l.oWeight = transposedMatrix(cProj, hSize, 0)
	if l.oBias, err = readTensor(store, pfx+"attn.c_proj.bias", hSize); err != nil {
		return err
	}

	if l.mlpPreNorm, err = readTensor(store, pfx+"ln_2.weight", hSize); err != nil {
		return err
	}
	if l.mlpPreNormBias, err = readTensor(store, pfx+"ln_2.bias", hSize); err != nil {
		return err
	}

	cFC, err := viewTensor(store, pfx+"mlp.c_fc.weight", hSize, inter)
	if err != nil {
		return err
	}
	l.upWeight = transposedMatrix(cFC, inter, 0)
	if l.upBias, err = readTensor(store, pfx+"mlp.c_fc.bias", inter); err != nil {
		return err
	}

	mlpProj, err := viewTensor(store, pfx+"mlp.c_proj.weight", inter, hSize)
	if err != nil {
		return err
	}
	l.downWeight = transposedMatrix(mlpProj, hSize, 0)
	if l.downBias, err = readTensor(store, pfx+"mlp.c_proj.bias", hSize); err != nil {
		return err
	}
	return nil
}
