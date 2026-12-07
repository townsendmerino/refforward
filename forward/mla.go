// Multi-head Latent Attention (MLA) loading and forward pass for DeepSeek V2,
// DeepSeek V3, Kimi K2, and the MLA layers of bailing_hybrid.
//
// Each step mirrors Hugging Face's DeepseekV2Attention and DeepseekV3Attention:
//   1. Queries: either direct q_proj (q_lora_rank == null) or low-rank
//      q_a_proj -> q_a_layernorm -> q_b_proj, producing [nHeads, qk_nope + qk_rope].
//   2. Compressed KV: kv_a_proj_with_mqa splits into kv_nope ([kv_lora_rank],
//      normalized by kv_a_layernorm) and a shared single-head k_rot ([qk_rope_head_dim]).
//   3. Decoupled RoPE on q_rot and k_rot only (V2 complex-form pairwise, V3/Kimi
//      rope_interleave pair-to-half-split, or NeoX rotate_half when rope_interleave=false).
//   4. Expand kv_nope through kv_b_proj into per-head [k_nope, v], broadcast k_rot
//      across heads to form full keys [k_nope || k_rot], and run scaled dot-product
//      attention through the shared attendHeads helper with separate v_head_dim.
//   5. Project concatenated [nHeads * v_head_dim] head outputs via o_proj.

package forward

import (
	"github.com/townsendmerino/refforward/config"
	"github.com/townsendmerino/refforward/safetensors"
)

// mlaLatentNormEps matches HF's DeepseekV2Attention and DeepseekV3Attention,
// which construct q_a_layernorm and kv_a_layernorm with DeepseekV{2,3}RMSNorm's
// default eps=1e-6 rather than config.rms_norm_eps.
const mlaLatentNormEps = 1e-6

// mlaLayer holds one decoder layer's Multi-head Latent Attention weight views,
// latent RMSNorm weights, and optional attention biases.
type mlaLayer struct {
	qWeight   weightMatrix // direct q_proj when QLoRARank == 0: [nHeads*qkHeadDim, hiddenSize]
	qAWeight  weightMatrix // q_a_proj when QLoRARank > 0: [qLoRARank, hiddenSize]
	qABias    []float64    // optional q_a_proj.bias when attention_bias=true
	qANorm    []float64    // q_a_layernorm.weight [qLoRARank]
	qBWeight  weightMatrix // q_b_proj when QLoRARank > 0: [nHeads*qkHeadDim, qLoRARank]
	kvAWeight weightMatrix // kv_a_proj_with_mqa: [kvLoRARank + qkRopeHeadDim, hiddenSize]
	kvABias   []float64    // optional kv_a_proj_with_mqa.bias when attention_bias=true
	kvANorm   []float64    // kv_a_layernorm.weight [kvLoRARank]
	kvBWeight weightMatrix // kv_b_proj: [nHeads*(qkNopeHeadDim + vHeadDim), kvLoRARank]
	oWeight   weightMatrix // o_proj: [hiddenSize, nHeads*vHeadDim]
	oBias     []float64    // optional o_proj.bias when attention_bias=true
}

// loadMLAAttention loads one layer's Multi-head Latent Attention tensors from
// store, validating every shape against cfg.MLA.
func loadMLAAttention(cfg config.Llama, store *safetensors.Store, pfx string) (*mlaLayer, error) {
	mlaCfg := cfg.MLA
	hSize := cfg.HiddenSize
	nHeads := cfg.NumAttentionHeads
	qkHeadDim := mlaCfg.QKHeadDim()
	kvOutDim := nHeads * (mlaCfg.QKNopeHeadDim + mlaCfg.VHeadDim)
	vDim := nHeads * mlaCfg.VHeadDim

	attnPfx := pfx + "self_attn."
	oProjName := "o_proj"
	if cfg.ModelType == "bailing_hybrid" {
		attnPfx = pfx + "attention."
		oProjName = "dense"
	}
	m := &mlaLayer{}

	if mlaCfg.QLoRARank == 0 {
		qv, err := viewTensor(store, attnPfx+"q_proj.weight", nHeads*qkHeadDim, hSize)
		if err != nil {
			return nil, err
		}
		m.qWeight = contigMatrix(qv)
	} else {
		qav, err := viewTensor(store, attnPfx+"q_a_proj.weight", mlaCfg.QLoRARank, hSize)
		if err != nil {
			return nil, err
		}
		m.qAWeight = contigMatrix(qav)
		if cfg.AttentionBias {
			if m.qABias, err = readTensor(store, attnPfx+"q_a_proj.bias", mlaCfg.QLoRARank); err != nil {
				return nil, err
			}
		}
		if m.qANorm, err = readTensor(store, attnPfx+"q_a_layernorm.weight", mlaCfg.QLoRARank); err != nil {
			return nil, err
		}
		qbv, err := viewTensor(store, attnPfx+"q_b_proj.weight", nHeads*qkHeadDim, mlaCfg.QLoRARank)
		if err != nil {
			return nil, err
		}
		m.qBWeight = contigMatrix(qbv)
	}

	kvADim := mlaCfg.KVLoRARank + mlaCfg.QKRopeHeadDim
	kvav, err := viewTensor(store, attnPfx+"kv_a_proj_with_mqa.weight", kvADim, hSize)
	if err != nil {
		return nil, err
	}
	m.kvAWeight = contigMatrix(kvav)
	if cfg.AttentionBias {
		if m.kvABias, err = readTensor(store, attnPfx+"kv_a_proj_with_mqa.bias", kvADim); err != nil {
			return nil, err
		}
	}
	if m.kvANorm, err = readTensor(store, attnPfx+"kv_a_layernorm.weight", mlaCfg.KVLoRARank); err != nil {
		return nil, err
	}

	kvbv, err := viewTensor(store, attnPfx+"kv_b_proj.weight", kvOutDim, mlaCfg.KVLoRARank)
	if err != nil {
		return nil, err
	}
	m.kvBWeight = contigMatrix(kvbv)

	ov, err := viewTensor(store, attnPfx+oProjName+".weight", hSize, vDim)
	if err != nil {
		return nil, err
	}
	m.oWeight = contigMatrix(ov)
	if cfg.AttentionBias {
		if m.oBias, err = readTensor(store, attnPfx+oProjName+".bias", hSize); err != nil {
			return nil, err
		}
	}
	return m, nil
}

// projectMLAQueries projects hidden states h into [seqLen][nHeads*qkHeadDim]
// queries via either direct q_proj (q_lora_rank == 0) or q_a_proj ->
// q_a_layernorm -> q_b_proj.
func projectMLAQueries(h [][]float64, mla *mlaLayer, cfg config.MLAConfig, nHeads, hSize int) [][]float64 {
	qDim := nHeads * cfg.QKHeadDim()
	if cfg.QLoRARank == 0 {
		return linearBatch(h, mla.qWeight, nil, qDim, hSize)
	}
	qLatent := linearBatch(h, mla.qAWeight, mla.qABias, cfg.QLoRARank, hSize)
	for pos := range qLatent {
		qLatent[pos] = rmsNorm(qLatent[pos], mla.qANorm, mlaLatentNormEps)
	}
	return linearBatch(qLatent, mla.qBWeight, nil, qDim, cfg.QLoRARank)
}

// projectMLAKVLatent projects hidden states h through kv_a_proj_with_mqa and
// splits each position into the RMSNorm-normalized KV latent ([kv_lora_rank])
// and the single-head rotary key component k_rot ([qk_rope_head_dim]).
func projectMLAKVLatent(h [][]float64, mla *mlaLayer, cfg config.MLAConfig, hSize int) (kvLatent, kRot [][]float64) {
	kvADim := cfg.KVLoRARank + cfg.QKRopeHeadDim
	compressed := linearBatch(h, mla.kvAWeight, mla.kvABias, kvADim, hSize)
	kvLatent = make([][]float64, len(h))
	kRot = make([][]float64, len(h))
	for pos, row := range compressed {
		kvLatent[pos] = rmsNorm(row[:cfg.KVLoRARank], mla.kvANorm, mlaLatentNormEps)
		kRot[pos] = append([]float64(nil), row[cfg.KVLoRARank:]...)
	}
	return kvLatent, kRot
}

// rotateMLAHeads applies decoupled RoPE in place to the trailing qk_rope_head_dim
// channels of every query head in qs and to the single shared k_rot head at each
// position.
func rotateMLAHeads(qs, kRot [][]float64, layer *llamaLayer, cfg config.MLAConfig, nHeads int, positions [][3]int) {
	qkNope := cfg.QKNopeHeadDim
	qkRope := cfg.QKRopeHeadDim
	qkHeadDim := cfg.QKHeadDim()
	for pos := range qs {
		if cfg.RopeInterleave {
			applyRoPEInterleave(kRot[pos], 1, qkRope, positions[pos], layer.invFreq, layer.ropeAttnFactor)
			for hd := range nHeads {
				qRotHead := qs[pos][hd*qkHeadDim+qkNope : (hd+1)*qkHeadDim]
				applyRoPEInterleave(qRotHead, 1, qkRope, positions[pos], layer.invFreq, layer.ropeAttnFactor)
			}
		} else {
			applyRoPE(kRot[pos], 1, qkRope, positions[pos], layer.invFreq, layer.ropeAttnFactor, layer.mropeLayout, nil)
			for hd := range nHeads {
				qRotHead := qs[pos][hd*qkHeadDim+qkNope : (hd+1)*qkHeadDim]
				applyRoPE(qRotHead, 1, qkRope, positions[pos], layer.invFreq, layer.ropeAttnFactor, layer.mropeLayout, nil)
			}
		}
	}
}

// expandMLAKV projects the normalized KV latent through kv_b_proj into per-head
// (k_nope, v) pairs and broadcasts the rotated shared k_rot across all heads to
// assemble full keys [nHeads*qkHeadDim] and values [nHeads*vHeadDim].
func expandMLAKV(kvLatent, kRot [][]float64, mla *mlaLayer, cfg config.MLAConfig, nHeads int) (ks, vs [][]float64) {
	qkNope := cfg.QKNopeHeadDim
	qkHeadDim := cfg.QKHeadDim()
	vHeadDim := cfg.VHeadDim
	kvStride := qkNope + vHeadDim

	expanded := linearBatch(kvLatent, mla.kvBWeight, nil, nHeads*kvStride, cfg.KVLoRARank)
	seqLen := len(kvLatent)
	ks = make([][]float64, seqLen)
	vs = make([][]float64, seqLen)
	for pos := range seqLen {
		kRow := make([]float64, nHeads*qkHeadDim)
		vRow := make([]float64, nHeads*vHeadDim)
		for hd := range nHeads {
			src := expanded[pos][hd*kvStride : (hd+1)*kvStride]
			copy(kRow[hd*qkHeadDim:hd*qkHeadDim+qkNope], src[:qkNope])
			copy(kRow[hd*qkHeadDim+qkNope:(hd+1)*qkHeadDim], kRot[pos])
			copy(vRow[hd*vHeadDim:(hd+1)*vHeadDim], src[qkNope:])
		}
		ks[pos] = kRow
		vs[pos] = vRow
	}
	return ks, vs
}

// mlaAttention evaluates Multi-head Latent Attention for one decoder layer and
// returns the output projection [seqLen][hiddenSize].
func (m *Model) mlaAttention(layer *llamaLayer, h [][]float64, positions [][3]int, bidirSpans [][2]int) [][]float64 {
	mlaCfg := m.cfg.MLA
	hSize := m.cfg.HiddenSize
	nHeads := layer.numHeads

	qs := projectMLAQueries(h, layer.mla, mlaCfg, nHeads, hSize)
	kvLatent, kRot := projectMLAKVLatent(h, layer.mla, mlaCfg, hSize)
	rotateMLAHeads(qs, kRot, layer, mlaCfg, nHeads, positions)
	ks, vs := expandMLAKV(kvLatent, kRot, layer.mla, mlaCfg, nHeads)

	attnOuts := attendHeads(qs, ks, vs, attnSpec{
		nHeads:   nHeads,
		nKV:      nHeads,
		headDim:  mlaCfg.QKHeadDim(),
		vHeadDim: mlaCfg.VHeadDim,
		scale:    m.cfg.AttentionScale,
		keyRange: func(pos int) (int, int) {
			return attnKeyRange(pos, layer.slidingWindow, layer.chunkSize, bidirSpans)
		},
	})
	if layer.attnGateAct != config.AttnGateNone {
		applyAttnOutputGate(attnOuts, h, layer.attnGateWeight, nil, layer.attnGateAct, layer.attnGatePerElement, nHeads, mlaCfg.VHeadDim, hSize)
	}
	return linearBatch(attnOuts, layer.mla.oWeight, layer.mla.oBias, hSize, nHeads*mlaCfg.VHeadDim)
}
