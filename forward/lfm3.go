// LFM3 decoder layer loader (Lfm3DecoderLayer, Lfm3Attention, Lfm3ShortConv,
// Lfm3MLP in modeling_lfm3.py). The forward is the shared one: conv layers run
// evalShortConv (LFM2's operator, unchanged), attention layers run
// Model.attention with per-head QK RMSNorm, RoPE, an optional sliding window
// and a per-head sigmoid output gate, and the sandwich norms are the
// attnPostNorm / mlpPostNorm slots.

package forward

import (
	"github.com/townsendmerino/refforward/config"
	"github.com/townsendmerino/refforward/safetensors"
)

// loadLFM3Layer loads one Lfm3DecoderLayer:
//
//	x = x + post_operator_norm(op(operator_norm(x)))
//	x = x + post_ffn_norm(feed_forward(ffn_norm(x)))
//
// where op is conv.* (a conv layer) or self_attn.* (a full_attention or
// sliding_attention layer), feed_forward is the SwiGLU w2(silu(w1(x)) * w3(x)),
// and the two post norms exist only with use_sandwich_norm.
func loadLFM3Layer(cfg config.Llama, lc config.LayerConfig, store *safetensors.Store, pfx string, l *llamaLayer) error {
	hSize := cfg.HiddenSize
	inter := l.intermediateSize
	var err error

	if l.attnPreNorm, err = readTensor(store, pfx+"operator_norm.weight", hSize); err != nil {
		return err
	}
	if l.mlpPreNorm, err = readTensor(store, pfx+"ffn_norm.weight", hSize); err != nil {
		return err
	}
	if cfg.NormPlacement == config.NormSandwich {
		if l.attnPostNorm, err = readTensor(store, pfx+"post_operator_norm.weight", hSize); err != nil {
			return err
		}
		if l.mlpPostNorm, err = readTensor(store, pfx+"post_ffn_norm.weight", hSize); err != nil {
			return err
		}
	}

	if lc.IsShortConv {
		if l.shortConv, err = loadLFM2ShortConv(cfg, store, pfx+"conv."); err != nil {
			return err
		}
	} else {
		if err = loadLFM3Attention(cfg, store, pfx+"self_attn.", l); err != nil {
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

// loadLFM3Attention loads Lfm3Attention's bias-free q/k/v/o projections, the
// per-head q_norm / k_norm weights ([head_dim]), and gate_proj ([heads,
// hidden]), whose sigmoid over the attention input scales each head's output
// before o_proj.
func loadLFM3Attention(cfg config.Llama, store *safetensors.Store, pfx string, l *llamaLayer) error {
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
	if v, err = viewTensor(store, pfx+"o_proj.weight", hSize, qDim); err != nil {
		return err
	}
	l.oWeight = contigMatrix(v)
	if l.qNorm, err = readTensor(store, pfx+"q_norm.weight", headDim); err != nil {
		return err
	}
	if l.kNorm, err = readTensor(store, pfx+"k_norm.weight", headDim); err != nil {
		return err
	}
	if v, err = viewTensor(store, pfx+"gate_proj.weight", l.numHeads, hSize); err != nil {
		return err
	}
	l.attnGateWeight = contigMatrix(v)
	l.attnGateAct = cfg.AttnGateAct
	return nil
}
