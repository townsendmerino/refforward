// Layer weight loaders for RoPE / GLU / MoE bidirectional encoder variants:
// nomic_bert (NomicBertBlock: fused Wqkv, SwiGLU/GeGLU/GELU or NomicMoELayer)
// and gte (GteLayer: packed/separate QKV, fused up_gate_proj GeGLU).

package forward

import (
	"github.com/townsendmerino/refforward/config"
	"github.com/townsendmerino/refforward/safetensors"
)

// loadPackedEncoderQKV splits a contiguous [Q || K || V] weight tensor of shape
// [3*hSize, hSize] into zero-copy row-range views on l, and splits the optional
// [3*hSize] bias tensor into three slices when hasBias is true.
func loadPackedEncoderQKV(store *safetensors.Store, weightName, biasName string, hasBias bool, hSize int, l *encoderLayer) error {
	qkv, err := viewTensor(store, weightName, 3*hSize, hSize)
	if err != nil {
		return err
	}
	qView, err := qkv.SliceRows(0, hSize)
	if err != nil {
		return err
	}
	kView, err := qkv.SliceRows(hSize, 2*hSize)
	if err != nil {
		return err
	}
	vView, err := qkv.SliceRows(2*hSize, 3*hSize)
	if err != nil {
		return err
	}
	l.qWeight = contigMatrix(qView)
	l.kWeight = contigMatrix(kView)
	l.vWeight = contigMatrix(vView)

	if hasBias {
		qkvBias, err := readTensor(store, biasName, 3*hSize)
		if err != nil {
			return err
		}
		l.qBias = qkvBias[0:hSize]
		l.kBias = qkvBias[hSize : 2*hSize]
		l.vBias = qkvBias[2*hSize : 3*hSize]
	}
	return nil
}

func loadEncoderNormWeights(store *safetensors.Store, prefix string, hSize int, kind config.EncoderLayerNormType) (w, b []float64, err error) {
	w, err = readTensor(store, prefix+"weight", hSize)
	if err != nil {
		return nil, nil, err
	}
	if kind == config.EncNormLayerNorm {
		b, err = readTensor(store, prefix+"bias", hSize)
		if err != nil {
			return nil, nil, err
		}
	}
	return w, b, nil
}

// loadNomicLayer binds one NomicBertBlock's weights under pfx
// ("encoder.layers.{i}."). Attention uses fused attn.Wqkv and attn.out_proj
// with optional biases controlled by cfg.QKVProjBias; FFN is either
// NomicMoELayer (odd layers when moe_every_n_layers > 0), NomciBertGatedMLP
// (fc11=up, fc12=gate, fc2=down), or NomicBertMLP (fc1, fc2).
func loadNomicLayer(cfg config.Encoder, store *safetensors.Store, pfx string, layerIdx int, l *encoderLayer) error {
	hSize := cfg.HiddenSize
	interSize := cfg.IntermediateSize

	if err := loadPackedEncoderQKV(store, pfx+"attn.Wqkv.weight", pfx+"attn.Wqkv.bias", cfg.QKVProjBias, hSize, l); err != nil {
		return err
	}
	ov, err := viewTensor(store, pfx+"attn.out_proj.weight", hSize, hSize)
	if err != nil {
		return err
	}
	l.oWeight = contigMatrix(ov)
	if cfg.QKVProjBias {
		if l.oBias, err = readTensor(store, pfx+"attn.out_proj.bias", hSize); err != nil {
			return err
		}
	}

	if l.attnLN, l.attnLNBias, err = loadEncoderNormWeights(store, pfx+"norm1.", hSize, cfg.LayerNormType); err != nil {
		return err
	}

	switch {
	case cfg.IsMoELayer(layerIdx):
		l.moe, err = loadNomicMoELayer(cfg, store, pfx)
		if err != nil {
			return err
		}
	case cfg.MLPType == config.EncMLPGated:
		// NomciBertGatedMLP: y = fc11(x) * act(fc12(x)); fc11 is up, fc12 is gate.
		upV, err := viewTensor(store, pfx+"mlp.fc11.weight", interSize, hSize)
		if err != nil {
			return err
		}
		l.upWeight = contigMatrix(upV)
		gateV, err := viewTensor(store, pfx+"mlp.fc12.weight", interSize, hSize)
		if err != nil {
			return err
		}
		l.gateWeight = contigMatrix(gateV)
		if cfg.MLPFC1Bias {
			if l.upBias, err = readTensor(store, pfx+"mlp.fc11.bias", interSize); err != nil {
				return err
			}
			if l.gateBias, err = readTensor(store, pfx+"mlp.fc12.bias", interSize); err != nil {
				return err
			}
		}
		outV, err := viewTensor(store, pfx+"mlp.fc2.weight", hSize, interSize)
		if err != nil {
			return err
		}
		l.outWeight = contigMatrix(outV)
		if cfg.MLPFC2Bias {
			if l.outBias, err = readTensor(store, pfx+"mlp.fc2.bias", hSize); err != nil {
				return err
			}
		}
	default:
		fc1V, err := viewTensor(store, pfx+"mlp.fc1.weight", interSize, hSize)
		if err != nil {
			return err
		}
		l.interWeight = contigMatrix(fc1V)
		if cfg.MLPFC1Bias {
			if l.interBias, err = readTensor(store, pfx+"mlp.fc1.bias", interSize); err != nil {
				return err
			}
		}
		fc2V, err := viewTensor(store, pfx+"mlp.fc2.weight", hSize, interSize)
		if err != nil {
			return err
		}
		l.outWeight = contigMatrix(fc2V)
		if cfg.MLPFC2Bias {
			if l.outBias, err = readTensor(store, pfx+"mlp.fc2.bias", hSize); err != nil {
				return err
			}
		}
	}

	if l.outLN, l.outLNBias, err = loadEncoderNormWeights(store, pfx+"norm2.", hSize, cfg.LayerNormType); err != nil {
		return err
	}
	return nil
}

// loadGTELayer binds one GteLayer's weights under pfx ("encoder.layer.{i}.").
// Attention uses packed attention.qkv_proj (or separate q_proj/k_proj/v_proj
// when pack_qkv=false) and attention.o_proj, all with bias. GteGatedMLP uses
// bias-free fused mlp.up_gate_proj laid out as [up || gate] (first half up,
// second half gate, per torch.split(up_gate, intermediate_size, dim=-1)) and
// mlp.down_proj with bias.
func loadGTELayer(cfg config.Encoder, store *safetensors.Store, pfx string, l *encoderLayer) error {
	hSize := cfg.HiddenSize
	interSize := cfg.IntermediateSize

	if cfg.PackQKV {
		if err := loadPackedEncoderQKV(store, pfx+"attention.qkv_proj.weight", pfx+"attention.qkv_proj.bias", true, hSize, l); err != nil {
			return err
		}
	} else {
		var v safetensors.View
		var err error
		if v, err = viewTensor(store, pfx+"attention.q_proj.weight", hSize, hSize); err != nil {
			return err
		}
		l.qWeight = contigMatrix(v)
		if l.qBias, err = readTensor(store, pfx+"attention.q_proj.bias", hSize); err != nil {
			return err
		}
		if v, err = viewTensor(store, pfx+"attention.k_proj.weight", hSize, hSize); err != nil {
			return err
		}
		l.kWeight = contigMatrix(v)
		if l.kBias, err = readTensor(store, pfx+"attention.k_proj.bias", hSize); err != nil {
			return err
		}
		if v, err = viewTensor(store, pfx+"attention.v_proj.weight", hSize, hSize); err != nil {
			return err
		}
		l.vWeight = contigMatrix(v)
		if l.vBias, err = readTensor(store, pfx+"attention.v_proj.bias", hSize); err != nil {
			return err
		}
	}

	ov, err := viewTensor(store, pfx+"attention.o_proj.weight", hSize, hSize)
	if err != nil {
		return err
	}
	l.oWeight = contigMatrix(ov)
	if l.oBias, err = readTensor(store, pfx+"attention.o_proj.bias", hSize); err != nil {
		return err
	}

	if l.attnLN, l.attnLNBias, err = loadEncoderNormWeights(store, pfx+"attn_ln.", hSize, cfg.LayerNormType); err != nil {
		return err
	}

	// GteGatedMLP: up_gate_proj has shape [2*inter, hSize] ordered [up || gate].
	upGate, err := viewTensor(store, pfx+"mlp.up_gate_proj.weight", 2*interSize, hSize)
	if err != nil {
		return err
	}
	upView, err := upGate.SliceRows(0, interSize)
	if err != nil {
		return err
	}
	gateView, err := upGate.SliceRows(interSize, 2*interSize)
	if err != nil {
		return err
	}
	l.upWeight = contigMatrix(upView)
	l.gateWeight = contigMatrix(gateView)

	downV, err := viewTensor(store, pfx+"mlp.down_proj.weight", hSize, interSize)
	if err != nil {
		return err
	}
	l.outWeight = contigMatrix(downV)
	if l.outBias, err = readTensor(store, pfx+"mlp.down_proj.bias", hSize); err != nil {
		return err
	}

	if l.outLN, l.outLNBias, err = loadEncoderNormWeights(store, pfx+"mlp_ln.", hSize, cfg.LayerNormType); err != nil {
		return err
	}
	return nil
}
