// Checkpoint loaders for Gated DeltaNet linear-attention layers across
// qwen3_next, qwen3_5, qwen3_5_moe, olmo_hybrid, and olmicro. Each family's tensor
// layout maps onto the uniform gatedDeltaNetLayer struct evaluated in
// forward/deltanet.go.

package forward

import (
	"fmt"

	"github.com/townsendmerino/refforward/config"
	"github.com/townsendmerino/refforward/safetensors"
)

// loadDeltaNetLayer loads one Gated DeltaNet linear_attn submodule according
// to cfg.ModelType's checkpoint tensor layout.
func loadDeltaNetLayer(cfg config.Llama, store *safetensors.Store, pfx string) (*gatedDeltaNetLayer, error) {
	switch cfg.ModelType {
	case "qwen3_next":
		return loadQwen3NextDeltaNet(cfg, store, pfx+"linear_attn.")
	case "qwen3_5", "qwen3_5_moe", "sensenova_loop":
		return loadQwen35DeltaNet(cfg, store, pfx+"linear_attn.")
	case "olmo_hybrid", "olmicro":
		// OlmicroGatedDeltaNet has OlmoHybridGatedDeltaNet's tensors and recurrence.
		return loadOlmoHybridDeltaNet(cfg, store, pfx+"linear_attn.")
	default:
		return nil, fmt.Errorf("gated DeltaNet loader is not implemented for %q", cfg.ModelType)
	}
}

// loadQwen3NextDeltaNet loads Qwen3NextGatedDeltaNet's group-interleaved
// in_proj_qkvz and in_proj_ba tensors as zero-copy groupedMatrix views
// (matching fix_query_key_value_ordering), plus conv1d, dt_bias, A_log, norm,
// and out_proj.
func loadQwen3NextDeltaNet(cfg config.Llama, store *safetensors.Store, pfx string) (*gatedDeltaNetLayer, error) {
	dn := cfg.DeltaNet
	hSize := cfg.HiddenSize
	keyDim := dn.NumKeyHeads * dn.KeyHeadDim
	valueDim := dn.NumValueHeads * dn.ValueHeadDim
	convDim := 2*keyDim + valueDim
	vPerK := dn.NumValueHeads / dn.NumKeyHeads
	vBlock := vPerK * dn.ValueHeadDim
	qkvzStride := 2*dn.KeyHeadDim + 2*vBlock
	baStride := 2 * vPerK

	qkvzView, err := viewTensor(store, pfx+"in_proj_qkvz.weight", 2*keyDim+2*valueDim, hSize)
	if err != nil {
		return nil, err
	}
	baView, err := viewTensor(store, pfx+"in_proj_ba.weight", 2*dn.NumValueHeads, hSize)
	if err != nil {
		return nil, err
	}
	convW, err := readTensor(store, pfx+"conv1d.weight", convDim, 1, dn.ConvKernelDim)
	if err != nil {
		return nil, err
	}
	dtBias, err := readTensor(store, pfx+"dt_bias", dn.NumValueHeads)
	if err != nil {
		return nil, err
	}
	aLog, err := readTensor(store, pfx+"A_log", dn.NumValueHeads)
	if err != nil {
		return nil, err
	}
	normW, err := readTensor(store, pfx+"norm.weight", dn.ValueHeadDim)
	if err != nil {
		return nil, err
	}
	outView, err := viewTensor(store, pfx+"out_proj.weight", hSize, valueDim)
	if err != nil {
		return nil, err
	}

	return &gatedDeltaNetLayer{
		qProj:          groupedMatrix(qkvzView, dn.KeyHeadDim, qkvzStride, 0),
		kProj:          groupedMatrix(qkvzView, dn.KeyHeadDim, qkvzStride, dn.KeyHeadDim),
		vProj:          groupedMatrix(qkvzView, vBlock, qkvzStride, 2*dn.KeyHeadDim),
		zProj:          groupedMatrix(qkvzView, vBlock, qkvzStride, 2*dn.KeyHeadDim+vBlock),
		bProj:          groupedMatrix(baView, vPerK, baStride, 0),
		aProj:          groupedMatrix(baView, vPerK, baStride, vPerK),
		convWeight:     convW,
		dtBias:         dtBias,
		aLog:           aLog,
		normWeight:     normW,
		outProj:        contigMatrix(outView),
		numKHeads:      dn.NumKeyHeads,
		numVHeads:      dn.NumValueHeads,
		headKDim:       dn.KeyHeadDim,
		headVDim:       dn.ValueHeadDim,
		convKernel:     dn.ConvKernelDim,
		allowNegEigval: dn.AllowNegEigval,
		normEps:        dn.NormEps,
	}, nil
}

// loadQwen35DeltaNet loads Qwen3.5 / Qwen3.5-MoE's unfused Gated DeltaNet
// projections (in_proj_qkv, in_proj_z, in_proj_b, in_proj_a), conv1d, dt_bias,
// A_log, norm, and out_proj.
func loadQwen35DeltaNet(cfg config.Llama, store *safetensors.Store, pfx string) (*gatedDeltaNetLayer, error) {
	dn := cfg.DeltaNet
	hSize := cfg.HiddenSize
	keyDim := dn.NumKeyHeads * dn.KeyHeadDim
	valueDim := dn.NumValueHeads * dn.ValueHeadDim
	convDim := 2*keyDim + valueDim

	qkvView, err := viewTensor(store, pfx+"in_proj_qkv.weight", convDim, hSize)
	if err != nil {
		return nil, err
	}
	qView, err := qkvView.SliceRows(0, keyDim)
	if err != nil {
		return nil, err
	}
	kView, err := qkvView.SliceRows(keyDim, 2*keyDim)
	if err != nil {
		return nil, err
	}
	vView, err := qkvView.SliceRows(2*keyDim, convDim)
	if err != nil {
		return nil, err
	}
	zView, err := viewTensor(store, pfx+"in_proj_z.weight", valueDim, hSize)
	if err != nil {
		return nil, err
	}
	bView, err := viewTensor(store, pfx+"in_proj_b.weight", dn.NumValueHeads, hSize)
	if err != nil {
		return nil, err
	}
	aView, err := viewTensor(store, pfx+"in_proj_a.weight", dn.NumValueHeads, hSize)
	if err != nil {
		return nil, err
	}
	convW, err := readTensor(store, pfx+"conv1d.weight", convDim, 1, dn.ConvKernelDim)
	if err != nil {
		return nil, err
	}
	dtBias, err := readTensor(store, pfx+"dt_bias", dn.NumValueHeads)
	if err != nil {
		return nil, err
	}
	aLog, err := readTensor(store, pfx+"A_log", dn.NumValueHeads)
	if err != nil {
		return nil, err
	}
	normW, err := readTensor(store, pfx+"norm.weight", dn.ValueHeadDim)
	if err != nil {
		return nil, err
	}
	outView, err := viewTensor(store, pfx+"out_proj.weight", hSize, valueDim)
	if err != nil {
		return nil, err
	}

	return &gatedDeltaNetLayer{
		qProj:          contigMatrix(qView),
		kProj:          contigMatrix(kView),
		vProj:          contigMatrix(vView),
		zProj:          contigMatrix(zView),
		bProj:          contigMatrix(bView),
		aProj:          contigMatrix(aView),
		convWeight:     convW,
		dtBias:         dtBias,
		aLog:           aLog,
		normWeight:     normW,
		outProj:        contigMatrix(outView),
		numKHeads:      dn.NumKeyHeads,
		numVHeads:      dn.NumValueHeads,
		headKDim:       dn.KeyHeadDim,
		headVDim:       dn.ValueHeadDim,
		convKernel:     dn.ConvKernelDim,
		allowNegEigval: dn.AllowNegEigval,
		normEps:        dn.NormEps,
	}, nil
}

// loadOlmoHybridDeltaNet loads OlmoHybridGatedDeltaNet's fully separate
// q_proj, k_proj, v_proj, g_proj, b_proj, a_proj, o_proj, o_norm, dt_bias,
// A_log, and either split q_conv1d/k_conv1d/v_conv1d (released checkpoint
// layout) or combined conv1d.weight.
func loadOlmoHybridDeltaNet(cfg config.Llama, store *safetensors.Store, pfx string) (*gatedDeltaNetLayer, error) {
	dn := cfg.DeltaNet
	hSize := cfg.HiddenSize
	keyDim := dn.NumKeyHeads * dn.KeyHeadDim
	valueDim := dn.NumValueHeads * dn.ValueHeadDim
	convDim := 2*keyDim + valueDim

	qView, err := viewTensor(store, pfx+"q_proj.weight", keyDim, hSize)
	if err != nil {
		return nil, err
	}
	kView, err := viewTensor(store, pfx+"k_proj.weight", keyDim, hSize)
	if err != nil {
		return nil, err
	}
	vView, err := viewTensor(store, pfx+"v_proj.weight", valueDim, hSize)
	if err != nil {
		return nil, err
	}
	gView, err := viewTensor(store, pfx+"g_proj.weight", valueDim, hSize)
	if err != nil {
		return nil, err
	}
	bView, err := viewTensor(store, pfx+"b_proj.weight", dn.NumValueHeads, hSize)
	if err != nil {
		return nil, err
	}
	aView, err := viewTensor(store, pfx+"a_proj.weight", dn.NumValueHeads, hSize)
	if err != nil {
		return nil, err
	}

	var convW []float64
	if store.Has(pfx + "q_conv1d.weight") {
		qc, err := readTensor(store, pfx+"q_conv1d.weight", keyDim, 1, dn.ConvKernelDim)
		if err != nil {
			return nil, err
		}
		kc, err := readTensor(store, pfx+"k_conv1d.weight", keyDim, 1, dn.ConvKernelDim)
		if err != nil {
			return nil, err
		}
		vc, err := readTensor(store, pfx+"v_conv1d.weight", valueDim, 1, dn.ConvKernelDim)
		if err != nil {
			return nil, err
		}
		convW = make([]float64, 0, convDim*dn.ConvKernelDim)
		convW = append(convW, qc...)
		convW = append(convW, kc...)
		convW = append(convW, vc...)
	} else {
		convW, err = readTensor(store, pfx+"conv1d.weight", convDim, 1, dn.ConvKernelDim)
		if err != nil {
			return nil, err
		}
	}

	dtBias, err := readTensor(store, pfx+"dt_bias", dn.NumValueHeads)
	if err != nil {
		return nil, err
	}
	aLog, err := readTensor(store, pfx+"A_log", dn.NumValueHeads)
	if err != nil {
		return nil, err
	}
	normW, err := readTensor(store, pfx+"o_norm.weight", dn.ValueHeadDim)
	if err != nil {
		return nil, err
	}
	outView, err := viewTensor(store, pfx+"o_proj.weight", hSize, valueDim)
	if err != nil {
		return nil, err
	}

	return &gatedDeltaNetLayer{
		qProj:          contigMatrix(qView),
		kProj:          contigMatrix(kView),
		vProj:          contigMatrix(vView),
		zProj:          contigMatrix(gView),
		bProj:          contigMatrix(bView),
		aProj:          contigMatrix(aView),
		convWeight:     convW,
		dtBias:         dtBias,
		aLog:           aLog,
		normWeight:     normW,
		outProj:        contigMatrix(outView),
		numKHeads:      dn.NumKeyHeads,
		numVHeads:      dn.NumValueHeads,
		headKDim:       dn.KeyHeadDim,
		headVDim:       dn.ValueHeadDim,
		convKernel:     dn.ConvKernelDim,
		allowNegEigval: dn.AllowNegEigval,
		normEps:        dn.NormEps,
	}, nil
}
