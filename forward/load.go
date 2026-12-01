// Checkpoint loading for all supported decoder families.
//
// Multimodal checkpoints (glm_ocr, qwen2_5_vl, qwen3_vl) carry vision-tower
// tensors alongside the text decoder; only the text decoder tensors are opened
// and validated, so vision weights (and GLM-OCR's extra MTP layer) are ignored.

package forward

import (
	"fmt"
	"path/filepath"
	"slices"

	"github.com/townsendmerino/refforward/config"
	"github.com/townsendmerino/refforward/safetensors"
)

// Load reads config.json and opens safetensors weights from dir.
// Call Close when done to release memory mappings.
func Load(dir string) (*Model, error) {
	cfg, err := config.LoadFile(filepath.Join(dir, "config.json"))
	if err != nil {
		return nil, err
	}
	store, err := safetensors.OpenDir(dir)
	if err != nil {
		return nil, err
	}
	m, err := loadFromStore(cfg, store)
	if err != nil {
		_ = store.Close()
		return nil, err
	}
	return m, nil
}

// Close releases the underlying safetensors store and any memory mappings.
func (m *Model) Close() error {
	if m == nil || m.store == nil {
		return nil
	}
	m.closed = true
	return m.store.Close()
}

// loadFromStore builds a Model from an open store, checking every tensor's shape
// against cfg. On error the caller still owns store and must close it.
func loadFromStore(cfg config.Llama, store *safetensors.Store) (*Model, error) {
	basePfx, embedName, normName, lmHeadName := textTensorNames(cfg.ModelType, store)

	embed, err := viewTensor(store, embedName, cfg.VocabSize, cfg.HiddenSize)
	if err != nil {
		return nil, err
	}

	layers := make([]llamaLayer, cfg.NumHiddenLayers)
	for i := range cfg.NumHiddenLayers {
		pfx := fmt.Sprintf("%slayers.%d.", basePfx, i)
		switch cfg.ModelType {
		case "phi3":
			err = loadPhi3Layer(cfg, store, pfx, &layers[i])
		case "internlm2":
			err = loadInternLM2Layer(cfg, store, pfx, &layers[i])
		case "spark2_5":
			err = loadSpark25Layer(cfg, store, pfx, &layers[i])
		default:
			err = loadStandardLayer(cfg, store, pfx, &layers[i])
		}
		if err != nil {
			return nil, err
		}
		lc := cfg.Layers[i]
		layers[i].slidingWindow = lc.SlidingWindow
		layers[i].useRoPE = lc.UseRoPE
		if lc.UseRoPE {
			rotaryDim := lc.RoPE.RotaryDim
			if rotaryDim == 0 {
				rotaryDim = cfg.HeadDim
			}
			switch lc.RoPE.Type {
			case "yarn":
				layers[i].invFreq, layers[i].ropeAttnFactor = yarnInvFreq(rotaryDim, lc.RoPE)
			default:
				layers[i].invFreq = ropeInvFreq(rotaryDim, lc.RoPE.Theta)
				layers[i].ropeAttnFactor = 1.0
			}
			layers[i].mropeLayout = lc.RoPE.MRoPELayout
			layers[i].mropeStreams = mropeStreamMap(lc.RoPE.MRoPELayout, lc.RoPE.MRoPESection, rotaryDim/2)
		}
	}

	finalNorm, err := readTensor(store, normName, cfg.HiddenSize)
	if err != nil {
		return nil, err
	}

	lmHead := contigMatrix(embed)
	if !cfg.TieWordEmbeddings {
		v, err := viewTensor(store, lmHeadName, cfg.VocabSize, cfg.HiddenSize)
		if err != nil {
			return nil, err
		}
		lmHead = contigMatrix(v)
	}

	return &Model{
		cfg:         cfg,
		store:       store,
		embedTokens: embed,
		layers:      layers,
		finalNorm:   finalNorm,
		lmHead:      lmHead,
	}, nil
}

// textTensorNames returns the layer prefix and top-level embedding, final-norm,
// and LM-head tensor names for modelType. Multimodal checkpoints store text
// weights under either "model.language_model." (GLM-OCR, Qwen3-VL, v5 Qwen2.5-VL)
// or "model." (v4 Qwen2.5-VL).
func textTensorNames(modelType string, store *safetensors.Store) (basePfx, embedName, normName, lmHeadName string) {
	switch modelType {
	case "internlm2":
		return "model.", "model.tok_embeddings.weight", "model.norm.weight", "output.weight"
	case "spark2_5":
		return "model.", "model.embedding.weight", "model.norm.weight", "lm_head.weight"
	case "glm_ocr", "qwen2_5_vl", "qwen3_vl":
		if store.Has("model.language_model.embed_tokens.weight") {
			return "model.language_model.", "model.language_model.embed_tokens.weight", "model.language_model.norm.weight", "lm_head.weight"
		}
		return "model.", "model.embed_tokens.weight", "model.norm.weight", "lm_head.weight"
	default:
		return "model.", "model.embed_tokens.weight", "model.norm.weight", "lm_head.weight"
	}
}

// loadStandardLayer reads a layer stored with Llama's separate Q/K/V/O
// projection names, plus family-specific norm placement (NormPre, NormPostOnly,
// or NormSandwich), optional QK-norm weights (QKNormPerHead on qwen3/qwen3_vl,
// QKNormWhole on olmo3), and either separate gate/up or fused gate_up (glm_ocr).
func loadStandardLayer(cfg config.Llama, store *safetensors.Store, pfx string, l *llamaLayer) error {
	qDim := cfg.NumAttentionHeads * cfg.HeadDim
	kvDim := cfg.NumKeyValueHeads * cfg.HeadDim
	var err error

	switch cfg.NormPlacement {
	case config.NormPre:
		if l.attnPreNorm, err = readTensor(store, pfx+"input_layernorm.weight", cfg.HiddenSize); err != nil {
			return err
		}
		if l.mlpPreNorm, err = readTensor(store, pfx+"post_attention_layernorm.weight", cfg.HiddenSize); err != nil {
			return err
		}
	case config.NormPostOnly:
		if l.attnPostNorm, err = readTensor(store, pfx+"post_attention_layernorm.weight", cfg.HiddenSize); err != nil {
			return err
		}
		if l.mlpPostNorm, err = readTensor(store, pfx+"post_feedforward_layernorm.weight", cfg.HiddenSize); err != nil {
			return err
		}
	case config.NormSandwich:
		// GLM-OCR 4-norm sandwich (modeling_glm_ocr.py GlmOcrTextDecoderLayer):
		//   attnPreNorm  = input_layernorm          (before self_attn)
		//   attnPostNorm = post_self_attn_layernorm (after self_attn, before residual add)
		//   mlpPreNorm   = post_attention_layernorm (after attn residual add, before mlp)
		//   mlpPostNorm  = post_mlp_layernorm       (after mlp, before residual add)
		if l.attnPreNorm, err = readTensor(store, pfx+"input_layernorm.weight", cfg.HiddenSize); err != nil {
			return err
		}
		if l.attnPostNorm, err = readTensor(store, pfx+"post_self_attn_layernorm.weight", cfg.HiddenSize); err != nil {
			return err
		}
		if l.mlpPreNorm, err = readTensor(store, pfx+"post_attention_layernorm.weight", cfg.HiddenSize); err != nil {
			return err
		}
		if l.mlpPostNorm, err = readTensor(store, pfx+"post_mlp_layernorm.weight", cfg.HiddenSize); err != nil {
			return err
		}
	}

	v, err := viewTensor(store, pfx+"self_attn.q_proj.weight", qDim, cfg.HiddenSize)
	if err != nil {
		return err
	}
	l.qWeight = contigMatrix(v)
	if v, err = viewTensor(store, pfx+"self_attn.k_proj.weight", kvDim, cfg.HiddenSize); err != nil {
		return err
	}
	l.kWeight = contigMatrix(v)
	if v, err = viewTensor(store, pfx+"self_attn.v_proj.weight", kvDim, cfg.HiddenSize); err != nil {
		return err
	}
	l.vWeight = contigMatrix(v)
	if v, err = viewTensor(store, pfx+"self_attn.o_proj.weight", cfg.HiddenSize, qDim); err != nil {
		return err
	}
	l.oWeight = contigMatrix(v)

	if cfg.AttentionBias {
		if l.qBias, err = readTensor(store, pfx+"self_attn.q_proj.bias", qDim); err != nil {
			return err
		}
		if l.kBias, err = readTensor(store, pfx+"self_attn.k_proj.bias", kvDim); err != nil {
			return err
		}
		if l.vBias, err = readTensor(store, pfx+"self_attn.v_proj.bias", kvDim); err != nil {
			return err
		}
		// Qwen2 and Qwen2.5-VL omit o_proj.bias even when QKV biases are present;
		// other bias-enabled families include it.
		if store.Has(pfx + "self_attn.o_proj.bias") {
			if l.oBias, err = readTensor(store, pfx+"self_attn.o_proj.bias", cfg.HiddenSize); err != nil {
				return err
			}
		}
	}

	switch cfg.QKNorm {
	case config.QKNormPerHead:
		if l.qNorm, err = readTensor(store, pfx+"self_attn.q_norm.weight", cfg.HeadDim); err != nil {
			return err
		}
		if l.kNorm, err = readTensor(store, pfx+"self_attn.k_norm.weight", cfg.HeadDim); err != nil {
			return err
		}
	case config.QKNormWhole:
		if l.qNorm, err = readTensor(store, pfx+"self_attn.q_norm.weight", qDim); err != nil {
			return err
		}
		if l.kNorm, err = readTensor(store, pfx+"self_attn.k_norm.weight", kvDim); err != nil {
			return err
		}
	}

	if cfg.ModelType == "glm_ocr" {
		if err := loadFusedGateUp(cfg, store, pfx+"mlp.gate_up_proj.weight", l); err != nil {
			return err
		}
	} else {
		if v, err = viewTensor(store, pfx+"mlp.gate_proj.weight", cfg.IntermediateSize, cfg.HiddenSize); err != nil {
			return err
		}
		l.gateWeight = contigMatrix(v)
		if v, err = viewTensor(store, pfx+"mlp.up_proj.weight", cfg.IntermediateSize, cfg.HiddenSize); err != nil {
			return err
		}
		l.upWeight = contigMatrix(v)
	}
	if v, err = viewTensor(store, pfx+"mlp.down_proj.weight", cfg.HiddenSize, cfg.IntermediateSize); err != nil {
		return err
	}
	l.downWeight = contigMatrix(v)
	return nil
}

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
		l.hasAttnGate = true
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

// viewTensor returns a zero-copy view of a weight matrix, failing unless it is a
// float dtype with exactly wantShape.
func viewTensor(store *safetensors.Store, name string, wantShape ...int) (safetensors.View, error) {
	v, err := store.View(name)
	if err != nil {
		return safetensors.View{}, err
	}
	switch v.DType {
	case "F32", "BF16", "F16":
	default:
		return safetensors.View{}, fmt.Errorf("tensor %q: unsupported dtype %q (want F32, BF16, or F16)", name, v.DType)
	}
	if !slices.Equal(v.Shape, wantShape) {
		return safetensors.View{}, fmt.Errorf("tensor %q: shape %v != expected %v", name, v.Shape, wantShape)
	}
	return v, nil
}

// readTensor decodes a small tensor (a norm weight or a bias) to float64 once at
// load, failing unless it has exactly wantShape.
func readTensor(store *safetensors.Store, name string, wantShape ...int) ([]float64, error) {
	t, err := store.Read(name)
	if err != nil {
		return nil, err
	}
	if !slices.Equal(t.Shape, wantShape) {
		return nil, fmt.Errorf("tensor %q: shape %v != expected %v", name, t.Shape, wantShape)
	}
	return t.Data, nil
}
