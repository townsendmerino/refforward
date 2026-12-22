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
	"strings"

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
	if cfg.Qwen4.Enabled() {
		return loadQwen4Model(cfg, store)
	}
	if cfg.Inkling2Loop.Enabled() {
		return loadInkling2LoopModel(cfg, store)
	}
	basePfx, embedName, normName, lmHeadName := textTensorNames(cfg.ModelType, store)

	embed, err := viewTensor(store, embedName, cfg.VocabSize, cfg.HiddenSize)
	if err != nil {
		return nil, err
	}

	var posEmbed safetensors.View
	if cfg.LearnedPosEmbed {
		posEmbed, err = viewTensor(store, basePfx+"wpe.weight", cfg.MaxPositionEmbeddings, cfg.HiddenSize)
		if err != nil {
			return nil, err
		}
	}

	layers := make([]llamaLayer, cfg.NumHiddenLayers)
	for i := range cfg.NumHiddenLayers {
		pfx := fmt.Sprintf("%slayers.%d.", basePfx, i)
		lc := cfg.Layers[i]
		nHeads := lc.NumAttentionHeads
		if nHeads == 0 {
			nHeads = cfg.NumAttentionHeads
		}
		nKV := lc.NumKeyValueHeads
		if nKV == 0 {
			nKV = cfg.NumKeyValueHeads
		}
		headDim := lc.HeadDim
		if headDim == 0 {
			headDim = cfg.HeadDim
		}
		inter := lc.IntermediateSize
		if inter == 0 {
			inter = cfg.IntermediateSize
		}
		layers[i].numHeads = nHeads
		layers[i].numKVHeads = nKV
		layers[i].headDim = headDim
		layers[i].intermediateSize = inter
		layers[i].vFromK = lc.VFromK
		layers[i].isKVShared = lc.IsKVShared
		layers[i].kvShareSource = lc.KVShareSource
		switch cfg.ModelType {
		case "phi3":
			err = loadPhi3Layer(cfg, store, pfx, &layers[i])
		case "internlm2":
			err = loadInternLM2Layer(cfg, store, pfx, &layers[i])
		case "spark2_5":
			err = loadSpark25Layer(cfg, store, pfx, &layers[i])
		case "gpt2":
			err = loadGPT2Layer(cfg, store, fmt.Sprintf("%sh.%d.", basePfx, i), &layers[i])
		case "gpt_bigcode":
			err = loadGPTBigCodeLayer(cfg, store, fmt.Sprintf("%sh.%d.", basePfx, i), &layers[i])
		case "qwen":
			err = loadQwen1Layer(cfg, store, fmt.Sprintf("%sh.%d.", basePfx, i), &layers[i])
		case "lfm2":
			err = loadLFM2Layer(cfg, lc, store, pfx, &layers[i])
		case "lfm3":
			err = loadLFM3Layer(cfg, lc, store, pfx, &layers[i])
		case "granitemoehybrid":
			err = loadGraniteMoeHybridLayer(cfg, lc, store, pfx, &layers[i])
		case "nemotron_h":
			err = loadNemotronHLayer(cfg, lc, store, pfx, &layers[i])
		default:
			err = loadStandardLayer(cfg, lc, store, pfx, &layers[i])
		}
		if err != nil {
			return nil, err
		}
		if cfg.MHC.Enabled && i >= cfg.MHC.Start && i < cfg.MHC.End {
			if layers[i].mhcAttn, err = loadMHCRouter(cfg, store, pfx+"mhc_attn."); err != nil {
				return nil, err
			}
			if layers[i].mhcFFN, err = loadMHCRouter(cfg, store, pfx+"mhc_ffn."); err != nil {
				return nil, err
			}
		}
		layers[i].slidingWindow = lc.SlidingWindow
		layers[i].chunkSize = lc.ChunkSize
		layers[i].useRoPE = lc.UseRoPE
		if lc.UseRoPE {
			rotaryDim := lc.RoPE.RotaryDim
			if rotaryDim == 0 {
				rotaryDim = headDim
			}
			switch lc.RoPE.Type {
			case "yarn":
				layers[i].invFreq, layers[i].ropeAttnFactor = yarnInvFreq(rotaryDim, lc.RoPE)
			case "proportional":
				layers[i].invFreq = proportionalInvFreq(headDim, lc.RoPE)
				layers[i].ropeAttnFactor = 1.0
			case "linear":
				layers[i].invFreq = linearInvFreq(rotaryDim, lc.RoPE.Theta, lc.RoPE.Factor)
				layers[i].ropeAttnFactor = 1.0
			default:
				layers[i].invFreq = ropeInvFreq(rotaryDim, lc.RoPE.Theta)
				layers[i].ropeAttnFactor = 1.0
			}
			layers[i].mropeLayout = lc.RoPE.MRoPELayout
			layers[i].mropeStreams = mropeStreamMap(lc.RoPE.MRoPELayout, lc.RoPE.MRoPESection, len(layers[i].invFreq))
		}
	}

	var pleModel *gemmaPLEModel
	if cfg.HiddenSizePerLayerInput > 0 {
		pleModel, err = loadGemmaPLEModel(cfg, store, basePfx)
		if err != nil {
			return nil, err
		}
	}

	var finalNorm, finalNormBias []float64
	if cfg.ModelType == "olmo" {
		finalNorm = unitWeight(cfg.HiddenSize)
	} else {
		if finalNorm, err = readTensor(store, normName, cfg.HiddenSize); err != nil {
			return nil, err
		}
		if cfg.NormKind == config.NormLayer {
			// The final LayerNorm's bias sits beside its weight (ln_f.bias, norm.bias).
			finalNormBias, err = readTensor(store, strings.TrimSuffix(normName, "weight")+"bias", cfg.HiddenSize)
			if err != nil {
				return nil, err
			}
		}
	}

	lmHead := contigMatrix(embed)
	if !cfg.TieWordEmbeddings {
		v, err := viewTensor(store, lmHeadName, cfg.VocabSize, cfg.HiddenSize)
		if err != nil {
			return nil, err
		}
		lmHead = contigMatrix(v)
	}

	var embedNorm []float64
	if cfg.EmbedNorm {
		if cfg.ModelType == "muse_glimmer" {
			embedNorm = unitWeight(cfg.HiddenSize)
		} else if embedNorm, err = readTensor(store, basePfx+"embed_norm.weight", cfg.HiddenSize); err != nil {
			return nil, err
		}
	}

	return &Model{
		cfg:           cfg,
		basePfx:       basePfx,
		store:         store,
		embedTokens:   embed,
		embedNorm:     embedNorm,
		posEmbed:      posEmbed,
		layers:        layers,
		finalNorm:     finalNorm,
		finalNormBias: finalNormBias,
		lmHead:        lmHead,
		ple:           pleModel,
	}, nil
}

// textTensorNames returns the layer prefix and top-level embedding, final-norm,
// and LM-head tensor names for modelType. Multimodal checkpoints store text
// weights under either "model.language_model." (GLM-OCR, Qwen3-VL, v5 Qwen2.5-VL)
// or "model." (v4 Qwen2.5-VL); GPT-2 checkpoints store weights under either
// "transformer." (GPT2LMHeadModel) or no prefix (GPT2Model / Hub gpt2).
func textTensorNames(modelType string, store *safetensors.Store) (basePfx, embedName, normName, lmHeadName string) {
	switch modelType {
	case "internlm2":
		return "model.", "model.tok_embeddings.weight", "model.norm.weight", "output.weight"
	case "spark2_5":
		return "model.", "model.embedding.weight", "model.norm.weight", "lm_head.weight"
	case "lfm2", "lfm3":
		return "model.", "model.embed_tokens.weight", "model.embedding_norm.weight", "lm_head.weight"
	case "nemotron_h":
		if store.Has("backbone.embedding.weight") {
			return "backbone.", "backbone.embedding.weight", "backbone.norm_f.weight", "lm_head.weight"
		}
		if store.Has("backbone.embeddings.weight") {
			return "backbone.", "backbone.embeddings.weight", "backbone.norm_f.weight", "lm_head.weight"
		}
		return "model.", "model.embeddings.weight", "model.norm_f.weight", "lm_head.weight"
	case "bailing_hybrid":
		return "model.", "model.word_embeddings.weight", "model.norm.weight", "lm_head.weight"
	case "gpt_bigcode", "qwen":
		return "transformer.", "transformer.wte.weight", "transformer.ln_f.weight", "lm_head.weight"
	case "gpt2":
		if store.Has("transformer.wte.weight") {
			return "transformer.", "transformer.wte.weight", "transformer.ln_f.weight", "lm_head.weight"
		}
		return "", "wte.weight", "ln_f.weight", "lm_head.weight"
	case "glm_ocr", "qwen2_5_vl", "qwen3_vl", "qwen3_vl_moe", "qwen3_5", "qwen3_5_moe", "sensenova_loop", "muse_glimmer":
		if store.Has("model.language_model.embed_tokens.weight") {
			return "model.language_model.", "model.language_model.embed_tokens.weight", "model.language_model.norm.weight", "lm_head.weight"
		}
		return "model.", "model.embed_tokens.weight", "model.norm.weight", "lm_head.weight"
	case "llama4":
		if store.Has("language_model.model.embed_tokens.weight") {
			return "language_model.model.", "language_model.model.embed_tokens.weight", "language_model.model.norm.weight", "language_model.lm_head.weight"
		}
		return "model.", "model.embed_tokens.weight", "model.norm.weight", "lm_head.weight"
	case "gemma3", "gemma4":
		if store.Has("model.language_model.embed_tokens.weight") {
			return "model.language_model.", "model.language_model.embed_tokens.weight", "model.language_model.norm.weight", "lm_head.weight"
		}
		if store.Has("language_model.model.embed_tokens.weight") {
			return "language_model.model.", "language_model.model.embed_tokens.weight", "language_model.model.norm.weight", "language_model.lm_head.weight"
		}
		return "model.", "model.embed_tokens.weight", "model.norm.weight", "lm_head.weight"
	case "qwen3_asr":
		if store.Has("thinker.model.embed_tokens.weight") {
			return "thinker.model.", "thinker.model.embed_tokens.weight", "thinker.model.norm.weight", "thinker.lm_head.weight"
		}
		if store.Has("model.language_model.embed_tokens.weight") {
			return "model.language_model.", "model.language_model.embed_tokens.weight", "model.language_model.norm.weight", "lm_head.weight"
		}
		return "model.", "model.embed_tokens.weight", "model.norm.weight", "lm_head.weight"
	case "mistral", "ministral3":
		if store.Has("model.language_model.embed_tokens.weight") {
			return "model.language_model.", "model.language_model.embed_tokens.weight", "model.language_model.norm.weight", "lm_head.weight"
		}
		if store.Has("language_model.model.embed_tokens.weight") {
			return "language_model.model.", "language_model.model.embed_tokens.weight", "language_model.model.norm.weight", "language_model.lm_head.weight"
		}
		return "model.", "model.embed_tokens.weight", "model.norm.weight", "lm_head.weight"
	case "voxtral":
		if store.Has("language_model.model.embed_tokens.weight") {
			return "language_model.model.", "language_model.model.embed_tokens.weight", "language_model.model.norm.weight", "language_model.lm_head.weight"
		}
		return "model.", "model.embed_tokens.weight", "model.norm.weight", "lm_head.weight"
	default:
		return "model.", "model.embed_tokens.weight", "model.norm.weight", "lm_head.weight"
	}
}

// loadStandardLayer reads a layer stored with Llama's separate Q/K/V/O
// projection names, plus family-specific norm placement (NormPre, NormPostOnly,
// or NormSandwich), optional QK-norm weights (QKNormPerHead, QKNormWhole),
// optional learned attention sinks (Flint), optional attention output gate
// (Laguna), and either dense MLP (separate gate/up, fused gate_up, or Llama 4
// feed_forward) or sparse MoE FFN.
func loadStandardLayer(cfg config.Llama, lc config.LayerConfig, store *safetensors.Store, pfx string, l *llamaLayer) error {
	nHeads := l.numHeads
	nKV := l.numKVHeads
	headDim := l.headDim
	inter := l.intermediateSize
	qDim := nHeads * headDim
	kvDim := nKV * headDim
	var v safetensors.View
	var err error

	switch lc.NormPlacement {
	case config.NormPre:
		if cfg.ModelType == "olmo" {
			// OLMo's LayerNorm has no parameters, so the checkpoint has no norm tensors.
			l.attnPreNorm = unitWeight(cfg.HiddenSize)
			l.mlpPreNorm = unitWeight(cfg.HiddenSize)
			break
		}
		if l.attnPreNorm, err = readTensor(store, pfx+"input_layernorm.weight", cfg.HiddenSize); err != nil {
			return err
		}
		if l.mlpPreNorm, err = readTensor(store, pfx+"post_attention_layernorm.weight", cfg.HiddenSize); err != nil {
			return err
		}
		if cfg.NormKind == config.NormLayer {
			// nn.LayerNorm with bias (StableLM, StarCoder2).
			if l.attnPreNormBias, err = readTensor(store, pfx+"input_layernorm.bias", cfg.HiddenSize); err != nil {
				return err
			}
			if l.mlpPreNormBias, err = readTensor(store, pfx+"post_attention_layernorm.bias", cfg.HiddenSize); err != nil {
				return err
			}
		}
	case config.NormPostOnly:
		if l.attnPostNorm, err = readTensor(store, pfx+"post_attention_layernorm.weight", cfg.HiddenSize); err != nil {
			return err
		}
		if l.mlpPostNorm, err = readTensor(store, pfx+"post_feedforward_layernorm.weight", cfg.HiddenSize); err != nil {
			return err
		}
	case config.NormSandwich:
		if cfg.ModelType == "olmicro" {
			// Olmicro 4-norm sandwich, on linear_attention and full_attention layers
			// alike (OlmicroLinearAttentionDecoderLayer, OlmicroAttentionDecoderLayer):
			//   attnPreNorm  = input_layernorm            (before linear_attn / self_attn)
			//   attnPostNorm = post_attention_layernorm   (after it, before residual add)
			//   mlpPreNorm   = ffn_layernorm              (after attn residual add, before mlp)
			//   mlpPostNorm  = post_feedforward_layernorm (after mlp, before residual add)
			if l.attnPreNorm, err = readTensor(store, pfx+"input_layernorm.weight", cfg.HiddenSize); err != nil {
				return err
			}
			if l.attnPostNorm, err = readTensor(store, pfx+"post_attention_layernorm.weight", cfg.HiddenSize); err != nil {
				return err
			}
			if l.mlpPreNorm, err = readTensor(store, pfx+"ffn_layernorm.weight", cfg.HiddenSize); err != nil {
				return err
			}
			if l.mlpPostNorm, err = readTensor(store, pfx+"post_feedforward_layernorm.weight", cfg.HiddenSize); err != nil {
				return err
			}
		} else if cfg.ModelType == "glm_ocr" || cfg.ModelType == "glm4" {
			// GLM-OCR and GLM-4 4-norm sandwich (GlmOcrTextDecoderLayer, Glm4DecoderLayer):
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
		} else {
			// Gemma 2 / Gemma 3 / Gemma 4 4-norm sandwich:
			//   attnPreNorm  = input_layernorm            (before self_attn)
			//   attnPostNorm = post_attention_layernorm   (after self_attn, before residual add)
			//   mlpPreNorm   = pre_feedforward_layernorm  (after attn residual add, before mlp)
			//   mlpPostNorm  = post_feedforward_layernorm (after mlp, before residual add)
			if l.attnPreNorm, err = readTensor(store, pfx+"input_layernorm.weight", cfg.HiddenSize); err != nil {
				return err
			}
			if l.attnPostNorm, err = readTensor(store, pfx+"post_attention_layernorm.weight", cfg.HiddenSize); err != nil {
				return err
			}
			if l.mlpPreNorm, err = readTensor(store, pfx+"pre_feedforward_layernorm.weight", cfg.HiddenSize); err != nil {
				return err
			}
			if l.mlpPostNorm, err = readTensor(store, pfx+"post_feedforward_layernorm.weight", cfg.HiddenSize); err != nil {
				return err
			}
			if cfg.ModelType == "muse_glimmer" {
				// MuseGlimmerTextCenteredRMSNorm multiplies by (1+w), whereas final norm is standard RMSNorm (w).
				for _, w := range [][]float64{l.attnPreNorm, l.attnPostNorm, l.mlpPreNorm, l.mlpPostNorm} {
					for i := range w {
						w[i] += 1.0
					}
				}
			}
		}
	case config.NormParallel:
		// Cohere / Cohere2 parallel block: one shared bias-free input_layernorm
		// feeds both self_attn and mlp, with no post_attention_layernorm.
		if l.attnPreNorm, err = readTensor(store, pfx+"input_layernorm.weight", cfg.HiddenSize); err != nil {
			return err
		}
	}

	if lc.IsDeltaNet {
		if l.deltaNet, err = loadDeltaNetLayer(cfg, store, pfx); err != nil {
			return err
		}
	} else if lc.IsKDA {
		if l.kda, err = loadKDAAttention(cfg, store, pfx+"attention."); err != nil {
			return err
		}
	} else if cfg.MLA.Enabled() {
		if l.mla, err = loadMLAAttention(cfg, store, pfx); err != nil {
			return err
		}
		if cfg.AttnOutputGate && cfg.ModelType == "bailing_hybrid" {
			gv, err := viewTensor(store, pfx+"attention.g_proj.weight", nHeads, cfg.HiddenSize)
			if err != nil {
				return err
			}
			l.attnGateWeight = contigMatrix(gv)
			l.attnGateAct = cfg.AttnGateAct
		}
	} else {
		if err = loadStandardAttention(cfg, store, pfx, l); err != nil {
			return err
		}
	}

	if !lc.IsDeltaNet {
		switch cfg.QKNorm {
		case config.QKNormPerHead:
			if cfg.ModelType == "muse_glimmer" {
				l.qNorm = unitWeight(headDim)
				l.kNorm = unitWeight(headDim)
			} else {
				if l.qNorm, err = readTensor(store, pfx+"self_attn.q_norm.weight", headDim); err != nil {
					return err
				}
				if !l.isKVShared {
					if l.kNorm, err = readTensor(store, pfx+"self_attn.k_norm.weight", headDim); err != nil {
						return err
					}
				}
			}
		case config.QKNormWhole:
			if l.qNorm, err = readTensor(store, pfx+"self_attn.q_norm.weight", qDim); err != nil {
				return err
			}
			if l.kNorm, err = readTensor(store, pfx+"self_attn.k_norm.weight", kvDim); err != nil {
				return err
			}
		case config.QKNormPerHeadPostRoPE:
			if l.qNorm, err = readTensor(store, pfx+"self_attn.query_layernorm.weight", headDim); err != nil {
				return err
			}
			if l.kNorm, err = readTensor(store, pfx+"self_attn.key_layernorm.weight", headDim); err != nil {
				return err
			}
		}
	}

	if cfg.AttentionSinks {
		sinkName := pfx + "self_attn.softmax_offset"
		if !store.Has(sinkName) && store.Has(pfx+"self_attn.sinks") {
			sinkName = pfx + "self_attn.sinks"
		}
		if l.attnSinks, err = readTensor(store, sinkName, nHeads); err != nil {
			return err
		}
	}

	if cfg.AttnOutputGate && cfg.ModelType == "laguna" {
		gName := pfx + "self_attn.g_proj.weight"
		meta, ok := store.Meta(gName)
		if !ok {
			return fmt.Errorf("tensor %q not found", gName)
		}
		switch {
		case slices.Equal(meta.Shape, []int{nHeads, cfg.HiddenSize}):
			gv, err := viewTensor(store, gName, nHeads, cfg.HiddenSize)
			if err != nil {
				return err
			}
			l.attnGateWeight = contigMatrix(gv)
			l.attnGateAct = cfg.AttnGateAct
			l.attnGatePerElement = false
		case slices.Equal(meta.Shape, []int{qDim, cfg.HiddenSize}):
			gv, err := viewTensor(store, gName, qDim, cfg.HiddenSize)
			if err != nil {
				return err
			}
			l.attnGateWeight = contigMatrix(gv)
			l.attnGateAct = cfg.AttnGateAct
			l.attnGatePerElement = true
		default:
			return fmt.Errorf("tensor %q: shape %v != expected [%d %d] (per-head) or [%d %d] (per-element)", gName, meta.Shape, nHeads, cfg.HiddenSize, qDim, cfg.HiddenSize)
		}
	}

	if cfg.AttnOutputGate && cfg.ModelType == "olmicro" && !lc.IsDeltaNet {
		// OlmicroAttention.attn_gate: a bias-free [heads*head_dim, hidden] projection
		// of the attention input, one sigmoid gate per element of the head outputs.
		gv, err := viewTensor(store, pfx+"self_attn.attn_gate.weight", qDim, cfg.HiddenSize)
		if err != nil {
			return err
		}
		l.attnGateWeight = contigMatrix(gv)
		l.attnGateAct = cfg.AttnGateAct
		l.attnGatePerElement = true
	}
	if cfg.NSA.Enabled() {
		// Native Sparse Attention: three branch gates per query head, no bias.
		gv, err := viewTensor(store, pfx+"self_attn.g_proj.weight", 3*nHeads, cfg.HiddenSize)
		if err != nil {
			return err
		}
		l.nsaGateWeight = contigMatrix(gv)
	}

	if cfg.ParallelMoEDense {
		if l.gemma4MoE, err = loadGemma4MoEBlock(cfg, store, pfx); err != nil {
			return err
		}
	} else if lc.IsMoE {
		if l.moe, err = loadDecoderMoELayer(cfg, store, pfx); err != nil {
			return err
		}
		return nil
	}

	mlpPfx := pfx + "mlp."
	if cfg.ModelType == "llama4" {
		mlpPfx = pfx + "feed_forward."
	}
	if cfg.NonGatedMLP {
		// down(act(up(x))): Arcee names the pair up_proj / down_proj, StarCoder2 c_fc / c_proj.
		return loadNonGatedMLP(cfg, store, mlpPfx, l)
	}
	if cfg.ModelType == "glm_ocr" || cfg.ModelType == "glm" || cfg.ModelType == "glm4" {
		if err := loadFusedGateUp(cfg, store, mlpPfx+"gate_up_proj.weight", l); err != nil {
			return err
		}
	} else {
		if v, err = viewTensor(store, mlpPfx+"gate_proj.weight", inter, cfg.HiddenSize); err != nil {
			return err
		}
		l.gateWeight = contigMatrix(v)
		if v, err = viewTensor(store, mlpPfx+"up_proj.weight", inter, cfg.HiddenSize); err != nil {
			return err
		}
		l.upWeight = contigMatrix(v)
	}
	if v, err = viewTensor(store, mlpPfx+"down_proj.weight", cfg.HiddenSize, inter); err != nil {
		return err
	}
	l.downWeight = contigMatrix(v)

	if cfg.HiddenSizePerLayerInput > 0 {
		if l.ple, err = loadGemmaPLELayer(store, pfx, cfg.HiddenSizePerLayerInput, cfg.HiddenSize); err != nil {
			return err
		}
	}
	if cfg.HasLayerScalar {
		sc, err := readTensor(store, pfx+"layer_scalar", 1)
		if err != nil {
			return err
		}
		l.layerScalar = sc[0]
	}
	return nil
}

// loadStandardAttention loads Llama-named self_attn.{q,k,v,o}_proj weights (and
// biases when cfg.AttentionBias is set) onto l.
func loadStandardAttention(cfg config.Llama, store *safetensors.Store, pfx string, l *llamaLayer) error {
	return loadStandardAttentionAt(cfg, store, pfx+"self_attn.", l)
}

// loadStandardAttentionAt loads {q,k,v,o}_proj weights (and optional biases)
// under attnPfx onto l.
func loadStandardAttentionAt(cfg config.Llama, store *safetensors.Store, attnPfx string, l *llamaLayer) error {
	qDim := l.numHeads * l.headDim
	kvDim := l.numKVHeads * l.headDim
	var v safetensors.View
	var err error

	headDim := l.headDim
	if cfg.AttnGateFusedInQ {
		// q_proj interleaves, per head, the query and its output gate: [2*headDim] rows.
		if v, err = viewTensor(store, attnPfx+"q_proj.weight", 2*qDim, cfg.HiddenSize); err != nil {
			return err
		}
		l.qWeight = groupedMatrix(v, headDim, 2*headDim, 0)
		l.attnGateWeight = groupedMatrix(v, headDim, 2*headDim, headDim)
		l.attnGateAct = cfg.AttnGateAct
		l.attnGatePerElement = true
	} else {
		if v, err = viewTensor(store, attnPfx+"q_proj.weight", qDim, cfg.HiddenSize); err != nil {
			return err
		}
		l.qWeight = contigMatrix(v)
	}
	if !l.isKVShared {
		if v, err = viewTensor(store, attnPfx+"k_proj.weight", kvDim, cfg.HiddenSize); err != nil {
			return err
		}
		l.kWeight = contigMatrix(v)
		if !l.vFromK {
			if v, err = viewTensor(store, attnPfx+"v_proj.weight", kvDim, cfg.HiddenSize); err != nil {
				return err
			}
			l.vWeight = contigMatrix(v)
		}
	}
	if cfg.ModelType == "muse_glimmer" {
		if v, err = viewTensor(store, attnPfx+"gate_proj.weight", qDim, cfg.HiddenSize); err != nil {
			return err
		}
		l.attnGateWeight = contigMatrix(v)
		l.attnGateAct = cfg.AttnGateAct
		l.attnGatePerElement = true
	}
	if v, err = viewTensor(store, attnPfx+"o_proj.weight", cfg.HiddenSize, qDim); err != nil {
		return err
	}
	l.oWeight = contigMatrix(v)

	if cfg.AttentionBias {
		if cfg.AttnGateFusedInQ {
			rawQB, err := readTensor(store, attnPfx+"q_proj.bias", 2*qDim)
			if err != nil {
				return err
			}
			l.qBias = make([]float64, qDim)
			l.attnGateBias = make([]float64, qDim)
			for hd := range l.numHeads {
				copy(l.qBias[hd*headDim:(hd+1)*headDim], rawQB[2*hd*headDim:(2*hd+1)*headDim])
				copy(l.attnGateBias[hd*headDim:(hd+1)*headDim], rawQB[(2*hd+1)*headDim:(2*hd+2)*headDim])
			}
		} else if l.qBias, err = readTensor(store, attnPfx+"q_proj.bias", qDim); err != nil {
			return err
		}
		if l.kBias, err = readTensor(store, attnPfx+"k_proj.bias", kvDim); err != nil {
			return err
		}
		if l.vBias, err = readTensor(store, attnPfx+"v_proj.bias", kvDim); err != nil {
			return err
		}
		// Qwen2 and Qwen2.5-VL omit o_proj.bias even when QKV biases are present;
		// other bias-enabled families include it.
		if store.Has(attnPfx + "o_proj.bias") {
			if l.oBias, err = readTensor(store, attnPfx+"o_proj.bias", cfg.HiddenSize); err != nil {
				return err
			}
		}
	}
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
