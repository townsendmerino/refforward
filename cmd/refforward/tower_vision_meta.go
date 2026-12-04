package main

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"slices"

	"github.com/townsendmerino/refforward/vision"
)

// detectVisionKind infers the vision architecture from ckptDir/config.json.
func detectVisionKind(ckptDir string) (visionKind, error) {
	raw, err := os.ReadFile(filepath.Join(ckptDir, "config.json"))
	if err != nil {
		return "", fmt.Errorf("read config.json: %w", err)
	}
	var top struct {
		ModelType           string          `json:"model_type"`
		SpatialMergeSize    *int            `json:"spatial_merge_size"`
		ProjectorHiddenAct  *string         `json:"projector_hidden_act"`
		DownsampleFactor    *int            `json:"downsample_factor"`
		ProjectorHiddenSize *int            `json:"projector_hidden_size"`
		VisionConfig        json.RawMessage `json:"vision_config"`
	}
	if err := json.Unmarshal(raw, &top); err != nil {
		return "", fmt.Errorf("parse config.json: %w", err)
	}
	var vc struct {
		ModelType       string `json:"model_type"`
		NumHiddenLayers *int   `json:"num_hidden_layers"`
	}
	if len(top.VisionConfig) > 0 && string(top.VisionConfig) != "null" {
		if err := json.Unmarshal(top.VisionConfig, &vc); err != nil {
			return "", fmt.Errorf("parse vision_config: %w", err)
		}
	}

	switch top.ModelType {
	case "siglip_vision_model":
		return vkindSiglip, nil
	case "siglip2_vision_model":
		return vkindSiglip2, nil
	case "pixtral":
		return vkindPixtral, nil
	case "mistral3":
		if vc.ModelType == "pixtral" && vc.NumHiddenLayers != nil {
			return vkindPixtral, nil
		}
		if top.SpatialMergeSize != nil || top.ProjectorHiddenAct != nil {
			return vkindPixtralProjector, nil
		}
		return vkindPixtral, nil
	case "lfm2_vl":
		if top.DownsampleFactor != nil || top.ProjectorHiddenSize != nil {
			return vkindLFM2VLProjector, nil
		}
		if vc.ModelType == "siglip2_vision_model" {
			return vkindSiglip2, nil
		}
		return vkindLFM2VLProjector, nil
	case "qwen2_5_vl_vision", "qwen2_5_vl":
		return vkindQwen25VL, nil
	case "qwen3_vl_vision", "qwen3_vl", "qwen3_vl_moe", "qwen3_5_vision", "qwen3_5", "qwen3_5_moe":
		return vkindQwen3VL, nil
	case "glm_ocr_vision", "glm_ocr":
		return vkindGlmOcr, nil
	case "gemma4_vision", "gemma4":
		return vkindGemma4, nil
	}

	switch vc.ModelType {
	case "siglip_vision_model":
		return vkindSiglip, nil
	case "siglip2_vision_model":
		return vkindSiglip2, nil
	case "pixtral":
		return vkindPixtral, nil
	case "qwen2_5_vl_vision":
		return vkindQwen25VL, nil
	case "qwen3_vl_vision", "qwen3_5_vision", "qwen3_5":
		return vkindQwen3VL, nil
	case "glm_ocr_vision":
		return vkindGlmOcr, nil
	case "gemma4_vision":
		return vkindGemma4, nil
	}
	return "", fmt.Errorf("cannot infer vision kind from config.json (model_type=%q, vision_config.model_type=%q); pass -kind", top.ModelType, vc.ModelType)
}

func ckptHasSafetensors(dir string) bool {
	if dir == "" {
		return false
	}
	if _, err := os.Stat(filepath.Join(dir, "model.safetensors")); err == nil {
		return true
	}
	if _, err := os.Stat(filepath.Join(dir, "model.safetensors.index.json")); err == nil {
		return true
	}
	return false
}

func checkMetaBool(f jsonField, want bool) error {
	var got bool
	if err := json.Unmarshal(f.Raw, &got); err != nil {
		return fmt.Errorf("meta.%s: expected bool: %w", f.Key, err)
	}
	if got != want {
		return fmt.Errorf("meta.%s = %v, checkpoint has %v", f.Key, got, want)
	}
	return nil
}

func checkNestedMetaFloat(parent string, f jsonField, want float64) error {
	var got float64
	if err := json.Unmarshal(f.Raw, &got); err != nil {
		return fmt.Errorf("meta.%s.%s: expected number: %w", parent, f.Key, err)
	}
	if got != want {
		return fmt.Errorf("meta.%s.%s = %g, checkpoint has %g", parent, f.Key, got, want)
	}
	return nil
}

func checkNestedMetaBool(parent string, f jsonField, want bool) error {
	var got bool
	if err := json.Unmarshal(f.Raw, &got); err != nil {
		return fmt.Errorf("meta.%s.%s: expected bool: %w", parent, f.Key, err)
	}
	if got != want {
		return fmt.Errorf("meta.%s.%s = %v, checkpoint has %v", parent, f.Key, got, want)
	}
	return nil
}

func checkNestedMetaIntSlice(parent string, f jsonField, want []int) error {
	var got []int
	if err := json.Unmarshal(f.Raw, &got); err != nil {
		return fmt.Errorf("meta.%s.%s: expected integer array: %w", parent, f.Key, err)
	}
	if !slices.Equal(got, want) {
		return fmt.Errorf("meta.%s.%s = %v, checkpoint has %v", parent, f.Key, got, want)
	}
	return nil
}

func validateSiglipMeta(meta orderedObject, cfg vision.SiglipConfig) error {
	for _, f := range meta {
		switch f.Key {
		case "hidden":
			if err := checkMetaInt(f, cfg.HiddenSize); err != nil {
				return err
			}
		case "num_patches":
			if err := checkMetaInt(f, cfg.NumPatches); err != nil {
				return err
			}
		case "config", "vision_config":
			var obj orderedObject
			if err := json.Unmarshal(f.Raw, &obj); err != nil {
				return fmt.Errorf("meta.%s: expected JSON object: %w", f.Key, err)
			}
			for _, sf := range obj {
				switch sf.Key {
				case "hidden_size":
					if err := checkNestedMetaInt(f.Key, sf, cfg.HiddenSize); err != nil {
						return err
					}
				case "intermediate_size":
					if err := checkNestedMetaInt(f.Key, sf, cfg.IntermediateSize); err != nil {
						return err
					}
				case "num_hidden_layers":
					if err := checkNestedMetaInt(f.Key, sf, cfg.NumHiddenLayers); err != nil {
						return err
					}
				case "num_attention_heads":
					if err := checkNestedMetaInt(f.Key, sf, cfg.NumAttentionHeads); err != nil {
						return err
					}
				case "num_channels":
					if err := checkNestedMetaInt(f.Key, sf, cfg.NumChannels); err != nil {
						return err
					}
				case "image_size":
					if err := checkNestedMetaInt(f.Key, sf, cfg.ImageSize); err != nil {
						return err
					}
				case "patch_size":
					if err := checkNestedMetaInt(f.Key, sf, cfg.PatchSize); err != nil {
						return err
					}
				case "layer_norm_eps":
					if err := checkNestedMetaFloat(f.Key, sf, cfg.LayerNormEps); err != nil {
						return err
					}
				}
			}
		}
	}
	return nil
}

func validateSiglip2Meta(meta orderedObject, cfg vision.Siglip2Config) error {
	for _, f := range meta {
		switch f.Key {
		case "hidden":
			if err := checkMetaInt(f, cfg.HiddenSize); err != nil {
				return err
			}
		case "patch":
			if err := checkMetaInt(f, cfg.PatchSize); err != nil {
				return err
			}
		case "config", "vision_config":
			var obj orderedObject
			if err := json.Unmarshal(f.Raw, &obj); err != nil {
				return fmt.Errorf("meta.%s: expected JSON object: %w", f.Key, err)
			}
			for _, sf := range obj {
				switch sf.Key {
				case "hidden_size":
					if err := checkNestedMetaInt(f.Key, sf, cfg.HiddenSize); err != nil {
						return err
					}
				case "intermediate_size":
					if err := checkNestedMetaInt(f.Key, sf, cfg.IntermediateSize); err != nil {
						return err
					}
				case "num_hidden_layers":
					if err := checkNestedMetaInt(f.Key, sf, cfg.NumHiddenLayers); err != nil {
						return err
					}
				case "num_attention_heads":
					if err := checkNestedMetaInt(f.Key, sf, cfg.NumAttentionHeads); err != nil {
						return err
					}
				case "num_channels":
					if err := checkNestedMetaInt(f.Key, sf, cfg.NumChannels); err != nil {
						return err
					}
				case "patch_size":
					if err := checkNestedMetaInt(f.Key, sf, cfg.PatchSize); err != nil {
						return err
					}
				case "num_patches":
					if err := checkNestedMetaInt(f.Key, sf, cfg.NumPatches); err != nil {
						return err
					}
				case "layer_norm_eps":
					if err := checkNestedMetaFloat(f.Key, sf, cfg.LayerNormEps); err != nil {
						return err
					}
				}
			}
		}
	}
	return nil
}

func validatePixtralMeta(meta orderedObject, cfg vision.PixtralConfig, sizes [][2]int) error {
	for _, f := range meta {
		switch f.Key {
		case "hidden":
			if err := checkMetaInt(f, cfg.HiddenSize); err != nil {
				return err
			}
		case "patch":
			if err := checkMetaInt(f, cfg.PatchSize); err != nil {
				return err
			}
		case "grids":
			var got [][2]int
			if err := json.Unmarshal(f.Raw, &got); err != nil {
				return fmt.Errorf("meta.grids: expected [][2]int: %w", err)
			}
			if len(got) != len(sizes) {
				return fmt.Errorf("meta.grids len = %d, sizes has %d", len(got), len(sizes))
			}
			for i, s := range sizes {
				want := [2]int{s[0] / cfg.PatchSize, s[1] / cfg.PatchSize}
				if got[i] != want {
					return fmt.Errorf("meta.grids[%d] = %v, want %v from size %v / patch %d", i, got[i], want, s, cfg.PatchSize)
				}
			}
		case "config", "vision_config":
			var obj orderedObject
			if err := json.Unmarshal(f.Raw, &obj); err != nil {
				return fmt.Errorf("meta.%s: expected JSON object: %w", f.Key, err)
			}
			for _, sf := range obj {
				switch sf.Key {
				case "hidden_size":
					if err := checkNestedMetaInt(f.Key, sf, cfg.HiddenSize); err != nil {
						return err
					}
				case "intermediate_size":
					if err := checkNestedMetaInt(f.Key, sf, cfg.IntermediateSize); err != nil {
						return err
					}
				case "num_hidden_layers":
					if err := checkNestedMetaInt(f.Key, sf, cfg.NumHiddenLayers); err != nil {
						return err
					}
				case "num_attention_heads":
					if err := checkNestedMetaInt(f.Key, sf, cfg.NumAttentionHeads); err != nil {
						return err
					}
				case "head_dim":
					if err := checkNestedMetaInt(f.Key, sf, cfg.HeadDim); err != nil {
						return err
					}
				case "num_channels":
					if err := checkNestedMetaInt(f.Key, sf, cfg.NumChannels); err != nil {
						return err
					}
				case "image_size":
					if err := checkNestedMetaInt(f.Key, sf, cfg.ImageSize); err != nil {
						return err
					}
				case "patch_size":
					if err := checkNestedMetaInt(f.Key, sf, cfg.PatchSize); err != nil {
						return err
					}
				case "rope_theta":
					if err := checkNestedMetaFloat(f.Key, sf, cfg.RopeTheta); err != nil {
						return err
					}
				}
			}
		}
	}
	return nil
}

func validatePixtralProjectorMeta(meta orderedObject, cfg vision.PixtralProjectorConfig) error {
	for _, f := range meta {
		switch f.Key {
		case "vision_hidden":
			if err := checkMetaInt(f, cfg.VisionHiddenSize); err != nil {
				return err
			}
		case "text_hidden":
			if err := checkMetaInt(f, cfg.TextHiddenSize); err != nil {
				return err
			}
		case "spatial_merge_size":
			if err := checkMetaInt(f, cfg.SpatialMergeSize); err != nil {
				return err
			}
		}
	}
	return nil
}

func validateLFM2VLProjectorMeta(meta orderedObject, cfg vision.LFM2VLProjectorConfig) error {
	for _, f := range meta {
		switch f.Key {
		case "vision_hidden":
			if err := checkMetaInt(f, cfg.VisionHiddenSize); err != nil {
				return err
			}
		case "text_hidden":
			if err := checkMetaInt(f, cfg.TextHiddenSize); err != nil {
				return err
			}
		case "mid":
			if err := checkMetaInt(f, cfg.ProjectorHiddenSize); err != nil {
				return err
			}
		case "factor":
			if err := checkMetaInt(f, cfg.DownsampleFactor); err != nil {
				return err
			}
		}
	}
	return nil
}

func validateQwen25VLMeta(meta orderedObject, cfg vision.Qwen25VLConfig, nPatches, nMerged int) error {
	for _, f := range meta {
		switch f.Key {
		case "hidden":
			if err := checkMetaInt(f, cfg.HiddenSize); err != nil {
				return err
			}
		case "out_hidden":
			if err := checkMetaInt(f, cfg.OutHiddenSize); err != nil {
				return err
			}
		case "n_patches":
			if err := checkMetaInt(f, nPatches); err != nil {
				return err
			}
		case "n_merged":
			if err := checkMetaInt(f, nMerged); err != nil {
				return err
			}
		case "config", "vision_config":
			var obj orderedObject
			if err := json.Unmarshal(f.Raw, &obj); err != nil {
				return fmt.Errorf("meta.%s: expected JSON object: %w", f.Key, err)
			}
			for _, sf := range obj {
				switch sf.Key {
				case "depth":
					if err := checkNestedMetaInt(f.Key, sf, cfg.Depth); err != nil {
						return err
					}
				case "hidden_size":
					if err := checkNestedMetaInt(f.Key, sf, cfg.HiddenSize); err != nil {
						return err
					}
				case "intermediate_size":
					if err := checkNestedMetaInt(f.Key, sf, cfg.IntermediateSize); err != nil {
						return err
					}
				case "out_hidden_size":
					if err := checkNestedMetaInt(f.Key, sf, cfg.OutHiddenSize); err != nil {
						return err
					}
				case "num_heads":
					if err := checkNestedMetaInt(f.Key, sf, cfg.NumHeads); err != nil {
						return err
					}
				case "in_channels", "in_chans":
					if err := checkNestedMetaInt(f.Key, sf, cfg.InChannels); err != nil {
						return err
					}
				case "patch_size":
					if err := checkNestedMetaInt(f.Key, sf, cfg.PatchSize); err != nil {
						return err
					}
				case "temporal_patch_size":
					if err := checkNestedMetaInt(f.Key, sf, cfg.TemporalPatchSize); err != nil {
						return err
					}
				case "spatial_merge_size":
					if err := checkNestedMetaInt(f.Key, sf, cfg.SpatialMergeSize); err != nil {
						return err
					}
				case "window_size":
					if err := checkNestedMetaInt(f.Key, sf, cfg.WindowSize); err != nil {
						return err
					}
				case "fullatt_block_indexes":
					if err := checkNestedMetaIntSlice(f.Key, sf, cfg.FullAttBlockIndexes); err != nil {
						return err
					}
				}
			}
		}
	}
	return nil
}

func validateQwen3VLMeta(meta orderedObject, cfg vision.Qwen3VLConfig, nPatches, nMerged int) error {
	for _, f := range meta {
		switch f.Key {
		case "hidden":
			if err := checkMetaInt(f, cfg.HiddenSize); err != nil {
				return err
			}
		case "out_hidden":
			if err := checkMetaInt(f, cfg.OutHiddenSize); err != nil {
				return err
			}
		case "n_patches":
			if err := checkMetaInt(f, nPatches); err != nil {
				return err
			}
		case "n_merged":
			if err := checkMetaInt(f, nMerged); err != nil {
				return err
			}
		case "config", "vision_config":
			var obj orderedObject
			if err := json.Unmarshal(f.Raw, &obj); err != nil {
				return fmt.Errorf("meta.%s: expected JSON object: %w", f.Key, err)
			}
			for _, sf := range obj {
				switch sf.Key {
				case "depth":
					if err := checkNestedMetaInt(f.Key, sf, cfg.Depth); err != nil {
						return err
					}
				case "hidden_size":
					if err := checkNestedMetaInt(f.Key, sf, cfg.HiddenSize); err != nil {
						return err
					}
				case "intermediate_size":
					if err := checkNestedMetaInt(f.Key, sf, cfg.IntermediateSize); err != nil {
						return err
					}
				case "out_hidden_size":
					if err := checkNestedMetaInt(f.Key, sf, cfg.OutHiddenSize); err != nil {
						return err
					}
				case "num_heads":
					if err := checkNestedMetaInt(f.Key, sf, cfg.NumHeads); err != nil {
						return err
					}
				case "in_channels", "in_chans":
					if err := checkNestedMetaInt(f.Key, sf, cfg.InChannels); err != nil {
						return err
					}
				case "patch_size":
					if err := checkNestedMetaInt(f.Key, sf, cfg.PatchSize); err != nil {
						return err
					}
				case "temporal_patch_size":
					if err := checkNestedMetaInt(f.Key, sf, cfg.TemporalPatchSize); err != nil {
						return err
					}
				case "spatial_merge_size":
					if err := checkNestedMetaInt(f.Key, sf, cfg.SpatialMergeSize); err != nil {
						return err
					}
				case "num_position_embeddings":
					if err := checkNestedMetaInt(f.Key, sf, cfg.NumPositionEmbeddings); err != nil {
						return err
					}
				case "deepstack_visual_indexes":
					if err := checkNestedMetaIntSlice(f.Key, sf, cfg.DeepstackVisualIndexes); err != nil {
						return err
					}
				}
			}
		}
	}
	return nil
}

func validateGlmOcrMeta(meta orderedObject, cfg vision.GlmOcrConfig, nPatches, nMerged int) error {
	for _, f := range meta {
		switch f.Key {
		case "hidden":
			if err := checkMetaInt(f, cfg.HiddenSize); err != nil {
				return err
			}
		case "out_hidden":
			if err := checkMetaInt(f, cfg.OutHiddenSize); err != nil {
				return err
			}
		case "n_patches":
			if err := checkMetaInt(f, nPatches); err != nil {
				return err
			}
		case "n_merged":
			if err := checkMetaInt(f, nMerged); err != nil {
				return err
			}
		case "config", "vision_config":
			var obj orderedObject
			if err := json.Unmarshal(f.Raw, &obj); err != nil {
				return fmt.Errorf("meta.%s: expected JSON object: %w", f.Key, err)
			}
			for _, sf := range obj {
				switch sf.Key {
				case "depth":
					if err := checkNestedMetaInt(f.Key, sf, cfg.Depth); err != nil {
						return err
					}
				case "hidden_size":
					if err := checkNestedMetaInt(f.Key, sf, cfg.HiddenSize); err != nil {
						return err
					}
				case "intermediate_size":
					if err := checkNestedMetaInt(f.Key, sf, cfg.IntermediateSize); err != nil {
						return err
					}
				case "out_hidden_size":
					if err := checkNestedMetaInt(f.Key, sf, cfg.OutHiddenSize); err != nil {
						return err
					}
				case "num_heads":
					if err := checkNestedMetaInt(f.Key, sf, cfg.NumHeads); err != nil {
						return err
					}
				case "in_channels":
					if err := checkNestedMetaInt(f.Key, sf, cfg.InChannels); err != nil {
						return err
					}
				case "patch_size":
					if err := checkNestedMetaInt(f.Key, sf, cfg.PatchSize); err != nil {
						return err
					}
				case "temporal_patch_size":
					if err := checkNestedMetaInt(f.Key, sf, cfg.TemporalPatchSize); err != nil {
						return err
					}
				case "spatial_merge_size":
					if err := checkNestedMetaInt(f.Key, sf, cfg.SpatialMergeSize); err != nil {
						return err
					}
				case "rms_norm_eps":
					if err := checkNestedMetaFloat(f.Key, sf, cfg.RMSNormEps); err != nil {
						return err
					}
				case "attention_bias":
					if err := checkNestedMetaBool(f.Key, sf, cfg.AttentionBias); err != nil {
						return err
					}
				}
			}
		}
	}
	return nil
}

func validateGemma4VisionMeta(meta orderedObject, cfg vision.Gemma4VisionConfig, numPatches int) error {
	for _, f := range meta {
		switch f.Key {
		case "text_hidden_size":
			if err := checkMetaInt(f, cfg.TextHiddenSize); err != nil {
				return err
			}
		case "num_patches":
			if err := checkMetaInt(f, numPatches); err != nil {
				return err
			}
		case "standardize":
			if err := checkMetaBool(f, cfg.Standardize); err != nil {
				return err
			}
		case "config", "vision_config":
			var obj orderedObject
			if err := json.Unmarshal(f.Raw, &obj); err != nil {
				return fmt.Errorf("meta.%s: expected JSON object: %w", f.Key, err)
			}
			for _, sf := range obj {
				switch sf.Key {
				case "hidden_size":
					if err := checkNestedMetaInt(f.Key, sf, cfg.HiddenSize); err != nil {
						return err
					}
				case "intermediate_size":
					if err := checkNestedMetaInt(f.Key, sf, cfg.IntermediateSize); err != nil {
						return err
					}
				case "num_hidden_layers":
					if err := checkNestedMetaInt(f.Key, sf, cfg.NumHiddenLayers); err != nil {
						return err
					}
				case "num_attention_heads":
					if err := checkNestedMetaInt(f.Key, sf, cfg.NumAttentionHeads); err != nil {
						return err
					}
				case "num_key_value_heads":
					if err := checkNestedMetaInt(f.Key, sf, cfg.NumKeyValueHeads); err != nil {
						return err
					}
				case "head_dim":
					if err := checkNestedMetaInt(f.Key, sf, cfg.HeadDim); err != nil {
						return err
					}
				case "patch_size":
					if err := checkNestedMetaInt(f.Key, sf, cfg.PatchSize); err != nil {
						return err
					}
				case "pooling_kernel_size":
					if err := checkNestedMetaInt(f.Key, sf, cfg.PoolingKernelSize); err != nil {
						return err
					}
				case "position_embedding_size":
					if err := checkNestedMetaInt(f.Key, sf, cfg.PositionEmbeddingSize); err != nil {
						return err
					}
				case "rms_norm_eps":
					if err := checkNestedMetaFloat(f.Key, sf, cfg.RMSNormEps); err != nil {
						return err
					}
				case "use_clipped_linears":
					if err := checkNestedMetaBool(f.Key, sf, cfg.UseClippedLinears); err != nil {
						return err
					}
				case "standardize":
					if err := checkNestedMetaBool(f.Key, sf, cfg.Standardize); err != nil {
						return err
					}
				}
			}
		}
	}
	return nil
}

// loadPixtralProjectorForCLI loads a Pixtral/Mistral 3 multimodal projector
// either from safetensors in ckptDir or from embedded meta.weights validated
// against ckptDir/config.json.
func loadPixtralProjectorForCLI(ckptDir string, meta orderedObject) (*vision.PixtralProjector, error) {
	if ckptDir == "" {
		return nil, fmt.Errorf("pixtral_projector requires -ckpt (directory with config.json)")
	}
	if ckptHasSafetensors(ckptDir) {
		return vision.LoadPixtralProjector(ckptDir)
	}
	wRaw, ok := meta.get("weights")
	if !ok {
		return nil, fmt.Errorf("pixtral_projector checkpoint %s has no safetensors and meta omits weights", ckptDir)
	}
	rawCfg, err := os.ReadFile(filepath.Join(ckptDir, "config.json"))
	if err != nil {
		return nil, fmt.Errorf("read config.json: %w", err)
	}
	cfg, err := vision.ParsePixtralProjectorConfig(rawCfg)
	if err != nil {
		return nil, err
	}
	var wMap map[string][]float64
	if err := json.Unmarshal(wRaw, &wMap); err != nil {
		return nil, fmt.Errorf("meta.weights: %w", err)
	}
	var w vision.PixtralProjectorWeights
	for k, v := range wMap {
		switch k {
		case "norm.weight":
			w.NormWeight = v
		case "patch_merger.merging_layer.weight":
			w.MergingWeight = v
		case "linear_1.weight":
			w.Linear1Weight = v
		case "linear_1.bias":
			w.Linear1Bias = v
		case "linear_2.weight":
			w.Linear2Weight = v
		case "linear_2.bias":
			w.Linear2Bias = v
		default:
			return nil, fmt.Errorf("meta.weights: unknown pixtral projector tensor %q", k)
		}
	}
	return vision.NewPixtralProjectorFromWeights(cfg, w)
}

// loadLFM2VLProjectorForCLI loads an LFM2-VL multimodal projector either from
// safetensors in ckptDir, from ckptDir/config.json + meta.weights, or purely
// from meta hyperparameters + meta.weights when ckptDir is empty.
func loadLFM2VLProjectorForCLI(ckptDir string, meta orderedObject) (*vision.LFM2VLProjector, error) {
	if ckptHasSafetensors(ckptDir) {
		return vision.LoadLFM2VLProjector(ckptDir)
	}
	wRaw, ok := meta.get("weights")
	if !ok {
		return nil, fmt.Errorf("lfm2vl_projector has no safetensors in -ckpt and meta omits weights")
	}
	var wMap map[string][]float64
	if err := json.Unmarshal(wRaw, &wMap); err != nil {
		return nil, fmt.Errorf("meta.weights: %w", err)
	}
	var w vision.LFM2VLProjectorWeights
	for k, v := range wMap {
		switch k {
		case "layer_norm.weight":
			w.LayerNormWeight = v
		case "layer_norm.bias":
			w.LayerNormBias = v
		case "linear_1.weight":
			w.Linear1Weight = v
		case "linear_1.bias":
			w.Linear1Bias = v
		case "linear_2.weight":
			w.Linear2Weight = v
		case "linear_2.bias":
			w.Linear2Bias = v
		default:
			return nil, fmt.Errorf("meta.weights: unknown lfm2vl projector tensor %q", k)
		}
	}

	var cfg vision.LFM2VLProjectorConfig
	if ckptDir != "" {
		rawCfg, err := os.ReadFile(filepath.Join(ckptDir, "config.json"))
		if err != nil {
			return nil, fmt.Errorf("read config.json: %w", err)
		}
		cfg, err = vision.ParseLFM2VLProjectorConfig(rawCfg)
		if err != nil {
			return nil, err
		}
	} else {
		vh, err := parseMetaInt(meta, "vision_hidden")
		if err != nil {
			return nil, err
		}
		th, err := parseMetaInt(meta, "text_hidden")
		if err != nil {
			return nil, err
		}
		mid, err := parseMetaInt(meta, "mid")
		if err != nil {
			return nil, err
		}
		factor, err := parseMetaInt(meta, "factor")
		if err != nil {
			return nil, err
		}
		act := "gelu"
		if rawAct, ok := meta.get("projector_hidden_act"); ok {
			if err := json.Unmarshal(rawAct, &act); err != nil {
				return nil, fmt.Errorf("meta.projector_hidden_act: %w", err)
			}
		}
		useLN := w.LayerNormWeight != nil || w.LayerNormBias != nil
		hasBias := w.Linear1Bias != nil || w.Linear2Bias != nil
		rawCfg, err := json.Marshal(map[string]any{
			"model_type":              "lfm2_vl",
			"downsample_factor":       factor,
			"projector_hidden_size":   mid,
			"projector_hidden_act":    act,
			"projector_bias":          hasBias,
			"projector_use_layernorm": useLN,
			"vision_config":           map[string]int{"hidden_size": vh},
			"text_config":             map[string]int{"hidden_size": th},
		})
		if err != nil {
			return nil, err
		}
		cfg, err = vision.ParseLFM2VLProjectorConfig(rawCfg)
		if err != nil {
			return nil, err
		}
	}
	return vision.NewLFM2VLProjectorFromWeights(cfg, w)
}

func parseMetaInt(meta orderedObject, key string) (int, error) {
	raw, ok := meta.get(key)
	if !ok {
		return 0, fmt.Errorf("meta missing required %q", key)
	}
	var v int
	if err := json.Unmarshal(raw, &v); err != nil {
		return 0, fmt.Errorf("meta.%s: %w", key, err)
	}
	return v, nil
}
