package main

import (
	"encoding/json"
	"fmt"

	"github.com/townsendmerino/refforward/config"
	"github.com/townsendmerino/refforward/forward"
	"github.com/townsendmerino/refforward/vision"
)

// resolveDecodeVisionInputs computes spliced image features and M-RoPE 3D
// positions directly from meta.pixel_values + meta.grid_thw when meta omits
// pre-computed image_features (for example, qwen25vl_real_golden.json.gz).
func resolveDecodeVisionInputs(
	ckptDir string,
	cfg config.Llama,
	meta orderedObject,
	promptIDs []int,
	positions [][3]int,
	patches []forward.EmbedPatch,
) ([][3]int, []forward.EmbedPatch, error) {
	if len(patches) > 0 || cfg.ModelType != "qwen2_5_vl" {
		return positions, patches, nil
	}
	pvRaw, hasPV := meta.get("pixel_values")
	gridRaw, hasGrid := meta.get("grid_thw")
	if !hasPV || !hasGrid {
		return positions, patches, nil
	}

	var gridTHW [][3]int
	if err := json.Unmarshal(gridRaw, &gridTHW); err != nil {
		return nil, nil, fmt.Errorf("meta.grid_thw: %w", err)
	}
	if len(gridTHW) == 0 {
		return nil, nil, fmt.Errorf("meta.grid_thw is empty")
	}
	totalPatches := 0
	for _, g := range gridTHW {
		if g[0] <= 0 || g[1] <= 0 || g[2] <= 0 {
			return nil, nil, fmt.Errorf("meta.grid_thw has non-positive entry %v", g)
		}
		totalPatches += g[0] * g[1] * g[2]
	}

	var pv2D [][]float64
	if err := json.Unmarshal(pvRaw, &pv2D); err != nil {
		var pvFlat []float64
		if err2 := json.Unmarshal(pvRaw, &pvFlat); err2 != nil {
			return nil, nil, fmt.Errorf("meta.pixel_values: %w", err)
		}
		if len(pvFlat)%totalPatches != 0 {
			return nil, nil, fmt.Errorf("meta.pixel_values length (%d) not divisible by total patches (%d)", len(pvFlat), totalPatches)
		}
		patchDim := len(pvFlat) / totalPatches
		pv2D = make([][]float64, totalPatches)
		for i := range totalPatches {
			pv2D[i] = pvFlat[i*patchDim : (i+1)*patchDim]
		}
	}

	vm, err := vision.LoadQwen25VL(ckptDir)
	if err != nil {
		return nil, nil, fmt.Errorf("load qwen2_5_vl vision tower: %w", err)
	}
	defer vm.Close()

	vOut, err := vm.Forward(pv2D, gridTHW)
	if err != nil {
		return nil, nil, fmt.Errorf("qwen2_5_vl vision forward: %w", err)
	}
	start, err := parseImageStart(meta)
	if err != nil {
		return nil, nil, err
	}
	if err := checkImageTokenCount(meta, "n_image_tokens", len(vOut.PoolerOutput)); err != nil {
		return nil, nil, err
	}
	patches = append(patches, forward.EmbedPatch{
		Start:   start,
		Vectors: vOut.PoolerOutput,
	})

	if positions == nil {
		imgTokRaw, ok := meta.get("image_token_id")
		if !ok {
			return nil, nil, fmt.Errorf("qwen2_5_vl pixel_values decode requires meta.image_token_id")
		}
		var imgTok int
		if err := json.Unmarshal(imgTokRaw, &imgTok); err != nil {
			return nil, nil, fmt.Errorf("meta.image_token_id: %w", err)
		}
		positions, err = qwen25VLMRoPEPositions(promptIDs, imgTok, gridTHW, vm.Config().SpatialMergeSize)
		if err != nil {
			return nil, nil, err
		}
	}
	return positions, patches, nil
}

// qwen25VLMRoPEPositions computes 3D (T, H, W) M-RoPE positions for a
// Qwen2.5-VL prompt containing image token runs matching gridTHW.
func qwen25VLMRoPEPositions(ids []int, imageTokenID int, gridTHW [][3]int, merge int) ([][3]int, error) {
	if merge <= 0 {
		return nil, fmt.Errorf("invalid spatial_merge_size %d", merge)
	}
	out := make([][3]int, len(ids))
	curPos := 0
	imgIdx := 0
	for i := 0; i < len(ids); {
		if ids[i] != imageTokenID {
			out[i] = [3]int{curPos, curPos, curPos}
			curPos++
			i++
			continue
		}
		if imgIdx >= len(gridTHW) {
			return nil, fmt.Errorf("more image spans in input_ids than grid_thw entries (%d)", len(gridTHW))
		}
		g := gridTHW[imgIdx]
		imgIdx++
		if g[1]%merge != 0 || g[2]%merge != 0 {
			return nil, fmt.Errorf("grid_thw %v not divisible by spatial_merge_size %d", g, merge)
		}
		gt, gh, gw := g[0], g[1]/merge, g[2]/merge
		nTok := gt * gh * gw
		if i+nTok > len(ids) {
			return nil, fmt.Errorf("image span at %d needs %d tokens, only %d remain", i, nTok, len(ids)-i)
		}
		base := curPos
		k := 0
		for t := range gt {
			for h := range gh {
				for w := range gw {
					if ids[i+k] != imageTokenID {
						return nil, fmt.Errorf("expected image_token_id %d at pos %d, got %d", imageTokenID, i+k, ids[i+k])
					}
					out[i+k] = [3]int{base + t, base + h, base + w}
					k++
				}
			}
		}
		maxDim := max(gt, max(gh, gw))
		curPos = base + maxDim
		i += nTok
	}
	if imgIdx != len(gridTHW) {
		return nil, fmt.Errorf("found %d image spans in input_ids, expected %d from grid_thw", imgIdx, len(gridTHW))
	}
	return out, nil
}
