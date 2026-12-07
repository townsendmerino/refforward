// Post-final-norm hidden states, LM-head row lookup, and unmerged PEFT LoRA
// attachment for auxiliary heads (Clef, JEV) over causal decoder backbones.

package forward

import (
	"fmt"
	"strconv"
	"strings"
	"time"

	"github.com/townsendmerino/refforward/safetensors"
)

// LoRAModule describes one unmerged PEFT LoRA adapter (scale * (B @ (A @ x)))
// targeting a named linear projection inside a loaded Model.
type LoRAModule struct {
	Name  string
	Scale float64
	A     safetensors.View // [rank, inDim]
	B     safetensors.View // [outDim, rank]
}

// AllHidden runs a full-sequence causal forward pass on inputIDs and returns
// the post-final-norm hidden states for every position ([len(inputIDs)][hidden_size]).
func (m *Model) AllHidden(inputIDs []int) ([][]float64, error) {
	if m.closed {
		return nil, fmt.Errorf("model is closed")
	}
	if len(inputIDs) == 0 {
		return nil, fmt.Errorf("inputIDs must be non-empty")
	}
	x, err := m.embed(inputIDs)
	if err != nil {
		return nil, err
	}
	hidden, err := m.forwardHidden(x, inputIDs, defaultPositions(len(inputIDs)), nil, nil, 1, 1, time.Now(), nil)
	if err != nil {
		return nil, err
	}
	out := make([][]float64, len(hidden))
	for pos := range hidden {
		out[pos] = m.applyNorm(hidden[pos], m.finalNorm, m.finalNormBias)
	}
	return out, nil
}

// LMHeadRow decodes row tokenID of the model's output embedding matrix
// (lm_head.weight, or embed_tokens.weight when tied) as float64.
func (m *Model) LMHeadRow(tokenID int) ([]float64, error) {
	if m.closed {
		return nil, fmt.Errorf("model is closed")
	}
	if tokenID < 0 || tokenID >= m.cfg.VocabSize {
		return nil, fmt.Errorf("token id %d out of vocab range [0, %d)", tokenID, m.cfg.VocabSize)
	}
	row := make([]float64, m.cfg.HiddenSize)
	if err := m.lmHead.decodeRow(row, tokenID, m.cfg.HiddenSize); err != nil {
		return nil, fmt.Errorf("decode lm_head row %d: %w", tokenID, err)
	}
	return row, nil
}

type loraBinding struct {
	dst  *weightMatrix
	term *loraTerm
}

// ApplyLoRA attaches unmerged PEFT LoRA residuals to the matching linear
// projections of m. The caller must keep the safetensors backing views alive
// for the lifetime of m. Every module must match an active projection on its
// layer and pass shape checks; ApplyLoRA is atomic so any error leaves m
// unchanged.
func (m *Model) ApplyLoRA(modules []LoRAModule) error {
	if m.closed {
		return fmt.Errorf("model is closed")
	}
	seen := make(map[string]bool, len(modules))
	seenDst := make(map[*weightMatrix]bool, len(modules))
	bindings := make([]loraBinding, 0, len(modules))
	for _, mod := range modules {
		if len(mod.A.Shape) != 2 || len(mod.B.Shape) != 2 {
			return fmt.Errorf("lora %q: non-2D shapes A=%v B=%v", mod.Name, mod.A.Shape, mod.B.Shape)
		}
		if mod.A.Shape[0] != mod.B.Shape[1] || mod.A.Shape[0] <= 0 {
			return fmt.Errorf("lora %q: incompatible ranks A=%v B=%v", mod.Name, mod.A.Shape, mod.B.Shape)
		}
		rel, err := m.stripLoRAPrefix(mod.Name)
		if err != nil {
			return err
		}
		if seen[rel] {
			return fmt.Errorf("duplicate lora module %q", mod.Name)
		}
		seen[rel] = true
		planned, err := m.planLayerLoRA(rel, mod)
		if err != nil {
			return err
		}
		for _, b := range planned {
			if seenDst[b.dst] {
				return fmt.Errorf("lora %q: target projection already targeted in this batch", mod.Name)
			}
			seenDst[b.dst] = true
		}
		bindings = append(bindings, planned...)
	}
	for _, b := range bindings {
		b.dst.lora = b.term
	}
	return nil
}

func (m *Model) stripLoRAPrefix(name string) (string, error) {
	s := strings.TrimPrefix(name, "base_model.model.")
	if m.basePfx != "" {
		if rest, ok := strings.CutPrefix(s, m.basePfx); ok {
			s = rest
		} else if rest, ok := strings.CutPrefix(s, "model."); ok {
			s = rest
		}
	}
	if !strings.HasPrefix(s, "layers.") {
		return "", fmt.Errorf("lora module %q: unsupported path (expected %slayers.<idx>.<proj>)", name, m.basePfx)
	}
	return s, nil
}

func (m *Model) planLayerLoRA(rel string, mod LoRAModule) ([]loraBinding, error) {
	rest := strings.TrimPrefix(rel, "layers.")
	idxStr, proj, ok := strings.Cut(rest, ".")
	if !ok {
		return nil, fmt.Errorf("lora module %q: missing projection name", mod.Name)
	}
	layerIdx, err := strconv.Atoi(idxStr)
	if err != nil || layerIdx < 0 || layerIdx >= len(m.layers) {
		return nil, fmt.Errorf("lora module %q: layer index %q out of range [0, %d)", mod.Name, idxStr, len(m.layers))
	}
	l := &m.layers[layerIdx]
	hSize := m.cfg.HiddenSize
	rank := mod.A.Shape[0]
	inDim := mod.A.Shape[1]
	outDim := mod.B.Shape[0]

	planOne := func(dst *weightMatrix, wantOut, wantIn int, b weightMatrix) ([]loraBinding, error) {
		if len(dst.view.Shape) == 0 {
			return nil, fmt.Errorf("lora %q: layer %d does not use projection %q", mod.Name, layerIdx, proj)
		}
		if inDim != wantIn || outDim != wantOut {
			return nil, fmt.Errorf("lora %q: shape [%d,%d] != expected [%d,%d]", mod.Name, outDim, inDim, wantOut, wantIn)
		}
		if dst.lora != nil {
			return nil, fmt.Errorf("lora %q: target projection already has a LoRA attached", mod.Name)
		}
		return []loraBinding{{dst: dst, term: &loraTerm{a: mod.A, b: b, rank: rank, scale: mod.Scale}}}, nil
	}

	hasStandardAttn := l.deltaNet == nil && l.kda == nil && l.mamba2 == nil && l.shortConv == nil && l.mla == nil && !l.isMLPOnly
	hasDenseMLP := l.moe == nil || l.gemma4MoE != nil

	switch proj {
	case "self_attn.q_proj":
		if !hasStandardAttn {
			return nil, fmt.Errorf("lora %q: layer %d does not use standard self_attn", mod.Name, layerIdx)
		}
		qDim := l.numHeads * l.headDim
		if m.cfg.AttnGateFusedInQ {
			if len(l.qWeight.view.Shape) == 0 || len(l.attnGateWeight.view.Shape) == 0 {
				return nil, fmt.Errorf("lora %q: layer %d does not use projection %q", mod.Name, layerIdx, proj)
			}
			if inDim != hSize || outDim != 2*qDim {
				return nil, fmt.Errorf("lora %q: shape [%d,%d] != expected [%d,%d]", mod.Name, outDim, inDim, 2*qDim, hSize)
			}
			if l.qWeight.lora != nil || l.attnGateWeight.lora != nil {
				return nil, fmt.Errorf("lora %q: target q_proj already has a LoRA attached", mod.Name)
			}
			return []loraBinding{
				{
					dst:  &l.qWeight,
					term: &loraTerm{a: mod.A, b: groupedMatrix(mod.B, l.headDim, 2*l.headDim, 0), rank: rank, scale: mod.Scale},
				},
				{
					dst:  &l.attnGateWeight,
					term: &loraTerm{a: mod.A, b: groupedMatrix(mod.B, l.headDim, 2*l.headDim, l.headDim), rank: rank, scale: mod.Scale},
				},
			}, nil
		}
		return planOne(&l.qWeight, qDim, hSize, contigMatrix(mod.B))

	case "self_attn.k_proj":
		if !hasStandardAttn {
			return nil, fmt.Errorf("lora %q: layer %d does not use standard self_attn", mod.Name, layerIdx)
		}
		return planOne(&l.kWeight, l.numKVHeads*l.headDim, hSize, contigMatrix(mod.B))

	case "self_attn.v_proj":
		if !hasStandardAttn {
			return nil, fmt.Errorf("lora %q: layer %d does not use standard self_attn", mod.Name, layerIdx)
		}
		return planOne(&l.vWeight, l.numKVHeads*l.headDim, hSize, contigMatrix(mod.B))

	case "self_attn.o_proj":
		if !hasStandardAttn {
			return nil, fmt.Errorf("lora %q: layer %d does not use standard self_attn", mod.Name, layerIdx)
		}
		return planOne(&l.oWeight, hSize, l.numHeads*l.headDim, contigMatrix(mod.B))

	case "mlp.gate_proj":
		if !hasDenseMLP {
			return nil, fmt.Errorf("lora %q: layer %d does not use dense MLP", mod.Name, layerIdx)
		}
		return planOne(&l.gateWeight, l.intermediateSize, hSize, contigMatrix(mod.B))

	case "mlp.up_proj":
		if !hasDenseMLP {
			return nil, fmt.Errorf("lora %q: layer %d does not use dense MLP", mod.Name, layerIdx)
		}
		return planOne(&l.upWeight, l.intermediateSize, hSize, contigMatrix(mod.B))

	case "mlp.down_proj":
		if !hasDenseMLP {
			return nil, fmt.Errorf("lora %q: layer %d does not use dense MLP", mod.Name, layerIdx)
		}
		return planOne(&l.downWeight, hSize, l.intermediateSize, contigMatrix(mod.B))

	case "linear_attn.in_proj_qkv":
		if l.deltaNet == nil {
			return nil, fmt.Errorf("lora %q: layer %d is not a DeltaNet layer", mod.Name, layerIdx)
		}
		dn := l.deltaNet
		if len(dn.qProj.view.Shape) == 0 || len(dn.kProj.view.Shape) == 0 || len(dn.vProj.view.Shape) == 0 {
			return nil, fmt.Errorf("lora %q: layer %d does not use projection %q", mod.Name, layerIdx, proj)
		}
		keyDim := dn.numKHeads * dn.headKDim
		valDim := dn.numVHeads * dn.headVDim
		convDim := 2*keyDim + valDim
		if inDim != hSize || outDim != convDim {
			return nil, fmt.Errorf("lora %q: shape [%d,%d] != expected [%d,%d]", mod.Name, outDim, inDim, convDim, hSize)
		}
		if dn.qProj.lora != nil || dn.kProj.lora != nil || dn.vProj.lora != nil {
			return nil, fmt.Errorf("lora %q: target in_proj_qkv already has a LoRA attached", mod.Name)
		}
		qB, err := mod.B.SliceRows(0, keyDim)
		if err != nil {
			return nil, err
		}
		kB, err := mod.B.SliceRows(keyDim, 2*keyDim)
		if err != nil {
			return nil, err
		}
		vB, err := mod.B.SliceRows(2*keyDim, convDim)
		if err != nil {
			return nil, err
		}
		return []loraBinding{
			{dst: &dn.qProj, term: &loraTerm{a: mod.A, b: contigMatrix(qB), rank: rank, scale: mod.Scale}},
			{dst: &dn.kProj, term: &loraTerm{a: mod.A, b: contigMatrix(kB), rank: rank, scale: mod.Scale}},
			{dst: &dn.vProj, term: &loraTerm{a: mod.A, b: contigMatrix(vB), rank: rank, scale: mod.Scale}},
		}, nil

	case "linear_attn.in_proj_z":
		if l.deltaNet == nil {
			return nil, fmt.Errorf("lora %q: layer %d is not a DeltaNet layer", mod.Name, layerIdx)
		}
		dn := l.deltaNet
		return planOne(&dn.zProj, dn.numVHeads*dn.headVDim, hSize, contigMatrix(mod.B))

	case "linear_attn.in_proj_b":
		if l.deltaNet == nil {
			return nil, fmt.Errorf("lora %q: layer %d is not a DeltaNet layer", mod.Name, layerIdx)
		}
		dn := l.deltaNet
		return planOne(&dn.bProj, dn.numVHeads, hSize, contigMatrix(mod.B))

	case "linear_attn.in_proj_a":
		if l.deltaNet == nil {
			return nil, fmt.Errorf("lora %q: layer %d is not a DeltaNet layer", mod.Name, layerIdx)
		}
		dn := l.deltaNet
		return planOne(&dn.aProj, dn.numVHeads, hSize, contigMatrix(mod.B))

	case "linear_attn.out_proj":
		if l.deltaNet == nil {
			return nil, fmt.Errorf("lora %q: layer %d is not a DeltaNet layer", mod.Name, layerIdx)
		}
		dn := l.deltaNet
		return planOne(&dn.outProj, hSize, dn.numVHeads*dn.headVDim, contigMatrix(mod.B))

	default:
		return nil, fmt.Errorf("lora module %q: unsupported target projection %q", mod.Name, proj)
	}
}
