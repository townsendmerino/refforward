// Bidirectional encoder forward pass (bert, roberta, xlm-roberta, nomic_bert,
// gte, embedding_gemma2), sentence-transformers pooling (mean, CLS, optional L2
// normalization), BERT sequence classification head (cross-encoder), and BERT
// MLM / SPLADE head.

package forward

import (
	"fmt"
	"math"

	"github.com/townsendmerino/refforward/config"
	"github.com/townsendmerino/refforward/internal/fmath"
	"github.com/townsendmerino/refforward/safetensors"
)

// encoderLayer holds one post-norm bidirectional encoder block's weights.
// Matrices are zero-copy views into the checkpoint (including row-range slices
// of fused/packed QKV or up_gate projections).
type encoderLayer struct {
	qWeight    weightMatrix
	qBias      []float64
	kWeight    weightMatrix
	kBias      []float64
	vWeight    weightMatrix
	vBias      []float64
	oWeight    weightMatrix
	oBias      []float64
	attnLN     []float64
	attnLNBias []float64

	// Dense MLP (BERT / RoBERTa / XLM-R / Nomic dense GELU):
	//   out(act(inter(x)))
	interWeight weightMatrix
	interBias   []float64
	// Gated MLP (Nomic SwiGLU/GeGLU: up=fc11, gate=fc12; GTE GeGLU: up_gate=[up||gate]):
	//   out(up(x) * act(gate(x)))
	upWeight   weightMatrix
	upBias     []float64
	gateWeight weightMatrix
	gateBias   []float64
	// Output projection shared by dense and gated MLPs.
	outWeight weightMatrix
	outBias   []float64

	// Optional Nomic-MoE FFN (non-nil on odd layers of nomic-embed-text-v2-moe).
	moe *encoderMoELayer

	outLN     []float64
	outLNBias []float64
}

// Encoder holds a loaded bidirectional encoder checkpoint (bert, roberta,
// xlm-roberta, nomic_bert, gte) and any optional head weights present in the
// checkpoint (pooler + sequence classifier for cross-encoders, or BERT MLM head
// for SPLADE).
type Encoder struct {
	cfg   config.Encoder
	store *safetensors.Store

	wordEmbeddings      safetensors.View
	hasPosEmbed         bool
	positionEmbeddings  safetensors.View
	hasTypeEmbed        bool
	tokenTypeEmbeddings safetensors.View
	embedLN             []float64
	embedLNBias         []float64

	// Precomputed static RoPE inverse frequencies when cfg.PosType == EncPosRoPE.
	invFreq []float64

	layers []encoderLayer

	// Optional EmbeddingGemma 2 backbone (non-nil when cfg.ModelType == "embedding_gemma2").
	gemma *gemmaEncoderModel

	// Optional BertPooler (dense + tanh on token 0) and classification head
	// (BertForSequenceClassification).
	hasPooler        bool
	poolerWeight     weightMatrix
	poolerBias       []float64
	hasClassifier    bool
	classifierWeight weightMatrix
	classifierBias   []float64

	// Optional BERT masked-LM head (BertForMaskedLM / SPLADE).
	hasMLMHead         bool
	mlmTransformWeight weightMatrix
	mlmTransformBias   []float64
	mlmTransformLN     []float64
	mlmTransformLNBias []float64
	mlmDecoderWeight   weightMatrix
	mlmDecoderBias     []float64

	closed bool // weight views point into unmapped memory once set
}

// Config returns the resolved encoder configuration.
func (e *Encoder) Config() config.Encoder {
	return e.cfg
}

// HiddenStates runs the bidirectional encoder forward pass on inputIDs with
// all-zero token_type_ids, returning last_hidden_state of shape [len(inputIDs), hidden_size].
func (e *Encoder) HiddenStates(inputIDs []int) ([][]float64, error) {
	return e.HiddenStatesWithTokenTypes(inputIDs, nil)
}

// HiddenStatesWithTokenTypes runs the bidirectional post-LayerNorm encoder stack
// on inputIDs and optional tokenTypeIDs (nil means all zeros), returning
// last_hidden_state of shape [len(inputIDs), hidden_size].
//
// The pass matches HF's BertModel / RobertaModel / XLMRobertaModel line by line:
//
//	embeddings:
//	    pos_ids = [0..L-1]                                               (bert)
//	    pos_ids = cumsum(id != pad) * (id != pad) + pad                  (roberta, xlm-roberta)
//	    x[t]    = LayerNorm((word[id[t]] + type[tt[t]]) + pos[pos_ids[t]])
//
//	for each layer:
//	    q, k, v = linear(x, Wq/Wk/Wv, bq/bk/bv)
//	    attn    = linear(bidir_mha(q, k, v; scale=1/sqrt(head_dim)), Wo, bo)
//	    x       = attn_ln(attn + x)                                      (post-LayerNorm)
//	    mlp     = linear(gelu(linear(x, Wi, bi)), Wout, bout)            (exact-erf GELU)
//	    x       = out_ln(mlp + x)                                        (post-LayerNorm)
func (e *Encoder) HiddenStatesWithTokenTypes(inputIDs, tokenTypeIDs []int) ([][]float64, error) {
	if e.closed {
		return nil, fmt.Errorf("encoder is closed")
	}
	if len(inputIDs) == 0 {
		return nil, fmt.Errorf("inputIDs must be non-empty")
	}
	if tokenTypeIDs != nil && len(tokenTypeIDs) != len(inputIDs) {
		return nil, fmt.Errorf("tokenTypeIDs length (%d) != inputIDs length (%d)", len(tokenTypeIDs), len(inputIDs))
	}
	if e.gemma != nil {
		if tokenTypeIDs != nil {
			return nil, fmt.Errorf("token_type_ids is not used by embedding_gemma2")
		}
		hidden, _, err := e.forwardEmbeddingGemma2(inputIDs, false)
		return hidden, err
	}

	x, err := e.embed(inputIDs, tokenTypeIDs)
	if err != nil {
		return nil, err
	}

	eps := e.cfg.LayerNormEps
	hSize := e.cfg.HiddenSize
	interSize := e.cfg.IntermediateSize

	for l := range e.layers {
		layer := &e.layers[l]

		attnOut := e.attention(layer, x)
		for pos := range x {
			x[pos] = applyEncoderNorm(addVectors(attnOut[pos], x[pos]), layer.attnLN, layer.attnLNBias, eps, e.cfg.LayerNormType)
		}

		var mlpOut [][]float64
		switch {
		case layer.moe != nil:
			mlpOut = e.moeMLP(layer.moe, x)
		case e.cfg.MLPType == config.EncMLPGated:
			// Gated GLU MLP: out(up(x) * act(gate(x))).
			// Nomic SwiGLU/GeGLU: up=fc11, gate=fc12; GTE GeGLU: up_gate=[up||gate].
			up := linearBatch(x, layer.upWeight, layer.upBias, interSize, hSize)
			gate := linearBatch(x, layer.gateWeight, layer.gateBias, interSize, hSize)
			for pos := range up {
				for i := range interSize {
					up[pos][i] *= applyEncoderAct(gate[pos][i], e.cfg.HiddenAct)
				}
			}
			mlpOut = linearBatch(up, layer.outWeight, layer.outBias, hSize, interSize)
		default:
			// Dense MLP: out(act(inter(x))).
			inter := linearBatch(x, layer.interWeight, layer.interBias, interSize, hSize)
			for pos := range inter {
				for i := range interSize {
					inter[pos][i] = applyEncoderAct(inter[pos][i], e.cfg.HiddenAct)
				}
			}
			mlpOut = linearBatch(inter, layer.outWeight, layer.outBias, hSize, interSize)
		}
		for pos := range x {
			x[pos] = applyEncoderNorm(addVectors(mlpOut[pos], x[pos]), layer.outLN, layer.outLNBias, eps, e.cfg.LayerNormType)
		}
	}
	return x, nil
}

func applyEncoderNorm(x, w, b []float64, eps float64, kind config.EncoderLayerNormType) []float64 {
	if kind == config.EncNormRMSNorm {
		return rmsNorm(x, w, eps)
	}
	return layerNorm(x, w, b, eps)
}

func applyEncoderAct(x float64, act config.Activation) float64 {
	if act == config.ActSiLU {
		return silu(x)
	}
	return gelu(x)
}

// embed builds the initial encoder hidden states:
// Norm(word_embeddings[id] [+ token_type_embeddings[tt]] [+ position_embeddings[pos]]).
func (e *Encoder) embed(inputIDs, tokenTypeIDs []int) ([][]float64, error) {
	seqLen := len(inputIDs)
	hSize := e.cfg.HiddenSize

	var posIDs []int
	if e.hasPosEmbed {
		posIDs = e.positionIDs(inputIDs)
	}
	wordRow := make([]float64, hSize)
	var typeRow, posRow []float64
	if e.hasTypeEmbed {
		typeRow = make([]float64, hSize)
	}
	if e.hasPosEmbed {
		posRow = make([]float64, hSize)
	}

	x := make([][]float64, seqLen)
	for pos, id := range inputIDs {
		if id < 0 || id >= e.cfg.VocabSize {
			return nil, fmt.Errorf("token id %d at pos %d out of vocab range [0, %d)", id, pos, e.cfg.VocabSize)
		}
		if err := e.wordEmbeddings.DecodeFloat64(wordRow, id*hSize); err != nil {
			return nil, fmt.Errorf("decode word embedding %d: %w", id, err)
		}
		if e.hasTypeEmbed {
			tt := 0
			if tokenTypeIDs != nil {
				tt = tokenTypeIDs[pos]
			}
			// GteEmbeddings clamps token_type_ids to 0 when type_vocab_size < 2.
			if e.cfg.ModelType == "gte" && e.cfg.TypeVocabSize < 2 {
				tt = 0
			}
			if tt < 0 || tt >= e.cfg.TypeVocabSize {
				return nil, fmt.Errorf("token_type_id %d at pos %d out of range [0, %d)", tt, pos, e.cfg.TypeVocabSize)
			}
			if err := e.tokenTypeEmbeddings.DecodeFloat64(typeRow, tt*hSize); err != nil {
				return nil, fmt.Errorf("decode token_type embedding %d: %w", tt, err)
			}
		}
		if e.hasPosEmbed {
			pid := posIDs[pos]
			if pid < 0 || pid >= e.cfg.MaxPositionEmbeddings {
				return nil, fmt.Errorf("position id %d at pos %d out of range [0, %d)", pid, pos, e.cfg.MaxPositionEmbeddings)
			}
			if err := e.positionEmbeddings.DecodeFloat64(posRow, pid*hSize); err != nil {
				return nil, fmt.Errorf("decode position embedding %d: %w", pid, err)
			}
		}

		sum := make([]float64, hSize)
		for i := range hSize {
			v := wordRow[i]
			if e.hasTypeEmbed {
				v += typeRow[i]
			}
			if e.hasPosEmbed {
				v += posRow[i]
			}
			sum[i] = v
		}
		x[pos] = layerNorm(sum, e.embedLN, e.embedLNBias, e.cfg.LayerNormEps)
	}
	return x, nil
}

// positionIDs computes learned absolute position indices for inputIDs.
// BERT numbers positions 0..L-1; RoBERTa and XLM-R follow HF's
// create_position_ids_from_input_ids (non-pad tokens count from pad_token_id+1;
// pad tokens keep pad_token_id).
func (e *Encoder) positionIDs(inputIDs []int) []int {
	posIDs := make([]int, len(inputIDs))
	if e.cfg.ModelType == "roberta" || e.cfg.ModelType == "xlm-roberta" {
		cum := 0
		for i, id := range inputIDs {
			if id != e.cfg.PadTokenID {
				cum++
				posIDs[i] = cum + e.cfg.PadTokenID
			} else {
				posIDs[i] = e.cfg.PadTokenID
			}
		}
		return posIDs
	}
	for i := range inputIDs {
		posIDs[i] = i
	}
	return posIDs
}

// attention is bidirectional multi-head self-attention (no causal mask),
// returning the output-projected hidden states before the residual add and
// post-LayerNorm.
func (e *Encoder) attention(layer *encoderLayer, h [][]float64) [][]float64 {
	seqLen := len(h)
	hSize := e.cfg.HiddenSize
	nHeads := e.cfg.NumAttentionHeads
	headDim := e.cfg.HeadDim
	scale := 1.0 / math.Sqrt(float64(headDim))

	qs := linearBatch(h, layer.qWeight, layer.qBias, hSize, hSize)
	ks := linearBatch(h, layer.kWeight, layer.kBias, hSize, hSize)
	vs := linearBatch(h, layer.vWeight, layer.vBias, hSize, hSize)

	if e.cfg.PosType == config.EncPosRoPE {
		invFreq := e.ropeInvFreqForLen(seqLen)
		layout := config.MRoPENone
		if e.cfg.RopeInterleaved {
			layout = config.MRoPEPairwise
		}
		for pos := range seqLen {
			p := [3]int{pos, 0, 0}
			applyRoPE(qs[pos], nHeads, headDim, p, invFreq, 1.0, layout, nil)
			applyRoPE(ks[pos], nHeads, headDim, p, invFreq, 1.0, layout, nil)
		}
	}

	attnOuts := make([][]float64, seqLen)
	for pos := range seqLen {
		attnOut := make([]float64, hSize)
		scores := make([]float64, seqLen)
		for hd := range nHeads {
			lo := hd * headDim
			hi := lo + headDim
			qHead := qs[pos][lo:hi]
			for t := range seqLen {
				kHead := ks[t][lo:hi]
				scores[t] = dot(qHead, kHead) * scale
			}
			softmaxInPlace(scores)
			outHead := attnOut[lo:hi]
			for t := range seqLen {
				w := scores[t]
				vHead := vs[t][lo:hi]
				for d := range headDim {
					outHead[d] += float64(w * vHead[d])
				}
			}
		}
		attnOuts[pos] = attnOut
	}
	return linearBatch(attnOuts, layer.oWeight, layer.oBias, hSize, hSize)
}

// ropeInvFreqForLen returns the RoPE inverse frequencies for a sequence of
// length seqLen. Static RoPE reuses e.invFreq; Nomic Dynamic NTK recomputes
// the scaled base when seqLen exceeds max_trained_positions.
func (e *Encoder) ropeInvFreqForLen(seqLen int) []float64 {
	if e.cfg.RopeScalingFactor > 0 && seqLen > e.cfg.MaxTrainedPos {
		sf := e.cfg.RopeScalingFactor
		ratio := float64(seqLen) / float64(e.cfg.MaxTrainedPos)
		factor := float64(sf*ratio) - (sf - 1.0)
		d := float64(e.cfg.RotaryDim)
		base := e.cfg.RopeTheta * fmath.Pow(factor, d/(d-2.0))
		return ropeInvFreq(e.cfg.RotaryDim, base)
	}
	return e.invFreq
}

// addVectors returns a + b elementwise as a new slice.
func addVectors(a, b []float64) []float64 {
	out := make([]float64, len(a))
	for i := range a {
		out[i] = a[i] + b[i]
	}
	return out
}
