// Cloudflare Clef JointSchemaHead (joint_schema_model.py):
// evidence-routing cross-attention layers, pre-norm transformer decoder layers
// over questions, lexical-anchor prior, and residual option scoring.

package heads

import (
	"bytes"
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"

	"github.com/townsendmerino/refforward/internal/fmath"
	"github.com/townsendmerino/refforward/safetensors"
)

const clefLayerNormEps = 1e-5

// ClefConfig holds the hyperparameters from joint_head_config.json.
type ClefConfig struct {
	HiddenSize    int `json:"hidden_size"`
	Width         int `json:"width"`
	RoutingLayers int `json:"routing_layers"`
	Layers        int `json:"layers"`
	Heads         int `json:"heads"`
	Feedforward   int `json:"feedforward"`
}

// ClefQuestion describes one schema question and its token spans inside a
// Clef-encoded prompt sequence. Type is 0 (noul), 1 (choice), or 2 (score);
// spans are half-open [start, end) token indices.
type ClefQuestion struct {
	Type         int
	QuestionSpan [2]int
	OptionSpans  [][2]int
}

type clefMHAWeights struct {
	qWeight safetensors.View // [W, W]
	kWeight safetensors.View // [W, W]
	vWeight safetensors.View // [W, W]
	qBias   []float64        // [W]
	kBias   []float64        // [W]
	vBias   []float64        // [W]
	oWeight safetensors.View // [W, W]
	oBias   []float64        // [W]
}

type clefRoutingLayer struct {
	queryNormW, queryNormB   []float64
	memoryNormW, memoryNormB []float64
	attn                     clefMHAWeights
	ffNormW, ffNormB         []float64
	ff1W                     safetensors.View // [F, W]
	ff1B                     []float64        // [F]
	ff2W                     safetensors.View // [W, F]
	ff2B                     []float64        // [W]
}

type clefDecoderLayer struct {
	norm1W, norm1B []float64
	selfAttn       clefMHAWeights
	norm2W, norm2B []float64
	crossAttn      clefMHAWeights
	norm3W, norm3B []float64
	linear1W       safetensors.View // [F, W]
	linear1B       []float64        // [F]
	linear2W       safetensors.View // [W, F]
	linear2B       []float64        // [W]
}

// ClefHead is a loaded JointSchemaHead ready to score options over backbone
// post-final-norm hidden states.
type ClefHead struct {
	store *safetensors.Store
	cfg   ClefConfig

	hiddenNormW, hiddenNormB []float64

	memoryProj    safetensors.View // [W, H]
	questionProj  safetensors.View // [W, H]
	globalProj    safetensors.View // [W, H]
	optCtxProj    safetensors.View // [W, H]
	optLexProj    safetensors.View // [W, H]
	optQuestProj  safetensors.View // [W, H]
	typeEmbedding safetensors.View // [3, W]

	routingLayers []clefRoutingLayer
	decoderLayers []clefDecoderLayer

	optSummaryNormW, optSummaryNormB []float64
	fieldNormW, fieldNormB           []float64
	optionNormW, optionNormB         []float64

	res0W safetensors.View // [W, 4*W]
	res0B []float64        // [W]
	res3W safetensors.View // [1, W]
	res3B []float64        // [1]

	priorLogitScale float64
	jointLogitScale float64
	residualGate    float64
}

// LoadClefHead loads joint_head_config.json and joint_head.safetensors from dir.
// Unknown config keys, unexpected tensors, or shape mismatches are rejected.
func LoadClefHead(dir string) (*ClefHead, error) {
	cfgBytes, err := os.ReadFile(filepath.Join(dir, "joint_head_config.json"))
	if err != nil {
		return nil, fmt.Errorf("read joint_head_config.json: %w", err)
	}
	dec := json.NewDecoder(bytes.NewReader(cfgBytes))
	dec.DisallowUnknownFields()
	var cfg ClefConfig
	if err := dec.Decode(&cfg); err != nil {
		return nil, fmt.Errorf("parse joint_head_config.json: %w", err)
	}
	if cfg.HiddenSize <= 0 || cfg.Width <= 0 || cfg.RoutingLayers <= 0 || cfg.Layers <= 0 || cfg.Heads <= 0 || cfg.Feedforward <= 0 {
		return nil, fmt.Errorf("invalid clef head config: %+v", cfg)
	}
	if cfg.Width%cfg.Heads != 0 {
		return nil, fmt.Errorf("clef width (%d) not divisible by heads (%d)", cfg.Width, cfg.Heads)
	}

	store, err := safetensors.OpenFile(filepath.Join(dir, "joint_head.safetensors"))
	if err != nil {
		return nil, fmt.Errorf("open joint_head.safetensors: %w", err)
	}
	ok := false
	defer func() {
		if !ok {
			_ = store.Close()
		}
	}()

	seen := make(map[string]bool)
	markView := func(name string, shape ...int) (safetensors.View, error) {
		seen[name] = true
		return viewTensor(store, name, shape...)
	}
	markRead := func(name string, shape ...int) ([]float64, error) {
		seen[name] = true
		return readTensor(store, name, shape...)
	}
	markScalar := func(name string) (float64, error) {
		seen[name] = true
		return readScalar(store, name)
	}
	loadMHA := func(pfx string, w int) (clefMHAWeights, error) {
		inW, err := markView(pfx+"in_proj_weight", 3*w, w)
		if err != nil {
			return clefMHAWeights{}, err
		}
		inB, err := markRead(pfx+"in_proj_bias", 3*w)
		if err != nil {
			return clefMHAWeights{}, err
		}
		qW, err := inW.SliceRows(0, w)
		if err != nil {
			return clefMHAWeights{}, err
		}
		kW, err := inW.SliceRows(w, 2*w)
		if err != nil {
			return clefMHAWeights{}, err
		}
		vW, err := inW.SliceRows(2*w, 3*w)
		if err != nil {
			return clefMHAWeights{}, err
		}
		oW, err := markView(pfx+"out_proj.weight", w, w)
		if err != nil {
			return clefMHAWeights{}, err
		}
		oB, err := markRead(pfx+"out_proj.bias", w)
		if err != nil {
			return clefMHAWeights{}, err
		}
		return clefMHAWeights{
			qWeight: qW, kWeight: kW, vWeight: vW,
			qBias: inB[:w], kBias: inB[w : 2*w], vBias: inB[2*w : 3*w],
			oWeight: oW, oBias: oB,
		}, nil
	}

	H, W, F := cfg.HiddenSize, cfg.Width, cfg.Feedforward
	h := &ClefHead{store: store, cfg: cfg}

	if h.hiddenNormW, err = markRead("hidden_norm.weight", H); err != nil {
		return nil, err
	}
	if h.hiddenNormB, err = markRead("hidden_norm.bias", H); err != nil {
		return nil, err
	}
	if h.memoryProj, err = markView("memory_projection.weight", W, H); err != nil {
		return nil, err
	}
	if h.questionProj, err = markView("question_projection.weight", W, H); err != nil {
		return nil, err
	}
	if h.globalProj, err = markView("global_projection.weight", W, H); err != nil {
		return nil, err
	}
	if h.optCtxProj, err = markView("option_context_projection.weight", W, H); err != nil {
		return nil, err
	}
	if h.optLexProj, err = markView("option_lexical_projection.weight", W, H); err != nil {
		return nil, err
	}
	if h.optQuestProj, err = markView("option_question_projection.weight", W, H); err != nil {
		return nil, err
	}
	if h.typeEmbedding, err = markView("type_embedding.weight", 3, W); err != nil {
		return nil, err
	}

	h.routingLayers = make([]clefRoutingLayer, cfg.RoutingLayers)
	for i := range cfg.RoutingLayers {
		pfx := fmt.Sprintf("evidence_layers.%d.", i)
		rl := &h.routingLayers[i]
		if rl.queryNormW, err = markRead(pfx+"query_norm.weight", W); err != nil {
			return nil, err
		}
		if rl.queryNormB, err = markRead(pfx+"query_norm.bias", W); err != nil {
			return nil, err
		}
		if rl.memoryNormW, err = markRead(pfx+"memory_norm.weight", W); err != nil {
			return nil, err
		}
		if rl.memoryNormB, err = markRead(pfx+"memory_norm.bias", W); err != nil {
			return nil, err
		}
		if rl.attn, err = loadMHA(pfx+"attention.", W); err != nil {
			return nil, err
		}
		if rl.ffNormW, err = markRead(pfx+"feedforward_norm.weight", W); err != nil {
			return nil, err
		}
		if rl.ffNormB, err = markRead(pfx+"feedforward_norm.bias", W); err != nil {
			return nil, err
		}
		if rl.ff1W, err = markView(pfx+"feedforward.0.weight", F, W); err != nil {
			return nil, err
		}
		if rl.ff1B, err = markRead(pfx+"feedforward.0.bias", F); err != nil {
			return nil, err
		}
		if rl.ff2W, err = markView(pfx+"feedforward.3.weight", W, F); err != nil {
			return nil, err
		}
		if rl.ff2B, err = markRead(pfx+"feedforward.3.bias", W); err != nil {
			return nil, err
		}
	}

	h.decoderLayers = make([]clefDecoderLayer, cfg.Layers)
	for i := range cfg.Layers {
		pfx := fmt.Sprintf("layers.%d.", i)
		dl := &h.decoderLayers[i]
		if dl.norm1W, err = markRead(pfx+"norm1.weight", W); err != nil {
			return nil, err
		}
		if dl.norm1B, err = markRead(pfx+"norm1.bias", W); err != nil {
			return nil, err
		}
		if dl.selfAttn, err = loadMHA(pfx+"self_attn.", W); err != nil {
			return nil, err
		}
		if dl.norm2W, err = markRead(pfx+"norm2.weight", W); err != nil {
			return nil, err
		}
		if dl.norm2B, err = markRead(pfx+"norm2.bias", W); err != nil {
			return nil, err
		}
		if dl.crossAttn, err = loadMHA(pfx+"multihead_attn.", W); err != nil {
			return nil, err
		}
		if dl.norm3W, err = markRead(pfx+"norm3.weight", W); err != nil {
			return nil, err
		}
		if dl.norm3B, err = markRead(pfx+"norm3.bias", W); err != nil {
			return nil, err
		}
		if dl.linear1W, err = markView(pfx+"linear1.weight", F, W); err != nil {
			return nil, err
		}
		if dl.linear1B, err = markRead(pfx+"linear1.bias", F); err != nil {
			return nil, err
		}
		if dl.linear2W, err = markView(pfx+"linear2.weight", W, F); err != nil {
			return nil, err
		}
		if dl.linear2B, err = markRead(pfx+"linear2.bias", W); err != nil {
			return nil, err
		}
	}

	if h.optSummaryNormW, err = markRead("option_summary_norm.weight", W); err != nil {
		return nil, err
	}
	if h.optSummaryNormB, err = markRead("option_summary_norm.bias", W); err != nil {
		return nil, err
	}
	if h.fieldNormW, err = markRead("field_norm.weight", W); err != nil {
		return nil, err
	}
	if h.fieldNormB, err = markRead("field_norm.bias", W); err != nil {
		return nil, err
	}
	if h.optionNormW, err = markRead("option_norm.weight", W); err != nil {
		return nil, err
	}
	if h.optionNormB, err = markRead("option_norm.bias", W); err != nil {
		return nil, err
	}
	if h.res0W, err = markView("residual_scorer.0.weight", W, 4*W); err != nil {
		return nil, err
	}
	if h.res0B, err = markRead("residual_scorer.0.bias", W); err != nil {
		return nil, err
	}
	if h.res3W, err = markView("residual_scorer.3.weight", 1, W); err != nil {
		return nil, err
	}
	if h.res3B, err = markRead("residual_scorer.3.bias", 1); err != nil {
		return nil, err
	}
	if h.priorLogitScale, err = markScalar("prior_logit_scale"); err != nil {
		return nil, err
	}
	if h.jointLogitScale, err = markScalar("joint_logit_scale"); err != nil {
		return nil, err
	}
	if h.residualGate, err = markScalar("residual_gate"); err != nil {
		return nil, err
	}

	for _, name := range store.Names() {
		if !seen[name] {
			return nil, fmt.Errorf("unexpected tensor %q in joint_head.safetensors", name)
		}
	}

	ok = true
	return h, nil
}

// Close releases the underlying safetensors memory mapping.
func (c *ClefHead) Close() error {
	if c == nil || c.store == nil {
		return nil
	}
	return c.store.Close()
}

// Config returns the loaded ClefHead hyperparameters.
func (c *ClefHead) Config() ClefConfig {
	return c.cfg
}

// Forward runs JointSchemaHead on one record's post-final-norm backbone hidden
// states ([L][HiddenSize]), token ids ([L]), schema questions, and raw lm_head
// row lookup callback. It returns per-question option logits and softmax
// probabilities in the question/option order given.
func (c *ClefHead) Forward(
	lastHidden [][]float64,
	inputIDs []int,
	questions []ClefQuestion,
	lmHeadRow func(tokenID int) ([]float64, error),
) (logits [][]float64, probs [][]float64, err error) {
	L := len(lastHidden)
	H, W, F := c.cfg.HiddenSize, c.cfg.Width, c.cfg.Feedforward
	if L == 0 {
		return nil, nil, fmt.Errorf("clef Forward: empty hidden states")
	}
	if len(inputIDs) != L {
		return nil, nil, fmt.Errorf("clef Forward: len(inputIDs)=%d != len(lastHidden)=%d", len(inputIDs), L)
	}
	if len(questions) == 0 {
		return nil, nil, fmt.Errorf("clef Forward: no questions")
	}
	for i, row := range lastHidden {
		if len(row) != H {
			return nil, nil, fmt.Errorf("clef Forward: lastHidden[%d] width %d, want %d", i, len(row), H)
		}
	}

	// Step 1: normalize backbone hidden states and project sequence memory.
	h := make([][]float64, L)
	for pos := range L {
		h[pos] = layerNorm(lastHidden[pos], c.hiddenNormW, c.hiddenNormB, clefLayerNormEps)
	}
	memory := linearBatch(h, c.memoryProj, nil, W, H)
	g := h[L-1]

	// Step 2 & 3: mean-pool question spans, option context spans, and raw
	// lm_head lexical anchors, then build flat option queries across all questions.
	Q := len(questions)
	qVecs := make([][]float64, Q)
	lexVecs := make([][][]float64, Q)
	optCounts := make([]int, Q)
	totalOpts := 0
	for q, qSpec := range questions {
		if qSpec.Type < 0 || qSpec.Type > 2 {
			return nil, nil, fmt.Errorf("clef Forward: question %d invalid type %d", q, qSpec.Type)
		}
		if err := validateSpan(qSpec.QuestionSpan, L); err != nil {
			return nil, nil, fmt.Errorf("clef Forward: question %d question_span: %w", q, err)
		}
		if len(qSpec.OptionSpans) == 0 {
			return nil, nil, fmt.Errorf("clef Forward: question %d has no options", q)
		}
		qVecs[q] = meanPoolRows(h[qSpec.QuestionSpan[0]:qSpec.QuestionSpan[1]], H)
		optCounts[q] = len(qSpec.OptionSpans)
		totalOpts += len(qSpec.OptionSpans)
	}

	ctxFlat := make([][]float64, 0, totalOpts)
	lexFlat := make([][]float64, 0, totalOpts)
	qForOpt := make([][]float64, 0, totalOpts)
	for q, qSpec := range questions {
		lexVecs[q] = make([][]float64, len(qSpec.OptionSpans))
		for o, span := range qSpec.OptionSpans {
			if err := validateSpan(span, L); err != nil {
				return nil, nil, fmt.Errorf("clef Forward: question %d option %d span: %w", q, o, err)
			}
			ctxFlat = append(ctxFlat, meanPoolRows(h[span[0]:span[1]], H))
			lexRows := make([][]float64, span[1]-span[0])
			for t := span[0]; t < span[1]; t++ {
				row, err := lmHeadRow(inputIDs[t])
				if err != nil {
					return nil, nil, fmt.Errorf("clef Forward: lm_head row for token %d: %w", inputIDs[t], err)
				}
				if len(row) != H {
					return nil, nil, fmt.Errorf("clef Forward: lm_head row for token %d width %d, want %d", inputIDs[t], len(row), H)
				}
				lexRows[t-span[0]] = row
			}
			lex := meanPoolRows(lexRows, H)
			lexVecs[q][o] = lex
			lexFlat = append(lexFlat, lex)
			qForOpt = append(qForOpt, qVecs[q])
		}
	}

	pCtx := linearBatch(ctxFlat, c.optCtxProj, nil, W, H)
	pLex := linearBatch(lexFlat, c.optLexProj, nil, W, H)
	pQ := linearBatch(qForOpt, c.optQuestProj, nil, W, H)
	opt := make([][]float64, totalOpts)
	for i := range totalOpts {
		row := make([]float64, W)
		for d := range W {
			row[d] = pCtx[i][d] + pLex[i][d] + pQ[i][d]
		}
		opt[i] = row
	}

	// Step 4: EvidenceRoutingLayers (memory IS normalized here).
	headDim := W / c.cfg.Heads
	for i := range c.routingLayers {
		rl := &c.routingLayers[i]
		qn := layerNormBatch(opt, rl.queryNormW, rl.queryNormB, clefLayerNormEps)
		mn := layerNormBatch(memory, rl.memoryNormW, rl.memoryNormB, clefLayerNormEps)
		attnOut := evalClefMHA(qn, mn, mn, &rl.attn, c.cfg.Heads, headDim)
		opt = addRows(opt, attnOut)
		fn := layerNormBatch(opt, rl.ffNormW, rl.ffNormB, clefLayerNormEps)
		ffOut := evalClefFFN(fn, rl.ff1W, rl.ff1B, rl.ff2W, rl.ff2B, W, F)
		opt = addRows(opt, ffOut)
	}

	// Step 5 & 6: Split routed options per question, pool option summaries, and
	// build field representations for the transformer decoder.
	routed := make([][][]float64, Q)
	off := 0
	for q, cnt := range optCounts {
		routed[q] = opt[off : off+cnt]
		off += cnt
	}
	baseFields := linearBatch(qVecs, c.questionProj, nil, W, H)
	globalProj := linear(g, c.globalProj, nil, W, H)
	invSqrtW := 1.0 / math.Sqrt(float64(W))

	fields := make([][]float64, Q)
	typeBuf := make([]float64, W)
	for q := range Q {
		cnt := optCounts[q]
		weights := make([]float64, cnt)
		for o := range cnt {
			weights[o] = dot(routed[q][o], baseFields[q]) * invSqrtW
		}
		softmaxInPlace(weights)
		summary := make([]float64, W)
		for o, w := range weights {
			for d := range W {
				summary[d] += float64(w * routed[q][o][d])
			}
		}
		sumNorm := layerNorm(summary, c.optSummaryNormW, c.optSummaryNormB, clefLayerNormEps)
		if err := c.typeEmbedding.DecodeFloat64(typeBuf, questions[q].Type*W); err != nil {
			return nil, nil, err
		}
		row := make([]float64, W)
		for d := range W {
			row[d] = baseFields[q][d] + sumNorm[d] + globalProj[d] + typeBuf[d]
		}
		fields[q] = row
	}

	// Step 7: Pre-norm TransformerDecoderLayers (memory is NOT normalized here).
	for i := range c.decoderLayers {
		dl := &c.decoderLayers[i]
		x1 := layerNormBatch(fields, dl.norm1W, dl.norm1B, clefLayerNormEps)
		fields = addRows(fields, evalClefMHA(x1, x1, x1, &dl.selfAttn, c.cfg.Heads, headDim))
		x2 := layerNormBatch(fields, dl.norm2W, dl.norm2B, clefLayerNormEps)
		fields = addRows(fields, evalClefMHA(x2, memory, memory, &dl.crossAttn, c.cfg.Heads, headDim))
		x3 := layerNormBatch(fields, dl.norm3W, dl.norm3B, clefLayerNormEps)
		fields = addRows(fields, evalClefFFN(x3, dl.linear1W, dl.linear1B, dl.linear2W, dl.linear2B, W, F))
	}
	finalFields := layerNormBatch(fields, c.fieldNormW, c.fieldNormB, clefLayerNormEps)

	// Step 8 & 9: Score each option as prior + sigmoid(residual_gate) * joint
	// and apply per-question softmax.
	maxScale := fmath.Log(100.0)
	priorScale := fmath.Exp(min(c.priorLogitScale, maxScale))
	jointScale := fmath.Exp(min(c.jointLogitScale, maxScale))
	gate := sigmoid(c.residualGate)

	logits = make([][]float64, Q)
	probs = make([][]float64, Q)
	for q := range Q {
		cnt := optCounts[q]
		anchorSum := make([]float64, H)
		for d := range H {
			anchorSum[d] = qVecs[q][d] + g[d]
		}
		anchor := l2Normalize(anchorSum, 1e-12)
		fieldVec := finalFields[q]
		fieldUnit := l2Normalize(fieldVec, 1e-12)

		qLogits := make([]float64, cnt)
		for o := range cnt {
			lexUnit := l2Normalize(lexVecs[q][o], 1e-12)
			prior := float64(priorScale * dot(lexUnit, anchor))

			oVec := layerNorm(routed[q][o], c.optionNormW, c.optionNormB, clefLayerNormEps)
			oUnit := l2Normalize(oVec, 1e-12)
			cosVal := dot(fieldUnit, oUnit)

			feat := make([]float64, 4*W)
			copy(feat[0:W], fieldVec)
			copy(feat[W:2*W], oVec)
			for d := range W {
				feat[2*W+d] = fieldVec[d] * oVec[d]
				feat[3*W+d] = math.Abs(fieldVec[d] - oVec[d])
			}
			resHid := linear(feat, c.res0W, c.res0B, W, 4*W)
			for d := range W {
				resHid[d] = gelu(resHid[d])
			}
			residual := linear(resHid, c.res3W, c.res3B, 1, W)[0]

			joint := float64(jointScale*cosVal) + residual
			qLogits[o] = prior + float64(gate*joint)
		}
		qProbs := append([]float64(nil), qLogits...)
		softmaxInPlace(qProbs)
		logits[q] = qLogits
		probs[q] = qProbs
	}
	return logits, probs, nil
}

func validateSpan(span [2]int, seqLen int) error {
	if span[0] < 0 || span[1] <= span[0] || span[1] > seqLen {
		return fmt.Errorf("span %v out of range for sequence length %d", span, seqLen)
	}
	return nil
}

func meanPoolRows(rows [][]float64, width int) []float64 {
	out := make([]float64, width)
	invN := 1.0 / float64(len(rows))
	for _, row := range rows {
		for d := range width {
			out[d] += row[d]
		}
	}
	for d := range width {
		out[d] *= invN
	}
	return out
}

func layerNormBatch(xs [][]float64, w, b []float64, eps float64) [][]float64 {
	out := make([][]float64, len(xs))
	for i, row := range xs {
		out[i] = layerNorm(row, w, b, eps)
	}
	return out
}

func addRows(a, b [][]float64) [][]float64 {
	out := make([][]float64, len(a))
	for i := range a {
		row := make([]float64, len(a[i]))
		for d := range a[i] {
			row[d] = a[i][d] + b[i][d]
		}
		out[i] = row
	}
	return out
}

func evalClefMHA(qIn, kIn, vIn [][]float64, mha *clefMHAWeights, nHeads, headDim int) [][]float64 {
	w := nHeads * headDim
	qs := linearBatch(qIn, mha.qWeight, mha.qBias, w, w)
	ks := linearBatch(kIn, mha.kWeight, mha.kBias, w, w)
	vs := linearBatch(vIn, mha.vWeight, mha.vBias, w, w)
	ctx := attendNonCausal(qs, ks, vs, nHeads, nHeads, headDim)
	return linearBatch(ctx, mha.oWeight, mha.oBias, w, w)
}

func evalClefFFN(x [][]float64, w1 safetensors.View, b1 []float64, w2 safetensors.View, b2 []float64, width, ff int) [][]float64 {
	h := linearBatch(x, w1, b1, ff, width)
	for pos := range h {
		for i := range ff {
			h[pos][i] = gelu(h[pos][i])
		}
	}
	return linearBatch(h, w2, b2, width, ff)
}
