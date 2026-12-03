// Gemma 4 conformer audio tower and optional multimodal embedder
// (Gemma4ClippableLinear, Gemma4RMSNorm, Gemma4AudioSubSampleConvProjection,
// Gemma4AudioFeedForward, Gemma4AudioLightConv1d, Gemma4AudioLayer,
// Gemma4AudioModel, and Gemma4MultimodalEmbedder in HF modeling_gemma4.py).

package audio

import (
	"fmt"
	"math"
	"os"
	"path/filepath"

	"github.com/townsendmerino/refforward/internal/fmath"
	"github.com/townsendmerino/refforward/safetensors"
)

// defaultGemma4RMSNormEps is the default eps=1e-6 of HF's Gemma4RMSNorm.
// Gemma4AudioFeedForward and Gemma4AudioLayer construct Gemma4RMSNorm without
// passing config.rms_norm_eps, whereas Gemma4AudioSubSampleConvProjectionLayer,
// Gemma4AudioLightConv1d, and Gemma4MultimodalEmbedder pass config.rms_norm_eps.
const defaultGemma4RMSNormEps = 1e-6

// gemma4ClippableLinear mirrors HF Gemma4ClippableLinear: an unbiased linear
// projection with optional input and output clamping to checkpoint bounds.
type gemma4ClippableLinear struct {
	weight    weightMatrix
	outDim    int
	inDim     int
	clipped   bool
	inputMin  float64
	inputMax  float64
	outputMin float64
	outputMax float64
}

func loadClippableLinear(store *safetensors.Store, pfx string, outDim, inDim int, clipped bool) (gemma4ClippableLinear, error) {
	v, err := viewTensor(store, pfx+"linear.weight", outDim, inDim)
	if err != nil {
		return gemma4ClippableLinear{}, err
	}
	cl := gemma4ClippableLinear{
		weight:  contigMatrix(v),
		outDim:  outDim,
		inDim:   inDim,
		clipped: clipped,
	}
	if !clipped {
		return cl, nil
	}
	if cl.inputMin, err = readScalar(store, pfx+"input_min"); err != nil {
		return cl, err
	}
	if cl.inputMax, err = readScalar(store, pfx+"input_max"); err != nil {
		return cl, err
	}
	if cl.outputMin, err = readScalar(store, pfx+"output_min"); err != nil {
		return cl, err
	}
	if cl.outputMax, err = readScalar(store, pfx+"output_max"); err != nil {
		return cl, err
	}
	return cl, nil
}

func readScalar(store *safetensors.Store, name string) (float64, error) {
	v, err := store.View(name)
	if err != nil {
		return 0, err
	}
	if len(v.Shape) != 0 && !(len(v.Shape) == 1 && v.Shape[0] == 1) {
		return 0, fmt.Errorf("tensor %q: shape %v, want scalar [] or [1]", name, v.Shape)
	}
	vals, err := v.Float64()
	if err != nil {
		return 0, err
	}
	if len(vals) != 1 {
		return 0, fmt.Errorf("tensor %q: decoded %d values, want 1", name, len(vals))
	}
	if math.IsNaN(vals[0]) {
		return 0, fmt.Errorf("tensor %q: scalar bound is NaN", name)
	}
	return vals[0], nil
}

func clampVal(x, lo, hi float64) float64 {
	if x < lo {
		x = lo
	}
	if x > hi {
		x = hi
	}
	return x
}

func clampBatch(xs [][]float64, lo, hi float64) [][]float64 {
	out := make([][]float64, len(xs))
	for pos, row := range xs {
		dst := make([]float64, len(row))
		for i, v := range row {
			dst[i] = clampVal(v, lo, hi)
		}
		out[pos] = dst
	}
	return out
}

func evalClippableLinear(xs [][]float64, cl *gemma4ClippableLinear) [][]float64 {
	in := xs
	if cl.clipped {
		in = clampBatch(xs, cl.inputMin, cl.inputMax)
	}
	out := linearBatch(in, cl.weight, nil, cl.outDim, cl.inDim)
	if cl.clipped {
		for pos := range out {
			row := out[pos]
			for i, v := range row {
				row[i] = clampVal(v, cl.outputMin, cl.outputMax)
			}
		}
	}
	return out
}

// gemma4RMSNorm computes (x / sqrt(mean(x^2) + eps)) * w (or unweighted when w
// is nil), matching HF's Gemma4RMSNorm (standard scale w, not 1+w).
func gemma4RMSNorm(x, w []float64, eps float64) []float64 {
	var sumSq float64
	for _, v := range x {
		sumSq += float64(v * v)
	}
	invRMS := 1.0 / math.Sqrt(sumSq/float64(len(x))+eps)
	y := make([]float64, len(x))
	for i, v := range x {
		val := float64(v * invRMS)
		if w != nil {
			val = float64(val * w[i])
		}
		y[i] = val
	}
	return y
}

func gemma4RMSNormBatch(xs [][]float64, w []float64, eps float64) [][]float64 {
	out := make([][]float64, len(xs))
	for pos, row := range xs {
		out[pos] = gemma4RMSNorm(row, w, eps)
	}
	return out
}

type gemma4AudioSubsampler struct {
	conv0W     []float64 // [c0, 1, 3, 3]
	norm0W     []float64 // [c0]
	conv1W     []float64 // [c1, c0, 3, 3]
	norm1W     []float64 // [c1]
	inputProjW weightMatrix
	c0, c1     int
	projInDim  int
	hiddenSize int
	normEps    float64
}

func loadGemma4AudioSubsampler(store *safetensors.Store, pfx string, cfg Gemma4AudioConfig) (gemma4AudioSubsampler, error) {
	c0, c1 := cfg.SubsamplingConvChannels[0], cfg.SubsamplingConvChannels[1]
	projIn := cfg.projInputDim()
	s := gemma4AudioSubsampler{
		c0:         c0,
		c1:         c1,
		projInDim:  projIn,
		hiddenSize: cfg.HiddenSize,
		normEps:    cfg.RMSNormEps,
	}
	var err error
	if s.conv0W, err = readTensor(store, pfx+"layer0.conv.weight", c0, 1, 3, 3); err != nil {
		return s, err
	}
	if s.norm0W, err = readTensor(store, pfx+"layer0.norm.weight", c0); err != nil {
		return s, err
	}
	if s.conv1W, err = readTensor(store, pfx+"layer1.conv.weight", c1, c0, 3, 3); err != nil {
		return s, err
	}
	if s.norm1W, err = readTensor(store, pfx+"layer1.norm.weight", c1); err != nil {
		return s, err
	}
	v, err := viewTensor(store, pfx+"input_proj_linear.weight", cfg.HiddenSize, projIn)
	if err != nil {
		return s, err
	}
	s.inputProjW = contigMatrix(v)
	return s, nil
}

func (s *gemma4AudioSubsampler) eval(features [][]float64, mask []bool) ([][]float64, []bool, error) {
	tIn := len(features)
	fIn := len(features[0])

	// Layer 0 input: [1][tIn][fIn], zeroing masked time frames without mutating features.
	plane0 := make([][]float64, tIn)
	for t := range tIn {
		if mask != nil && !mask[t] {
			plane0[t] = make([]float64, fIn)
		} else {
			plane0[t] = features[t]
		}
	}
	h0 := conv2d([][][]float64{plane0}, s.conv0W, nil, s.c0, 1, 3, 3, 2, 2, 1, 1)
	applyChannelLayerNormReLU(h0, s.norm0W, s.normEps)
	mask1 := downsampleMaskStride2(mask, len(h0[0]))

	// Layer 1 input: zero masked time frames in h0.
	if mask1 != nil {
		for ch := range s.c0 {
			for t, valid := range mask1 {
				if !valid {
					clear(h0[ch][t])
				}
			}
		}
	}
	h1 := conv2d(h0, s.conv1W, nil, s.c1, s.c0, 3, 3, 2, 2, 1, 1)
	applyChannelLayerNormReLU(h1, s.norm1W, s.normEps)
	mask2 := downsampleMaskStride2(mask1, len(h1[0]))

	tOut := len(h1[0])
	fOut := len(h1[0][0])
	if fOut*s.c1 != s.projInDim {
		return nil, nil, fmt.Errorf("subsampled feature dim %d (%d freq * %d ch) != input_proj_linear in_features %d", fOut*s.c1, fOut, s.c1, s.projInDim)
	}

	// Permute [c1][tOut][fOut] -> [tOut][fOut * c1] (freq outer, channel inner).
	flat := make([][]float64, tOut)
	for t := range tOut {
		row := make([]float64, s.projInDim)
		for f := range fOut {
			fOff := f * s.c1
			for ch := range s.c1 {
				row[fOff+ch] = h1[ch][t][f]
			}
		}
		flat[t] = row
	}
	return linearBatch(flat, s.inputProjW, nil, s.hiddenSize, s.projInDim), mask2, nil
}

// applyChannelLayerNormReLU applies bias-free LayerNorm over the channel axis
// at every (t, f) position of x ([C][T][F]), followed by ReLU, in place.
func applyChannelLayerNormReLU(x [][][]float64, w []float64, eps float64) {
	ch := len(x)
	tLen := len(x[0])
	fLen := len(x[0][0])
	buf := make([]float64, ch)
	for t := range tLen {
		for f := range fLen {
			for c := range ch {
				buf[c] = x[c][t][f]
			}
			normed := layerNorm(buf, w, nil, eps)
			for c := range ch {
				x[c][t][f] = max(0.0, normed[c])
			}
		}
	}
}

func downsampleMaskStride2(mask []bool, outLen int) []bool {
	if mask == nil {
		return nil
	}
	out := make([]bool, outLen)
	for i := range outLen {
		out[i] = mask[i*2]
	}
	return out
}

type gemma4AudioFFN struct {
	preNormW       []float64
	ffw1           gemma4ClippableLinear
	ffw2           gemma4ClippableLinear
	postNormW      []float64
	act            string
	gradClip       float64
	residualWeight float64
}

func loadGemma4AudioFFN(store *safetensors.Store, pfx string, cfg Gemma4AudioConfig) (gemma4AudioFFN, error) {
	h := cfg.HiddenSize
	var f gemma4AudioFFN
	f.act = cfg.HiddenAct
	f.gradClip = cfg.GradientClipping
	f.residualWeight = cfg.ResidualWeight

	var err error
	if f.preNormW, err = readTensor(store, pfx+"pre_layer_norm.weight", h); err != nil {
		return f, err
	}
	if f.ffw1, err = loadClippableLinear(store, pfx+"ffw_layer_1.", h*4, h, cfg.UseClippedLinears); err != nil {
		return f, err
	}
	if f.ffw2, err = loadClippableLinear(store, pfx+"ffw_layer_2.", h, h*4, cfg.UseClippedLinears); err != nil {
		return f, err
	}
	if f.postNormW, err = readTensor(store, pfx+"post_layer_norm.weight", h); err != nil {
		return f, err
	}
	return f, nil
}

func evalGemma4AudioFFN(h [][]float64, f *gemma4AudioFFN) [][]float64 {
	x := clampBatch(h, -f.gradClip, f.gradClip)
	x = gemma4RMSNormBatch(x, f.preNormW, defaultGemma4RMSNormEps)
	x = evalClippableLinear(x, &f.ffw1)
	for pos := range x {
		row := x[pos]
		for i, v := range row {
			row[i] = applyAct(v, f.act)
		}
	}
	x = evalClippableLinear(x, &f.ffw2)
	x = clampBatch(x, -f.gradClip, f.gradClip)
	x = gemma4RMSNormBatch(x, f.postNormW, defaultGemma4RMSNormEps)

	out := make([][]float64, len(h))
	for pos := range h {
		row := make([]float64, len(h[pos]))
		resRow := h[pos]
		xRow := x[pos]
		for i := range row {
			row[i] = resRow[i] + float64(xRow[i]*f.residualWeight)
		}
		out[pos] = row
	}
	return out
}

type gemma4AudioLightConv1d struct {
	preNormW    []float64
	linearStart gemma4ClippableLinear
	convWeight  []float64 // [hidden, 1, kernelSize]
	convNormW   []float64
	linearEnd   gemma4ClippableLinear
	hiddenSize  int
	kernelSize  int
	normEps     float64
	act         string
	gradClip    float64
}

func loadGemma4AudioLightConv1d(store *safetensors.Store, pfx string, cfg Gemma4AudioConfig) (gemma4AudioLightConv1d, error) {
	h := cfg.HiddenSize
	var lc gemma4AudioLightConv1d
	lc.hiddenSize = h
	lc.kernelSize = cfg.ConvKernelSize
	lc.normEps = cfg.RMSNormEps
	lc.act = cfg.HiddenAct
	lc.gradClip = cfg.GradientClipping

	var err error
	if lc.preNormW, err = readTensor(store, pfx+"pre_layer_norm.weight", h); err != nil {
		return lc, err
	}
	if lc.linearStart, err = loadClippableLinear(store, pfx+"linear_start.", h*2, h, cfg.UseClippedLinears); err != nil {
		return lc, err
	}
	if lc.convWeight, err = readTensor(store, pfx+"depthwise_conv1d.weight", h, 1, cfg.ConvKernelSize); err != nil {
		return lc, err
	}
	if lc.convNormW, err = readTensor(store, pfx+"conv_norm.weight", h); err != nil {
		return lc, err
	}
	if lc.linearEnd, err = loadClippableLinear(store, pfx+"linear_end.", h, h, cfg.UseClippedLinears); err != nil {
		return lc, err
	}
	return lc, nil
}

func evalGemma4AudioLightConv1d(h [][]float64, lc *gemma4AudioLightConv1d) [][]float64 {
	x := gemma4RMSNormBatch(h, lc.preNormW, lc.normEps)
	x = evalClippableLinear(x, &lc.linearStart)

	// GLU along the channel axis: a * sigmoid(b).
	seqLen := len(x)
	glu := make([][]float64, seqLen)
	for pos, row := range x {
		dst := make([]float64, lc.hiddenSize)
		for c := range lc.hiddenSize {
			dst[c] = row[c] / (1.0 + fmath.Exp(-row[lc.hiddenSize+c]))
		}
		glu[pos] = dst
	}

	// Causal depthwise Conv1d with left_pad = kernelSize - 1, no bias.
	convOut := make([][]float64, seqLen)
	leftPad := lc.kernelSize - 1
	for pos := range seqLen {
		row := make([]float64, lc.hiddenSize)
		for c := range lc.hiddenSize {
			wBase := c * lc.kernelSize
			var sum float64
			for k := range lc.kernelSize {
				srcPos := pos + k - leftPad
				if srcPos < 0 {
					continue
				}
				sum += float64(glu[srcPos][c] * lc.convWeight[wBase+k])
			}
			row[c] = sum
		}
		convOut[pos] = row
	}

	x = clampBatch(convOut, -lc.gradClip, lc.gradClip)
	x = gemma4RMSNormBatch(x, lc.convNormW, lc.normEps)
	for pos := range x {
		row := x[pos]
		for i, v := range row {
			row[i] = applyAct(v, lc.act)
		}
	}
	x = evalClippableLinear(x, &lc.linearEnd)
	return addResidual(h, x)
}

type gemma4AudioLayer struct {
	ff1           gemma4AudioFFN
	normPreAttnW  []float64
	attn          gemma4AudioAttn
	normPostAttnW []float64
	lconv1d       gemma4AudioLightConv1d
	ff2           gemma4AudioFFN
	normOutW      []float64
	gradClip      float64
}

func loadGemma4AudioLayer(store *safetensors.Store, pfx string, cfg Gemma4AudioConfig) (gemma4AudioLayer, error) {
	h := cfg.HiddenSize
	var l gemma4AudioLayer
	l.gradClip = cfg.GradientClipping

	var err error
	if l.ff1, err = loadGemma4AudioFFN(store, pfx+"feed_forward1.", cfg); err != nil {
		return l, err
	}
	if l.normPreAttnW, err = readTensor(store, pfx+"norm_pre_attn.weight", h); err != nil {
		return l, err
	}
	if l.attn, err = loadGemma4AudioAttn(store, pfx+"self_attn.", cfg); err != nil {
		return l, err
	}
	if l.normPostAttnW, err = readTensor(store, pfx+"norm_post_attn.weight", h); err != nil {
		return l, err
	}
	if l.lconv1d, err = loadGemma4AudioLightConv1d(store, pfx+"lconv1d.", cfg); err != nil {
		return l, err
	}
	if l.ff2, err = loadGemma4AudioFFN(store, pfx+"feed_forward2.", cfg); err != nil {
		return l, err
	}
	if l.normOutW, err = readTensor(store, pfx+"norm_out.weight", h); err != nil {
		return l, err
	}
	return l, nil
}

func evalGemma4AudioLayer(h, relPosEmb [][]float64, outputMask []bool, l *gemma4AudioLayer) [][]float64 {
	h = evalGemma4AudioFFN(h, &l.ff1)

	attnIn := clampBatch(h, -l.gradClip, l.gradClip)
	attnIn = gemma4RMSNormBatch(attnIn, l.normPreAttnW, defaultGemma4RMSNormEps)
	attnOut := evalGemma4AudioAttn(attnIn, relPosEmb, outputMask, &l.attn)
	attnOut = clampBatch(attnOut, -l.gradClip, l.gradClip)
	attnOut = gemma4RMSNormBatch(attnOut, l.normPostAttnW, defaultGemma4RMSNormEps)
	h = addResidual(h, attnOut)

	h = evalGemma4AudioLightConv1d(h, &l.lconv1d)
	h = evalGemma4AudioFFN(h, &l.ff2)

	h = clampBatch(h, -l.gradClip, l.gradClip)
	return gemma4RMSNormBatch(h, l.normOutW, defaultGemma4RMSNormEps)
}

// Gemma4AudioStages holds the intermediate and final outputs of one
// Gemma4AudioModel forward pass: after the conv subsampler, after each
// conformer layer, after output_proj, and the downsampled validity mask.
type Gemma4AudioStages struct {
	Sub        [][]float64
	Blocks     [][][]float64
	Tower      [][]float64
	OutputMask []bool
}

// Gemma4AudioModel holds the loaded Gemma 4 conformer audio tower (and
// optional Gemma4MultimodalEmbedder projection) backed by a memory-mapped
// safetensors.Store. Call Close when done.
type Gemma4AudioModel struct {
	cfg        Gemma4AudioConfig
	store      *safetensors.Store
	subsampler gemma4AudioSubsampler
	relPosEmb  [][]float64
	layers     []gemma4AudioLayer
	outProjW   weightMatrix
	outProjB   []float64
	embedProjW weightMatrix
	hasEmbed   bool
}

// LoadGemma4Audio loads a Gemma 4 audio tower (and embed_audio projection when
// present) from a checkpoint directory. Supports standalone ("") prefixes as
// well as "audio_tower." and "model.audio_tower." checkpoint layouts.
func LoadGemma4Audio(dir string) (*Gemma4AudioModel, error) {
	cfgRaw, err := os.ReadFile(filepath.Join(dir, "config.json"))
	if err != nil {
		return nil, fmt.Errorf("read config.json: %w", err)
	}
	cfg, err := ParseGemma4AudioConfig(cfgRaw)
	if err != nil {
		return nil, err
	}
	store, err := safetensors.OpenDir(dir)
	if err != nil {
		return nil, fmt.Errorf("open safetensors: %w", err)
	}
	ok := false
	defer func() {
		if !ok {
			_ = store.Close()
		}
	}()

	var towerPfx string
	switch {
	case store.Has("model.audio_tower.subsample_conv_projection.layer0.conv.weight"):
		towerPfx = "model.audio_tower."
	case store.Has("audio_tower.subsample_conv_projection.layer0.conv.weight"):
		towerPfx = "audio_tower."
	default:
		towerPfx = ""
	}

	m := &Gemma4AudioModel{
		cfg:       cfg,
		store:     store,
		relPosEmb: gemma4AudioRelPosEmb(cfg),
	}
	if m.subsampler, err = loadGemma4AudioSubsampler(store, towerPfx+"subsample_conv_projection.", cfg); err != nil {
		return nil, err
	}
	m.layers = make([]gemma4AudioLayer, cfg.NumHiddenLayers)
	for i := range cfg.NumHiddenLayers {
		lpfx := fmt.Sprintf("%slayers.%d.", towerPfx, i)
		if m.layers[i], err = loadGemma4AudioLayer(store, lpfx, cfg); err != nil {
			return nil, err
		}
	}
	v, err := viewTensor(store, towerPfx+"output_proj.weight", cfg.OutputProjDims, cfg.HiddenSize)
	if err != nil {
		return nil, err
	}
	m.outProjW = contigMatrix(v)
	if m.outProjB, err = readTensor(store, towerPfx+"output_proj.bias", cfg.OutputProjDims); err != nil {
		return nil, err
	}

	var embedName string
	switch {
	case store.Has("model.embed_audio.embedding_projection.weight"):
		embedName = "model.embed_audio.embedding_projection.weight"
	case store.Has("embed_audio.embedding_projection.weight"):
		embedName = "embed_audio.embedding_projection.weight"
	}
	if embedName != "" {
		ev, err := store.View(embedName)
		if err != nil {
			return nil, err
		}
		if len(ev.Shape) != 2 || ev.Shape[1] != cfg.OutputProjDims {
			return nil, fmt.Errorf("tensor %q: shape %v, want [text_hidden, %d]", embedName, ev.Shape, cfg.OutputProjDims)
		}
		if cfg.TextHiddenSize > 0 && ev.Shape[0] != cfg.TextHiddenSize {
			return nil, fmt.Errorf("tensor %q: shape %v, want [%d, %d]", embedName, ev.Shape, cfg.TextHiddenSize, cfg.OutputProjDims)
		}
		m.cfg.TextHiddenSize = ev.Shape[0]
		m.embedProjW = contigMatrix(ev)
		m.hasEmbed = true
	}

	ok = true
	return m, nil
}

// Config returns the resolved Gemma4AudioConfig.
func (m *Gemma4AudioModel) Config() Gemma4AudioConfig {
	return m.cfg
}

// Close releases the underlying safetensors memory mappings.
func (m *Gemma4AudioModel) Close() error {
	if m == nil || m.store == nil {
		return nil
	}
	return m.store.Close()
}

// EncodeStages runs Gemma4AudioModel on log-mel features of shape
// [numFrames][numMelBins] and optional validity mask (len == numFrames; nil
// means all frames are valid), returning every intermediate stage and the
// downsampled output validity mask.
func (m *Gemma4AudioModel) EncodeStages(features [][]float64, mask []bool) (Gemma4AudioStages, error) {
	if len(features) == 0 {
		return Gemma4AudioStages{}, fmt.Errorf("input_features must have at least 1 frame")
	}
	fIn := len(features[0])
	if fIn == 0 {
		return Gemma4AudioStages{}, fmt.Errorf("input_features must have at least 1 mel bin")
	}
	for t, row := range features {
		if len(row) != fIn {
			return Gemma4AudioStages{}, fmt.Errorf("input_features[%d] width = %d, want %d", t, len(row), fIn)
		}
	}
	if mask != nil && len(mask) != len(features) {
		return Gemma4AudioStages{}, fmt.Errorf("attention_mask length = %d, want %d", len(mask), len(features))
	}

	sub, outMask, err := m.subsampler.eval(features, mask)
	if err != nil {
		return Gemma4AudioStages{}, err
	}

	blocks := make([][][]float64, len(m.layers))
	h := sub
	for i := range m.layers {
		h = evalGemma4AudioLayer(h, m.relPosEmb, outMask, &m.layers[i])
		blocks[i] = h
	}
	tower := linearBatch(h, m.outProjW, m.outProjB, m.cfg.OutputProjDims, m.cfg.HiddenSize)
	return Gemma4AudioStages{
		Sub:        sub,
		Blocks:     blocks,
		Tower:      tower,
		OutputMask: outMask,
	}, nil
}

// Encode runs Gemma4AudioModel on log-mel features ([numFrames][numMelBins])
// and optional validity mask, returning the tower output
// ([outFrames][output_proj_dims]) and downsampled validity mask.
func (m *Gemma4AudioModel) Encode(features [][]float64, mask []bool) ([][]float64, []bool, error) {
	st, err := m.EncodeStages(features, mask)
	if err != nil {
		return nil, nil, err
	}
	return st.Tower, st.OutputMask, nil
}

// Embed runs Gemma4MultimodalEmbedder (unweighted Gemma4RMSNorm with
// config.rms_norm_eps followed by embedding_projection) on tower outputs of
// shape [tokens][output_proj_dims], returning [tokens][text_hidden_size].
func (m *Gemma4AudioModel) Embed(towerStates [][]float64) ([][]float64, error) {
	if !m.hasEmbed {
		return nil, fmt.Errorf("gemma4_audio model has no embed_audio projection weights")
	}
	c := m.cfg
	for i, row := range towerStates {
		if len(row) != c.OutputProjDims {
			return nil, fmt.Errorf("towerStates[%d] width = %d, want %d", i, len(row), c.OutputProjDims)
		}
	}
	normed := gemma4RMSNormBatch(towerStates, nil, c.RMSNormEps)
	return linearBatch(normed, m.embedProjW, nil, c.TextHiddenSize, c.OutputProjDims), nil
}

// EncodeAndEmbed runs Encode followed by Embed, returning tower outputs,
// projected multimodal embeddings, and the downsampled validity mask.
func (m *Gemma4AudioModel) EncodeAndEmbed(features [][]float64, mask []bool) (tower, embedded [][]float64, outMask []bool, err error) {
	tower, outMask, err = m.Encode(features, mask)
	if err != nil {
		return nil, nil, nil, err
	}
	embedded, err = m.Embed(tower)
	if err != nil {
		return nil, nil, nil, err
	}
	return tower, embedded, outMask, nil
}
