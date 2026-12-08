// qwen4_moe (Qwen4-Exp text decoder) forward pass: hyper-connection residual
// streams, per-layer n-gram embeddings (PLE), and the layer loop. The indexed
// attention is in qwen4_indexer.go, the n-gram hash in qwen4_ngram.go, and the
// checkpoint loader in qwen4_load.go.
//
// The residual state of a token is hcCount streams of hidden_size each, stored
// as one [hcCount*hidden_size] vector, stream s at [s*hidden : (s+1)*hidden].
// A sublayer never reads the streams directly:
//
//	x      = embed(ids) repeated hcCount times
//	for each layer:
//	    x += ple(x, ids)                      (layers in ple_layer_ids only)
//	    u, w = attn_hyper_connection(x)       u: [hidden], w: [hcCount]
//	    x[s] += w[s] * op(u)                  op: Gated DeltaNet or indexed attention
//	    u, w = mlp_hyper_connection(x)
//	    x[s] += w[s] * moe(u)
//	logits = lm_head(hyper_connection_mixer(x))
//
// There is no per-layer pre-norm and no final norm; each hyper-connection
// normalizes the streams itself (Qwen4MoeTextGatedResidual).

package forward

import (
	"fmt"
	"math"
	"time"

	"github.com/townsendmerino/refforward/config"
	"github.com/townsendmerino/refforward/safetensors"
)

// qwen4HyperConnection is one Qwen4MoeTextGatedResidual: the gate that mixes the
// streams into a sublayer input, and (except on the final mixer) the weights the
// sublayer's output is written back with.
type qwen4HyperConnection struct {
	norm      []float64    // hc_norm weight [hcCount*hidden], add-one, one RMS per stream
	down      weightMatrix // input_mix_weight_down [lowRank, hcCount*hidden]
	up        weightMatrix // input_mix_weight_up [hcCount*hidden, lowRank]
	inject    weightMatrix // block_inject_weight [hcCount, hcCount*hidden]
	hasInject bool         // false on the model's final hyper_connection_mixer
}

// qwen4PLE is one Qwen4MoeTextPLELayer.
type qwen4PLE struct {
	hash       qwen4NGramHash
	table      safetensors.View // ngram_embedding.weight [rows, headDim]
	tableRows  int
	headDim    int          // embedding width per hash head
	embedDim   int          // ngramHeads * headDim
	keyProj    weightMatrix // [hcCount*hidden, embedDim]
	valueProj  weightMatrix // [hidden, embedDim]
	normKey    []float64    // [hcCount*hidden]
	normQuery  []float64    // [hcCount*hidden]
	normConv   []float64    // [hcCount*hidden]
	convWeight []float64    // [hcCount*hidden * kernel] depthwise
	kernel     int
	dilation   int
}

// qwen4Layer holds the parts of a qwen4_moe layer that llamaLayer has no slot
// for. The layer's Gated DeltaNet, attention projections and MoE sit in
// llamaLayer.deltaNet, the q/k/v/o fields and llamaLayer.moe.
type qwen4Layer struct {
	ple     *qwen4PLE // nil unless the layer is in ple_layer_ids
	attnHC  qwen4HyperConnection
	mlpHC   qwen4HyperConnection
	indexer *qwen4Indexer // non-nil on indexed_attention layers
}

// groupRMSNormAddOne is Qwen4MoeTextRMSNorm with a group_size: x is split into
// consecutive groups of groupSize, each divided by its own root mean square, and
// the result is scaled by (1 + w), w spanning all of x.
func groupRMSNormAddOne(x, w []float64, groupSize int, eps float64) []float64 {
	y := make([]float64, 0, len(x))
	for lo := 0; lo < len(x); lo += groupSize {
		y = append(y, rmsNormAddOne(x[lo:lo+groupSize], w[lo:lo+groupSize], eps)...)
	}
	return y
}

// eval runs the hyper-connection on one token's streams x ([hcCount*hidden]).
//
//	n      = groupnorm(x)                               one RMS per stream
//	g      = sigmoid(up(silu(down(n) / hcCount)))       [hcCount*hidden]
//	mixed  = mean over streams s of g[s] * n[s]         [hidden]
//	inject = 2 * sigmoid(block_inject(n) / hcCount)     [hcCount]
//
// inject is nil on the final mixer. The sublayer's output o then updates the
// streams as x[s] += inject[s] * o: the un-normalized x is the residual.
func (hc *qwen4HyperConnection) eval(x []float64, hcCount, hidden, lowRank int, eps float64) (mixed, inject []float64) {
	width := hcCount * hidden
	n := groupRMSNormAddOne(x, hc.norm, hidden, eps)
	low := linear(n, hc.down, nil, lowRank, width)
	for i, v := range low {
		low[i] = silu(v / float64(hcCount))
	}
	gate := linear(low, hc.up, nil, width, lowRank)
	mixed = make([]float64, hidden)
	for d := range hidden {
		var sum float64
		for s := range hcCount {
			i := s*hidden + d
			sum += float64(sigmoid(gate[i]) * n[i])
		}
		mixed[d] = sum / float64(hcCount)
	}
	if !hc.hasInject {
		return mixed, nil
	}
	inject = linear(n, hc.inject, nil, hcCount, width)
	for s, v := range inject {
		inject[s] = 2.0 * sigmoid(v/float64(hcCount))
	}
	return mixed, inject
}

// evalBatch runs eval on every position.
func (hc *qwen4HyperConnection) evalBatch(x [][]float64, hcCount, hidden, lowRank int, eps float64) (mixed, inject [][]float64) {
	mixed = make([][]float64, len(x))
	inject = make([][]float64, len(x))
	for pos := range x {
		mixed[pos], inject[pos] = hc.eval(x[pos], hcCount, hidden, lowRank, eps)
	}
	return mixed, inject
}

// injectStreams adds a sublayer's output o ([seqLen][hidden]) into every stream
// of x in place, stream s scaled by w[pos][s].
func injectStreams(x, o, w [][]float64, hcCount, hidden int) {
	for pos := range x {
		for s := range hcCount {
			ws := w[pos][s]
			stream := x[pos][s*hidden : (s+1)*hidden]
			for d := range hidden {
				stream[d] += float64(o[pos][d] * ws)
			}
		}
	}
}

// causalDilatedDepthwiseConv1d is causal_conv1d_fn with a dilation: a depthwise
// convolution left-padded by (kernel-1)*dilation zeros and cut to the input
// length, so tap j of output position pos reads input position
// pos - (kernel-1-j)*dilation (zero before the sequence start). weight is
// [channels*kernel], tap kernel-1 on the current token.
func causalDilatedDepthwiseConv1d(u [][]float64, weight []float64, channels, kernel, dilation int) [][]float64 {
	out := make([][]float64, len(u))
	for pos := range u {
		row := make([]float64, channels)
		for c := range channels {
			var sum float64
			for j := range kernel {
				src := pos - (kernel-1-j)*dilation
				if src < 0 {
					continue
				}
				sum += float64(u[src][c] * weight[c*kernel+j])
			}
			row[c] = sum
		}
		out[pos] = row
	}
	return out
}

// embed looks up and concatenates the hash heads' embedding rows for every
// position ([seqLen][embedDim]).
func (p *qwen4PLE) embed(inputIDs []int) ([][]float64, error) {
	ids := p.hash.ids(inputIDs)
	out := make([][]float64, len(ids))
	for pos, row := range ids {
		emb := make([]float64, p.embedDim)
		for h, id := range row {
			if id < 0 || id >= int64(p.tableRows) {
				return nil, fmt.Errorf("n-gram id %d (head %d, pos %d) out of range [0, %d)", id, h, pos, p.tableRows)
			}
			if err := p.table.DecodeFloat64(emb[h*p.headDim:(h+1)*p.headDim], int(id)*p.headDim); err != nil {
				return nil, fmt.Errorf("decode n-gram embedding row %d: %w", id, err)
			}
		}
		out[pos] = emb
	}
	return out, nil
}

// eval returns what a PLE layer adds to the streams x ([seqLen][hcCount*hidden]).
//
//	e      = n-gram embedding of the ids                      [embedDim]
//	key    = groupnorm(key_proj(e))                           one key per stream
//	value  = value_proj(e)                                    [hidden], shared
//	a[s]   = key[s] . groupnorm(x)[s] / sqrt(hidden)
//	g[s]   = sigmoid(sign(a[s]) * sqrt(max(|a[s]|, 1e-6)))
//	v[s]   = g[s] * value
//	out    = v + silu(conv(groupnorm(v)))                     dilated causal depthwise conv
func (p *qwen4PLE) eval(x [][]float64, inputIDs []int, hcCount, hidden int, eps float64) ([][]float64, error) {
	width := hcCount * hidden
	emb, err := p.embed(inputIDs)
	if err != nil {
		return nil, err
	}
	keys := linearBatch(emb, p.keyProj, nil, width, p.embedDim)
	values := linearBatch(emb, p.valueProj, nil, hidden, p.embedDim)

	gated := make([][]float64, len(x))
	gatedNormed := make([][]float64, len(x))
	for pos := range x {
		key := groupRMSNormAddOne(keys[pos], p.normKey, hidden, eps)
		query := groupRMSNormAddOne(x[pos], p.normQuery, hidden, eps)
		row := make([]float64, width)
		for s := range hcCount {
			lo := s * hidden
			a := dot(key[lo:lo+hidden], query[lo:lo+hidden]) / math.Sqrt(float64(hidden))
			// gate.abs().clamp_min(1e-6).sqrt() * gate.sign(), and sign(0) is 0.
			root := math.Sqrt(max(math.Abs(a), 1e-6))
			switch {
			case a < 0:
				root = -root
			case a == 0:
				root = 0
			}
			g := sigmoid(root)
			for d := range hidden {
				row[lo+d] = g * values[pos][d]
			}
		}
		gated[pos] = row
		gatedNormed[pos] = groupRMSNormAddOne(row, p.normConv, hidden, eps)
	}

	conv := causalDilatedDepthwiseConv1d(gatedNormed, p.convWeight, width, p.kernel, p.dilation)
	for pos := range gated {
		for i := range width {
			gated[pos][i] += silu(conv[pos][i])
		}
	}
	return gated, nil
}

// evalQwen4DeltaNet is Qwen4MoeTextGatedDeltaNet: Qwen3.5's Gated DeltaNet with
// the output gate's activation taken from output_gate_type. The gated norm is
// weight * (o / rms(o)) * act(z) per value head.
func evalQwen4DeltaNet(dn *gatedDeltaNetLayer, h [][]float64, hiddenSize int, gateSigmoid bool) [][]float64 {
	if !gateSigmoid {
		return evalGatedDeltaNet(dn, h, hiddenSize, config.ActSiLU)
	}
	mixedQKV, z, b, a := projectDeltaNetInputs(dn, h, hiddenSize)
	convDim := 2*dn.numKHeads*dn.headKDim + dn.numVHeads*dn.headVDim
	convOut := causalDepthwiseConv1d(mixedQKV, dn.convWeight, nil, convDim, dn.convKernel)
	applyActInPlace(convOut, config.ActSiLU)
	core := evalGatedDeltaRule(convOut, b, a, dn.dtBias, dn.aLog, dn.numKHeads, dn.numVHeads, dn.headKDim, dn.headVDim, false)
	for pos := range core {
		for vh := range dn.numVHeads {
			lo := vh * dn.headVDim
			normed := rmsNorm(core[pos][lo:lo+dn.headVDim], dn.normWeight, dn.normEps)
			for d := range dn.headVDim {
				core[pos][lo+d] = normed[d] * sigmoid(z[pos][lo+d])
			}
		}
	}
	return linearBatch(core, dn.outProj, nil, hiddenSize, dn.numVHeads*dn.headVDim)
}

// forwardQwen4 runs the qwen4_moe layer stack over token embeddings x
// ([seqLen][hidden]) and returns the final mixer's output ([seqLen][hidden]),
// which the LM head reads directly.
//
// Only a text prompt is implemented: the token ids must be given (the n-gram
// embeddings hash them), the three position streams must agree, and embedding
// patches are refused.
func (m *Model) forwardQwen4(x [][]float64, inputIDs []int, positions [][3]int, bidirSpans [][2]int, patches []EmbedPatch, step, totalSteps int, start time.Time, onProgress ProgressFunc) ([][]float64, error) {
	q4 := m.cfg.Qwen4
	hcCount, hidden := q4.HCCount, m.cfg.HiddenSize
	eps := m.cfg.RMSNormEps
	seqLen := len(x)

	if len(patches) > 0 || len(bidirSpans) > 0 {
		return nil, fmt.Errorf("embedding patches are not implemented for qwen4_moe")
	}
	for i, p := range positions {
		if p[0] != p[1] || p[0] != p[2] {
			return nil, fmt.Errorf("position %d has differing M-RoPE streams %v; only text positions are implemented for qwen4_moe", i, p)
		}
	}
	for l := range m.layers {
		if m.layers[l].qwen4.ple != nil && len(inputIDs) != seqLen {
			return nil, fmt.Errorf("qwen4_moe layer %d hashes the token ids for its n-gram embedding: got %d ids for %d positions", l, len(inputIDs), seqLen)
		}
	}

	// hidden_states.repeat(1, 1, hc_count): every stream starts as the embedding.
	h := make([][]float64, seqLen)
	for pos := range x {
		row := make([]float64, 0, hcCount*hidden)
		for range hcCount {
			row = append(row, x[pos]...)
		}
		h[pos] = row
	}

	for l := range m.layers {
		layer := &m.layers[l]
		q := layer.qwen4
		if q.ple != nil {
			add, err := q.ple.eval(h, inputIDs, hcCount, hidden, eps)
			if err != nil {
				return nil, fmt.Errorf("layer %d PLE: %w", l, err)
			}
			for pos := range h {
				for i := range h[pos] {
					h[pos][i] += add[pos][i]
				}
			}
		}

		mixed, inject := q.attnHC.evalBatch(h, hcCount, hidden, q4.HCLowRank, eps)
		var opOut [][]float64
		if layer.deltaNet != nil {
			opOut = evalQwen4DeltaNet(layer.deltaNet, mixed, hidden, q4.LinearGateSigmoid)
		} else {
			opOut = m.qwen4Attention(layer, mixed, positions)
		}
		injectStreams(h, opOut, inject, hcCount, hidden)

		mixed, inject = q.mlpHC.evalBatch(h, hcCount, hidden, q4.HCLowRank, eps)
		injectStreams(h, m.moeMLP(layer.moe, mixed), inject, hcCount, hidden)

		if onProgress != nil {
			onProgress(Progress{
				Kind: ProgressLayer, Step: step, TotalSteps: totalSteps,
				Layer: l + 1, TotalLayers: len(m.layers),
				SeqLen: seqLen, Elapsed: time.Since(start),
			})
		}
	}

	out, _ := m.qwen4Mixer.evalBatch(h, hcCount, hidden, q4.HCLowRank, eps)
	return out, nil
}
