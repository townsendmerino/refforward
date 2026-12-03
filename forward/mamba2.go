// Mamba-2 selective state space mixer and GraniteMoeHybrid decoder layer loader
// (GraniteMoeHybridMambaLayer, GraniteMoeHybridRMSNormGated, and
// GraniteMoeHybridDecoderLayer in HF modeling_granitemoehybrid.py).
//
// The Mamba-2 scan runs as a plain sequential float64 recurrence over the full
// sequence (mathematically equivalent to HF's mamba2_chunk_scan for any chunk
// size), reusing causalDepthwiseConv1d from forward/lfm2.go and softplus from
// forward/attn_ops.go.

package forward

import (
	"github.com/townsendmerino/refforward/config"
	"github.com/townsendmerino/refforward/internal/fmath"
	"github.com/townsendmerino/refforward/safetensors"
)

// mamba2Layer holds one Mamba-2 selective state space mixer's weights and
// resolved configuration. Optional biases are nil when disabled in config.json.
type mamba2Layer struct {
	inProjWeight  weightMatrix // [2*dInner + 2*nGroups*dState + nHeads, hidden]
	inProjBias    []float64    // optional [projDim]
	convWeight    []float64    // [convDim, 1, convKernel] flattened as [c*convKernel + k]
	convBias      []float64    // optional [convDim]
	aLog          []float64    // [nHeads]
	dSkip         []float64    // [nHeads]
	dtBias        []float64    // [nHeads]
	normWeight    []float64    // [dInner]
	outProjWeight weightMatrix // [hidden, dInner]
	outProjBias   []float64    // optional [hidden]
	cfg           config.Mamba2Config
}

// loadGraniteMoeHybridLayer loads one GraniteMoeHybridDecoderLayer: pre-RMSNorms,
// either GraniteMoeHybridMambaLayer (mamba.*) or GraniteMoeHybridAttention
// (self_attn.*), and either block_sparse_moe + shared_mlp (MoE) or shared_mlp
// alone (dense, num_local_experts == 0).
func loadGraniteMoeHybridLayer(cfg config.Llama, lc config.LayerConfig, store *safetensors.Store, pfx string, l *llamaLayer) error {
	hSize := cfg.HiddenSize
	var err error

	if l.attnPreNorm, err = readTensor(store, pfx+"input_layernorm.weight", hSize); err != nil {
		return err
	}
	if l.mlpPreNorm, err = readTensor(store, pfx+"post_attention_layernorm.weight", hSize); err != nil {
		return err
	}

	if lc.IsMamba2 {
		if l.mamba2, err = loadMamba2Layer(cfg, store, pfx+"mamba."); err != nil {
			return err
		}
	} else {
		if err = loadStandardAttention(cfg, store, pfx, l); err != nil {
			return err
		}
	}

	if lc.IsMoE {
		if l.moe, err = loadDecoderMoELayer(cfg, store, pfx); err != nil {
			return err
		}
		return nil
	}

	// Dense GraniteMoeHybrid (num_local_experts == 0): shared_mlp only.
	sharedInter := l.intermediateSize
	if err = loadFusedGateUpWidth(store, pfx+"shared_mlp.input_linear.weight", sharedInter, hSize, &l.gateWeight, &l.upWeight); err != nil {
		return err
	}
	outView, err := viewTensor(store, pfx+"shared_mlp.output_linear.weight", hSize, sharedInter)
	if err != nil {
		return err
	}
	l.downWeight = contigMatrix(outView)
	return nil
}

// loadMamba2Layer reads one Mamba-2 mixer's projection, depthwise conv1d,
// state-space parameter, gated RMSNorm, and output projection tensors.
func loadMamba2Layer(cfg config.Llama, store *safetensors.Store, pfx string) (*mamba2Layer, error) {
	mcfg := cfg.Mamba2
	hSize := cfg.HiddenSize
	dInner := mcfg.NumHeads * mcfg.HeadDim
	convDim := dInner + 2*mcfg.NumGroups*mcfg.StateSize
	projDim := dInner + convDim + mcfg.NumHeads

	inView, err := viewTensor(store, pfx+"in_proj.weight", projDim, hSize)
	if err != nil {
		return nil, err
	}
	convW, err := readTensor(store, pfx+"conv1d.weight", convDim, 1, mcfg.ConvKernelSize)
	if err != nil {
		return nil, err
	}
	aLog, err := readTensor(store, pfx+"A_log", mcfg.NumHeads)
	if err != nil {
		return nil, err
	}
	dSkip, err := readTensor(store, pfx+"D", mcfg.NumHeads)
	if err != nil {
		return nil, err
	}
	dtBias, err := readTensor(store, pfx+"dt_bias", mcfg.NumHeads)
	if err != nil {
		return nil, err
	}
	normW, err := readTensor(store, pfx+"norm.weight", dInner)
	if err != nil {
		return nil, err
	}
	outView, err := viewTensor(store, pfx+"out_proj.weight", hSize, dInner)
	if err != nil {
		return nil, err
	}

	ml := &mamba2Layer{
		inProjWeight:  contigMatrix(inView),
		convWeight:    convW,
		aLog:          aLog,
		dSkip:         dSkip,
		dtBias:        dtBias,
		normWeight:    normW,
		outProjWeight: contigMatrix(outView),
		cfg:           mcfg,
	}
	if mcfg.ConvBias {
		if ml.convBias, err = readTensor(store, pfx+"conv1d.bias", convDim); err != nil {
			return nil, err
		}
	}
	if mcfg.ProjBias {
		if ml.inProjBias, err = readTensor(store, pfx+"in_proj.bias", projDim); err != nil {
			return nil, err
		}
		if ml.outProjBias, err = readTensor(store, pfx+"out_proj.bias", hSize); err != nil {
			return nil, err
		}
	}
	return ml, nil
}

// loadFusedGateUpWidth splits a [2*inter, hSize] fused [gate || up] tensor into
// zero-copy row-range views for gate and up.
func loadFusedGateUpWidth(store *safetensors.Store, name string, inter, hSize int, gateDst, upDst *weightMatrix) error {
	gateUp, err := viewTensor(store, name, 2*inter, hSize)
	if err != nil {
		return err
	}
	gateView, err := gateUp.SliceRows(0, inter)
	if err != nil {
		return err
	}
	upView, err := gateUp.SliceRows(inter, 2*inter)
	if err != nil {
		return err
	}
	*gateDst = contigMatrix(gateView)
	*upDst = contigMatrix(upView)
	return nil
}

// evalMamba2 runs one Mamba-2 selective state space mixer over h ([seqLen][hidden]):
//
//  1. proj = in_proj(h) -> split into gate (z), xBC, and dtRaw
//  2. xBC  = silu(causalDepthwiseConv1d(xBC, conv1d.weight, conv1d.bias))
//  3. y    = mamba2SequentialScan(x, B, C, dtRaw, A_log, D, dt_bias, dt_limit)
//  4. out  = out_proj(mamba2GatedRMSNorm(y, gate, norm.weight, eps))
func evalMamba2(ml *mamba2Layer, h [][]float64, hiddenSize int) [][]float64 {
	mcfg := ml.cfg
	dInner := mcfg.NumHeads * mcfg.HeadDim
	convDim := dInner + 2*mcfg.NumGroups*mcfg.StateSize
	projDim := dInner + convDim + mcfg.NumHeads

	proj := linearBatch(h, ml.inProjWeight, ml.inProjBias, projDim, hiddenSize)
	gate, xbc, dtRaw := splitMamba2Proj(proj, dInner, convDim, mcfg.NumHeads)

	convOut := causalDepthwiseConv1d(xbc, ml.convWeight, ml.convBias, convDim, mcfg.ConvKernelSize)
	applySiLUInPlace(convOut)

	scanOut := mamba2SequentialScan(convOut, dtRaw, ml.aLog, ml.dSkip, ml.dtBias, mcfg)
	normed := mamba2GatedRMSNorm(scanOut, gate, ml.normWeight, mcfg.RMSNormEps, mcfg.NormBeforeGate, mcfg.NormGroups)
	return linearBatch(normed, ml.outProjWeight, ml.outProjBias, hiddenSize, dInner)
}

// splitMamba2Proj splits in_proj's [seqLen][dInner + convDim + nHeads] output
// into gate (z), convolution input (xBC), and pre-bias time-step logits (dtRaw).
func splitMamba2Proj(proj [][]float64, dInner, convDim, nHeads int) (gate, xbc, dtRaw [][]float64) {
	seqLen := len(proj)
	gate = make([][]float64, seqLen)
	xbc = make([][]float64, seqLen)
	dtRaw = make([][]float64, seqLen)
	dtOff := dInner + convDim
	for pos, row := range proj {
		gate[pos] = row[:dInner]
		xbc[pos] = row[dInner:dtOff]
		dtRaw[pos] = row[dtOff : dtOff+nHeads]
	}
	return gate, xbc, dtRaw
}

// applySiLUInPlace replaces every element v of xs with silu(v).
func applySiLUInPlace(xs [][]float64) {
	for _, row := range xs {
		for i, v := range row {
			row[i] = silu(v)
		}
	}
}

// mamba2SequentialScan evaluates the Mamba-2 selective state space recurrence
// step by step over the sequence in float64:
//
//	A_h     = -exp(A_log[h])
//	dt_{t,h}= clamp(softplus(dtRaw[t][h] + dt_bias[h]), dt_min, dt_max)
//	dA_{t,h}= exp(A_h * dt_{t,h})
//	S_{h,p,n} <- dA_{t,h} * S_{h,p,n} + dt_{t,h} * x_{t,h,p} * B_{t,g,n}
//	y_{t,h,p}  = sum_n(S_{h,p,n} * C_{t,g,n}) + D_h * x_{t,h,p}
//
// where group g = h / (nHeads / nGroups) matches HF's repeat_interleave.
// Every product feeding + or += is wrapped in float64(...) to forbid FMA fusion.
func mamba2SequentialScan(convOut, dtRaw [][]float64, aLog, dSkip, dtBias []float64, mcfg config.Mamba2Config) [][]float64 {
	seqLen := len(convOut)
	nHeads := mcfg.NumHeads
	headDim := mcfg.HeadDim
	dState := mcfg.StateSize
	nGroups := mcfg.NumGroups
	dInner := nHeads * headDim
	bcDim := nGroups * dState
	headsPerGroup := nHeads / nGroups
	dtMin, dtMax := mcfg.TimeStepLimit[0], mcfg.TimeStepLimit[1]

	aNeg := make([]float64, nHeads)
	for hd := range nHeads {
		aNeg[hd] = -fmath.Exp(aLog[hd])
	}

	state := make([]float64, nHeads*headDim*dState)
	out := make([][]float64, seqLen)

	for pos := range seqLen {
		row := convOut[pos]
		xRow := row[:dInner]
		bRow := row[dInner : dInner+bcDim]
		cRow := row[dInner+bcDim : dInner+2*bcDim]
		dtRow := dtRaw[pos]

		yRow := make([]float64, dInner)
		for hd := range nHeads {
			dt := softplus(dtRow[hd] + dtBias[hd])
			if dt < dtMin {
				dt = dtMin
			}
			if dt > dtMax {
				dt = dtMax
			}
			dA := fmath.Exp(aNeg[hd] * dt)
			grp := hd / headsPerGroup
			bGrp := bRow[grp*dState : (grp+1)*dState]
			cGrp := cRow[grp*dState : (grp+1)*dState]
			dVal := dSkip[hd]
			xOff := hd * headDim
			sHeadOff := hd * headDim * dState

			for p := range headDim {
				xVal := xRow[xOff+p]
				dtX := float64(dt * xVal)
				sOff := sHeadOff + p*dState
				var yVal float64
				for n := range dState {
					s := float64(state[sOff+n]*dA) + float64(dtX*bGrp[n])
					state[sOff+n] = s
					yVal += float64(s * cGrp[n])
				}
				yRow[xOff+p] = yVal + float64(dVal*xVal)
			}
		}
		out[pos] = yRow
	}
	return out
}

// mamba2GatedRMSNorm applies Mamba-2's gated RMSNorm across normGroups equal
// channel groups (1 = whole-vector GraniteMoeHybridRMSNormGated):
//   - normBeforeGate == false: rmsNorm(y * silu(gate), weight, eps) per group
//   - normBeforeGate == true:  rmsNorm(y, weight, eps) * silu(gate) per group
func mamba2GatedRMSNorm(scanOut, gate [][]float64, weight []float64, eps float64, normBeforeGate bool, normGroups int) [][]float64 {
	if normGroups <= 0 {
		normGroups = 1
	}
	seqLen := len(scanOut)
	dInner := len(weight)
	groupSize := dInner / normGroups
	out := make([][]float64, seqLen)

	for pos := range seqLen {
		yRow := scanOut[pos]
		gRow := gate[pos]
		res := make([]float64, dInner)
		for g := range normGroups {
			lo := g * groupSize
			hi := lo + groupSize
			if normBeforeGate {
				normed := rmsNorm(yRow[lo:hi], weight[lo:hi], eps)
				for i := range groupSize {
					res[lo+i] = normed[i] * silu(gRow[lo+i])
				}
			} else {
				gated := make([]float64, groupSize)
				for i := range groupSize {
					gated[i] = yRow[lo+i] * silu(gRow[lo+i])
				}
				copy(res[lo:hi], rmsNorm(gated, weight[lo:hi], eps))
			}
		}
		out[pos] = res
	}
	return out
}
