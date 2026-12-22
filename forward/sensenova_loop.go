package forward

import (
	"fmt"
	"math"

	"github.com/townsendmerino/refforward/config"
	"github.com/townsendmerino/refforward/internal/fmath"
	"github.com/townsendmerino/refforward/safetensors"
)

type mhcRouter struct {
	streams       int
	iterations    int
	fixedIdentity bool
	preScale      float64
	weight        []float64 // [outSize, streams*hidden]
	bias          []float64 // [outSize]
}

func loadMHCRouter(cfg config.Llama, store *safetensors.Store, pfx string) (*mhcRouter, error) {
	m := cfg.MHC
	outSize := 2 * m.Streams
	if !m.FixedIdentity {
		outSize += m.Streams * m.Streams
	}
	inSize := m.Streams * cfg.HiddenSize
	w, err := readTensor(store, pfx+"weight", outSize, inSize)
	if err != nil {
		return nil, err
	}
	b, err := readTensor(store, pfx+"bias", outSize)
	if err != nil {
		return nil, err
	}
	return &mhcRouter{
		streams:       m.Streams,
		iterations:    m.Iterations,
		fixedIdentity: m.FixedIdentity,
		preScale:      m.PreScale,
		weight:        w,
		bias:          b,
	}, nil
}

func sinkhornLogSpace(logits []float64, s, iters int) []float64 {
	buf := make([]float64, s*s)
	copy(buf, logits)
	for range iters {
		// Row log-softmax
		for r := range s {
			mx := math.Inf(-1)
			for c := range s {
				if v := buf[r*s+c]; v > mx {
					mx = v
				}
			}
			var sum float64
			for c := range s {
				sum += fmath.Exp(buf[r*s+c] - mx)
			}
			lse := mx + fmath.Log(sum)
			for c := range s {
				buf[r*s+c] -= lse
			}
		}
		// Column log-softmax
		for c := range s {
			mx := math.Inf(-1)
			for r := range s {
				if v := buf[r*s+c]; v > mx {
					mx = v
				}
			}
			var sum float64
			for r := range s {
				sum += fmath.Exp(buf[r*s+c] - mx)
			}
			lse := mx + fmath.Log(sum)
			for r := range s {
				buf[r*s+c] -= lse
			}
		}
	}
	for i := range buf {
		buf[i] = fmath.Exp(buf[i])
	}
	return buf
}

// mhcRoute computes branch input [hidden], post weights [streams], and mix matrix [streams*streams]
// for one token's residual streams [streams][hidden].
func mhcRoute(res [][]float64, r *mhcRouter) (branch []float64, post []float64, mix []float64) {
	s := r.streams
	d := len(res[0])
	inSize := s * d

	// Flatten residual and apply weightless RMSNorm (eps = 1e-6).
	var sq float64
	for si := range s {
		for j := range d {
			v := res[si][j]
			sq += float64(v * v)
		}
	}
	invRMS := 1.0 / math.Sqrt(sq/float64(inSize)+1e-6)

	outSize := len(r.bias)
	logits := make([]float64, outSize)
	for o := range outSize {
		sum := r.bias[o]
		wRow := r.weight[o*inSize : (o+1)*inSize]
		for si := range s {
			off := si * d
			for j := range d {
				sum += float64(wRow[off+j] * float64(res[si][j]*invRMS))
			}
		}
		logits[o] = sum
	}

	pre := make([]float64, s)
	post = make([]float64, s)
	for si := range s {
		pre[si] = 1.0 / (1.0 + fmath.Exp(-logits[si]))
		post[si] = 2.0 / (1.0 + fmath.Exp(-logits[s+si]))
	}
	if r.fixedIdentity {
		mix = make([]float64, s*s)
		for si := range s {
			mix[si*s+si] = 1.0
		}
	} else {
		mix = sinkhornLogSpace(logits[2*s:], s, r.iterations)
	}

	branch = make([]float64, d)
	for si := range s {
		p := pre[si] * r.preScale
		for j := range d {
			branch[j] += float64(p * res[si][j])
		}
	}
	return branch, post, mix
}

// mhcMerge updates res [streams][hidden] in-place: res' = mix @ res + post[:,None] * branch[None,:].
func mhcMerge(res [][]float64, branch, post, mix []float64) {
	s := len(res)
	d := len(branch)
	next := make([][]float64, s)
	for si := range s {
		row := make([]float64, d)
		for ti := range s {
			m := mix[si*s+ti]
			for j := range d {
				row[j] += float64(m * res[ti][j])
			}
		}
		ps := post[si]
		for j := range d {
			row[j] += float64(ps * branch[j])
		}
		next[si] = row
	}
	copy(res, next)
}

func (m *Model) evalMHCLayer(
	layer *llamaLayer,
	res [][][]float64, // [seqLen][streams][hidden]
	positions [][3]int,
	bidirSpans [][2]int,
) error {
	if layer.mhcAttn == nil || layer.mhcFFN == nil {
		return fmt.Errorf("sensenova_loop: missing mHC routers on layer")
	}
	seqLen := len(res)
	posts := make([][]float64, seqLen)
	mixes := make([][]float64, seqLen)
	branchIn := make([][]float64, seqLen)
	for pos := range seqLen {
		branchIn[pos], posts[pos], mixes[pos] = mhcRoute(res[pos], layer.mhcAttn)
	}
	h := m.normIf(branchIn, layer.attnPreNorm, layer.attnPreNormBias)
	var attnOut [][]float64
	if layer.deltaNet != nil {
		attnOut = evalGatedDeltaNet(layer.deltaNet, h, m.cfg.HiddenSize, m.cfg.HiddenAct)
	} else {
		attnOut, _, _ = m.attention(layer, h, positions, bidirSpans, nil, nil)
	}
	for pos := range seqLen {
		mhcMerge(res[pos], attnOut[pos], posts[pos], mixes[pos])
	}

	for pos := range seqLen {
		branchIn[pos], posts[pos], mixes[pos] = mhcRoute(res[pos], layer.mhcFFN)
	}
	mlpOut := m.mlp(layer, m.normIf(branchIn, layer.mlpPreNorm, layer.mlpPreNormBias))
	for pos := range seqLen {
		mhcMerge(res[pos], mlpOut[pos], posts[pos], mixes[pos])
	}
	return nil
}
