package forward

import (
	"fmt"
	"math"
	"math/rand/v2"
	"strings"
	"testing"
)

// olmicroSynth describes a small random olmicro checkpoint. The fields are the
// resolved geometry, so the reference below never consults the config parser;
// extraCfg is the JSON that should make Parse resolve to the same thing.
type olmicroSynth struct {
	name       string
	seed       uint64
	vocab      int
	hidden     int
	inter      int
	layerTypes []string // "L" linear_attention, "F" full_attention
	heads, kv  int
	headDim    int
	nK, nV     int // linear key / value head counts
	kDim, vDim int // linear key / value head widths
	convK      int
	allowNeg   bool
	gate       bool // use_attention_gate
	bias       bool // attention_bias
	tie        bool // tie_word_embeddings
	embedScale float64
	rmsEps     float64
	embedEps   float64
	extraCfg   string
	ids        []int
}

type olmicroWeights map[string][]float32

// build draws every tensor of the checkpoint and returns them by name with the
// list the writer needs.
func (s olmicroSynth) build() (olmicroWeights, []c6SynthTensor) {
	rng := rand.New(rand.NewPCG(s.seed, s.seed+1))
	w := olmicroWeights{}
	var ts []c6SynthTensor
	add := func(name string, mean, std float64, shape ...int) {
		n := 1
		for _, d := range shape {
			n *= d
		}
		w[name] = randF32(rng, n, mean, std)
		ts = append(ts, c6SynthTensor{name, shape, w[name]})
	}
	qDim, kvDim := s.heads*s.headDim, s.kv*s.headDim
	keyDim, valueDim := s.nK*s.kDim, s.nV*s.vDim

	add("model.embed_tokens.weight", 0, 0.5, s.vocab, s.hidden)
	add("model.embed_norm.weight", 1, 0.2, s.hidden)
	add("model.norm.weight", 1, 0.2, s.hidden)
	if !s.tie {
		add("lm_head.weight", 0, 0.4, s.vocab, s.hidden)
	}
	for i, lt := range s.layerTypes {
		p := fmt.Sprintf("model.layers.%d.", i)
		for _, n := range []string{"input_layernorm", "post_attention_layernorm", "ffn_layernorm", "post_feedforward_layernorm"} {
			add(p+n+".weight", 1, 0.2, s.hidden)
		}
		add(p+"mlp.gate_proj.weight", 0, 0.3, s.inter, s.hidden)
		add(p+"mlp.up_proj.weight", 0, 0.3, s.inter, s.hidden)
		add(p+"mlp.down_proj.weight", 0, 0.3, s.hidden, s.inter)
		if lt == "L" {
			p += "linear_attn."
			add(p+"q_proj.weight", 0, 0.3, keyDim, s.hidden)
			add(p+"k_proj.weight", 0, 0.3, keyDim, s.hidden)
			add(p+"v_proj.weight", 0, 0.3, valueDim, s.hidden)
			add(p+"a_proj.weight", 0, 0.3, s.nV, s.hidden)
			add(p+"b_proj.weight", 0, 0.3, s.nV, s.hidden)
			add(p+"g_proj.weight", 0, 0.3, valueDim, s.hidden)
			add(p+"q_conv1d.weight", 0, 0.35, keyDim, 1, s.convK)
			add(p+"k_conv1d.weight", 0, 0.35, keyDim, 1, s.convK)
			add(p+"v_conv1d.weight", 0, 0.35, valueDim, 1, s.convK)
			add(p+"dt_bias", 0.1, 0.3, s.nV)
			add(p+"A_log", 0, 0.4, s.nV)
			add(p+"o_norm.weight", 1, 0.2, s.vDim)
			add(p+"o_proj.weight", 0, 0.3, s.hidden, valueDim)
			continue
		}
		p += "self_attn."
		add(p+"q_proj.weight", 0, 0.3, qDim, s.hidden)
		add(p+"k_proj.weight", 0, 0.3, kvDim, s.hidden)
		add(p+"v_proj.weight", 0, 0.3, kvDim, s.hidden)
		add(p+"o_proj.weight", 0, 0.3, s.hidden, qDim)
		if s.bias {
			add(p+"q_proj.bias", 0, 0.3, qDim)
			add(p+"k_proj.bias", 0, 0.3, kvDim)
			add(p+"v_proj.bias", 0, 0.3, kvDim)
			add(p+"o_proj.bias", 0, 0.3, s.hidden)
		}
		add(p+"q_norm.weight", 1, 0.2, s.headDim)
		add(p+"k_norm.weight", 1, 0.2, s.headDim)
		if s.gate {
			add(p+"attn_gate.weight", 0, 0.5, qDim, s.hidden)
		}
	}
	return w, ts
}

func (s olmicroSynth) config() string {
	return fmt.Sprintf(`{"model_type":"olmicro","vocab_size":%d,"hidden_size":%d,"intermediate_size":%d,`+
		`"num_hidden_layers":%d,"num_attention_heads":%d,"max_position_embeddings":64%s}`,
		s.vocab, s.hidden, s.inter, len(s.layerTypes), s.heads, s.extraCfg)
}

// olmicroReference is an independent statement of OlmicroForCausalLM's forward
// for one sequence, written from the upstream modeling code a module at a time
// (embed scale and norm, the two peri-norm layer types, OlmicroGatedDeltaNet
// with the recurrent delta rule, OlmicroAttention, the final norm and head). It
// shares no helper with the package under test, keeps the DeltaNet state as a
// matrix per value head, and returns the last position's logits.
func olmicroReference(s olmicroSynth, w olmicroWeights) []float64 {
	T := len(s.ids)
	rms := func(x []float64, weight []float32, eps float64) []float64 {
		var sq float64
		for _, v := range x {
			sq += v * v
		}
		inv := 1 / math.Sqrt(sq/float64(len(x))+eps)
		y := make([]float64, len(x))
		for i, v := range x {
			y[i] = float64(weight[i]) * (v * inv)
		}
		return y
	}
	// lin is nn.Linear: weight [out, in] row-major, optional bias.
	lin := func(name string, x []float64, withBias bool) []float64 {
		weight := w[name+".weight"]
		in := len(x)
		out := make([]float64, len(weight)/in)
		for r := range out {
			var acc float64
			for c, v := range x {
				acc += float64(weight[r*in+c]) * v
			}
			if withBias {
				acc += float64(w[name+".bias"][r])
			}
			out[r] = acc
		}
		return out
	}
	sigmoid := func(v float64) float64 { return 1 / (1 + math.Exp(-v)) }
	silu := func(v float64) float64 { return v * sigmoid(v) }
	softplus := func(v float64) float64 { // F.softplus, beta 1, threshold 20
		if v > 20 {
			return v
		}
		return math.Log1p(math.Exp(v))
	}

	// OlmicroShortConvolution: depthwise conv1d with padding K-1, truncated to
	// the sequence length, then SiLU. out[t][c] = sum_j w[c][j] * x[t-(K-1)+j][c].
	shortConv := func(name string, x [][]float64) [][]float64 {
		weight := w[name]
		K := s.convK
		out := make([][]float64, T)
		for t := range T {
			out[t] = make([]float64, len(x[t]))
			for c := range x[t] {
				var acc float64
				for j := range K {
					if src := t - (K - 1) + j; src >= 0 {
						acc += float64(weight[c*K+j]) * x[src][c]
					}
				}
				out[t][c] = silu(acc)
			}
		}
		return out
	}

	gatedDeltaNet := func(p string, h [][]float64) [][]float64 {
		q, k, v := make([][]float64, T), make([][]float64, T), make([][]float64, T)
		for t := range T {
			q[t], k[t], v[t] = lin(p+"q_proj", h[t], false), lin(p+"k_proj", h[t], false), lin(p+"v_proj", h[t], false)
		}
		q, k, v = shortConv(p+"q_conv1d.weight", q), shortConv(p+"k_conv1d.weight", k), shortConv(p+"v_conv1d.weight", v)

		l2 := func(x []float64) []float64 { // l2norm, eps 1e-6
			var sq float64
			for _, e := range x {
				sq += e * e
			}
			inv := 1 / math.Sqrt(sq+1e-6)
			y := make([]float64, len(x))
			for i, e := range x {
				y[i] = e * inv
			}
			return y
		}
		out := make([][]float64, T)
		for t := range T {
			out[t] = make([]float64, s.nV*s.vDim)
		}
		ratio := s.nV / s.nK // repeat_interleave of the key heads
		for vh := range s.nV {
			kh := vh / ratio
			S := make([][]float64, s.kDim)
			for i := range S {
				S[i] = make([]float64, s.vDim)
			}
			for t := range T {
				qt := l2(q[t][kh*s.kDim : (kh+1)*s.kDim])
				kt := l2(k[t][kh*s.kDim : (kh+1)*s.kDim])
				vt := v[t][vh*s.vDim : (vh+1)*s.vDim]
				beta := sigmoid(lin(p+"b_proj", h[t], false)[vh])
				if s.allowNeg {
					beta *= 2
				}
				g := -math.Exp(float64(w[p+"A_log"][vh])) * softplus(lin(p+"a_proj", h[t], false)[vh]+float64(w[p+"dt_bias"][vh]))
				decay := math.Exp(g)
				for i := range S {
					for j := range S[i] {
						S[i][j] *= decay
					}
				}
				delta := make([]float64, s.vDim)
				for j := range delta {
					var mem float64
					for i := range S {
						mem += S[i][j] * kt[i]
					}
					delta[j] = (vt[j] - mem) * beta
				}
				for i := range S {
					for j := range S[i] {
						S[i][j] += kt[i] * delta[j]
					}
				}
				for j := range s.vDim {
					var acc float64
					for i := range S {
						acc += S[i][j] * qt[i] / math.Sqrt(float64(s.kDim))
					}
					out[t][vh*s.vDim+j] = acc
				}
			}
		}
		// o_norm (OlmicroRMSNormGated, eps 1e-5): weight * norm(x) * silu(gate), per value head.
		res := make([][]float64, T)
		for t := range T {
			gate := lin(p+"g_proj", h[t], false)
			for vh := range s.nV {
				lo, hi := vh*s.vDim, (vh+1)*s.vDim
				normed := rms(out[t][lo:hi], w[p+"o_norm.weight"], 1e-5)
				for j, nv := range normed {
					out[t][lo+j] = nv * silu(gate[lo+j])
				}
			}
			res[t] = lin(p+"o_proj", out[t], false)
		}
		return res
	}

	attention := func(p string, h [][]float64) [][]float64 {
		q, k, v := make([][]float64, T), make([][]float64, T), make([][]float64, T)
		hd := s.headDim
		for t := range T {
			q[t], k[t], v[t] = lin(p+"q_proj", h[t], s.bias), lin(p+"k_proj", h[t], s.bias), lin(p+"v_proj", h[t], s.bias)
			for a := range s.heads {
				copy(q[t][a*hd:(a+1)*hd], rms(q[t][a*hd:(a+1)*hd], w[p+"q_norm.weight"], s.rmsEps))
			}
			for a := range s.kv {
				copy(k[t][a*hd:(a+1)*hd], rms(k[t][a*hd:(a+1)*hd], w[p+"k_norm.weight"], s.rmsEps))
			}
		}
		groups := s.heads / s.kv // repeat_kv
		res := make([][]float64, T)
		for t := range T {
			cat := make([]float64, s.heads*hd)
			for a := range s.heads {
				kvh := a / groups
				scores := make([]float64, t+1) // causal: keys 0..t
				var top float64 = math.Inf(-1)
				for u := 0; u <= t; u++ {
					var dot float64
					for d := range hd {
						dot += q[t][a*hd+d] * k[u][kvh*hd+d]
					}
					scores[u] = dot / math.Sqrt(float64(hd))
					top = math.Max(top, scores[u])
				}
				var z float64
				for u := range scores {
					scores[u] = math.Exp(scores[u] - top)
					z += scores[u]
				}
				for u := range scores {
					for d := range hd {
						cat[a*hd+d] += scores[u] / z * v[u][kvh*hd+d]
					}
				}
			}
			if s.gate {
				for i, gv := range lin(p+"attn_gate", h[t], false) {
					cat[i] *= sigmoid(gv)
				}
			}
			res[t] = lin(p+"o_proj", cat, s.bias)
		}
		return res
	}

	x := make([][]float64, T)
	for t, id := range s.ids {
		row := make([]float64, s.hidden)
		for d := range row {
			row[d] = float64(w["model.embed_tokens.weight"][id*s.hidden+d]) * s.embedScale
		}
		x[t] = rms(row, w["model.embed_norm.weight"], s.embedEps)
	}
	for i, lt := range s.layerTypes {
		p := fmt.Sprintf("model.layers.%d.", i)
		h := make([][]float64, T)
		for t := range T {
			h[t] = rms(x[t], w[p+"input_layernorm.weight"], s.rmsEps)
		}
		var op [][]float64
		if lt == "L" {
			op = gatedDeltaNet(p+"linear_attn.", h)
		} else {
			op = attention(p+"self_attn.", h)
		}
		for t := range T {
			for d, v := range rms(op[t], w[p+"post_attention_layernorm.weight"], s.rmsEps) {
				x[t][d] += v
			}
			pre := rms(x[t], w[p+"ffn_layernorm.weight"], s.rmsEps)
			gate, up := lin(p+"mlp.gate_proj", pre, false), lin(p+"mlp.up_proj", pre, false)
			for j := range gate {
				gate[j] = silu(gate[j]) * up[j]
			}
			for d, v := range rms(lin(p+"mlp.down_proj", gate, false), w[p+"post_feedforward_layernorm.weight"], s.rmsEps) {
				x[t][d] += v
			}
		}
	}
	final := rms(x[T-1], w["model.norm.weight"], s.rmsEps)
	head := "lm_head"
	if s.tie {
		head = "model.embed_tokens"
	}
	return lin(head, final, false)
}

// olmicroSynthCases are the olmicro code paths the committed golden does not
// reach. The fixture has the gate on, linear_allow_neg_eigval on, no attention
// bias, as many linear value heads as key heads, as many KV heads as heads,
// heads*head_dim equal to hidden_size, linear_value_head_dim = 2 *
// linear_key_head_dim, kernel 4, an untied head, embed_scale written out as
// sqrt(hidden_size), and the default layer order.
var olmicroSynthCases = []olmicroSynth{
	{
		// Every option away from the fixture's value at once.
		name: "options away from the fixture", seed: 1401,
		vocab: 13, hidden: 10, inter: 14,
		layerTypes: []string{"F", "L", "L", "F", "L"},
		heads:      4, kv: 2, headDim: 6,
		nK: 2, nV: 4, kDim: 3, vDim: 5, convK: 3,
		allowNeg: false, gate: false, bias: true, tie: true,
		embedScale: 2.5, rmsEps: 1e-3, embedEps: 1e-2,
		extraCfg: `,"num_key_value_heads":2,"head_dim":6,"linear_num_key_heads":2,"linear_num_value_heads":4,` +
			`"linear_key_head_dim":3,"linear_value_head_dim":5,"linear_conv_kernel_dim":3,"linear_allow_neg_eigval":false,` +
			`"use_attention_gate":false,"attention_bias":true,"tie_word_embeddings":true,"embed_scale":2.5,` +
			`"rms_norm_eps":1e-3,"embedding_norm_eps":1e-2,` +
			`"layer_types":["full_attention","linear_attention","linear_attention","full_attention","linear_attention"]`,
		ids: []int{3, 11, 0, 7, 7, 12, 5},
	},
	{
		// Nothing but the sizes: every class default, including head_dim 128 on a
		// hidden size it does not divide, embed_scale = sqrt(24), and the default
		// layer order for two layers (linear, then full).
		name: "class defaults", seed: 1402,
		vocab: 11, hidden: 24, inter: 20,
		layerTypes: []string{"L", "F"},
		heads:      8, kv: 8, headDim: 128,
		nK: 8, nV: 8, kDim: 128, vDim: 256, convK: 4,
		allowNeg: true, gate: true, bias: false, tie: false,
		embedScale: math.Sqrt(24), rmsEps: 1e-6, embedEps: 1e-6,
		ids: []int{1, 9, 4, 4, 10, 2},
	},
	{
		// The gate together with what the fixture's gated layer lacks: attention
		// biases (the gate itself has none), grouped KV heads, and a projection
		// wider than hidden_size. Linear value heads three to a key head.
		name: "gate with bias and grouped heads", seed: 1403,
		vocab: 9, hidden: 8, inter: 12,
		layerTypes: []string{"L", "F", "F"},
		heads:      6, kv: 2, headDim: 4,
		nK: 1, nV: 3, kDim: 4, vDim: 8, convK: 4,
		allowNeg: true, gate: true, bias: true, tie: false,
		embedScale: 0.75, rmsEps: 1e-6, embedEps: 1e-6,
		extraCfg: `,"num_key_value_heads":2,"head_dim":4,"linear_num_key_heads":1,"linear_num_value_heads":3,` +
			`"attention_bias":true,"embed_scale":0.75,"layer_types":["linear_attention","full_attention","full_attention"]`,
		ids: []int{8, 0, 3, 3, 6},
	},
}

// TestSyntheticOlmicroAgainstReference runs each olmicroSynthCases checkpoint
// through Load and LastLogits and compares the logits with olmicroReference.
// The two differ only in summation order and FMA fusion, so the bar is far
// below anything an architectural difference could hide under.
func TestSyntheticOlmicroAgainstReference(t *testing.T) {
	t.Parallel()
	for _, s := range olmicroSynthCases {
		t.Run(s.name, func(t *testing.T) {
			t.Parallel()
			w, ts := s.build()
			dir := t.TempDir()
			writeC6SynthCheckpoint(t, dir, s.config(), ts)
			model, err := Load(dir)
			if err != nil {
				t.Fatalf("Load: %v", err)
			}
			defer model.Close()

			// The parser must resolve the config to the geometry the reference uses.
			cfg := model.Config()
			dn := cfg.DeltaNet
			if cfg.NumKeyValueHeads != s.kv || cfg.HeadDim != s.headDim || dn.NumKeyHeads != s.nK || dn.NumValueHeads != s.nV ||
				dn.KeyHeadDim != s.kDim || dn.ValueHeadDim != s.vDim || dn.ConvKernelDim != s.convK || dn.AllowNegEigval != s.allowNeg ||
				cfg.AttnOutputGate != s.gate || cfg.AttentionBias != s.bias || cfg.TieWordEmbeddings != s.tie ||
				cfg.EmbeddingMultiplier != s.embedScale || cfg.RMSNormEps != s.rmsEps || cfg.EmbedNormEps != s.embedEps {
				t.Fatalf("resolved config differs from the case: %+v", cfg)
			}
			for i, l := range cfg.Layers {
				if l.IsDeltaNet != (s.layerTypes[i] == "L") {
					t.Fatalf("layer %d: IsDeltaNet=%v, case says %s", i, l.IsDeltaNet, s.layerTypes[i])
				}
			}

			got, err := model.LastLogits(s.ids)
			if err != nil {
				t.Fatalf("LastLogits: %v", err)
			}
			want := olmicroReference(s, w)
			diff := maxAbsDiff(got, want)
			t.Logf("%s: max_abs_diff vs reference = %.3e (logit range %.3g)", s.name, diff, maxAbsDiff(want, make([]float64, len(want))))
			if len(got) != len(want) || diff > 1e-11 {
				t.Errorf("max_abs_diff = %.3e > 1e-11", diff)
			}
			if Argmax(got) != Argmax(want) {
				t.Errorf("argmax = %d, reference %d", Argmax(got), Argmax(want))
			}

			// NoPE: explicit positions cannot change the result.
			shifted := make([][3]int, len(s.ids))
			for i := range shifted {
				shifted[i] = [3]int{40 - 3*i, 7, i * i}
			}
			pos, err := model.LastLogitsWithPositions(s.ids, shifted)
			if err != nil {
				t.Fatalf("LastLogitsWithPositions: %v", err)
			}
			if d := maxAbsDiff(pos, got); d != 0 {
				t.Errorf("positions changed the logits by %.3e; olmicro has no position encoding", d)
			}
		})
	}
}

// TestSyntheticOlmicroOptionsReachTheForward checks that each option the
// reference comparison covers is live: flipping it in the reference, weights
// unchanged, moves the logits well clear of the comparison's bar. Without this a
// reference that ignored an option would agree with a forward that ignored it too.
func TestSyntheticOlmicroOptionsReachTheForward(t *testing.T) {
	t.Parallel()
	base := olmicroSynthCases[2] // gate on, allow_neg on
	w, _ := base.build()
	want := olmicroReference(base, w)
	for name, flip := range map[string]func(*olmicroSynth){
		"use_attention_gate":      func(s *olmicroSynth) { s.gate = false },
		"linear_allow_neg_eigval": func(s *olmicroSynth) { s.allowNeg = false },
		"attention_bias":          func(s *olmicroSynth) { s.bias = false },
	} {
		s := base
		flip(&s)
		if d := maxAbsDiff(olmicroReference(s, w), want); d < 1e-3 {
			t.Errorf("flipping %s moved the reference logits by only %.3e", name, d)
		}
	}

	// embed_scale is followed by an RMSNorm, which divides it back out except
	// through embedding_norm_eps: at the default eps of 1e-6 changing the scale
	// from 0.75 to sqrt(8) moves these logits by under 1e-5. It is live only next
	// to an eps that is not negligible beside the embeddings' mean square, which
	// is why the first olmicroSynthCases entry pairs scale 2.5 with eps 1e-2.
	a, b := base, base
	b.embedScale = math.Sqrt(float64(b.hidden))
	if d := maxAbsDiff(olmicroReference(a, w), olmicroReference(b, w)); d > 1e-4 {
		t.Errorf("embed_scale at eps 1e-6 moved the logits by %.3e; expected the norm to absorb it", d)
	}
	a.embedEps, b.embedEps = 0.5, 0.5
	if d := maxAbsDiff(olmicroReference(a, w), olmicroReference(b, w)); d < 1e-3 {
		t.Errorf("embed_scale at eps 0.5 moved the reference logits by only %.3e", d)
	}
}

// TestSyntheticOlmicroEmbeddingByHand checks embed_norm(embed_tokens(ids) *
// embed_scale) on a row small enough to do on paper: the 4-wide row (1, -2, 2, 4)
// scaled by 3 is (3, -6, 6, 12), whose mean square is 225/4, so with eps 0.75 the
// divisor is sqrt(57) and the weights (1, 2, 0.5, -1) give
// (3, -12, 3, -12) / sqrt(57).
func TestSyntheticOlmicroEmbeddingByHand(t *testing.T) {
	t.Parallel()
	s := olmicroSynth{
		seed: 1404, vocab: 3, hidden: 4, inter: 4,
		layerTypes: []string{"L", "F"},
		heads:      2, kv: 2, headDim: 2,
		nK: 2, nV: 2, kDim: 2, vDim: 4, convK: 4,
		gate: true, allowNeg: true,
		extraCfg: `,"num_key_value_heads":2,"head_dim":2,"embed_scale":3.0,"embedding_norm_eps":0.75`,
	}
	_, ts := s.build()
	for i := range ts {
		switch ts[i].name {
		case "model.embed_tokens.weight":
			copy(ts[i].data[4:8], []float32{1, -2, 2, 4}) // token 1
		case "model.embed_norm.weight":
			copy(ts[i].data, []float32{1, 2, 0.5, -1})
		}
	}
	dir := t.TempDir()
	writeC6SynthCheckpoint(t, dir, s.config(), ts)
	model, err := Load(dir)
	if err != nil {
		t.Fatalf("Load: %v", err)
	}
	defer model.Close()

	x, err := model.embed([]int{1})
	if err != nil {
		t.Fatalf("embed: %v", err)
	}
	r := math.Sqrt(57)
	want := []float64{3 / r, -12 / r, 3 / r, -12 / r}
	if d := maxAbsDiff(x[0], want); d > 1e-15 {
		t.Errorf("embed = %v, want %v (diff %.3e)", x[0], want, d)
	}
}

// TestSyntheticOlmicroLoadErrors checks the loader names the olmicro tensor it
// cannot find, and that a patch of external embeddings is refused rather than
// written past the embedding norm.
func TestSyntheticOlmicroLoadErrors(t *testing.T) {
	t.Parallel()
	s := olmicroSynthCases[2]
	_, ts := s.build()

	for _, missing := range []string{
		"model.embed_norm.weight",
		"model.layers.0.ffn_layernorm.weight",
		"model.layers.0.linear_attn.o_norm.weight",
		"model.layers.1.self_attn.attn_gate.weight",
		"model.layers.1.self_attn.q_norm.weight",
		"model.layers.2.post_feedforward_layernorm.weight",
	} {
		var kept []c6SynthTensor
		for _, tn := range ts {
			if tn.name != missing {
				kept = append(kept, tn)
			}
		}
		dir := t.TempDir()
		writeC6SynthCheckpoint(t, dir, s.config(), kept)
		if m, err := Load(dir); err == nil {
			m.Close()
			t.Errorf("Load without %s succeeded", missing)
		} else if !strings.Contains(err.Error(), missing) {
			t.Errorf("Load without %s: err = %v, want it to name the tensor", missing, err)
		}
	}

	dir := t.TempDir()
	writeC6SynthCheckpoint(t, dir, s.config(), ts)
	model, err := Load(dir)
	if err != nil {
		t.Fatalf("Load: %v", err)
	}
	defer model.Close()
	patch := []EmbedPatch{{Start: 1, Vectors: [][]float64{make([]float64, s.hidden)}}}
	if _, err := model.LastLogitsWithEmbeds(s.ids, nil, patch, nil); err == nil || !strings.Contains(err.Error(), "embed patches are not implemented for olmicro") {
		t.Errorf("LastLogitsWithEmbeds with a patch: err = %v, want the olmicro refusal", err)
	}
	if _, err := model.LastLogitsWithEmbeds(s.ids, nil, nil, nil); err != nil {
		t.Errorf("LastLogitsWithEmbeds without patches: %v", err)
	}
}
