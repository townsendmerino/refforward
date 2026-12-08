package forward

import (
	"encoding/json"
	"fmt"
	"math"
	"math/rand/v2"
	"os"
	"path/filepath"
	"testing"

	"github.com/townsendmerino/refforward/config"
	"github.com/townsendmerino/refforward/safetensors"
)

// lfm3Anchors lists the C14 LFM3 anchor. The golden is a Hugging Face
// transformers output on the committed random-weight fixture (docs/anchors.md,
// "C14 lfm3").
var lfm3Anchors = []c12Anchor{
	{"lfm3-tiny", "lfm3-tiny", "lfm3_tiny_text_golden.json", 1e-5},
}

// TestAnchorLFM3Tiny reproduces the LFM3 golden: the argmax, the greedy
// continuation, and the last-token logits within the anchor's bar.
func TestAnchorLFM3Tiny(t *testing.T) {
	t.Parallel()
	runTinyAnchors(t, lfm3Anchors)
}

// The golden covers one configuration. The options it does not exercise are
// checked against lfm3Ref below: a second, deliberately plain float64 writing
// of the upstream math (whole-sequence tensors, an additive -Inf mask, cos/sin
// tables with rotate_half, a zero-padded convolution) that shares no code with
// the Model forward and takes its options from the test, not from config.Parse.
// TestLFM3RefMatchesGolden ties that formulation to the Hugging Face golden on
// the committed fixture; TestLFM3SyntheticOptions then compares the two
// formulations on the options the fixture leaves out.

// lfm3RefRope is one layer type's RoPE: theta and partial_rotary_factor.
type lfm3RefRope struct {
	theta, partial float64
}

// lfm3RefOpts is an LFM3 configuration, every value stated.
type lfm3RefOpts struct {
	vocab, hidden, inter int
	heads, kvHeads       int
	headDim              int
	layerTypes           []string
	window               int // sliding_attention layers see this many positions, the current one included
	kernel               int // conv_L_cache
	convBias             bool
	sandwich             bool
	tied                 bool
	eps                  float64
	rope                 map[string]lfm3RefRope
}

// lfm3RefTensors maps a checkpoint tensor name to its row-major values.
type lfm3RefTensors map[string][]float64

func lfm3RefLinear(x [][]float64, w, b []float64, out, in int) [][]float64 {
	y := make([][]float64, len(x))
	for t := range x {
		y[t] = make([]float64, out)
		for o := range out {
			var s float64
			for i := range in {
				s += w[o*in+i] * x[t][i]
			}
			if b != nil {
				s += b[o]
			}
			y[t][o] = s
		}
	}
	return y
}

// lfm3RefRMSNorm is Lfm3RMSNorm: x * rsqrt(mean(x^2) + eps) * weight.
func lfm3RefRMSNorm(x, w []float64, eps float64) []float64 {
	var ss float64
	for _, v := range x {
		ss += v * v
	}
	r := 1 / math.Sqrt(ss/float64(len(x))+eps)
	y := make([]float64, len(x))
	for i, v := range x {
		y[i] = v * r * w[i]
	}
	return y
}

func lfm3RefNormAll(x [][]float64, w []float64, eps float64) [][]float64 {
	y := make([][]float64, len(x))
	for t := range x {
		y[t] = lfm3RefRMSNorm(x[t], w, eps)
	}
	return y
}

// lfm3RefRotate is apply_rotary_pos_emb for one head vector at position pos:
// x*cos + rotate_half(x)*sin with emb = cat(freqs, freqs), where the first
// int(partial*dim)//2 inverse frequencies are theta^(-2i/dim) and the rest zero.
func lfm3RefRotate(x []float64, pos int, r lfm3RefRope) []float64 {
	dim := len(x)
	half := dim / 2
	angles := int(r.partial*float64(dim)) / 2
	inv := make([]float64, half)
	for i := range angles {
		inv[i] = 1 / math.Pow(r.theta, float64(2*i)/float64(dim))
	}
	emb := make([]float64, dim)
	for i := range half {
		emb[i] = float64(pos) * inv[i]
		emb[i+half] = emb[i]
	}
	rot := make([]float64, dim) // rotate_half(x) = cat(-x2, x1)
	for i := range half {
		rot[i] = -x[i+half]
		rot[i+half] = x[i]
	}
	y := make([]float64, dim)
	for d := range dim {
		y[d] = x[d]*math.Cos(emb[d]) + rot[d]*math.Sin(emb[d])
	}
	return y
}

// lfm3RefAttention is Lfm3Attention over the normed hidden states x.
func lfm3RefAttention(o lfm3RefOpts, ts lfm3RefTensors, pfx, layerType string, x [][]float64) [][]float64 {
	seq, hd := len(x), o.headDim
	qAll := lfm3RefLinear(x, ts[pfx+"q_proj.weight"], nil, o.heads*hd, o.hidden)
	kAll := lfm3RefLinear(x, ts[pfx+"k_proj.weight"], nil, o.kvHeads*hd, o.hidden)
	vAll := lfm3RefLinear(x, ts[pfx+"v_proj.weight"], nil, o.kvHeads*hd, o.hidden)
	gate := lfm3RefLinear(x, ts[pfx+"gate_proj.weight"], nil, o.heads, o.hidden)
	rope := o.rope[layerType]

	// q[t][h], k[t][g]: per-head RMSNorm, then RoPE.
	q := make([][][]float64, seq)
	k := make([][][]float64, seq)
	for t := range seq {
		for h := range o.heads {
			n := lfm3RefRMSNorm(qAll[t][h*hd:(h+1)*hd], ts[pfx+"q_norm.weight"], o.eps)
			q[t] = append(q[t], lfm3RefRotate(n, t, rope))
		}
		for g := range o.kvHeads {
			n := lfm3RefRMSNorm(kAll[t][g*hd:(g+1)*hd], ts[pfx+"k_norm.weight"], o.eps)
			k[t] = append(k[t], lfm3RefRotate(n, t, rope))
		}
	}

	// Additive mask: causal, and on sliding layers key s is visible to query t
	// only when s > t - window.
	mask := make([][]float64, seq)
	for t := range seq {
		mask[t] = make([]float64, seq)
		for s := range seq {
			if s > t || (layerType == "sliding_attention" && s <= t-o.window) {
				mask[t][s] = math.Inf(-1)
			}
		}
	}

	nRep := o.heads / o.kvHeads // repeat_kv: query head h reads kv head h / nRep
	scale := math.Pow(float64(hd), -0.5)
	merged := make([][]float64, seq)
	for t := range seq {
		merged[t] = make([]float64, o.heads*hd)
		for h := range o.heads {
			g := h / nRep
			w := make([]float64, seq)
			best := math.Inf(-1)
			for s := range seq {
				var dot float64
				for d := range hd {
					dot += q[t][h][d] * k[s][g][d]
				}
				w[s] = dot*scale + mask[t][s]
				best = math.Max(best, w[s])
			}
			var z float64
			for s := range seq {
				w[s] = math.Exp(w[s] - best)
				z += w[s]
			}
			sig := 1 / (1 + math.Exp(-gate[t][h]))
			for d := range hd {
				var acc float64
				for s := range seq {
					acc += w[s] / z * vAll[s][g*hd+d]
				}
				merged[t][h*hd+d] = acc * sig
			}
		}
	}
	return lfm3RefLinear(merged, ts[pfx+"o_proj.weight"], nil, o.hidden, o.heads*hd)
}

// lfm3RefConv is Lfm3ShortConv over the normed hidden states x: B, C, x' =
// chunk(in_proj(x)); out_proj(C * conv(B * x')), the depthwise convolution
// reading the current position and the kernel-1 before it.
func lfm3RefConv(o lfm3RefOpts, ts lfm3RefTensors, pfx string, x [][]float64) [][]float64 {
	seq, hs, ks := len(x), o.hidden, o.kernel
	var inB, convB, outB []float64
	if o.convBias {
		inB, convB, outB = ts[pfx+"in_proj.bias"], ts[pfx+"conv.bias"], ts[pfx+"out_proj.bias"]
	}
	bcx := lfm3RefLinear(x, ts[pfx+"in_proj.weight"], inB, 3*hs, hs)
	w := ts[pfx+"conv.weight"] // [hidden, 1, kernel]
	y := make([][]float64, seq)
	for t := range y {
		y[t] = make([]float64, hs)
	}
	for c := range hs {
		// nn.Conv1d(padding=kernel-1)(u)[..., :seq]: kernel-1 zeros, then u.
		padded := make([]float64, ks-1+seq)
		for t := range seq {
			padded[ks-1+t] = bcx[t][c] * bcx[t][2*hs+c]
		}
		for t := range seq {
			var s float64
			for j := range ks {
				s += w[c*ks+j] * padded[t+j]
			}
			if convB != nil {
				s += convB[c]
			}
			y[t][c] = bcx[t][hs+c] * s
		}
	}
	return lfm3RefLinear(y, ts[pfx+"out_proj.weight"], outB, hs, hs)
}

// lfm3RefLogits is Lfm3ForCausalLM's last-token logits for ids.
func lfm3RefLogits(o lfm3RefOpts, ts lfm3RefTensors, ids []int) []float64 {
	emb := ts["model.embed_tokens.weight"]
	h := make([][]float64, len(ids))
	for t, id := range ids {
		h[t] = append([]float64(nil), emb[id*o.hidden:(id+1)*o.hidden]...)
	}
	add := func(delta [][]float64) {
		for t := range h {
			for d := range h[t] {
				h[t][d] += delta[t][d]
			}
		}
	}
	for l, lt := range o.layerTypes {
		pfx := fmt.Sprintf("model.layers.%d.", l)
		x := lfm3RefNormAll(h, ts[pfx+"operator_norm.weight"], o.eps)
		var op [][]float64
		if lt == "conv" {
			op = lfm3RefConv(o, ts, pfx+"conv.", x)
		} else {
			op = lfm3RefAttention(o, ts, pfx+"self_attn.", lt, x)
		}
		if o.sandwich {
			op = lfm3RefNormAll(op, ts[pfx+"post_operator_norm.weight"], o.eps)
		}
		add(op)

		x = lfm3RefNormAll(h, ts[pfx+"ffn_norm.weight"], o.eps)
		w1 := lfm3RefLinear(x, ts[pfx+"feed_forward.w1.weight"], nil, o.inter, o.hidden)
		w3 := lfm3RefLinear(x, ts[pfx+"feed_forward.w3.weight"], nil, o.inter, o.hidden)
		for t := range w1 {
			for i, v := range w1[t] {
				w1[t][i] = v / (1 + math.Exp(-v)) * w3[t][i] // silu(w1) * w3
			}
		}
		ffn := lfm3RefLinear(w1, ts[pfx+"feed_forward.w2.weight"], nil, o.hidden, o.inter)
		if o.sandwich {
			ffn = lfm3RefNormAll(ffn, ts[pfx+"post_ffn_norm.weight"], o.eps)
		}
		add(ffn)
	}
	last := lfm3RefRMSNorm(h[len(h)-1], ts["model.embedding_norm.weight"], o.eps)
	head := emb
	if !o.tied {
		head = ts["lm_head.weight"]
	}
	return lfm3RefLinear([][]float64{last}, head, nil, o.vocab, o.hidden)[0]
}

// TestLFM3RefMatchesGolden runs the independent formulation on the committed
// fixture, with the fixture's options typed out here, and requires the Hugging
// Face golden's last-token logits within the anchor bar.
func TestLFM3RefMatchesGolden(t *testing.T) {
	t.Parallel()
	raw, err := os.ReadFile(filepath.Join("..", "testdata", "lfm3_tiny_text_golden.json"))
	if err != nil {
		t.Fatalf("read golden: %v", err)
	}
	var want anchorGolden
	if err := json.Unmarshal(raw, &want); err != nil {
		t.Fatalf("parse golden: %v", err)
	}
	store, err := safetensors.OpenDir(filepath.Join("..", "testdata", "lfm3-tiny"))
	if err != nil {
		t.Fatalf("OpenDir: %v", err)
	}
	defer store.Close()
	ts := lfm3RefTensors{}
	for _, name := range store.Names() {
		tn, err := store.Read(name)
		if err != nil {
			t.Fatalf("Read %s: %v", name, err)
		}
		ts[name] = tn.Data
	}

	// testdata/lfm3-tiny/config.json.
	opts := lfm3RefOpts{
		vocab: 256, hidden: 64, inter: 128, heads: 4, kvHeads: 2, headDim: 16,
		layerTypes: []string{"conv", "full_attention", "conv", "sliding_attention"},
		window:     4, kernel: 7, sandwich: true, tied: true, eps: 1e-5,
		rope: map[string]lfm3RefRope{
			"full_attention":    {theta: 1e6, partial: 0.5},
			"sliding_attention": {theta: 1e4, partial: 1.0},
		},
	}
	got := lfm3RefLogits(opts, ts, want.PromptIDs)
	diff := maxAbsDiff(got, want.LastLogits)
	t.Logf("independent formulation vs golden: argmax=%d max_abs_diff=%.3e", Argmax(got), diff)
	if Argmax(got) != want.Argmax {
		t.Errorf("argmax = %d, want %d", Argmax(got), want.Argmax)
	}
	if diff > 1e-5 {
		t.Errorf("max_abs_diff(last_logits) = %.3e > 1e-5", diff)
	}
}

// lfm3SynthTensors draws every tensor of an LFM3 checkpoint with options o
// from rng: projections around zero, norm weights around one.
func lfm3SynthTensors(rng *rand.Rand, o lfm3RefOpts) []c6SynthTensor {
	var out []c6SynthTensor
	add := func(name string, center, spread float64, shape ...int) {
		n := 1
		for _, s := range shape {
			n *= s
		}
		data := make([]float32, n)
		for i := range data {
			data[i] = float32(center + spread*(2*rng.Float64()-1))
		}
		out = append(out, c6SynthTensor{name, shape, data})
	}
	hs, hd := o.hidden, o.headDim
	add("model.embed_tokens.weight", 0, 1, o.vocab, hs)
	add("model.embedding_norm.weight", 1, 0.5, hs)
	if !o.tied {
		add("lm_head.weight", 0, 1, o.vocab, hs)
	}
	for l, lt := range o.layerTypes {
		pfx := fmt.Sprintf("model.layers.%d.", l)
		add(pfx+"operator_norm.weight", 1, 0.5, hs)
		add(pfx+"ffn_norm.weight", 1, 0.5, hs)
		if o.sandwich {
			add(pfx+"post_operator_norm.weight", 1, 0.5, hs)
			add(pfx+"post_ffn_norm.weight", 1, 0.5, hs)
		}
		if lt == "conv" {
			add(pfx+"conv.in_proj.weight", 0, 0.5, 3*hs, hs)
			add(pfx+"conv.conv.weight", 0, 0.5, hs, 1, o.kernel)
			add(pfx+"conv.out_proj.weight", 0, 0.5, hs, hs)
			if o.convBias {
				add(pfx+"conv.in_proj.bias", 0, 0.5, 3*hs)
				add(pfx+"conv.conv.bias", 0, 0.5, hs)
				add(pfx+"conv.out_proj.bias", 0, 0.5, hs)
			}
		} else {
			add(pfx+"self_attn.q_proj.weight", 0, 0.5, o.heads*hd, hs)
			add(pfx+"self_attn.k_proj.weight", 0, 0.5, o.kvHeads*hd, hs)
			add(pfx+"self_attn.v_proj.weight", 0, 0.5, o.kvHeads*hd, hs)
			add(pfx+"self_attn.o_proj.weight", 0, 0.5, hs, o.heads*hd)
			add(pfx+"self_attn.q_norm.weight", 1, 0.5, hd)
			add(pfx+"self_attn.k_norm.weight", 1, 0.5, hd)
			add(pfx+"self_attn.gate_proj.weight", 0, 0.5, o.heads, hs)
		}
		add(pfx+"feed_forward.w1.weight", 0, 0.5, o.inter, hs)
		add(pfx+"feed_forward.w3.weight", 0, 0.5, o.inter, hs)
		add(pfx+"feed_forward.w2.weight", 0, 0.5, hs, o.inter)
	}
	return out
}

// TestLFM3SyntheticOptions checks the options and code paths the committed
// golden does not exercise. Each case is a random checkpoint whose config.json
// is written out below and loaded through config.Parse and the Model forward;
// the expected logits come from lfm3Ref with the same options stated
// independently, so a class default that Parse resolved differently from the
// one typed here shows up as a mismatch.
func TestLFM3SyntheticOptions(t *testing.T) {
	t.Parallel()

	classRope := map[string]lfm3RefRope{
		"full_attention":    {theta: 1e6, partial: 0.5},
		"sliding_attention": {theta: 1e4, partial: 1.0},
	}
	fixtureLayers := []string{"conv", "full_attention", "conv", "sliding_attention"}
	const sized = `"model_type":"lfm3","vocab_size":20,"hidden_size":16,"intermediate_size":24,"num_attention_heads":4,"max_position_embeddings":64`
	const fourLayers = `,"num_hidden_layers":4,"num_key_value_heads":2,"sliding_window":3,"layer_types":["conv","full_attention","conv","sliding_attention"]`

	cases := []struct {
		name string
		cfg  string
		opts lfm3RefOpts
	}{
		{
			// Only the sizes: num_key_value_heads 4, head_dim hidden/heads,
			// conv_L_cache 7, no conv bias, sandwich norms, tied embeddings,
			// sliding_window 256 (wider than the prompt), the i%4 layer pattern
			// and the two class-default RoPE entries.
			name: "class defaults",
			cfg:  `{` + sized + `,"num_hidden_layers":9}`,
			opts: lfm3RefOpts{
				vocab: 20, hidden: 16, inter: 24, heads: 4, kvHeads: 4, headDim: 4,
				layerTypes: []string{"conv", "conv", "full_attention", "conv", "sliding_attention", "conv", "full_attention", "conv", "sliding_attention"},
				window:     256, kernel: 7, sandwich: true, tied: true, eps: 1e-5, rope: classRope,
			},
		},
		{
			name: "conv_bias",
			cfg:  `{` + sized + fourLayers + `,"conv_bias":true}`,
			opts: lfm3RefOpts{
				vocab: 20, hidden: 16, inter: 24, heads: 4, kvHeads: 2, headDim: 4, layerTypes: fixtureLayers,
				window: 3, kernel: 7, convBias: true, sandwich: true, tied: true, eps: 1e-5, rope: classRope,
			},
		},
		{
			name: "use_sandwich_norm false",
			cfg:  `{` + sized + fourLayers + `,"use_sandwich_norm":false}`,
			opts: lfm3RefOpts{
				vocab: 20, hidden: 16, inter: 24, heads: 4, kvHeads: 2, headDim: 4, layerTypes: fixtureLayers,
				window: 3, kernel: 7, sandwich: false, tied: true, eps: 1e-5, rope: classRope,
			},
		},
		{
			// An lm_head of its own, through LFM2's alias for the key.
			name: "tie_embedding false",
			cfg:  `{` + sized + fourLayers + `,"tie_embedding":false}`,
			opts: lfm3RefOpts{
				vocab: 20, hidden: 16, inter: 24, heads: 4, kvHeads: 2, headDim: 4, layerTypes: fixtureLayers,
				window: 3, kernel: 7, sandwich: true, tied: false, eps: 1e-5, rope: classRope,
			},
		},
		{
			// head_dim wider than hidden/heads, a short kernel, another norm_eps,
			// and the RoPE entries the other way round: the whole head on
			// full_attention, a zero tail on sliding_attention, with a factor
			// (0.4 * 8 = 3.2) whose rotated width is truncated, not rounded.
			name: "head_dim, kernel, eps and rope_parameters",
			cfg: `{` + sized + `,"num_hidden_layers":4,"num_key_value_heads":1,"head_dim":8,"sliding_window":2,"conv_L_cache":3,"norm_eps":0.001,` +
				`"layer_types":["sliding_attention","conv","full_attention","sliding_attention"],` +
				`"rope_parameters":{"full_attention":{"rope_type":"default","rope_theta":50.0},` +
				`"sliding_attention":{"rope_type":"default","rope_theta":7.0,"partial_rotary_factor":0.4}}}`,
			opts: lfm3RefOpts{
				vocab: 20, hidden: 16, inter: 24, heads: 4, kvHeads: 1, headDim: 8,
				layerTypes: []string{"sliding_attention", "conv", "full_attention", "sliding_attention"},
				window:     2, kernel: 3, sandwich: true, tied: true, eps: 1e-3,
				rope: map[string]lfm3RefRope{
					"full_attention":    {theta: 50, partial: 1.0},
					"sliding_attention": {theta: 7, partial: 0.4},
				},
			},
		},
		{
			// No attention at all: rope_parameters is never read, and a null
			// sliding_window is not an error without a sliding layer.
			name: "conv only",
			cfg:  `{` + sized + `,"num_hidden_layers":2,"sliding_window":null,"conv_L_cache":1,"layer_types":["conv","conv"],"rope_parameters":{}}`,
			opts: lfm3RefOpts{
				vocab: 20, hidden: 16, inter: 24, heads: 4, kvHeads: 4, headDim: 4,
				layerTypes: []string{"conv", "conv"}, kernel: 1, sandwich: true, tied: true, eps: 1e-5,
			},
		},
	}

	ids := []int{3, 17, 0, 9, 9, 12, 5, 19, 1, 14, 6}
	for i, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			tensors := lfm3SynthTensors(rand.New(rand.NewPCG(14, uint64(i))), tc.opts)
			dir := t.TempDir()
			if err := os.WriteFile(filepath.Join(dir, "config.json"), []byte(tc.cfg), 0o644); err != nil {
				t.Fatal(err)
			}
			writeSynthSafetensorsFile(t, filepath.Join(dir, "model.safetensors"), tensors)
			model, err := Load(dir)
			if err != nil {
				t.Fatalf("Load: %v", err)
			}
			defer model.Close()
			got, err := model.LastLogits(ids)
			if err != nil {
				t.Fatalf("LastLogits: %v", err)
			}

			ts := lfm3RefTensors{}
			for _, tn := range tensors {
				vals := make([]float64, len(tn.data))
				for j, v := range tn.data {
					vals[j] = float64(v)
				}
				ts[tn.name] = vals
			}
			want := lfm3RefLogits(tc.opts, ts, ids)
			if len(got) != len(want) {
				t.Fatalf("len(logits) = %d, want %d", len(got), len(want))
			}
			diff := maxAbsDiff(got, want)
			t.Logf("%s: max_abs_diff vs independent formulation = %.3e", tc.name, diff)
			if diff > 1e-9 || math.IsNaN(diff) {
				t.Errorf("max_abs_diff = %.3e > 1e-9", diff)
			}
		})
	}
}

// TestLFM3ZeroTailRoPEByHand checks LFM3's partial rotation on numbers small
// enough to follow. head_dim 8 with partial_rotary_factor 0.5 and theta 10000
// has rope_angles = int(0.5*8)//2 = 2, so the inverse frequencies are
// 10000^(-0/8) = 1 and 10000^(-2/8) = 0.1 followed by two zeros, and pair i is
// channels (i, i+4). Rotating a prefix of width 4 instead would give
// frequencies 1 and 10000^(-2/4) = 0.01 on pairs (0, 2) and (1, 3).
func TestLFM3ZeroTailRoPEByHand(t *testing.T) {
	t.Parallel()
	cfg, err := config.Parse([]byte(`{"model_type":"lfm3","vocab_size":8,"hidden_size":16,"intermediate_size":8,
		"num_hidden_layers":1,"num_attention_heads":2,"num_key_value_heads":1,"max_position_embeddings":16,
		"layer_types":["full_attention"],
		"rope_parameters":{"full_attention":{"rope_type":"default","rope_theta":10000.0,"partial_rotary_factor":0.5}}}`))
	if err != nil {
		t.Fatalf("Parse: %v", err)
	}
	r := cfg.Layers[0].RoPE
	if cfg.HeadDim != 8 || r.Type != "proportional" || r.RotaryDim != 4 {
		t.Fatalf("head_dim=%d RoPE=%+v, want head_dim 8, proportional, rotary dim 4", cfg.HeadDim, r)
	}
	inv := proportionalInvFreq(cfg.HeadDim, r)
	wantInv := []float64{1, 0.1, 0, 0}
	if len(inv) != len(wantInv) || maxAbsDiff(inv, wantInv) > 1e-15 {
		t.Fatalf("inverse frequencies = %v, want %v", inv, wantInv)
	}

	// At position 3 the angles are 3 and 0.3: channel 0 turns into channels
	// (0, 4), channel 1 into (1, 5), and channels 2, 3, 6, 7 stay put.
	vec := []float64{1, 2, 3, 4, 0, 0, 7, 8}
	applyRoPE(vec, 1, 8, [3]int{3, 0, 0}, inv, 1.0, config.MRoPENone, nil)
	want := []float64{math.Cos(3), 2 * math.Cos(0.3), 3, 4, math.Sin(3), 2 * math.Sin(0.3), 7, 8}
	if d := maxAbsDiff(vec, want); d > 1e-15 {
		t.Errorf("rotated = %v, want %v (max diff %.3e)", vec, want, d)
	}
}

// TestLFM3GoldenExercises records which mechanisms the committed golden
// actually constrains: with any one of them taken out of the loaded model, the
// last-token logits leave the anchor bar. A mechanism that could be removed
// without the golden noticing would be one the anchor does not reach.
func TestLFM3GoldenExercises(t *testing.T) {
	t.Parallel()
	raw, err := os.ReadFile(filepath.Join("..", "testdata", "lfm3_tiny_text_golden.json"))
	if err != nil {
		t.Fatalf("read golden: %v", err)
	}
	var want anchorGolden
	if err := json.Unmarshal(raw, &want); err != nil {
		t.Fatalf("parse golden: %v", err)
	}

	// Fixture layers: 0 conv, 1 full_attention, 2 conv, 3 sliding_attention.
	ablations := []struct {
		name  string
		apply func(m *Model)
	}{
		{"zero-tail partial RoPE (rotate an 8-wide prefix instead)", func(m *Model) {
			m.layers[1].invFreq = ropeInvFreq(8, 1e6)
		}},
		{"partial RoPE (rotate the whole head instead)", func(m *Model) {
			m.layers[1].invFreq = ropeInvFreq(16, 1e6)
		}},
		{"per-layer-type theta (sliding layer at the full layers' 1e6)", func(m *Model) {
			m.layers[3].invFreq = ropeInvFreq(16, 1e6)
		}},
		{"sliding window", func(m *Model) { m.layers[3].slidingWindow = 0 }},
		{"sliding window width (5 instead of 4)", func(m *Model) { m.layers[3].slidingWindow = 5 }},
		{"output gate on the full layer", func(m *Model) { m.layers[1].attnGateAct = config.AttnGateNone }},
		{"output gate on the sliding layer", func(m *Model) { m.layers[3].attnGateAct = config.AttnGateNone }},
		{"QK norm weights", func(m *Model) {
			m.layers[1].qNorm = unitWeight(16)
			m.layers[1].kNorm = unitWeight(16)
		}},
		{"post-operator norm on a conv layer", func(m *Model) { m.layers[0].attnPostNorm = nil }},
		{"post-operator norm on an attention layer", func(m *Model) { m.layers[1].attnPostNorm = nil }},
		{"post-FFN norm", func(m *Model) { m.layers[2].mlpPostNorm = nil }},
		{"short convolution taps before the current position", func(m *Model) {
			sc := m.layers[0].shortConv
			for c := range m.cfg.HiddenSize {
				for k := range sc.kernelSize - 1 {
					sc.convWeight[c*sc.kernelSize+k] = 0
				}
			}
		}},
	}
	for _, a := range ablations {
		t.Run(a.name, func(t *testing.T) {
			t.Parallel()
			model, err := Load(filepath.Join("..", "testdata", "lfm3-tiny"))
			if err != nil {
				t.Fatalf("Load: %v", err)
			}
			defer model.Close()
			a.apply(model)
			got, err := model.LastLogits(want.PromptIDs)
			if err != nil {
				t.Fatalf("LastLogits: %v", err)
			}
			diff := maxAbsDiff(got, want.LastLogits)
			t.Logf("without %s: max_abs_diff = %.3e", a.name, diff)
			if diff <= 1e-5 {
				t.Errorf("golden does not constrain %s: max_abs_diff = %.3e is inside the 1e-5 bar", a.name, diff)
			}
		})
	}
}
