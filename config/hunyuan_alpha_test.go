package config

import (
	"math"
	"strings"
	"testing"
)

// TestParseHunYuanRopeAlpha checks HunYuan V1's DynamicNTKAlphaRotary: a "dynamic" rope object with a non-zero alpha
// rescales the base to theta * alpha^(head_dim/(head_dim-2)), in the legacy rope_scaling spelling the released configs
// use and in the rope_parameters spelling transformers 5 writes, for the dense and the MoE model type. docs/anchors.md,
// "HunYuan V1 rope alpha", records the anchor goldens and the released configs.
func TestParseHunYuanRopeAlpha(t *testing.T) {
	t.Parallel()

	const released = `{"alpha":1000.0,"beta_fast":32,"beta_slow":1,"factor":1.0,"mscale":1.0,"mscale_all_dim":1.0,"type":"dynamic"}`
	moe := `,"num_experts":4,"moe_topk":2`
	cases := []struct {
		name, modelType, extra string
		theta                  float64
	}{
		{"released rope_scaling, head_dim 8", "hunyuan_v1_dense", `,"head_dim":8,"rope_theta":10000.0,"rope_scaling":` + released, 1e4 * math.Pow(1000, 8.0/6.0)},
		{"released rope_scaling, head_dim 128", "hunyuan_v1_dense", `,"head_dim":128,"rope_theta":10000.0,"rope_scaling":` + released, 1e4 * math.Pow(1000, 128.0/126.0)},
		{"Hunyuan-MT alpha", "hunyuan_v1_dense", `,"head_dim":128,"rope_theta":10000.0,"rope_scaling":{"alpha":100000.0,"factor":1.0,"type":"dynamic"}`, 1e4 * math.Pow(100000, 128.0/126.0)},
		{"rope_parameters as transformers 5 writes it", "hunyuan_v1_dense",
			`,"head_dim":8,"rope_parameters":{"alpha":1000.0,"factor":1.0,"type":"dynamic","rope_type":"dynamic","rope_theta":5000.0}`, 5e3 * math.Pow(1000, 8.0/6.0)},
		{"moe", "hunyuan_v1_moe", `,"head_dim":8,"rope_theta":10000.0,"rope_scaling":` + released + moe, 1e4 * math.Pow(1000, 8.0/6.0)},
		{"dynamic without alpha", "hunyuan_v1_dense", `,"head_dim":8,"rope_scaling":{"factor":1.0,"type":"dynamic"}`, 1e4},
		{"alpha zero", "hunyuan_v1_dense", `,"head_dim":8,"rope_scaling":{"alpha":0,"factor":1.0,"type":"dynamic"}`, 1e4},
		{"default rope", "hunyuan_v1_dense", `,"head_dim":8,"rope_parameters":{"rope_type":"default","rope_theta":10000.0}`, 1e4},
	}
	for _, tc := range cases {
		cfg, err := Parse(c12Minimal(tc.modelType, 4, tc.extra))
		if err != nil {
			t.Errorf("%s: Parse: %v", tc.name, err)
			continue
		}
		for i, lc := range cfg.Layers {
			if got := lc.RoPE.Theta; math.Abs(got-tc.theta) > 1e-9*tc.theta {
				t.Errorf("%s: layer %d RoPE theta = %.10g, want %.10g", tc.name, i, got, tc.theta)
			}
		}
	}

	// The two other keys every released config carries and the reference never reads.
	for _, mt := range []string{"hunyuan_v1_dense", "hunyuan_v1_moe"} {
		extra := `,"head_dim":8,"attention_head_dim":8,"use_qk_norm":true,"rope_theta":10000.0,"rope_scaling":` + released
		if mt == "hunyuan_v1_moe" {
			extra += moe
		}
		cfg, err := Parse(c12Minimal(mt, 4, extra))
		if err != nil {
			t.Errorf("%s with attention_head_dim and use_qk_norm: Parse: %v", mt, err)
			continue
		}
		if cfg.HeadDim != 8 || cfg.QKNorm != QKNormPerHeadPostRoPE {
			t.Errorf("%s: head_dim=%d qk_norm=%v, want 8 and the post-RoPE per-head norm", mt, cfg.HeadDim, cfg.QKNorm)
		}
	}

	refused := []struct {
		name, modelType, extra, want string
	}{
		{"another family", "arcee", `,"rope_scaling":{"alpha":1000.0,"factor":1.0,"type":"dynamic"}`, "alpha is only implemented for hunyuan_v1_dense and hunyuan_v1_moe"},
		{"alpha on a kind that does not read it", "hunyuan_v1_dense", `,"head_dim":8,"rope_parameters":{"alpha":1000.0,"rope_type":"default","rope_theta":10000.0}`, `alpha is only implemented for kind "dynamic"`},
		{"negative alpha", "hunyuan_v1_dense", `,"head_dim":8,"rope_scaling":{"alpha":-2.0,"factor":1.0,"type":"dynamic"}`, "alpha must be finite and non-negative"},
		{"head_dim 2", "hunyuan_v1_dense", `,"head_dim":2,"rope_scaling":{"alpha":1000.0,"factor":1.0,"type":"dynamic"}`, "alpha requires head_dim > 2"},
		{"attention_head_dim that differs", "hunyuan_v1_dense", `,"head_dim":8,"attention_head_dim":16`, "attention_head_dim is only implemented for nemotron_h"},
		{"attention_head_dim alone", "hunyuan_v1_dense", `,"attention_head_dim":8`, "attention_head_dim is only implemented for nemotron_h"},
		{"use_qk_norm false", "hunyuan_v1_moe", `,"head_dim":8,"use_qk_norm":false` + moe, "use_qk_norm=false is not implemented"},
	}
	for _, tc := range refused {
		_, err := Parse(c12Minimal(tc.modelType, 4, tc.extra))
		if err == nil || !strings.Contains(err.Error(), tc.want) {
			t.Errorf("%s: Parse error = %v, want it to contain %q", tc.name, err, tc.want)
		}
	}
}
