package config_test

import (
	"strings"
	"testing"

	"github.com/townsendmerino/refforward/config"
)

// The released Ling-3.0-tiny config carries three settings its modeling code does not use.
func TestParseC8BailingHybridUnusedSettings(t *testing.T) {
	t.Parallel()
	base := `{"model_type":"bailing_hybrid","vocab_size":64,"hidden_size":32,"intermediate_size":64,"num_hidden_layers":4,` +
		`"num_attention_heads":4,"head_dim":8,"layer_group_size":4,"kv_lora_rank":8,"qk_nope_head_dim":4,"qk_rope_head_dim":4,"v_head_dim":8`
	plain, err := config.Parse([]byte(base + `}`))
	if err != nil {
		t.Fatalf("base config: %v", err)
	}
	got, err := config.Parse([]byte(base + `,"use_qk_norm":true,"use_bias":false,"partial_rotary_factor":0.5}`))
	if err != nil {
		t.Fatalf("released settings: %v", err)
	}
	if got.QKNorm != plain.QKNorm || got.RopeTheta != plain.RopeTheta || got.AttentionBias != plain.AttentionBias {
		t.Fatalf("unused settings changed the config: %+v vs %+v", got, plain)
	}
	for extra, want := range map[string]string{
		`,"use_bias":true}`:              "use_bias",
		`,"partial_rotary_factor":0.25}`: "partial_rotary_factor",
	} {
		if _, err := config.Parse([]byte(base + extra)); err == nil || !strings.Contains(err.Error(), want) {
			t.Errorf("%s: error = %v, want one naming %s", extra, err, want)
		}
	}
}
