package config_test

import (
	"reflect"
	"strings"
	"testing"

	"github.com/townsendmerino/refforward/config"
)

// Released Nemotron-3-Nano and Laguna XS.2 configs carry settings their modeling code does not use.
func TestParseReleasedUnusedSettings(t *testing.T) {
	t.Parallel()
	nemo := `{"model_type":"nemotron_h","vocab_size":64,"hidden_size":32,"num_attention_heads":2,"num_key_value_heads":2,` +
		`"hybrid_override_pattern":"M*","layer_norm_epsilon":1e-5`
	lagunaBase := `{"model_type":"laguna","vocab_size":64,"hidden_size":16,"intermediate_size":32,"num_hidden_layers":2,` +
		`"num_attention_heads":2,"head_dim":8,"num_experts":4,"num_experts_per_tok":2,"layer_types":["full_attention","sliding_attention"],"rope_parameters":{` +
		`"full_attention":{"rope_type":"yarn","rope_theta":500000,"factor":64,"original_max_position_embeddings":4096,"partial_rotary_factor":0.5},` +
		`"sliding_attention":{"rope_type":"default","rope_theta":10000,"partial_rotary_factor":1.0}`

	for name, c := range map[string][2]string{
		"nemotron": {nemo + `}`, nemo + `,"norm_eps":1e-5,"rope_theta":10000,"partial_rotary_factor":1.0}`},
		"laguna":   {lagunaBase + `}}`, lagunaBase + `,"original_max_position_embeddings":4096},"partial_rotary_factor":0.5}`},
	} {
		plain, err := config.Parse([]byte(c[0]))
		if err != nil {
			t.Fatalf("%s base: %v", name, err)
		}
		got, err := config.Parse([]byte(c[1]))
		if err != nil {
			t.Fatalf("%s released settings: %v", name, err)
		}
		if !reflect.DeepEqual(got, plain) {
			t.Errorf("%s: unused settings changed the config:\n%+v\n%+v", name, got, plain)
		}
	}

	for _, c := range []struct{ json, want string }{
		{nemo + `,"norm_eps":1e-6}`, "norm_eps"},
		{nemo + `,"partial_rotary_factor":0.5}`, "partial_rotary_factor"},
		{lagunaBase + `,"original_max_position_embeddings":8192}}`, "original_max_position_embeddings"},
	} {
		if _, err := config.Parse([]byte(c.json)); err == nil || !strings.Contains(err.Error(), c.want) {
			t.Errorf("%s: error = %v, want one naming %s", c.json, err, c.want)
		}
	}
}
