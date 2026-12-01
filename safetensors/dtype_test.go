package safetensors

import (
	"math"
	"testing"
)

func TestBF16ToFloat64(t *testing.T) {
	t.Parallel()
	cases := []struct {
		name string
		bits uint16
		want float64
		neg0 bool
		nan  bool
	}{
		{"+0", 0x0000, 0, false, false},
		{"-0", 0x8000, 0, true, false},
		{"+1", 0x3f80, 1.0, false, false},
		{"-1", 0xbf80, -1.0, false, false},
		{"1.5", 0x3fc0, 1.5, false, false},
		{"-2", 0xc000, -2.0, false, false},
		{"pi_approx", 0x4049, 3.140625, false, false},
		{"min_normal", 0x0080, math.Ldexp(1, -126), false, false},
		{"max_normal", 0x7f7f, math.Ldexp(255, 120), false, false},
		{"max_subnormal", 0x007f, math.Ldexp(127, -133), false, false},
		{"min_pos_subnormal", 0x0001, math.Ldexp(1, -133), false, false},
		{"min_neg_subnormal", 0x8001, -math.Ldexp(1, -133), false, false},
		{"+Inf", 0x7f80, math.Inf(1), false, false},
		{"-Inf", 0xff80, math.Inf(-1), false, false},
		{"qNaN", 0x7fc0, 0, false, true},
		{"sNaN", 0x7f81, 0, false, true},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			got := BF16ToFloat64(tc.bits)
			if tc.nan {
				if !math.IsNaN(got) {
					t.Fatalf("BF16ToFloat64(0x%04x) = %v, want NaN", tc.bits, got)
				}
				return
			}
			if tc.neg0 {
				if got != 0 || !math.Signbit(got) {
					t.Fatalf("BF16ToFloat64(0x%04x) = %v (signbit=%v), want -0", tc.bits, got, math.Signbit(got))
				}
				return
			}
			if got != tc.want || (tc.want == 0 && math.Signbit(got)) {
				t.Fatalf("BF16ToFloat64(0x%04x) = %g, want %g", tc.bits, got, tc.want)
			}
		})
	}
}

func TestF16ToFloat64(t *testing.T) {
	t.Parallel()
	cases := []struct {
		name string
		bits uint16
		want float64
		neg0 bool
		nan  bool
	}{
		{"+0", 0x0000, 0, false, false},
		{"-0", 0x8000, 0, true, false},
		{"+1", 0x3c00, 1.0, false, false},
		{"-1", 0xbc00, -1.0, false, false},
		{"1.5", 0x3e00, 1.5, false, false},
		{"-2", 0xc000, -2.0, false, false},
		{"0.333251953125", 0x3555, 0.333251953125, false, false},
		{"min_normal", 0x0400, math.Ldexp(1, -14), false, false},
		{"max_normal", 0x7bff, 65504.0, false, false},
		{"max_subnormal", 0x03ff, math.Ldexp(1023, -24), false, false},
		{"min_pos_subnormal", 0x0001, math.Ldexp(1, -24), false, false},
		{"min_neg_subnormal", 0x8001, -math.Ldexp(1, -24), false, false},
		{"+Inf", 0x7c00, math.Inf(1), false, false},
		{"-Inf", 0xfc00, math.Inf(-1), false, false},
		{"qNaN", 0x7e00, 0, false, true},
		{"sNaN", 0x7c01, 0, false, true},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			got := F16ToFloat64(tc.bits)
			if tc.nan {
				if !math.IsNaN(got) {
					t.Fatalf("F16ToFloat64(0x%04x) = %v, want NaN", tc.bits, got)
				}
				return
			}
			if tc.neg0 {
				if got != 0 || !math.Signbit(got) {
					t.Fatalf("F16ToFloat64(0x%04x) = %v (signbit=%v), want -0", tc.bits, got, math.Signbit(got))
				}
				return
			}
			if got != tc.want || (tc.want == 0 && math.Signbit(got)) {
				t.Fatalf("F16ToFloat64(0x%04x) = %g, want %g", tc.bits, got, tc.want)
			}
		})
	}
}
