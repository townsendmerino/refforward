package safetensors

import "math"

// BF16ToFloat64 converts an IEEE-754 bfloat16 bit pattern to float64.
func BF16ToFloat64(bits uint16) float64 {
	return float64(math.Float32frombits(uint32(bits) << 16))
}

// F16ToFloat64 converts an IEEE-754 binary16 bit pattern to float64.
func F16ToFloat64(bits uint16) float64 {
	sign := uint64(bits>>15) << 63
	exp := (bits >> 10) & 0x1f
	frac := bits & 0x03ff

	switch exp {
	case 0:
		if frac == 0 {
			return math.Float64frombits(sign)
		}
		// Subnormal: value is (-1)^sign * 2^-14 * (frac / 2^10).
		e := -14
		for frac&0x0400 == 0 {
			frac <<= 1
			e--
		}
		f64Exp := uint64(e+1023) << 52
		f64Frac := uint64(frac&0x03ff) << 42
		return math.Float64frombits(sign | f64Exp | f64Frac)
	case 0x1f:
		if frac == 0 {
			return math.Float64frombits(sign | 0x7ff0000000000000)
		}
		// Quiet NaN preserving payload bits.
		return math.Float64frombits(sign | 0x7ff8000000000000 | (uint64(frac) << 42))
	default:
		f64Exp := uint64(int(exp)-15+1023) << 52
		f64Frac := uint64(frac) << 42
		return math.Float64frombits(sign | f64Exp | f64Frac)
	}
}

// F32ToFloat64 converts an IEEE-754 binary32 bit pattern to float64.
func F32ToFloat64(bits uint32) float64 {
	return float64(math.Float32frombits(bits))
}
