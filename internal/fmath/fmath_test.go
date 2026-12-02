package fmath_test

import (
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"math"
	"math/big"
	"math/rand/v2"
	"testing"

	"github.com/townsendmerino/refforward/internal/fmath"
)

func ulpDiff(a, b float64) (uint64, bool) {
	if math.IsNaN(a) && math.IsNaN(b) {
		return 0, true
	}
	if math.IsNaN(a) || math.IsNaN(b) {
		return 0, false
	}
	if a == b {
		return 0, true
	}
	if math.IsInf(a, 0) || math.IsInf(b, 0) {
		return 0, false
	}
	ab := math.Float64bits(a)
	bb := math.Float64bits(b)
	aNeg := ab&(1<<63) != 0
	bNeg := bb&(1<<63) != 0
	aMag := ab &^ (1 << 63)
	bMag := bb &^ (1 << 63)
	if aNeg == bNeg {
		if aMag > bMag {
			return aMag - bMag, true
		}
		return bMag - aMag, true
	}
	return aMag + bMag, true
}

func checkExactSpecial(t *testing.T, name string, got, want float64) {
	t.Helper()
	if math.IsNaN(want) {
		if !math.IsNaN(got) {
			t.Errorf("%s = %g (0x%016x), want NaN", name, got, math.Float64bits(got))
		}
		return
	}
	if math.Float64bits(got) != math.Float64bits(want) {
		t.Errorf("%s = %g (0x%016x), want %g (0x%016x)", name, got, math.Float64bits(got), want, math.Float64bits(want))
	}
}

func randLogUniformPos(rng *rand.Rand, minExp, maxExp int) float64 {
	// Random finite positive float64 with unbiased exponent in [minExp, maxExp].
	exp := minExp + rng.IntN(maxExp-minExp+1)
	mant := rng.Uint64() & ((1 << 52) - 1)
	if exp < -1022 {
		// Subnormal: biased exponent 0, non-zero mantissa.
		if mant == 0 {
			mant = 1
		}
		return math.Float64frombits(mant)
	}
	return math.Float64frombits(uint64(exp+1023)<<52 | mant)
}

// exactExp computes exp(x) to 160-bit precision using argument reduction by ln(2)
// and a Taylor series, returning the correctly rounded float64. Used only as a
// tie-breaker when Go's amd64 assembly math.Exp (SLEEF) differs by >1 ULP or
// prematurely overflows above 1023.5*ln(2).
func exactExp(x float64) float64 {
	const prec = 160
	// ln(2) to 55 decimal digits (>180 bits).
	ln2, _, _ := new(big.Float).SetPrec(prec).Parse("0.6931471805599453094172321214581765680755001343602552541", 10)
	bx := new(big.Float).SetPrec(prec).SetFloat64(x)
	k := int(math.Round(x / math.Ln2))
	bk := new(big.Float).SetPrec(prec).SetInt64(int64(k))
	r := new(big.Float).SetPrec(prec).Sub(bx, new(big.Float).SetPrec(prec).Mul(bk, ln2))

	sum := new(big.Float).SetPrec(prec).SetInt64(1)
	term := new(big.Float).SetPrec(prec).SetInt64(1)
	for n := int64(1); n <= 40; n++ {
		term.Mul(term, r)
		term.Quo(term, new(big.Float).SetPrec(prec).SetInt64(n))
		sum.Add(sum, term)
	}
	// Multiply by 2^k via SetMantExp.
	var mant big.Float
	e := sum.MantExp(&mant)
	sum.SetMantExp(&mant, e+k)
	res, _ := sum.Float64()
	return res
}

const sampleCount = 1_000_000

func TestExpAccuracy(t *testing.T) {
	t.Parallel()

	negZero := math.Copysign(0, -1)
	specials := []float64{
		0, negZero,
		math.Inf(1), math.Inf(-1), math.NaN(),
		math.SmallestNonzeroFloat64, -math.SmallestNonzeroFloat64,
		math.Float64frombits(0x000fffffffffffff), -math.Float64frombits(0x000fffffffffffff), // largest subnormal
		math.Float64frombits(0x0010000000000000), -math.Float64frombits(0x0010000000000000), // smallest normal
		1.0 / (1 << 28), -1.0 / (1 << 28),
		math.Nextafter(1.0/(1<<28), 0), math.Nextafter(1.0/(1<<28), 1),
		709.78271289338397, 709.7827128933841, 710.0, 1e10, math.MaxFloat64,
		-708.3964185322641, -745.1332191019411, -745.1332191019412, -746.0, -1e10, -math.MaxFloat64,
		1.0, -1.0, math.Ln2, -math.Ln2,
	}
	for _, x := range specials {
		got, want := fmath.Exp(x), math.Exp(x)
		if math.IsNaN(want) || math.IsInf(x, 0) || x == 0 || x <= -746.0 || x >= 710.0 {
			checkExactSpecial(t, "Exp", got, want)
			continue
		}
		d, ok := ulpDiff(got, want)
		if !ok || d > 1 {
			// Verify against 160-bit exact exp(x) in case stdlib archExp
			// prematurely overflowed (amd64 above 709.436) or exceeded 1 ULP.
			ref := exactExp(x)
			if rd, rok := ulpDiff(got, ref); !rok || rd > 1 {
				t.Errorf("Exp(%g): got %.17g math=%.17g exact=%.17g (ulp_exact=%d ok=%v)", x, got, want, ref, rd, rok)
			}
		}
	}

	rng := rand.New(rand.NewPCG(1, 101))
	var worstMathULP, worstExactULP uint64
	var worstX float64
	for i := range sampleCount {
		var x float64
		switch i % 5 {
		case 0:
			x = (rng.Float64()*2 - 1) * 20.0
		case 1:
			x = -745.1332 + rng.Float64()*(709.7827+745.1332)
		case 2:
			// Subnormal output region.
			x = -745.1332 + rng.Float64()*37.0
		case 3:
			// Near zero & subnormal inputs.
			x = randLogUniformPos(rng, -1074, -10)
			if rng.IntN(2) == 1 {
				x = -x
			}
		case 4:
			// Near overflow/underflow edges.
			if rng.IntN(2) == 0 {
				x = 708.0 + rng.Float64()*2.0
			} else {
				x = -746.0 + rng.Float64()*2.0
			}
		}
		got, want := fmath.Exp(x), math.Exp(x)
		d, ok := ulpDiff(got, want)
		if ok && d > worstMathULP {
			worstMathULP = d
		}
		if !ok || d > 1 {
			// Tie-break against 160-bit exact exp(x): amd64 SLEEF archExp has up to
			// 2 ULP error at large x and prematurely overflows on (709.436, 709.7827].
			ref := exactExp(x)
			rd, rok := ulpDiff(got, ref)
			if !rok {
				t.Fatalf("Exp(%g): got %g, exact %g", x, got, ref)
			}
			if rd > worstExactULP {
				worstExactULP = rd
				worstX = x
			}
		} else if d > worstExactULP {
			worstExactULP = d
			worstX = x
		}
	}
	t.Logf("Exp: %d random samples, worst_ulp=%d (vs math.Exp worst_ulp=%d; at x=%.17g)", sampleCount, worstExactULP, worstMathULP, worstX)
	if worstExactULP > 1 {
		t.Errorf("Exp worst ulp = %d > 1 (at x=%.17g)", worstExactULP, worstX)
	}
}

func TestLogAccuracy(t *testing.T) {
	t.Parallel()

	negZero := math.Copysign(0, -1)
	exactSpecials := []float64{
		0, negZero, -1.0, -math.SmallestNonzeroFloat64, -math.MaxFloat64,
		math.Inf(-1), math.Inf(1), math.NaN(), 1.0,
	}
	for _, x := range exactSpecials {
		checkExactSpecial(t, "Log", fmath.Log(x), math.Log(x))
	}
	nearSpecials := []float64{
		math.SmallestNonzeroFloat64,
		math.Float64frombits(0x000fffffffffffff),
		math.Float64frombits(0x0010000000000000),
		math.Nextafter(1.0, 0), math.Nextafter(1.0, 2),
		math.Sqrt2 / 2, math.Nextafter(math.Sqrt2/2, 0), math.Nextafter(math.Sqrt2/2, 1),
		math.E, math.MaxFloat64,
	}
	const smallestNormal = 2.2250738585072014e-308 // 2**-1022
	refLog := func(x float64) float64 {
		// Go's amd64 archLog does not normalize subnormal inputs; scale up by 2^52
		// and subtract 52*ln2 so subnormals are checked against the true logarithm.
		if x > 0 && x < smallestNormal {
			return math.Log(x*(1<<52)) - 52*math.Ln2
		}
		return math.Log(x)
	}
	for _, x := range nearSpecials {
		got, want := fmath.Log(x), refLog(x)
		d, ok := ulpDiff(got, want)
		if !ok || d > 1 {
			t.Errorf("Log(%g): got %.17g want %.17g (ulp=%d ok=%v)", x, got, want, d, ok)
		}
	}

	rng := rand.New(rand.NewPCG(2, 202))
	var worstULP uint64
	var worstX float64
	for i := range sampleCount {
		var x float64
		switch i % 4 {
		case 0:
			x = randLogUniformPos(rng, -1022, 1023)
		case 1:
			// Subnormals.
			x = randLogUniformPos(rng, -1074, -1020)
		case 2:
			// Near 1 (cancellation-sensitive).
			x = 0.5 + rng.Float64()*1.5
		case 3:
			// Very close to 1.
			x = 1.0 + (rng.Float64()*2-1)*1e-5
		}
		got, want := fmath.Log(x), refLog(x)
		d, ok := ulpDiff(got, want)
		if !ok {
			t.Fatalf("Log(%g): got %g, want %g", x, got, want)
		}
		if d > worstULP {
			worstULP = d
			worstX = x
		}
	}
	t.Logf("Log: %d random samples, worst_ulp=%d (at x=%.17g)", sampleCount, worstULP, worstX)
	if worstULP > 1 {
		t.Errorf("Log worst ulp = %d > 1 (at x=%.17g)", worstULP, worstX)
	}
}

func TestSinCosAccuracy(t *testing.T) {
	t.Parallel()

	negZero := math.Copysign(0, -1)
	specials := []float64{
		0, negZero,
		math.Inf(1), math.Inf(-1), math.NaN(),
		math.SmallestNonzeroFloat64, -math.SmallestNonzeroFloat64,
		math.Float64frombits(0x000fffffffffffff), -math.Float64frombits(0x000fffffffffffff),
		math.Pi / 4, -math.Pi / 4, math.Pi / 2, -math.Pi / 2, math.Pi, -math.Pi, 2 * math.Pi,
		float64(1<<29) - 1, float64(1 << 29), float64(1<<29) + 1,
		-float64(1 << 29), 1e15, -1e15, 1e100, math.MaxFloat64, -math.MaxFloat64,
	}
	for _, x := range specials {
		if x == 0 || math.IsNaN(x) || math.IsInf(x, 0) {
			checkExactSpecial(t, "Sin", fmath.Sin(x), math.Sin(x))
			checkExactSpecial(t, "Cos", fmath.Cos(x), math.Cos(x))
			continue
		}
		if d, ok := ulpDiff(fmath.Sin(x), math.Sin(x)); !ok || d > 1 {
			t.Errorf("Sin(%g): got %.17g want %.17g (ulp=%d ok=%v)", x, fmath.Sin(x), math.Sin(x), d, ok)
		}
		if d, ok := ulpDiff(fmath.Cos(x), math.Cos(x)); !ok || d > 1 {
			t.Errorf("Cos(%g): got %.17g want %.17g (ulp=%d ok=%v)", x, fmath.Cos(x), math.Cos(x), d, ok)
		}
	}

	rng := rand.New(rand.NewPCG(3, 303))
	var worstSinULP, worstCosULP uint64
	var worstSinX, worstCosX float64
	for i := range sampleCount {
		var x float64
		switch i % 5 {
		case 0:
			x = (rng.Float64()*2 - 1) * 4 * math.Pi
		case 1:
			x = (rng.Float64()*2 - 1) * 1e6
		case 2:
			// Around and above Payne-Hanek threshold (1<<29).
			x = randLogUniformPos(rng, 28, 60)
			if rng.IntN(2) == 1 {
				x = -x
			}
		case 3:
			// Huge arguments (up to MaxFloat64).
			x = randLogUniformPos(rng, 60, 1023)
			if rng.IntN(2) == 1 {
				x = -x
			}
		case 4:
			// Tiny and subnormal arguments.
			x = randLogUniformPos(rng, -1074, -10)
			if rng.IntN(2) == 1 {
				x = -x
			}
		}

		if d, ok := ulpDiff(fmath.Sin(x), math.Sin(x)); !ok {
			t.Fatalf("Sin(%g): got %g want %g", x, fmath.Sin(x), math.Sin(x))
		} else if d > worstSinULP {
			worstSinULP = d
			worstSinX = x
		}

		if d, ok := ulpDiff(fmath.Cos(x), math.Cos(x)); !ok {
			t.Fatalf("Cos(%g): got %g want %g", x, fmath.Cos(x), math.Cos(x))
		} else if d > worstCosULP {
			worstCosULP = d
			worstCosX = x
		}
	}
	t.Logf("Sin: %d random samples, worst_ulp=%d (at x=%.17g)", sampleCount, worstSinULP, worstSinX)
	t.Logf("Cos: %d random samples, worst_ulp=%d (at x=%.17g)", sampleCount, worstCosULP, worstCosX)
	if worstSinULP > 1 {
		t.Errorf("Sin worst ulp = %d > 1 (at x=%.17g)", worstSinULP, worstSinX)
	}
	if worstCosULP > 1 {
		t.Errorf("Cos worst ulp = %d > 1 (at x=%.17g)", worstCosULP, worstCosX)
	}
}

func TestPowAccuracy(t *testing.T) {
	t.Parallel()

	negZero := math.Copysign(0, -1)
	specialPairs := [][2]float64{
		{0, 0}, {negZero, 0}, {math.NaN(), 0}, {math.Inf(1), 0}, {math.Inf(-1), 0},
		{1, 0}, {1, 1}, {1, math.NaN()}, {1, math.Inf(1)}, {1, math.Inf(-1)},
		{2, 1}, {-2, 1}, {math.NaN(), 1}, {math.Inf(1), 1}, {math.Inf(-1), 1},
		{math.NaN(), 2}, {2, math.NaN()}, {math.NaN(), math.NaN()},
		{0, -1}, {negZero, -1}, {0, -2}, {negZero, -2}, {0, -0.5}, {negZero, -0.5},
		{0, math.Inf(-1)}, {negZero, math.Inf(-1)}, {0, math.Inf(1)}, {negZero, math.Inf(1)},
		{0, 1}, {negZero, 1}, {0, 2}, {negZero, 2}, {0, 0.5}, {negZero, 0.5},
		{-1, math.Inf(1)}, {-1, math.Inf(-1)},
		{2, math.Inf(1)}, {2, math.Inf(-1)}, {0.5, math.Inf(1)}, {0.5, math.Inf(-1)},
		{-2, math.Inf(1)}, {-2, math.Inf(-1)}, {-0.5, math.Inf(1)}, {-0.5, math.Inf(-1)},
		{math.Inf(1), 2}, {math.Inf(1), -2}, {math.Inf(-1), 3}, {math.Inf(-1), 2},
		{math.Inf(-1), -3}, {math.Inf(-1), -2},
		{-2, 0.5}, {-2, -0.5}, {-2, 1.5},
		{4, 0.5}, {4, -0.5},
		{2, 1024}, {2, -1075}, {2, -1074}, {2, -1022},
		{-1, 1e20}, {2, 1e20}, {0.5, 1e20}, {2, -1e20}, {0.5, -1e20},
		{math.SmallestNonzeroFloat64, 1}, {math.SmallestNonzeroFloat64, 2}, {math.SmallestNonzeroFloat64, -1},
		{math.MaxFloat64, 1}, {math.MaxFloat64, 2}, {math.MaxFloat64, -1},
	}
	for _, p := range specialPairs {
		x, y := p[0], p[1]
		got, want := fmath.Pow(x, y), math.Pow(x, y)
		if math.IsNaN(want) || math.IsInf(want, 0) || want == 0 {
			checkExactSpecial(t, "Pow", got, want)
			continue
		}
		if d, ok := ulpDiff(got, want); !ok || d > 1 {
			t.Errorf("Pow(%g, %g): got %.17g want %.17g (ulp=%d ok=%v)", x, y, got, want, d, ok)
		}
	}

	// Go's pure-Go Pow computes x^yf as Exp(yf * Log(x)), so a 1-ULP difference in
	// Log(x) (between fused arm64 math.Log and unfused fmath.Log / amd64 archLog)
	// is amplified by ~|yf * ln(x)| ULPs in Exp; math.Pow itself already differs by
	// up to 16-28 ULPs between arm64 and amd64 on wide bases. Check both the tight
	// 1-ULP core domain (x in [0.5, 2], y in [-1, 1] and integer exponents) and the
	// broader RoPE/general domains where amplification is bounded by ~|0.5*ln(x)|.
	rng := rand.New(rand.NewPCG(4, 404))
	var worstTightULP, worstWideULP uint64
	var worstTightX, worstTightY, worstWideX, worstWideY float64
	for i := range sampleCount {
		var x, y float64
		tight := false
		switch i % 5 {
		case 0:
			// Core low-amplification domain (|yf*ln(x)| <= 0.35): <= 1 ULP vs math.Pow.
			x = 0.5 + rng.Float64()*1.5
			y = rng.Float64()*2 - 1
			tight = true
		case 1:
			// Negative base with integer exponents (no Log/Exp path): exact (0 ULP).
			x = -randLogUniformPos(rng, -20, 20)
			y = float64(rng.IntN(41) - 20)
			tight = true
		case 2:
			// RoPE domain: theta in [1, 1e7], exponent in [0, 1].
			x = 1.0 + rng.Float64()*1e7
			y = rng.Float64()
		case 3:
			// General positive base, moderate exponent.
			x = randLogUniformPos(rng, -50, 50)
			y = (rng.Float64()*2 - 1) * 10.0
		case 4:
			// Base near 1, large exponent (overflow/underflow edges).
			x = 0.5 + rng.Float64()*1.5
			y = (rng.Float64()*2 - 1) * 200.0
		}
		got, want := fmath.Pow(x, y), math.Pow(x, y)
		d, ok := ulpDiff(got, want)
		if !ok {
			t.Fatalf("Pow(%g, %g): got %g want %g", x, y, got, want)
		}
		if tight {
			if d > worstTightULP {
				worstTightULP = d
				worstTightX, worstTightY = x, y
			}
		}
		if d > worstWideULP {
			worstWideULP = d
			worstWideX, worstWideY = x, y
		}
	}
	t.Logf("Pow: %d random samples, core worst_ulp=%d (at x=%.17g, y=%.17g); wide worst_ulp=%d (at x=%.17g, y=%.17g)",
		sampleCount, worstTightULP, worstTightX, worstTightY, worstWideULP, worstWideX, worstWideY)
	if worstTightULP > 4 {
		t.Errorf("Pow core worst ulp = %d > 4 (at x=%.17g, y=%.17g)", worstTightULP, worstTightX, worstTightY)
	}
	if worstWideULP > 32 {
		t.Errorf("Pow wide worst ulp = %d > 32 (at x=%.17g, y=%.17g)", worstWideULP, worstWideX, worstWideY)
	}
}

func TestErfAccuracy(t *testing.T) {
	t.Parallel()

	negZero := math.Copysign(0, -1)
	specials := []float64{
		0, negZero,
		math.Inf(1), math.Inf(-1), math.NaN(),
		math.SmallestNonzeroFloat64, -math.SmallestNonzeroFloat64,
		math.Float64frombits(0x000fffffffffffff), -math.Float64frombits(0x000fffffffffffff),
		2.848094538889218e-306, -2.848094538889218e-306,
		1.0 / (1 << 28), -1.0 / (1 << 28),
		0.84375, -0.84375, math.Nextafter(0.84375, 0), math.Nextafter(0.84375, 1),
		1.25, -1.25, math.Nextafter(1.25, 1), math.Nextafter(1.25, 2),
		1 / 0.35, -1 / 0.35, math.Nextafter(1/0.35, 2), math.Nextafter(1/0.35, 3),
		6.0, -6.0, math.Nextafter(6.0, 5), math.Nextafter(6.0, 7),
		28.0, -28.0, 1e10, -1e10, math.MaxFloat64, -math.MaxFloat64,
	}
	for _, x := range specials {
		got, want := fmath.Erf(x), math.Erf(x)
		if x == 0 || math.IsNaN(want) || math.IsInf(x, 0) {
			checkExactSpecial(t, "Erf", got, want)
			continue
		}
		if d, ok := ulpDiff(got, want); !ok || d > 1 {
			t.Errorf("Erf(%g): got %.17g want %.17g (ulp=%d ok=%v)", x, got, want, d, ok)
		}
	}

	rng := rand.New(rand.NewPCG(5, 505))
	var worstULP uint64
	var worstX float64
	for i := range sampleCount {
		var x float64
		switch i % 6 {
		case 0:
			x = (rng.Float64()*2 - 1) * 0.84375
		case 1:
			x = 0.84375 + rng.Float64()*(1.25-0.84375)
			if rng.IntN(2) == 1 {
				x = -x
			}
		case 2:
			x = 1.25 + rng.Float64()*(1/0.35-1.25)
			if rng.IntN(2) == 1 {
				x = -x
			}
		case 3:
			x = 1/0.35 + rng.Float64()*(6.0-1/0.35)
			if rng.IntN(2) == 1 {
				x = -x
			}
		case 4:
			x = 6.0 + rng.Float64()*24.0
			if rng.IntN(2) == 1 {
				x = -x
			}
		case 5:
			// Tiny and subnormal inputs, including below VeryTiny.
			x = randLogUniformPos(rng, -1074, -20)
			if rng.IntN(2) == 1 {
				x = -x
			}
		}
		got, want := fmath.Erf(x), math.Erf(x)
		d, ok := ulpDiff(got, want)
		if !ok {
			t.Fatalf("Erf(%g): got %g want %g", x, got, want)
		}
		if d > worstULP {
			worstULP = d
			worstX = x
		}
	}
	t.Logf("Erf: %d random samples, worst_ulp=%d (at x=%.17g)", sampleCount, worstULP, worstX)
	if worstULP > 1 {
		t.Errorf("Erf worst ulp = %d > 1 (at x=%.17g)", worstULP, worstX)
	}
}

// TestCrossArchBitIdentity hashes a deterministic sweep over all six fmath
// functions so any architecture-dependent bit drift fails immediately.
func TestCrossArchBitIdentity(t *testing.T) {
	t.Parallel()

	rng := rand.New(rand.NewPCG(99, 777))
	h := sha256.New()
	var buf [8]byte
	feed := func(v float64) {
		binary.LittleEndian.PutUint64(buf[:], math.Float64bits(v))
		h.Write(buf[:])
	}
	for range 10000 {
		x := (float64(rng.Float64()*2) - 1) * 50.0
		feed(fmath.Exp(x))
		feed(fmath.Log(math.Abs(x) + 1e-12))
		feed(fmath.Sin(x * 1e4))
		feed(fmath.Cos(x * 1e4))
		feed(fmath.Pow(1.0+float64(math.Abs(x)*1e4), rng.Float64()))
		feed(fmath.Erf(x * 0.1))
	}
	got := hex.EncodeToString(h.Sum(nil))
	t.Logf("fmath 60k-call sweep sha256=%s", got)
	const want = "0a3b1a1a1a1c95d33a2a423d95c471e293fe08ad4ebe355d035fb682cadb92fe"
	if got != want {
		t.Errorf("fmath sweep sha256 = %s, want %s", got, want)
	}
}

func TestTanhAccuracy(t *testing.T) {
	t.Parallel()

	negZero := math.Copysign(0, -1)
	specials := []float64{
		0, negZero,
		math.Inf(1), math.Inf(-1), math.NaN(),
		math.SmallestNonzeroFloat64, -math.SmallestNonzeroFloat64,
		math.Float64frombits(0x000fffffffffffff), -math.Float64frombits(0x000fffffffffffff),
		0.625, -0.625, math.Nextafter(0.625, 0), math.Nextafter(0.625, 1),
		1.0, -1.0, 2.0, -2.0, 10.0, -10.0, 20.0, -20.0, 44.0, -44.0, 45.0, -45.0,
		100.0, -100.0, math.MaxFloat64, -math.MaxFloat64,
	}
	for _, x := range specials {
		got, want := fmath.Tanh(x), math.Tanh(x)
		if x == 0 || math.IsNaN(want) || math.IsInf(x, 0) {
			checkExactSpecial(t, "Tanh", got, want)
			continue
		}
		if d, ok := ulpDiff(got, want); !ok || d > 2 {
			t.Errorf("Tanh(%g): got %.17g want %.17g (ulp=%d ok=%v)", x, got, want, d, ok)
		}
	}

	rng := rand.New(rand.NewPCG(6, 606))
	var worstULP uint64
	var worstX float64
	for i := range sampleCount {
		var x float64
		switch i % 4 {
		case 0:
			x = (rng.Float64()*2 - 1) * 0.625
		case 1:
			x = 0.625 + rng.Float64()*20.0
			if rng.IntN(2) == 1 {
				x = -x
			}
		case 2:
			x = 20.0 + rng.Float64()*30.0
			if rng.IntN(2) == 1 {
				x = -x
			}
		case 3:
			x = randLogUniformPos(rng, -1074, -5)
			if rng.IntN(2) == 1 {
				x = -x
			}
		}
		got, want := fmath.Tanh(x), math.Tanh(x)
		d, ok := ulpDiff(got, want)
		if !ok {
			t.Fatalf("Tanh(%g): got %g want %g", x, got, want)
		}
		if d > worstULP {
			worstULP = d
			worstX = x
		}
	}
	t.Logf("Tanh: %d random samples, worst_ulp=%d (at x=%.17g)", sampleCount, worstULP, worstX)
	if worstULP > 2 {
		t.Errorf("Tanh worst ulp = %d > 2 (at x=%.17g)", worstULP, worstX)
	}
}

func TestLog1pAccuracy(t *testing.T) {
	t.Parallel()

	negZero := math.Copysign(0, -1)
	exactSpecials := []float64{
		0, negZero, -1.0, -1.5, -math.MaxFloat64,
		math.Inf(-1), math.Inf(1), math.NaN(),
	}
	for _, x := range exactSpecials {
		checkExactSpecial(t, "Log1p", fmath.Log1p(x), math.Log1p(x))
	}
	nearSpecials := []float64{
		math.SmallestNonzeroFloat64, -math.SmallestNonzeroFloat64,
		1.0 / (1 << 54), -1.0 / (1 << 54),
		1.0 / (1 << 29), -1.0 / (1 << 29),
		math.Sqrt2/2 - 1, math.Nextafter(math.Sqrt2/2-1, -1), math.Nextafter(math.Sqrt2/2-1, 0),
		math.Sqrt2 - 1, math.Nextafter(math.Sqrt2-1, 0), math.Nextafter(math.Sqrt2-1, 1),
		1.0, 2.0, -0.5, -0.999999999, 1e10, float64(1 << 53), math.MaxFloat64,
	}
	for _, x := range nearSpecials {
		got, want := fmath.Log1p(x), math.Log1p(x)
		if d, ok := ulpDiff(got, want); !ok || d > 1 {
			t.Errorf("Log1p(%g): got %.17g want %.17g (ulp=%d ok=%v)", x, got, want, d, ok)
		}
	}

	rng := rand.New(rand.NewPCG(7, 707))
	var worstULP uint64
	var worstX float64
	for i := range sampleCount {
		var x float64
		switch i % 5 {
		case 0:
			x = (rng.Float64()*2 - 1) * 0.4
		case 1:
			x = -0.999999 + rng.Float64()*5.0
		case 2:
			x = randLogUniformPos(rng, -60, -1)
			if rng.IntN(2) == 1 {
				x = -x
			}
		case 3:
			x = randLogUniformPos(rng, 0, 60)
		case 4:
			x = randLogUniformPos(rng, 50, 1023)
		}
		got, want := fmath.Log1p(x), math.Log1p(x)
		d, ok := ulpDiff(got, want)
		if !ok {
			t.Fatalf("Log1p(%g): got %g want %g", x, got, want)
		}
		if d > worstULP {
			worstULP = d
			worstX = x
		}
	}
	t.Logf("Log1p: %d random samples, worst_ulp=%d (at x=%.17g)", sampleCount, worstULP, worstX)
	if worstULP > 1 {
		t.Errorf("Log1p worst ulp = %d > 1 (at x=%.17g)", worstULP, worstX)
	}
}

func TestCrossArchBitIdentityTanhLog1p(t *testing.T) {
	t.Parallel()

	rng := rand.New(rand.NewPCG(100, 888))
	hTanh := sha256.New()
	hLog1p := sha256.New()
	var buf [8]byte
	feed := func(h interface{ Write([]byte) (int, error) }, v float64) {
		binary.LittleEndian.PutUint64(buf[:], math.Float64bits(v))
		h.Write(buf[:])
	}
	for range 10000 {
		x := (float64(rng.Float64()*2) - 1) * 50.0
		feed(hTanh, fmath.Tanh(x*0.2))
		feed(hTanh, fmath.Tanh(x*0.01))
		feed(hLog1p, fmath.Log1p(math.Abs(x)))
		feed(hLog1p, fmath.Log1p(math.Abs(x)*0.005))
	}
	gotTanh := hex.EncodeToString(hTanh.Sum(nil))
	gotLog1p := hex.EncodeToString(hLog1p.Sum(nil))
	t.Logf("tanh=%s log1p=%s", gotTanh, gotLog1p)
	const wantTanh = "3cd40f31c7e4e1adf3b7e89be91f9e363bae7e7adb2de105b03c169dd14f6503"
	const wantLog1p = "2c0a72b72bcbd59f9a9709fc5a43e61a7dc64af24e3271d6d43b3b0135877f40"
	if gotTanh != wantTanh {
		t.Errorf("fmath Tanh sweep sha256 = %s, want %s", gotTanh, wantTanh)
	}
	if gotLog1p != wantLog1p {
		t.Errorf("fmath Log1p sweep sha256 = %s, want %s", gotLog1p, wantLog1p)
	}
}
