// Package fmath provides architecture-independent, FMA-fusion-free ports of the
// Go standard library's pure-Go transcendental functions used by refforward
// (Exp, Log, Sin, Cos, Pow, and Erf).
//
// Every floating-point product feeding an addition or subtraction is wrapped in
// an explicit float64(...) conversion so the compiler rounds the product instead
// of fusing multiply-add instructions across architectures. See docs/plan.md.
package fmath
