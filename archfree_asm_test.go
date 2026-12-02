package refforward_test

import (
	"os"
	"os/exec"
	"regexp"
	"testing"
)

var (
	asmTextSym = regexp.MustCompile(`(?m)^\S+ STEXT `)
	asmFused   = regexp.MustCompile(`(?m)^.*\((\S+\.go:\d+)\)\s+(FN?M(?:ADD|SUB)[SD])\b.*$`)
)

// TestNoFusedMultiplyAddOnArm64 compiles the module for arm64 and fails on any
// fused multiply-add the compiler emits. Go may fuse a product with an addition
// across statements (t := a*b; s += t), which the syntactic check in
// TestArchFreeMathGuards cannot see; only an explicit float64(...) conversion on
// the product forbids it.
func TestNoFusedMultiplyAddOnArm64(t *testing.T) {
	t.Parallel()
	cmd := exec.Command("go", "build", "-gcflags=-S", "./...")
	cmd.Env = append(os.Environ(), "GOOS=linux", "GOARCH=arm64", "CGO_ENABLED=0")
	out, err := cmd.CombinedOutput()
	if err != nil {
		t.Fatalf("go build for arm64: %v\n%s", err, out[max(0, len(out)-2000):])
	}
	if !asmTextSym.Match(out) {
		t.Fatal("compiler printed no assembly, so nothing was checked")
	}
	for _, m := range asmFused.FindAllSubmatch(out, -1) {
		t.Errorf("%s: compiler fused a product into %s; wrap the product in float64(...)", m[1], m[2])
	}
}
