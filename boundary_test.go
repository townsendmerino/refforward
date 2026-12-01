package refforward_test

import (
	"go/parser"
	"go/token"
	"io/fs"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"testing"
)

const modulePath = "github.com/townsendmerino/refforward"

// TestBoundaryGuard enforces rule 5: go.mod must stay dependency-free and every
// non-test .go file may import only the Go standard library or this module.
func TestBoundaryGuard(t *testing.T) {
	t.Parallel()

	goModRaw, err := os.ReadFile("go.mod")
	if err != nil {
		t.Fatalf("read go.mod: %v", err)
	}
	for line := range strings.SplitSeq(string(goModRaw), "\n") {
		trimmed := strings.TrimSpace(line)
		if trimmed == "" || strings.HasPrefix(trimmed, "//") {
			continue
		}
		if strings.HasPrefix(trimmed, "require") {
			t.Errorf("go.mod must have no require directives, found: %q", trimmed)
		}
	}

	fset := token.NewFileSet()
	checked := 0
	err = filepath.WalkDir(".", func(path string, d fs.DirEntry, walkErr error) error {
		if walkErr != nil {
			return walkErr
		}
		if d.IsDir() {
			name := d.Name()
			if name == ".git" || name == "testdata" {
				return filepath.SkipDir
			}
			return nil
		}
		name := d.Name()
		if !strings.HasSuffix(name, ".go") || strings.HasSuffix(name, "_test.go") {
			return nil
		}

		checked++
		file, err := parser.ParseFile(fset, path, nil, parser.ImportsOnly)
		if err != nil {
			t.Errorf("parse %s: %v", path, err)
			return nil
		}
		for _, imp := range file.Imports {
			impPath, err := strconv.Unquote(imp.Path.Value)
			if err != nil {
				t.Errorf("%s: unquote import %s: %v", path, imp.Path.Value, err)
				continue
			}
			if !isAllowedImport(impPath) {
				t.Errorf("%s imports forbidden package %q (only stdlib and %s are allowed)", path, impPath, modulePath)
			}
		}
		return nil
	})
	if err != nil {
		t.Fatalf("walk module: %v", err)
	}
	if checked == 0 {
		t.Fatalf("boundary guard checked 0 non-test .go files")
	}
}

func isAllowedImport(imp string) bool {
	if imp == modulePath || strings.HasPrefix(imp, modulePath+"/") {
		return true
	}
	if imp == "C" || imp == "" {
		return false
	}
	firstSeg, _, _ := strings.Cut(imp, "/")
	return !strings.Contains(firstSeg, ".")
}
