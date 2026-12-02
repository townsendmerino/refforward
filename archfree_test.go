package refforward_test

import (
	"fmt"
	"go/ast"
	"go/build"
	"go/importer"
	"go/parser"
	"go/token"
	"go/types"
	"io/fs"
	"path/filepath"
	"slices"
	"strings"
	"testing"
)

// exactMathFuncs lists the Go standard library math functions whose results are
// exact (bit manipulations, IEEE-754 classifications, integer-valued rounding,
// and correctly rounded square root) and therefore bit-identical across
// architectures. Every non-exact transcendental function must go through
// internal/fmath.
var exactMathFuncs = map[string]bool{
	"Abs":             true,
	"Ceil":            true,
	"Copysign":        true,
	"Float32bits":     true,
	"Float32frombits": true,
	"Float64bits":     true,
	"Float64frombits": true,
	"Floor":           true,
	"Frexp":           true,
	"Inf":             true,
	"IsInf":           true,
	"IsNaN":           true,
	"Ldexp":           true,
	"Modf":            true,
	"NaN":             true,
	"Signbit":         true,
	"Sqrt":            true,
	"Trunc":           true,
}

type checkedPackage struct {
	importPath string
	dir        string
	files      []*ast.File
	info       *types.Info
}

// moduleLoader parses and type-checks all non-test packages in this module
// using only the Go standard library (go/parser, go/types, go/importer).
type moduleLoader struct {
	fset     *token.FileSet
	stdImp   types.Importer
	pkgs     map[string]*types.Package
	checked  map[string]*checkedPackage
	checking map[string]bool
}

func newModuleLoader() *moduleLoader {
	fset := token.NewFileSet()
	return &moduleLoader{
		fset:     fset,
		stdImp:   importer.ForCompiler(fset, "source", nil),
		pkgs:     make(map[string]*types.Package),
		checked:  make(map[string]*checkedPackage),
		checking: make(map[string]bool),
	}
}

func (l *moduleLoader) Import(path string) (*types.Package, error) {
	if pkg, ok := l.pkgs[path]; ok {
		return pkg, nil
	}
	if rest, ok := strings.CutPrefix(path, modulePath+"/"); ok {
		cp, err := l.loadDir(filepath.FromSlash(rest), path)
		if err != nil {
			return nil, err
		}
		return l.pkgs[cp.importPath], nil
	}
	pkg, err := l.stdImp.Import(path)
	if err != nil {
		return nil, err
	}
	l.pkgs[path] = pkg
	return pkg, nil
}

func (l *moduleLoader) loadDir(dir, importPath string) (*checkedPackage, error) {
	if cp, ok := l.checked[importPath]; ok {
		return cp, nil
	}
	if l.checking[importPath] {
		return nil, fmt.Errorf("import cycle involving %s", importPath)
	}
	l.checking[importPath] = true
	defer delete(l.checking, importPath)

	bpkg, err := build.Default.ImportDir(dir, 0)
	if err != nil {
		return nil, fmt.Errorf("import dir %s: %w", dir, err)
	}
	files := make([]*ast.File, 0, len(bpkg.GoFiles))
	for _, name := range bpkg.GoFiles {
		full := filepath.Join(dir, name)
		f, err := parser.ParseFile(l.fset, full, nil, 0)
		if err != nil {
			return nil, fmt.Errorf("parse %s: %w", full, err)
		}
		files = append(files, f)
	}

	info := &types.Info{
		Types: make(map[ast.Expr]types.TypeAndValue),
		Uses:  make(map[*ast.Ident]types.Object),
	}
	conf := types.Config{
		Importer: l,
	}
	tpkg, err := conf.Check(importPath, l.fset, files, info)
	if err != nil {
		return nil, fmt.Errorf("type-check %s: %w", importPath, err)
	}
	l.pkgs[importPath] = tpkg
	cp := &checkedPackage{
		importPath: importPath,
		dir:        dir,
		files:      files,
		info:       info,
	}
	l.checked[importPath] = cp
	return cp, nil
}

func loadAllModulePackages(t *testing.T) (*token.FileSet, []*checkedPackage) {
	t.Helper()

	var dirs []string
	err := filepath.WalkDir(".", func(path string, d fs.DirEntry, walkErr error) error {
		if walkErr != nil {
			return walkErr
		}
		if !d.IsDir() {
			return nil
		}
		name := d.Name()
		if name == ".git" || name == "testdata" {
			return filepath.SkipDir
		}
		entries, err := osReadGoNonTest(path)
		if err != nil {
			return err
		}
		if len(entries) > 0 {
			dirs = append(dirs, path)
		}
		return nil
	})
	if err != nil {
		t.Fatalf("walk module: %v", err)
	}
	slices.Sort(dirs)
	if len(dirs) == 0 {
		t.Fatal("found 0 non-test packages in module")
	}

	loader := newModuleLoader()
	out := make([]*checkedPackage, 0, len(dirs))
	for _, dir := range dirs {
		impPath := modulePath
		if dir != "." {
			impPath = modulePath + "/" + filepath.ToSlash(dir)
		}
		cp, err := loader.loadDir(dir, impPath)
		if err != nil {
			t.Fatalf("load %s: %v", impPath, err)
		}
		out = append(out, cp)
	}
	return loader.fset, out
}

func osReadGoNonTest(dir string) ([]string, error) {
	bpkg, err := build.Default.ImportDir(dir, build.ImportComment)
	if err != nil {
		if _, noGo := err.(*build.NoGoError); noGo {
			return nil, nil
		}
		return nil, err
	}
	return bpkg.GoFiles, nil
}

// TestArchFreeMathGuards enforces both architecture-independence invariants on
// all non-test Go source files in the module:
//
//  1. No non-test file outside internal/fmath calls a standard-library math
//     function outside exactMathFuncs (internal/fmath is checked too so it
//     cannot accidentally call stdlib transcendentals).
//  2. No non-test file contains a floating-point '*' expression used directly
//     as an operand of '+', '-', '+=' or '-=' (including through parentheses or
//     unary +/-) without an explicit float64(...)/float32(...) conversion to
//     forbid FMA fusion.
func TestArchFreeMathGuards(t *testing.T) {
	t.Parallel()

	fset, pkgs := loadAllModulePackages(t)
	checkedFiles := 0
	for _, cp := range pkgs {
		checkedFiles += len(cp.files)
	}
	if checkedFiles == 0 {
		t.Fatal("arch-free guards checked 0 non-test files")
	}

	t.Run("ExactMathAllowlist", func(t *testing.T) {
		for _, cp := range pkgs {
			for _, file := range cp.files {
				ast.Inspect(file, func(n ast.Node) bool {
					id, ok := n.(*ast.Ident)
					if !ok {
						return true
					}
					obj := cp.info.Uses[id]
					fn, ok := obj.(*types.Func)
					if !ok || fn.Pkg() == nil || fn.Pkg().Path() != "math" {
						return true
					}
					if !exactMathFuncs[fn.Name()] {
						pos := fset.Position(id.Pos())
						t.Errorf("%s: calls non-exact math.%s (use internal/fmath instead)", pos, fn.Name())
					}
					return true
				})
			}
		}
	})

	t.Run("NoUnwrappedFloatProduct", func(t *testing.T) {
		checkOperand := func(cp *checkedPackage, expr ast.Expr, opDesc string) {
			unwrapped := unwrapParensAndUnary(expr)
			mul, ok := unwrapped.(*ast.BinaryExpr)
			if !ok || mul.Op != token.MUL {
				return
			}
			tv, ok := cp.info.Types[mul]
			if !ok || tv.Value != nil || !isFloatType(tv.Type) {
				return
			}
			pos := fset.Position(mul.Pos())
			t.Errorf("%s: floating-point product feeds %s without explicit float64(...)/float32(...) conversion (would allow FMA fusion)", pos, opDesc)
		}

		for _, cp := range pkgs {
			for _, file := range cp.files {
				ast.Inspect(file, func(n ast.Node) bool {
					switch node := n.(type) {
					case *ast.BinaryExpr:
						if node.Op == token.ADD || node.Op == token.SUB {
							checkOperand(cp, node.X, node.Op.String())
							checkOperand(cp, node.Y, node.Op.String())
						}
					case *ast.AssignStmt:
						if node.Tok == token.ADD_ASSIGN || node.Tok == token.SUB_ASSIGN {
							for _, rhs := range node.Rhs {
								checkOperand(cp, rhs, node.Tok.String())
							}
						}
					}
					return true
				})
			}
		}
	})
}

func unwrapParensAndUnary(e ast.Expr) ast.Expr {
	for {
		switch x := e.(type) {
		case *ast.ParenExpr:
			e = x.X
		case *ast.UnaryExpr:
			if x.Op == token.ADD || x.Op == token.SUB {
				e = x.X
				continue
			}
			return e
		default:
			return e
		}
	}
}

func isFloatType(t types.Type) bool {
	if t == nil {
		return false
	}
	basic, ok := t.Underlying().(*types.Basic)
	if !ok {
		return false
	}
	return basic.Info()&types.IsFloat != 0
}
