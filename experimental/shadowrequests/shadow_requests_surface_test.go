package shadowrequests_test

import (
	"go/ast"
	"go/parser"
	"go/token"
	"path/filepath"
	"reflect"
	"slices"
	"strings"
	"testing"

	"github.com/launchdarkly/go-ai-sdk/aiserver"
	"github.com/launchdarkly/go-ai-sdk/experimental/shadowrequests"
)

// shadowSurface is the deprecated shadow requests surface, kept until the
// next major release.
var shadowSurface = []string{"RunShadow", "ShadowAIConfig", "ShadowConfig", "ShadowOptions", "ShadowResult", "ShadowTask", "ShadowVariables"}

// wrapperOnly are the names with no aiserver counterpart: core Config runs
// shadows itself.
var wrapperOnly = []string{"ShadowAIConfig", "ShadowConfig", "ShadowOptions"}

func TestShadowSurfaceIsExactlyTheDocumentedSet(t *testing.T) {
	got := exportedDecls(t, "shadow_requests.go")
	if !slices.Equal(got, shadowSurface) {
		t.Fatalf("shadow requests surface:\n got %v\nwant %v", got, shadowSurface)
	}
	root := exportedDecls(t, coreFiles(t)...)
	for _, name := range shadowSurface {
		if slices.Contains(wrapperOnly, name) == slices.Contains(root, name) {
			t.Errorf("%s: on the aiserver root %v, want %v", name, slices.Contains(root, name), !slices.Contains(wrapperOnly, name))
		}
	}
}

// The task, result and variables types are aliases, so values pass between
// the two packages unchanged.
func TestTypesAreAliasesOfCore(t *testing.T) {
	if reflect.TypeFor[shadowrequests.ShadowTask]() != reflect.TypeFor[aiserver.ShadowTask]() ||
		reflect.TypeFor[shadowrequests.ShadowResult]() != reflect.TypeFor[aiserver.ShadowResult]() ||
		reflect.TypeFor[shadowrequests.ShadowVariables]() != reflect.TypeFor[aiserver.ShadowVariables]() {
		t.Fatal("ShadowTask, ShadowResult and ShadowVariables must alias the aiserver types")
	}
}

// Every exported name is marked deprecated.
func TestEveryNameIsDeprecated(t *testing.T) {
	fset := token.NewFileSet()
	f, err := parser.ParseFile(fset, "shadow_requests.go", nil, parser.ParseComments)
	if err != nil {
		t.Fatal(err)
	}
	for _, d := range f.Decls {
		var name string
		var doc *ast.CommentGroup
		switch d := d.(type) {
		case *ast.FuncDecl:
			name, doc = d.Name.Name, d.Doc
		case *ast.GenDecl:
			if len(d.Specs) != 1 {
				continue
			}
			ts, ok := d.Specs[0].(*ast.TypeSpec)
			if !ok {
				continue
			}
			name, doc = ts.Name.Name, d.Doc
		}
		if ast.IsExported(name) && (doc == nil || !strings.Contains(doc.Text(), "\nDeprecated: ")) {
			t.Errorf("%s has no Deprecated: paragraph", name)
		}
	}
}

// The whole package is shadow requests; a new file's names must be pinned too.
func TestExperimentalSurfaceIsPinned(t *testing.T) {
	all, _ := filepath.Glob("*.go")
	var files []string
	for _, f := range all {
		if !strings.HasSuffix(f, "_test.go") {
			files = append(files, f)
		}
	}
	if got := exportedDecls(t, files...); !slices.Equal(got, shadowSurface) {
		t.Errorf("shadowrequests has unpinned names:\n got %v\nwant %v", got, shadowSurface)
	}
}

func exportedDecls(t *testing.T, files ...string) []string {
	t.Helper()
	fset := token.NewFileSet()
	var out []string
	for _, file := range files {
		f, err := parser.ParseFile(fset, file, nil, 0)
		if err != nil {
			t.Fatal(err)
		}
		for name, obj := range f.Scope.Objects {
			if ast.IsExported(name) && obj.Kind != ast.Bad {
				out = append(out, name)
			}
		}
	}
	slices.Sort(out)
	return out
}

func coreFiles(t *testing.T) []string {
	t.Helper()
	all, _ := filepath.Glob("../../aiserver/*.go")
	var out []string
	for _, f := range all {
		if !strings.HasSuffix(f, "_test.go") {
			out = append(out, f)
		}
	}
	if len(out) == 0 {
		t.Fatal("no core files found")
	}
	return out
}
