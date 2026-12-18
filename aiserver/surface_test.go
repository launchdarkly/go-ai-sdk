package aiserver

import (
	"go/ast"
	"go/parser"
	"go/token"
	"path/filepath"
	"slices"
	"strings"
	"testing"
)

// rootSurface pins the exported names of the aiserver package root.
// A new or removed root name fails here, so it shows in review.
var rootSurface = []string{
	"AIConfig", "AgentGraph", "AiConfig", "CallOption", "CallOptions", "CaptureDefault", "CaptureOff",
	"CaptureOn", "Compose", "Config", "ConfigArgs", "Configure", "ContentBlock", "ContentCapture",
	"ConversationIDSpanProcessor", "CreateHandler", "ErrConfigDisabled", "ErrConfigNotFound",
	"ErrConfigureLocked", "ErrGraphDisabled", "ErrInvalidProviders", "ErrNoHandler", "ErrNotInitialized", "EventChunk", "EventDone",
	"EventHandoff", "EventNodeDone", "EventNodeStart", "EventType", "GetClient", "Graph", "GraphDefinition",
	"GraphEdge", "GraphNode", "GraphOptions", "GraphResponse", "GraphStreamEvent", "HandlerRequest",
	"HandlerResult", "HandlerStreamEvent", "History", "ImageSource", "InitClient", "InitOptions", "InitWithClient",
	"InputDetails", "InspectConfig", "InspectResult", "InvokeFunc", "JudgeConfiguration", "JudgeRef",
	"JudgeResult", "JudgeRunResult", "JudgeTask", "LDClient", "Message", "Mode", "ModeAgent", "ModeMessages",
	"Model", "NativeGraphRunner", "NativeTool", "NewCallOptions", "NewRegistry", "PackageName",
	"PackageVersion", "ParseTemplate", "Prompt", "ProviderHandler", "ProviderResponse", "ProvidesFor", "Registry",
	"RegistryEntries", "ResolveGraph", "ResolvePrompt", "ResolvePromptArgs", "ResolvedPrompt", "ResolvedSource",
	"ResolvedSourceFallback", "ResolvedSourceLinked", "ResolvedSourceVariation", "RouteResult", "RunJudge", "RunNodeOptions", "RunShadow", "SDKOptions", "SetLogger",
	"ShadowResult", "ShadowTask", "ShadowVariables", "Shutdown", "StreamEvent", "StreamFunc", "TokenUsage", "Tool", "ToolFunc", "ToolHandler",
	"ToolResultString", "Track", "TrackData", "TrackOption", "TraverseVisitor", "VariationMeta", "WithConversationID",
	"WithHistory", "WithVariables",
}

// exportedNames returns the package-level exported names declared in the
// non-test .go files matching glob.
func exportedNames(t *testing.T, glob string) []string {
	t.Helper()
	files, _ := filepath.Glob(glob)
	fset := token.NewFileSet()
	var out []string
	for _, file := range files {
		if strings.HasSuffix(file, "_test.go") {
			continue
		}
		f, err := parser.ParseFile(fset, file, nil, 0)
		if err != nil {
			t.Fatal(err)
		}
		for name := range f.Scope.Objects {
			if ast.IsExported(name) {
				out = append(out, name)
			}
		}
	}
	if len(out) == 0 {
		t.Fatalf("no exported names in %s", glob)
	}
	slices.Sort(out)
	return out
}

func TestRootSurfaceIsPinned(t *testing.T) {
	got := exportedNames(t, "*.go")
	want := slices.Sorted(slices.Values(rootSurface))
	if !slices.Equal(got, want) {
		var added, removed []string
		for _, n := range got {
			if !slices.Contains(want, n) {
				added = append(added, n)
			}
		}
		for _, n := range want {
			if !slices.Contains(got, n) {
				removed = append(removed, n)
			}
		}
		t.Errorf("aiserver root surface changed: added %v, removed %v", added, removed)
	}
}

// promotedShadowNames are the shadow requests names now on the root. The
// deprecated experimental/shadowrequests package keeps them as aliases.
var promotedShadowNames = []string{"RunShadow", "ShadowResult", "ShadowTask", "ShadowVariables"}

// No experimental-only name (the deprecated shadow requests wrappers) leaks
// onto the root.
func TestNoExperimentalNameOnRoot(t *testing.T) {
	root := exportedNames(t, "*.go")
	experimental := exportedNames(t, "../experimental/shadowrequests/*.go")
	for _, must := range []string{"ShadowConfig", "ShadowAIConfig", "ShadowOptions"} {
		if !slices.Contains(experimental, must) {
			t.Fatalf("experimental surface lost %s; the leak check would be vacuous", must)
		}
	}
	for _, n := range experimental {
		if slices.Contains(promotedShadowNames, n) {
			continue
		}
		if slices.Contains(root, n) {
			t.Errorf("experimental name %s is on the aiserver root", n)
		}
	}
}

// Agent Skills is its own package; none of its names is on the root.
func TestNoSkillsNameOnRoot(t *testing.T) {
	root := exportedNames(t, "*.go")
	skills := exportedNames(t, "../skills/*.go")
	for _, must := range []string{"GetSkill", "WriteSkills", "SkillStore"} {
		if !slices.Contains(skills, must) {
			t.Fatalf("skills surface lost %s; the leak check would be vacuous", must)
		}
	}
	for _, n := range skills {
		if slices.Contains(root, n) {
			t.Errorf("skills name %s is on the aiserver root", n)
		}
	}
}

// handlerKitNames are the handler-kit and drift names that are not public
// API. Handler packages reach the kit through internal/handlerkit and
// internal/kitbase; none of these may come back onto the root. Prompt is not
// listed: the root's Prompt is the code-defined prompt ResolvePrompt takes,
// not the kit's composed prompt (internal/handlerkit.Prompt).
var handlerKitNames = []string{
	"BuildJudgeTasks", "BuildJudgeTasksArgs", "CallableTools", "ComposePrompt", "ContentText",
	"ContextIdentity", "ContextToMap", "DefaultOTLPEndpoint", "FormattingInstructions", "GraphSpanName",
	"GraphTopology", "GraphTopologyEdge", "HandlerRun", "HandlerSpanOptions", "ImageURL", "NormalizeMode",
	"OutputFormatInstruction", "ParseAiConfig", "ParseJSONWithPossibleFences", "ParseUsage",
	"RegisterAiSdkPackage", "ReportUsage", "SameHandlerIdentity", "SelectHandler", "SetLDSpanAttributes", "SetLDSpanAttributesFor",
	"SetUsageSpanAttributes", "SpanUsage", "StartHandlerRun", "TracerPrefix", "TrackGraphEvent", "VarLD",
	"VarLDContext", "WildcardProvider", "WithOutputFormat", "WrapToolHandlers",
}

// handlerKitMethods are methods of public types that are not public API.
var handlerKitMethods = []string{
	"GraphDefinition.TrackData", "GraphDefinition.UserContext", "GraphNode.TrackData",
	"NativeTool.Track", "ProvidesFor.IsZero",
}

// exportedMethods returns "Type.Method" for every exported method declared in
// the non-test .go files matching glob.
func exportedMethods(t *testing.T, glob string) []string {
	t.Helper()
	files, _ := filepath.Glob(glob)
	fset := token.NewFileSet()
	var out []string
	for _, file := range files {
		if strings.HasSuffix(file, "_test.go") {
			continue
		}
		f, err := parser.ParseFile(fset, file, nil, 0)
		if err != nil {
			t.Fatal(err)
		}
		for _, d := range f.Decls {
			fd, ok := d.(*ast.FuncDecl)
			if !ok || fd.Recv == nil || !fd.Name.IsExported() {
				continue
			}
			rt := fd.Recv.List[0].Type
			if s, ok := rt.(*ast.StarExpr); ok {
				rt = s.X
			}
			if id, ok := rt.(*ast.Ident); ok {
				out = append(out, id.Name+"."+fd.Name.Name)
			}
		}
	}
	return out
}

func TestNoHandlerKitNameOnRoot(t *testing.T) {
	root := exportedNames(t, "*.go")
	for _, n := range handlerKitNames {
		if slices.Contains(root, n) {
			t.Errorf("handler-kit name %s is on the aiserver root", n)
		}
	}
	methods := exportedMethods(t, "*.go")
	if !slices.Contains(methods, "AIConfig.Invoke") {
		t.Fatal("method listing lost AIConfig.Invoke; the method check would be vacuous")
	}
	for _, m := range handlerKitMethods {
		if slices.Contains(methods, m) {
			t.Errorf("handler-kit method %s is exported from aiserver", m)
		}
	}
}
