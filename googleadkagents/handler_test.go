package googleadkagents

import (
	"context"
	"errors"
	"reflect"
	"slices"
	"testing"

	"go.opentelemetry.io/otel/codes"
	"go.opentelemetry.io/otel/sdk/trace/tracetest"

	"github.com/launchdarkly/go-ai-sdk/aiserver"
)

func setup(t *testing.T, m *fakeModel) (*aiserver.ProviderHandler, *tracetest.InMemoryExporter) {
	t.Helper()
	exp := tracer(t)
	h, err := newHandler(Options{
		Model:         m,
		RunnerFactory: fakeRunnerFactory(m),
	})
	if err != nil {
		t.Fatal(err)
	}
	return h, exp
}

func TestFactoryMetadata(t *testing.T) {
	m := newFakeModel("test-model", textResponse("ok", 1, 1))
	a, err := newHandler(Options{Model: m, RunnerFactory: fakeRunnerFactory(m)})
	if err != nil {
		t.Fatal(err)
	}
	b, err := newHandler(Options{Model: m, RunnerFactory: fakeRunnerFactory(m), CaptureContent: aiserver.CaptureOn})
	if err != nil {
		t.Fatal(err)
	}
	if a.ProvidesFor != (aiserver.ProvidesFor{Provider: "*", Mode: aiserver.ModeAgent}) || a.ProvidesFor != ProvidesFor {
		t.Errorf("providesFor = %+v", a.ProvidesFor)
	}
	if a.CaptureContent != aiserver.CaptureDefault || b.CaptureContent != aiserver.CaptureOn {
		t.Errorf("captureContent default/passthrough wrong: %v %v", a.CaptureContent, b.CaptureContent)
	}
	if a.Invoke == nil || a.Stream == nil {
		t.Errorf("factory must return callable instances")
	}
}

func TestHappyPathInvoke(t *testing.T) {
	m := newFakeModel("gemini-2.0-flash", textResponse("hello world", 5, 3))
	h, exp := setup(t, m)
	res := invoke(t, h, aiserver.HandlerRequest{
		Config:    cfg(instructions("Be helpful")),
		UserInput: "hi",
	})
	if res.Output != "hello world" {
		t.Errorf("output = %v, want %q", res.Output, "hello world")
	}
	if res.Usage["input_tokens"] != 5.0 || res.Usage["output_tokens"] != 3.0 {
		t.Errorf("usage = %v", res.Usage)
	}
	roots := spansByName(exp)[SpanName]
	if len(roots) != 1 {
		t.Fatalf("want 1 root span, got %d", len(roots))
	}
	root := roots[0]
	a := attrs(root)
	if a["gen_ai.system"] != GenAISystem {
		t.Errorf("gen_ai.system = %q, want %q", a["gen_ai.system"], GenAISystem)
	}
	if a["gen_ai.operation.name"] != SpanName {
		t.Errorf("gen_ai.operation.name = %q", a["gen_ai.operation.name"])
	}
	if root.Status().Code != codes.Ok {
		t.Errorf("status = %v", root.Status())
	}
}

func TestStreamingDone(t *testing.T) {
	m := newFakeModel("gemini-2.0-flash", textResponse("done", 10, 3))
	h, _ := setup(t, m)
	evs, err := collect(t, h, aiserver.HandlerRequest{
		Config:    cfg(instructions("Be terse")),
		UserInput: "hi",
	})
	if err != nil {
		t.Fatal(err)
	}
	var chunks []string
	var done *aiserver.HandlerStreamEvent
	for i := range evs {
		if evs[i].Type == aiserver.EventChunk {
			chunks = append(chunks, evs[i].Text)
		} else if evs[i].Type == aiserver.EventDone {
			done = &evs[i]
		}
	}
	if done == nil {
		t.Fatal("no done event")
	}
	if done.Output == nil || *done.Output == "" {
		t.Error("done.output must be set")
	}
	if done.Usage == nil || done.Usage["input_tokens"] != 10.0 {
		t.Errorf("done.usage = %v", done.Usage)
	}
}

func TestStreamAbandon(t *testing.T) {
	m := newFakeModel("gemini-2.0-flash", textResponse("some text", 1, 1))
	h, exp := setup(t, m)
	for range h.Stream(bg, aiserver.HandlerRequest{Config: cfg(nil)}) {
		break
	}
	spans := exp.GetSpans().Snapshots()
	for _, s := range spans {
		if s.Name() == SpanName {
			a := attrs(s)
			if a["launchdarkly.stream.abandoned"] != "true" {
				t.Errorf("root span not marked abandoned: %v", a)
			}
		}
	}
}

func TestServingProviderMapping(t *testing.T) {
	for _, tc := range []struct {
		provider, want string
	}{
		{"", "gcp.gemini"},
		{"Google", "gcp.gemini"},
		{"Gemini", "gcp.gemini"},
		{"Vertex", "gcp.gemini"},
		{"Bedrock", "aws.bedrock"},
		{"bedrock", "aws.bedrock"},
		{"Anthropic", "anthropic"},
		{"OpenAI", "openai"},
	} {
		t.Run(tc.provider+"->"+tc.want, func(t *testing.T) {
			got := servingProvider(tc.provider)
			if got != tc.want {
				t.Errorf("servingProvider(%q) = %q, want %q", tc.provider, got, tc.want)
			}
		})
	}
}

func TestVertexValidation(t *testing.T) {
	t.Run("missing project+location", func(t *testing.T) {
		t.Setenv("GOOGLE_CLOUD_PROJECT", "")
		t.Setenv("GOOGLE_CLOUD_LOCATION", "")
		_, err := newHandler(Options{UseVertexAI: true})
		if !errors.Is(err, ErrVertexMissingProject) {
			t.Errorf("err = %v, want ErrVertexMissingProject", err)
		}
	})

	t.Run("API key with Vertex", func(t *testing.T) {
		_, err := newHandler(Options{UseVertexAI: true, APIKey: "key", Project: "p", Location: "l"})
		if !errors.Is(err, ErrVertexAPIKey) {
			t.Errorf("err = %v, want ErrVertexAPIKey", err)
		}
	})

	t.Run("env fallback", func(t *testing.T) {
		t.Setenv("GOOGLE_CLOUD_PROJECT", "env-proj")
		t.Setenv("GOOGLE_CLOUD_LOCATION", "env-loc")
		m := newFakeModel("test", textResponse("ok", 1, 1))
		h, err := newHandler(Options{UseVertexAI: true, Model: m, RunnerFactory: fakeRunnerFactory(m)})
		if err != nil {
			t.Fatal(err)
		}
		if h == nil {
			t.Error("handler must not be nil")
		}
	})
}

func TestNonGeminiNoModel(t *testing.T) {
	m := newFakeModel("test", textResponse("ok", 1, 1))
	h, _ := setup(t, m)
	_ = h

	noModelH, err := newHandler(Options{RunnerFactory: fakeRunnerFactory(nil)})
	if err != nil {
		t.Fatal(err)
	}
	_, err = noModelH.Invoke(bg, aiserver.HandlerRequest{
		Config: cfg(func(c *aiserver.AiConfig) {
			c.Provider.Name = "Anthropic"
			c.Model.Name = "claude-3"
		}),
	})
	if !errors.Is(err, ErrNonGeminiNoModel) {
		t.Errorf("err = %v, want ErrNonGeminiNoModel", err)
	}
}

func TestNativeToolSkipWarning(t *testing.T) {
	config := cfg(func(c *aiserver.AiConfig) {
		c.Tools = map[string]aiserver.Tool{
			"search": funcTool("search", nil),
		}
	})
	tools := buildTools(config, map[string]aiserver.ToolHandler{
		"search": &aiserver.NativeTool{ToolName: "unknown_builtin"},
	})
	if len(tools) != 0 {
		t.Errorf("unknown NativeTool should be skipped, got %d tools", len(tools))
	}
}

func TestNativeToolWire(t *testing.T) {
	fn := aiserver.ToolFunc(func(_ context.Context, args map[string]any) (any, error) {
		return "result", nil
	})
	config := cfg(func(c *aiserver.AiConfig) {
		c.Tools = map[string]aiserver.Tool{
			"my_tool": funcTool("a tool", map[string]any{"type": "object"}),
		}
	})
	tools := buildTools(config, map[string]aiserver.ToolHandler{
		"my_tool": fn,
	})
	if len(tools) != 1 {
		t.Fatalf("expected 1 tool, got %d", len(tools))
	}
	if tools[0].Name() != "my_tool" {
		t.Errorf("tool name = %q", tools[0].Name())
	}
}

func TestSdkUsage(t *testing.T) {
	ld := &fakeLD{}
	installClient(t, ld)
	m := newFakeModel("test", textResponse("ok", 1, 1))
	_, _ = NewHandler(Options{Model: m, RunnerFactory: fakeRunnerFactory(m)})
	_, _ = NewHandler(Options{Model: m, RunnerFactory: fakeRunnerFactory(m)})
	_, _ = GoogleAdkGraph("g", aiserver.GraphOptions{}, Options{Model: m, RunnerFactory: fakeRunnerFactory(m)})
	ToAdkAgents(nil, nil)
	want := []string{"google-adk-agents.createGoogleAdkAgentsHandler", "google-adk-agents.googleAdkGraph", "google-adk-agents.toAdkAgents"}
	if got := ld.usageHelpers(); !reflect.DeepEqual(got, want) {
		t.Fatalf("usage helpers = %v (want %v)", got, want)
	}
	for _, tr := range ld.events("$ld:ai:sdk:usage") {
		if tr.data["helperPackageName"] != PackageName || tr.data["helperPackageVersion"] != PackageVersion {
			t.Errorf("usage event = %+v", tr)
		}
	}
	var info bool
	for _, tr := range ld.events("$ld:ai:sdk:info") {
		info = info || (tr.data["aiSdkName"] == PackageName && tr.data["aiSdkVersion"] == PackageVersion)
	}
	if !info {
		t.Error("init() must register the package for $ld:ai:sdk:info")
	}
}

func TestProviderError(t *testing.T) {
	m := newFakeModel("gemini-2.0-flash") // no responses
	h, exp := setup(t, m)
	_, err := h.Invoke(bg, aiserver.HandlerRequest{Config: cfg(nil), UserInput: "hi"})
	if err == nil {
		t.Fatal("expected error")
	}
	roots := spansByName(exp)[SpanName]
	if len(roots) != 1 {
		t.Fatalf("want 1 root span, got %d", len(roots))
	}
	if roots[0].Status().Code != codes.Error {
		t.Errorf("status = %v, want Error", roots[0].Status())
	}
}

// --- import anchors for the test file ---
var (
	_ = slices.Contains[[]string]
	_ = reflect.DeepEqual
	_ context.Context
)
