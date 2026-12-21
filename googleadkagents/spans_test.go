package googleadkagents

import (
	"context"
	"os"
	"sync"
	"testing"

	"github.com/launchdarkly/go-sdk-common/v3/ldcontext"
	"go.opentelemetry.io/otel"
	sdktrace "go.opentelemetry.io/otel/sdk/trace"
	"go.opentelemetry.io/otel/sdk/trace/tracetest"

	"github.com/launchdarkly/go-ai-sdk/aiserver"
	"github.com/launchdarkly/go-ai-sdk/internal/kitbase"
)

const adkScope = "gcp.vertex.agent"

// ADK reads its tracer from the global provider once, so it stays bound to
// whichever provider was installed first in the process. TestMain installs
// this router first; each test points it at its own exporter.
type spanRouter struct {
	mu   sync.RWMutex
	next sdktrace.SpanProcessor
}

func (r *spanRouter) get() sdktrace.SpanProcessor {
	r.mu.RLock()
	defer r.mu.RUnlock()
	return r.next
}

func (r *spanRouter) OnStart(ctx context.Context, s sdktrace.ReadWriteSpan) {
	if n := r.get(); n != nil {
		n.OnStart(ctx, s)
	}
}

func (r *spanRouter) OnEnd(s sdktrace.ReadOnlySpan) {
	if n := r.get(); n != nil {
		n.OnEnd(s)
	}
}
func (r *spanRouter) Shutdown(context.Context) error   { return nil }
func (r *spanRouter) ForceFlush(context.Context) error { return nil }

var (
	router   = &spanRouter{}
	routerTP *sdktrace.TracerProvider
)

func TestMain(m *testing.M) {
	routerTP = sdktrace.NewTracerProvider(
		sdktrace.WithSpanProcessor(aiserver.ConversationIDSpanProcessor{}),
		sdktrace.WithSpanProcessor(kitbase.NewScopeFilter(router)),
	)
	otel.SetTracerProvider(routerTP)
	os.Exit(m.Run())
}

// filteredTracer routes spans to an in-memory exporter behind the same
// scope filter the SDK's own tracer provider uses.
func filteredTracer(t *testing.T) *tracetest.InMemoryExporter {
	t.Helper()
	exp := tracetest.NewInMemoryExporter()
	router.mu.Lock()
	router.next = sdktrace.NewSimpleSpanProcessor(exp)
	router.mu.Unlock()
	otel.SetTracerProvider(routerTP)
	t.Cleanup(func() {
		router.mu.Lock()
		router.next = nil
		router.mu.Unlock()
	})
	return exp
}

func scopeCounts(exp *tracetest.InMemoryExporter) (byName map[string]int, adk int) {
	byName = map[string]int{}
	for _, s := range exp.GetSpans().Snapshots() {
		byName[s.Name()]++
		if s.InstrumentationScope().Name == adkScope {
			adk++
		}
	}
	return
}

func assertOneTree(t *testing.T, exp *tracetest.InMemoryExporter) {
	t.Helper()
	names, adk := scopeCounts(exp)
	if adk != 0 {
		t.Errorf("%d exported spans have scope %s: %v", adk, adkScope, names)
	}
	chatN := 0
	for n, c := range names {
		if len(n) >= 4 && n[:4] == "chat" {
			chatN += c
		}
	}
	if chatN != 2 {
		t.Errorf("want one chat span per model turn (2), got %d: %v", chatN, names)
	}
	if names["execute_tool get_weather"] != 1 {
		t.Errorf("want one execute_tool per call (1), got %v", names)
	}
}

func weatherModel() *fakeModel {
	return newFakeModel("gemini-2.0-flash",
		toolCallResponse("get_weather", `{"city":"Paris"}`),
		textResponse("sunny", 10, 5),
	)
}

func weatherConfig(c *aiserver.AiConfig) {
	c.Tools = map[string]aiserver.Tool{"get_weather": funcTool("weather", map[string]any{"type": "object", "properties": map[string]any{"city": map[string]any{"type": "string"}}})}
}

func weatherHandlers() map[string]aiserver.ToolHandler {
	return map[string]aiserver.ToolHandler{
		"get_weather": aiserver.ToolFunc(func(context.Context, map[string]any) (any, error) { return "sunny", nil }),
	}
}

// The default runner (no RunnerFactory) is the path production uses.
func TestHandlerExportsNoAdkSpans(t *testing.T) {
	exp := filteredTracer(t)
	h, err := NewHandler(Options{Model: weatherModel()})
	if err != nil {
		t.Fatal(err)
	}
	invoke(t, h, aiserver.HandlerRequest{Config: cfg(weatherConfig), UserInput: "weather?", ToolHandlers: weatherHandlers()})
	assertOneTree(t, exp)
}

func TestHandlerStreamExportsNoAdkSpans(t *testing.T) {
	exp := filteredTracer(t)
	h, err := NewHandler(Options{Model: weatherModel()})
	if err != nil {
		t.Fatal(err)
	}
	if _, err := collect(t, h, aiserver.HandlerRequest{Config: cfg(weatherConfig), UserInput: "weather?", ToolHandlers: weatherHandlers()}); err != nil {
		t.Fatal(err)
	}
	assertOneTree(t, exp)
}

func installFiltered(t *testing.T, ld *fakeLD) *tracetest.InMemoryExporter {
	t.Helper()
	_ = aiserver.Shutdown(bg)
	if _, err := aiserver.InitWithClient(bg, ld, aiserver.InitOptions{OTLPEndpoint: "http://127.0.0.1:1/v1/traces"}); err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = aiserver.Shutdown(bg) })
	return filteredTracer(t)
}

// The model-driven graph runs each node through the same handler.
func TestModelGraphExportsNoAdkSpans(t *testing.T) {
	ld := &fakeLD{variations: map[string]map[string]any{
		"g": adkGraphFlag("a", nil),
		"a": adkNode("node a"),
	}}
	exp := installFiltered(t, ld)
	m := newFakeModel("gemini-2.0-flash", textResponse("done", 1, 1))
	g, err := GoogleAdkGraph("g", aiserver.GraphOptions{}, Options{Model: m})
	if err != nil {
		t.Fatal(err)
	}
	if _, err := g.Invoke(bg, "weather?", ldcontext.New("u")); err != nil {
		t.Fatal(err)
	}
	if _, adk := scopeCounts(exp); adk != 0 {
		t.Errorf("model graph exported %d spans with scope %s", adk, adkScope)
	}
}

func TestNativeGraphExportsNoAdkSpans(t *testing.T) {
	ld := &fakeLD{variations: map[string]map[string]any{
		"g": adkGraphFlag("a", nil),
		"a": adkNode("node a"),
	}}
	exp := installFiltered(t, ld)
	def := resolve(t, "g")
	m := newFakeModel("gemini-2.0-flash", textResponse("done", 1, 1))
	g := ToAdkAgents(def, &NativeGraphOptions{Context: ldcontext.New("u"), Handler: Options{Model: m}})
	if _, err := g.Invoke(bg, "hi"); err != nil {
		t.Fatal(err)
	}
	names, adk := scopeCounts(exp)
	if adk != 0 {
		t.Errorf("native graph exported %d spans with scope %s: %v", adk, adkScope, names)
	}
}

// Spans of the same scope started outside a handler run are the caller's own
// and stay exported.
func TestAdkSpansOutsideRunAreKept(t *testing.T) {
	exp := filteredTracer(t)
	_, sp := otel.Tracer(adkScope).Start(bg, "user_own_span")
	sp.End()
	if names, adk := scopeCounts(exp); adk != 1 {
		t.Errorf("want the caller's own %s span kept, got %v", adkScope, names)
	}
}
