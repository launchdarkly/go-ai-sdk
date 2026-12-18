package langchainagents

import (
	"context"
	"errors"
	"fmt"
	"testing"

	"go.opentelemetry.io/otel/codes"
	sdktrace "go.opentelemetry.io/otel/sdk/trace"

	"github.com/launchdarkly/go-ai-sdk/aiserver"
	"github.com/launchdarkly/go-ai-sdk/internal/kitbase"
)

func nodeValues(ld *fakeLD, event, node string) []float64 {
	var out []float64
	for _, c := range ld.events(event) {
		if c.data["configKey"] == node {
			out = append(out, c.value)
		}
	}
	return out
}

func lcSpanAttrs(s sdktrace.ReadOnlySpan) map[string]any {
	m := map[string]any{}
	for _, a := range s.Attributes() {
		m[string(a.Key)] = a.Value.AsInterface()
	}
	return m
}

// testStatusError is a model error that exposes its HTTP status.
type testStatusError struct{}

func (testStatusError) Error() string       { return "rate limited" }
func (testStatusError) HTTPStatusCode() int { return 429 }

// A native node whose second turn fails after its first reported usage
// sends that node's tokens beside its error, and the graph span names the
// error and its status.
func TestToLangGraphNodeFailureSendsSpentTokens(t *testing.T) {
	ld := twoNode()
	exp := installClient(t, ld)
	def := resolve("g")
	ld.resetTracks()
	fm := map[string]*fakeModel{"triage": {turns: []scripted{toolTurn("lookup", nil), {err: fmt.Errorf("model: %w", testStatusError{})}}}}
	var calls []string
	if _, err := must(ToLangGraph(def, &NativeGraphOptions{ModelFactory: models(fm), Context: user, ToolHandlers: handlersFor(&calls)})).Invoke(bg, "hi"); err == nil {
		t.Fatal("want error")
	}
	if got := nodeValues(ld, "$ld:ai:tokens:total", "triage"); len(got) != 1 || got[0] != 2 {
		t.Errorf("triage tokens:total = %v, want [2]", got)
	}
	if n := len(ld.events("$ld:ai:graph:invocation_failure")); n != 1 {
		t.Errorf("invocation_failure = %d, want 1", n)
	}
	g := spansByName(exp)[kitbase.GraphSpanName]
	if len(g) != 1 || lcSpanAttrs(g[0])["error.type"] != "testStatusError" || lcSpanAttrs(g[0])["http.response.status_code"] != int64(429) {
		t.Errorf("graph span = %v", lcSpanAttrs(g[0]))
	}
}

// A node whose context is cancelled mid-run is a cancelled failure.
func TestToLangGraphCancelledNode(t *testing.T) {
	ld := twoNode()
	exp := installClient(t, ld)
	def := resolve("g")
	ld.resetTracks()
	ctx, cancel := context.WithCancel(bg)
	defer cancel()
	fm := map[string]*fakeModel{"triage": {turns: []scripted{toolTurn("lookup", nil), {err: fmt.Errorf("model: %w", context.Canceled)}}}}
	handlers := map[string]aiserver.ToolHandler{"lookup": aiserver.ToolFunc(func(context.Context, map[string]any) (any, error) { cancel(); return "ok", nil })}
	_, err := must(ToLangGraph(def, &NativeGraphOptions{ModelFactory: models(fm), Context: user, ToolHandlers: handlers})).Invoke(ctx, "hi")
	if !errors.Is(err, context.Canceled) {
		t.Fatalf("err = %v, want context.Canceled", err)
	}
	if got := nodeValues(ld, "$ld:ai:generation:error", "triage"); len(got) != 1 {
		t.Errorf("triage generation:error = %v, want one", got)
	}
	if got := nodeValues(ld, "$ld:ai:tokens:total", "triage"); len(got) != 1 || got[0] != 2 {
		t.Errorf("triage tokens:total = %v, want [2]", got)
	}
	for _, s := range exp.GetSpans().Snapshots() {
		if s.Status().Code == codes.Error && (lcSpanAttrs(s)["error.type"] != "cancelled" || lcSpanAttrs(s)["launchdarkly.run.cancelled"] != true) {
			t.Errorf("%s ended ERROR without the cancelled labels: %v", s.Name(), lcSpanAttrs(s))
		}
	}
}
