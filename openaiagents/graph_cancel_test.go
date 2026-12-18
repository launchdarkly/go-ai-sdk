package openaiagents

import (
	"context"
	"errors"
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

func spanAttrs(s sdktrace.ReadOnlySpan) map[string]any {
	m := map[string]any{}
	for _, a := range s.Attributes() {
		m[string(a.Key)] = a.Value.AsInterface()
	}
	return m
}

// A native node whose second turn fails after its first reported usage
// sends that node's tokens beside its error, and its spans and the graph
// span carry the API error's class name and status.
func TestToOpenAIAgentsNodeFailureSendsSpentTokens(t *testing.T) {
	ld := twoNode(nil)
	installClient(t, ld)
	exp := tracer(t)
	_, c := fakeClient(t, toolResp("r1", "lookup", "{}"), "STATUS400")
	var calls []string
	if _, err := must(ToOpenAIAgents(resolve(t, ld, "g"), &NativeGraphOptions{Context: user, ToolHandlers: handlersFor(&calls), Handler: Options{Client: c}})).Invoke(bg, "q"); err == nil {
		t.Fatal("want error")
	}
	if got := nodeValues(ld, "$ld:ai:tokens:total", "triage"); len(got) != 1 || got[0] != 2 {
		t.Errorf("triage tokens:total = %v, want [2]", got)
	}
	if n := len(ld.events("$ld:ai:graph:invocation_failure")); n != 1 {
		t.Errorf("invocation_failure = %d, want 1", n)
	}
	g := spansByName(exp)[kitbase.GraphSpanName]
	if len(g) != 1 || spanAttrs(g[0])["error.type"] != "BadRequestError" || spanAttrs(g[0])["http.response.status_code"] != int64(400) {
		t.Errorf("graph span = %v", spanAttrs(g[0]))
	}
	for _, s := range spansByName(exp)["chat triage-model"] {
		if s.Status().Code == codes.Error && spanAttrs(s)["error.type"] != "BadRequestError" {
			t.Errorf("failed chat span error.type = %v", spanAttrs(s)["error.type"])
		}
	}
}

// A node whose context is cancelled mid-run is a cancelled failure.
func TestToOpenAIAgentsCancelledNode(t *testing.T) {
	ld := twoNode(nil)
	installClient(t, ld)
	exp := tracer(t)
	_, c := fakeClient(t, toolResp("r1", "lookup", "{}"), textResp("never", 1, 1))
	ctx, cancel := context.WithCancel(bg)
	defer cancel()
	handlers := map[string]aiserver.ToolHandler{"lookup": aiserver.ToolFunc(func(context.Context, map[string]any) (any, error) { cancel(); return "ok", nil })}
	_, err := must(ToOpenAIAgents(resolve(t, ld, "g"), &NativeGraphOptions{Context: user, ToolHandlers: handlers, Handler: Options{Client: c}})).Invoke(ctx, "q")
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
		if s.Status().Code == codes.Error && (spanAttrs(s)["error.type"] != "cancelled" || spanAttrs(s)["launchdarkly.run.cancelled"] != true) {
			t.Errorf("%s ended ERROR without the cancelled labels: %v", s.Name(), spanAttrs(s))
		}
	}
}
