package claudeagents

import (
	"context"
	"errors"
	"testing"

	"go.opentelemetry.io/otel/codes"

	"github.com/launchdarkly/go-ai-sdk/aiserver"
	"github.com/launchdarkly/go-ai-sdk/internal/kitbase"
)

func nodeMetrics(e *env, event, node string) []float64 {
	var out []float64
	for _, c := range e.ld.events(event) {
		if c.Data["configKey"] == node {
			out = append(out, c.Metric)
		}
	}
	return out
}

// A native graph node that fails after a model turn reported usage sends
// that node's tokens beside its error, and the graph span names the error.
func TestToClaudeAgentsNodeFailureSendsSpentTokens(t *testing.T) {
	e := setup(t, graphFlags(nil), toolResp("mcp__subagents__leaf", `{"input":"sub"}`), "STATUS400")
	if _, err := must(ToClaudeAgents(resolve(t), &AdapterOptions{Handler: e.opts})).Invoke(bg, "q"); err == nil {
		t.Fatal("want error")
	}
	if got := nodeMetrics(e, "$ld:ai:tokens:total", "root"); len(got) != 1 || got[0] != 2 {
		t.Errorf("root tokens:total = %v, want [2]", got)
	}
	if got := nodeMetrics(e, "$ld:ai:tokens:total", "leaf"); len(got) != 0 {
		t.Errorf("leaf failed before any usage, yet sent tokens %v", got)
	}
	if n := len(e.ld.events("$ld:ai:graph:invocation_failure")); n != 1 {
		t.Errorf("invocation_failure = %d, want 1", n)
	}
	g := e.spans(kitbase.GraphSpanName)
	if len(g) != 1 || attrs(g[0])["error.type"] != "BadRequestError" || attrs(g[0])["http.response.status_code"] != "400" {
		t.Errorf("graph span attrs = %v", attrs(g[0]))
	}
}

// A node whose context is cancelled mid-run is a cancelled failure: its
// error and spent tokens are sent and its spans are labelled cancelled.
func TestToClaudeAgentsCancelledNode(t *testing.T) {
	flags := graphFlags(map[string]any{"tools": map[string]any{"stop": map[string]any{"name": "stop", "type": "function", "parameters": map[string]any{}}}})
	e := setup(t, flags, toolResp("stop", `{}`), textResp("never", 1, 1))
	ctx, cancel := context.WithCancel(bg)
	defer cancel()
	stop := aiserver.ToolFunc(func(context.Context, map[string]any) (any, error) { cancel(); return "ok", nil })
	_, err := must(ToClaudeAgents(resolve(t), &AdapterOptions{Handler: e.opts, ToolHandlers: map[string]aiserver.ToolHandler{"stop": stop}})).Invoke(ctx, "q")
	if !errors.Is(err, context.Canceled) {
		t.Fatalf("err = %v, want context.Canceled", err)
	}
	if got := nodeMetrics(e, "$ld:ai:generation:error", "root"); len(got) != 1 {
		t.Errorf("root generation:error = %v, want one", got)
	}
	if got := nodeMetrics(e, "$ld:ai:tokens:total", "root"); len(got) != 1 || got[0] != 2 {
		t.Errorf("root tokens:total = %v, want [2]", got)
	}
	for _, s := range e.exp.GetSpans().Snapshots() {
		if s.Status().Code == codes.Error && (attrs(s)["error.type"] != "cancelled" || attrs(s)["launchdarkly.run.cancelled"] != "true") {
			t.Errorf("%s ended ERROR without the cancelled labels: %v", s.Name(), attrs(s))
		}
	}
	if g := e.spans(kitbase.GraphSpanName); len(g) != 1 || g[0].Status().Code != codes.Error {
		t.Error("graph span not ended ERROR")
	}
}
