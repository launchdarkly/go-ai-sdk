package litellmagents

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

// A native node whose second turn fails after its first reported usage sends
// that node's tokens beside its error, and its spans and the graph span carry
// the API error's class name and status.
func TestNativeNodeFailureSendsSpentTokens(t *testing.T) {
	ld := twoNode(nil)
	installClient(t, ld)
	exp := tracer(t)
	_, c := fakeClient(t, toolResp(call{"lookup", "{}"}), "STATUS400")
	var calls []string
	if _, err := adapter(t, resolve(t, "g"), &NativeGraphOptions{Context: user, ToolHandlers: handlersFor(&calls), Handler: Options{Client: c}}).Invoke(bg, "q"); err == nil {
		t.Fatal("want error")
	}
	if got := nodeValues(ld, "$ld:ai:tokens:total", "triage"); len(got) != 1 || got[0] != 2 {
		t.Errorf("triage tokens:total = %v, want [2]", got)
	}
	g := spansByName(exp)[kitbase.GraphSpanName]
	if len(g) != 1 || spanAttrs(g[0])["error.type"] != "BadRequestError" || spanAttrs(g[0])["http.response.status_code"] != int64(400) {
		t.Errorf("graph span = %v", g)
	}
	for _, s := range exp.GetSpans().Snapshots() {
		if s.Status().Code == codes.Error && spanAttrs(s)["error.type"] != "BadRequestError" {
			t.Errorf("%s ended ERROR with error.type = %v", s.Name(), spanAttrs(s)["error.type"])
		}
	}
}

// A node whose context is cancelled mid-run is a cancelled failure.
func TestNativeCancelledNode(t *testing.T) {
	ld := twoNode(nil)
	installClient(t, ld)
	exp := tracer(t)
	_, c := fakeClient(t, toolResp(call{"lookup", "{}"}), textResp("never", 1, 1))
	ctx, cancel := context.WithCancel(bg)
	defer cancel()
	handlers := map[string]aiserver.ToolHandler{"lookup": aiserver.ToolFunc(func(context.Context, map[string]any) (any, error) { cancel(); return "ok", nil })}
	_, err := adapter(t, resolve(t, "g"), &NativeGraphOptions{Context: user, ToolHandlers: handlers, Handler: Options{Client: c}}).Invoke(ctx, "q")
	if !errors.Is(err, context.Canceled) {
		t.Fatalf("err = %v, want context.Canceled", err)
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

// Each entry into a node is its own run: its tool and generation events carry
// one run id, different from the graph's and from the other node's.
func TestNativeNodeEntriesHaveOwnRunIDs(t *testing.T) {
	ld := twoNode(nil)
	installClient(t, ld)
	tracer(t)
	_, c := fakeClient(t,
		toolResp(call{"lookup", "{}"}),
		toolResp(call{"transfer_to_billing", "{}"}),
		toolResp(call{"refund", "{}"}),
		textResp("done", 1, 1))
	var calls []string
	if _, err := adapter(t, resolve(t, "g"), &NativeGraphOptions{Context: user, ToolHandlers: handlersFor(&calls), Handler: Options{Client: c}}).Invoke(bg, "q"); err != nil {
		t.Fatal(err)
	}
	graphRun := ld.events("$ld:ai:graph:invocation_success")[0].data["runId"]
	runOf := func(event, node string) any {
		for _, e := range ld.events(event) {
			if e.data["configKey"] == node {
				return e.data["runId"]
			}
		}
		return nil
	}
	triageTool, triageGen := runOf("$ld:ai:tool_call", "triage"), runOf("$ld:ai:generation:success", "triage")
	billingTool, billingGen := runOf("$ld:ai:tool_call", "billing"), runOf("$ld:ai:generation:success", "billing")
	if triageTool == nil || billingTool == nil {
		t.Fatalf("tool_call run ids = %v, %v", triageTool, billingTool)
	}
	if triageTool != triageGen || billingTool != billingGen {
		t.Errorf("tool vs generation run ids: triage %v/%v billing %v/%v", triageTool, triageGen, billingTool, billingGen)
	}
	if triageTool == graphRun || billingTool == graphRun || triageTool == billingTool {
		t.Errorf("run ids not per entry: graph %v triage %v billing %v", graphRun, triageTool, billingTool)
	}
}

// A consumer that panics in its loop body is the consumer stopping: the run's
// spans end abandoned, not as a handler panic.
func TestStreamConsumerPanicAbandonsSpans(t *testing.T) {
	h, _, exp := setup(t, sse([]string{"a", "b"}, 1, 1))
	func() {
		defer func() {
			if p := recover(); p != "consumer blew up" {
				t.Errorf("panic = %v", p)
			}
		}()
		for ev := range h.Stream(bg, aiserver.HandlerRequest{Config: cfg(nil), UserInput: "hi"}) {
			if ev.Type == aiserver.EventChunk {
				panic("consumer blew up")
			}
		}
	}()
	spans := exp.GetSpans().Snapshots()
	if len(spans) == 0 {
		t.Fatal("no spans ended")
	}
	for _, s := range spans {
		if attrs(s)["launchdarkly.stream.abandoned"] != "true" {
			t.Errorf("%s not marked abandoned: %v", s.Name(), attrs(s))
		}
	}
}
