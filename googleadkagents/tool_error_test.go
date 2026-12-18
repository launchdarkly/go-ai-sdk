package googleadkagents

import (
	"context"
	"errors"
	"testing"

	"go.opentelemetry.io/otel/codes"
	sdktrace "go.opentelemetry.io/otel/sdk/trace"
	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/model"
	"google.golang.org/adk/v2/plugin"
	"google.golang.org/adk/v2/session"
	"google.golang.org/adk/v2/tool"

	"github.com/launchdarkly/go-ai-sdk/aiserver"
	"github.com/launchdarkly/go-ai-sdk/internal/handlerkit"
	"github.com/launchdarkly/go-ai-sdk/internal/kitbase"
)

// --- fakeTool satisfies tool.Tool for direct callback testing ---

type fakeTool struct{ name string }

func (f fakeTool) Name() string        { return f.name }
func (f fakeTool) Description() string { return "" }
func (f fakeTool) IsLongRunning() bool { return false }

// suppress unused import warnings
var (
	_ tool.Tool
	_ = model.LLMResponse{}
)

// TestFunctionCallIDFallback verifies the nil-context path: when agent.Context
// is nil, functionCallID falls back to the tool name.
func TestFunctionCallIDFallback(t *testing.T) {
	ft := fakeTool{name: "my_tool"}
	got := functionCallID(nil, ft)
	if got != "my_tool" {
		t.Errorf("functionCallID(nil, tool) = %q, want %q", got, "my_tool")
	}
}

// TestToolSpanKeyedByCallID drives the telemetry plugin callbacks directly
// (beforeTool → afterTool / onToolError) to verify that spans are keyed by
// the call ID, not by tool name. Two concurrent calls to different tools get
// independent spans; afterTool closes the correct one and onToolError marks
// the other as tool_error.
func TestToolSpanKeyedByCallID(t *testing.T) {
	exp := tracer(t)

	c := cfg(nil)
	p := handlerkit.ComposePrompt(aiserver.HandlerRequest{Config: c, UserInput: "q"}, aiserver.ModeAgent)
	run := handlerkit.StartHandlerRun(bg, kitbase.HandlerSpanOptions{
		Tracer: PackageName, Name: SpanName, System: GenAISystem, Operation: SpanName, RequestModel: "test",
	}, aiserver.HandlerRequest{}, p)

	tp := newTelemetryPlugin(c, run, nil)

	toolA := fakeTool{name: "tool_a"}
	toolB := fakeTool{name: "tool_b"}

	// Open both tools before closing either.
	tp.beforeTool(nil, toolA, map[string]any{"x": "1"})
	tp.beforeTool(nil, toolB, map[string]any{"x": "2"})

	// Close tool_b with error first — it should NOT steal tool_a's span.
	boom := errors.New("tool_b failed")
	tp.onToolError(nil, toolB, nil, boom)

	// Close tool_a with success — it should still have its own span.
	tp.afterTool(nil, toolA, nil, map[string]any{"result": "ok"}, nil)

	run.Finish("test", "done")

	// Assert spans.
	spans := exp.GetSpans().Snapshots()
	var toolASpan, toolBSpan sdktrace.ReadOnlySpan
	for _, s := range spans {
		switch s.Name() {
		case "execute_tool tool_a":
			toolASpan = s
		case "execute_tool tool_b":
			toolBSpan = s
		}
	}
	if toolASpan == nil || toolBSpan == nil {
		names := make([]string, len(spans))
		for i, s := range spans {
			names[i] = s.Name()
		}
		t.Fatalf("want execute_tool tool_a and tool_b, got %v", names)
	}

	// tool_a succeeded: OK with result.
	if toolASpan.Status().Code != codes.Ok {
		t.Errorf("tool_a status = %v, want Ok", toolASpan.Status())
	}
	aAttrs := attrs(toolASpan)
	if _, has := aAttrs["error.type"]; has {
		t.Errorf("tool_a has error.type = %q, want none", aAttrs["error.type"])
	}

	// tool_b failed: ERROR with tool_error.
	if toolBSpan.Status().Code != codes.Error {
		t.Errorf("tool_b status = %v, want Error", toolBSpan.Status())
	}
	bAttrs := attrs(toolBSpan)
	if bAttrs["error.type"] != "tool_error" {
		t.Errorf("tool_b error.type = %q, want tool_error", bAttrs["error.type"])
	}
	// Failed tool should NOT have a result attribute.
	if _, has := bAttrs["gen_ai.tool.call.result"]; has {
		t.Errorf("tool_b has gen_ai.tool.call.result, want none on failure")
	}
	// Should have an exception event.
	hasException := false
	for _, ev := range toolBSpan.Events() {
		if ev.Name == "exception" {
			hasException = true
		}
	}
	if !hasException {
		t.Error("tool_b span has no exception event")
	}
}

// TestToolSpanOverwriteSameCallID proves that two calls with the same tool
// name and nil context (same callID) overwrite in the map, so the first span
// is orphaned (never ended, hence invisible to the exporter). afterTool
// closes only the second span. This demonstrates why FunctionCallID keying
// (via a real ADK runner) is necessary for concurrent same-name calls.
func TestToolSpanOverwriteSameCallID(t *testing.T) {
	exp := tracer(t)
	c := cfg(nil)
	p := handlerkit.ComposePrompt(aiserver.HandlerRequest{Config: c, UserInput: "q"}, aiserver.ModeAgent)
	run := handlerkit.StartHandlerRun(bg, kitbase.HandlerSpanOptions{
		Tracer: PackageName, Name: SpanName, System: GenAISystem, Operation: SpanName, RequestModel: "test",
	}, aiserver.HandlerRequest{}, p)
	tp := newTelemetryPlugin(c, run, nil)

	sameTool := fakeTool{name: "calc"}

	// Two calls with the same name and nil context → same callID "calc".
	// The second beforeTool overwrites the first span in the map.
	tp.beforeTool(nil, sameTool, map[string]any{"a": "1"})
	tp.beforeTool(nil, sameTool, map[string]any{"a": "2"})

	// afterTool closes the second (overwritten) span; the first is orphaned.
	tp.afterTool(nil, sameTool, nil, map[string]any{"result": "4"}, nil)

	run.Finish("test", "done")

	// Only 1 ended "execute_tool calc" span appears (the one that afterTool
	// closed). The first span was started but its handle lost from the map,
	// so it never ended and doesn't show up in the exporter.
	var calcSpans []sdktrace.ReadOnlySpan
	for _, s := range exp.GetSpans().Snapshots() {
		if s.Name() == "execute_tool calc" {
			calcSpans = append(calcSpans, s)
		}
	}
	if len(calcSpans) != 1 {
		t.Fatalf("want 1 ended calc span (second call), got %d", len(calcSpans))
	}
	if calcSpans[0].Status().Code != codes.Ok {
		t.Errorf("calc span status = %v, want Ok", calcSpans[0].Status())
	}
}

// TestTwoParallelSameToolOneFailing tests that two simultaneous calls to the
// same tool name, one succeeding and one failing, produce two independent
// spans with correct status when keyed by FunctionCallID. This exercises the
// same path as the ADK runner (which passes agent.Context with a unique
// FunctionCallID per call), but driven directly through the plugin callbacks
// for determinism. The key assertion: the success span must NOT carry
// error.type, which would happen if spans were keyed by name and the failure
// stole the success span.
func TestTwoParallelSameToolOneFailing(t *testing.T) {
	exp := tracer(t)

	c := cfg(nil)
	p := handlerkit.ComposePrompt(aiserver.HandlerRequest{Config: c, UserInput: "q"}, aiserver.ModeAgent)
	run := handlerkit.StartHandlerRun(bg, kitbase.HandlerSpanOptions{
		Tracer: PackageName, Name: SpanName, System: GenAISystem, Operation: SpanName, RequestModel: "test",
	}, aiserver.HandlerRequest{}, p)
	tp := newTelemetryPlugin(c, run, nil)

	sameTool := fakeTool{name: "calc"}

	// Simulate two calls with distinct FunctionCallIDs via fakeAgentContext.
	ctxA := &fakeAgentContext{callID: "call-A"}
	ctxB := &fakeAgentContext{callID: "call-B"}

	tp.beforeTool(ctxA, sameTool, map[string]any{"a": "1"})
	tp.beforeTool(ctxB, sameTool, map[string]any{"a": "2"})

	// Fail call-B, then succeed call-A.
	tp.onToolError(ctxB, sameTool, nil, errors.New("calc overflow"))
	tp.afterTool(ctxA, sameTool, nil, map[string]any{"result": "42"}, nil)

	run.Finish("test", "done")

	var successSpan, failSpan sdktrace.ReadOnlySpan
	for _, s := range exp.GetSpans().Snapshots() {
		if s.Name() == "execute_tool calc" {
			a := attrs(s)
			if _, hasErr := a["error.type"]; hasErr {
				failSpan = s
			} else {
				successSpan = s
			}
		}
	}
	if successSpan == nil {
		t.Fatal("missing success span for calc call-A")
	}
	if failSpan == nil {
		t.Fatal("missing failure span for calc call-B")
	}
	if successSpan.Status().Code != codes.Ok {
		t.Errorf("success span status = %v, want Ok", successSpan.Status())
	}
	if failSpan.Status().Code != codes.Error {
		t.Errorf("failure span status = %v, want Error", failSpan.Status())
	}
}

// fakeAgentContext implements agent.Context with a fixed FunctionCallID.
type fakeAgentContext struct {
	agent.Context
	callID string
}

func (f *fakeAgentContext) FunctionCallID() string { return f.callID }

// --- Integration-level ErrorCode marks span ERROR ---

func TestErrorCodeMarksSpanError(t *testing.T) {
	exp := tracer(t)
	h, err := newHandler(Options{
		Model: newFakeModel("gemini-2.0-flash"),
		RunnerFactory: func(_ context.Context, a agent.Agent, p *plugin.Plugin, _ session.Service) (Runner, error) {
			ev := &session.Event{}
			ev.LLMResponse.ErrorCode = "SAFETY"
			ev.LLMResponse.ErrorMessage = "blocked"
			return seqRunner{events: []*session.Event{ev}}, nil
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	_, invokeErr := h.Invoke(bg, aiserver.HandlerRequest{Config: cfg(nil), UserInput: "hi"})
	if invokeErr == nil {
		t.Fatal("expected error")
	}
	roots := spansByName(exp)[SpanName]
	if len(roots) != 1 {
		t.Fatalf("want 1 root, got %d", len(roots))
	}
	if roots[0].Status().Code != codes.Error {
		t.Errorf("root status = %v, want Error", roots[0].Status())
	}
}

// --- Model error (onModelError callback) marks chat span ERROR ---

func TestModelErrorCallbackMarksChatSpanError(t *testing.T) {
	exp := tracer(t)
	c := cfg(nil)
	p := handlerkit.ComposePrompt(aiserver.HandlerRequest{Config: c, UserInput: "q"}, aiserver.ModeAgent)
	run := handlerkit.StartHandlerRun(bg, kitbase.HandlerSpanOptions{
		Tracer: PackageName, Name: SpanName, System: GenAISystem, Operation: SpanName, RequestModel: "test",
	}, aiserver.HandlerRequest{}, p)
	tp := newTelemetryPlugin(c, run, nil)

	// beforeModel opens a chat span.
	tp.beforeModel(nil, nil)
	// onModelError closes it as ERROR.
	tp.onModelError(nil, nil, errors.New("provider error"))

	run.Fail(errors.New("provider error"))

	var chatSpan sdktrace.ReadOnlySpan
	for _, s := range exp.GetSpans().Snapshots() {
		if s.Name() == "chat gemini-2.0-flash" {
			chatSpan = s
		}
	}
	if chatSpan == nil {
		t.Fatal("no chat span found")
	}
	if chatSpan.Status().Code != codes.Error {
		t.Errorf("chat span status = %v, want Error", chatSpan.Status())
	}
}
