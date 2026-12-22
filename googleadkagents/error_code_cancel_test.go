package googleadkagents

import (
	"context"
	"errors"
	"testing"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/model"
	"google.golang.org/adk/v2/plugin"
	"google.golang.org/adk/v2/session"

	"github.com/launchdarkly/go-ai-sdk/aiserver"
	"github.com/launchdarkly/go-ai-sdk/internal/handlerkit"
	"github.com/launchdarkly/go-ai-sdk/internal/kitbase"
)

// cancelCases is the rule for an error-code model response: it is a
// cancellation when the code is exactly CANCELLED or canceled (case matters)
// or the message mentions "abort" in any case. Any other code is a failure.
var cancelCases = []struct {
	name, code, msg string
	cancelled       bool
}{
	{"CANCELLED code", "CANCELLED", "", true},
	{"canceled code", "canceled", "", true},
	{"abort in message", "UNKNOWN", "request was Aborted by the caller", true},
	{"ABORT in message", "UNKNOWN", "ABORT", true},
	{"Canceled is a different code", "Canceled", "", false},
	{"cancelled spelling is a different code", "cancelled", "", false},
	{"safety block", "SAFETY", "blocked", false},
}

func TestIsCancelledResponse(t *testing.T) {
	for _, c := range cancelCases {
		resp := &model.LLMResponse{ErrorCode: c.code, ErrorMessage: c.msg}
		if got := isCancelledResponse(resp, false); got != c.cancelled {
			t.Errorf("%s: isCancelledResponse = %v, want %v", c.name, got, c.cancelled)
		}
	}
	// A run that was already aborted is a cancellation whatever the code.
	if !isCancelledResponse(&model.LLMResponse{ErrorCode: "SAFETY", ErrorMessage: "blocked"}, true) {
		t.Error("an aborted run must count as cancelled")
	}
}

func TestCancelledErrorCodeEndsRunCancelled(t *testing.T) {
	for _, c := range cancelCases {
		t.Run(c.name, func(t *testing.T) {
			exp := tracer(t)
			h, err := newHandler(Options{
				Model: newFakeModel("gemini-2.0-flash"),
				RunnerFactory: func(context.Context, agent.Agent, *plugin.Plugin, session.Service) (Runner, error) {
					return seqRunner{events: []*session.Event{errorCodeEvent(c.code, c.msg)}}, nil
				},
			})
			if err != nil {
				t.Fatal(err)
			}
			_, invokeErr := h.Invoke(bg, aiserver.HandlerRequest{Config: cfg(nil), UserInput: "hi"})
			if invokeErr == nil {
				t.Fatal("an error-code response must end the run with an error")
			}
			if got := errors.Is(invokeErr, context.Canceled); got != c.cancelled {
				t.Errorf("errors.Is(err, context.Canceled) = %v, want %v (err: %v)", got, c.cancelled, invokeErr)
			}
			roots := spansByName(exp)[SpanName]
			if len(roots) != 1 {
				t.Fatalf("want 1 %s span, got %d", SpanName, len(roots))
			}
			a := attrs(roots[0])
			if (a["error.type"] == "cancelled") != c.cancelled {
				t.Errorf("error.type = %q, cancelled = %v", a["error.type"], c.cancelled)
			}
			if (a["launchdarkly.run.cancelled"] == "true") != c.cancelled {
				t.Errorf("launchdarkly.run.cancelled = %q, cancelled = %v", a["launchdarkly.run.cancelled"], c.cancelled)
			}
		})
	}
}

func TestCancelledErrorCodeEndsChatSpanCancelled(t *testing.T) {
	for _, c := range cancelCases {
		t.Run(c.name, func(t *testing.T) {
			exp := tracer(t)
			conf := cfg(nil)
			p := handlerkit.ComposePrompt(aiserver.HandlerRequest{Config: conf, UserInput: "q"}, aiserver.ModeAgent)
			run := handlerkit.StartHandlerRun(bg, kitbase.HandlerSpanOptions{
				Tracer: PackageName, Name: SpanName, System: GenAISystem, Operation: SpanName, RequestModel: "test",
			}, aiserver.HandlerRequest{}, p)
			tp := newTelemetryPlugin(conf, run, nil)
			tp.beforeModel(nil, nil)
			tp.afterModel(nil, &model.LLMResponse{ErrorCode: c.code, ErrorMessage: c.msg}, nil)
			run.Fail(errors.New("run ended"))

			chats := spansByName(exp)["chat gemini-2.0-flash"]
			if len(chats) != 1 {
				t.Fatalf("want 1 chat span, got %d", len(chats))
			}
			a := attrs(chats[0])
			if (a["error.type"] == "cancelled") != c.cancelled {
				t.Errorf("chat error.type = %q, cancelled = %v", a["error.type"], c.cancelled)
			}
		})
	}
}

func TestCancelledErrorCodeEndsGraphRunCancelled(t *testing.T) {
	for _, c := range cancelCases {
		t.Run(c.name, func(t *testing.T) {
			ld := &fakeLD{variations: map[string]map[string]any{
				"g":    adkGraphFlag("root", nil),
				"root": adkNode("root node"),
			}}
			exp := installClient(t, ld)
			g := ToAdkAgents(resolve(t, "g"), &NativeGraphOptions{
				Context: user,
				Handler: Options{
					Model: newFakeModel("gemini-2.0-flash"),
					RunnerFactory: func(context.Context, agent.Agent, *plugin.Plugin, session.Service) (Runner, error) {
						return seqRunner{events: []*session.Event{errorCodeEvent(c.code, c.msg)}}, nil
					},
				},
			})
			_, err := g.Invoke(bg, "go")
			if err == nil {
				t.Fatal("an error-code response must fail the graph run")
			}
			if got := errors.Is(err, context.Canceled); got != c.cancelled {
				t.Errorf("errors.Is(err, context.Canceled) = %v, want %v (err: %v)", got, c.cancelled, err)
			}
			graphs := spansByName(exp)["launchdarkly.graph"]
			if len(graphs) != 1 {
				t.Fatalf("want 1 graph span, got %d", len(graphs))
			}
			if got := attrs(graphs[0])["error.type"] == "cancelled"; got != c.cancelled {
				t.Errorf("graph error.type = %q, cancelled = %v", attrs(graphs[0])["error.type"], c.cancelled)
			}
		})
	}
}
