package googleadkagents

import (
	"context"
	"testing"

	"github.com/launchdarkly/go-sdk-common/v3/ldcontext"
	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/plugin"
	"google.golang.org/adk/v2/session"
	"google.golang.org/genai"

	"github.com/launchdarkly/go-ai-sdk/aiserver"
)

// failingEvent is a model error event that also carries token usage: 10 prompt
// and 7 tool-use prompt tokens (input 17), 5 candidate and 20 thinking tokens
// (output 25), and a provider total that differs on purpose (total 42).
func failingEvent(partial bool) *session.Event {
	ev := errorCodeEvent("SAFETY", "blocked")
	ev.LLMResponse.Partial = partial
	ev.LLMResponse.UsageMetadata = &genai.GenerateContentResponseUsageMetadata{
		PromptTokenCount:        10,
		ToolUsePromptTokenCount: 7,
		CandidatesTokenCount:    5,
		ThoughtsTokenCount:      20,
		TotalTokenCount:         99,
	}
	return ev
}

func errorEventRunner(ev *session.Event) RunnerFactory {
	return func(context.Context, agent.Agent, *plugin.Plugin, session.Service) (Runner, error) {
		return seqRunner{events: []*session.Event{ev}}, nil
	}
}

func wantFailedUsage(t *testing.T, label string, got usageAccum, counted bool) {
	t.Helper()
	want := usageAccum{}
	if counted {
		want = usageAccum{input: 17, output: 25, total: 42}
	}
	if got != want {
		t.Errorf("%s usage = %+v, want %+v", label, got, want)
	}
}

func TestErrorCodeEventUsageIsCountedBlocking(t *testing.T) {
	h, err := newHandler(Options{Model: newFakeModel("gemini-2.0-flash"), RunnerFactory: errorEventRunner(failingEvent(false))})
	if err != nil {
		t.Fatal(err)
	}
	res, invokeErr := h.Invoke(bg, aiserver.HandlerRequest{Config: cfg(nil), UserInput: "hi"})
	if invokeErr == nil {
		t.Fatal("expected the model error")
	}
	for k, want := range map[string]float64{"input_tokens": 17, "output_tokens": 25, "total_tokens": 42} {
		if got, _ := res.Usage[k].(float64); got != want {
			t.Errorf("%s = %v, want %v (usage: %v)", k, got, want, res.Usage)
		}
	}
}

func TestErrorCodeEventUsageIsCountedStreaming(t *testing.T) {
	hd := &handler{opts: Options{Model: newFakeModel("gemini-2.0-flash"), RunnerFactory: errorEventRunner(failingEvent(false))}}
	_, usage, _, err := hd.run(bg, aiserver.HandlerRequest{Config: cfg(nil), UserInput: "hi"}, func(string) bool { return true })
	if err == nil {
		t.Fatal("expected the model error")
	}
	wantFailedUsage(t, "streaming", usage, true)
}

func runFailingGraph(t *testing.T, ev *session.Event) usageAccum {
	t.Helper()
	installClient(t, &fakeLD{variations: map[string]map[string]any{
		"g":    adkGraphFlag("root", nil),
		"root": adkNode("root node"),
	}})
	g := ToAdkAgents(resolve(t, "g"), &NativeGraphOptions{
		Context: user,
		Handler: Options{Model: newFakeModel("gemini-2.0-flash"), RunnerFactory: errorEventRunner(ev)},
	})
	_, usage, _, err := g.runGraph(bg, nil, nil, "go", "run-1", false, ldcontext.Context{}, aiserver.TrackData{})
	if err == nil {
		t.Fatal("expected the model error")
	}
	return usage
}

func TestErrorCodeEventUsageIsCountedInGraphNode(t *testing.T) {
	wantFailedUsage(t, "graph", runFailingGraph(t, failingEvent(false)), true)
}

// A partial event carries incomplete counts, so it is never counted, error
// code or not.
func TestPartialErrorCodeEventUsageIsNotCounted(t *testing.T) {
	hd := &handler{opts: Options{Model: newFakeModel("gemini-2.0-flash"), RunnerFactory: errorEventRunner(failingEvent(true))}}
	_, usage, _, err := hd.run(bg, aiserver.HandlerRequest{Config: cfg(nil), UserInput: "hi"}, nil)
	if err == nil {
		t.Fatal("expected the model error")
	}
	wantFailedUsage(t, "blocking partial", usage, false)
	wantFailedUsage(t, "graph partial", runFailingGraph(t, failingEvent(true)), false)
}
