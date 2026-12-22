package googleadkagents

import (
	"testing"

	"google.golang.org/adk/v2/session"
	"google.golang.org/genai"

	"github.com/launchdarkly/go-ai-sdk/aiserver"
)

// trackedFailingEvent is a model error event carrying 8 prompt and 4 tool-use
// prompt tokens (input 12), 3 candidate and 5 thinking tokens (output 8) and a
// provider total that differs on purpose (total 20).
func trackedFailingEvent() *session.Event {
	ev := errorCodeEvent("SAFETY", "blocked")
	ev.LLMResponse.UsageMetadata = &genai.GenerateContentResponseUsageMetadata{
		PromptTokenCount:        8,
		ToolUsePromptTokenCount: 4,
		CandidatesTokenCount:    3,
		ThoughtsTokenCount:      5,
		TotalTokenCount:         99,
	}
	return ev
}

// wantTokensTrackedOnce asserts the three token events were sent exactly once
// each, with the failing event's tokens: no drop, no double count.
func wantTokensTrackedOnce(t *testing.T, ld *fakeLD) {
	t.Helper()
	for event, want := range map[string]float64{
		"$ld:ai:tokens:input":  12,
		"$ld:ai:tokens:output": 8,
		"$ld:ai:tokens:total":  20,
	} {
		got := ld.events(event)
		if len(got) != 1 || got[0].value != want {
			var vals []float64
			for _, g := range got {
				vals = append(vals, g.value)
			}
			t.Errorf("%s tracked %v, want exactly one event of %v", event, vals, want)
		}
	}
}

func TestStreamFailureTracksTheErrorEventsTokensOnce(t *testing.T) {
	ld := &fakeLD{variations: map[string]map[string]any{"agent": adkNode("be brief")}}
	installClient(t, ld)
	h, err := newHandler(Options{
		Model:         newFakeModel("gemini-2.0-flash"),
		RunnerFactory: errorEventRunner(trackedFailingEvent()),
	})
	if err != nil {
		t.Fatal(err)
	}
	var streamErr error
	for _, err := range aiserver.Config(aiserver.ConfigArgs{Key: "agent", Handlers: []*aiserver.ProviderHandler{h}}).Stream(bg, "hi", user) {
		if err != nil {
			streamErr = err
		}
	}
	if streamErr == nil {
		t.Fatal("expected the model error")
	}
	wantTokensTrackedOnce(t, ld)
}

func TestGraphNodeFailureTracksTheErrorEventsTokensOnce(t *testing.T) {
	ld := &fakeLD{variations: map[string]map[string]any{
		"g":    adkGraphFlag("root", nil),
		"root": adkNode("root node"),
	}}
	installClient(t, ld)
	g := ToAdkAgents(resolve(t, "g"), &NativeGraphOptions{
		Context: user,
		Handler: Options{Model: newFakeModel("gemini-2.0-flash"), RunnerFactory: errorEventRunner(trackedFailingEvent())},
	})
	if _, err := g.Invoke(bg, "go"); err == nil {
		t.Fatal("expected the model error")
	}
	wantTokensTrackedOnce(t, ld)
}

// The blocking path already returns the usage with the error; the tokens must
// still be tracked exactly once, not once for the returned usage and again for
// the run.
func TestInvokeFailureTracksTheErrorEventsTokensOnce(t *testing.T) {
	ld := &fakeLD{variations: map[string]map[string]any{"agent": adkNode("be brief")}}
	installClient(t, ld)
	h, err := newHandler(Options{
		Model:         newFakeModel("gemini-2.0-flash"),
		RunnerFactory: errorEventRunner(trackedFailingEvent()),
	})
	if err != nil {
		t.Fatal(err)
	}
	_, invokeErr := aiserver.Config(aiserver.ConfigArgs{Key: "agent", Handlers: []*aiserver.ProviderHandler{h}}).Invoke(bg, "hi", user)
	if invokeErr == nil {
		t.Fatal("expected the model error")
	}
	wantTokensTrackedOnce(t, ld)
}
