package googleadkagents

import (
	"context"
	"testing"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/plugin"
	"google.golang.org/adk/v2/session"

	"github.com/launchdarkly/go-ai-sdk/aiserver"
)

// A run that fails after a model turn already reported usage still reports
// that usage with the error.
func TestFailedRunKeepsAccumulatedUsage(t *testing.T) {
	h, err := newHandler(Options{
		Model: newFakeModel("gemini-2.0-flash"),
		RunnerFactory: func(context.Context, agent.Agent, *plugin.Plugin, session.Service) (Runner, error) {
			return seqRunner{events: []*session.Event{
				llmEvent("thinking", false, 10, 5),
				errorCodeEvent("SAFETY", "blocked"),
			}}, nil
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	res, invokeErr := h.Invoke(bg, aiserver.HandlerRequest{Config: cfg(nil), UserInput: "hi"})
	if invokeErr == nil {
		t.Fatal("expected the model error")
	}
	if in, _ := res.Usage["input_tokens"].(float64); in != 10 {
		t.Errorf("input_tokens = %v, want 10 reported with the error (usage: %v)", in, res.Usage)
	}
	if out, _ := res.Usage["output_tokens"].(float64); out != 5 {
		t.Errorf("output_tokens = %v, want 5", out)
	}
}
