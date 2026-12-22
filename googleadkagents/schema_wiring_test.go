package googleadkagents

import (
	"testing"

	"google.golang.org/adk/v2/model"

	"github.com/launchdarkly/go-ai-sdk/aiserver"
)

var answerSchema = map[string]any{
	"type":       "object",
	"properties": map[string]any{"answer": map[string]any{"type": "string"}},
}

// hasResponseSchema reports whether the request asks for structured output:
// directly (ResponseSchema) when the agent has no tools, or through ADK's
// set_model_response tool when it does.
func hasResponseSchema(r *model.LLMRequest) bool {
	if r.Config == nil {
		return false
	}
	if r.Config.ResponseSchema != nil || r.Config.ResponseJsonSchema != nil {
		return true
	}
	for _, t := range r.Config.Tools {
		for _, fd := range t.FunctionDeclarations {
			if fd.Name == "set_model_response" {
				return true
			}
		}
	}
	return false
}

func (m *fakeModel) firstRequest(t *testing.T) *model.LLMRequest {
	t.Helper()
	m.mu.Lock()
	defer m.mu.Unlock()
	if len(m.requests) == 0 {
		t.Fatal("model was never called")
	}
	return m.requests[0]
}

// The blocking handler must hand the variation's outputFormat to the ADK
// agent as its OutputSchema; the model request then carries a response schema.
func TestBlockingHandlerWiresOutputSchemaToAgent(t *testing.T) {
	m := newFakeModel("gemini-2.0-flash", textResponse(`{"answer":"x"}`, 1, 1))
	h, _ := setup(t, m)
	invoke(t, h, aiserver.HandlerRequest{
		Config:    cfg(func(c *aiserver.AiConfig) { c.OutputFormat = answerSchema }),
		UserInput: "q",
	})
	if !hasResponseSchema(m.firstRequest(t)) {
		t.Error("model request carries no response schema: OutputSchema was not set on the agent")
	}
}

// A terminal graph node gets the schema; a node with transfer edges must not,
// because a JSON-only reply would block its handoff tool call.
func TestGraphOutputSchemaOnlyOnTerminalNodes(t *testing.T) {
	nodeWithSchema := func(instr string) map[string]any {
		n := adkNode(instr)
		n["outputFormat"] = answerSchema
		return n
	}
	run := func(t *testing.T, edges map[string][]any, m *fakeModel) {
		t.Helper()
		ld := &fakeLD{variations: map[string]map[string]any{
			"g": adkGraphFlag("a", edges),
			"a": nodeWithSchema("node a"),
			"b": nodeWithSchema("node b"),
		}}
		installClient(t, ld)
		g := ToAdkAgents(resolve(t, "g"), &NativeGraphOptions{Context: user, Handler: Options{Model: m, RunnerFactory: fakeRunnerFactory(m)}})
		if _, err := g.Invoke(bg, "q"); err != nil {
			t.Fatal(err)
		}
	}

	t.Run("terminal node", func(t *testing.T) {
		m := newFakeModel("gemini-2.0-flash", textResponse(`{"answer":"x"}`, 1, 1))
		run(t, nil, m)
		if !hasResponseSchema(m.firstRequest(t)) {
			t.Error("terminal node request has no response schema")
		}
	})
	t.Run("transfer node", func(t *testing.T) {
		m := newFakeModel("gemini-2.0-flash",
			toolCallResponse("transfer_to_b", `{}`),
			textResponse("handing off", 1, 1),
			textResponse(`{"answer":"b"}`, 1, 1),
		)
		run(t, map[string][]any{"a": {map[string]any{"key": "b"}}}, m)
		if hasResponseSchema(m.firstRequest(t)) {
			t.Error("node with transfer edges got a response schema; it would block the handoff")
		}
	})
}
