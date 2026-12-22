package googleadkagents

import (
	"testing"

	"google.golang.org/adk/v2/model"
	"google.golang.org/genai"

	"github.com/launchdarkly/go-ai-sdk/aiserver"
)

// thinkingResponse reports 5 visible output tokens and 20 thinking tokens.
// Thinking is billed as output, so output usage is 25. The provider's own
// total is deliberately different (99): the total is always input + output.
func thinkingResponse(text string) *model.LLMResponse {
	return &model.LLMResponse{
		Content: &genai.Content{Role: "model", Parts: []*genai.Part{{Text: text}}},
		UsageMetadata: &genai.GenerateContentResponseUsageMetadata{
			PromptTokenCount:     10,
			CandidatesTokenCount: 5,
			ThoughtsTokenCount:   20,
			TotalTokenCount:      99,
		},
	}
}

func TestThinkingTokensCountAsOutput(t *testing.T) {
	h, exp := setup(t, newFakeModel("gemini-2.0-flash", thinkingResponse("hello")))
	res := invoke(t, h, aiserver.HandlerRequest{Config: cfg(instructions("Be helpful")), UserInput: "hi"})
	if out, _ := res.Usage["output_tokens"].(float64); out != 25 {
		t.Errorf("output_tokens = %v, want 25 (5 visible + 20 thinking)", out)
	}
	if total, _ := res.Usage["total_tokens"].(float64); total != 35 {
		t.Errorf("total_tokens = %v, want 35", total)
	}
	chat := spansByName(exp)["chat gemini-2.0-flash"]
	if len(chat) != 1 {
		t.Fatalf("want 1 chat span, got %d", len(chat))
	}
	if got := attrs(chat[0])["gen_ai.usage.output_tokens"]; got != "25" {
		t.Errorf("chat span gen_ai.usage.output_tokens = %q, want 25", got)
	}
}

func TestThinkingTokensCountAsOutputStreaming(t *testing.T) {
	h, _ := setup(t, newFakeModel("gemini-2.0-flash", thinkingResponse("hello")))
	evs, err := collect(t, h, aiserver.HandlerRequest{Config: cfg(instructions("Be helpful")), UserInput: "hi"})
	if err != nil {
		t.Fatal(err)
	}
	done := evs[len(evs)-1]
	if out, _ := done.Usage["output_tokens"].(float64); out != 25 {
		t.Errorf("streamed output_tokens = %v, want 25", out)
	}
}

func TestThinkingTokensCountInGraphNode(t *testing.T) {
	m := newFakeModel("gemini-2.0-flash", thinkingResponse("hello"))
	installClient(t, &fakeLD{variations: map[string]map[string]any{
		"g": adkGraphFlag("a", map[string][]any{}),
		"a": adkNode("node a"),
	}})
	g := ToAdkAgents(resolve(t, "g"), &NativeGraphOptions{
		Handler: Options{Model: m, RunnerFactory: fakeRunnerFactory(m)},
	})
	resp, err := g.Invoke(bg, "hi")
	if err != nil {
		t.Fatal(err)
	}
	if resp.Usage.Output != 25 || resp.Usage.Total != 35 {
		t.Errorf("graph usage = %+v, want output 25 and total 35", resp.Usage)
	}
}
