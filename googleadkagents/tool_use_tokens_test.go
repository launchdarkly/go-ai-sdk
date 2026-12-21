package googleadkagents

import (
	"testing"

	"google.golang.org/adk/v2/model"
	"google.golang.org/genai"

	"github.com/launchdarkly/go-ai-sdk/aiserver"
)

// toolUseResponse reports 10 prompt tokens, 7 tool-use prompt tokens, 5 visible
// output tokens and 20 thinking tokens. Tool-use prompt tokens are input, so
// input is 17, output is 25 and the total is 42. The provider's own total is
// deliberately different (99): the total is always input + output.
func toolUseResponse(text string) *model.LLMResponse {
	return &model.LLMResponse{
		Content: &genai.Content{Role: "model", Parts: []*genai.Part{{Text: text}}},
		UsageMetadata: &genai.GenerateContentResponseUsageMetadata{
			PromptTokenCount:        10,
			ToolUsePromptTokenCount: 7,
			CandidatesTokenCount:    5,
			ThoughtsTokenCount:      20,
			TotalTokenCount:         99,
		},
	}
}

func checkUsage(t *testing.T, label string, usage map[string]any) {
	t.Helper()
	for k, want := range map[string]float64{"input_tokens": 17, "output_tokens": 25, "total_tokens": 42} {
		if got, _ := usage[k].(float64); got != want {
			t.Errorf("%s %s = %v, want %v", label, k, got, want)
		}
	}
}

func TestToolUsePromptTokensCountAsInput(t *testing.T) {
	h, exp := setup(t, newFakeModel("gemini-2.0-flash", toolUseResponse("hello")))
	res := invoke(t, h, aiserver.HandlerRequest{Config: cfg(instructions("Be helpful")), UserInput: "hi"})
	checkUsage(t, "invoke", res.Usage)
	chat := spansByName(exp)["chat gemini-2.0-flash"]
	if len(chat) != 1 {
		t.Fatalf("want 1 chat span, got %d", len(chat))
	}
	if got := attrs(chat[0])["gen_ai.usage.input_tokens"]; got != "17" {
		t.Errorf("chat span input_tokens = %q, want 17", got)
	}
	root := spansByName(exp)
	for name, ss := range root {
		for _, s := range ss {
			if v, ok := attrs(s)["gen_ai.usage.input_tokens"]; ok && v != "17" {
				t.Errorf("span %q input_tokens = %q, want 17", name, v)
			}
		}
	}
}

func TestToolUsePromptTokensCountAsInputStreaming(t *testing.T) {
	h, _ := setup(t, newFakeModel("gemini-2.0-flash", toolUseResponse("hello")))
	evs, err := collect(t, h, aiserver.HandlerRequest{Config: cfg(instructions("Be helpful")), UserInput: "hi"})
	if err != nil {
		t.Fatal(err)
	}
	checkUsage(t, "stream", evs[len(evs)-1].Usage)
}

func TestToolUsePromptTokensCountInGraph(t *testing.T) {
	m := newFakeModel("gemini-2.0-flash", toolUseResponse("hello"))
	ld := &fakeLD{variations: map[string]map[string]any{
		"g": adkGraphFlag("a", map[string][]any{}),
		"a": adkNode("node a"),
	}}
	installClient(t, ld)
	g := ToAdkAgents(resolve(t, "g"), &NativeGraphOptions{Context: user,
		Handler: Options{Model: m, RunnerFactory: fakeRunnerFactory(m)}})
	resp, err := g.Invoke(bg, "hi")
	if err != nil {
		t.Fatal(err)
	}
	if u := resp.Usage; u.Input != 17 || u.Output != 25 || u.Total != 42 {
		t.Errorf("graph usage = %+v, want 17/25/42", u)
	}
	for key, want := range map[string]float64{"$ld:ai:tokens:input": 17, "$ld:ai:tokens:output": 25, "$ld:ai:tokens:total": 42} {
		evs := ld.events(key)
		if len(evs) != 1 || evs[0].value != want {
			t.Errorf("%s events = %+v, want one with value %v", key, evs, want)
		}
	}
}
