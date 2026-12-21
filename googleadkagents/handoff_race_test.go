package googleadkagents

import (
	"testing"
	"time"

	"google.golang.org/adk/v2/model"
	"google.golang.org/genai"
)

// Two transfer calls in one model turn run on separate goroutines. They must
// not race on the handoff target, and the winner must not depend on which
// goroutine finishes first: the transfer call that comes first in the model's
// response wins. Here the response asks for c before b, and c's goroutine is
// held back so b finishes first.
func TestTwoTransfersInOneTurnFirstCallInResponseWins(t *testing.T) {
	t.Cleanup(func() { beforeHandoff = nil })
	twoTransfers := func() *model.LLMResponse {
		call := func(name string) *genai.Part {
			return &genai.Part{FunctionCall: &genai.FunctionCall{Name: name, Args: map[string]any{}}}
		}
		return &model.LLMResponse{Content: &genai.Content{Role: "model", Parts: []*genai.Part{call("transfer_to_c"), call("transfer_to_b")}}}
	}
	for i := 0; i < 20; i++ {
		// Alternate which goroutine is held back; the winner must not change.
		held := []string{"c", "b"}[i%2]
		beforeHandoff = func(target string) {
			if target == held {
				time.Sleep(20 * time.Millisecond)
			}
		}
		m := newFakeModel("gemini-2.0-flash",
			twoTransfers(),
			textResponse("handing off", 1, 1),
			textResponse("target done", 1, 1),
		)
		ld := &fakeLD{variations: map[string]map[string]any{
			"g": adkGraphFlag("a", map[string][]any{"a": {map[string]any{"key": "b"}, map[string]any{"key": "c"}}}),
			"a": adkNode("node a"),
			"b": adkNode("node b"),
			"c": adkNode("node c"),
		}}
		installClient(t, ld)
		g := ToAdkAgents(resolve(t, "g"), &NativeGraphOptions{Context: user, Handler: Options{Model: m, RunnerFactory: fakeRunnerFactory(m)}})
		if _, err := g.Invoke(bg, "go"); err != nil {
			t.Fatal(err)
		}
		var visited []string
		for _, ev := range ld.events("$ld:ai:graph:node") {
			k, _ := ev.data["nodeKey"].(string)
			visited = append(visited, k)
		}
		if len(visited) != 2 || visited[0] != "a" || visited[1] != "c" {
			t.Fatalf("run %d: path = %v, want [a c] (first call in the response wins)", i, visited)
		}
	}
}
