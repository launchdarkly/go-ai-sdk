package googleadkagents

import (
	"testing"

	"google.golang.org/adk/v2/model"
	"google.golang.org/genai"
)

// Two transfer calls in one model turn run on separate goroutines. They must
// not race on the handoff target, and the winner must not depend on which
// goroutine finishes last: the target listed first among the node's edges wins.
func TestTwoTransfersInOneTurnPickFirstEdgeWithoutRace(t *testing.T) {
	twoTransfers := func() *model.LLMResponse {
		call := func(name string) *genai.Part {
			return &genai.Part{FunctionCall: &genai.FunctionCall{Name: name, Args: map[string]any{}}}
		}
		return &model.LLMResponse{Content: &genai.Content{Role: "model", Parts: []*genai.Part{call("transfer_to_c"), call("transfer_to_b")}}}
	}
	for i := 0; i < 20; i++ {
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
		if len(visited) != 2 || visited[0] != "a" || visited[1] != "b" {
			t.Fatalf("run %d: path = %v, want [a b] (first edge wins)", i, visited)
		}
	}
}
