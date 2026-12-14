package claudeagents

import (
	"bytes"
	"context"
	"errors"
	"log/slog"
	"reflect"
	"slices"
	"strings"
	"testing"

	"github.com/launchdarkly/go-sdk-common/v3/ldcontext"
	"go.opentelemetry.io/otel/codes"
	sdktrace "go.opentelemetry.io/otel/sdk/trace"
	"go.opentelemetry.io/otel/trace"

	"github.com/launchdarkly/go-ai-sdk/aiserver"
	"github.com/launchdarkly/go-ai-sdk/internal/kitbase"
	"github.com/launchdarkly/go-ai-sdk/internal/sdkapi"
)

const serverSearch = `{"type":"server_tool_use","id":"srvtoolu_1","name":"web_search","input":{"query":"x"}},
{"type":"web_search_tool_result","tool_use_id":"srvtoolu_1","content":[]},{"type":"text","text":"found"}`

func graphFlags(rootExtra map[string]any) map[string]any {
	return map[string]any{
		"g": map[string]any{
			"root":    "root",
			"edges":   map[string]any{"root": []any{map[string]any{"key": "leaf", "handoff": map[string]any{"description": "Ask the leaf"}}}},
			"_ldMeta": map[string]any{"enabled": true, "variationKey": "gv", "version": 1},
		},
		"root": agentVariation("root inst", rootExtra),
		"leaf": agentVariation("leaf inst", nil),
	}
}

func resolve(t *testing.T) *aiserver.GraphDefinition {
	t.Helper()
	def, err := aiserver.ResolveGraph(bg, "g", user, aiserver.GraphOptions{})
	if err != nil || !def.Enabled {
		t.Fatal(err)
	}
	return def
}

func names(calls []trackCall, field string) []any {
	var out []any
	for _, c := range calls {
		out = append(out, c.Data[field])
	}
	return out
}

// toClaudeAgents: topology, handoff tools, events, result, span.
func TestToClaudeAgentsRun(t *testing.T) {
	e := setup(t, graphFlags(nil),
		toolResp("mcp__subagents__leaf", `{"input":"sub task"}`), textResp("leaf says hi", 2, 3), textResp("Final: leaf says hi", 4, 5))
	img := aiserver.ContentBlock{Type: "image", Source: &aiserver.ImageSource{Type: "url", URL: "https://x/y.png"}}
	runner := must(ToClaudeAgents(resolve(t), &AdapterOptions{Handler: e.opts}))
	res, err := runner.Invoke(bg, "help me", aiserver.WithHistory([]aiserver.Message{{Role: "user", Blocks: []aiserver.ContentBlock{img}}}))
	if err != nil {
		t.Fatal(err)
	}
	if res.Response != "Final: leaf says hi" || res.Usage.Total != 1+1+2+3+4+5 {
		t.Errorf("response=%q usage=%+v", res.Response, res.Usage)
	}
	r := e.api.reqs()
	if len(r) != 3 {
		t.Fatalf("want 2 agents / 3 calls, got %d", len(r))
	}
	root, leaf := r[0], r[1]
	tool := root["tools"].([]any)[0].(map[string]any)
	if system(root) != "root inst" || tool["name"] != "mcp__subagents__leaf" || tool["description"] != "Ask the leaf" {
		t.Errorf("root: system=%q tool=%v", system(root), tool)
	}
	if system(leaf) != "leaf inst" || leaf["tools"] != nil || firstText(messages(leaf)[0]) != "sub task" || len(messages(leaf)) != 1 {
		t.Errorf("leaf: system=%q tools=%v msgs=%v", system(leaf), leaf["tools"], messages(leaf))
	}
	// history reaches the root only, as a native image block
	if m := messages(root); len(m) != 2 || m[0]["content"].([]any)[0].(map[string]any)["source"].(map[string]any)["url"] != "https://x/y.png" {
		t.Errorf("root history: %v", m)
	}

	nodes := e.ld.events("$ld:ai:graph:node")
	if !reflect.DeepEqual(names(nodes, "nodeKey"), []any{"root", "leaf"}) || !reflect.DeepEqual(names(nodes, "index"), []any{0.0, 1.0}) || nodes[0].Metric != 1 {
		t.Errorf("node events = %+v", nodes)
	}
	hs := e.ld.events("$ld:ai:graph:handoff_success")
	if len(hs) != 1 || hs[0].Data["sourceKey"] != "root" || hs[0].Data["targetKey"] != "leaf" || hs[0].Data["graphKey"] != "g" {
		t.Errorf("handoff events = %+v", hs)
	}
	if len(e.ld.events("$ld:ai:graph:invocation_success")) != 1 || len(e.ld.events("$ld:ai:graph:invocation_failure")) != 0 {
		t.Error("invocation events wrong")
	}
	if gen := e.ld.events("$ld:ai:generation:success"); !reflect.DeepEqual(names(gen, "configKey"), []any{"leaf", "root"}) {
		t.Errorf("per-node generation events = %v", names(gen, "configKey"))
	}
	if tt := e.ld.events("$ld:ai:graph:total_tokens"); len(tt) != 1 || tt[0].Metric != 16 {
		t.Errorf("total tokens = %+v", tt)
	}

	g := e.spans("launchdarkly.graph")
	if len(g) != 1 || g[0].Status().Code != codes.Ok || g[0].EndTime().IsZero() {
		t.Fatal("graph span not ended OK")
	}
	ga := attrs(g[0])
	// With no per-node root, the graph span carries the run's context identity.
	if ga["context.contextKeys.user"] != "user-123" {
		t.Errorf("graph span context identity = %q, want user-123", ga["context.contextKeys.user"])
	}
	if ga["launchdarkly.graph.key"] != "g" || ga["launchdarkly.graph.path"] != "root->leaf" || ga["gen_ai.usage.total_tokens"] != "16" {
		t.Errorf("graph span attrs = %v", ga)
	}
	checkNativeGraphFlagEvent(t, g[0])
	// The run has no per-node invoke_agent root: every node span descends
	// from the graph span (the leaf's through the root's sub-agent tool span),
	// and each node is identified by its $ld:ai:graph:node event.
	if q := e.spans(SpanName); len(q) != 0 {
		t.Errorf("per-node %s spans = %d, want 0", SpanName, len(q))
	}
	all := e.exp.GetSpans().Snapshots()
	parent := map[trace.SpanID]trace.SpanID{}
	for _, s := range all {
		parent[s.SpanContext().SpanID()] = s.Parent().SpanID()
	}
	tools := e.spans("execute_tool mcp__subagents__leaf")
	if len(tools) != 1 {
		t.Fatalf("sub-agent tool spans = %d", len(tools))
	}
	var leafChat bool
	for _, s := range all {
		if s.Name() == kitbase.GraphSpanName {
			continue
		}
		id, under := s.SpanContext().SpanID(), false
		for id.IsValid() && !under {
			id = parent[id]
			under = id == g[0].SpanContext().SpanID()
		}
		if !under {
			t.Errorf("%s does not descend from the graph span", s.Name())
		}
		leafChat = leafChat || (strings.HasPrefix(s.Name(), "chat ") && s.Parent().SpanID() == tools[0].SpanContext().SpanID())
	}
	if !leafChat {
		t.Error("the leaf's chat span is not nested under the sub-agent tool span")
	}
	for _, s := range e.exp.GetSpans().Snapshots() {
		if s.Name() == SpanName || s.Name() == kitbase.GraphSpanName {
			continue
		}
		for k := range attrs(s) {
			if strings.HasPrefix(k, "context.") || strings.HasPrefix(k, "feature_flag.") || k == "launchdarkly.graph.key" {
				t.Errorf("child %s carries %s", s.Name(), k)
			}
		}
		for _, ev := range s.Events() {
			if ev.Name == "feature_flag" {
				t.Errorf("child %s has a feature_flag event", s.Name())
			}
		}
	}
}

// tool forwarding: a function tool on the leaf reaches only the leaf,
// runs there, and is tracked under the leaf's config key.
func TestToClaudeAgentsLeafTool(t *testing.T) {
	flags := graphFlags(nil)
	flags["leaf"] = agentVariation("leaf inst", map[string]any{"tools": map[string]any{
		"lookup": map[string]any{"name": "lookup", "type": "function", "parameters": map[string]any{"type": "object"}}}})
	e := setup(t, flags, toolResp("mcp__subagents__leaf", `{"input":"find it"}`), toolResp("lookup", `{"id":"7"}`),
		textResp("leaf found 7", 1, 1), textResp("done", 1, 1))
	var gotArgs map[string]any
	tools := map[string]aiserver.ToolHandler{"lookup": aiserver.ToolFunc(func(_ context.Context, args map[string]any) (any, error) {
		gotArgs = args
		return "record 7", nil
	})}
	res, err := must(ToClaudeAgents(resolve(t), &AdapterOptions{Handler: e.opts, ToolHandlers: tools})).Invoke(bg, "q")
	if err != nil || res.Response != "done" {
		t.Fatalf("res=%+v err=%v", res, err)
	}
	r := e.api.reqs()
	if len(r) != 4 || !reflect.DeepEqual(toolNames(r[0]), []string{"mcp__subagents__leaf"}) || !reflect.DeepEqual(toolNames(r[1]), []string{"lookup"}) {
		t.Fatalf("calls=%d root tools=%v leaf tools=%v", len(r), toolNames(r[0]), toolNames(r[1]))
	}
	if gotArgs["id"] != "7" {
		t.Errorf("tool args = %v", gotArgs)
	}
	tc := e.ld.events("$ld:ai:tool_call")
	if len(tc) != 1 || tc[0].Data["toolKey"] != "lookup" || tc[0].Data["configKey"] != "leaf" {
		t.Errorf("tool_call = %+v", tc)
	}
}

// a node that runs twice emits $ld:ai:graph:node once; no graph:path event.
func TestToClaudeAgentsRepeatNode(t *testing.T) {
	e := setup(t, graphFlags(nil),
		toolResp("mcp__subagents__leaf", `{"input":"one"}`), textResp("first", 1, 1),
		toolResp("mcp__subagents__leaf", `{"input":"two"}`), textResp("second", 1, 1),
		textResp("done", 1, 1))
	if _, err := must(ToClaudeAgents(resolve(t), &AdapterOptions{Handler: e.opts})).Invoke(bg, "q"); err != nil {
		t.Fatal(err)
	}
	if got := names(e.ld.events("$ld:ai:graph:node"), "nodeKey"); !reflect.DeepEqual(got, []any{"root", "leaf"}) {
		t.Errorf("node events = %v", got)
	}
	if hs := e.ld.events("$ld:ai:graph:handoff_success"); len(hs) != 2 {
		t.Errorf("handoff events = %d, want 2", len(hs))
	}
	if p := e.ld.events("$ld:ai:graph:path"); len(p) != 0 {
		t.Errorf("graph:path tracked: %+v", p)
	}
}

// an empty history behaves like no history.
func TestToClaudeAgentsEmptyHistory(t *testing.T) {
	e := setup(t, graphFlags(nil), textResp("a", 1, 1), textResp("b", 1, 1))
	runner := must(ToClaudeAgents(resolve(t), &AdapterOptions{Handler: e.opts}))
	if _, err := runner.Invoke(bg, "q"); err != nil {
		t.Fatal(err)
	}
	if _, err := runner.Invoke(bg, "q", aiserver.WithHistory([]aiserver.Message{})); err != nil {
		t.Fatal(err)
	}
	r := e.api.reqs()
	if len(r) != 2 || !reflect.DeepEqual(r[0], r[1]) {
		t.Errorf("empty history request differs:\n%v\n%v", r[0], r[len(r)-1])
	}
}

func TestToClaudeAgentsFailure(t *testing.T) {
	e := setup(t, graphFlags(nil), "STATUS400")
	_, err := must(ToClaudeAgents(resolve(t), &AdapterOptions{Handler: e.opts})).Invoke(bg, "q")
	if err == nil {
		t.Fatal("want error")
	}
	if len(e.ld.events("$ld:ai:graph:invocation_failure")) != 1 || len(e.ld.events("$ld:ai:graph:invocation_success")) != 0 {
		t.Error("failure not tracked")
	}
	g := e.spans(kitbase.GraphSpanName)
	if len(g) != 1 || g[0].Status().Code != codes.Error || g[0].EndTime().IsZero() {
		t.Error("graph span not ended ERROR")
	}
}

func TestToClaudeAgentsDisabled(t *testing.T) {
	setup(t, map[string]any{})
	def, err := aiserver.ResolveGraph(bg, "missing", user, aiserver.GraphOptions{})
	if err != nil {
		t.Fatal(err)
	}
	if _, err := must(ToClaudeAgents(def, nil)).Invoke(bg, "q"); !errors.Is(err, aiserver.ErrGraphDisabled) {
		t.Errorf("want ErrGraphDisabled, got %v", err)
	}
	if _, err := must(ToClaudeAgents(nil, nil)).Invoke(bg, "q"); !errors.Is(err, aiserver.ErrGraphDisabled) {
		t.Errorf("nil def: %v", err)
	}
}

// NativeTool: wired to the server tool, tracked under the LD map key.
func TestToClaudeAgentsNativeTool(t *testing.T) {
	tools := map[string]any{"web-search": map[string]any{"name": "web-search", "type": "function", "parameters": map[string]any{}}}
	e := setup(t, graphFlags(map[string]any{"tools": tools}), msgJSON("end_turn", serverSearch, 1, 1))
	res, err := must(ToClaudeAgents(resolve(t), &AdapterOptions{Handler: e.opts,
		ToolHandlers: map[string]aiserver.ToolHandler{"web-search": ClaudeWebSearch}})).Invoke(bg, "q")
	if err != nil || res.Response != "found" {
		t.Fatalf("%v %v", res, err)
	}
	if got := toolNames(e.api.reqs()[0]); !slices.Contains(got, "web_search") {
		t.Errorf("tools = %v", got)
	}
	tc := e.ld.events("$ld:ai:tool_call")
	if len(tc) != 1 || tc[0].Data["toolKey"] != "web-search" || tc[0].Data["configKey"] != "root" {
		t.Errorf("tool_call = %+v", tc)
	}
}

func TestClaudeGraph(t *testing.T) {
	flags := map[string]any{
		"g":    map[string]any{"root": "root", "_ldMeta": map[string]any{"enabled": true}},
		"root": agentVariation("root inst", map[string]any{"tools": map[string]any{"lookup": map[string]any{"name": "lookup", "type": "function", "parameters": map[string]any{}}}}),
	}
	e := setup(t, flags, sse(nil, "lookup", 1, 1), sse([]string{"ok"}, "", 1, 1)) // graph() streams each node
	stubCalled := false
	stub := sdkapi.CreateHandler(providesFor, func(context.Context, aiserver.HandlerRequest) (aiserver.HandlerResult, error) {
		stubCalled = true
		return aiserver.HandlerResult{Output: "stub"}, nil
	}, nil, aiserver.CaptureDefault)
	looked := false
	g, err := ClaudeGraph("g", GraphOptions{
		Registry: aiserver.NewRegistry(aiserver.RegistryEntries{Handlers: []*aiserver.ProviderHandler{stub}}),
		ToolHandlers: map[string]aiserver.ToolHandler{"lookup": aiserver.ToolFunc(func(context.Context, map[string]any) (any, error) {
			looked = true
			return "data", nil
		})},
	}, e.opts)
	if err != nil {
		t.Fatal(err)
	}
	res, err := g.Invoke(bg, "q", user)
	if err != nil || res.Response != "ok" || stubCalled || !looked || len(e.api.reqs()) != 2 {
		t.Errorf("res=%v err=%v stub=%v looked=%v calls=%d", res, err, stubCalled, looked, len(e.api.reqs()))
	}
}

// GraphJudge is forwarded to graph() and runs on this handler.
func TestClaudeGraphJudge(t *testing.T) {
	judge := agentVariation("Grade it", nil)
	judge["_ldMeta"] = map[string]any{"enabled": true, "variationKey": "jv", "version": 1, "mode": "judge"}
	flags := map[string]any{
		"g":    map[string]any{"root": "root", "_ldMeta": map[string]any{"enabled": true}},
		"root": agentVariation("root inst", nil),
		"gj":   judge,
	}
	e := setup(t, flags, sse([]string{"ok"}, "", 1, 1), textResp(`{"score":0.9,"reasoning":"fine"}`, 1, 1))
	g, err := ClaudeGraph("g", GraphOptions{GraphJudge: "gj"}, e.opts)
	if err != nil {
		t.Fatal(err)
	}
	res, err := g.Invoke(bg, "q", user)
	if err != nil || res.JudgeResults["gj"].Score != 0.9 || len(e.api.reqs()) != 2 {
		t.Fatalf("res=%+v err=%v calls=%d", res, err, len(e.api.reqs()))
	}
}

// conversation id on graph and handler spans; none invented.
func TestConversationID(t *testing.T) {
	e := setup(t, graphFlags(nil), textResp("a", 1, 1), textResp("b", 1, 1))
	def := resolve(t)
	if _, err := must(ToClaudeAgents(def, &AdapterOptions{Handler: e.opts})).Invoke(aiserver.WithConversationID(bg, "conv-1"), "q"); err != nil {
		t.Fatal(err)
	}
	for _, s := range e.exp.GetSpans().Snapshots() {
		if attrs(s)["gen_ai.conversation.id"] != "conv-1" {
			t.Errorf("%s missing conversation id", s.Name())
		}
	}
	e.exp.Reset()
	if _, err := must(ToClaudeAgents(def, &AdapterOptions{Handler: e.opts})).Invoke(bg, "q"); err != nil {
		t.Fatal(err)
	}
	for _, s := range e.exp.GetSpans().Snapshots() {
		if _, has := attrs(s)["gen_ai.conversation.id"]; has {
			t.Errorf("%s has an invented conversation id", s.Name())
		}
	}
}

// Sub-agent tool names stay within the Anthropic 64-character limit and
// unique per parent when two keys sanitize to the same name.
func TestSubAgentToolName(t *testing.T) {
	taken := map[string]bool{}
	first := subAgentToolName("a.b", taken)
	taken[first] = true
	second := subAgentToolName("a_b", taken)
	if first != "mcp__subagents__a_b" || second == first || !strings.HasPrefix(second, "mcp__subagents__a_b_") {
		t.Errorf("names = %q, %q", first, second)
	}
	long := strings.Repeat("k", 100)
	got := subAgentToolName(long, map[string]bool{})
	if len(got) != maxToolNameLen || !unsafeToolChars.MatchString(got+"!") || unsafeToolChars.MatchString(got) {
		t.Errorf("long name %q (%d chars)", got, len(got))
	}
	if other := subAgentToolName(long+"x", map[string]bool{}); other == got {
		t.Errorf("distinct long keys share name %q", got)
	}
}

// A child that fails is a failed handoff, tracked after the child ran and
// never as a success; graph events carry the graph's track data and per-node
// events the node's.
func TestToClaudeAgentsChildFailure(t *testing.T) {
	e := setup(t, graphFlags(nil), toolResp("mcp__subagents__leaf", `{"input":"sub"}`), "STATUS400")
	if _, err := must(ToClaudeAgents(resolve(t), &AdapterOptions{Handler: e.opts})).Invoke(bg, "q"); err == nil {
		t.Fatal("want error")
	}
	if hs := e.ld.events("$ld:ai:graph:handoff_success"); len(hs) != 0 {
		t.Errorf("handoff_success tracked for a failed child: %+v", hs)
	}
	hf := e.ld.events("$ld:ai:graph:handoff_failure")
	if len(hf) != 1 || hf[0].Data["sourceKey"] != "root" || hf[0].Data["targetKey"] != "leaf" || hf[0].Data["configKey"] != "g" {
		t.Errorf("handoff_failure = %+v", hf)
	}
	if ge := e.ld.events("$ld:ai:generation:error"); !reflect.DeepEqual(names(ge, "configKey"), []any{"leaf", "root"}) {
		t.Errorf("generation errors = %v", names(ge, "configKey"))
	}
	if d := e.ld.events("$ld:ai:graph:duration:total"); len(d) != 1 {
		t.Errorf("graph duration on failure = %+v", d)
	}
}

// Graph events use the graph's track data (configKey = graph key, the graph
// variation) as aiserver.Graph does; node events use the node's, under the
// node entry's own run id.
func TestToClaudeAgentsPayloads(t *testing.T) {
	e := setup(t, graphFlags(nil), toolResp("mcp__subagents__leaf", `{"input":"sub"}`), textResp("leaf", 1, 1), textResp("done", 1, 1))
	if _, err := must(ToClaudeAgents(resolve(t), &AdapterOptions{Handler: e.opts})).Invoke(bg, "q"); err != nil {
		t.Fatal(err)
	}
	var runID any
	for _, ev := range []string{"$ld:ai:graph:node", "$ld:ai:graph:handoff_success", "$ld:ai:graph:invocation_success", "$ld:ai:graph:duration:total", "$ld:ai:graph:total_tokens"} {
		for _, c := range e.ld.events(ev) {
			if runID == nil {
				runID = c.Data["runId"]
			}
			if c.Data["configKey"] != "g" || c.Data["graphKey"] != "g" || c.Data["variationKey"] != "gv" || c.Data["runId"] != runID || runID == "" {
				t.Errorf("%s data = %v", ev, c.Data)
			}
		}
	}
	for _, c := range e.ld.events("$ld:ai:generation:success") {
		if c.Data["graphKey"] != "g" || c.Data["runId"] == runID || c.Data["modelName"] != "test-model" || c.Data["providerName"] != "Anthropic" || c.Data["variationKey"] != "v1" || c.Data["version"] != 2.0 {
			t.Errorf("node data = %v", c.Data)
		}
	}
}

// a definition without a context tracks nothing.
func TestToClaudeAgentsNoContext(t *testing.T) {
	e := setup(t, graphFlags(nil), toolResp("mcp__subagents__leaf", `{"input":"sub"}`), textResp("leaf", 1, 1), textResp("done", 1, 1))
	def, err := aiserver.ResolveGraph(bg, "g", ldcontext.Context{}, aiserver.GraphOptions{})
	if err != nil {
		t.Fatal(err)
	}
	if _, err := must(ToClaudeAgents(def, &AdapterOptions{Handler: e.opts})).Invoke(bg, "q"); err != nil {
		t.Fatal(err)
	}
	e.ld.mu.Lock()
	defer e.ld.mu.Unlock()
	for _, c := range e.ld.tracks {
		if !strings.HasPrefix(c.Event, "$ld:ai:sdk:") {
			t.Errorf("tracked %s without a context", c.Event)
		}
	}
}

// A cycle back-edge (B -> A, with A still unbuilt) is dropped with a warning.
func TestToClaudeAgentsCycleBackEdgeDropped(t *testing.T) {
	var buf bytes.Buffer
	aiserver.SetLogger(slog.New(slog.NewTextHandler(&buf, nil)))
	t.Cleanup(func() { aiserver.SetLogger(nil) })
	edge := func(k string) []any { return []any{map[string]any{"key": k}} }
	e := setup(t, map[string]any{
		"g": map[string]any{
			"root":    "root",
			"edges":   map[string]any{"root": edge("A"), "A": edge("B"), "B": edge("A")},
			"_ldMeta": map[string]any{"enabled": true, "variationKey": "gv", "version": 1},
		},
		"root": agentVariation("root inst", nil), "A": agentVariation("a", nil), "B": agentVariation("b", nil),
	}, textResp("done", 1, 1))
	if _, err := must(ToClaudeAgents(resolve(t), &AdapterOptions{Handler: e.opts})).Invoke(bg, "q"); err != nil {
		t.Fatal(err)
	}
	if got := toolNames(e.api.reqs()[0]); !slices.Contains(got, "mcp__subagents__A") {
		t.Errorf("root tools = %v", got)
	}
	if out := buf.String(); !strings.Contains(out, "dropping cyclic edge") || !strings.Contains(out, "source=B target=A") {
		t.Errorf("log = %q", out)
	}
}

// checkNativeGraphFlagEvent asserts that a native graph span, which has no
// variation of its own, writes an empty variation key and no result attributes.
func checkNativeGraphFlagEvent(t *testing.T, s sdktrace.ReadOnlySpan) {
	t.Helper()
	for _, kv := range s.Attributes() {
		if kv.Key == "launchdarkly.variation.key" && kv.Value.AsString() != "" {
			t.Errorf("graph span launchdarkly.variation.key = %q, want empty", kv.Value.AsString())
		}
	}
	events := 0
	for _, ev := range s.Events() {
		if ev.Name != "feature_flag" {
			continue
		}
		events++
		for _, kv := range ev.Attributes {
			if k := string(kv.Key); k == "feature_flag.result.variant" || k == "feature_flag.result.value" {
				t.Errorf("graph span feature_flag event has %s = %s", k, kv.Value.Emit())
			}
		}
	}
	if events != 1 {
		t.Errorf("graph span feature_flag events = %d, want 1", events)
	}
}

// Each node entry is its own run: its node-level events (generation,
// duration, tokens and its tools' tool_call) carry a run id of their own,
// while every $ld:ai:graph:* event keeps the graph's run id, the one on the
// launchdarkly.graph span. Invoking the runner twice enters each node twice,
// so there are four node run ids and two graph run ids.
func TestToClaudeAgentsNodeRunIDs(t *testing.T) {
	flags := graphFlags(nil)
	flags["leaf"] = agentVariation("leaf inst", map[string]any{"tools": map[string]any{
		"lookup": map[string]any{"name": "lookup", "type": "function", "parameters": map[string]any{"type": "object"}}}})
	turn := []string{toolResp("mcp__subagents__leaf", `{"input":"find it"}`), toolResp("lookup", `{"id":"7"}`),
		textResp("leaf found 7", 1, 1), textResp("done", 1, 1)}
	e := setup(t, flags, slices.Concat(turn, turn)...)
	tools := map[string]aiserver.ToolHandler{"lookup": aiserver.ToolFunc(func(context.Context, map[string]any) (any, error) { return "record 7", nil })}
	g := must(ToClaudeAgents(resolve(t), &AdapterOptions{Handler: e.opts, ToolHandlers: tools}))
	for range 2 {
		if _, err := g.Invoke(bg, "q"); err != nil {
			t.Fatal(err)
		}
	}
	spans := e.spans(kitbase.GraphSpanName)
	if len(spans) != 2 {
		t.Fatalf("graph spans = %d", len(spans))
	}
	graphRunIDs := map[string]bool{}
	for _, s := range spans {
		graphRunIDs[attrs(s)["launchdarkly.run.id"]] = true
	}
	if len(graphRunIDs) != 2 || graphRunIDs[""] {
		t.Fatalf("graph run ids = %v, want two distinct", graphRunIDs)
	}
	nodeOf := nodeRunIDs(t, e.ld.tracks, graphRunIDs)
	counts := perNode(nodeOf)
	if len(nodeOf) != 4 || counts["root"] != 2 || counts["leaf"] != 2 {
		t.Errorf("node run ids = %v, want four distinct, two per node", nodeOf)
	}
	oneGenerationPerRun(t, e.ld.tracks, nodeOf)
	tc := e.ld.events("$ld:ai:tool_call")
	if len(tc) != 2 || tc[0].Data["runId"] == tc[1].Data["runId"] {
		t.Fatalf("tool_call = %+v, want one per leaf entry", tc)
	}
	for _, c := range tc {
		if id, _ := c.Data["runId"].(string); nodeOf[id] != "leaf" {
			t.Errorf("tool_call runId = %q, want a leaf entry's run id", id)
		}
	}
}

// A non-Anthropic node runs through GraphDefinition.RunNode, which tracks
// the call itself, so the adapter must not emit node events for it too.
func TestToClaudeAgentsNonAnthropicNodeTrackedOnce(t *testing.T) {
	flags := graphFlags(nil)
	flags["leaf"] = agentVariation("leaf inst", map[string]any{"provider": map[string]any{"name": "OpenAI"}})
	e := setup(t, flags, toolResp("mcp__subagents__leaf", `{"input":"sub"}`), textResp("done", 1, 1))
	var leafCalls int
	openAI := sdkapi.CreateHandler(aiserver.ProvidesFor{Provider: "OpenAI", Mode: aiserver.ModeAgent},
		func(context.Context, aiserver.HandlerRequest) (aiserver.HandlerResult, error) {
			leafCalls++
			return aiserver.HandlerResult{Output: "leaf out", Usage: map[string]any{"input_tokens": 3, "output_tokens": 2}}, nil
		}, nil, aiserver.CaptureDefault)
	def, err := aiserver.ResolveGraph(bg, "g", user, aiserver.GraphOptions{Handlers: []*aiserver.ProviderHandler{openAI}})
	if err != nil || !def.Enabled {
		t.Fatal(err)
	}
	if _, err := must(ToClaudeAgents(def, &AdapterOptions{Handler: e.opts})).Invoke(bg, "q"); err != nil {
		t.Fatal(err)
	}
	if leafCalls != 1 {
		t.Fatalf("leaf handler calls = %d, want 1", leafCalls)
	}
	counts := map[string]int{}
	for _, tc := range e.ld.tracks {
		if tc.Data["configKey"] == "leaf" {
			counts[tc.Event]++
		}
	}
	for _, event := range []string{"$ld:ai:generation:success", "$ld:ai:duration:total", "$ld:ai:tokens:total", "$ld:ai:tokens:input", "$ld:ai:tokens:output"} {
		if counts[event] != 1 {
			t.Errorf("leaf %s events = %d, want 1 (from RunNode only)", event, counts[event])
		}
	}
}

// Sub-agents are tools of their parent and cycle back-edges are dropped, so
// a node is re-entered by being called again: root calling leaf twice in one
// invocation gives each leaf entry its own run id.
func TestToClaudeAgentsReenteredNodeRunIDs(t *testing.T) {
	e := setup(t, graphFlags(nil),
		toolResp("mcp__subagents__leaf", `{"input":"one"}`), textResp("first", 1, 1),
		toolResp("mcp__subagents__leaf", `{"input":"two"}`), textResp("second", 1, 1),
		textResp("done", 1, 1))
	if _, err := must(ToClaudeAgents(resolve(t), &AdapterOptions{Handler: e.opts})).Invoke(bg, "q"); err != nil {
		t.Fatal(err)
	}
	spans := e.spans(kitbase.GraphSpanName)
	if len(spans) != 1 {
		t.Fatalf("graph spans = %d", len(spans))
	}
	graphRunIDs := map[string]bool{attrs(spans[0])["launchdarkly.run.id"]: true}
	nodeOf := nodeRunIDs(t, e.ld.tracks, graphRunIDs)
	if counts := perNode(nodeOf); len(nodeOf) != 3 || counts["leaf"] != 2 || counts["root"] != 1 {
		t.Errorf("node run ids = %v, want three distinct: two for leaf, one for root", nodeOf)
	}
	oneGenerationPerRun(t, e.ld.tracks, nodeOf)
}

// nodeRunIDs maps each node-level event's run id to its node's configKey,
// checking that each run id belongs to one node and that $ld:ai:graph:*
// events carry one of graphRunIDs.
func nodeRunIDs(t *testing.T, tracks []trackCall, graphRunIDs map[string]bool) map[string]string {
	t.Helper()
	nodeOf := map[string]string{}
	for _, tc := range tracks {
		runID, _ := tc.Data["runId"].(string)
		switch {
		case strings.HasPrefix(tc.Event, "$ld:ai:graph:"):
			if !graphRunIDs[runID] {
				t.Errorf("%s runId = %q, want a graph run id %v", tc.Event, runID, graphRunIDs)
			}
		case strings.HasPrefix(tc.Event, "$ld:ai:generation:"), strings.HasPrefix(tc.Event, "$ld:ai:tokens:"),
			strings.HasPrefix(tc.Event, "$ld:ai:tool_call"), tc.Event == "$ld:ai:duration:total":
			key, _ := tc.Data["configKey"].(string)
			if tc.Data["graphKey"] != "g" {
				t.Errorf("%s graphKey = %v", tc.Event, tc.Data["graphKey"])
			}
			if runID == "" || graphRunIDs[runID] {
				t.Errorf("%s (%s) runId = %q, want a node run id", tc.Event, key, runID)
			}
			if prev, ok := nodeOf[runID]; ok && prev != key {
				t.Errorf("%s runId %q is used by %s and %s", tc.Event, runID, prev, key)
			}
			nodeOf[runID] = key
		}
	}
	return nodeOf
}

func perNode(nodeOf map[string]string) map[string]int {
	n := map[string]int{}
	for _, key := range nodeOf {
		n[key]++
	}
	return n
}

// oneGenerationPerRun checks that each node run id in nodeOf carries exactly
// one $ld:ai:generation:success, so a node run that hands off, or a node's
// second entry, cannot lose its generation event behind its other events.
func oneGenerationPerRun(t *testing.T, tracks []trackCall, nodeOf map[string]string) {
	t.Helper()
	gens := map[string]int{}
	for _, tc := range tracks {
		if tc.Event == "$ld:ai:generation:success" {
			id, _ := tc.Data["runId"].(string)
			gens[id]++
		}
	}
	for id, key := range nodeOf {
		if gens[id] != 1 {
			t.Errorf("%s run %q generation:success = %d, want 1", key, id, gens[id])
		}
	}
}
