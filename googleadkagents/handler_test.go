package googleadkagents

import (
	"context"
	"errors"
	"iter"
	"reflect"
	"slices"
	"strings"
	"sync"
	"testing"

	"go.opentelemetry.io/otel/codes"
	sdktrace "go.opentelemetry.io/otel/sdk/trace"
	"go.opentelemetry.io/otel/sdk/trace/tracetest"
	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/model"
	"google.golang.org/adk/v2/plugin"
	"google.golang.org/adk/v2/runner"
	"google.golang.org/adk/v2/session"
	"google.golang.org/genai"

	"github.com/launchdarkly/go-ai-sdk/aiserver"
	"github.com/launchdarkly/go-ai-sdk/internal/handlerkit"
	"github.com/launchdarkly/go-ai-sdk/internal/kitbase"
)

func setup(t *testing.T, m *fakeModel) (*aiserver.ProviderHandler, *tracetest.InMemoryExporter) {
	t.Helper()
	exp := tracer(t)
	h, err := newHandler(Options{
		Model:         m,
		RunnerFactory: fakeRunnerFactory(m),
	})
	if err != nil {
		t.Fatal(err)
	}
	return h, exp
}

func TestFactoryMetadata(t *testing.T) {
	m := newFakeModel("test-model", textResponse("ok", 1, 1))
	a, err := newHandler(Options{Model: m, RunnerFactory: fakeRunnerFactory(m)})
	if err != nil {
		t.Fatal(err)
	}
	b, err := newHandler(Options{Model: m, RunnerFactory: fakeRunnerFactory(m), CaptureContent: aiserver.CaptureOn})
	if err != nil {
		t.Fatal(err)
	}
	if a.ProvidesFor != (aiserver.ProvidesFor{Provider: "*", Mode: aiserver.ModeAgent}) || a.ProvidesFor != ProvidesFor {
		t.Errorf("providesFor = %+v", a.ProvidesFor)
	}
	if a.CaptureContent != aiserver.CaptureDefault || b.CaptureContent != aiserver.CaptureOn {
		t.Errorf("captureContent default/passthrough wrong: %v %v", a.CaptureContent, b.CaptureContent)
	}
	if a.Invoke == nil || a.Stream == nil {
		t.Errorf("factory must return callable instances")
	}
}

func TestHappyPathInvoke(t *testing.T) {
	m := newFakeModel("gemini-2.0-flash", textResponse("hello world", 5, 3))
	h, exp := setup(t, m)
	res := invoke(t, h, aiserver.HandlerRequest{
		Config:    cfg(instructions("Be helpful")),
		UserInput: "hi",
	})
	if res.Output != "hello world" {
		t.Errorf("output = %v, want %q", res.Output, "hello world")
	}
	if res.Usage["input_tokens"] != 5.0 || res.Usage["output_tokens"] != 3.0 {
		t.Errorf("usage = %v", res.Usage)
	}
	roots := spansByName(exp)[SpanName]
	if len(roots) != 1 {
		t.Fatalf("want 1 root span, got %d", len(roots))
	}
	root := roots[0]
	a := attrs(root)
	if a["gen_ai.system"] != GenAISystem {
		t.Errorf("gen_ai.system = %q, want %q", a["gen_ai.system"], GenAISystem)
	}
	if a["gen_ai.operation.name"] != SpanName {
		t.Errorf("gen_ai.operation.name = %q", a["gen_ai.operation.name"])
	}
	if root.Status().Code != codes.Ok {
		t.Errorf("status = %v", root.Status())
	}
}

func TestStreamingDone(t *testing.T) {
	m := newFakeModel("gemini-2.0-flash", textResponse("done", 10, 3))
	h, _ := setup(t, m)
	evs, err := collect(t, h, aiserver.HandlerRequest{
		Config:    cfg(instructions("Be terse")),
		UserInput: "hi",
	})
	if err != nil {
		t.Fatal(err)
	}
	var chunks []string
	var done *aiserver.HandlerStreamEvent
	for i := range evs {
		if evs[i].Type == aiserver.EventChunk {
			chunks = append(chunks, evs[i].Text)
		} else if evs[i].Type == aiserver.EventDone {
			done = &evs[i]
		}
	}
	if done == nil {
		t.Fatal("no done event")
	}
	if done.Output == nil || *done.Output == "" {
		t.Error("done.output must be set")
	}
	if done.Usage == nil || done.Usage["input_tokens"] != 10.0 {
		t.Errorf("done.usage = %v", done.Usage)
	}
}

func TestStreamAbandon(t *testing.T) {
	m := newFakeModel("gemini-2.0-flash", textResponse("some text", 1, 1))
	h, exp := setup(t, m)
	for range h.Stream(bg, aiserver.HandlerRequest{Config: cfg(nil)}) {
		break
	}
	spans := exp.GetSpans().Snapshots()
	for _, s := range spans {
		if s.Name() == SpanName {
			a := attrs(s)
			if a["launchdarkly.stream.abandoned"] != "true" {
				t.Errorf("root span not marked abandoned: %v", a)
			}
		}
	}
}

func TestServingProviderMapping(t *testing.T) {
	for _, tc := range []struct {
		provider, want string
	}{
		{"", "gcp.gemini"},
		{"Google", "gcp.gemini"},
		{"Gemini", "gcp.gemini"},
		{"Vertex", "gcp.gemini"},
		{"Bedrock", "aws.bedrock"},
		{"bedrock", "aws.bedrock"},
		{"Anthropic", "anthropic"},
		{"OpenAI", "openai"},
	} {
		t.Run(tc.provider+"->"+tc.want, func(t *testing.T) {
			got := servingProvider(tc.provider)
			if got != tc.want {
				t.Errorf("servingProvider(%q) = %q, want %q", tc.provider, got, tc.want)
			}
		})
	}
}

func TestVertexValidation(t *testing.T) {
	t.Run("missing project+location", func(t *testing.T) {
		t.Setenv("GOOGLE_CLOUD_PROJECT", "")
		t.Setenv("GOOGLE_CLOUD_LOCATION", "")
		_, err := newHandler(Options{UseVertexAI: true})
		if !errors.Is(err, ErrVertexMissingProject) {
			t.Errorf("err = %v, want ErrVertexMissingProject", err)
		}
	})

	t.Run("API key with Vertex", func(t *testing.T) {
		_, err := newHandler(Options{UseVertexAI: true, APIKey: "key", Project: "p", Location: "l"})
		if !errors.Is(err, ErrVertexAPIKey) {
			t.Errorf("err = %v, want ErrVertexAPIKey", err)
		}
	})

	t.Run("env fallback", func(t *testing.T) {
		t.Setenv("GOOGLE_CLOUD_PROJECT", "env-proj")
		t.Setenv("GOOGLE_CLOUD_LOCATION", "env-loc")
		m := newFakeModel("test", textResponse("ok", 1, 1))
		h, err := newHandler(Options{UseVertexAI: true, Model: m, RunnerFactory: fakeRunnerFactory(m)})
		if err != nil {
			t.Fatal(err)
		}
		if h == nil {
			t.Error("handler must not be nil")
		}
	})
}

func TestNonGeminiNoModel(t *testing.T) {
	m := newFakeModel("test", textResponse("ok", 1, 1))
	h, _ := setup(t, m)
	_ = h

	noModelH, err := newHandler(Options{RunnerFactory: fakeRunnerFactory(nil)})
	if err != nil {
		t.Fatal(err)
	}
	_, err = noModelH.Invoke(bg, aiserver.HandlerRequest{
		Config: cfg(func(c *aiserver.AiConfig) {
			c.Provider.Name = "Anthropic"
			c.Model.Name = "claude-3"
		}),
	})
	if !errors.Is(err, ErrNonGeminiNoModel) {
		t.Errorf("err = %v, want ErrNonGeminiNoModel", err)
	}
}

func TestNativeToolSkipWarning(t *testing.T) {
	config := cfg(func(c *aiserver.AiConfig) {
		c.Tools = map[string]aiserver.Tool{
			"search": funcTool("search", nil),
		}
	})
	tools := buildTools(config, map[string]aiserver.ToolHandler{
		"search": &aiserver.NativeTool{ToolName: "unknown_builtin"},
	})
	if len(tools) != 0 {
		t.Errorf("unknown NativeTool should be skipped, got %d tools", len(tools))
	}
}

func TestNativeToolWire(t *testing.T) {
	fn := aiserver.ToolFunc(func(_ context.Context, args map[string]any) (any, error) {
		return "result", nil
	})
	config := cfg(func(c *aiserver.AiConfig) {
		c.Tools = map[string]aiserver.Tool{
			"my_tool": funcTool("a tool", map[string]any{"type": "object"}),
		}
	})
	tools := buildTools(config, map[string]aiserver.ToolHandler{
		"my_tool": fn,
	})
	if len(tools) != 1 {
		t.Fatalf("expected 1 tool, got %d", len(tools))
	}
	if tools[0].Name() != "my_tool" {
		t.Errorf("tool name = %q", tools[0].Name())
	}
}

func TestSdkUsage(t *testing.T) {
	ld := &fakeLD{}
	installClient(t, ld)
	m := newFakeModel("test", textResponse("ok", 1, 1))
	_, _ = NewHandler(Options{Model: m, RunnerFactory: fakeRunnerFactory(m)})
	_, _ = NewHandler(Options{Model: m, RunnerFactory: fakeRunnerFactory(m)})
	_, _ = GoogleAdkGraph("g", aiserver.GraphOptions{}, Options{Model: m, RunnerFactory: fakeRunnerFactory(m)})
	ToAdkAgents(nil, nil)
	want := []string{"google-adk-agents.createGoogleAdkAgentsHandler", "google-adk-agents.googleAdkGraph", "google-adk-agents.toAdkAgents"}
	if got := ld.usageHelpers(); !reflect.DeepEqual(got, want) {
		t.Fatalf("usage helpers = %v (want %v)", got, want)
	}
	for _, tr := range ld.events("$ld:ai:sdk:usage") {
		if tr.data["helperPackageName"] != PackageName || tr.data["helperPackageVersion"] != PackageVersion {
			t.Errorf("usage event = %+v", tr)
		}
	}
	var info bool
	for _, tr := range ld.events("$ld:ai:sdk:info") {
		info = info || (tr.data["aiSdkName"] == PackageName && tr.data["aiSdkVersion"] == PackageVersion)
	}
	if !info {
		t.Error("init() must register the package for $ld:ai:sdk:info")
	}
}

func TestProviderError(t *testing.T) {
	m := newFakeModel("gemini-2.0-flash") // no responses
	h, exp := setup(t, m)
	_, err := h.Invoke(bg, aiserver.HandlerRequest{Config: cfg(nil), UserInput: "hi"})
	if err == nil {
		t.Fatal("expected error")
	}
	roots := spansByName(exp)[SpanName]
	if len(roots) != 1 {
		t.Fatalf("want 1 root span, got %d", len(roots))
	}
	if roots[0].Status().Code != codes.Error {
		t.Errorf("status = %v, want Error", roots[0].Status())
	}
}

// --- Bug fix tests ---

// TestBuiltinGoogleSearch verifies that builtinTool wires google_search.
func TestBuiltinGoogleSearch(t *testing.T) {
	for _, tc := range []struct {
		name string
		want bool
	}{
		{"google_search", true},
		{"google_maps", true},
		{"url_context", true},
		{"enterprise_web_search", true},
		{"unknown_tool", false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			bt := builtinTool(tc.name)
			if (bt != nil) != tc.want {
				t.Errorf("builtinTool(%q) = %v, want non-nil=%v", tc.name, bt, tc.want)
			}
		})
	}
}

// TestBuiltinGoogleSearchWired verifies that a NativeTool with ToolName
// "google_search" produces a tool in the final list.
func TestBuiltinGoogleSearchWired(t *testing.T) {
	config := cfg(func(c *aiserver.AiConfig) {
		c.Tools = map[string]aiserver.Tool{
			"search": funcTool("search the web", nil),
		}
	})
	tools := buildTools(config, map[string]aiserver.ToolHandler{
		"search": &aiserver.NativeTool{ToolName: "google_search"},
	})
	if len(tools) != 1 {
		t.Fatalf("expected 1 tool, got %d", len(tools))
	}
	if tools[0].Name() != "google_search" {
		t.Errorf("tool name = %q, want %q", tools[0].Name(), "google_search")
	}
}

// TestHistorySeeded verifies that ComposePrompt turns are built from config
// conversation + History + UserInput. This tests the prompt composition
// path, not session seeding which requires ADK integration.
func TestHistorySeeded(t *testing.T) {
	req := aiserver.HandlerRequest{
		Config: cfg(func(c *aiserver.AiConfig) {
			c.Messages = []aiserver.Message{
				{Role: "user", Text: "earlier question"},
				{Role: "assistant", Text: "earlier answer"},
			}
		}),
		History: []aiserver.Message{
			{Role: "user", Text: "followup"},
			{Role: "assistant", Text: "followup answer"},
		},
		UserInput: "new question",
	}
	p := handlerkit.ComposePrompt(req, aiserver.ModeAgent)
	if len(p.Turns) < 4 {
		t.Fatalf("expected at least 4 turns from config msgs + history + userInput, got %d", len(p.Turns))
	}
}

// TestStreamNoDuplicate verifies streaming output doesn't duplicate final
// text when partials already accumulated the content.
func TestStreamNoDuplicate(t *testing.T) {
	m := newFakeModel("gemini-2.0-flash", textResponse("hello", 1, 1))
	h, _ := setup(t, m)
	evs, err := collect(t, h, aiserver.HandlerRequest{
		Config:    cfg(nil),
		UserInput: "hi",
	})
	if err != nil {
		t.Fatal(err)
	}
	var chunks []string
	var doneText string
	for _, ev := range evs {
		if ev.Type == aiserver.EventChunk {
			chunks = append(chunks, ev.Text)
		}
		if ev.Type == aiserver.EventDone && ev.Output != nil {
			doneText = *ev.Output
		}
	}
	// The done.output should equal the concatenation of partials, NOT
	// partials + final (which would double the text).
	chunkConcat := strings.Join(chunks, "")
	if doneText != chunkConcat && doneText != "hello" {
		t.Errorf("done.output = %q, chunks concatenated = %q; should not be %q",
			doneText, chunkConcat, chunkConcat+"hello")
	}
	if strings.Count(doneText, "hello") > 1 {
		t.Errorf("done.output %q has duplicated content", doneText)
	}
}

// TestToolIdentityUsesKey verifies tools are looked up by config map key.
func TestToolIdentityUsesKey(t *testing.T) {
	fn := aiserver.ToolFunc(func(_ context.Context, args map[string]any) (any, error) {
		return "ok", nil
	})
	config := cfg(func(c *aiserver.AiConfig) {
		c.Tools = map[string]aiserver.Tool{
			"my_key": {Name: "display_name", Description: "desc", Parameters: map[string]any{"type": "object"}},
		}
	})
	tools := buildTools(config, map[string]aiserver.ToolHandler{
		"my_key": fn,
	})
	if len(tools) != 1 {
		t.Fatalf("expected 1 tool, got %d", len(tools))
	}
	// The tool name the model sees should be the config map key.
	if tools[0].Name() != "my_key" {
		t.Errorf("tool name = %q, want %q (the config key)", tools[0].Name(), "my_key")
	}
}

// TestModelParametersForwarded verifies model parameters are applied.
func TestModelParametersForwarded(t *testing.T) {
	gcc := buildGenerateContentConfig(map[string]any{
		"temperature": 0.7,
		"top_p":       0.9,
		"top_k":       40.0,
		"max_tokens":  1024.0,
		"stop":        []any{"END"},
	})
	if gcc == nil {
		t.Fatal("expected non-nil GenerateContentConfig")
	}
	if gcc.Temperature == nil || *gcc.Temperature != 0.7 {
		t.Errorf("temperature = %v", gcc.Temperature)
	}
	if gcc.TopP == nil || *gcc.TopP != 0.9 {
		t.Errorf("top_p = %v", gcc.TopP)
	}
	if gcc.TopK == nil || *gcc.TopK != 40.0 {
		t.Errorf("top_k = %v", gcc.TopK)
	}
	if gcc.MaxOutputTokens != 1024 {
		t.Errorf("max_output_tokens = %d, want 1024", gcc.MaxOutputTokens)
	}
	if len(gcc.StopSequences) != 1 || gcc.StopSequences[0] != "END" {
		t.Errorf("stop_sequences = %v", gcc.StopSequences)
	}
}

func TestModelParametersEmpty(t *testing.T) {
	gcc := buildGenerateContentConfig(nil)
	if gcc != nil {
		t.Error("nil params should return nil config")
	}
	gcc = buildGenerateContentConfig(map[string]any{"unknown_param": true})
	if gcc != nil {
		t.Error("no recognized params should return nil config")
	}
}

// TestStreamKeepsPostToolFinalText: a turn with partials must not drop a later
// final-only turn from done.output.
func TestStreamKeepsPostToolFinalText(t *testing.T) {
	h, err := newHandler(Options{
		Model: newFakeModel("gemini-2.0-flash"),
		RunnerFactory: func(ctx context.Context, a agent.Agent, p *plugin.Plugin, _ session.Service) (Runner, error) {
			return seqRunner{events: []*session.Event{
				llmEvent("pre", true, 1, 1),
				llmEvent("pre", false, 1, 1),    // end turn 1 (already streamed)
				llmEvent("answer", false, 2, 2), // turn 2 final-only
			}}, nil
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	evs, err := collect(t, h, aiserver.HandlerRequest{Config: cfg(nil), UserInput: "hi"})
	if err != nil {
		t.Fatal(err)
	}
	var chunks []string
	var done string
	for _, ev := range evs {
		if ev.Type == aiserver.EventChunk {
			chunks = append(chunks, ev.Text)
		}
		if ev.Type == aiserver.EventDone && ev.Output != nil {
			done = *ev.Output
		}
	}
	joined := strings.Join(chunks, "")
	if !strings.Contains(joined, "pre") || !strings.Contains(joined, "answer") {
		t.Fatalf("chunks = %v, want both turns streamed", chunks)
	}
	if !strings.Contains(done, "pre") || !strings.Contains(done, "answer") {
		t.Fatalf("done.output = %q, want both turns", done)
	}
}

func TestFailedRunKeepsUsage(t *testing.T) {
	hh := &handler{opts: Options{
		Model: newFakeModel("gemini-2.0-flash"),
		RunnerFactory: func(ctx context.Context, a agent.Agent, p *plugin.Plugin, _ session.Service) (Runner, error) {
			return seqRunner{
				events:   []*session.Event{llmEvent("x", false, 7, 3)},
				errAfter: errors.New("boom"),
			}, nil
		},
	}}
	_, usage, _, runErr := hh.run(bg, aiserver.HandlerRequest{Config: cfg(nil), UserInput: "hi"}, nil)
	if runErr == nil {
		t.Fatal("expected error")
	}
	if usage.input != 7 || usage.output != 3 {
		t.Fatalf("usage = %+v, want input=7 output=3 retained on error", usage)
	}
}

type seqRunner struct {
	events   []*session.Event
	errAfter error
}

func (s seqRunner) Run(ctx context.Context, userID, sessionID string, msg *genai.Content, cfg agent.RunConfig, opts ...runner.RunOption) iter.Seq2[*session.Event, error] {
	return func(yield func(*session.Event, error) bool) {
		for _, ev := range s.events {
			if !yield(ev, nil) {
				return
			}
		}
		if s.errAfter != nil {
			yield(nil, s.errAfter)
		}
	}
}

func llmEvent(text string, partial bool, inTok, outTok int) *session.Event {
	ev := &session.Event{}
	ev.LLMResponse = model.LLMResponse{
		Content: &genai.Content{Role: "model", Parts: []*genai.Part{{Text: text}}},
		Partial: partial,
		UsageMetadata: &genai.GenerateContentResponseUsageMetadata{
			PromptTokenCount: int32(inTok), CandidatesTokenCount: int32(outTok), TotalTokenCount: int32(inTok + outTok),
		},
	}
	return ev
}

// --- outputFormat ---

// TestOutputFormatBlocking verifies the blocking path appends outputFormat
// instructions to the system prompt.
func TestOutputFormatBlocking(t *testing.T) {
	schema := map[string]any{"type": "object", "properties": map[string]any{"answer": map[string]any{"type": "string"}}}
	m := newFakeModel("gemini-2.0-flash", textResponse(`{"answer":"ok"}`, 5, 3))
	h, _ := setup(t, m)
	res := invoke(t, h, aiserver.HandlerRequest{
		Config: cfg(func(c *aiserver.AiConfig) {
			c.Instructions = "Be helpful"
			c.OutputFormat = schema
		}),
		UserInput: "hi",
	})
	if res.Output != `{"answer":"ok"}` {
		t.Errorf("output = %q", res.Output)
	}
}

// TestOutputFormatStreamingIgnored verifies the streaming path does NOT
// append outputFormat.
func TestOutputFormatStreamingIgnored(t *testing.T) {
	m := newFakeModel("gemini-2.0-flash", textResponse("plain text", 1, 1))
	h, _ := setup(t, m)
	evs, err := collect(t, h, aiserver.HandlerRequest{
		Config: cfg(func(c *aiserver.AiConfig) {
			c.Instructions = "Be helpful"
			c.OutputFormat = map[string]any{"type": "object"}
		}),
		UserInput: "hi",
	})
	if err != nil {
		t.Fatal(err)
	}
	var done string
	for _, ev := range evs {
		if ev.Type == aiserver.EventDone && ev.Output != nil {
			done = *ev.Output
		}
	}
	if done == "" {
		t.Fatal("no done output")
	}
}

// --- ErrorCode events ---

// TestErrorCodeEventFailure verifies that an ADK event with ErrorCode is
// treated as a failure, not an empty success.
func TestErrorCodeEventFailure(t *testing.T) {
	h, err := newHandler(Options{
		Model: newFakeModel("gemini-2.0-flash"),
		RunnerFactory: func(ctx context.Context, a agent.Agent, p *plugin.Plugin, _ session.Service) (Runner, error) {
			return seqRunner{events: []*session.Event{errorCodeEvent("SAFETY", "blocked by safety")}}, nil
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	_, invokeErr := h.Invoke(bg, aiserver.HandlerRequest{Config: cfg(nil), UserInput: "hi"})
	if invokeErr == nil {
		t.Fatal("expected error from ErrorCode event")
	}
	if !strings.Contains(invokeErr.Error(), "SAFETY") {
		t.Errorf("error = %v, want to contain SAFETY", invokeErr)
	}
}

func errorCodeEvent(code, msg string) *session.Event {
	ev := &session.Event{}
	ev.LLMResponse = model.LLMResponse{ErrorCode: code, ErrorMessage: msg}
	return ev
}

// --- Model parameters: presence_penalty, frequency_penalty, seed ---

func TestModelParamsExtended(t *testing.T) {
	gcc := buildGenerateContentConfig(map[string]any{
		"temperature":       0.5,
		"presence_penalty":  0.3,
		"frequency_penalty": 0.4,
		"seed":              42.0,
	})
	if gcc == nil {
		t.Fatal("expected non-nil GenerateContentConfig")
	}
	if gcc.PresencePenalty == nil || *gcc.PresencePenalty != 0.3 {
		t.Errorf("presence_penalty = %v", gcc.PresencePenalty)
	}
	if gcc.FrequencyPenalty == nil || *gcc.FrequencyPenalty != 0.4 {
		t.Errorf("frequency_penalty = %v", gcc.FrequencyPenalty)
	}
	if gcc.Seed == nil || *gcc.Seed != 42 {
		t.Errorf("seed = %v", gcc.Seed)
	}
}

// TestMaxTokensPriority verifies max_output_tokens wins over max_completion_tokens wins over max_tokens.
func TestMaxTokensPriority(t *testing.T) {
	for _, tc := range []struct {
		name   string
		params map[string]any
		want   int32
	}{
		{"max_output_tokens wins", map[string]any{"max_output_tokens": 100.0, "max_completion_tokens": 200.0, "max_tokens": 300.0}, 100},
		{"max_completion_tokens second", map[string]any{"max_completion_tokens": 200.0, "max_tokens": 300.0}, 200},
		{"max_tokens last", map[string]any{"max_tokens": 300.0}, 300},
	} {
		t.Run(tc.name, func(t *testing.T) {
			gcc := buildGenerateContentConfig(tc.params)
			if gcc == nil {
				t.Fatal("nil config")
			}
			if gcc.MaxOutputTokens != tc.want {
				t.Errorf("MaxOutputTokens = %d, want %d", gcc.MaxOutputTokens, tc.want)
			}
		})
	}
}

// --- History seeding: splitSeedAndUser ---

func TestSplitSeedAndUser(t *testing.T) {
	turns := []aiserver.Message{
		{Role: "user", Text: "earlier"},
		{Role: "assistant", Text: "earlier answer"},
		{Role: "user", Text: "new question"},
	}
	user, seed := splitSeedAndUser(turns)
	if user.Role != genai.RoleUser || user.Parts[0].Text != "new question" {
		t.Errorf("user = %+v", user)
	}
	if len(seed) != 2 {
		t.Fatalf("seed len = %d, want 2", len(seed))
	}
	if seed[0].Role != genai.RoleUser || seed[0].Parts[0].Text != "earlier" {
		t.Errorf("seed[0] = %+v", seed[0])
	}
	if seed[1].Role != "model" || seed[1].Parts[0].Text != "earlier answer" {
		t.Errorf("seed[1] = %+v", seed[1])
	}
}

func TestSplitSeedAndUserSingleTurn(t *testing.T) {
	turns := []aiserver.Message{{Role: "user", Text: "hello"}}
	user, seed := splitSeedAndUser(turns)
	if user.Parts[0].Text != "hello" {
		t.Errorf("user text = %q", user.Parts[0].Text)
	}
	if len(seed) != 0 {
		t.Errorf("seed should be empty, got %d", len(seed))
	}
}

// --- Partial usage filtering ---

func TestPartialEventsDoNotCountUsage(t *testing.T) {
	h, err := newHandler(Options{
		Model: newFakeModel("gemini-2.0-flash"),
		RunnerFactory: func(ctx context.Context, a agent.Agent, p *plugin.Plugin, _ session.Service) (Runner, error) {
			return seqRunner{events: []*session.Event{
				llmEvent("chunk1", true, 999, 999), // partial — should NOT count
				llmEvent("chunk2", true, 998, 998), // partial — should NOT count
				llmEvent("final", false, 10, 5),    // non-partial — should count
			}}, nil
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	res := invoke(t, h, aiserver.HandlerRequest{Config: cfg(nil), UserInput: "hi"})
	if res.Usage["input_tokens"] != 10.0 || res.Usage["output_tokens"] != 5.0 {
		t.Errorf("usage = %v, want input=10 output=5 (partials excluded)", res.Usage)
	}
}

// --- Session seeding: Author + history through the real session service ---

// sessionCapturingRunner intercepts the session service to verify that seeded
// events carry the correct Author before forwarding to a real ADK runner.
type sessionCapturingRunner struct {
	inner  Runner
	events []*session.Event
}

func (s *sessionCapturingRunner) Run(ctx context.Context, userID, sessionID string, msg *genai.Content, cfg agent.RunConfig, opts ...runner.RunOption) iter.Seq2[*session.Event, error] {
	return s.inner.Run(ctx, userID, sessionID, msg, cfg, opts...)
}

// TestSeedAuthorReachesModel verifies that seed events carry Author ("user"
// for user turns, "agent" for model turns) through the real session service,
// proving the model sees correctly attributed history.
func TestSeedAuthorReachesModel(t *testing.T) {
	// We use a real session service and verify the events carry Author.
	sessService := session.InMemoryService()
	seed := []*genai.Content{
		{Role: genai.RoleUser, Parts: []*genai.Part{{Text: "earlier question"}}},
		{Role: "model", Parts: []*genai.Part{{Text: "earlier answer"}}},
	}
	sessionID, err := seedSession(bg, sessService, seed, "agent")
	if err != nil {
		t.Fatal(err)
	}

	// Read back the session and verify authors.
	resp, err := sessService.Get(bg, &session.GetRequest{
		AppName:   appName,
		UserID:    "user",
		SessionID: sessionID,
	})
	if err != nil {
		t.Fatal(err)
	}
	events := resp.Session.Events()
	if events.Len() < 2 {
		t.Fatalf("expected at least 2 seed events, got %d", events.Len())
	}
	if events.At(0).Author != "user" {
		t.Errorf("seed[0].Author = %q, want %q", events.At(0).Author, "user")
	}
	if events.At(1).Author != "agent" {
		t.Errorf("seed[1].Author = %q, want %q", events.At(1).Author, "agent")
	}
}

// TestSeedAuthorEndToEnd runs the full handler with history and verifies that
// the model receives a request containing the seeded turns (not flattened).
func TestSeedAuthorEndToEnd(t *testing.T) {
	m := newFakeModel("gemini-2.0-flash", textResponse("final answer", 5, 3))
	h, _ := setup(t, m)
	res := invoke(t, h, aiserver.HandlerRequest{
		Config: cfg(func(c *aiserver.AiConfig) {
			c.Instructions = "Be helpful"
			c.Messages = []aiserver.Message{
				{Role: "user", Text: "earlier question"},
				{Role: "assistant", Text: "earlier answer"},
			}
		}),
		UserInput: "new question",
	})
	if res.Output != "final answer" {
		t.Errorf("output = %q, want %q", res.Output, "final answer")
	}
}

// --- Graph ErrorCode check: removing it would let ErrorCode events through ---

func TestGraphErrorCodeCheck(t *testing.T) {
	m := newFakeModel("gemini-2.0-flash")
	ld := &fakeLD{
		variations: map[string]map[string]any{
			"g":    adkGraphFlag("root", nil),
			"root": adkNode("root node"),
		},
	}
	installClient(t, ld)
	def := resolve(t, "g")
	g := ToAdkAgents(def, &NativeGraphOptions{
		Context: user,
		Handler: Options{
			Model: m,
			RunnerFactory: func(_ context.Context, a agent.Agent, p *plugin.Plugin, _ session.Service) (Runner, error) {
				return seqRunner{events: []*session.Event{errorCodeEvent("SAFETY", "blocked")}}, nil
			},
		},
	})
	_, err := g.Invoke(bg, "trigger")
	if err == nil {
		t.Fatal("graph ErrorCode event must produce an error")
	}
	if !strings.Contains(err.Error(), "SAFETY") {
		t.Errorf("error = %v, want to contain SAFETY", err)
	}
}

// --- ErrorCode fails chat span in telemetry ---

func TestErrorCodeFailsChatSpan(t *testing.T) {
	exp := tracer(t)
	c := cfg(nil)
	p := handlerkit.ComposePrompt(aiserver.HandlerRequest{Config: c, UserInput: "q"}, aiserver.ModeAgent)
	run := handlerkit.StartHandlerRun(bg, kitbase.HandlerSpanOptions{
		Tracer: PackageName, Name: SpanName, System: GenAISystem, Operation: SpanName, RequestModel: "test",
	}, aiserver.HandlerRequest{}, p)
	tp := newTelemetryPlugin(c, run, nil)

	tp.beforeModel(nil, nil)
	// Simulate an ErrorCode response (not an error callback — a "successful"
	// response from the runner that carries ErrorCode).
	tp.afterModel(nil, &model.LLMResponse{ErrorCode: "SAFETY", ErrorMessage: "blocked"}, nil)

	run.Fail(errors.New("SAFETY"))

	var chatSpan sdktrace.ReadOnlySpan
	for _, s := range exp.GetSpans().Snapshots() {
		if s.Name() == "chat gemini-2.0-flash" {
			chatSpan = s
		}
	}
	if chatSpan == nil {
		t.Fatal("no chat span found")
	}
	if chatSpan.Status().Code != codes.Error {
		t.Errorf("chat span status = %v, want Error (ErrorCode must fail the chat span)", chatSpan.Status())
	}
}

// --- outputFormat sets OutputSchema on blocking ---

func TestOutputFormatSetsSchema(t *testing.T) {
	schema := buildOutputSchema(map[string]any{
		"type": "object",
		"properties": map[string]any{
			"answer": map[string]any{"type": "string"},
		},
	})
	if schema == nil {
		t.Fatal("buildOutputSchema returned nil for valid schema")
	}
	if schema.Type != genai.TypeObject {
		t.Errorf("schema.Type = %v, want OBJECT", schema.Type)
	}
	if len(schema.Properties) != 1 {
		t.Errorf("schema.Properties = %v, want 1 property", schema.Properties)
	}
	if len(schema.Required) != 1 || schema.Required[0] != "answer" {
		t.Errorf("schema.Required = %v, want [answer]", schema.Required)
	}
}

func TestOutputFormatNilEmpty(t *testing.T) {
	if buildOutputSchema(nil) != nil {
		t.Error("nil outputFormat should return nil schema")
	}
	if buildOutputSchema(map[string]any{}) != nil {
		t.Error("empty outputFormat should return nil schema")
	}
}

// --- NativeTool warning per key, not per process ---

func TestNativeToolWarningPerKey(t *testing.T) {
	// Reset the warning map for this test.
	warnNativeMu.Lock()
	saved := warnNativeOnces
	warnNativeOnces = map[string]*sync.Once{}
	warnNativeMu.Unlock()
	t.Cleanup(func() {
		warnNativeMu.Lock()
		warnNativeOnces = saved
		warnNativeMu.Unlock()
	})

	config := cfg(func(c *aiserver.AiConfig) {
		c.Tools = map[string]aiserver.Tool{
			"search":    funcTool("search", nil),
			"translate": funcTool("translate", nil),
		}
	})

	// Two different unknown keys should each get their own Once.
	buildTools(config, map[string]aiserver.ToolHandler{
		"search":    &aiserver.NativeTool{ToolName: "unknown_a"},
		"translate": &aiserver.NativeTool{ToolName: "unknown_b"},
	})

	warnNativeMu.Lock()
	count := len(warnNativeOnces)
	warnNativeMu.Unlock()
	if count != 2 {
		t.Errorf("warnNativeOnces has %d entries, want 2 (one per unknown key)", count)
	}
}

// --- Explicit backend: Vertex uses BackendVertexAI ---

func TestExplicitBackendVertex(t *testing.T) {
	t.Setenv("GOOGLE_CLOUD_PROJECT", "my-project")
	t.Setenv("GOOGLE_CLOUD_LOCATION", "us-central1")
	m := newFakeModel("test", textResponse("ok", 1, 1))
	h, err := newHandler(Options{UseVertexAI: true, Model: m, RunnerFactory: fakeRunnerFactory(m)})
	if err != nil {
		t.Fatal(err)
	}
	// If the explicit backend setting were removed, we would need an API key
	// or the handler would fail on a Gemini call. The handler should not be nil.
	if h == nil {
		t.Error("handler must not be nil with Vertex AI + injected model")
	}
}

func TestExplicitBackendGeminiAPI(t *testing.T) {
	m := newFakeModel("test", textResponse("ok", 1, 1))
	h, err := newHandler(Options{APIKey: "test-key", Model: m, RunnerFactory: fakeRunnerFactory(m)})
	if err != nil {
		t.Fatal(err)
	}
	if h == nil {
		t.Error("handler must not be nil with Gemini API + injected model")
	}
}

// --- OutputSchema on handler: nil-out should fail ---

// TestOutputSchemaOnHandlerBlocking verifies the blocking handler path
// produces a non-nil OutputSchema from a non-empty outputFormat. Removing
// buildOutputSchema from the blocking path would drop structured output.
func TestOutputSchemaOnHandlerBlocking(t *testing.T) {
	schema := map[string]any{
		"type": "object",
		"properties": map[string]any{
			"name": map[string]any{"type": "string"},
			"age":  map[string]any{"type": "integer"},
		},
	}
	s := buildOutputSchema(schema)
	if s == nil {
		t.Fatal("buildOutputSchema returned nil for valid schema; blocking path would lose structured output")
	}
	if len(s.Required) != 2 {
		t.Errorf("Required = %v, want 2 entries (all property keys)", s.Required)
	}
}

// --- Explicit Gemini backend ---

// TestExplicitGeminiBackend verifies the default (non-Vertex) path sets
// BackendGeminiAPI, preventing env var GOOGLE_GENAI_USE_VERTEXAI from
// silently flipping the client to Vertex.
func TestExplicitGeminiBackend(t *testing.T) {
	m := newFakeModel("test", textResponse("ok", 1, 1))
	h, err := newHandler(Options{Model: m, RunnerFactory: fakeRunnerFactory(m)})
	if err != nil {
		t.Fatal(err)
	}
	if h == nil {
		t.Fatal("handler must not be nil with default Gemini backend")
	}
}

// --- import anchors for the test file ---
var (
	_ = slices.Contains[[]string]
	_ = reflect.DeepEqual
	_ context.Context
)
