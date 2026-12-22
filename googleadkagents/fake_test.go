package googleadkagents

import (
	"context"
	"encoding/json"
	"iter"
	"strings"
	"sync"
	"testing"

	"github.com/launchdarkly/go-sdk-common/v3/ldcontext"
	"github.com/launchdarkly/go-sdk-common/v3/ldvalue"
	"go.opentelemetry.io/otel"
	sdktrace "go.opentelemetry.io/otel/sdk/trace"
	"go.opentelemetry.io/otel/sdk/trace/tracetest"
	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/model"
	"google.golang.org/adk/v2/plugin"
	"google.golang.org/adk/v2/runner"
	"google.golang.org/adk/v2/session"
	"google.golang.org/genai"

	"github.com/launchdarkly/go-ai-sdk/aiserver"
)

var bg = context.Background()

// fakeModel is a test model that returns canned responses.
type fakeModel struct {
	name      string
	mu        sync.Mutex
	responses []*model.LLMResponse
	callIndex int
	requests  []*model.LLMRequest
}

func newFakeModel(name string, responses ...*model.LLMResponse) *fakeModel {
	return &fakeModel{name: name, responses: responses}
}

func (m *fakeModel) Name() string                     { return m.name }
func (m *fakeModel) Capabilities() model.Capabilities { return model.Capabilities{} }

func (m *fakeModel) GenerateContent(ctx context.Context, req *model.LLMRequest, stream bool) iter.Seq2[*model.LLMResponse, error] {
	return func(yield func(*model.LLMResponse, error) bool) {
		m.mu.Lock()
		idx := m.callIndex
		m.callIndex++
		m.requests = append(m.requests, req)
		m.mu.Unlock()

		if idx >= len(m.responses) {
			yield(nil, context.DeadlineExceeded)
			return
		}
		resp := m.responses[idx]

		if stream && resp.Content != nil {
			text := contentText(resp.Content)
			if text != "" {
				for i, ch := range text {
					partial := &model.LLMResponse{
						Content: &genai.Content{
							Role:  "model",
							Parts: []*genai.Part{{Text: string(ch)}},
						},
						Partial:       true,
						UsageMetadata: nil,
					}
					if !yield(partial, nil) {
						return
					}
					_ = i
				}
			}
		}
		yield(resp, nil)
	}
}

func contentText(c *genai.Content) string {
	var b strings.Builder
	for _, p := range c.Parts {
		if p != nil && p.Text != "" {
			b.WriteString(p.Text)
		}
	}
	return b.String()
}

func textResponse(text string, inputTokens, outputTokens int) *model.LLMResponse {
	return &model.LLMResponse{
		Content: &genai.Content{
			Role:  "model",
			Parts: []*genai.Part{{Text: text}},
		},
		UsageMetadata: &genai.GenerateContentResponseUsageMetadata{
			PromptTokenCount:     int32(inputTokens),
			CandidatesTokenCount: int32(outputTokens),
			TotalTokenCount:      int32(inputTokens + outputTokens),
		},
	}
}

func toolCallResponse(name, argsJSON string) *model.LLMResponse {
	var args map[string]any
	_ = json.Unmarshal([]byte(argsJSON), &args)
	return &model.LLMResponse{
		Content: &genai.Content{
			Role: "model",
			Parts: []*genai.Part{{
				FunctionCall: &genai.FunctionCall{
					Name: name,
					Args: args,
				},
			}},
		},
	}
}

// fakeRunnerFactory wraps a fakeModel in a real ADK runner with the given plugin.
func fakeRunnerFactory(m model.LLM) RunnerFactory {
	return func(ctx context.Context, a agent.Agent, p *plugin.Plugin, ss session.Service) (Runner, error) {
		plugins := []*plugin.Plugin{}
		if p != nil {
			plugins = append(plugins, p)
		}
		if ss == nil {
			ss = session.InMemoryService()
		}
		r, err := runner.New(runner.Config{
			AppName:           appName,
			Agent:             a,
			SessionService:    ss,
			AutoCreateSession: true,
			PluginConfig: runner.PluginConfig{
				Plugins: plugins,
			},
		})
		if err != nil {
			return nil, err
		}
		return r, nil
	}
}

// tracer routes spans to a fresh in-memory exporter for the test.
func tracer(t *testing.T) *tracetest.InMemoryExporter {
	t.Helper()
	exp := tracetest.NewInMemoryExporter()
	prev := otel.GetTracerProvider()
	otel.SetTracerProvider(sdktrace.NewTracerProvider(sdktrace.WithSyncer(exp)))
	t.Cleanup(func() { otel.SetTracerProvider(prev) })
	return exp
}

func spansByName(exp *tracetest.InMemoryExporter) map[string][]sdktrace.ReadOnlySpan {
	out := map[string][]sdktrace.ReadOnlySpan{}
	for _, s := range exp.GetSpans().Snapshots() {
		out[s.Name()] = append(out[s.Name()], s)
	}
	return out
}

func attrs(s sdktrace.ReadOnlySpan) map[string]string {
	out := map[string]string{}
	for _, a := range s.Attributes() {
		out[string(a.Key)] = a.Value.Emit()
	}
	return out
}

type trackCall struct {
	event string
	ctx   ldcontext.Context
	value float64
	data  map[string]any
}

type fakeLD struct {
	variations map[string]map[string]any
	fallback   map[string]any
	mu         sync.Mutex
	keys       []string
	tracks     []trackCall
}

func (f *fakeLD) JSONVariation(key string, _ ldcontext.Context, def ldvalue.Value) (ldvalue.Value, error) {
	f.mu.Lock()
	f.keys = append(f.keys, key)
	f.mu.Unlock()
	v, ok := f.variations[key]
	if !ok {
		v = f.fallback
	}
	if v == nil {
		return def, nil
	}
	b, _ := json.Marshal(v)
	return ldvalue.Parse(b), nil
}

func (f *fakeLD) TrackMetric(event string, c ldcontext.Context, v float64, data ldvalue.Value) error {
	var d map[string]any
	_ = json.Unmarshal([]byte(data.JSONString()), &d)
	f.mu.Lock()
	defer f.mu.Unlock()
	f.tracks = append(f.tracks, trackCall{event, c, v, d})
	return nil
}

func (f *fakeLD) Flush()       {}
func (f *fakeLD) Close() error { return nil }

func (f *fakeLD) events(event string) []trackCall {
	f.mu.Lock()
	defer f.mu.Unlock()
	var out []trackCall
	for _, t := range f.tracks {
		if t.event == event {
			out = append(out, t)
		}
	}
	return out
}

func (f *fakeLD) usageHelpers() []string {
	var out []string
	for _, t := range f.events("$ld:ai:sdk:usage") {
		out = append(out, t.data["helper"].(string))
	}
	return out
}

func installClient(t *testing.T, fake *fakeLD) *tracetest.InMemoryExporter {
	t.Helper()
	_ = aiserver.Shutdown(bg)
	if _, err := aiserver.InitWithClient(bg, fake, aiserver.InitOptions{OTLPEndpoint: "http://127.0.0.1:1/v1/traces"}); err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = aiserver.Shutdown(bg) })
	return tracer(t)
}

func cfg(extra func(*aiserver.AiConfig)) aiserver.AiConfig {
	c := aiserver.AiConfig{Model: aiserver.Model{Name: "gemini-2.0-flash"}}
	c.Provider.Name = "Google"
	if extra != nil {
		extra(&c)
	}
	return c
}

func instructions(s string) func(*aiserver.AiConfig) {
	return func(c *aiserver.AiConfig) { c.Instructions = s }
}

func funcTool(desc string, params map[string]any) aiserver.Tool {
	return aiserver.Tool{Type: "function", Description: desc, Parameters: params}
}

func invoke(t *testing.T, h *aiserver.ProviderHandler, req aiserver.HandlerRequest) aiserver.HandlerResult {
	t.Helper()
	res, err := h.Invoke(bg, req)
	if err != nil {
		t.Fatal(err)
	}
	return res
}

func collect(t *testing.T, h *aiserver.ProviderHandler, req aiserver.HandlerRequest) ([]aiserver.HandlerStreamEvent, error) {
	t.Helper()
	var evs []aiserver.HandlerStreamEvent
	for ev, err := range h.Stream(bg, req) {
		if err != nil {
			return evs, err
		}
		evs = append(evs, ev)
	}
	return evs, nil
}
