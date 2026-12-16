// Package googleadkagents is the Google ADK agent-mode handler for aiserver
// (providesFor wildcard/agent). It drives a Google ADK runner with an
// LlmAgent, wiring hook-based telemetry via an ADK plugin.
//
// Gemini (Developer API) is the default; Vertex AI is an explicit opt-in.
// Non-Gemini models require an injected Model because Go ADK has no LiteLLM
// adapter yet.
package googleadkagents

import (
	"context"
	"errors"
	"fmt"
	"iter"
	"log"
	"os"
	"strings"

	"github.com/launchdarkly/go-sdk-common/v3/ldcontext"
	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/agent/llmagent"
	"google.golang.org/adk/v2/model"
	"google.golang.org/adk/v2/model/gemini"
	"google.golang.org/adk/v2/plugin"
	"google.golang.org/adk/v2/runner"
	"google.golang.org/adk/v2/session"
	"google.golang.org/adk/v2/tool"
	"google.golang.org/adk/v2/tool/functiontool"
	"google.golang.org/genai"

	"github.com/launchdarkly/go-ai-sdk/aiserver"
	"github.com/launchdarkly/go-ai-sdk/internal/handlerkit"
	"github.com/launchdarkly/go-ai-sdk/internal/kitbase"
	"github.com/launchdarkly/go-ai-sdk/internal/sdkapi"
)

const (
	// PackageName is this package's identity for $ld:ai:sdk:info and $ld:ai:sdk:usage.
	PackageName = "github.com/launchdarkly/go-ai-sdk/googleadkagents"
	// PackageVersion is this package's release version.
	PackageVersion = "0.1.0" // x-release-please-version
	// SpanName is the root span name.
	SpanName = "invoke_agent"
	// GenAISystem is gen_ai.system on every span.
	GenAISystem = "google_adk"
	// appName is the ADK runner app name.
	appName = "launchdarkly"
)

var (
	// ErrNonGeminiNoModel is returned when a non-Gemini provider is configured
	// without an injected Model.
	ErrNonGeminiNoModel = errors.New("googleadkagents: non-Gemini models require an injected Model (no LiteLLM in Go ADK)")
	// ErrVertexAPIKey is returned when UseVertexAI is set together with an API key.
	ErrVertexAPIKey = errors.New("googleadkagents: Vertex AI does not use an API key; set UseVertexAI without APIKey")
	// ErrVertexMissingProject is returned when UseVertexAI lacks Project+Location.
	ErrVertexMissingProject = errors.New("googleadkagents: Vertex AI requires Project and Location (arguments or GOOGLE_CLOUD_PROJECT / GOOGLE_CLOUD_LOCATION)")
	// ErrNoRoot is returned by the native graph runner for a graph without a root node.
	ErrNoRoot = errors.New("googleadkagents: agent graph has no root node")
	// ErrNilGraph is returned by the native graph runner for a nil definition.
	ErrNilGraph = errors.New("googleadkagents: agent graph definition is nil")
)

// ProvidesFor is the variation provider/mode this handler serves: wildcard agent.
var ProvidesFor = aiserver.ProvidesFor{Provider: "*", Mode: aiserver.ModeAgent}

// _GOOGLE_PROVIDERS maps provider names that use GCP Gemini.
var googleProviders = map[string]bool{
	"google": true, "gemini": true, "vertex": true, "google-genai": true, "gcp.gemini": true, "": true,
}

func init() { handlerkit.RegisterAiSdkPackage(PackageName, PackageVersion) }

// RunnerFactory builds a runner from an agent and a plugin. It is an
// injectable seam so tests can replace the ADK runtime.
type RunnerFactory func(ctx context.Context, a agent.Agent, p *plugin.Plugin) (Runner, error)

// Runner abstracts the ADK runner for testability.
type Runner interface {
	Run(ctx context.Context, userID, sessionID string, msg *genai.Content, cfg agent.RunConfig, opts ...runner.RunOption) iter.Seq2[*session.Event, error]
}

// Options configure NewHandler and the convenience wrappers.
type Options struct {
	// APIKey is a Gemini API key. Ignored when Model is set or UseVertexAI is true.
	APIKey string
	// UseVertexAI enables Vertex AI instead of the Developer API.
	UseVertexAI bool
	// Project is the Google Cloud project for Vertex AI.
	Project string
	// Location is the Google Cloud region for Vertex AI.
	Location string
	// Model is an injected ADK model. When set, APIKey / UseVertexAI are ignored
	// for model construction.
	Model model.LLM
	// CaptureContent gates prompt, completion, tool and judge-explanation
	// content on spans. CaptureDefault follows aiserver.Configure, else on.
	CaptureContent aiserver.ContentCapture
	// RunnerFactory overrides the default ADK runner construction, primarily for tests.
	RunnerFactory RunnerFactory
}

// NewHandler returns the Google ADK agent handler (createGoogleAdkAgentsHandler).
func NewHandler(opts Options) (*aiserver.ProviderHandler, error) {
	handlerkit.ReportUsage("google-adk-agents.createGoogleAdkAgentsHandler", PackageName, PackageVersion)
	return newHandler(opts)
}

func newHandler(opts Options) (*aiserver.ProviderHandler, error) {
	if opts.UseVertexAI {
		opts.Project, opts.Location = vertexTarget(opts.Project, opts.Location)
		if opts.Project == "" || opts.Location == "" {
			return nil, ErrVertexMissingProject
		}
		if opts.APIKey != "" {
			return nil, ErrVertexAPIKey
		}
	}
	h := &handler{opts: opts}
	return sdkapi.CreateHandler(ProvidesFor, h.invoke, h.stream, opts.CaptureContent), nil
}

type handler struct {
	opts Options
}

// resolveModel builds or selects the LLM for the given config.
func (h *handler) resolveModel(ctx context.Context, cfg aiserver.AiConfig) (model.LLM, error) {
	if h.opts.Model != nil {
		return h.opts.Model, nil
	}
	providerName := strings.ToLower(cfg.Provider.Name)
	modelName := cfg.Model.Name
	if !googleProviders[providerName] {
		return nil, fmt.Errorf("%w: provider %q model %q", ErrNonGeminiNoModel, providerName, modelName)
	}
	clientCfg := &genai.ClientConfig{}
	if h.opts.UseVertexAI {
		clientCfg.Backend = genai.BackendVertexAI
		clientCfg.Project = h.opts.Project
		clientCfg.Location = h.opts.Location
	} else if h.opts.APIKey != "" {
		clientCfg.APIKey = h.opts.APIKey
		clientCfg.Backend = genai.BackendGeminiAPI
	}
	return gemini.NewModel(ctx, modelName, clientCfg)
}

// servingProvider returns gen_ai.provider.name.
func servingProvider(providerName string) string {
	name := strings.ToLower(providerName)
	if name == "" || googleProviders[name] {
		return "gcp.gemini"
	}
	if name == "bedrock" {
		return "aws.bedrock"
	}
	return name
}

// buildAgent constructs an ADK LlmAgent from the aiserver config.
func (h *handler) buildAgent(ctx context.Context, req aiserver.HandlerRequest, instruction string, m model.LLM) (agent.Agent, error) {
	tools := buildTools(req.Config, req.ToolHandlers)
	agentCfg := llmagent.Config{
		Name:        "agent",
		Model:       m,
		Instruction: instruction,
		Tools:       tools,
	}
	return llmagent.New(agentCfg)
}

// buildRunner creates the ADK runner with the telemetry plugin.
func (h *handler) buildRunner(ctx context.Context, a agent.Agent, p *plugin.Plugin) (Runner, error) {
	if h.opts.RunnerFactory != nil {
		return h.opts.RunnerFactory(ctx, a, p)
	}
	r, err := runner.New(runner.Config{
		AppName:           appName,
		Agent:             a,
		SessionService:    session.InMemoryService(),
		AutoCreateSession: true,
		PluginConfig: runner.PluginConfig{
			Plugins: []*plugin.Plugin{p},
		},
	})
	if err != nil {
		return nil, fmt.Errorf("googleadkagents: %w", err)
	}
	return r, nil
}

func (h *handler) run(ctx context.Context, req aiserver.HandlerRequest, onText func(string) bool) (output string, usage usageAccum, abandoned bool, err error) {
	cfg := req.Config
	p := handlerkit.ComposePrompt(req, aiserver.ModeAgent)
	span := handlerkit.StartHandlerRun(ctx, kitbase.HandlerSpanOptions{
		Tracer:       PackageName,
		Name:         SpanName,
		System:       GenAISystem,
		Operation:    SpanName,
		RequestModel: cfg.Model.Name,
		ProviderName: servingProvider(cfg.Provider.Name),
	}, req, p)
	defer span.EndOnPanic()
	onText = span.Consumer(onText)

	m, err := h.resolveModel(span.Context(), cfg)
	if err != nil {
		span.Fail(err)
		return "", usageAccum{}, false, err
	}

	tp := newTelemetryPlugin(cfg, span, req.ToolHandlers)
	tp.instruction = p.System

	adkPlugin, err := plugin.New(plugin.Config{
		Name:                 "launchdarkly",
		BeforeModelCallback:  tp.beforeModel,
		AfterModelCallback:   tp.afterModel,
		OnModelErrorCallback: tp.onModelError,
		BeforeToolCallback:   tp.beforeTool,
		AfterToolCallback:    tp.afterTool,
		OnToolErrorCallback:  tp.onToolError,
	})
	if err != nil {
		span.Fail(err)
		return "", usageAccum{}, false, fmt.Errorf("googleadkagents: plugin: %w", err)
	}

	a, err := h.buildAgent(span.Context(), req, p.System, m)
	if err != nil {
		span.Fail(err)
		return "", usageAccum{}, false, fmt.Errorf("googleadkagents: agent: %w", err)
	}

	r, err := h.buildRunner(span.Context(), a, adkPlugin)
	if err != nil {
		span.Fail(err)
		return "", usageAccum{}, false, err
	}

	userMsg := &genai.Content{
		Role:  genai.RoleUser,
		Parts: []*genai.Part{{Text: req.UserInput}},
	}

	var streamingMode agent.StreamingMode
	if onText != nil {
		streamingMode = agent.StreamingModeSSE
	}

	var lastText string
	var allText strings.Builder

	for ev, runErr := range r.Run(span.Context(), "user", "", userMsg, agent.RunConfig{StreamingMode: streamingMode}) {
		if runErr != nil {
			span.Fail(runErr)
			return "", usageAccum{}, false, runErr
		}
		if ev == nil {
			continue
		}

		text := eventText(ev)
		um := eventUsage(ev)
		usage.add(um)

		if ev.LLMResponse.Partial {
			if text != "" && onText != nil {
				if !onText(text) {
					span.Abandon()
					return "", usage, true, nil
				}
			}
			allText.WriteString(text)
			continue
		}

		if isFinal(ev) {
			lastText = text
		}
		if text != "" && !ev.LLMResponse.Partial {
			allText.WriteString(text)
		}
	}

	if onText != nil {
		output = allText.String()
	} else {
		output = lastText
	}

	span.Finish(cfg.Model.Name, output)
	return output, usage, false, nil
}

func (h *handler) invoke(ctx context.Context, req aiserver.HandlerRequest) (aiserver.HandlerResult, error) {
	output, usage, _, err := h.run(ctx, req, nil)
	if err != nil {
		return aiserver.HandlerResult{}, err
	}
	return aiserver.HandlerResult{Output: output, Usage: usage.raw()}, nil
}

func (h *handler) stream(ctx context.Context, req aiserver.HandlerRequest) iter.Seq2[aiserver.HandlerStreamEvent, error] {
	return func(yield func(aiserver.HandlerStreamEvent, error) bool) {
		output, usage, abandoned, err := h.run(ctx, req, func(t string) bool {
			return yield(aiserver.HandlerStreamEvent{Type: aiserver.EventChunk, Text: t}, nil)
		})
		if abandoned {
			return
		}
		if err != nil {
			yield(aiserver.HandlerStreamEvent{}, err)
			return
		}
		yield(aiserver.HandlerStreamEvent{Type: aiserver.EventDone, Output: &output, Usage: usage.raw()}, nil)
	}
}

// --- Convenience wrappers ---

// InvokeOptions are the optional arguments to GoogleAdkAgents.
type InvokeOptions struct {
	ToolHandlers map[string]aiserver.ToolHandler
	Registry     *aiserver.Registry
	SkipJudges   bool
	Variables    map[string]any
	Handler      Options
}

// GoogleAdkAgents invokes configKey through a fresh Google ADK agent handler (googleAdkAgents).
func GoogleAdkAgents(ctx context.Context, configKey, userInput string, userCtx ldcontext.Context, opts *InvokeOptions) (aiserver.ProviderResponse, error) {
	handlerkit.ReportUsage("google-adk-agents.googleAdkAgents", PackageName, PackageVersion)
	if opts == nil {
		opts = &InvokeOptions{}
	}
	h, err := newHandler(opts.Handler)
	if err != nil {
		return aiserver.ProviderResponse{}, err
	}
	return sdkapi.Config(aiserver.ConfigArgs{
		Key: configKey, Handlers: []*aiserver.ProviderHandler{h},
		ToolHandlers: opts.ToolHandlers, Registry: opts.Registry, SkipJudges: opts.SkipJudges,
	}).Invoke(ctx, userInput, userCtx, aiserver.WithVariables(opts.Variables))
}

// --- Tools ---

// buildTools constructs ADK tools from the config's tool catalog and the registered handlers.
func buildTools(cfg aiserver.AiConfig, handlers map[string]aiserver.ToolHandler) []tool.Tool {
	var tools []tool.Tool
	for key, spec := range cfg.Tools {
		name := spec.Name
		if name == "" {
			name = key
		}
		fn := handlers[name]
		if fn == nil {
			fn = handlers[key]
		}
		if fn == nil {
			continue
		}
		switch nt := fn.(type) {
		case *aiserver.NativeTool:
			bt := builtinTool(nt.ToolName)
			if bt != nil {
				tools = append(tools, bt)
			} else {
				log.Printf("googleadkagents: NativeTool %q not found as an ADK built-in; skipping", nt.ToolName)
			}
		case aiserver.ToolFunc:
			ft := makeFunctionTool(name, spec.Description, nt)
			if ft != nil {
				tools = append(tools, ft)
			}
		}
	}
	return tools
}

// makeFunctionTool wraps a ToolFunc as an ADK FunctionTool.
func makeFunctionTool(name, description string, fn aiserver.ToolFunc) tool.Tool {
	wrapper := func(ctx agent.Context, args map[string]any) (map[string]any, error) {
		result, err := fn(ctx, args)
		if err != nil {
			return nil, err
		}
		switch v := result.(type) {
		case map[string]any:
			return v, nil
		case string:
			return map[string]any{"result": v}, nil
		default:
			return map[string]any{"result": fmt.Sprintf("%v", v)}, nil
		}
	}
	t, err := functiontool.New(functiontool.Config{Name: name, Description: description}, wrapper)
	if err != nil {
		log.Printf("googleadkagents: failed to create function tool %q: %v", name, err)
		return nil
	}
	return t
}

// builtinTool looks up an ADK exported built-in by name. Returns nil if not found.
func builtinTool(name string) tool.Tool {
	// ADK built-ins are exported from the tool package's sub-packages.
	// In Go ADK v2, built-ins like google_search are in tool/googlesearch etc.
	// For now we return nil; the caller warns and skips.
	return nil
}

// --- Helpers ---

// vertexTarget resolves Project and Location from args or environment.
func vertexTarget(project, location string) (string, string) {
	if project == "" {
		project = os.Getenv("GOOGLE_CLOUD_PROJECT")
	}
	if location == "" {
		location = os.Getenv("GOOGLE_CLOUD_LOCATION")
	}
	return project, location
}

// eventText extracts text from an ADK session event.
func eventText(ev *session.Event) string {
	if ev == nil {
		return ""
	}
	content := ev.LLMResponse.Content
	if content == nil {
		return ""
	}
	var b strings.Builder
	for _, part := range content.Parts {
		if part != nil && part.Text != "" {
			b.WriteString(part.Text)
		}
	}
	return b.String()
}

// eventUsage extracts usage metadata from an ADK event.
func eventUsage(ev *session.Event) usageCounts {
	if ev == nil {
		return usageCounts{}
	}
	um := ev.LLMResponse.UsageMetadata
	if um == nil {
		return usageCounts{}
	}
	input := int(um.PromptTokenCount)
	output := int(um.CandidatesTokenCount)
	total := int(um.TotalTokenCount)
	if total == 0 && (input > 0 || output > 0) {
		total = input + output
	}
	return usageCounts{input: input, output: output, total: total}
}

// isFinal checks if the event is a final response.
func isFinal(ev *session.Event) bool {
	if ev.LLMResponse.Partial {
		return false
	}
	return ev.LLMResponse.Content != nil
}

// usageCounts holds per-event token counts.
type usageCounts struct{ input, output, total int }

// usageAccum accumulates usage across events.
type usageAccum struct{ input, output, total int }

func (u *usageAccum) add(c usageCounts) {
	u.input += c.input
	u.output += c.output
	u.total += c.total
}

func (u usageAccum) raw() map[string]any {
	return map[string]any{
		"input_tokens":  float64(u.input),
		"output_tokens": float64(u.output),
		"total_tokens":  float64(u.total),
	}
}
