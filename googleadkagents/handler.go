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
	"encoding/json"
	"errors"
	"fmt"
	"iter"
	"log"
	"os"
	"slices"
	"strings"
	"sync"

	"github.com/google/jsonschema-go/jsonschema"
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
	"google.golang.org/adk/v2/tool/geminitool"
	"google.golang.org/genai"

	"github.com/launchdarkly/go-ai-sdk/aiserver"
	"github.com/launchdarkly/go-ai-sdk/internal/handlerkit"
	"github.com/launchdarkly/go-ai-sdk/internal/kitbase"
	"github.com/launchdarkly/go-ai-sdk/internal/sdkapi"
)

var (
	warnNativeMu    sync.Mutex
	warnNativeOnces = map[string]*sync.Once{}
)

const (
	// PackageName is this package's identity for $ld:ai:sdk:info and $ld:ai:sdk:usage.
	PackageName = "github.com/launchdarkly/go-ai-sdk/googleadkagents"
	// PackageVersion is this package's release version.
	PackageVersion = "0.0.1" // x-release-please-version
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
	// ErrGraphCycle is returned when a native graph run revisits a node.
	ErrGraphCycle = errors.New("googleadkagents: graph cycle detected")
)

// ProvidesFor is the variation provider/mode this handler serves: wildcard agent.
var ProvidesFor = aiserver.ProvidesFor{Provider: "*", Mode: aiserver.ModeAgent}

// _GOOGLE_PROVIDERS maps provider names that use GCP Gemini.
var googleProviders = map[string]bool{
	"google": true, "gemini": true, "vertex": true, "google-genai": true, "gcp.gemini": true, "": true,
}

func init() { handlerkit.RegisterAiSdkPackage(PackageName, PackageVersion) }

// RunnerFactory builds a runner from an agent, plugin, and session service.
// ss is the already-seeded session service; factories must use it so history
// reaches the model (a fresh InMemoryService drops seeded turns).
type RunnerFactory func(ctx context.Context, a agent.Agent, p *plugin.Plugin, ss session.Service) (Runner, error)

// Runner abstracts the ADK runner for testability.
type Runner interface {
	Run(ctx context.Context, userID, sessionID string, msg *genai.Content, cfg agent.RunConfig, opts ...runner.RunOption) iter.Seq2[*session.Event, error]
}

// Options configure NewHandler and the convenience wrappers.
type Options struct {
	// APIKey is a Gemini API key. Unused when Model is set; an error with UseVertexAI (ErrVertexAPIKey).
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

func validateOptions(opts *Options) error {
	if !opts.UseVertexAI {
		return nil
	}
	opts.Project, opts.Location = vertexTarget(opts.Project, opts.Location)
	if opts.Project == "" || opts.Location == "" {
		return ErrVertexMissingProject
	}
	if opts.APIKey != "" {
		return ErrVertexAPIKey
	}
	return nil
}

func newHandler(opts Options) (*aiserver.ProviderHandler, error) {
	if err := validateOptions(&opts); err != nil {
		return nil, err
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
	// A slash-qualified name (openai/gpt-4o) is not a Gemini model id; route it
	// like a non-Google provider, as the JavaScript handler does.
	if !googleProviders[providerName] || strings.Contains(modelName, "/") {
		return nil, fmt.Errorf("%w: provider %q model %q", ErrNonGeminiNoModel, providerName, modelName)
	}
	clientCfg := &genai.ClientConfig{}
	if h.opts.UseVertexAI {
		clientCfg.Backend = genai.BackendVertexAI
		clientCfg.Project = h.opts.Project
		clientCfg.Location = h.opts.Location
	} else {
		clientCfg.Backend = genai.BackendGeminiAPI
		if h.opts.APIKey != "" {
			clientCfg.APIKey = h.opts.APIKey
		}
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

// buildAgent constructs an ADK LlmAgent from the aiserver config, forwarding
// allowlisted model parameters to GenerateContentConfig. When outputSchema
// is non-nil the agent uses native ADK structured output on the blocking path.
func (h *handler) buildAgent(ctx context.Context, req aiserver.HandlerRequest, instruction string, m model.LLM, outputSchema *genai.Schema) (agent.Agent, error) {
	tools := buildTools(req.Config, req.ToolHandlers)
	agentCfg := llmagent.Config{
		Name:        "agent",
		Model:       m,
		Instruction: instruction,
		Tools:       tools,
	}
	if gcc := buildGenerateContentConfig(req.Config.Model.Parameters); gcc != nil {
		agentCfg.GenerateContentConfig = gcc
	}
	if outputSchema != nil {
		agentCfg.OutputSchema = outputSchema
	}
	return llmagent.New(agentCfg)
}

// buildRunner creates the ADK runner with the telemetry plugin. When
// sessService is non-nil, it is used instead of a fresh InMemoryService (the
// caller has already seeded the session on it).
func (h *handler) buildRunner(ctx context.Context, a agent.Agent, p *plugin.Plugin, sessService ...session.Service) (Runner, error) {
	var ss session.Service
	if len(sessService) > 0 && sessService[0] != nil {
		ss = sessService[0]
	} else {
		ss = session.InMemoryService()
	}
	if h.opts.RunnerFactory != nil {
		return h.opts.RunnerFactory(ctx, a, p, ss)
	}
	r, err := runner.New(runner.Config{
		AppName:        appName,
		Agent:          a,
		SessionService: ss,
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
	// outputFormat: blocking path sets the agent's native OutputSchema
	// (all property keys required); streaming ignores it, matching claudeagents.
	var outputSchema *genai.Schema
	if onText == nil {
		outputSchema = buildOutputSchema(cfg.OutputFormat)
		// Also append a prompt-level instruction as a fallback hint.
		p.System = kitbase.WithOutputFormat(p.System, cfg.OutputFormat)
	}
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

	a, err := h.buildAgent(span.Context(), req, p.System, m, outputSchema)
	if err != nil {
		span.Fail(err)
		return "", usageAccum{}, false, fmt.Errorf("googleadkagents: agent: %w", err)
	}

	// Seed the session with config conversation + history turns. ComposePrompt
	// builds them in order: config messages → history → userInput. We create
	// the session ourselves, append each prior turn as an event, then run with
	// only the final user message. This keeps the ADK model seeing the full
	// conversation, not a flattened string.
	userMsg, seedContents := splitSeedAndUser(p.Turns)
	sessService := session.InMemoryService()
	sessionID, err := seedSession(span.Context(), sessService, seedContents, "agent")
	if err != nil {
		span.Fail(err)
		return "", usageAccum{}, false, fmt.Errorf("googleadkagents: session seed: %w", err)
	}

	r, err := h.buildRunner(span.Context(), a, adkPlugin, sessService)
	if err != nil {
		span.Fail(err)
		return "", usageAccum{}, false, err
	}

	var streamingMode agent.StreamingMode
	if onText != nil {
		streamingMode = agent.StreamingModeSSE
	}

	// Break out of the range first, then Abandon. Canceling the run context
	// mid-loop lets in-flight callbacks FailChat/EndTool and remove child
	// spans from the open set before Abandon can mark them abandoned.
	var lastText string
	var streamed strings.Builder
	var hadPartials bool
	var consumerStopped bool

	var turnHadPartials bool
	for ev, runErr := range r.Run(kitbase.SuppressScope(span.Context(), kitbase.AdkScope), "user", sessionID, userMsg, agent.RunConfig{StreamingMode: streamingMode}) {
		if runErr != nil {
			span.Fail(runErr)
			return "", usage, false, runErr
		}
		if ev == nil {
			continue
		}

		// Only accumulate usage from non-partial events; partials carry
		// incomplete counts that the final event supersedes. This runs before
		// the ErrorCode check so a failing event's own tokens are counted.
		if !ev.LLMResponse.Partial {
			um := eventUsage(ev)
			usage.add(um)
		}

		// ErrorCode events are failures, not empty successes.
		if ev.LLMResponse.ErrorCode != "" {
			runErr = modelResponseError(&ev.LLMResponse, ctxAborted(span.Context()))
			if !ev.LLMResponse.Partial {
				// The failed chat span carries no usage, so hand the error
				// event's tokens to the run for the root span and tracking.
				u, _ := spanUsageFromResponse(&ev.LLMResponse)
				span.AddUsage(kitbase.Partial(u))
			}
			span.Fail(runErr)
			return "", usage, false, runErr
		}

		text := eventText(ev)

		if ev.LLMResponse.Partial {
			if text != "" && onText != nil {
				if !onText(text) {
					consumerStopped = true
					break
				}
			}
			if text != "" {
				streamed.WriteString(text)
				hadPartials = true
				turnHadPartials = true
			}
			continue
		}

		// Non-partial: keep lastText for blocking; for streaming, emit and
		// append final-only turns that never had partials (e.g. post-tool answer).
		if isFinal(ev) && text != "" {
			lastText = text
			if onText != nil && !turnHadPartials {
				if !onText(text) {
					consumerStopped = true
					break
				}
				streamed.WriteString(text)
				hadPartials = true
			}
		}
		turnHadPartials = false
	}

	if consumerStopped {
		span.Abandon()
		return "", usage, true, nil
	}

	if onText != nil {
		if hadPartials {
			output = streamed.String()
		} else {
			output = lastText
		}
	} else {
		output = lastText
	}

	span.Finish(cfg.Model.Name, output)
	return output, usage, false, nil
}

func (h *handler) invoke(ctx context.Context, req aiserver.HandlerRequest) (aiserver.HandlerResult, error) {
	output, usage, _, err := h.run(ctx, req, nil)
	if err != nil {
		// Report what the run had already spent along with the error.
		if usage.input+usage.output > 0 {
			return aiserver.HandlerResult{Usage: usage.raw()}, err
		}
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

// buildTools constructs ADK tools from the config's tool catalog and the
// registered handlers. Function tools are keyed by the config map key (the
// name the model sees), matching CallableTools and other Go handlers.
func buildTools(cfg aiserver.AiConfig, handlers map[string]aiserver.ToolHandler) []tool.Tool {
	var tools []tool.Tool
	callable := handlerkit.CallableTools(cfg, handlers)
	for key, spec := range callable {
		fn, _ := handlers[key].(aiserver.ToolFunc)
		if fn == nil {
			continue
		}
		ft := makeFunctionTool(key, spec.Description, spec.Parameters, fn)
		if ft != nil {
			tools = append(tools, ft)
		}
	}
	for key, spec := range cfg.Tools {
		nt, ok := handlers[key].(*aiserver.NativeTool)
		if !ok {
			continue
		}
		bt := builtinTool(nt.ToolName)
		if bt != nil {
			tools = append(tools, bt)
		} else {
			warnNativeOnceFor(key).Do(func() {
				log.Printf("googleadkagents: NativeTool %q (key %q) not found as an ADK built-in; skipping", nt.ToolName, key)
			})
			_ = spec
		}
	}
	return tools
}

// warnNativeOnceFor returns the sync.Once for a given tool key,
// so each unknown NativeTool key warns exactly once.
func warnNativeOnceFor(key string) *sync.Once {
	warnNativeMu.Lock()
	defer warnNativeMu.Unlock()
	once, ok := warnNativeOnces[key]
	if !ok {
		once = &sync.Once{}
		warnNativeOnces[key] = once
	}
	return once
}

// makeFunctionTool wraps a ToolFunc as an ADK FunctionTool, forwarding the
// config parameter schema so the model sees the tool's expected inputs.
func makeFunctionTool(name, description string, parameters map[string]any, fn aiserver.ToolFunc) tool.Tool {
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
	cfg := functiontool.Config{Name: name, Description: description}
	if len(parameters) > 0 {
		cfg.InputSchema = toJSONSchema(parameters)
	}
	t, err := functiontool.New(cfg, wrapper)
	if err != nil {
		log.Printf("googleadkagents: failed to create function tool %q: %v", name, err)
		return nil
	}
	return t
}

// toJSONSchema converts a map[string]any JSON Schema representation (as
// stored in aiserver.Tool.Parameters) into a *jsonschema.Schema that ADK's
// functiontool.Config.InputSchema accepts. On any marshal/unmarshal error
// the schema is nil and the tool is created without an explicit schema.
func toJSONSchema(params map[string]any) *jsonschema.Schema {
	b, err := json.Marshal(params)
	if err != nil {
		return nil
	}
	var s jsonschema.Schema
	if err := json.Unmarshal(b, &s); err != nil {
		return nil
	}
	return &s
}

// builtinTool looks up an ADK exported built-in by ToolName. Returns nil if
// the name is not a known Gemini built-in.
func builtinTool(name string) tool.Tool {
	switch strings.ToLower(name) {
	case "google_search":
		return geminitool.GoogleSearch{}
	case "google_maps":
		return geminitool.GoogleMaps{}
	case "url_context":
		return geminitool.UrlContext{}
	case "enterprise_web_search":
		return geminitool.EnterpriseWebSearch{}
	default:
		return nil
	}
}

// --- Model parameters ---

// buildGenerateContentConfig maps allowlisted config.model.parameters onto
// an ADK GenerateContentConfig. Returns nil when no parameters apply.
// Key priority for max tokens: max_output_tokens > max_completion_tokens >
// max_tokens (Gemini-native first, then OpenAI-compat aliases).
func buildGenerateContentConfig(params map[string]any) *genai.GenerateContentConfig {
	if len(params) == 0 {
		return nil
	}
	gcc := &genai.GenerateContentConfig{}
	set := false
	if v, ok := floatParam(params, "temperature"); ok {
		f := float32(v)
		gcc.Temperature = &f
		set = true
	}
	if v, ok := floatParam(params, "top_p", "topP"); ok {
		f := float32(v)
		gcc.TopP = &f
		set = true
	}
	if v, ok := floatParam(params, "top_k", "topK"); ok {
		f := float32(v)
		gcc.TopK = &f
		set = true
	}
	if v, ok := intParam(params, "max_output_tokens", "maxOutputTokens", "max_completion_tokens", "maxCompletionTokens", "max_tokens", "maxTokens"); ok {
		gcc.MaxOutputTokens = int32(v)
		set = true
	}
	if v, ok := floatParam(params, "presence_penalty", "presencePenalty"); ok {
		f := float32(v)
		gcc.PresencePenalty = &f
		set = true
	}
	if v, ok := floatParam(params, "frequency_penalty", "frequencyPenalty"); ok {
		f := float32(v)
		gcc.FrequencyPenalty = &f
		set = true
	}
	if v, ok := intParam(params, "seed"); ok {
		gcc.Seed = int32Ptr(int32(v))
		set = true
	}
	if v, ok := stringSliceParam(params, "stop_sequences", "stop", "stopSequences"); ok {
		gcc.StopSequences = v
		set = true
	}
	if !set {
		return nil
	}
	return gcc
}

func int32Ptr(v int32) *int32 { return &v }

func floatParam(params map[string]any, keys ...string) (float64, bool) {
	for _, k := range keys {
		switch v := params[k].(type) {
		case float64:
			return v, true
		case float32:
			return float64(v), true
		case int:
			return float64(v), true
		}
	}
	return 0, false
}

func intParam(params map[string]any, keys ...string) (int, bool) {
	for _, k := range keys {
		switch v := params[k].(type) {
		case float64:
			return int(v), true
		case int:
			return v, true
		case int32:
			return int(v), true
		case int64:
			return int(v), true
		}
	}
	return 0, false
}

func stringSliceParam(params map[string]any, keys ...string) ([]string, bool) {
	for _, k := range keys {
		switch v := params[k].(type) {
		case []string:
			return v, true
		case []any:
			out := make([]string, 0, len(v))
			for _, item := range v {
				if s, ok := item.(string); ok {
					out = append(out, s)
				}
			}
			if len(out) > 0 {
				return out, true
			}
		}
	}
	return nil, false
}

// --- OutputSchema ---

// buildOutputSchema converts a variation's raw outputFormat (map[string]any
// JSON Schema) into a *genai.Schema suitable for llmagent.Config.OutputSchema.
// Returns nil when outputFormat is nil or empty. The authored root type is
// kept; the root defaults to OBJECT only when it sets neither type nor anyOf.
// Type arrays such as ["object","null"] become a type plus nullable. For an
// object root, required lists every property key.
func buildOutputSchema(outputFormat map[string]any) *genai.Schema {
	if len(outputFormat) == 0 {
		return nil
	}
	b, err := json.Marshal(normalizeSchemaTypes(outputFormat))
	if err != nil {
		return nil
	}
	var s genai.Schema
	if err := json.Unmarshal(b, &s); err != nil {
		return nil
	}
	if s.Type == "" && len(s.AnyOf) == 0 {
		s.Type = genai.TypeObject
	}
	// Ensure all property keys are listed in Required.
	if s.Type == genai.TypeObject && len(s.Properties) > 0 {
		seen := map[string]bool{}
		for _, r := range s.Required {
			seen[r] = true
		}
		for k := range s.Properties {
			if !seen[k] {
				s.Required = append(s.Required, k)
			}
		}
		slices.Sort(s.Required)
	}
	return &s
}

// normalizeSchemaTypes returns a copy of a JSON Schema map in the shape
// genai.Schema reads: type names upper-cased, and a type array turned into a
// single type plus nullable (or anyOf when it names several non-null types).
// It recurses through properties, items and anyOf and never changes its input.
func normalizeSchemaTypes(in map[string]any) map[string]any {
	out := make(map[string]any, len(in)+1)
	for k, v := range in {
		out[k] = v
	}
	switch t := in["type"].(type) {
	case string:
		out["type"] = strings.ToUpper(t)
	case []any, []string:
		var names []string
		switch tt := t.(type) {
		case []string:
			names = tt
		case []any:
			for _, e := range tt {
				if n, ok := e.(string); ok {
					names = append(names, n)
				}
			}
		}
		var kinds []string
		for _, n := range names {
			if strings.EqualFold(n, "null") {
				out["nullable"] = true
			} else {
				kinds = append(kinds, strings.ToUpper(n))
			}
		}
		delete(out, "type")
		switch len(kinds) {
		case 0:
		case 1:
			out["type"] = kinds[0]
		default:
			branches := make([]any, 0, len(kinds))
			for _, k := range kinds {
				branches = append(branches, map[string]any{"type": k})
			}
			out["anyOf"] = branches
		}
	}
	if props, ok := in["properties"].(map[string]any); ok {
		np := make(map[string]any, len(props))
		for k, v := range props {
			if m, ok := v.(map[string]any); ok {
				np[k] = normalizeSchemaTypes(m)
			} else {
				np[k] = v
			}
		}
		out["properties"] = np
	}
	if items, ok := in["items"].(map[string]any); ok {
		out["items"] = normalizeSchemaTypes(items)
	}
	if branches, ok := out["anyOf"].([]any); ok {
		nb := make([]any, len(branches))
		for i, v := range branches {
			if m, ok := v.(map[string]any); ok {
				nb[i] = normalizeSchemaTypes(m)
			} else {
				nb[i] = v
			}
		}
		out["anyOf"] = nb
	}
	return out
}

// --- Session seeding ---

// splitSeedAndUser separates the composed prompt turns into seed content
// (config messages + history, to prepend on the session) and the final user
// message. When there is only one user turn and no preceding turns, seed is
// empty.
func splitSeedAndUser(turns []aiserver.Message) (*genai.Content, []*genai.Content) {
	if len(turns) == 0 {
		return &genai.Content{Role: genai.RoleUser, Parts: []*genai.Part{{Text: ""}}}, nil
	}
	if len(turns) == 1 {
		return turnToContent(turns[0]), nil
	}
	var seed []*genai.Content
	for _, t := range turns[:len(turns)-1] {
		seed = append(seed, turnToContent(t))
	}
	return turnToContent(turns[len(turns)-1]), seed
}

// turnToContent converts an aiserver.Message to a genai.Content. The Gemini
// API recognises "user" and "model" roles.
func turnToContent(m aiserver.Message) *genai.Content {
	role := genai.RoleUser
	if m.Role == "assistant" || m.Role == "model" {
		role = "model"
	}
	text := handlerkit.ContentText(m)
	return &genai.Content{Role: role, Parts: []*genai.Part{{Text: text}}}
}

// seedSession creates a session and appends seed events so the ADK runner
// sees the prior conversation. agentAuthor must match the LlmAgent Name
// (handler: "agent"; graph: sanitizeName(node.Key)) so ADK keeps model
// turns as prior assistant context instead of rewriting them as foreign text.
// Returns the session ID to pass to Run.
func seedSession(ctx context.Context, svc session.Service, seed []*genai.Content, agentAuthor string) (string, error) {
	if agentAuthor == "" {
		agentAuthor = "agent"
	}
	resp, err := svc.Create(ctx, &session.CreateRequest{
		AppName:   appName,
		UserID:    "user",
		SessionID: "s",
	})
	if err != nil {
		return "", err
	}
	sess := resp.Session
	for _, c := range seed {
		ev := &session.Event{}
		ev.LLMResponse.Content = c
		if c.Role == "model" {
			ev.Author = agentAuthor
		} else {
			ev.Author = string(c.Role)
		}
		if err := svc.AppendEvent(ctx, sess, ev); err != nil {
			return "", err
		}
	}
	return sess.ID(), nil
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
	// Tool-use prompt tokens are input; thinking tokens are billed as output.
	input := int(um.PromptTokenCount) + int(um.ToolUsePromptTokenCount)
	output := int(um.CandidatesTokenCount) + int(um.ThoughtsTokenCount)
	return usageCounts{input: input, output: output, total: input + output}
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
