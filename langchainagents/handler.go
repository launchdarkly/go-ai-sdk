// Package langchainagents is the LangChain agent-mode handler for aiserver
// (providesFor */agent), plus the LangChainGraph wrapper and the ToLangGraph
// native graph adapter.
//
// Models, messages and tool calling come from the SDK's llms package. The
// agent is a ReAct loop on internal/stategraph, the Go equivalent of
// create_react_agent.
package langchainagents

import (
	"context"
	"errors"
	"iter"
	"time"

	"github.com/launchdarkly/go-sdk-common/v3/ldcontext"

	"github.com/launchdarkly/go-ai-sdk/aiserver"
	"github.com/launchdarkly/go-ai-sdk/internal/handlerkit"
	"github.com/launchdarkly/go-ai-sdk/internal/kitbase"
	"github.com/launchdarkly/go-ai-sdk/internal/langchainwire"
	"github.com/launchdarkly/go-ai-sdk/internal/sdkapi"
	"github.com/launchdarkly/go-ai-sdk/internal/stategraph"
	"github.com/launchdarkly/go-ai-sdk/llms"
)

const (
	// PackageName is this package's identity for $ld:ai:sdk:info and
	// $ld:ai:sdk:usage.
	PackageName = "github.com/launchdarkly/go-ai-sdk/langchainagents"
	// PackageVersion is this package's release version.
	PackageVersion = "1.3.0" // x-release-please-version
	// SpanName is the handler's root span. There is no separate
	// streaming span name, so streaming uses the same name.
	SpanName = "invoke_agent"
	// operation is gen_ai.operation.name on the root span.
	operation = "invoke_agent"
)

// providesFor is the variation provider/mode this handler serves: the '*'
// wildcard, because LangChain routes to any provider.
var providesFor = aiserver.ProvidesFor{Provider: kitbase.WildcardProvider, Mode: aiserver.ModeAgent}

var (
	// ErrRecursionLimit is returned when an agent or graph run executes more
	// than 25 nodes (LangGraph's default recursion limit) without finishing.
	ErrRecursionLimit = errors.New("langchainagents: recursion limit reached without hitting a stop condition")
	// ErrNoToolHandler is returned when the model requests a tool that has no
	// registered handler.
	ErrNoToolHandler = langchainwire.ErrNoToolHandler
	// ErrEmptyResponse is returned when the model returns no choices.
	ErrEmptyResponse = langchainwire.ErrEmptyResponse
	// ErrNoRoot is returned by the native graph runner for a graph without a
	// root node.
	ErrNoRoot = errors.New("langchainagents: agent graph has no root node")
	// ErrNilGraph is returned by the native graph runner for a nil definition.
	ErrNilGraph = errors.New("langchainagents: agent graph definition is nil")
	// ErrNodeName is returned by the native graph runner when a node key,
	// sanitized for stategraph, is END or matches another node's name.
	ErrNodeName = errors.New("langchainagents: node name collision")
)

func init() { handlerkit.RegisterAiSdkPackage(PackageName, PackageVersion) }

// ModelFactory builds the llms model for one call from the evaluated
// AI Config, so the model can see config.model.parameters and name.
type ModelFactory func(cfg aiserver.AiConfig) (llms.Model, error)

// Options configure NewHandler: the model to call, content capture, and
// an optional provider scope.
type Options struct {
	// Model is used for every call when set.
	Model llms.Model
	// ModelFactory is called per request when Model is nil. When both are nil
	// the handler builds a built-in llms model from config.provider.name:
	// "anthropic", "bedrock", "gemini", or OpenAI for anything else.
	ModelFactory ModelFactory
	// CaptureContent gates prompt, completion, tool and judge-explanation
	// content on spans. CaptureDefault follows aiserver.Configure, else on.
	CaptureContent aiserver.ContentCapture
	// Providers scopes the "*" handler to these config.provider.name values
	// (see aiserver.ProviderHandler.WithProviders). nil matches any provider.
	// NewHandler refuses an empty list, a blank name or a padded name.
	Providers []string
}

// NewHandler returns the LangChain agent handler
// (createLangChainAgentsHandler). It returns an error for an invalid option
// (see Options.Providers).
func NewHandler(opts Options) (*aiserver.ProviderHandler, error) {
	handlerkit.ReportUsage("langchain-agents.createLangChainAgentsHandler", PackageName, PackageVersion)
	return buildHandler(opts)
}

// buildHandler builds the handler without reporting usage, scoped to
// opts.Providers when set.
func buildHandler(opts Options) (*aiserver.ProviderHandler, error) {
	ph := newHandler(opts)
	if opts.Providers == nil {
		return ph, nil
	}
	return ph.WithProviders(opts.Providers...)
}

// newHandler is the unscoped handler for opts.
func newHandler(opts Options) *aiserver.ProviderHandler {
	h := &handler{opts: opts}
	return sdkapi.CreateHandler(providesFor, h.invoke, h.stream, opts.CaptureContent)
}

// InvokeOptions are the optional arguments to LangChainAgents.
type InvokeOptions struct {
	ToolHandlers map[string]aiserver.ToolHandler
	Registry     *aiserver.Registry
	SkipJudges   bool
	// SkipShadows returns shadow requests in ProviderResponse.ShadowTasks
	// instead of running them in the background.
	SkipShadows bool
	// ShadowTimeout bounds each shadow request's handler. Zero means 30
	// seconds; a negative value makes the call return an error.
	ShadowTimeout time.Duration
	// Variables are passed to Invoke, not to Config.
	Variables map[string]any
	// Handler configures the handler the wrapper builds.
	Handler Options
}

// LangChainAgents invokes configKey through a fresh LangChain agent handler
// (langchainAgents). opts may be nil.
//
// It runs the config's sampled shadow requests in the background, as
// aiserver.Config does, each bounded by ShadowTimeout. It passes only its
// own handler, which serves every provider in agent mode, so a shadow whose
// variation is in messages mode runs only if opts.Registry has a handler for
// it, and is otherwise skipped with a debug log.
func LangChainAgents(ctx context.Context, configKey, userInput string, userCtx ldcontext.Context, opts *InvokeOptions) (aiserver.ProviderResponse, error) {
	handlerkit.ReportUsage("langchain-agents.langchainAgents", PackageName, PackageVersion)
	if opts == nil {
		opts = &InvokeOptions{}
	}
	h, err := buildHandler(opts.Handler)
	if err != nil {
		return aiserver.ProviderResponse{}, err
	}
	return sdkapi.Config(aiserver.ConfigArgs{
		Key: configKey, Handlers: []*aiserver.ProviderHandler{h},
		ToolHandlers: opts.ToolHandlers, Registry: opts.Registry, SkipJudges: opts.SkipJudges,
		SkipShadows: opts.SkipShadows, ShadowTimeout: opts.ShadowTimeout,
	}).Invoke(ctx, userInput, userCtx, aiserver.WithVariables(opts.Variables))
}

type handler struct{ opts Options }

type runResult struct {
	text      string // blocking: the last AI message; streaming: every turn's text
	usage     kitbase.SpanUsage
	abandoned bool
}

func (r runResult) rawUsage() map[string]any {
	return kitbase.HandlerUsage(r.usage)
}

// run builds the ReAct agent for req and runs it; onText is nil when
// blocking.
func (h *handler) run(ctx context.Context, req aiserver.HandlerRequest, onText func(string) bool) (runResult, error) {
	req.Config = langchainwire.ModelConfig(req.Config)
	cfg := req.Config

	// Agent mode: instructions win; history and userInput become messages,
	// never system-prompt text.
	p := handlerkit.ComposePrompt(req, aiserver.ModeAgent)
	if onText == nil { // streaming ignores outputFormat
		p.System = kitbase.WithOutputFormat(p.System, cfg.OutputFormat)
	}
	r := handlerkit.StartHandlerRun(ctx, kitbase.HandlerSpanOptions{
		Tracer: PackageName, Name: SpanName, System: langchainwire.GenAISystem, ProviderName: langchainwire.SpanProviderName(cfg), Operation: operation,
		RequestModel: cfg.Model.Name,
	}, req, p)
	defer r.EndOnPanic()
	onText = r.Consumer(onText) // a panic in the consumer's loop body is the consumer stopping

	var res runResult
	model, err := langchainwire.ResolveModel(r.Context(), h.opts.Model, h.opts.ModelFactory, cfg, nil, nil)
	if err != nil {
		r.Fail(err)
		return res, err
	}
	tools, fns := langchainwire.BuildTools(cfg, req.ToolHandlers)
	a := &reactAgent{
		model: model, tools: tools, system: p.System, opts: langchainwire.ModelCallOptions(cfg),
		modelName: cfg.Model.Name, run: r, onText: onText,
		exec: func(ctx context.Context, tc llms.ToolCall) (llms.MessageContent, *stategraph.Command, error) {
			m, err := langchainwire.RunTool(ctx, r, fns, tc)
			return m, nil, err
		},
	}
	out, err := a.invoke(r.Context(), langchainwire.ToMessages(handlerkit.Prompt{Turns: p.Turns}))
	res.usage = a.usage
	if errors.Is(err, errStopped) {
		r.Abandon()
		res.abandoned = true
		return res, nil
	}
	if err != nil {
		r.Fail(err)
		return res, err
	}
	res.text = lastAIText(out.messages)
	if onText != nil {
		res.text = a.streamed.String()
	}
	r.Finish(cfg.Model.Name, res.text)
	return res, nil
}

func (h *handler) invoke(ctx context.Context, req aiserver.HandlerRequest) (aiserver.HandlerResult, error) {
	res, err := h.run(ctx, req, nil)
	if err != nil {
		return aiserver.HandlerResult{}, err
	}
	return aiserver.HandlerResult{Output: res.text, Usage: res.rawUsage()}, nil
}

func (h *handler) stream(ctx context.Context, req aiserver.HandlerRequest) iter.Seq2[aiserver.HandlerStreamEvent, error] {
	return func(yield func(aiserver.HandlerStreamEvent, error) bool) {
		res, err := h.run(ctx, req, func(t string) bool {
			return yield(aiserver.HandlerStreamEvent{Type: aiserver.EventChunk, Text: t}, nil)
		})
		if res.abandoned {
			return
		}
		if err != nil {
			yield(aiserver.HandlerStreamEvent{}, err)
			return
		}
		yield(aiserver.HandlerStreamEvent{Type: aiserver.EventDone, Output: &res.text, Usage: res.rawUsage()}, nil)
	}
}
