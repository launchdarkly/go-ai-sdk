// Package openaiagents is the OpenAI agent-mode handler for aiserver
// (providesFor OpenAI/agent), plus the openaiGraph wrapper and the
// toOpenAIAgents native graph adapter.
//
// Go has no official OpenAI Agents SDK, so this package runs its own agent
// loop on the official Responses API client: an agent has instructions,
// function and hosted tools, handoffs and an optional output type; a run
// executes tools, follows handoffs, and stops at the first turn with no
// function calls, reproducing the Agents SDK's observable contract.
package openaiagents

import (
	"context"
	"errors"
	"iter"
	"time"

	"github.com/launchdarkly/go-sdk-common/v3/ldcontext"
	"github.com/openai/openai-go/v3"
	"github.com/openai/openai-go/v3/option"

	"github.com/launchdarkly/go-ai-sdk/aiserver"
	"github.com/launchdarkly/go-ai-sdk/internal/handlerkit"
	"github.com/launchdarkly/go-ai-sdk/internal/kitbase"
	"github.com/launchdarkly/go-ai-sdk/internal/openaiwire"
	"github.com/launchdarkly/go-ai-sdk/internal/sdkapi"
)

const (
	// PackageName is the Go import path, registered for `$ld:ai:sdk:info`.
	PackageName = "github.com/launchdarkly/go-ai-sdk/openaiagents"
	// PackageVersion is this package's release version.
	PackageVersion = "1.0.0" // x-release-please-version
	// SpanName is the root span name for both the blocking and streaming paths.
	SpanName = "invoke_agent"
	// operation is gen_ai.operation.name on the root span.
	operation = "invoke_agent"
)

var (
	// ErrMaxTurns is returned when a run needs more model turns than allowed.
	ErrMaxTurns = errors.New("openaiagents: run exceeded the maximum number of turns")
	// ErrToolNotOffered is returned when the model calls a tool the agent
	// was not given.
	ErrToolNotOffered = errors.New("openaiagents: model called a tool that was not offered")
	// ErrNoRoot is returned by the native graph runner for a graph without a
	// root node.
	ErrNoRoot = errors.New("openaiagents: agent graph has no root node")
	// ErrNilGraph is returned by the native graph runner for a nil definition.
	ErrNilGraph = errors.New("openaiagents: agent graph definition is nil")
)

// providesFor is the variation provider/mode this handler serves.
var providesFor = aiserver.ProvidesFor{Provider: "OpenAI", Mode: aiserver.ModeAgent}

func init() { handlerkit.RegisterAiSdkPackage(PackageName, PackageVersion) }

// Options configure NewHandler and the client used by the graph helpers.
type Options struct {
	// Client is used for every call when set. Otherwise a client is built from
	// APIKey, falling back to the OPENAI_API_KEY environment variable.
	Client *openai.Client
	// APIKey is used only when Client is nil.
	APIKey string
	// CaptureContent gates prompt, completion, tool and judge-explanation
	// content on spans. CaptureDefault follows aiserver.Configure, else on.
	CaptureContent aiserver.ContentCapture
	// MaxTurns caps model turns per run; 0 means 10, the Agents SDK default.
	// A variation's `max_turns` model parameter takes precedence.
	MaxTurns int
}

func (o Options) client() *openai.Client {
	if o.Client != nil {
		return o.Client
	}
	var reqOpts []option.RequestOption
	if o.APIKey != "" {
		reqOpts = append(reqOpts, option.WithAPIKey(o.APIKey))
	}
	c := openai.NewClient(reqOpts...)
	return &c
}

// NewHandler returns the OpenAI agent handler (createOpenAIAgentsHandler).
// It returns an error for an invalid option. No current option can be
// invalid, so the error is nil for now.
func NewHandler(opts Options) (*aiserver.ProviderHandler, error) {
	handlerkit.ReportUsage("openai-agents.createOpenAIAgentsHandler", PackageName, PackageVersion)
	return newHandler(opts), nil
}

func newHandler(opts Options) *aiserver.ProviderHandler {
	h := &handler{client: opts.client(), maxTurns: opts.MaxTurns}
	return sdkapi.CreateHandler(providesFor, h.invoke, h.stream, opts.CaptureContent)
}

// InvokeOptions are the optional arguments to OpenAIAgents.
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
	// Variables are passed to Invoke, not to the config.
	Variables map[string]any
	// Handler configures the handler built for this call.
	Handler Options
}

// OpenAIAgents invokes configKey through a fresh OpenAI agent handler
// (openaiAgents). opts may be nil.
//
// It runs the config's sampled shadow requests in the background, as
// aiserver.Config does, each bounded by ShadowTimeout. It passes only its
// own handler, so a shadow whose variation is an OpenAI agent config runs; a
// shadow on any other provider or mode runs only if opts.Registry has a
// handler for it, and is otherwise skipped with a debug log.
func OpenAIAgents(ctx context.Context, configKey, userInput string, userCtx ldcontext.Context, opts *InvokeOptions) (aiserver.ProviderResponse, error) {
	handlerkit.ReportUsage("openai-agents.openaiAgents", PackageName, PackageVersion)
	if opts == nil {
		opts = &InvokeOptions{}
	}
	return sdkapi.Config(aiserver.ConfigArgs{
		Key: configKey, Handlers: []*aiserver.ProviderHandler{newHandler(opts.Handler)},
		ToolHandlers: opts.ToolHandlers, Registry: opts.Registry, SkipJudges: opts.SkipJudges,
		SkipShadows: opts.SkipShadows, ShadowTimeout: opts.ShadowTimeout,
	}).Invoke(ctx, userInput, userCtx, aiserver.WithVariables(opts.Variables))
}

type handler struct {
	client   *openai.Client
	maxTurns int
}

// run builds the single agent for req and runs it; onText is nil when
// blocking. abandoned reports that the stream consumer stopped iterating.
func (h *handler) run(ctx context.Context, req aiserver.HandlerRequest, onText func(string) bool) (res runResult, abandoned bool, err error) {
	cfg := req.Config
	// Agent mode: instructions win over config system messages;
	// history and userInput become structured input items.
	p := handlerkit.ComposePrompt(req, aiserver.ModeAgent)
	span := handlerkit.StartHandlerRun(ctx, kitbase.HandlerSpanOptions{
		Tracer: PackageName, Name: SpanName, System: "openai", Operation: operation, RequestModel: cfg.Model.Name,
	}, req, p)
	defer span.EndOnPanic()
	onText = span.Consumer(onText) // a panic in the consumer's loop body is the consumer stopping

	a := newAgent("assistant", p.System, cfg, req.ToolHandlers)
	if onText == nil { // streaming ignores outputFormat
		a.outputType = buildOutputType(cfg.OutputFormat)
	}
	r := &runner{client: h.client, maxTurns: maxTurns(cfg.Model.Parameters, h.maxTurns), span: span, onText: onText}
	res, stopped, err := r.run(span.Context(), a, openaiwire.Turns(p.Turns))
	switch {
	case stopped:
		span.Abandon()
		return res, true, nil
	case err != nil:
		span.Fail(err)
		return res, false, err
	}
	span.Finish(res.model, aiserver.ToolResultString(res.output))
	return res, false, nil
}

func (h *handler) invoke(ctx context.Context, req aiserver.HandlerRequest) (aiserver.HandlerResult, error) {
	res, _, err := h.run(ctx, req, nil)
	if err != nil {
		return aiserver.HandlerResult{}, err
	}
	return aiserver.HandlerResult{Output: res.output, Usage: res.usage.Raw()}, nil
}

func (h *handler) stream(ctx context.Context, req aiserver.HandlerRequest) iter.Seq2[aiserver.HandlerStreamEvent, error] {
	return func(yield func(aiserver.HandlerStreamEvent, error) bool) {
		res, abandoned, err := h.run(ctx, req, func(t string) bool {
			return yield(aiserver.HandlerStreamEvent{Type: aiserver.EventChunk, Text: t}, nil)
		})
		if abandoned {
			return
		}
		if err != nil {
			yield(aiserver.HandlerStreamEvent{}, err)
			return
		}
		yield(aiserver.HandlerStreamEvent{Type: aiserver.EventDone, Output: &res.text, Usage: res.usage.Raw()}, nil)
	}
}
