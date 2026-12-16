// Package openaimessages is the OpenAI Responses API handler for aiserver
// (providesFor OpenAI/messages).
package openaimessages

import (
	"context"
	"errors"
	"fmt"
	"iter"
	"strings"
	"time"

	"github.com/launchdarkly/go-sdk-common/v3/ldcontext"
	"github.com/openai/openai-go/v3"
	"github.com/openai/openai-go/v3/option"
	"github.com/openai/openai-go/v3/packages/param"
	"github.com/openai/openai-go/v3/responses"

	"github.com/launchdarkly/go-ai-sdk/aiserver"
	"github.com/launchdarkly/go-ai-sdk/internal/handlerkit"
	"github.com/launchdarkly/go-ai-sdk/internal/kitbase"
	"github.com/launchdarkly/go-ai-sdk/internal/openaiwire"
	"github.com/launchdarkly/go-ai-sdk/internal/sdkapi"
)

const (
	// PackageName is the Go import path, registered for `$ld:ai:sdk:info`.
	PackageName = "github.com/launchdarkly/go-ai-sdk/openaimessages"
	// PackageVersion is this package's release version.
	PackageVersion = "1.1.0" // x-release-please-version
	// SpanName is the root span name for both the blocking and streaming paths.
	SpanName = "invoke_agent"
	// maxSteps bounds the tool loop, matching the JavaScript and Python handlers.
	maxSteps = 10
)

// ErrMaxSteps is returned when the model keeps requesting tools past the
// tool-loop bound.
var ErrMaxSteps = errors.New("openaimessages: tool loop exceeded the maximum number of steps")

// providesFor is the variation provider/mode this handler serves.
var providesFor = aiserver.ProvidesFor{Provider: "OpenAI", Mode: aiserver.ModeMessages}

func init() { handlerkit.RegisterAiSdkPackage(PackageName, PackageVersion) }

// Options configure NewHandler.
type Options struct {
	// Client is used for every call when set. Otherwise a client is built from
	// APIKey, falling back to the OPENAI_API_KEY environment variable.
	Client *openai.Client
	// APIKey is used only when Client is nil.
	APIKey string
	// MaxRetries is the retry count on the client NewHandler builds. nil keeps
	// the provider SDK's default; 0 means a single attempt. A negative count, or
	// MaxRetries together with Client, is refused by NewHandler.
	MaxRetries *int
	// CaptureContent gates prompt, completion, tool and judge-explanation
	// content on spans. CaptureDefault follows aiserver.Configure, else on.
	CaptureContent aiserver.ContentCapture
}

// NewHandler returns the OpenAI messages handler (createOpenAIMessagesHandler).
// It returns an error for an invalid option (see Options.MaxRetries).
func NewHandler(opts Options) (*aiserver.ProviderHandler, error) {
	handlerkit.ReportUsage("openai-messages.createOpenAIMessagesHandler", PackageName, PackageVersion)
	return newHandler(opts)
}

// checkOptions refuses the options NewHandler cannot honour.
func checkOptions(opts Options) error {
	supplied := ""
	if opts.Client != nil {
		supplied = "Client"
	}
	return handlerkit.CheckMaxRetries("openaimessages", opts.MaxRetries, supplied)
}

// newHandler builds the handler without reporting usage. It checks the options
// itself, so no path builds a client from an unchecked count.
func newHandler(opts Options) (*aiserver.ProviderHandler, error) {
	if err := checkOptions(opts); err != nil {
		return nil, err
	}
	c := opts.Client
	if c == nil {
		var reqOpts []option.RequestOption
		if opts.APIKey != "" {
			reqOpts = append(reqOpts, option.WithAPIKey(opts.APIKey))
		}
		if opts.MaxRetries != nil {
			reqOpts = append(reqOpts, option.WithMaxRetries(*opts.MaxRetries))
		}
		nc := openai.NewClient(reqOpts...)
		c = &nc
	}
	h := &handler{client: c}
	return sdkapi.CreateHandler(providesFor, h.invoke, h.stream, opts.CaptureContent), nil
}

// InvokeOptions are the optional arguments to OpenAIMessages.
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

// OpenAIMessages invokes configKey through a fresh OpenAI messages handler.
// opts may be nil.
//
// It runs the config's sampled shadow requests in the background, as
// aiserver.Config does, each bounded by ShadowTimeout. It passes only its
// own handler, so a shadow whose variation is an OpenAI messages config
// runs; a shadow on any other provider or mode runs only if opts.Registry
// has a handler for it, and is otherwise skipped with a debug log.
func OpenAIMessages(ctx context.Context, configKey, userInput string, userCtx ldcontext.Context, opts *InvokeOptions) (aiserver.ProviderResponse, error) {
	handlerkit.ReportUsage("openai-messages.openaiMessages", PackageName, PackageVersion)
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
		SkipShadows: opts.SkipShadows, ShadowTimeout: opts.ShadowTimeout,
	}).Invoke(ctx, userInput, userCtx, aiserver.WithVariables(opts.Variables))
}

type handler struct{ client *openai.Client }

// toInput maps the composed prompt to Responses input items. The system
// prompt is a leading system message, as in the JavaScript handler.
func toInput(p handlerkit.Prompt) responses.ResponseInputParam {
	var out responses.ResponseInputParam
	if p.System != "" {
		out = append(out, responses.ResponseInputItemParamOfMessage(p.System, responses.EasyInputMessageRoleSystem))
	}
	return append(out, openaiwire.Turns(p.Turns)...)
}

// forwardedParameters are the config.model.parameters keys forwarded: settings
// that shape what the model generates. Handler-owned fields (model, input,
// tools, previous_response_id, text) and ones that would break the call
// (stream, background, conversation, prompt) are deliberately absent, as are
// instructions (prompt content), store, prompt_cache_retention, truncation and
// context_management (data retention and server-side state), include (it
// changes what comes back), moderation (safety configuration), and metadata,
// user and safety_identifier (identity and attribution).
var forwardedParameters = []string{
	"max_output_tokens", "max_tool_calls", "parallel_tool_calls", "prompt_cache_key", "reasoning",
	"service_tier", "temperature", "tool_choice", "top_logprobs", "top_p",
}

func newParams(cfg aiserver.AiConfig, input responses.ResponseInputParam) responses.ResponseNewParams {
	p := responses.ResponseNewParams{
		Model: cfg.Model.Name,
		Input: responses.ResponseNewParamsInputUnion{OfInputItemList: input},
	}
	extra := openaiwire.ModelParameters(cfg.Model.Parameters, forwardedParameters)
	if !isToolChoice(extra["tool_choice"]) {
		delete(extra, "tool_choice")
	}
	if len(extra) > 0 {
		p.SetExtraFields(extra)
	}
	return p
}

// isToolChoice reports whether v is a mode string or an object with a string
// type; any other tool_choice is dropped.
func isToolChoice(v any) bool {
	if _, ok := v.(string); ok {
		return true
	}
	m, _ := v.(map[string]any)
	_, ok := m["type"].(string)
	return ok
}

// runTools executes the function calls in r. A call for a tool that was not
// offered is an error, never a lookup in the raw handler map: the model must
// not reach a handler the active config excluded.
func runTools(r kitbase.Run, resp *responses.Response, callable map[string]aiserver.Tool, handlers map[string]aiserver.ToolHandler) (responses.ResponseInputParam, error) {
	var outputs responses.ResponseInputParam
	for _, item := range resp.Output {
		if item.Type != "function_call" {
			continue
		}
		call := item.AsFunctionCall()
		span := r.StartTool(call.Name, call.CallID)
		r.ToolArguments(span, call.Arguments)
		res, err := callTool(r.Context(), call, callable, handlers)
		if err != nil {
			return nil, err // Fail ends the open tool span
		}
		r.ToolResult(span, res)
		r.EndTool(span, nil)
		outputs = append(outputs, openaiwire.FunctionCallOutput(call.CallID, aiserver.ToolResultString(res)))
	}
	return outputs, nil
}

func callTool(ctx context.Context, call responses.ResponseFunctionToolCall, callable map[string]aiserver.Tool, handlers map[string]aiserver.ToolHandler) (any, error) {
	fn, _ := handlers[call.Name].(aiserver.ToolFunc)
	if _, offered := callable[call.Name]; !offered || fn == nil {
		return nil, fmt.Errorf("openaimessages: no handler registered for tool %q", call.Name)
	}
	args, err := openaiwire.ParseArguments(call.Arguments)
	if err != nil {
		return nil, fmt.Errorf("openaimessages: tool %q arguments: %w", call.Name, err)
	}
	res, err := fn(ctx, args)
	if err != nil {
		return nil, fmt.Errorf("openaimessages: tool %q: %w", call.Name, err) // propagate
	}
	return res, nil
}

// run is the tool loop shared by both paths; onText is nil when blocking.
// abandoned reports that the stream consumer stopped iterating.
func (h *handler) run(ctx context.Context, req aiserver.HandlerRequest, onText func(string) bool) (out string, usage openaiwire.RunUsage, abandoned bool, err error) {
	model := req.Config.Model.Name
	p := handlerkit.ComposePrompt(req, aiserver.ModeMessages)
	r := handlerkit.StartHandlerRun(ctx, kitbase.HandlerSpanOptions{
		Tracer: PackageName, Name: SpanName, System: "openai", RequestModel: model,
	}, req, p)
	defer r.EndOnPanic()
	onText = r.Consumer(onText) // a panic in the consumer's loop body is the consumer stopping

	callable := handlerkit.CallableTools(req.Config, req.ToolHandlers)
	params := newParams(req.Config, toInput(p))
	params.Tools = openaiwire.FunctionTools(callable)
	if onText == nil && req.Config.OutputFormat != nil { // streaming ignores outputFormat
		params.Text = responses.ResponseTextConfigParam{Format: responses.ResponseFormatTextConfigUnionParam{
			OfJSONSchema: &responses.ResponseFormatTextJSONSchemaConfigParam{
				Name: "output", Schema: req.Config.OutputFormat, Strict: param.NewOpt(false),
			},
		}}
	}

	var streamed strings.Builder
	lastModel := model
	for step := 0; ; step++ {
		chat := r.StartChat(model)
		resp, stopped, terr := h.turn(r.Context(), params, onText, &streamed)
		if stopped {
			r.Abandon()
			return "", usage, true, nil
		}
		if terr != nil {
			if resp != nil { // a failed response can report the tokens it spent
				usage.Add(resp.Usage)
				r.AddUsage(kitbase.Partial(openaiwire.Usage(resp.Usage)))
			}
			r.Fail(terr)
			return "", usage, false, terr
		}
		usage.Add(resp.Usage)
		lastModel = openaiwire.ResponseModel(resp, model)
		r.EndChat(chat, lastModel, openaiwire.Usage(resp.Usage), openaiwire.FinishReason(resp))

		if openaiwire.FinishReason(resp) != "tool_calls" {
			out = resp.OutputText()
			break
		}
		if step >= maxSteps {
			terr = fmt.Errorf("%w (%d)", ErrMaxSteps, maxSteps)
			r.Fail(terr)
			return "", usage, false, terr
		}
		outputs, terr := runTools(r, resp, callable, req.ToolHandlers)
		if terr != nil {
			r.Fail(terr)
			return "", usage, false, terr
		}
		// previous_response_id carries the conversation but not tools or
		// text.format (verified live: the follow-up response lists no tools and
		// the model writes tool calls as text), so both are sent again.
		tools, text := params.Tools, params.Text
		params = newParams(req.Config, outputs)
		params.PreviousResponseID = param.NewOpt(resp.ID)
		params.Tools, params.Text = tools, text
	}
	if onText != nil {
		out = streamed.String() // done.output spans every streamed turn
	}
	r.Finish(lastModel, out)
	return out, usage, false, nil
}

// turn performs one provider call. When onText is set it streams, appending
// each text delta to streamed and passing it to onText; stopped reports that
// onText returned false.
func (h *handler) turn(ctx context.Context, params responses.ResponseNewParams, onText func(string) bool, streamed *strings.Builder) (resp *responses.Response, stopped bool, err error) {
	if onText == nil {
		resp, err := h.client.Responses.New(ctx, params)
		if err != nil {
			return nil, false, fmt.Errorf("openaimessages: responses.create: %w", err)
		}
		return resp, false, nil
	}
	resp, stopped, err = openaiwire.StreamTurn(ctx, h.client, params, func(t string) bool {
		streamed.WriteString(t)
		return onText(t)
	})
	if err != nil {
		return resp, false, fmt.Errorf("openaimessages: responses.stream: %w", err)
	}
	return resp, stopped, nil
}

func (h *handler) invoke(ctx context.Context, req aiserver.HandlerRequest) (aiserver.HandlerResult, error) {
	out, usage, _, err := h.run(ctx, req, nil)
	if err != nil {
		return aiserver.HandlerResult{}, err
	}
	return aiserver.HandlerResult{Output: out, Usage: usage.Raw()}, nil
}

func (h *handler) stream(ctx context.Context, req aiserver.HandlerRequest) iter.Seq2[aiserver.HandlerStreamEvent, error] {
	return func(yield func(aiserver.HandlerStreamEvent, error) bool) {
		out, usage, abandoned, err := h.run(ctx, req, func(t string) bool {
			return yield(aiserver.HandlerStreamEvent{Type: aiserver.EventChunk, Text: t}, nil)
		})
		if abandoned {
			return
		}
		if err != nil {
			yield(aiserver.HandlerStreamEvent{}, err)
			return
		}
		yield(aiserver.HandlerStreamEvent{Type: aiserver.EventDone, Output: &out, Usage: usage.Raw()}, nil)
	}
}
