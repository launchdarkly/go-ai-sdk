package aiserver

import (
	"context"
	"errors"
	"fmt"
	"log/slog"
	"maps"
	"slices"
	"strings"
	"sync"
	"time"

	"github.com/launchdarkly/go-sdk-common/v3/ldcontext"
	"github.com/launchdarkly/go-sdk-common/v3/ldreason"
	"github.com/launchdarkly/go-sdk-common/v3/ldvalue"
	ld "github.com/launchdarkly/go-server-sdk/v7"
	"go.opentelemetry.io/otel/attribute"

	"github.com/launchdarkly/go-ai-sdk/internal/bridge"
	"github.com/launchdarkly/go-ai-sdk/internal/kitbase"
)

// Code-defined prompts. An application that keeps its prompt in code (and
// publishes it to an AI Config variation with `ldcli sync`) passes that prompt
// through ResolvePrompt. The code's prompt is the default and LaunchDarkly
// decides per request, the way a feature flag's in-code default works: the
// linked variation runs the code's prompt unchanged, another variation (an
// experiment arm, a guarded rollout's candidate) runs its own prompt, model
// and parameters, and a config that is off, missing or unreachable runs the
// code's prompt with no events. The application makes the provider call
// itself, inside ResolvedPrompt.Track, which records it as one AI run.

// codeDriftAttribute is set to true on a linked run's root span when the
// code's prompt or model differs from the linked variation's.
const codeDriftAttribute = "launchdarkly.code.drift"

// Prompt is a prompt in either shape: an instruction string (Text) or a
// message list (Messages). Messages non-nil means the message-list shape.
type Prompt struct {
	Text     string
	Messages []Message
}

func (p Prompt) isMessages() bool { return p.Messages != nil }

// ResolvedSource says where a ResolvedPrompt's content came from.
type ResolvedSource string

const (
	// ResolvedSourceLinked: the linked variation was served and code owns it,
	// so the content is the code's own.
	ResolvedSourceLinked ResolvedSource = "linked"
	// ResolvedSourceVariation: another variation was served, or the linked
	// variation owned by LaunchDarkly (_ldMeta.managedInCode false), so the
	// content is that variation's.
	ResolvedSourceVariation ResolvedSource = "variation"
	// ResolvedSourceFallback: the config is off, missing, unreachable or
	// invalid, so the content is the code's own and nothing is tracked.
	ResolvedSourceFallback ResolvedSource = "fallback"
)

// ResolvePromptArgs are the inputs to ResolvePrompt. Key, Context and
// LinkedVariation are required; every other field's zero value is its
// default.
type ResolvePromptArgs struct {
	// Key is the AI Config key.
	Key string
	// Context is the LaunchDarkly context the config is evaluated for.
	Context ldcontext.Context
	// LinkedVariation is the key of the variation this code is linked to
	// (`ldcli sync prompts link`). When it is served and code owns it, the
	// code's prompt runs unchanged; once LaunchDarkly owns it
	// (_ldMeta.managedInCode false), its LaunchDarkly content runs. The comparison is exact: a key that differs only by case is
	// another variation. Empty is an error.
	LinkedVariation string
	// Prompt is the code's prompt.
	Prompt Prompt
	// Model, Provider and Parameters are the code's model name, provider
	// name and model parameters, all optional.
	Model      string
	Provider   string
	Parameters map[string]any
	// Variables fill {{placeholders}} in a served variation that is not the
	// linked one, with ldContext injected. The linked variation is not
	// rendered: the code's prompt is used as is.
	Variables map[string]any
	// Handlers run the served variation's judges and its shadow requests.
	// The prompt form has no handler of its own, so without Handlers judges
	// and shadows are skipped, except those SkipJudges or SkipShadows hands
	// to the application.
	Handlers []*ProviderHandler
	// SkipJudges runs no judge: each sampled JudgeTask goes to OnJudgeTask,
	// for RunJudge, instead of running in the background. OnJudgeTask is then
	// required; it must only enqueue the task.
	SkipJudges  bool
	OnJudgeTask func(JudgeTask)
	// SkipShadows runs no shadow request: each sampled ShadowTask goes to
	// OnShadowTask, for RunShadow, instead of running in the background.
	// OnShadowTask is then required; it must only enqueue the task.
	SkipShadows  bool
	OnShadowTask func(ShadowTask)
	// ShadowTimeout bounds each shadow request's handler. Zero means 30
	// seconds; a negative value is an error.
	ShadowTimeout time.Duration
	// CaptureContent gates prompt and completion content, and the evaluated
	// variation, on the run's spans. CaptureDefault follows Configure, else
	// on.
	CaptureContent ContentCapture
}

func (a ResolvePromptArgs) validate() error {
	switch {
	case a.LinkedVariation == "":
		return errorf("ResolvePrompt: LinkedVariation is required")
	case a.Prompt.Text != "" && a.Prompt.isMessages():
		return errorf("ResolvePrompt: set Prompt.Text or Prompt.Messages, not both")
	case a.SkipJudges && a.OnJudgeTask == nil:
		return errorf("ResolvePrompt: SkipJudges requires OnJudgeTask")
	case a.SkipShadows && a.OnShadowTask == nil:
		return errorf("ResolvePrompt: SkipShadows requires OnShadowTask")
	case a.ShadowTimeout < 0:
		return errorf("ResolvePrompt: ShadowTimeout must not be negative")
	}
	return nil
}

// ResolvedPrompt is what ResolvePrompt decided to run. Prompt has the same
// shape as the code's prompt. Pass Prompt, Model, Provider and Parameters to
// your provider call and make that call inside Track.
type ResolvedPrompt struct {
	Prompt     Prompt
	Model      string
	Provider   string
	Parameters map[string]any
	Source     ResolvedSource
	// VariationKey is the served variation's key; empty on the fallback.
	VariationKey string

	run *promptRun // nil on the fallback: Track records nothing
}

// promptRun is a tracked ResolvedPrompt's evaluation: what each run is
// tracked under.
type promptRun struct {
	args    ResolvePromptArgs
	cfg     AiConfig
	meta    VariationMeta
	value   ldvalue.Value
	shadows *shadowEval
	timeout time.Duration
	drift   bool
}

// ResolvePrompt evaluates the AI Config args.Key once for args.Context and
// decides what the code runs:
//
//   - The linked variation served and owned by code (_ldMeta.managedInCode
//     true, missing or not a boolean): the code's prompt, model and
//     parameters, unchanged (nil parameters get the variation's model
//     settings), tracked under the linked variation. When the
//     code and the variation differ, the run's root span carries
//     launchdarkly.code.drift.
//   - The linked variation served and owned by LaunchDarkly (managedInCode
//     false, after `ldcli sync prompts detach`): mapped as another
//     variation, tracked under the linked variation, with no drift. An info
//     line is logged once per variation version.
//   - Another variation served: that variation's prompt (rendered with
//     args.Variables and ldContext, converted to the code's shape), model,
//     provider and model settings (temperature, token limits and the like,
//     merged key by key over the code's parameters; connection settings
//     such as base_url or api_key are never handed back), tracked under
//     that variation. A variation with empty or missing instructions
//     and no messages keeps the code's prompt (so does one whose only
//     messages are user or assistant turns, for an instruction string), with
//     that variation's model, provider and parameters. Content that cannot
//     be converted runs the code's values, untracked, with a warning.
//   - Off, missing, unreachable or invalid: the code's own values, with no
//     events; each condition is logged once per process and config key.
//
// The error is non-nil only for invalid arguments (an empty LinkedVariation,
// both prompt shapes set, SkipJudges or SkipShadows without its callback, a
// negative ShadowTimeout); the ResolvedPrompt returned with it is the code's
// fallback, safe to use. A LaunchDarkly condition never returns an error.
// The LaunchDarkly client is initialized lazily, as for Config.
func ResolvePrompt(ctx context.Context, args ResolvePromptArgs) (*ResolvedPrompt, error) {
	reportUsage("client.resolvePrompt", "", "")
	if err := args.validate(); err != nil {
		return codeFallback(args), err
	}
	return resolvePrompt(ctx, args), nil
}

// codeFallback is the code's own values, untracked.
func codeFallback(a ResolvePromptArgs) *ResolvedPrompt {
	return &ResolvedPrompt{Prompt: a.Prompt, Model: a.Model, Provider: a.Provider, Parameters: a.Parameters, Source: ResolvedSourceFallback}
}

func resolvePrompt(ctx context.Context, args ResolvePromptArgs) (out *ResolvedPrompt) {
	defer func() {
		if r := recover(); r != nil {
			logOnce(slog.LevelError, args.Key+"|sdk_error", "Running the code-defined prompt: the SDK failed while resolving its AI Config",
				"configKey", args.Key, "error", fmt.Sprint(r))
			out = codeFallback(args)
		}
	}()
	shadows := &shadowEval{}
	raw, value, meta, err := readVariationWith(ctx, args.Key, args.Context, shadows.variation, false)
	if err != nil {
		if errors.Is(err, ErrConfigNotFound) && !clientNotReady(err, shadows.reason) {
			logOnce(slog.LevelWarn, args.Key+"|missing", "Running the code-defined prompt: its AI Config was not found",
				"configKey", args.Key, "error", err.Error())
		} else {
			logOnce(slog.LevelWarn, args.Key+"|unreachable", "Running the code-defined prompt: LaunchDarkly is unreachable",
				"configKey", args.Key, "error", err.Error())
		}
		return codeFallback(args)
	}
	if !meta.Enabled {
		logOnce(slog.LevelInfo, args.Key+"|off", "Running the code-defined prompt: its AI Config is turned off", "configKey", args.Key)
		return codeFallback(args)
	}
	cfg, err := parsePromptVariation(raw)
	if err != nil {
		logOnce(slog.LevelWarn, args.Key+"|invalid", "Running the code-defined prompt: its AI Config variation is invalid",
			"configKey", args.Key, "variationKey", meta.VariationKey, "error", err.Error())
		return codeFallback(args)
	}
	timeout := args.ShadowTimeout
	if timeout == 0 {
		timeout = defaultShadowTimeout
	}
	run := &promptRun{args: args, cfg: cfg, meta: *meta, value: value, shadows: shadows, timeout: timeout}
	linked := meta.VariationKey == args.LinkedVariation
	if linked && meta.codeOwned() {
		run.drift = codeDrifts(args, cfg)
		if run.drift {
			logOnce(slog.LevelInfo, fmt.Sprintf("%s|drift|%s|%d", args.Key, meta.VariationKey, meta.Version),
				"The code-defined prompt differs from its linked variation in LaunchDarkly; running the code's prompt",
				"configKey", args.Key, "variationKey", meta.VariationKey, "version", meta.Version)
		}
		// Code that passes no parameters (nil) gets the linked variation's
		// model settings.
		params := maps.Clone(args.Parameters)
		if params == nil {
			if served := servedParameters(cfg.Model.Parameters); len(served) > 0 {
				params = served
			}
		}
		return &ResolvedPrompt{
			Prompt: copyPrompt(args.Prompt), Model: args.Model, Provider: args.Provider,
			Parameters: params, Source: ResolvedSourceLinked, VariationKey: meta.VariationKey, run: run,
		}
	}
	if linked {
		// Detached: LaunchDarkly owns the linked variation, so its content runs,
		// mapped exactly as another variation's.
		logOnce(slog.LevelInfo, fmt.Sprintf("%s|detached|%s|%d", args.Key, meta.VariationKey, meta.Version),
			"The linked variation is owned by LaunchDarkly (managedInCode is false); running its content instead of the code's",
			"configKey", args.Key, "variationKey", meta.VariationKey, "version", meta.Version)
	}
	return mapVariation(args, cfg, *meta, run)
}

// mapVariation is the served variation's content as a copy in the code's
// shape, tracked under that variation: the "another variation" row, and the
// linked variation once LaunchDarkly owns it. The prompt form takes any
// provider, so the only content it cannot run is content that fails to
// convert (rendering a variable panics, for one): then the code's own values
// run, untracked, with one warning per variation key. A variation that
// defines no prompt for the code's shape (definesNoPrompt) keeps the code's
// prompt and applies only its model, provider and parameters, still tracked
// under the served variation.
func mapVariation(args ResolvePromptArgs, cfg AiConfig, meta VariationMeta, run *promptRun) (out *ResolvedPrompt) {
	defer func() {
		if r := recover(); r != nil {
			logOnce(slog.LevelWarn, args.Key+"|cannot_run|"+meta.VariationKey,
				"Running the code-defined prompt: the served variation's content cannot be converted",
				"configKey", args.Key, "variationKey", meta.VariationKey, "reason", fmt.Sprint(r))
			out = codeFallback(args)
		}
	}()
	vars := maps.Clone(args.Variables)
	if vars == nil {
		vars = map[string]any{}
	}
	vars[kitbase.VarLDContext] = kitbase.ContextToMap(args.Context)
	prompt, dropped := servedPrompt(cfg, args.Prompt.isMessages(), vars)
	if definesNoPrompt(cfg, args.Prompt.isMessages()) {
		// The variation changes only other fields (model, parameters,
		// judges): the code's prompt runs with them.
		prompt = copyPrompt(args.Prompt)
	}
	if dropped {
		logOnce(slog.LevelWarn, args.Key+"|dropped|"+meta.VariationKey,
			"The served variation's non-system messages cannot go into an instruction string; they are dropped",
			"configKey", args.Key, "variationKey", meta.VariationKey)
	}
	params := maps.Clone(args.Parameters)
	if served := servedParameters(cfg.Model.Parameters); len(served) > 0 {
		if params == nil {
			params = map[string]any{}
		}
		maps.Copy(params, served)
	}
	return &ResolvedPrompt{
		Prompt: prompt, Model: cfg.Model.Name, Provider: cfg.Provider.Name, Parameters: params,
		Source: ResolvedSourceVariation, VariationKey: meta.VariationKey, run: run,
	}
}

// resolvedParameterKeys are the variation's model.parameters keys
// ResolvePrompt hands back, for the application to pass to its own provider
// call: model and run settings only, in the snake_case and camelCase
// spellings the providers use. Credentials, endpoints, headers, timeouts,
// retries and other connection or host settings are never on it, so a
// variation cannot set them on the application's request.
var resolvedParameterKeys = []string{
	"temperature",
	"top_p", "topP",
	"top_k", "topK",
	"max_tokens", "maxTokens",
	"max_output_tokens", "maxOutputTokens",
	"max_completion_tokens",
	"stop", "stop_sequences", "stopSequences",
	"seed",
	"presence_penalty", "presencePenalty",
	"frequency_penalty", "frequencyPenalty",
	"reasoning_effort", "reasoningEffort",
	"reasoning",
	"thinking",
	"verbosity",
	"n",
	"logprobs",
	"top_logprobs",
	"response_format",
	"parallel_tool_calls",
	"tool_choice",
}

// servedParameters is the variation's model parameters on
// resolvedParameterKeys; every other key is dropped. A nil value counts as
// unset.
func servedParameters(params map[string]any) map[string]any {
	out := map[string]any{}
	for _, k := range resolvedParameterKeys {
		if v, ok := params[k]; ok && v != nil {
			out[k] = v
		}
	}
	return out
}

// parsePromptVariation parses the served variation for the prompt form. A
// variation with no instructions and no messages (one that only changes the
// model, parameters or judges) is valid here: it defines no prompt, so the
// code's runs. Every other rule is kitParseAiConfig's.
func parsePromptVariation(raw any) (AiConfig, error) {
	obj, ok := raw.(map[string]any)
	if !ok {
		return kitParseAiConfig(raw)
	}
	// Only an absent (or null) instructions key and absent, null or empty
	// messages define no prompt; a malformed value of either still fails.
	if obj["instructions"] != nil {
		return kitParseAiConfig(raw)
	}
	switch m := obj["messages"].(type) {
	case nil:
	case []any:
		if len(m) > 0 {
			return kitParseAiConfig(raw)
		}
	default:
		return kitParseAiConfig(raw)
	}
	withEmpty := maps.Clone(obj)
	withEmpty["instructions"] = ""
	cfg, err := kitParseAiConfig(withEmpty)
	if err == nil {
		cfg.Raw = obj
	}
	return cfg, err
}

// definesNoPrompt reports a variation that gives the code's shape no
// prompt: empty or missing instructions and no messages, or, for an
// instruction string, empty instructions and messages with no system turn
// (user and assistant turns cannot become the string).
func definesNoPrompt(cfg AiConfig, asMessages bool) bool {
	if cfg.Instructions != "" {
		return false
	}
	if asMessages {
		return len(cfg.Messages) == 0
	}
	return !slices.ContainsFunc(cfg.Messages, func(m Message) bool { return m.Role == "system" })
}

// clientNotReady reports an evaluation the LaunchDarkly client could not make
// because it has not initialized.
func clientNotReady(err error, reason ldreason.EvaluationReason) bool {
	return errors.Is(err, ld.ErrClientNotInitialized) ||
		(reason.GetKind() == ldreason.EvalReasonError && reason.GetErrorKind() == ldreason.EvalErrorClientNotReady)
}

// servedPrompt is the variation's prompt in the code's shape. With vars, text
// is rendered. An instruction string prefers the variation's instructions,
// else joins its system messages with "\n" (dropped reports non-system
// messages left out); a message list prefers the variation's messages, else
// holds its instructions as one system message.
func servedPrompt(cfg AiConfig, asMessages bool, vars map[string]any) (p Prompt, dropped bool) {
	render := func(s string) string {
		if vars == nil {
			return s
		}
		return ParseTemplate(s, vars)
	}
	if asMessages {
		if len(cfg.Messages) == 0 {
			return Prompt{Messages: []Message{{Role: "system", Text: render(cfg.Instructions)}}}, false
		}
		msgs := copyHistory(cfg.Messages)
		for i := range msgs {
			if msgs[i].Blocks == nil {
				msgs[i].Text = render(msgs[i].Text)
			}
		}
		return Prompt{Messages: msgs}, false
	}
	if cfg.Instructions != "" || len(cfg.Messages) == 0 {
		return Prompt{Text: render(cfg.Instructions)}, false
	}
	var parts []string
	for _, m := range cfg.Messages {
		if m.Role != "system" {
			dropped = true
			continue
		}
		parts = append(parts, render(kitContentText(m)))
	}
	return Prompt{Text: strings.Join(parts, "\n")}, dropped
}

// codeDrifts compares the code's prompt and model name with the linked
// variation's, unrendered, after trimming trailing whitespace. The model is
// compared only when the code names one.
func codeDrifts(a ResolvePromptArgs, cfg AiConfig) bool {
	trim := func(s string) string { return strings.TrimRight(s, " \t\r\n") }
	if a.Model != "" && trim(a.Model) != trim(cfg.Model.Name) {
		return true
	}
	served, _ := servedPrompt(cfg, a.Prompt.isMessages(), nil)
	if !a.Prompt.isMessages() {
		return trim(a.Prompt.Text) != trim(served.Text)
	}
	return !slices.EqualFunc(a.Prompt.Messages, served.Messages, func(x, y Message) bool {
		return x.Role == y.Role && trim(kitContentText(x)) == trim(kitContentText(y))
	})
}

func copyPrompt(p Prompt) Prompt {
	if p.Messages != nil {
		p.Messages = copyHistory(p.Messages)
	}
	return p
}

// Track runs call, the application's own provider call, and returns its
// response and error unchanged. On a tracked ResolvedPrompt it records the
// call as one AI run under the served variation, with the model and provider
// the call used (on a linked run, the code's): an invoke_agent root span
// with one chat span, $ld:ai:generation:success or :error, $ld:ai:duration:total
// and, when the response reports them, $ld:ai:tokens:*, all with one new
// runId. input is the user's input for the call ("" when there is none); it
// is written on the span (subject to content capture) and given to judges
// and shadow requests. Output text and usage are read from OpenAI Chat
// Completions and Responses, Anthropic Messages, Bedrock Converse and llms
// responses, or a plain string; another response shape records no output or
// usage, and its judges are skipped.
//
// After a successful call the served variation's judges run in the
// background (or go to OnJudgeTask with SkipJudges), then its sampled shadow
// requests run (or go to OnShadowTask with SkipShadows), on input plus the
// conversation history passed with History, if any; the resolved Prompt's
// messages are never a shadow's history. Without Handlers the judges are
// skipped, with one warning per config key. Both start only once Track has
// recorded the run, just before it returns. Shadows need a non-empty input,
// and Handlers unless SkipShadows hands them off. Shutdown cancels
// background work and waits for it to record its cancelled failures.
//
// A call that returns an error is a failed run: $ld:ai:generation:error and
// $ld:ai:duration:total once, the root span ERROR with error.type (the
// provider error's name as the TypeScript and Python SDKs give it, else the
// error's type) and http.response.status_code when the error has one. A
// call whose ctx was cancelled or passed its deadline is labelled error.type
// cancelled with launchdarkly.run.cancelled=true. When call returns a
// response beside its error and that response reports usage, those tokens
// are sent too and the root carries them; otherwise a failure sends no token
// events. The error is returned unchanged. Wrap errors with %w so their
// type stays visible.
//
// On the fallback, Track runs call and records nothing. A call that panics
// is tracked as a failed run and the panic continues. Track can be called
// any number of times: each call is its own run. A nil call is an error.
func (p *ResolvedPrompt) Track(ctx context.Context, input string, call func(context.Context) (any, error), opts ...TrackOption) (any, error) {
	if call == nil {
		return nil, errorf("ResolvedPrompt.Track: call is nil")
	}
	if p == nil || p.run == nil {
		return call(ctx)
	}
	var o trackOptions
	for _, opt := range opts {
		opt(&o)
	}
	return p.run.track(ctx, p, input, copyHistory(o.history), call)
}

// TrackOption configures one ResolvedPrompt.Track call.
type TrackOption func(*trackOptions)

type trackOptions struct {
	history []Message
}

// History is the conversation before Track's input, for the run's shadow
// requests: each shadow runs on the input plus these messages. Without it a
// shadow gets no history; the resolved prompt's messages are never used.
// The messages are copied.
func History(messages []Message) TrackOption {
	return func(o *trackOptions) { o.history = messages }
}

func (r *promptRun) track(ctx context.Context, p *ResolvedPrompt, input string, history []Message, call func(context.Context) (any, error)) (any, error) {
	var (
		resp    any
		callErr error
		read    responseRead
	)
	model, provider := p.Model, p.Provider
	if model == "" {
		model = r.cfg.Model.Name
	}
	if provider == "" {
		provider = r.cfg.Provider.Name
	}
	system, turns := spanPrompt(p.Prompt, input)
	h := createHandler(ProvidesFor{Provider: provider, Mode: kitNormalizeMode(r.meta.Mode)}, func(ctx context.Context, req HandlerRequest) (HandlerResult, error) {
		run := kitStartHandlerRun(ctx, kitbase.HandlerSpanOptions{
			Tracer: PackageName, Name: "invoke_agent", System: strings.ToLower(provider), RequestModel: model,
		}, req, prompt{System: system, Turns: turns})
		defer run.EndOnPanic()
		chat := run.StartChat(model)
		resp, callErr = call(run.Context())
		if callErr != nil {
			// A response returned beside the error (a stream that reported
			// usage, then failed) has spent its tokens: the root carries them
			// and the run sends them beside its error.
			var spent map[string]any
			if resp != nil {
				if partial := readResponse(resp); partial.usage != nil {
					spent = partial.usage
					run.AddUsage(kitbase.Partial(partial.spanUsage()))
				}
			}
			run.Fail(callErr)
			return HandlerResult{Usage: spent}, callErr
		}
		read = readResponse(resp)
		run.EndChat(chat, read.model, read.spanUsage(), read.finish)
		run.Finish(read.model, read.text)
		return HandlerResult{Output: read.text, Usage: read.usage}, nil
	}, nil, r.args.CaptureContent)
	var spanAttrs []attribute.KeyValue
	if r.drift {
		spanAttrs = []attribute.KeyValue{attribute.Bool(codeDriftAttribute, true)}
	}
	// The run's events name the model and provider the call used: on a linked
	// run that is the code's, which may differ from the variation's. The
	// variation's model config key and version then name a model that did not
	// run, so they are left off.
	cfg, meta := r.cfg, r.meta
	if model != cfg.Model.Name {
		meta.ModelKey, meta.ModelVersion = "", nil
	}
	cfg.Model.Name, cfg.Provider.Name = model, provider
	res, err := executeAndTrack(ctx, execArgs{
		configKey: r.args.Key, config: cfg, meta: meta, value: r.value, userCtx: r.args.Context, handler: h,
		userInput: input, variables: r.args.Variables, run: bridge.RunOptions{SpanAttributes: spanAttrs},
		failureRules: true, // a Track call follows the Config rules for failures and cancellation
	})
	if err != nil {
		return resp, callErr
	}
	// executeAndTrack has recorded the whole run (generation, duration,
	// tokens and the spans), so the judges and shadows start only now, as the
	// last step before Track returns, and never see the run unrecorded.
	r.afterRun(ctx, input, history, read, res.TrackData)
	return resp, nil
}

// spanPrompt is the request the root span records: the prompt plus the
// input as the last user turn.
func spanPrompt(p Prompt, input string) (string, []Message) {
	var system []string
	var turns []Message
	if p.isMessages() {
		for _, m := range p.Messages {
			if m.Role == "system" {
				system = append(system, kitContentText(m))
				continue
			}
			turns = append(turns, m)
		}
	} else if p.Text != "" {
		system = append(system, p.Text)
	}
	if input != "" {
		turns = append(turns, Message{Role: "user", Text: input})
	}
	return strings.Join(system, "\n"), turns
}

// afterRun schedules a successful run's judges and then its shadows. It
// never fails the run. history, the app's own (History on Track), goes to
// the shadows.
func (r *promptRun) afterRun(ctx context.Context, input string, history []Message, read responseRead, td TrackData) {
	defer func() {
		if rec := recover(); rec != nil {
			sdkLogger().Warn("Skipping the code-defined run's judges and shadows: they could not be scheduled", "configKey", r.args.Key, "panic", rec)
		}
	}()
	hasJudges := r.cfg.JudgeConfiguration != nil && len(r.cfg.JudgeConfiguration.Judges) > 0
	if hasJudges && !read.ok {
		sdkLogger().Debug("Skipping judges: the response shape is not one the SDK reads output from", "configKey", r.args.Key)
		hasJudges = false
	}
	ja := judgeArgs{cfg: r.cfg, userCtx: r.args.Context, handlers: r.args.Handlers, userInput: input, output: read.text,
		parentTD: td, existingClient: true, logErrors: true, deferred: r.args.SkipJudges}
	if hasJudges && !r.args.SkipJudges && len(r.args.Handlers) == 0 {
		logOnce(slog.LevelWarn, r.args.Key+"|judges_skipped",
			"Skipping the code-defined prompt's judges: ResolvePrompt runs them only on Handlers, or hands them to OnJudgeTask with SkipJudges",
			"configKey", r.args.Key)
		hasJudges = false
	}
	if r.args.SkipJudges || !hasJudges {
		if hasJudges {
			tasks, _ := buildJudgeTasks(ctx, ja)
			for _, t := range tasks {
				r.handOff("judge", func() { r.args.OnJudgeTask(t) })
			}
		}
		r.dispatchShadows(ctx, input, history, td)
		return
	}
	goBackground(ctx, func(ctx context.Context) {
		_, _ = runJudges(ctx, ja)
		if ctx.Err() == nil {
			r.dispatchShadows(ctx, input, history, td)
		}
	})
}

// dispatchShadows selects the run's sampled shadows and runs them in the
// background, or hands them to OnShadowTask. Each gets the Track input and
// the history the app passed to Track, never the resolved prompt's messages:
// when another variation is served those are its template turns.
func (r *promptRun) dispatchShadows(ctx context.Context, input string, history []Message, td TrackData) {
	if r.shadows == nil || r.shadows.shadows == nil {
		return
	}
	// Deferred shadows run later on the application's own handlers, so only
	// shadows that run here need Handlers.
	if input == "" || (len(r.args.Handlers) == 0 && !r.args.SkipShadows) {
		logOnce(slog.LevelDebug, r.args.Key+"|shadows_skipped",
			"Skipping shadow requests: a code-defined prompt runs them only with a non-empty input to Track, and Handlers unless SkipShadows hands them off",
			"configKey", r.args.Key)
		return
	}
	cfg := &AIConfig{args: ConfigArgs{Key: r.args.Key, Handlers: r.args.Handlers}}
	tasks := cfg.shadowTasks(ctx, r.shadows, servedRun{
		userInput: input, userCtx: r.args.Context, call: CallOptions{Variables: r.args.Variables, History: history},
		runID: td.RunID, variation: r.meta.VariationKey, handlers: r.args.Handlers, timeout: r.timeout,
		deferred: r.args.SkipShadows,
	})
	if !r.args.SkipShadows {
		startShadows(ctx, tasks, r.args.Handlers)
		return
	}
	for _, t := range tasks {
		r.handOff("shadow", func() { r.args.OnShadowTask(t) })
	}
}

// handOff calls an application callback; a panic is logged and the run is
// unaffected.
func (r *promptRun) handOff(kind string, fn func()) {
	defer func() {
		if rec := recover(); rec != nil {
			sdkLogger().Error("The "+kind+" task callback panicked", "configKey", r.args.Key, "panic", rec)
		}
	}()
	fn()
}

// resolveLogged holds the conditions already logged, so each is logged once
// per process. Shutdown clears it.
var resolveLogged sync.Map

func init() { bridge.OnShutdown(func(context.Context) { resolveLogged.Clear() }) }

func logOnce(level slog.Level, key, msg string, attrs ...any) {
	if _, seen := resolveLogged.LoadOrStore(key, struct{}{}); seen {
		return
	}
	sdkLogger().Log(context.Background(), level, msg, attrs...)
}
