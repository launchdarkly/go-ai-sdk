package aiserver

import (
	"context"
	"encoding/json"
	"fmt"
	"iter"
	"math"
	"time"

	"github.com/launchdarkly/go-sdk-common/v3/ldcontext"
	"github.com/launchdarkly/go-sdk-common/v3/ldvalue"

	"github.com/launchdarkly/go-ai-sdk/internal/bridge"
	"github.com/launchdarkly/go-ai-sdk/internal/kitbase"
)

// ConfigArgs are the options for Config.
type ConfigArgs struct {
	Key          string
	Handlers     []*ProviderHandler // JS `handler` (one or many); Go has no union, so always a slice
	ToolHandlers map[string]ToolHandler
	Registry     *Registry
	SkipJudges   bool
	// SkipShadows returns the sampled shadow requests, for RunShadow,
	// instead of running them in the background: Invoke returns them in
	// ProviderResponse.ShadowTasks and Stream on its done event's
	// ShadowTasks, empty when no shadow was sampled.
	SkipShadows bool
	// ShadowTimeout bounds each shadow request's handler. Zero means 30
	// seconds; a negative value makes Invoke and Stream return an error.
	ShadowTimeout time.Duration
}

// AIConfig is the value Config returns.
type AIConfig struct {
	args ConfigArgs
	opts bridge.RunOptions
}

// Config is the unified AI Config entry point.
func Config(args ConfigArgs) *AIConfig { return &AIConfig{args: args} }

func variationToAny(v ldvalue.Value) any {
	var out any
	_ = json.Unmarshal([]byte(v.JSONString()), &out)
	return out
}

func readVariation(ctx context.Context, key string, userCtx ldcontext.Context) (map[string]any, *VariationMeta, error) {
	raw, _, meta, err := readVariationWith(ctx, key, userCtx, nil, false)
	return raw, meta, err
}

func readVariationWith(ctx context.Context, key string, userCtx ldcontext.Context, variation bridge.Variation, existingClient bool) (raw map[string]any, value ldvalue.Value, meta *VariationMeta, err error) {
	var c LDClient
	if existingClient {
		c, err = GetClient()
	} else {
		c, err = InitClient(ctx, InitOptions{})
	}
	if err != nil {
		return nil, ldvalue.Null(), nil, err
	}
	def := ldvalue.ObjectBuild().SetBool("enabled", false).Build()
	var v ldvalue.Value
	var evalErr error
	if variation != nil {
		v, evalErr = variation(c, key, userCtx, def)
	} else {
		v, evalErr = c.JSONVariation(key, userCtx, def)
	}
	raw, _ = variationToAny(v).(map[string]any)
	if m, ok := raw["_ldMeta"].(map[string]any); ok {
		meta = parseMeta(m)
	}
	if meta == nil {
		// No AI Config came back. Keep the SDK's reason (client not ready,
		// unknown flag, wrong type) so the error names the real cause.
		if evalErr != nil {
			return nil, ldvalue.Null(), nil, fmt.Errorf("%w: variation %s returned null: %w", ErrConfigNotFound, key, evalErr)
		}
		return nil, ldvalue.Null(), nil, fmt.Errorf("%w: variation %s returned null: the flag does not exist or is not an AI Config", ErrConfigNotFound, key)
	}
	return raw, v, meta, nil
}

// parseMeta reads `_ldMeta` field by field, so one malformed field (for
// example a non-integer modelVersion) drops only that field.
func parseMeta(m map[string]any) *VariationMeta {
	meta := &VariationMeta{}
	meta.Enabled, _ = m["enabled"].(bool)
	meta.VariationKey, _ = m["variationKey"].(string)
	meta.Mode, _ = m["mode"].(string)
	meta.ModelKey, _ = m["modelKey"].(string)
	if v, ok := m["version"].(float64); ok && v == math.Trunc(v) {
		meta.Version = int(v)
	}
	if v, ok := m["modelVersion"].(float64); ok && v == math.Trunc(v) {
		n := int(v)
		meta.ModelVersion = &n
	}
	meta.ManagedInCode = parseManagedInCode(m)
	return meta
}

// extractVariation also returns the variation as the LaunchDarkly SDK
// evaluated it, for feature_flag.result.value.
func extractVariation(ctx context.Context, key string, userCtx ldcontext.Context, variation bridge.Variation, existingClient bool) (AiConfig, VariationMeta, ldvalue.Value, error) {
	raw, value, meta, err := readVariationWith(ctx, key, userCtx, variation, existingClient)
	if err != nil {
		return AiConfig{}, VariationMeta{}, ldvalue.Null(), err
	}
	if !meta.Enabled {
		return AiConfig{}, VariationMeta{}, ldvalue.Null(), fmt.Errorf("%w: variation %s is not enabled", ErrConfigDisabled, key)
	}
	cfg, err := kitParseAiConfig(raw)
	if err != nil {
		return AiConfig{}, VariationMeta{}, ldvalue.Null(), errorf("invalid AI config for %q: %w", key, err)
	}
	return cfg, *meta, value, nil
}

func selectHandler(cfg AiConfig, meta VariationMeta, handlers []*ProviderHandler) (*ProviderHandler, error) {
	if cfg.Provider.Name == "" {
		return nil, errorf("provider not found")
	}
	return kitSelectHandler(handlers, cfg.Provider.Name, kitNormalizeMode(meta.Mode))
}

// kitSelectHandler is the config() routing rule: the handler whose
// ProvidesFor is exactly {provider, mode}, else {"*", mode}, with the
// handler's mode normalized like the config's ("completion" is messages).
// Every path that routes a config by provider uses it, so the rule lives in
// one place.
func kitSelectHandler(handlers []*ProviderHandler, provider string, mode Mode) (*ProviderHandler, error) {
	for _, want := range []ProvidesFor{{provider, mode}, {kitbase.WildcardProvider, mode}} {
		for _, h := range handlers {
			if h.ProvidesFor.Provider == want.Provider && handlerMode(h) == want.Mode {
				return h, nil
			}
		}
	}
	for _, h := range handlers {
		if h.ProvidesFor.Provider == provider || h.ProvidesFor.Provider == kitbase.WildcardProvider {
			return nil, fmt.Errorf("%w %s with mode %s", ErrNoHandler, provider, mode)
		}
	}
	return nil, fmt.Errorf("%w %s", ErrNoHandler, provider)
}

type resolved struct {
	cfg      AiConfig
	meta     VariationMeta
	value    ldvalue.Value
	handler  *ProviderHandler
	handlers []*ProviderHandler
	tools    map[string]ToolHandler
}

func (c *AIConfig) resolve(ctx context.Context, userCtx ldcontext.Context, shadows *shadowEval) (resolved, error) {
	handlers := resolveHandlers(c.args.Registry, c.args.Handlers)
	tools := resolveTools(c.args.Registry, c.args.ToolHandlers)
	variation := c.opts.Variation
	if shadows != nil {
		variation = shadows.variation
	}
	cfg, meta, value, err := extractVariation(ctx, c.args.Key, userCtx, variation, c.opts.ExistingClient)
	if err != nil {
		return resolved{}, err
	}
	if !c.opts.NoSkillTools {
		cfg = withSkillTools(c.args.Key, cfg)
	}
	h, err := selectHandler(cfg, meta, handlers)
	if err != nil {
		return resolved{}, err
	}
	return resolved{cfg, meta, value, h, handlers, tools}, nil
}

func resolveOutputFormat(raw any, outputFormat map[string]any) any {
	s, isStr := raw.(string)
	if outputFormat == nil || !isStr {
		return raw
	}
	if v, ok := kitbase.ParseJSONWithPossibleFences(s); ok {
		return v
	}
	return s // best effort
}

// wrapHandler applies the run's WrapHandler to h, the handler that runs the
// config. Judges keep the unwrapped handlers. A non-nil WrapHandler of any
// other type is an internal programming error, so it panics rather than
// silently dropping the wrapper (for a shadow, its deadline).
func (c *AIConfig) wrapHandler(h *ProviderHandler) *ProviderHandler {
	if c.opts.WrapHandler == nil {
		return h
	}
	wrap, ok := c.opts.WrapHandler.(func(*ProviderHandler) *ProviderHandler)
	if !ok {
		panic(fmt.Sprintf("launchdarkly ai: RunOptions.WrapHandler must be func(*aiserver.ProviderHandler) *aiserver.ProviderHandler, got %T", c.opts.WrapHandler))
	}
	return wrap(h)
}

// judgeRun returns the run options of each judge's own call. A judge call
// keeps its own run id and track data; on a shadow run it also goes on the
// shadow keys and carries the run's TrackData (the shadow fields).
func (c *AIConfig) judgeRun() bridge.RunOptions {
	if !c.opts.ShadowEvents {
		return bridge.RunOptions{}
	}
	return bridge.RunOptions{TrackData: c.opts.TrackData, ShadowEvents: true}
}

// newShadowEval returns the evaluation record a run's shadows are selected
// from, or nil when the run evaluates its flag its own way (a shadow's own
// run, for one), which runs no shadows.
func (c *AIConfig) newShadowEval() *shadowEval {
	if c.opts.Variation != nil {
		return nil
	}
	return &shadowEval{}
}

// Invoke runs the config once. variables and history may be nil. A call
// that fails, or whose ctx is cancelled or passes its deadline, is tracked
// as a failure ($ld:ai:generation:error and $ld:ai:duration:total once, plus
// the $ld:ai:tokens:* it had already spent), and its error is returned
// unchanged. Once the served call and its judges succeed, each sampled
// shadow request of the matched rule or fallthrough runs in the background,
// or is returned in ProviderResponse.ShadowTasks with SkipShadows. A shadow
// follows the same failure rules under $ld:ai-shadow:*, and its handler
// spans end cancelled when it passes ShadowTimeout.
func (c *AIConfig) Invoke(ctx context.Context, userInput string, userCtx ldcontext.Context, opts ...CallOption) (ProviderResponse, error) {
	co := NewCallOptions(opts...)
	variables, history := co.Variables, co.History
	if !c.opts.NoUsage {
		reportUsage("client.config.invoke", "", "")
	}
	timeout, err := c.shadowTimeout()
	if err != nil {
		return ProviderResponse{}, err
	}
	shadows := c.newShadowEval()
	r, err := c.resolve(ctx, userCtx, shadows)
	if err != nil {
		return ProviderResponse{}, err
	}
	res, err := executeAndTrack(ctx, execArgs{
		configKey: c.args.Key, config: r.cfg, meta: r.meta, value: r.value, userCtx: userCtx, handler: c.wrapHandler(r.handler),
		userInput: userInput, tools: r.tools, variables: variables, history: history, run: c.opts, failureRules: true,
	})
	if err != nil {
		return ProviderResponse{}, err
	}
	parsed := resolveOutputFormat(res.Output, r.cfg.OutputFormat)
	resp := ProviderResponse{Response: parsed, Usage: res.Usage, TrackData: res.TrackData}
	ja := judgeArgs{cfg: r.cfg, userCtx: userCtx, handler: r.handler, handlers: r.handlers,
		userInput: userInput, output: outputString(parsed), parentTD: res.TrackData, trajectory: res.Trajectory,
		existingClient: c.opts.ExistingClient, logErrors: c.opts.LogJudgeErrors, run: c.judgeRun()}
	if c.args.SkipJudges {
		resp.JudgeTasks, err = buildJudgeTasks(ctx, ja)
	} else {
		resp.JudgeResults, err = runJudges(ctx, ja)
	}
	if err != nil {
		return resp, err
	}
	if shadows != nil {
		tasks := c.shadowTasks(ctx, shadows, servedRun{userInput: userInput, userCtx: userCtx, call: co,
			runID: res.TrackData.RunID, variation: r.meta.VariationKey, handlers: r.handlers, timeout: timeout})
		if c.args.SkipShadows {
			resp.ShadowTasks = append([]ShadowTask{}, tasks...)
		} else {
			startShadows(ctx, tasks, r.handlers)
		}
	}
	return resp, nil
}

// Stream yields chunk events then one done event. Usage is reported and the
// ctx (conversation id, parent span) is captured when Stream is called. A
// stream that fails, whose ctx is cancelled, or that the caller stops
// reading before done is tracked as a failure, with the tokens it had
// already spent, as Invoke is. Once the served call and its judges succeed,
// its shadow requests start in the background before the done event is
// yielded, or are on the done event's ShadowTasks with SkipShadows.
func (c *AIConfig) Stream(ctx context.Context, userInput string, userCtx ldcontext.Context, opts ...CallOption) iter.Seq2[StreamEvent, error] {
	co := NewCallOptions(opts...)
	variables, history := co.Variables, co.History
	if !c.opts.NoUsage {
		reportUsage("client.config.stream", "", "")
	}
	return func(yield func(StreamEvent, error) bool) {
		timeout, err := c.shadowTimeout()
		if err != nil {
			yield(StreamEvent{}, err)
			return
		}
		shadows := c.newShadowEval()
		r, err := c.resolve(ctx, userCtx, shadows)
		if err != nil {
			yield(StreamEvent{}, err)
			return
		}
		var done streamDone
		for ev, err := range executeAndStream(ctx, execArgs{
			configKey: c.args.Key, config: r.cfg, meta: r.meta, value: r.value, userCtx: userCtx, handler: c.wrapHandler(r.handler),
			userInput: userInput, tools: r.tools, variables: variables, history: history, run: c.opts, failureRules: true,
		}, &done) {
			if err != nil {
				yield(StreamEvent{}, err)
				return
			}
			if !yield(StreamEvent{Type: EventChunk, Text: ev.Text}, nil) {
				return
			}
		}
		out := StreamEvent{Type: EventDone, Response: done.response, Usage: done.usage}
		if !c.args.SkipJudges {
			jr, err := runJudges(ctx, judgeArgs{cfg: r.cfg, userCtx: userCtx, handler: r.handler, handlers: r.handlers,
				userInput: userInput, output: done.response, parentTD: done.td, trajectory: done.trajectory,
				existingClient: c.opts.ExistingClient, logErrors: c.opts.LogJudgeErrors, run: c.judgeRun()})
			if err != nil {
				yield(StreamEvent{}, err)
				return
			}
			if len(jr) > 0 {
				out.JudgeResults = jr
			}
		}
		if shadows != nil {
			tasks := c.shadowTasks(ctx, shadows, servedRun{userInput: userInput, userCtx: userCtx, call: co,
				runID: done.td.RunID, variation: r.meta.VariationKey, handlers: r.handlers, timeout: timeout})
			if c.args.SkipShadows {
				out.ShadowTasks = append([]ShadowTask{}, tasks...)
			} else {
				startShadows(ctx, tasks, r.handlers)
			}
		}
		yield(out, nil)
	}
}

// InspectResult is the result of InspectConfig.
type InspectResult struct {
	Enabled bool
	Config  *AiConfig
	Meta    *VariationMeta
}

// InspectConfig reads a variation without invoking a model. A turned-off
// variation is Enabled false and a nil error. Init, evaluation, and parse
// failures are errors, returned with the zero InspectResult.
func InspectConfig(ctx context.Context, key string, userCtx ldcontext.Context) (InspectResult, error) {
	reportUsage("client.inspectConfig", "", "")
	raw, meta, err := readVariation(ctx, key, userCtx)
	if err != nil {
		return InspectResult{}, err
	}
	res := InspectResult{Enabled: meta.Enabled, Meta: meta}
	if !meta.Enabled {
		return res, nil
	}
	cfg, err := kitParseAiConfig(raw)
	if err != nil {
		return InspectResult{}, errorf("invalid AI config for %q: %w", key, err)
	}
	res.Config = &cfg
	return res, nil
}
