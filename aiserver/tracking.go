package aiserver

import (
	"context"
	"encoding/json"
	"errors"
	"iter"
	"maps"
	"slices"
	"strings"
	"sync"
	"time"

	"github.com/google/uuid"
	"github.com/launchdarkly/go-sdk-common/v3/ldcontext"
	"github.com/launchdarkly/go-sdk-common/v3/ldvalue"

	"github.com/launchdarkly/go-ai-sdk/internal/bridge"
	"github.com/launchdarkly/go-ai-sdk/internal/kitbase"
	"github.com/launchdarkly/go-ai-sdk/internal/telemetry"
	"github.com/launchdarkly/go-ai-sdk/internal/trajectory"
)

func track(event string, ctx ldcontext.Context, td TrackData, metric float64) {
	if !ctx.IsDefined() { // no context, no tracking (an undefined context cannot be sent)
		return
	}
	c, epoch := clientAndEpoch()
	if c == nil {
		return
	}
	if td.extra != nil && td.extra.shadow {
		if td.extra.epoch != 0 && td.extra.epoch != epoch {
			return
		}
		event = bridge.ShadowEventKey(event)
	}
	b, _ := json.Marshal(td)
	data := ldvalue.Parse(b)
	if td.extra != nil {
		merged := ldvalue.ValueMapBuildFromMap(data.AsValueMap())
		for k, v := range td.extra.fields {
			merged.Set(k, ldvalue.CopyArbitraryValue(v))
		}
		data = merged.Build().AsValue()
	}
	safeTrack(c, event, ctx, metric, data)
}

// Track sends a LaunchDarkly AI tracking event with td as its data.
// Applications use it to record a deferred judge's result (see RunJudge and
// JudgeRunResult.TrackData); handler and adapter packages use it too. A
// missing client or a failing track never returns an error, because
// telemetry must not fail an AI call.
func Track(event string, ctx ldcontext.Context, td TrackData, metric float64) {
	track(event, ctx, td, metric)
}

// kitWrapToolHandlers wraps each tool so a call emits `$ld:ai:tool_call`.
// A NativeTool keeps its ToolName and gains a working trackCall. Synthetic
// `__handoff_` routing tools are passed through without tracking.
func kitWrapToolHandlers(tools map[string]ToolHandler, userCtx ldcontext.Context, td TrackData) map[string]ToolHandler {
	out := make(map[string]ToolHandler, len(tools))
	for name, h := range tools {
		toolTD := td
		toolTD.ToolKey = name
		switch t := h.(type) {
		case *NativeTool:
			out[name] = &NativeTool{ToolName: t.ToolName, track: func() { track("$ld:ai:tool_call", userCtx, toolTD, 1) }}
		case ToolFunc:
			if strings.HasPrefix(name, trajectory.HandoffPrefix) {
				out[name] = t
				continue
			}
			out[name] = ToolFunc(func(ctx context.Context, args map[string]any) (any, error) {
				track("$ld:ai:tool_call", userCtx, toolTD, 1)
				telemetry.Settle(ctx) // a handler called from the tool binds its own setting
				return t(ctx, args)
			})
		}
	}
	return out
}

type execArgs struct {
	configKey string
	config    AiConfig
	meta      VariationMeta
	value     ldvalue.Value // the evaluated variation; Null when unknown
	userCtx   ldcontext.Context
	handler   *ProviderHandler
	userInput string
	tools     map[string]ToolHandler
	variables map[string]any
	graphKey  string
	// resolveSource marks a ResolvedPrompt.Track run's events; "" on every
	// other run.
	resolveSource ResolvedSource
	history       []Message
	run           bridge.RunOptions
	// failureRules marks a Config Invoke or Stream, or a graph node. Its failed
	// or cancelled call sends the tokens spent before it failed, and a
	// stream whose consumer stops reading is tracked as a failure. Judges
	// leave it false and keep their own rules.
	failureRules bool
	// epoch is the client epoch the run belongs to, or 0 to take the current
	// one. A shadow's inline judge passes the shadow's own, so the judge's
	// events are dropped too when a newer client replaced the shadow's.
	epoch uint64
}

// execResult is one tracked invocation's outcome.
type execResult struct {
	Output     any
	Usage      TokenUsage
	TrackData  TrackData
	Trajectory string // rendered tool-call trajectory; "" when no tool was observable
}

func newTrackData(configKey string, cfg AiConfig, meta VariationMeta, graphKey string) TrackData {
	td := TrackData{
		RunID:        uuid.NewString(),
		ConfigKey:    configKey,
		VariationKey: meta.VariationKey,
		Version:      meta.Version,
		ModelName:    cfg.Model.Name,
		ProviderName: cfg.Provider.Name,
		GraphKey:     graphKey,
		ModelKey:     meta.ModelKey,
		ModelVersion: meta.ModelVersion,
		// The Go server SDK does not expose the environment id, so it is
		// configured, as in Python; it becomes feature_flag.set.id.
		EnvironmentID: envValue("LD_ENVIRONMENT_ID"),
	}
	if td.Version == 0 {
		td.Version = 1
	}
	return td
}

// prepare builds the handler request: tools are first wrapped by the
// trajectory recorder (on the original map, so a native tool is still seen
// as native) and then by the tool-call tracking wrapper.
func (a execArgs) prepare() (TrackData, HandlerRequest, *trajectory.Recorder) {
	td := newTrackData(a.configKey, a.config, a.meta, a.graphKey)
	td.ResolveSource = a.resolveSource
	if a.run.RunID != "" {
		td.RunID = a.run.RunID
	}
	if len(a.run.TrackData) > 0 || a.run.ShadowEvents {
		td.extra = &extraTrackData{fields: maps.Clone(a.run.TrackData), shadow: a.run.ShadowEvents}
		if td.extra.epoch = a.epoch; td.extra.epoch == 0 {
			_, td.extra.epoch = clientAndEpoch()
		}
	}
	rec := trajectory.NewRecorder()
	exposed := make(map[string]bool, len(a.config.Tools))
	for k := range a.config.Tools {
		exposed[k] = true
	}
	recorded := make(map[string]ToolHandler, len(a.tools))
	// Sorted, so the trajectory's "Tools available" line is byte-stable.
	for _, name := range slices.Sorted(maps.Keys(a.tools)) {
		// a.tools holds every registered tool, across all variations; the handler gets
		// only the ones this config attaches. No Tools means no tools.
		if _, attached := a.config.Tools[name]; !attached {
			continue
		}
		h := a.tools[name]
		if fn, ok := h.(ToolFunc); ok && trajectory.ShouldObserve(name, exposed) {
			recorded[name] = ToolFunc(rec.Observe(name, fn))
			continue
		}
		recorded[name] = h
	}
	vars := maps.Clone(a.variables)
	if vars == nil {
		vars = map[string]any{}
	}
	vars[kitbase.VarLDContext] = kitbase.ContextToMap(a.userCtx) // always overwrites a caller's ldContext
	vars[varLDContextTyped] = a.userCtx
	vars[kitbase.VarLD] = td
	// The variation holds the prompt, so only a handler that captures content gets it.
	delete(vars, varLDValue)
	if !a.value.IsNull() && a.handler.CaptureContent.enabled() {
		vars[varLDValue] = flagValue{a.value}
	}
	if len(a.run.SpanAttributes) > 0 {
		vars[varLDSpanAttributes] = spanAttributes(a.run.SpanAttributes)
	}
	if a.run.NoFlagEvent {
		vars[varLDNoFlagEvent] = noFlagEvent{}
	}
	return td, HandlerRequest{
		Config:       a.config,
		UserInput:    a.userInput,
		ToolHandlers: kitWrapToolHandlers(recorded, a.userCtx, td),
		Variables:    vars,
		History:      a.history,
	}, rec
}

func trackSuccess(userCtx ldcontext.Context, td TrackData, start time.Time) {
	track("$ld:ai:duration:total", userCtx, td, float64(time.Since(start).Milliseconds()))
	track("$ld:ai:generation:success", userCtx, td, 1)
}

// errStreamAbandoned is the failure of a stream whose consumer stopped
// reading before the done event. It is tracked, never returned.
var errStreamAbandoned = errors.New("cancelled: the stream consumer stopped reading")

// callScope links one Config call to the handler kit run its handler opens,
// so the tokens the run reported before a failure, or before the consumer
// stopped reading, reach the call's tracking. A shadow's deadline returns
// while its handler may still be running, hence the lock.
type callScope struct {
	mu      sync.Mutex
	claimed bool
	usage   kitbase.SpanUsage
	ok      bool
	// consumerPanicked is set while a panic from the stream consumer's loop
	// body unwinds through the handler, so the handler's EndOnPanic ends its
	// spans as abandoned (cancelled), not as a handler panic.
	consumerPanicked bool
}

func (s *callScope) markConsumerPanic() {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.consumerPanicked = true
}

func (s *callScope) consumerPanic() bool {
	if s == nil {
		return false
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.consumerPanicked
}

type callScopeKey struct{}

func withCallScope(ctx context.Context) (context.Context, *callScope) {
	s := &callScope{}
	return context.WithValue(ctx, callScopeKey{}, s), s
}

// claimCallScope returns ctx's call scope to the first handler run started
// in it, and nil to any other: a run a tool starts under the handler's
// context is not the call's handler.
func claimCallScope(ctx context.Context) *callScope {
	s, _ := ctx.Value(callScopeKey{}).(*callScope)
	if s == nil {
		return nil
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.claimed {
		return nil
	}
	s.claimed = true
	return s
}

func (s *callScope) add(u kitbase.SpanUsage) {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.usage.Add(u)
	if !u.Unreported {
		s.ok = true
	}
}

// spentUsage is what a failed call spent: the usage its handler returned
// with the error (an InvokeFunc's HandlerResult.Usage, or the Usage on a
// StreamFunc's error item), else the usage the handler's kit run reported.
// The zero TokenUsage when neither has any.
func spentUsage(raw map[string]any, s *callScope) TokenUsage {
	if raw != nil {
		return kitParseUsage(raw)
	}
	if s == nil {
		return TokenUsage{}
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	if !s.ok {
		return TokenUsage{}
	}
	return TokenUsage{Input: s.usage.Input, Output: s.usage.Output, Total: s.usage.Input + s.usage.Output}
}

// trackFailure tracks a failed or cancelled call: duration and
// generation:error once, then, on a Config call, the tokens it spent before
// it failed. A failure before any usage sends no token events.
func (a execArgs) trackFailure(td TrackData, start time.Time, raw map[string]any, s *callScope) {
	track("$ld:ai:duration:total", a.userCtx, td, float64(time.Since(start).Milliseconds()))
	track("$ld:ai:generation:error", a.userCtx, td, 1)
	if a.failureRules {
		trackTokens(a.userCtx, td, spentUsage(raw, s))
	}
}

// trackPanic, deferred around a handler call, tracks a panicking handler as
// a failed generation and re-panics: Go's panic is the handler's other
// error path, and the caller's own recovery must still see it.
func (a execArgs) trackPanic(td TrackData, start time.Time, s *callScope) {
	if r := recover(); r != nil {
		a.trackFailure(td, start, nil, s)
		panic(r)
	}
}

func trackTokens(userCtx ldcontext.Context, td TrackData, u TokenUsage) {
	if u.Total > 0 {
		track("$ld:ai:tokens:total", userCtx, td, u.Total)
	}
	if u.Input > 0 {
		track("$ld:ai:tokens:input", userCtx, td, u.Input)
	}
	if u.Output > 0 {
		track("$ld:ai:tokens:output", userCtx, td, u.Output)
	}
}

// scope gives a Config call's handler a call scope; other calls get none.
func (a execArgs) scope(ctx context.Context) (context.Context, *callScope) {
	if !a.failureRules {
		return ctx, nil
	}
	return withCallScope(ctx)
}

func executeAndTrack(ctx context.Context, a execArgs) (execResult, error) {
	td, req, rec := a.prepare()
	ctx = bindCall(ctx, a.handler.CaptureContent)
	ctx, scope := a.scope(ctx)
	start := time.Now()
	res, err := func() (HandlerResult, error) {
		defer a.trackPanic(td, start, scope)
		return a.handler.Invoke(ctx, req)
	}()
	if err != nil {
		a.trackFailure(td, start, res.Usage, scope)
		return execResult{TrackData: td, Trajectory: rec.Render()}, err
	}
	trackSuccess(a.userCtx, td, start)
	usage := kitParseUsage(res.Usage)
	trackTokens(a.userCtx, td, usage)
	if res.Output == nil {
		res.Output = ""
	}
	return execResult{Output: res.Output, Usage: usage, TrackData: td, Trajectory: rec.Render()}, nil
}

func outputString(out any) string {
	switch t := out.(type) {
	case nil:
		return ""
	case string:
		return t
	default:
		b, _ := json.Marshal(t)
		return string(b)
	}
}

type streamDone struct {
	response   string
	usage      TokenUsage
	td         TrackData
	trajectory string
}

// executeAndStream yields chunk events; done is filled in after the stream
// completes. It falls back to Invoke when the handler has no Stream. On a
// Config call or a graph node, a stream whose consumer stops reading, by
// breaking out of the loop or panicking in its body, is tracked as a
// failure with the tokens spent so far.
func executeAndStream(ctx context.Context, a execArgs, done *streamDone) iter.Seq2[HandlerStreamEvent, error] {
	return func(yield func(HandlerStreamEvent, error) bool) {
		td, req, rec := a.prepare()
		ctx := bindCall(ctx, a.handler.CaptureContent)
		ctx, scope := a.scope(ctx)
		start := time.Now()
		var full strings.Builder
		var rawUsage map[string]any
		var err error
		// A panic raised by the consumer's loop body passes through emit; it
		// is not a handler failure but the consumer stopping, so it is
		// tracked as abandonment, and only other panics as handler failures.
		inYield, tracked, abandoned := false, false, false
		emit := func(text string) bool {
			inYield = true
			defer func() {
				if inYield && scope != nil {
					// Still set: the consumer's loop body panicked. This runs
					// before the panic reaches the handler's EndOnPanic.
					scope.markConsumerPanic()
				}
			}()
			ok := yield(HandlerStreamEvent{Type: EventChunk, Text: text}, nil)
			inYield = false
			return ok
		}
		defer func() {
			if tracked {
				return
			}
			if inYield {
				if a.failureRules {
					a.trackFailure(td, start, nil, scope)
				}
				return // recover is not called, so the panic continues
			}
			if r := recover(); r != nil {
				a.trackFailure(td, start, nil, scope)
				panic(r)
			}
		}()
		if a.handler.Stream != nil {
			for ev, e := range a.handler.Stream(ctx, req) {
				if e != nil {
					err = e
					rawUsage = ev.Usage // tokens spent before the failure, when the handler reports them
					break
				}
				switch ev.Type {
				case EventChunk:
					full.WriteString(ev.Text)
					if !emit(ev.Text) {
						abandoned = true
					}
				case EventDone:
					if ev.Output != nil {
						full.Reset()
						full.WriteString(*ev.Output)
					}
					rawUsage = ev.Usage
				}
				if abandoned {
					break
				}
			}
		} else {
			var res HandlerResult
			res, err = a.handler.Invoke(ctx, req)
			rawUsage = res.Usage
			if err == nil {
				full.WriteString(outputString(res.Output)) // streaming ignores outputFormat
				if full.Len() > 0 && !emit(full.String()) {
					abandoned = true
				}
			}
		}
		if abandoned {
			// The handler has returned: it saw yield report false and ended its
			// spans before the range loop above exited.
			tracked = true
			if a.failureRules {
				// A handler that has no Stream finished before the consumer
				// stopped, so its whole usage was spent. Its spans already
				// ended OK, since the provider call itself succeeded; only
				// the events record the cancellation.
				a.trackFailure(td, start, rawUsage, scope)
			}
			return
		}
		tracked = true
		if err != nil {
			a.trackFailure(td, start, rawUsage, scope)
			yield(HandlerStreamEvent{}, err)
			return
		}
		trackSuccess(a.userCtx, td, start)
		usage := kitParseUsage(rawUsage)
		trackTokens(a.userCtx, td, usage)
		*done = streamDone{response: full.String(), usage: usage, td: td, trajectory: rec.Render()}
	}
}
