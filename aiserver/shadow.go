package aiserver

import (
	"bytes"
	"context"
	"crypto/sha1" //nolint:gosec // a sampling bucket, not a security check
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"maps"
	"runtime"
	"slices"
	"strconv"
	"sync"
	"time"

	"github.com/launchdarkly/go-sdk-common/v3/ldcontext"
	"github.com/launchdarkly/go-sdk-common/v3/ldreason"
	"github.com/launchdarkly/go-sdk-common/v3/ldvalue"
	"go.opentelemetry.io/otel/attribute"

	"github.com/launchdarkly/go-ai-sdk/internal/bridge"
	"github.com/launchdarkly/go-ai-sdk/internal/kitbase"
)

// Shadow requests. A shadow request runs another variation of the same AI
// Config (B) on the served call's input, without serving it. LaunchDarkly
// attaches shadows to a targeting rule or the fallthrough and delivers them
// in the served variation's shadowConfiguration. Config's Invoke and Stream
// run every sampled shadow in the background once the served call (A) and
// its judges succeed; with ConfigArgs.SkipShadows, they are returned as
// ShadowTasks (on the response, or on the stream's done event) for
// RunShadow instead. A shadow's response is
// discarded: it is tracked on its own $ld:ai-shadow:* events, never on
// $ld:ai:*, and never changes or delays the served response.

const (
	defaultShadowTimeout = 30 * time.Second
	fallthroughSlot      = "fallthrough"
	bucketScale          = float64(0xFFFFFFFFFFFFFFF)
)

var errShadowTimeout = errors.New("timeout")

// shadowCancelGrace is how long a timed-out shadow waits for its handler to
// return, so usage the handler records or returns as it stops still reaches
// the call's spent tokens. A handler that ignores its ctx is abandoned after
// it.
const shadowCancelGrace = time.Second

// ShadowTask is everything needed to run and track one sampled shadow
// request. Running it evaluates no flag except the shadow's judges. It
// survives a JSON round trip.
type ShadowTask struct {
	ConfigKey       string            `json:"configKey"`
	ShadowRequestID string            `json:"shadowRequestId"`
	Config          AiConfig          `json:"config"`
	Meta            VariationMeta     `json:"meta"`
	UserInput       string            `json:"userInput"`
	History         []Message         `json:"history,omitempty"`
	Variables       ShadowVariables   `json:"variables,omitempty"`
	UserContext     ldcontext.Context `json:"userContext"`
	Timeout         time.Duration     `json:"timeout"`
	TrackData       map[string]any    `json:"trackData"`
	SpanAttributes  map[string]any    `json:"spanAttributes"`
	// ConversationID is the caller's conversation id when the shadow was
	// sampled. RunShadow runs under exactly this id.
	ConversationID string `json:"conversationId,omitempty"`
	// ConfigRaw is Config.Raw, which Config drops from JSON. RunShadow uses it
	// when Config.Raw is empty.
	ConfigRaw map[string]any `json:"configRaw,omitempty"`
}

// ShadowResult is the outcome of one shadow run. It has no response text:
// the answer is discarded.
type ShadowResult struct {
	Usage     TokenUsage     `json:"usage"`
	TrackData map[string]any `json:"trackData"`
	// Error is set, and never empty, whenever the shadow failed: its handler
	// failed or panicked, it timed out ("timeout"), it had no matching
	// handler, or ctx was done before it started.
	Error string `json:"error,omitempty"`
	// JudgeResults are the scores the shadow's judges gave its response,
	// keyed by judge key. Nil unless at least one judge scored.
	JudgeResults map[string]JudgeResult `json:"judgeResults,omitempty"`
}

// ShadowVariables are a ShadowTask's template variables. It decodes from
// JSON as a background shadow sees its variables: a number is a float64,
// except a whole number beyond ±2^53, which is an int64 (a uint64 above that
// range) so it keeps its exact value.
type ShadowVariables map[string]any

// UnmarshalJSON decodes v as a background shadow sees its variables.
func (v *ShadowVariables) UnmarshalJSON(b []byte) error {
	vars, err := decodeVariables(b)
	if err != nil {
		return err
	}
	*v = vars
	return nil
}

// RunShadow runs and tracks one ShadowTask, such as one from
// ProviderResponse.ShadowTasks, then runs the shadow's judges on its
// response. It uses the client InitClient or InitWithClient set up and never
// starts one.
//
// A shadow never fails its caller. The result is never nil, and every
// failure of the shadow (a failed or panicking handler, the task's timeout,
// no handler for the shadow's provider, a ctx that is done, or no client
// after Shutdown) is tracked where it can be and reported in
// ShadowResult.Error, with a nil error. A judge that fails is logged and
// skipped without setting Error. The returned error is reserved for a task
// that cannot be run at all, such as a zero ShadowTask (no ConfigKey or no
// ShadowRequestID); then nothing runs or is tracked, and ShadowResult.Error
// holds the same message.
func RunShadow(ctx context.Context, task ShadowTask, handlers []*ProviderHandler) (*ShadowResult, error) {
	reportUsage("client.runShadow", "", "")
	if task.ConfigKey == "" || task.ShadowRequestID == "" {
		err := errorf("RunShadow: the task has no ConfigKey or ShadowRequestID")
		return &ShadowResult{Error: err.Error()}, err
	}
	res := runShadow(ctx, task, handlers)
	return &res, nil
}

// shadowTimeout is the timeout each of this config's shadows gets.
func (c *AIConfig) shadowTimeout() (time.Duration, error) {
	switch {
	case c.args.ShadowTimeout < 0:
		return 0, errorf("ConfigArgs.ShadowTimeout must not be negative")
	case c.args.ShadowTimeout == 0:
		return defaultShadowTimeout, nil
	}
	return c.args.ShadowTimeout, nil
}

// shadowEval records the served variation's one flag evaluation, so the
// shadows of the matched rule or fallthrough can be selected afterwards.
type shadowEval struct {
	reason  ldreason.EvaluationReason
	shadows any
}

type detailClient interface {
	JSONVariationDetail(key string, c ldcontext.Context, def ldvalue.Value) (ldvalue.Value, ldreason.EvaluationDetail, error)
}

// variation is Config's flag evaluation: it reads the reason when the client
// can, and removes the shadowConfiguration key, even when it is null, before
// the served variation runs. A client without JSONVariationDetail runs no
// shadows.
func (e *shadowEval) variation(client bridge.VariationClient, key string, c ldcontext.Context, def ldvalue.Value) (ldvalue.Value, error) {
	var v ldvalue.Value
	var err error
	if detailed, ok := client.(detailClient); ok {
		var detail ldreason.EvaluationDetail
		v, detail, err = detailed.JSONVariationDetail(key, c, def)
		e.reason = detail.Reason
	} else {
		v, err = client.JSONVariation(key, c, def)
	}
	shadows, present := v.TryGetByKey("shadowConfiguration")
	if !present {
		return v, err
	}
	if !shadows.IsNull() {
		_ = json.Unmarshal([]byte(shadows.JSONString()), &e.shadows)
	}
	stripped := ldvalue.ObjectBuildWithCapacity(v.Count())
	for _, k := range v.Keys(nil) {
		if k != "shadowConfiguration" {
			stripped.Set(k, v.GetByKey(k))
		}
	}
	return stripped.Build(), err
}

// servedRun is what the served call leaves for its shadows.
type servedRun struct {
	userInput string
	userCtx   ldcontext.Context
	call      CallOptions
	runID     string
	variation string // the served variation's key
	handlers  []*ProviderHandler
	timeout   time.Duration
	// deferred selects tasks the application runs later with RunShadow and
	// its own handlers. A shadow is still checked against the handlers passed
	// here, if any, and skipped when none of them covers its provider.
	deferred bool
}

// shadowTasks selects the sampled shadows of a successful served call.
// Preparing them never fails the call: a panic is recovered and logged.
func (c *AIConfig) shadowTasks(ctx context.Context, e *shadowEval, s servedRun) (tasks []ShadowTask) {
	defer func() {
		if r := recover(); r != nil {
			sdkLogger().Warn("Skipping shadow requests: they could not be prepared", "panic", r)
			tasks = nil
		}
	}()
	return selectShadowTasks(ctx, c.args.Key, e, s)
}

// startShadows runs each task in the background.
func startShadows(ctx context.Context, tasks []ShadowTask, handlers []*ProviderHandler) {
	for _, task := range tasks {
		startShadow(ctx, task, handlers)
	}
}

var (
	// backgroundRunning counts background work (shadows, and a code-defined
	// run's judges), so tests can wait for it.
	backgroundRunning sync.WaitGroup
	backgroundMu      sync.Mutex
	// backgroundWork is the background work still running.
	backgroundWork = map[*bgWork]struct{}{}
	// backgroundGoroutines maps the goroutines running background work (its
	// own goroutine, and a shadow handler's) to that work, so Shutdown
	// called from inside it does not wait for itself.
	backgroundGoroutines = map[uint64]*bgWork{}
	// shutdownCallers is the background work now inside Shutdown, and
	// callersChanged is closed and replaced each time one enters.
	shutdownCallers = map[*bgWork]struct{}{}
	callersChanged  = make(chan struct{})
)

// bgWork is one piece of background work: a shadow, or a code-defined run's
// judges and shadows.
type bgWork struct {
	cancel context.CancelFunc
	done   chan struct{}
}

type bgWorkKey struct{}

func init() {
	bridge.WaitShadows = backgroundRunning.Wait
	bridge.OnShutdown(cancelBackground) // anything started while Shutdown waited
}

// backgroundShutdownWait caps how long Shutdown waits for cancelled
// background work, so a handler that ignores cancellation cannot block
// Shutdown. A variable so tests can shorten it.
var backgroundShutdownWait = 5 * time.Second

// stopBackground cancels all running background work and waits for it to
// finish, up to ctx's deadline or backgroundShutdownWait, so each piece
// records its cancelled failure and spent tokens while the client is still
// set. Work started while it waits is cancelled and waited for too.
//
// It does not cancel or wait for self, the caller's own work (Shutdown
// cancels that last), and it cancels but does not wait for work that is
// itself inside Shutdown, which is waiting in turn. Shutdown runs it before
// it clears and flushes the client.
func stopBackground(ctx context.Context, self *bgWork) {
	limit := time.NewTimer(backgroundShutdownWait)
	defer limit.Stop()
	for {
		var pending []*bgWork
		backgroundMu.Lock()
		for w := range backgroundWork {
			if w == self {
				continue
			}
			w.cancel()
			if _, inShutdown := shutdownCallers[w]; !inShutdown {
				pending = append(pending, w)
			}
		}
		changed := callersChanged
		backgroundMu.Unlock()
		if len(pending) == 0 {
			return
		}
		for i := 0; i < len(pending); {
			select {
			case <-pending[i].done:
				i++
			case <-changed:
				// Another piece of work entered Shutdown: stop waiting for it.
				i = len(pending) + 1
			case <-ctx.Done():
				sdkLogger().Warn("Shutdown stopped waiting for background AI work: its context ended", "error", ctx.Err())
				return
			case <-limit.C:
				sdkLogger().Warn("Shutdown stopped waiting for background AI work: it did not stop in time", "wait", backgroundShutdownWait)
				return
			}
		}
	}
}

// enterShutdown records w as calling Shutdown until the returned func is
// called; other Shutdown calls do not wait for it meanwhile, since it is
// waiting for them.
func enterShutdown(w *bgWork) func() {
	backgroundMu.Lock()
	shutdownCallers[w] = struct{}{}
	close(callersChanged)
	callersChanged = make(chan struct{})
	backgroundMu.Unlock()
	return func() {
		backgroundMu.Lock()
		delete(shutdownCallers, w)
		backgroundMu.Unlock()
	}
}

// callingWork is the background work running on the calling goroutine, or
// nil.
func callingWork() *bgWork {
	backgroundMu.Lock()
	defer backgroundMu.Unlock()
	return backgroundGoroutines[goroutineID()]
}

// cancelBackground cancels all running background work but the work inside
// Shutdown, which its own Shutdown call cancels last.
func cancelBackground(context.Context) {
	backgroundMu.Lock()
	defer backgroundMu.Unlock()
	for w := range backgroundWork {
		if _, inShutdown := shutdownCallers[w]; !inShutdown {
			w.cancel()
		}
	}
}

// onBackgroundGoroutine records the calling goroutine as running w, until
// the returned func is called.
func onBackgroundGoroutine(w *bgWork) func() {
	id := goroutineID()
	backgroundMu.Lock()
	backgroundGoroutines[id] = w
	backgroundMu.Unlock()
	return func() {
		backgroundMu.Lock()
		delete(backgroundGoroutines, id)
		backgroundMu.Unlock()
	}
}

// goroutineID is the calling goroutine's id, read from its stack header
// ("goroutine 18 [running]:"); 0 if it cannot be read. Only Shutdown's
// self-wait check uses it.
func goroutineID() uint64 {
	var buf [64]byte
	b := bytes.TrimPrefix(buf[:runtime.Stack(buf[:], false)], []byte("goroutine "))
	if i := bytes.IndexByte(b, ' '); i > 0 {
		id, _ := strconv.ParseUint(string(b[:i]), 10, 64)
		return id
	}
	return 0
}

// startShadow runs one shadow in the background.
func startShadow(ctx context.Context, task ShadowTask, handlers []*ProviderHandler) {
	goBackground(ctx, func(ctx context.Context) { runShadow(ctx, task, handlers) })
}

// goBackground runs fn on its own goroutine, detached from the caller's
// cancellation so it outlives the request; ctx keeps its values and trace.
// Shutdown cancels it. A panic in fn is recovered and logged.
func goBackground(ctx context.Context, fn func(context.Context)) {
	ctx, cancel := context.WithCancel(context.WithoutCancel(ctx))
	w := &bgWork{cancel: cancel, done: make(chan struct{})}
	ctx = context.WithValue(ctx, bgWorkKey{}, w)
	backgroundMu.Lock()
	backgroundWork[w] = struct{}{}
	backgroundMu.Unlock()
	backgroundRunning.Go(func() {
		leave := onBackgroundGoroutine(w)
		defer func() {
			if r := recover(); r != nil {
				sdkLogger().Error("background AI work panicked", "panic", r)
			}
			leave()
			backgroundMu.Lock()
			delete(backgroundWork, w)
			backgroundMu.Unlock()
			cancel()
			close(w.done)
		}()
		fn(ctx)
	})
}

func slotFor(reason ldreason.EvaluationReason) (string, bool) {
	switch reason.GetKind() {
	case ldreason.EvalReasonFallthrough:
		return fallthroughSlot, true
	case ldreason.EvalReasonRuleMatch:
		return reason.GetRuleID(), reason.GetRuleID() != ""
	}
	return "", false
}

type shadowEntry struct {
	id, variationKey, ownerKind, ownerID string
	samplingRate, endsAt                 float64
}

func parseShadowEntry(raw any) (shadowEntry, bool) {
	m, _ := raw.(map[string]any)
	e := shadowEntry{}
	e.id, _ = m["id"].(string)
	e.variationKey, _ = m["variationKey"].(string)
	e.ownerKind, _ = m["ownerKind"].(string)
	e.ownerID, _ = m["ownerId"].(string)
	rate, rateOK := m["samplingRate"].(float64)
	endsAt, endsOK := m["endsAt"].(float64)
	e.samplingRate, e.endsAt = rate, endsAt
	return e, e.id != "" && e.variationKey != "" && rateOK && endsOK
}

// inShadowSample is the sticky per-context sampling decision:
// sha1("<id>.<canonical key>")[:15] / 0xFFFFFFFFFFFFFFF < samplingRate.
func inShadowSample(shadowID string, c ldcontext.Context, samplingRate float64) bool {
	canonical, _, ok := kitbase.ContextIdentity(c)
	if !ok {
		return false
	}
	if samplingRate >= 1 {
		return true
	}
	sum := sha1.Sum([]byte(shadowID + "." + canonical)) //nolint:gosec // a sampling bucket
	n, _ := strconv.ParseUint(hex.EncodeToString(sum[:])[:15], 16, 64)
	return float64(n)/bucketScale < samplingRate
}

// shadowVariation parses an enabled shadow variation without its tools and
// shadows. Its judges stay, to score its response.
func shadowVariation(raw any) (AiConfig, VariationMeta, bool) {
	value, _ := deepCopy(raw).(map[string]any)
	metaRaw, _ := value["_ldMeta"].(map[string]any)
	if metaRaw["enabled"] != true {
		return AiConfig{}, VariationMeta{}, false
	}
	// managedInCode is read leniently, as parseMeta reads it: a non-boolean
	// value is dropped rather than failing the shadow.
	ownership := parseManagedInCode(metaRaw)
	delete(metaRaw, "managedInCode")
	var meta VariationMeta
	b, _ := json.Marshal(metaRaw)
	if json.Unmarshal(b, &meta) != nil {
		return AiConfig{}, VariationMeta{}, false
	}
	meta.ManagedInCode = ownership
	for _, k := range []string{"_ldMeta", "tools", "shadowConfiguration"} {
		delete(value, k)
	}
	cfg, err := kitParseAiConfig(value)
	return cfg, meta, err == nil
}

func shadowHandler(cfg AiConfig, meta VariationMeta, handlers []*ProviderHandler) *ProviderHandler {
	h, err := selectHandler(cfg, meta, handlers)
	if err != nil {
		return nil
	}
	return h
}

func selectShadowTasks(ctx context.Context, configKey string, e *shadowEval, s servedRun) []ShadowTask {
	slot, ok := slotFor(e.reason)
	if !ok {
		return nil
	}
	configuration, _ := e.shadows.(map[string]any)
	shadows, _ := configuration["shadows"].(map[string]any)
	variations, _ := configuration["variations"].(map[string]any)
	entries, _ := shadows[slot].([]any)
	nowMs := float64(time.Now().UnixMilli())
	conversation := conversationID(ctx)
	var tasks []ShadowTask
	for _, raw := range entries {
		entry, ok := parseShadowEntry(raw)
		if !ok || entry.endsAt <= nowMs || !inShadowSample(entry.id, s.userCtx, entry.samplingRate) {
			continue
		}
		cfg, meta, ok := shadowVariation(variations[entry.variationKey])
		if !ok {
			continue
		}
		if (!s.deferred || len(s.handlers) > 0) && shadowHandler(cfg, meta, s.handlers) == nil {
			sdkLogger().Debug("Skipping shadow request: no handler for its provider", "shadowRequestId", entry.id)
			continue
		}
		vars, err := jsonCopy(s.call.Variables)
		if err != nil {
			sdkLogger().Warn("Skipping shadow request: its variables could not be copied", "shadowRequestId", entry.id, "error", err)
			continue
		}
		configRaw, _ := deepCopy(cfg.Raw).(map[string]any)
		tasks = append(tasks, ShadowTask{
			ConfigKey:       configKey,
			ShadowRequestID: entry.id,
			Config:          cfg,
			Meta:            meta,
			UserInput:       s.userInput,
			History:         copyHistory(s.call.History),
			Variables:       vars,
			UserContext:     s.userCtx,
			Timeout:         s.timeout,
			TrackData: map[string]any{
				"runId":               s.runID,
				"isShadow":            true,
				"primaryVariationKey": s.variation,
				"shadowRequestId":     entry.id,
				"ownerKind":           entry.ownerKind,
				"ownerId":             entry.ownerID,
			},
			SpanAttributes: map[string]any{
				"launchdarkly.is_shadow":                    true,
				"launchdarkly.shadow.request.id":            entry.id,
				"launchdarkly.shadow.primary.variation.key": s.variation,
			},
			ConversationID: conversation,
			ConfigRaw:      configRaw,
		})
	}
	return tasks
}

// shadowTrackData is the event data of one run of the shadow, as its events
// carry it, with extra merged in.
func shadowTrackData(configKey string, cfg AiConfig, meta VariationMeta, runID string, extra map[string]any) map[string]any {
	td := newTrackData(configKey, cfg, meta, "")
	td.RunID = runID
	m := trackDataMap(td)
	maps.Copy(m, extra)
	return m
}

func runShadow(ctx context.Context, task ShadowTask, handlers []*ProviderHandler) (res ShadowResult) {
	runID, _ := task.TrackData["runId"].(string)
	res = ShadowResult{TrackData: shadowTrackData(task.ConfigKey, task.Config, task.Meta, runID, task.TrackData)}
	defer func() {
		if r := recover(); r != nil {
			res.Error = fmt.Sprintf("panic: %v", r)
		}
	}()
	ctx = context.WithValue(ctx, conversationKey{}, task.ConversationID)
	if err := ctx.Err(); err != nil {
		res.Error = errorText(err)
		return res
	}
	if shadowHandler(task.Config, task.Meta, handlers) == nil {
		res.Error = "no handler for provider " + task.Config.Provider.Name
		return res
	}
	timeout := task.Timeout
	if timeout <= 0 {
		timeout = defaultShadowTimeout
	}
	extra := maps.Clone(task.TrackData)
	delete(extra, "runId")
	cfg := task.Config
	if cfg.Raw == nil {
		cfg.Raw = task.ConfigRaw
	}
	value := shadowValue(cfg, task.Meta)
	// The deadline wraps only B's handler: B's judges run after it, on the
	// caller's handlers, with no timeout of their own.
	run := &AIConfig{args: ConfigArgs{Key: task.ConfigKey, Handlers: handlers}, opts: bridge.RunOptions{
		Variation: func(bridge.VariationClient, string, ldcontext.Context, ldvalue.Value) (ldvalue.Value, error) {
			return value, nil
		},
		RunID:          runID,
		TrackData:      extra,
		SpanAttributes: toAttributes(task.SpanAttributes),
		ExistingClient: true,
		NoUsage:        true,
		NoFlagEvent:    true,
		// A shadow gets no tools, including the tools of its skills: it is
		// not a caller's run, and reading its skills would log conflicts
		// that no one can act on.
		NoSkillTools: true,
		WrapHandler: func(h *ProviderHandler) *ProviderHandler {
			return withDeadline(h, timeout)
		},
		LogJudgeErrors: true,
		ShadowEvents:   true,
	}}
	vars, _ := deepCopy(map[string]any(task.Variables)).(map[string]any)
	resp, err := run.Invoke(ctx, task.UserInput, task.UserContext,
		WithVariables(vars), WithHistory(copyHistory(task.History)))
	if err != nil {
		res.Error = errorText(err)
		return res
	}
	res.Usage = resp.Usage
	if len(resp.JudgeResults) > 0 {
		res.JudgeResults = resp.JudgeResults
	}
	res.TrackData = trackDataMap(resp.TrackData)
	maps.Copy(res.TrackData, task.TrackData)
	return res
}

// shadowValue rebuilds the variation value Config parses: the config's own
// fields plus its _ldMeta.
func shadowValue(cfg AiConfig, meta VariationMeta) ldvalue.Value {
	value, _ := deepCopy(cfg.Raw).(map[string]any)
	if value == nil {
		b, _ := json.Marshal(cfg)
		_ = json.Unmarshal(b, &value)
	}
	value["_ldMeta"] = meta
	return ldvalue.FromJSONMarshal(value)
}

// withDeadline makes the handler fail with errShadowTimeout once timeout
// passes, so the normal tracking path records the timeout once. A late
// result's output is discarded, but its usage is kept as a failed call's
// is. At the timeout, or when its ctx is cancelled (Shutdown cancels a
// background shadow), it waits up to shadowCancelGrace for the handler to
// return, so the tokens it spent are tracked beside the failure.
func withDeadline(h *ProviderHandler, timeout time.Duration) *ProviderHandler {
	invoke := func(ctx context.Context, req HandlerRequest) (HandlerResult, error) {
		ctx, cancel := context.WithTimeoutCause(ctx, timeout, errShadowTimeout)
		defer cancel()
		type outcome struct {
			res HandlerResult
			err error
		}
		done := make(chan outcome, 1)
		go func() {
			if w, ok := ctx.Value(bgWorkKey{}).(*bgWork); ok {
				defer onBackgroundGoroutine(w)() // the handler is part of that work
			}
			defer func() {
				if r := recover(); r != nil {
					done <- outcome{err: fmt.Errorf("handler panicked: %v", r)}
				}
			}()
			res, err := h.Invoke(ctx, req)
			done <- outcome{res, err}
		}()
		select {
		case o := <-done:
			if errors.Is(context.Cause(ctx), errShadowTimeout) {
				return HandlerResult{Usage: o.res.Usage}, errShadowTimeout
			}
			return o.res, o.err
		case <-ctx.Done():
			cause := context.Cause(ctx)
			grace := time.NewTimer(shadowCancelGrace)
			defer grace.Stop()
			select {
			case o := <-done:
				return HandlerResult{Usage: o.res.Usage}, cause
			case <-grace.C:
				return HandlerResult{}, cause
			}
		}
	}
	return &ProviderHandler{ProvidesFor: h.ProvidesFor, CaptureContent: h.CaptureContent, Invoke: invoke}
}

func trackDataMap(td TrackData) map[string]any {
	var m map[string]any
	b, _ := json.Marshal(td)
	_ = json.Unmarshal(b, &m)
	return m
}

func toAttributes(m map[string]any) []attribute.KeyValue {
	var attrs []attribute.KeyValue
	for _, k := range slices.Sorted(maps.Keys(m)) {
		switch v := m[k].(type) {
		case string:
			attrs = append(attrs, attribute.String(k, v))
		case bool:
			attrs = append(attrs, attribute.Bool(k, v))
		case float64:
			attrs = append(attrs, attribute.Float64(k, v))
		case int:
			attrs = append(attrs, attribute.Int(k, v))
		}
	}
	return attrs
}

func deepCopy(v any) any {
	switch t := v.(type) {
	case map[string]any:
		if t == nil {
			return t
		}
		out := make(map[string]any, len(t))
		for k, val := range t {
			out[k] = deepCopy(val)
		}
		return out
	case []any:
		if t == nil {
			return t
		}
		out := make([]any, len(t))
		for i, val := range t {
			out[i] = deepCopy(val)
		}
		return out
	}
	return v
}

// errorText is never empty, so a worker that checks Error sees every failure.
func errorText(err error) string {
	if msg := err.Error(); msg != "" {
		return msg
	}
	return "error"
}

// jsonCopy detaches m from the caller: a background shadow reads it after
// Invoke returns, so no map or slice inside it may be shared.
func jsonCopy(m map[string]any) (map[string]any, error) {
	if m == nil {
		return nil, nil
	}
	b, err := json.Marshal(m)
	if err != nil {
		return nil, err
	}
	return decodeVariables(b)
}

// maxExactInt is the largest whole number every float64 at or below it can
// hold exactly.
const maxExactInt = 1 << 53

// decodeVariables decodes variables as ShadowVariables documents.
func decodeVariables(b []byte) (map[string]any, error) {
	d := json.NewDecoder(bytes.NewReader(b))
	d.UseNumber()
	var out map[string]any
	if err := d.Decode(&out); err != nil {
		return nil, err
	}
	fromNumbers(out)
	return out, nil
}

// fromNumbers replaces every json.Number inside v, in place.
func fromNumbers(v any) any {
	switch t := v.(type) {
	case map[string]any:
		for k, val := range t {
			t[k] = fromNumbers(val)
		}
	case []any:
		for i, val := range t {
			t[i] = fromNumbers(val)
		}
	case json.Number:
		if i, err := strconv.ParseInt(string(t), 10, 64); err == nil && (i > maxExactInt || i < -maxExactInt) {
			return i
		}
		if u, err := strconv.ParseUint(string(t), 10, 64); err == nil && u > maxExactInt {
			return u
		}
		f, _ := t.Float64()
		return f
	}
	return v
}

func copyHistory(history []Message) []Message {
	if history == nil {
		return nil
	}
	out := make([]Message, len(history))
	for i, m := range history {
		if m.Blocks != nil {
			blocks := make([]ContentBlock, len(m.Blocks))
			for j, b := range m.Blocks {
				if b.Source != nil {
					src := *b.Source
					b.Source = &src
				}
				blocks[j] = b
			}
			m.Blocks = blocks
		}
		out[i] = m
	}
	return out
}
