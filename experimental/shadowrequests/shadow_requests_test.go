package shadowrequests

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"iter"
	"log/slog"
	"reflect"
	"slices"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/launchdarkly/go-sdk-common/v3/ldcontext"
	"github.com/launchdarkly/go-sdk-common/v3/ldreason"
	"github.com/launchdarkly/go-sdk-common/v3/ldvalue"

	"github.com/launchdarkly/go-ai-sdk/aiserver"
	"github.com/launchdarkly/go-ai-sdk/internal/bridge"
	"github.com/launchdarkly/go-ai-sdk/internal/handlerkit"
	"github.com/launchdarkly/go-ai-sdk/internal/kitbase"
)

type trackedEvent struct {
	event  string
	metric float64
	data   map[string]any
}

// shadowLD is an LD client double with JSONVariationDetail.
type shadowLD struct {
	mu             sync.Mutex
	value          any
	values         map[string]any // per flag key, ahead of value
	reason         ldreason.EvaluationReason
	variationCalls int
	detailCalls    int
	tracks         []trackedEvent
}

func (f *shadowLD) JSONVariation(key string, _ ldcontext.Context, def ldvalue.Value) (ldvalue.Value, error) {
	f.mu.Lock()
	defer f.mu.Unlock()
	f.variationCalls++
	if v, ok := f.values[key]; ok {
		return ldvalue.FromJSONMarshal(v), nil
	}
	if f.value == nil {
		return def, nil
	}
	return ldvalue.FromJSONMarshal(f.value), nil
}

func (f *shadowLD) JSONVariationDetail(_ string, _ ldcontext.Context, def ldvalue.Value) (ldvalue.Value, ldreason.EvaluationDetail, error) {
	f.mu.Lock()
	defer f.mu.Unlock()
	f.detailCalls++
	v := def
	if f.value != nil {
		v = ldvalue.FromJSONMarshal(f.value)
	}
	return v, ldreason.NewEvaluationDetail(v, 0, f.reason), nil
}

func (f *shadowLD) TrackMetric(event string, _ ldcontext.Context, m float64, data ldvalue.Value) error {
	var d map[string]any
	_ = json.Unmarshal([]byte(data.JSONString()), &d)
	f.mu.Lock()
	defer f.mu.Unlock()
	f.tracks = append(f.tracks, trackedEvent{event, m, d})
	return nil
}
func (f *shadowLD) Flush()       {}
func (f *shadowLD) Close() error { return nil }

// events returns the shadow's events ($ld:ai-shadow:*) or the served call's
// ($ld:ai:*, usage events aside).
func (f *shadowLD) events(shadow bool) []trackedEvent {
	f.mu.Lock()
	defer f.mu.Unlock()
	prefix := "$ld:ai:"
	if shadow {
		prefix = "$ld:ai-shadow:"
	}
	var out []trackedEvent
	for _, t := range f.tracks {
		if strings.HasPrefix(t.event, prefix) && !strings.HasPrefix(t.event, "$ld:ai:sdk:") {
			out = append(out, t)
		}
	}
	return out
}

func (f *shadowLD) usage() []string {
	f.mu.Lock()
	defer f.mu.Unlock()
	var out []string
	for _, t := range f.tracks {
		if t.event == "$ld:ai:sdk:usage" {
			out = append(out, t.data["helper"].(string))
		}
	}
	return out
}

var shadowUser = ldcontext.New("user-123")

func future() float64 { return float64(time.Now().Add(time.Hour).UnixMilli()) }

func entry(id string) map[string]any {
	return map[string]any{"id": id, "variationKey": "claude-candidate", "samplingRate": 1.0,
		"endsAt": future(), "ownerKind": "member", "ownerId": "m-1"}
}

func candidate() map[string]any {
	return map[string]any{
		"_ldMeta":            map[string]any{"enabled": true, "variationKey": "claude-candidate", "version": 7, "mode": "completion"},
		"model":              map[string]any{"name": "claude"},
		"provider":           map[string]any{"name": "Anthropic"},
		"instructions":       "candidate",
		"tools":              map[string]any{"search": map[string]any{"name": "search", "type": "function", "parameters": map[string]any{}}},
		"judgeConfiguration": map[string]any{"judges": []any{map[string]any{"key": "judge", "samplingRate": 0.0}}},
	}
}

func served(shadows map[string]any) map[string]any {
	return map[string]any{
		"_ldMeta":      map[string]any{"enabled": true, "variationKey": "gpt-main", "version": 4, "mode": "completion"},
		"model":        map[string]any{"name": "gpt-5"},
		"provider":     map[string]any{"name": "OpenAI"},
		"instructions": "be helpful",
		"shadowConfiguration": map[string]any{
			"shadows":    shadows,
			"variations": map[string]any{"claude-candidate": candidate()},
		},
	}
}

func fallthroughPayload() map[string]any {
	return served(map[string]any{"fallthrough": []any{entry("shadow-1")}})
}

// stub is a recording handler.
type stub struct {
	mu      sync.Mutex
	calls   []aiserver.HandlerRequest
	streams int
	out     string
	err     error
	delay   time.Duration
	panics  bool
	span    bool
	// before, when set, runs at the start of each Invoke call.
	before func()
}

func (s *stub) handler(provider string) *aiserver.ProviderHandler {
	return &aiserver.ProviderHandler{
		ProvidesFor: aiserver.ProvidesFor{Provider: provider, Mode: aiserver.ModeMessages},
		Invoke: func(ctx context.Context, req aiserver.HandlerRequest) (aiserver.HandlerResult, error) {
			s.mu.Lock()
			s.calls = append(s.calls, req)
			s.mu.Unlock()
			if s.before != nil {
				s.before()
			}
			if s.span {
				run := handlerkit.StartHandlerRun(ctx, kitbase.HandlerSpanOptions{Tracer: kitbase.TracerPrefix + "/test", Name: "test.run", System: "test"}, req, handlerkit.ComposePrompt(req, aiserver.ModeMessages))
				defer run.Finish("", s.out)
			}
			if s.panics {
				panic("shadow exploded")
			}
			if s.delay > 0 {
				select {
				case <-time.After(s.delay):
				case <-ctx.Done():
					time.Sleep(10 * time.Millisecond)
				}
			}
			return aiserver.HandlerResult{Output: s.out, Usage: map[string]any{"input": 3, "output": 4}}, s.err
		},
		Stream: func(context.Context, aiserver.HandlerRequest) iter.Seq2[aiserver.HandlerStreamEvent, error] {
			s.mu.Lock()
			s.streams++
			s.mu.Unlock()
			return func(yield func(aiserver.HandlerStreamEvent, error) bool) {
				if s.err != nil {
					yield(aiserver.HandlerStreamEvent{}, s.err)
					return
				}
				if yield(aiserver.HandlerStreamEvent{Type: aiserver.EventChunk, Text: s.out}, nil) {
					yield(aiserver.HandlerStreamEvent{Type: aiserver.EventDone, Usage: map[string]any{"input": 3, "output": 4}}, nil)
				}
			}
		},
	}
}

func (s *stub) count() int {
	s.mu.Lock()
	defer s.mu.Unlock()
	return len(s.calls)
}

func (s *stub) last() aiserver.HandlerRequest {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.calls[len(s.calls)-1]
}

func install(t *testing.T, value any, reason ldreason.EvaluationReason) *shadowLD {
	t.Helper()
	f := &shadowLD{value: value, reason: reason}
	installClient(t, f)
	return f
}

func installClient(t *testing.T, c aiserver.LDClient) {
	t.Helper()
	ctx := context.Background()
	if _, err := aiserver.InitWithClient(ctx, c, aiserver.InitOptions{}); err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		bridge.WaitShadows()
		_ = aiserver.Shutdown(ctx)
	})
}

type pair struct{ a, b *stub }

func newPair() pair { return pair{&stub{out: "served"}, &stub{out: "shadow"}} }

func (p pair) handlers() []*aiserver.ProviderHandler {
	return []*aiserver.ProviderHandler{p.a.handler("OpenAI"), p.b.handler("Anthropic")}
}

func mustShadow(t *testing.T, handlers []*aiserver.ProviderHandler, opts ShadowOptions) *ShadowAIConfig {
	t.Helper()
	s, err := ShadowConfig(aiserver.ConfigArgs{Key: "cfg", Handlers: handlers}, opts)
	if err != nil {
		t.Fatal(err)
	}
	return s
}

func invokeAndWait(t *testing.T, s *ShadowAIConfig, opts ...aiserver.CallOption) aiserver.ProviderResponse {
	t.Helper()
	resp, err := s.Invoke(context.Background(), "hello", shadowUser, opts...)
	if err != nil {
		t.Fatal(err)
	}
	bridge.WaitShadows()
	return resp
}

func withoutRunID(events []trackedEvent) []trackedEvent {
	out := make([]trackedEvent, len(events))
	for i, e := range events {
		d := map[string]any{}
		for k, v := range e.data {
			if k != "runId" {
				d[k] = v
			}
		}
		m := e.metric
		if e.event == "$ld:ai:duration:total" || e.event == "$ld:ai-shadow:duration:total" {
			m = 0
		}
		out[i] = trackedEvent{e.event, m, d}
	}
	return out
}

func TestShadowOptionsAreConfigArgsPlusTwo(t *testing.T) {
	var names []string
	for f := range reflect.TypeFor[ShadowOptions]().Fields() {
		names = append(names, f.Name)
	}
	if !slices.Equal(names, []string{"Timeout", "OnTask"}) {
		t.Fatalf("ShadowOptions fields: %v", names)
	}
	if reflect.TypeOf(ShadowConfig).In(0) != reflect.TypeFor[aiserver.ConfigArgs]() {
		t.Fatal("ShadowConfig must take Config's own arguments")
	}
}

// The deprecated wrapper and core Config emit identical events, the
// shadow's included, for the same payload.
func TestWrapperMatchesCoreConfig(t *testing.T) {
	f := install(t, fallthroughPayload(), ldreason.NewEvalReasonFallthrough())
	p := newPair()
	plain, err := aiserver.Config(aiserver.ConfigArgs{Key: "cfg", Handlers: p.handlers()}).Invoke(context.Background(), "hello", shadowUser)
	if err != nil {
		t.Fatal(err)
	}
	bridge.WaitShadows()
	plainEvents, plainShadow := f.events(false), f.events(true)
	shadowed := invokeAndWait(t, mustShadow(t, p.handlers(), ShadowOptions{}))
	shadowedEvents, shadowedShadow := f.events(false)[len(plainEvents):], f.events(true)[len(plainShadow):]
	if len(plainShadow) == 0 || !reflect.DeepEqual(withoutRunID(plainShadow), withoutRunID(shadowedShadow)) {
		t.Fatalf("shadow events differ:\n%v\n%v", plainShadow, shadowedShadow)
	}
	if plain.Response != shadowed.Response || plain.Usage != shadowed.Usage {
		t.Fatalf("plain %+v, shadowed %+v", plain, shadowed)
	}
	plain.TrackData.RunID, shadowed.TrackData.RunID = "", ""
	if plain.TrackData != shadowed.TrackData {
		t.Fatalf("track data: %+v vs %+v", plain.TrackData, shadowed.TrackData)
	}
	if !reflect.DeepEqual(withoutRunID(plainEvents), withoutRunID(shadowedEvents)) {
		t.Fatalf("events differ:\n%v\n%v", plainEvents, shadowedEvents)
	}
	if p.b.count() != 2 {
		t.Fatalf("shadow ran %d times", p.b.count())
	}
}

func TestStreamMatchesPlainConfigStream(t *testing.T) {
	f := install(t, fallthroughPayload(), ldreason.NewEvalReasonFallthrough())
	p := newPair()
	collect := func(seq iter.Seq2[aiserver.StreamEvent, error]) []aiserver.StreamEvent {
		var out []aiserver.StreamEvent
		for ev, err := range seq {
			if err != nil {
				t.Fatal(err)
			}
			out = append(out, ev)
		}
		return out
	}
	plain := collect(aiserver.Config(aiserver.ConfigArgs{Key: "cfg", Handlers: p.handlers()}).Stream(context.Background(), "hello", shadowUser))
	plainEvents := f.events(false)
	shadowed := collect(mustShadow(t, p.handlers(), ShadowOptions{}).Stream(context.Background(), "hello", shadowUser))
	bridge.WaitShadows()
	if !reflect.DeepEqual(plain, shadowed) {
		t.Fatalf("stream differs: %v vs %v", plain, shadowed)
	}
	if !reflect.DeepEqual(withoutRunID(plainEvents), withoutRunID(f.events(false)[len(plainEvents):])) {
		t.Fatal("served stream events differ from Config's")
	}
}

func TestStreamDeferredHandsOverTheTask(t *testing.T) {
	install(t, fallthroughPayload(), ldreason.NewEvalReasonFallthrough())
	p := newPair()
	var tasks []ShadowTask
	s := mustShadow(t, p.handlers(), ShadowOptions{OnTask: func(task ShadowTask) { tasks = append(tasks, task) }})
	for _, err := range s.Stream(context.Background(), "hello", shadowUser) {
		if err != nil {
			t.Fatal(err)
		}
	}
	if len(tasks) != 1 || p.b.count() != 0 {
		t.Fatalf("tasks %d, shadow calls %d", len(tasks), p.b.count())
	}
}

func TestTimeoutMustBePositive(t *testing.T) {
	if _, err := ShadowConfig(aiserver.ConfigArgs{Key: "cfg"}, ShadowOptions{Timeout: -time.Second}); err == nil {
		t.Fatal("a negative timeout must fail")
	}
	if _, err := ShadowConfig(aiserver.ConfigArgs{Key: "cfg"}, ShadowOptions{}); err != nil {
		t.Fatal(err)
	}
}

func TestOnTaskReceivesEachSampledShadowAndNothingRuns(t *testing.T) {
	value := served(map[string]any{"fallthrough": []any{entry("s-1"), entry("s-2")}})
	f := install(t, value, ldreason.NewEvalReasonFallthrough())
	p := newPair()
	var ids []string
	invokeAndWait(t, mustShadow(t, p.handlers(), ShadowOptions{OnTask: func(task ShadowTask) { ids = append(ids, task.ShadowRequestID) }}))
	if !slices.Equal(ids, []string{"s-1", "s-2"}) || p.b.count() != 0 || len(f.events(true)) != 0 {
		t.Fatalf("ids %v, shadow calls %d", ids, p.b.count())
	}
}

func TestOnTaskPanicIsLoggedAndSwallowed(t *testing.T) {
	install(t, fallthroughPayload(), ldreason.NewEvalReasonFallthrough())
	var logs bytes.Buffer
	aiserver.SetLogger(slog.New(slog.NewTextHandler(&logs, nil)))
	t.Cleanup(func() { aiserver.SetLogger(nil) })
	resp := invokeAndWait(t, mustShadow(t, newPair().handlers(), ShadowOptions{OnTask: func(ShadowTask) { panic("queue full") }}))
	if resp.Response != "served" || !strings.Contains(logs.String(), "OnTask callback failed") {
		t.Fatalf("response %v, logs %q", resp.Response, logs.String())
	}
}

func TestNegativeTimeoutErrorSaysNotNegative(t *testing.T) {
	_, err := ShadowConfig(aiserver.ConfigArgs{Key: "cfg"}, ShadowOptions{Timeout: -time.Second})
	if err == nil || err.Error() != "ShadowOptions.Timeout must not be negative" {
		t.Fatalf("error %v", err)
	}
}

func TestFailedOrAbandonedServedCallHandsOverNoTask(t *testing.T) {
	install(t, fallthroughPayload(), ldreason.NewEvalReasonFallthrough())
	p := newPair()
	var tasks []ShadowTask
	s := mustShadow(t, p.handlers(), ShadowOptions{OnTask: func(task ShadowTask) { tasks = append(tasks, task) }})
	for range s.Stream(context.Background(), "hello", shadowUser) {
		break
	}
	p.a.err = errors.New("served failed")
	if _, err := s.Invoke(context.Background(), "hello", shadowUser); err == nil {
		t.Fatal("the served call should fail")
	}
	bridge.WaitShadows()
	if len(tasks) != 0 || p.b.count() != 0 {
		t.Fatalf("tasks %d, shadow calls %d", len(tasks), p.b.count())
	}
}

// The wrapper's RunShadow has no error result, so a task that cannot be run
// at all reports why on ShadowResult.Error, and a runnable one runs.
func TestRunShadowReturnsEveryFailureOnTheResult(t *testing.T) {
	install(t, fallthroughPayload(), ldreason.NewEvalReasonFallthrough())
	p := newPair()
	if res := RunShadow(context.Background(), ShadowTask{}, p.handlers()); res.Error == "" || p.b.count() != 0 {
		t.Fatalf("zero task: result %+v, shadow calls %d", res, p.b.count())
	}
	var tasks []ShadowTask
	invokeAndWait(t, mustShadow(t, p.handlers(), ShadowOptions{OnTask: func(task ShadowTask) { tasks = append(tasks, task) }}))
	if res := RunShadow(context.Background(), tasks[0], p.handlers()); res.Error != "" || p.b.count() != 1 {
		t.Fatalf("task: result %+v, shadow calls %d", res, p.b.count())
	}
}

// §3.21a "Shadow runs, judges and evaluations get no skill tools": a shadow
// variation that attaches a skill with tools reaches its handler with none,
// and its skills are never read.
func TestShadowGetsNoSkillTools(t *testing.T) {
	payload := fallthroughPayload()
	variation := payload["shadowConfiguration"].(map[string]any)["variations"].(map[string]any)["claude-candidate"].(map[string]any)
	variation["skills"] = []any{map[string]any{"key": "weather", "version": 1}}
	read := 0
	prev := bridge.SkillTools
	bridge.SkillTools = func(string, int) ([]aiserver.Tool, bool) {
		read++
		return []aiserver.Tool{{Name: "get-weather", Type: "function", Parameters: map[string]any{}}}, true
	}
	t.Cleanup(func() { bridge.SkillTools = prev })
	install(t, payload, ldreason.NewEvalReasonFallthrough())
	p := newPair()
	invokeAndWait(t, mustShadow(t, p.handlers(), ShadowOptions{}))
	if b := p.b.last(); p.b.count() != 1 || len(b.Config.Tools) != 0 || len(b.ToolHandlers) != 0 {
		t.Fatalf("shadow calls %d, tools %v", p.b.count(), b.Config.Tools)
	}
	if read != 0 {
		t.Fatalf("the shadow's skills were read %d times", read)
	}
}
