package aiserver

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"iter"
	"slices"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/launchdarkly/go-sdk-common/v3/ldcontext"
	"github.com/launchdarkly/go-sdk-common/v3/ldreason"
	"github.com/launchdarkly/go-sdk-common/v3/ldvalue"
)

// detailLD is fakeLD with JSONVariationDetail, which shadows need.
type detailLD struct {
	*fakeLD
	reason ldreason.EvaluationReason
}

func (d *detailLD) JSONVariationDetail(key string, c ldcontext.Context, def ldvalue.Value) (ldvalue.Value, ldreason.EvaluationDetail, error) {
	v, err := d.JSONVariation(key, c, def)
	return v, ldreason.NewEvaluationDetail(v, 0, d.reason), err
}

func (d *detailLD) shadowEvents() []trackCall {
	d.mu.Lock()
	defer d.mu.Unlock()
	var out []trackCall
	for _, t := range d.tracks {
		if strings.HasPrefix(t.Event, "$ld:ai-shadow:") {
			out = append(out, t)
		}
	}
	return out
}

func (d *detailLD) usage() []string {
	var out []string
	for _, t := range d.events("$ld:ai:sdk:usage") {
		out = append(out, t.Data["helper"].(string))
	}
	return out
}

func shadowCandidate() map[string]any {
	return map[string]any{
		"_ldMeta":      map[string]any{"enabled": true, "variationKey": "candidate", "version": 7, "mode": "completion"},
		"model":        map[string]any{"name": "claude"},
		"provider":     map[string]any{"name": "Anthropic"},
		"instructions": "candidate",
		"tools":        map[string]any{"search": map[string]any{"name": "search", "type": "function", "parameters": map[string]any{}}},
	}
}

func shadowedPayload(shadows map[string]any) map[string]any {
	cfg := enabledConfig("OpenAI", "completion", nil)
	cfg["shadowConfiguration"] = map[string]any{
		"shadows":    shadows,
		"variations": map[string]any{"candidate": shadowCandidate()},
	}
	return cfg
}

func shadowEntryValue(id string) map[string]any {
	return map[string]any{"id": id, "variationKey": "candidate", "samplingRate": 1.0,
		"endsAt": float64(time.Now().Add(time.Hour).UnixMilli()), "ownerKind": "member", "ownerId": "m-1"}
}

func fallthroughShadow() map[string]any {
	return shadowedPayload(map[string]any{"fallthrough": []any{shadowEntryValue("shadow-1")}})
}

func withDetailFake(t *testing.T, payload map[string]any) *detailLD {
	t.Helper()
	d := &detailLD{fakeLD: &fakeLD{variations: map[string]any{"cfg": payload}}, reason: ldreason.NewEvalReasonFallthrough()}
	setClientForTest(d)
	t.Cleanup(func() {
		backgroundRunning.Wait()
		_ = Shutdown(context.Background())
	})
	return d
}

// shadowStub records the requests its handler gets.
type shadowStub struct {
	mu    sync.Mutex
	calls []HandlerRequest
	out   string
	err   error
	block bool
}

func (s *shadowStub) handler(provider string) *ProviderHandler {
	invoke := func(ctx context.Context, req HandlerRequest) (HandlerResult, error) {
		s.mu.Lock()
		s.calls = append(s.calls, req)
		s.mu.Unlock()
		if s.block {
			<-ctx.Done()
			return HandlerResult{}, ctx.Err()
		}
		return HandlerResult{Output: s.out, Usage: map[string]any{"input": 3, "output": 4}}, s.err
	}
	stream := func(ctx context.Context, req HandlerRequest) iter.Seq2[HandlerStreamEvent, error] {
		return func(yield func(HandlerStreamEvent, error) bool) {
			if yield(HandlerStreamEvent{Type: EventChunk, Text: s.out}, nil) {
				yield(HandlerStreamEvent{Type: EventDone, Usage: map[string]any{"input": 3, "output": 4}}, nil)
			}
		}
	}
	return createHandler(ProvidesFor{provider, ModeMessages}, invoke, stream, CaptureDefault)
}

func (s *shadowStub) count() int {
	s.mu.Lock()
	defer s.mu.Unlock()
	return len(s.calls)
}

type shadowPair struct{ a, b *shadowStub }

func newShadowPair() shadowPair {
	return shadowPair{&shadowStub{out: "served"}, &shadowStub{out: "shadow"}}
}

func (p shadowPair) handlers() []*ProviderHandler {
	return []*ProviderHandler{p.a.handler("OpenAI"), p.b.handler("Anthropic")}
}

func TestConfigRunsShadowsInTheBackground(t *testing.T) {
	d := withDetailFake(t, fallthroughShadow())
	p := newShadowPair()
	resp, err := Config(ConfigArgs{Key: "cfg", Handlers: p.handlers()}).Invoke(context.Background(), "hello", userCtx)
	if err != nil {
		t.Fatal(err)
	}
	backgroundRunning.Wait()
	if resp.Response != "served" || resp.ShadowTasks != nil {
		t.Fatalf("response %v, tasks %v", resp.Response, resp.ShadowTasks)
	}
	if p.a.count() != 1 || p.b.count() != 1 {
		t.Fatalf("served %d, shadow %d", p.a.count(), p.b.count())
	}
	if _, ok := p.a.calls[0].Config.Raw["shadowConfiguration"]; ok {
		t.Fatal("the served handler saw shadowConfiguration")
	}
	b := p.b.calls[0]
	if b.UserInput != "hello" || len(b.ToolHandlers) != 0 || b.Config.Raw["tools"] != nil {
		t.Fatalf("shadow request %+v", b)
	}
	ev := d.shadowEvents()
	if len(ev) == 0 {
		t.Fatal("no $ld:ai-shadow: events")
	}
	for _, e := range ev {
		if e.Data["isShadow"] != true || e.Data["runId"] != resp.TrackData.RunID || e.Data["variationKey"] != "candidate" ||
			e.Data["primaryVariationKey"] != "v1" || e.Data["shadowRequestId"] != "shadow-1" {
			t.Fatalf("shadow event %s data %v", e.Event, e.Data)
		}
	}
	if got := d.usage(); !slices.Equal(got, []string{"client.config.invoke"}) {
		t.Fatalf("usage %v", got)
	}
}

func TestConfigStreamRunsShadowsAtDone(t *testing.T) {
	d := withDetailFake(t, fallthroughShadow())
	p := newShadowPair()
	var done StreamEvent
	for ev, err := range Config(ConfigArgs{Key: "cfg", Handlers: p.handlers()}).Stream(context.Background(), "hello", userCtx) {
		if err != nil {
			t.Fatal(err)
		}
		done = ev
	}
	backgroundRunning.Wait()
	if done.Type != EventDone || done.ShadowTasks != nil || p.b.count() != 1 || len(d.shadowEvents()) == 0 {
		t.Fatalf("done %+v, shadow calls %d", done, p.b.count())
	}
}

func TestSkipShadowsReturnsTasksAndRunsNothing(t *testing.T) {
	d := withDetailFake(t, fallthroughShadow())
	p := newShadowPair()
	ctx := WithConversationID(context.Background(), "conv-1")
	resp, err := Config(ConfigArgs{Key: "cfg", Handlers: p.handlers(), SkipShadows: true, ShadowTimeout: 5 * time.Second}).
		Invoke(ctx, "hello", userCtx, WithVariables(map[string]any{"n": 1}))
	if err != nil {
		t.Fatal(err)
	}
	backgroundRunning.Wait()
	if len(resp.ShadowTasks) != 1 || p.b.count() != 0 || len(d.shadowEvents()) != 0 {
		t.Fatalf("tasks %d, shadow calls %d", len(resp.ShadowTasks), p.b.count())
	}
	task := resp.ShadowTasks[0]
	if task.ConfigKey != "cfg" || task.ShadowRequestID != "shadow-1" || task.Timeout != 5*time.Second ||
		task.ConversationID != "conv-1" || task.TrackData["runId"] != resp.TrackData.RunID {
		t.Fatalf("task %+v", task)
	}

	// The task survives encoding/json and runs with RunShadow.
	b, err := json.Marshal(resp)
	if err != nil {
		t.Fatal(err)
	}
	var decoded ProviderResponse
	if err := json.Unmarshal(b, &decoded); err != nil {
		t.Fatal(err)
	}
	res, err := RunShadow(context.Background(), decoded.ShadowTasks[0], p.handlers())
	if err != nil || res == nil || res.Error != "" {
		t.Fatalf("result %+v, err %v", res, err)
	}
	if p.b.count() != 1 || p.b.calls[0].Variables["n"] != 1.0 || conversationID(context.Background()) != "" {
		t.Fatalf("shadow calls %d", p.b.count())
	}
	if res.TrackData["isShadow"] != true || res.TrackData["variationKey"] != "candidate" || res.Usage.Total == 0 {
		t.Fatalf("result %+v", res)
	}
	if len(d.shadowEvents()) == 0 {
		t.Fatal("RunShadow tracked nothing")
	}
	if got := d.usage(); !slices.Equal(got, []string{"client.config.invoke", "client.runShadow"}) {
		t.Fatalf("usage %v", got)
	}
}

func TestSkipShadowsWithoutShadowsReturnsAnEmptyList(t *testing.T) {
	withDetailFake(t, enabledConfig("OpenAI", "completion", nil))
	p := newShadowPair()
	resp, err := Config(ConfigArgs{Key: "cfg", Handlers: p.handlers(), SkipShadows: true}).Invoke(context.Background(), "hello", userCtx)
	if err != nil || resp.ShadowTasks == nil || len(resp.ShadowTasks) != 0 {
		t.Fatalf("tasks %v, err %v", resp.ShadowTasks, err)
	}
	plain, err := Config(ConfigArgs{Key: "cfg", Handlers: p.handlers()}).Invoke(context.Background(), "hello", userCtx)
	if err != nil || plain.ShadowTasks != nil {
		t.Fatalf("tasks without SkipShadows %v, err %v", plain.ShadowTasks, err)
	}
}

func TestSkipShadowsStreamPutsTasksOnDone(t *testing.T) {
	withDetailFake(t, fallthroughShadow())
	p := newShadowPair()
	var done StreamEvent
	for ev, err := range Config(ConfigArgs{Key: "cfg", Handlers: p.handlers(), SkipShadows: true}).Stream(context.Background(), "hello", userCtx) {
		if err != nil {
			t.Fatal(err)
		}
		if ev.Type == EventChunk && ev.ShadowTasks != nil {
			t.Fatal("a chunk carries shadow tasks")
		}
		done = ev
	}
	backgroundRunning.Wait()
	if len(done.ShadowTasks) != 1 || done.ShadowTasks[0].Timeout != defaultShadowTimeout || p.b.count() != 0 {
		t.Fatalf("done %+v, shadow calls %d", done, p.b.count())
	}
}

func TestNegativeShadowTimeoutIsAnError(t *testing.T) {
	withDetailFake(t, fallthroughShadow())
	p := newShadowPair()
	cfg := Config(ConfigArgs{Key: "cfg", Handlers: p.handlers(), ShadowTimeout: -time.Second})
	if _, err := cfg.Invoke(context.Background(), "hello", userCtx); err == nil {
		t.Fatal("Invoke: a negative ShadowTimeout must fail")
	}
	var streamErr error
	for _, err := range cfg.Stream(context.Background(), "hello", userCtx) {
		streamErr = err
	}
	if streamErr == nil || p.a.count() != 0 {
		t.Fatalf("Stream err %v, served calls %d", streamErr, p.a.count())
	}
}

func TestNoShadowRunsWhenTheServedCallFails(t *testing.T) {
	withDetailFake(t, fallthroughShadow())
	p := newShadowPair()
	p.a.err = errors.New("served failed")
	resp, err := Config(ConfigArgs{Key: "cfg", Handlers: p.handlers(), SkipShadows: true}).Invoke(context.Background(), "hello", userCtx)
	if err == nil || resp.ShadowTasks != nil {
		t.Fatalf("err %v, tasks %v", err, resp.ShadowTasks)
	}
	if _, err := Config(ConfigArgs{Key: "cfg", Handlers: p.handlers()}).Invoke(context.Background(), "hello", userCtx); err == nil {
		t.Fatal("the served failure must be returned")
	}
	backgroundRunning.Wait()
	if p.b.count() != 0 {
		t.Fatalf("shadow ran %d times", p.b.count())
	}
}

func TestAFailingShadowNeverAffectsTheServedCall(t *testing.T) {
	d := withDetailFake(t, fallthroughShadow())
	p := newShadowPair()
	p.b.err = errors.New("shadow failed")
	resp, err := Config(ConfigArgs{Key: "cfg", Handlers: p.handlers()}).Invoke(context.Background(), "hello", userCtx)
	backgroundRunning.Wait()
	if err != nil || resp.Response != "served" || len(d.events("$ld:ai-shadow:generation:error")) != 1 ||
		len(d.events("$ld:ai:generation:error")) != 0 {
		t.Fatalf("resp %+v, err %v", resp, err)
	}
}

func TestShadowWithoutAHandlerIsSkipped(t *testing.T) {
	d := withDetailFake(t, fallthroughShadow())
	p := newShadowPair()
	resp, err := Config(ConfigArgs{Key: "cfg", Handlers: []*ProviderHandler{p.a.handler("OpenAI")}, SkipShadows: true}).
		Invoke(context.Background(), "hello", userCtx)
	if err != nil || len(resp.ShadowTasks) != 0 || len(d.shadowEvents()) != 0 {
		t.Fatalf("tasks %v, err %v", resp.ShadowTasks, err)
	}
}

func TestClientWithoutDetailRunsNoShadows(t *testing.T) {
	f := withFake(t, map[string]any{"cfg": fallthroughShadow()})
	p := newShadowPair()
	seen := HandlerRequest{}
	a := stubHandler("OpenAI", ModeMessages, "served", nil, &seen)
	resp, err := Config(ConfigArgs{Key: "cfg", Handlers: []*ProviderHandler{a, p.b.handler("Anthropic")}, SkipShadows: true}).
		Invoke(context.Background(), "hello", userCtx)
	if err != nil || len(resp.ShadowTasks) != 0 || f.calls["cfg"] != 1 {
		t.Fatalf("tasks %v, err %v", resp.ShadowTasks, err)
	}
	if _, ok := seen.Config.Raw["shadowConfiguration"]; ok {
		t.Fatal("the served handler saw shadowConfiguration")
	}
}

func TestRunShadowReportsFailuresOnTheResult(t *testing.T) {
	withDetailFake(t, fallthroughShadow())
	p := newShadowPair()
	resp, err := Config(ConfigArgs{Key: "cfg", Handlers: p.handlers(), SkipShadows: true}).Invoke(context.Background(), "hello", userCtx)
	if err != nil {
		t.Fatal(err)
	}
	task := resp.ShadowTasks[0]
	p.b.err = errors.New("")
	res, err := RunShadow(context.Background(), task, p.handlers())
	if err != nil || res.Error == "" || res.TrackData["shadowRequestId"] != "shadow-1" {
		t.Fatalf("handler failure: result %+v, err %v", res, err)
	}
	res, err = RunShadow(context.Background(), task, []*ProviderHandler{p.a.handler("OpenAI")})
	if err != nil || !strings.Contains(res.Error, "no handler") || res.TrackData["configKey"] != "cfg" {
		t.Fatalf("no handler: result %+v, err %v", res, err)
	}
	p.b.err, p.b.block = nil, true
	task.Timeout = 20 * time.Millisecond
	res, err = RunShadow(context.Background(), task, p.handlers())
	if err != nil || res.Error != "timeout" {
		t.Fatalf("timeout: result %+v, err %v", res, err)
	}
}

func TestRunShadowRejectsAZeroTask(t *testing.T) {
	d := withDetailFake(t, fallthroughShadow())
	p := newShadowPair()
	res, err := RunShadow(context.Background(), ShadowTask{}, p.handlers())
	if err == nil || res == nil || res.Error != err.Error() || p.b.count() != 0 || len(d.shadowEvents()) != 0 {
		t.Fatalf("result %+v, err %v", res, err)
	}
}

func TestShutdownCancelsBackgroundShadows(t *testing.T) {
	withDetailFake(t, fallthroughShadow())
	p := newShadowPair()
	p.b.block = true
	if _, err := Config(ConfigArgs{Key: "cfg", Handlers: p.handlers(), ShadowTimeout: time.Hour}).Invoke(context.Background(), "hello", userCtx); err != nil {
		t.Fatal(err)
	}
	deadline := time.Now().Add(5 * time.Second)
	for p.b.count() == 0 && time.Now().Before(deadline) {
		time.Sleep(time.Millisecond)
	}
	_ = Shutdown(context.Background())
	stopped := make(chan struct{})
	go func() { backgroundRunning.Wait(); close(stopped) }()
	select {
	case <-stopped:
	case <-time.After(5 * time.Second):
		t.Fatal("Shutdown did not cancel the running shadow")
	}
}

func TestSamplingIsSticky(t *testing.T) {
	for i := range 100 {
		c := ldcontext.New(fmt.Sprint("u", i))
		first := inShadowSample("s1", c, 0.5)
		for range 5 {
			if inShadowSample("s1", c, 0.5) != first {
				t.Fatal("sampling is not sticky")
			}
		}
	}
}

func TestSamplingHonorsTheRate(t *testing.T) {
	in := 0
	for i := range 10000 {
		if inShadowSample("shadow-1", ldcontext.New(fmt.Sprint("user-", i)), 0.2) {
			in++
		}
	}
	if in < 1800 || in > 2200 {
		t.Fatalf("%d of 10000 sampled at 0.2", in)
	}
}

func TestSamplingEdges(t *testing.T) {
	for i := range 200 {
		c := ldcontext.New(fmt.Sprint("u", i))
		if !inShadowSample("s", c, 1) || inShadowSample("s", c, 0) {
			t.Fatal("rate 1 must run every context and rate 0 none")
		}
	}
}

func TestSamplingBucketMatchesTheOtherSDKs(t *testing.T) {
	user := ldcontext.New("u1")
	if !inShadowSample("s1", user, 0.7312) || inShadowSample("s1", user, 0.7311) {
		t.Fatal("s1/u1 bucket must be 0.7311362")
	}
	org := ldcontext.NewWithKind("org", "acme")
	if !inShadowSample("shadow-1", org, 0.399) || inShadowSample("shadow-1", org, 0.3989) {
		t.Fatal("shadow-1/org:acme bucket must be 0.3989622")
	}
}

func TestContextWithoutKeyIsNotSampled(t *testing.T) {
	if inShadowSample("s1", ldcontext.Context{}, 1) || inShadowSample("s1", ldcontext.New(""), 1) {
		t.Fatal("a context with no usable key must not be sampled")
	}
}

func TestSamplingRateOfOneOrMoreAlwaysRuns(t *testing.T) {
	for _, rate := range []float64{1, 1.5} {
		for i := 0; i < 1000; i++ {
			if !inShadowSample("shadow-1", ldcontext.New(fmt.Sprintf("u%d", i)), rate) {
				t.Fatalf("rate %v skipped u%d", rate, i)
			}
		}
	}
}

func TestTimeoutIsReportedWhenTheHandlerStopsAtTheDeadline(t *testing.T) {
	stopsAtDeadline := &ProviderHandler{Invoke: func(ctx context.Context, _ HandlerRequest) (HandlerResult, error) {
		<-ctx.Done()
		return HandlerResult{}, ctx.Err()
	}}
	h := withDeadline(stopsAtDeadline, time.Microsecond)
	for i := 0; i < 2000; i++ {
		if _, err := h.Invoke(context.Background(), HandlerRequest{}); !errors.Is(err, errShadowTimeout) {
			t.Fatalf("run %d: got %v, want the shadow timeout", i, err)
		}
	}
}

func TestShadowConfigurationIsStrippedEvenWhenNull(t *testing.T) {
	payload := enabledConfig("OpenAI", "completion", nil)
	payload["shadowConfiguration"] = nil
	for _, detail := range []bool{true, false} {
		t.Run(fmt.Sprintf("JSONVariationDetail %v", detail), func(t *testing.T) {
			if detail {
				withDetailFake(t, payload)
			} else {
				withFake(t, map[string]any{"cfg": payload})
			}
			seen := HandlerRequest{}
			a := stubHandler("OpenAI", ModeMessages, "served", nil, &seen)
			resp, err := Config(ConfigArgs{Key: "cfg", Handlers: []*ProviderHandler{a}, SkipShadows: true}).
				Invoke(context.Background(), "hello", userCtx)
			if err != nil || resp.Response != "served" || len(resp.ShadowTasks) != 0 {
				t.Fatalf("resp %+v, err %v", resp, err)
			}
			if _, ok := seen.Config.Raw["shadowConfiguration"]; ok {
				t.Fatal("the served handler saw a null shadowConfiguration")
			}
		})
	}
}
