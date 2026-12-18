package aiserver_test

import (
	"context"
	"fmt"
	"strings"
	"testing"
	"time"

	"github.com/launchdarkly/go-sdk-common/v3/ldreason"

	"go.opentelemetry.io/otel/codes"

	"github.com/launchdarkly/go-ai-sdk/aiserver"
	"github.com/launchdarkly/go-ai-sdk/internal/bridge"
	"github.com/launchdarkly/go-ai-sdk/internal/handlerkit"
	"github.com/launchdarkly/go-ai-sdk/internal/kitbase"
)

// A shadow follows the Config rules through the same path: one that times
// out after a model turn reported usage sends $ld:ai-shadow:tokens:* for
// the tokens spent, beside its error and duration, its result's error is
// still "timeout", and its root span ends ERROR labelled cancelled.
func TestShadowTimeoutSendsSpentTokens(t *testing.T) {
	f := installJudged(t, 0, false)
	rec := recordSpans(t) // after init, which installs its own tracer provider
	j := newJudged()
	spent := &aiserver.ProviderHandler{
		ProvidesFor: aiserver.ProvidesFor{Provider: "Anthropic", Mode: aiserver.ModeMessages},
		Invoke: func(ctx context.Context, req aiserver.HandlerRequest) (aiserver.HandlerResult, error) {
			r := handlerkit.StartHandlerRun(ctx, kitbase.HandlerSpanOptions{Tracer: kitbase.TracerPrefix + "/test", Name: "shadow.run", System: "test"}, req, handlerkit.ComposePrompt(req, aiserver.ModeMessages))
			r.EndChat(r.StartChat("m"), "m", kitbase.SpanUsage{Input: 3, Output: 2}, "tool_use")
			r.StartChat("m")
			<-ctx.Done()
			err := fmt.Errorf("provider call: %w", ctx.Err())
			r.Fail(err)
			return aiserver.HandlerResult{}, err
		},
	}
	handlers := []*aiserver.ProviderHandler{j.a.handler("OpenAI"), spent, j.judge.handler("JudgeCo")}
	tasks := invokeAndWait(t, deferredConfig(handlers, 30*time.Millisecond)).ShadowTasks
	if len(tasks) != 1 {
		t.Fatalf("tasks %d", len(tasks))
	}
	if res := runShadow(t, context.Background(), tasks[0], handlers); res.Error != "timeout" {
		t.Errorf("result error = %q, want timeout", res.Error)
	}

	for ev, want := range map[string]float64{
		"$ld:ai-shadow:tokens:total": 5, "$ld:ai-shadow:tokens:input": 3, "$ld:ai-shadow:tokens:output": 2,
		"$ld:ai-shadow:generation:error": 1,
	} {
		got := f.metrics(ev)
		if len(got) != 1 || got[0].metric != want {
			t.Errorf("%s = %v, want one event of %v", ev, got, want)
		}
	}
	if n := len(f.metrics("$ld:ai-shadow:generation:success")); n != 0 {
		t.Errorf("a timed-out shadow tracked success %d times", n)
	}
	var found bool
	for _, s := range rec.Ended() {
		if s.Name() != "shadow.run" {
			continue
		}
		found = true
		attrs := map[string]any{}
		for _, a := range s.Attributes() {
			attrs[string(a.Key)] = a.Value.AsInterface()
		}
		if s.Status().Code != codes.Error || attrs["error.type"] != "cancelled" || attrs["launchdarkly.run.cancelled"] != true {
			t.Errorf("shadow root = %v %v, want ERROR cancelled", s.Status().Code, attrs)
		}
		if attrs["gen_ai.usage.input_tokens"] != int64(3) {
			t.Errorf("shadow root input tokens = %v, want 3", attrs["gen_ai.usage.input_tokens"])
		}
	}
	if !found {
		t.Fatal("no shadow root span")
	}
}

// A shadow handler that reports a turn's usage only once it sees the
// timeout still has those tokens tracked: the timeout waits for it to
// return.
func TestShadowTimeoutWaitsForUsageReportedOnCancel(t *testing.T) {
	f := installJudged(t, 0, false)
	j := newJudged()
	late := &aiserver.ProviderHandler{
		ProvidesFor: aiserver.ProvidesFor{Provider: "Anthropic", Mode: aiserver.ModeMessages},
		Invoke: func(ctx context.Context, req aiserver.HandlerRequest) (aiserver.HandlerResult, error) {
			r := handlerkit.StartHandlerRun(ctx, kitbase.HandlerSpanOptions{Tracer: kitbase.TracerPrefix + "/test", Name: "shadow.run", System: "test"}, req, handlerkit.ComposePrompt(req, aiserver.ModeMessages))
			chat := r.StartChat("m")
			<-ctx.Done()
			time.Sleep(20 * time.Millisecond) // the provider's final usage arrives after the cancel
			r.EndChat(chat, "m", kitbase.SpanUsage{Input: 7, Output: 1}, "")
			err := fmt.Errorf("provider call: %w", ctx.Err())
			r.Fail(err)
			return aiserver.HandlerResult{}, err
		},
	}
	handlers := []*aiserver.ProviderHandler{j.a.handler("OpenAI"), late, j.judge.handler("JudgeCo")}
	invokeAndWait(t, config(handlers, 30*time.Millisecond))

	for ev, want := range map[string]float64{
		"$ld:ai-shadow:tokens:total": 8, "$ld:ai-shadow:tokens:input": 7, "$ld:ai-shadow:tokens:output": 1,
		"$ld:ai-shadow:generation:error": 1,
	} {
		got := f.metrics(ev)
		if len(got) != 1 || got[0].metric != want {
			t.Errorf("%s = %v, want one event of %v", ev, got, want)
		}
	}
}

// Shutdown cancels a running shadow and waits for it: the shadow records its
// cancelled failure and the tokens its handler spent on the client being
// shut down, so a client initialized right after Shutdown never receives
// that shadow's events.
func TestShutdownCancelledShadowRecordsItsFailureBeforeTheClientCloses(t *testing.T) {
	first := install(t, fallthroughPayload(), ldreason.NewEvalReasonFallthrough())
	p := newPair()
	started := make(chan struct{})
	slow := &aiserver.ProviderHandler{
		ProvidesFor: aiserver.ProvidesFor{Provider: "Anthropic", Mode: aiserver.ModeMessages},
		Invoke: func(ctx context.Context, _ aiserver.HandlerRequest) (aiserver.HandlerResult, error) {
			close(started)
			<-ctx.Done()
			time.Sleep(200 * time.Millisecond) // the handler is slow to stop
			return aiserver.HandlerResult{Usage: map[string]any{"input": 3, "output": 4}}, ctx.Err()
		},
	}
	handlers := []*aiserver.ProviderHandler{p.a.handler("OpenAI"), slow}
	if _, err := config(handlers, time.Hour).Invoke(context.Background(), "hello", shadowUser); err != nil {
		t.Fatal(err)
	}
	select {
	case <-started:
	case <-time.After(5 * time.Second):
		t.Fatal("the shadow never started")
	}
	ctx := context.Background()
	_ = aiserver.Shutdown(ctx)
	for ev, want := range map[string]float64{
		"$ld:ai-shadow:generation:error": 1, "$ld:ai-shadow:tokens:input": 3, "$ld:ai-shadow:tokens:output": 4,
	} {
		if got := first.metrics(ev); len(got) != 1 || got[0].metric != want {
			t.Errorf("%s = %v, want one event of %v before Shutdown returned", ev, got, want)
		}
	}
	next := &shadowLD{value: fallthroughPayload(), reason: ldreason.NewEvalReasonFallthrough()}
	if _, err := aiserver.InitWithClient(ctx, next, aiserver.InitOptions{}); err != nil {
		t.Fatal(err)
	}
	bridge.WaitShadows()
	time.Sleep(250 * time.Millisecond) // past the handler's own stop
	next.mu.Lock()
	defer next.mu.Unlock()
	for _, e := range next.tracks {
		if strings.HasPrefix(e.event, "$ld:ai-shadow:") {
			t.Errorf("the next client received %s from a shadow cancelled by Shutdown", e.event)
		}
	}
}

// A shadow that is still running when Shutdown lands, and finishes only after
// a new client is installed, tracks nothing on that client. RunShadow is not
// cancelled by Shutdown, so the handler holds the run open until the new
// client exists; no sleep or scheduling decides the order.
func TestShadowInFlightAcrossShutdownTracksNothingOnTheNewClient(t *testing.T) {
	install(t, fallthroughPayload(), ldreason.NewEvalReasonFallthrough())
	p := newPair()
	started, release := make(chan struct{}), make(chan struct{})
	slow := &aiserver.ProviderHandler{
		ProvidesFor: aiserver.ProvidesFor{Provider: "Anthropic", Mode: aiserver.ModeMessages},
		Invoke: func(context.Context, aiserver.HandlerRequest) (aiserver.HandlerResult, error) {
			close(started)
			<-release
			return aiserver.HandlerResult{Usage: map[string]any{"input": 3, "output": 4}}, nil
		},
	}
	handlers := []*aiserver.ProviderHandler{p.a.handler("OpenAI"), slow}
	tasks := invokeAndWait(t, deferredConfig(handlers, time.Hour)).ShadowTasks
	if len(tasks) != 1 {
		t.Fatalf("tasks %d", len(tasks))
	}
	done := make(chan struct{})
	go func() {
		defer close(done)
		_, _ = aiserver.RunShadow(context.Background(), tasks[0], handlers)
	}()
	select {
	case <-started:
	case <-time.After(5 * time.Second):
		t.Fatal("the shadow never started")
	}
	ctx := context.Background()
	_ = aiserver.Shutdown(ctx)
	next := &shadowLD{value: fallthroughPayload(), reason: ldreason.NewEvalReasonFallthrough()}
	if _, err := aiserver.InitWithClient(ctx, next, aiserver.InitOptions{}); err != nil {
		t.Fatal(err)
	}
	close(release)
	select {
	case <-done:
	case <-time.After(5 * time.Second):
		t.Fatal("the shadow never finished")
	}
	next.mu.Lock()
	defer next.mu.Unlock()
	for _, e := range next.tracks {
		if strings.HasPrefix(e.event, "$ld:ai-shadow:") {
			t.Errorf("the new client received %s from a shadow that began under the old one", e.event)
		}
	}
}
