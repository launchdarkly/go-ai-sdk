package aiserver_test

import (
	"context"
	"fmt"
	"testing"
	"time"

	"go.opentelemetry.io/otel/codes"

	"github.com/launchdarkly/go-ai-sdk/aiserver"
	"github.com/launchdarkly/go-ai-sdk/internal/handlerkit"
	"github.com/launchdarkly/go-ai-sdk/internal/kitbase"
)

// A shadow follows the Config rules through the same path: one that times
// out after a model turn reported usage sends $ld:ai-shadow:tokens:* for
// the tokens spent, beside its error and duration, and its root span ends
// ERROR labelled cancelled.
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
	invokeAndWait(t, config(handlers, 30*time.Millisecond))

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
