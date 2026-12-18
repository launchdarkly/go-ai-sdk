package aiserver

import (
	"context"
	"errors"
	"fmt"
	"testing"
	"time"

	"go.opentelemetry.io/otel/codes"
	"go.opentelemetry.io/otel/sdk/trace/tracetest"
)

func trackRoot(t *testing.T, exp *tracetest.InMemoryExporter) tracetest.SpanStub {
	t.Helper()
	for _, s := range exp.GetSpans() {
		if s.Name == "invoke_agent" {
			return s
		}
	}
	t.Fatal("no invoke_agent span")
	return tracetest.SpanStub{}
}

// A Track call follows the Config rules: a call the application cancels is
// a cancelled failure, a failed call sends the tokens its response reported
// beside the error, and every failure names its error type.
func TestResolvedPromptTrackFailureRules(t *testing.T) {
	for name, c := range map[string]struct {
		ctx  func() (context.Context, context.CancelFunc)
		want error
	}{
		"cancelled": {func() (context.Context, context.CancelFunc) {
			ctx, cancel := context.WithCancel(bg)
			cancel()
			return ctx, cancel
		}, context.Canceled},
		"deadline exceeded": {func() (context.Context, context.CancelFunc) {
			return context.WithTimeout(bg, time.Millisecond)
		}, context.DeadlineExceeded},
	} {
		t.Run(name, func(t *testing.T) {
			d := withResolveFake(t, map[string]any{"cfg": otherVariation(nil)})
			exp := withStampedSpans(t)
			rp, _ := ResolvePrompt(bg, codeArgs())
			ctx, cancel := c.ctx()
			defer cancel()
			_, err := rp.Track(ctx, "hi", func(ctx context.Context) (any, error) {
				<-ctx.Done()
				return nil, fmt.Errorf("provider call: %w", ctx.Err())
			})
			if !errors.Is(err, c.want) {
				t.Fatalf("err = %v, want %v", err, c.want)
			}
			if n := len(d.events("$ld:ai:generation:error")); n != 1 {
				t.Errorf("%d error events, want 1", n)
			}
			if n := len(d.events("$ld:ai:duration:total")); n != 1 {
				t.Errorf("%d duration events, want 1", n)
			}
			if n := len(d.events("$ld:ai:tokens:total")); n != 0 {
				t.Errorf("a failure before any usage sent %d token events", n)
			}
			for _, s := range exp.GetSpans() {
				if s.Status.Code != codes.Error || spanAttr(s, "error.type") != errorTypeCancelled || spanAttr(s, "launchdarkly.run.cancelled") != "true" {
					t.Errorf("%s = %v error.type %q cancelled %q, want ERROR cancelled", s.Name, s.Status.Code, spanAttr(s, "error.type"), spanAttr(s, "launchdarkly.run.cancelled"))
				}
			}
		})
	}
	t.Run("response with usage beside the error", func(t *testing.T) {
		d := withResolveFake(t, map[string]any{"cfg": otherVariation(nil)})
		exp := withStampedSpans(t)
		rp, _ := ResolvePrompt(bg, codeArgs())
		callErr := fmt.Errorf("stream broke: %w", &testAPIError{status: 529})
		resp := anthropicResponse()
		got, err := rp.Track(bg, "hi", func(context.Context) (any, error) { return resp, callErr })
		if err != callErr {
			t.Fatalf("err = %v, want the call's own error", err)
		}
		if g, ok := got.(map[string]any); !ok || g["model"] != resp["model"] {
			t.Errorf("Track response = %v, want the call's own", got)
		}
		for ev, want := range map[string]float64{"$ld:ai:tokens:total": 12, "$ld:ai:tokens:input": 5, "$ld:ai:tokens:output": 7, "$ld:ai:generation:error": 1} {
			if got := d.events(ev); len(got) != 1 || got[0].Metric != want {
				t.Errorf("%s = %v, want one event of %v", ev, got, want)
			}
		}
		root := trackRoot(t, exp)
		for k, want := range map[string]string{
			"error.type": "testAPIError", "http.response.status_code": "529",
			"gen_ai.usage.input_tokens": "5", "gen_ai.usage.output_tokens": "7",
		} {
			if got := spanAttr(root, k); got != want {
				t.Errorf("root %s = %q, want %q", k, got, want)
			}
		}
		if spanAttr(root, "launchdarkly.run.cancelled") != "" {
			t.Error("a provider failure is not a cancellation")
		}
	})
	t.Run("failure without usage", func(t *testing.T) {
		d := withResolveFake(t, map[string]any{"cfg": otherVariation(nil)})
		exp := withStampedSpans(t)
		rp, _ := ResolvePrompt(bg, codeArgs())
		_, _ = rp.Track(bg, "hi", func(context.Context) (any, error) { return nil, errors.New("down") })
		if n := len(d.events("$ld:ai:tokens:total")); n != 0 {
			t.Errorf("%d token events, want none", n)
		}
		if got := spanAttr(trackRoot(t, exp), "error.type"); got != "errorString" {
			t.Errorf("root error.type = %q, want errorString", got)
		}
	})
}
