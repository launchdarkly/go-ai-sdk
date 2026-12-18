package claudemessages

import (
	"context"
	"errors"
	"fmt"
	"strings"
	"testing"

	"github.com/launchdarkly/go-sdk-common/v3/ldcontext"
	"go.opentelemetry.io/otel/codes"
	"go.opentelemetry.io/otel/sdk/trace/tracetest"

	"github.com/launchdarkly/go-ai-sdk/aiserver"
)

var userCtxForTest = ldcontext.New("u")

func rootOf(t *testing.T, exp *tracetest.InMemoryExporter) (codes.Code, map[string]any) {
	t.Helper()
	for _, s := range exp.GetSpans().Snapshots() {
		if s.Name() == SpanName {
			attrs := map[string]any{}
			for _, a := range s.Attributes() {
				attrs[string(a.Key)] = a.Value.AsInterface()
			}
			return s.Status().Code, attrs
		}
	}
	t.Fatal("no root span")
	return 0, nil
}

func wantTokens(t *testing.T, ld *fakeLD, total, input, output float64) {
	t.Helper()
	if n := len(ld.events("$ld:ai:generation:error")); n != 1 {
		t.Errorf("generation:error tracked %d times, want 1", n)
	}
	if n := len(ld.events("$ld:ai:generation:success")); n != 0 {
		t.Errorf("generation:success tracked %d times, want 0", n)
	}
	for ev, want := range map[string]float64{"$ld:ai:tokens:total": total, "$ld:ai:tokens:input": input, "$ld:ai:tokens:output": output} {
		got := ld.events(ev)
		if want == 0 {
			if len(got) != 0 {
				t.Errorf("%s = %v, want none", ev, got)
			}
			continue
		}
		if len(got) != 1 || got[0].Metric != want {
			t.Errorf("%s = %v, want one event of %v", ev, got, want)
		}
	}
}

// A stream that reported input usage and then failed sends those tokens.
func TestConfigStreamErrorAfterUsageSendsSpentTokens(t *testing.T) {
	broken := strings.Replace(sse([]string{"par"}, "", 7, 0), "event: content_block_stop",
		"event: error\ndata: {\"type\":\"error\",\"error\":{\"type\":\"overloaded_error\",\"message\":\"Overloaded\"}}\n\nevent: content_block_stop", 1)
	h, _, exp := setup(t, broken)
	ld := withLD(t, exp, map[string]any{"cfg": variation("x")})
	var errs int
	for _, err := range aiserver.Config(aiserver.ConfigArgs{Key: "cfg", Handlers: []*aiserver.ProviderHandler{h}}).Stream(bg, "q", userCtxForTest) {
		if err != nil {
			errs++
		}
	}
	if errs != 1 {
		t.Fatalf("errors = %d, want 1", errs)
	}
	wantTokens(t, ld, 7, 7, 0)
	code, attrs := rootOf(t, exp)
	if code != codes.Error || attrs["error.type"] == nil || attrs["error.type"] == "" {
		t.Errorf("root = %v error.type %v, want ERROR with an error.type", code, attrs["error.type"])
	}
	if attrs["gen_ai.usage.input_tokens"] != int64(7) {
		t.Errorf("root input tokens = %v, want 7", attrs["gen_ai.usage.input_tokens"])
	}
}

// The first turn succeeds and the second fails with an API error: the first
// turn's tokens are sent, and the root is labelled with the class name the
// TypeScript and Python Anthropic SDKs raise and the HTTP status.
func TestConfigSecondTurnFailureSendsFirstTurnTokens(t *testing.T) {
	h, _, exp := setup(t, msgJSON("tool_use", toolUse("lookup", `{}`), 4, 3), "STATUS400")
	v := variation("x")
	v["tools"] = map[string]any{"lookup": map[string]any{"name": "lookup", "type": "function", "parameters": map[string]any{}}}
	ld := withLD(t, exp, map[string]any{"cfg": v})
	_, err := aiserver.Config(aiserver.ConfigArgs{Key: "cfg", Handlers: []*aiserver.ProviderHandler{h},
		ToolHandlers: map[string]aiserver.ToolHandler{"lookup": aiserver.ToolFunc(func(context.Context, map[string]any) (any, error) { return "ok", nil })},
	}).Invoke(bg, "q", userCtxForTest)
	if err == nil {
		t.Fatal("want the provider error")
	}
	wantTokens(t, ld, 7, 4, 3)
	code, attrs := rootOf(t, exp)
	if code != codes.Error || attrs["error.type"] != "BadRequestError" || attrs["http.response.status_code"] != int64(400) {
		t.Errorf("root = %v %v %v, want ERROR BadRequestError 400", code, attrs["error.type"], attrs["http.response.status_code"])
	}
}

// A consumer that stops reading part way cancels the call: it is tracked as
// a failure with the input tokens message_start reported.
func TestConfigStreamConsumerStopSendsSpentTokens(t *testing.T) {
	h, _, exp := setup(t, sse([]string{"a", "b", "c"}, "", 9, 5))
	ld := withLD(t, exp, map[string]any{"cfg": variation("x")})
	for range aiserver.Config(aiserver.ConfigArgs{Key: "cfg", Handlers: []*aiserver.ProviderHandler{h}}).Stream(bg, "q", userCtxForTest) {
		break
	}
	wantTokens(t, ld, 9, 9, 0)
	for _, s := range exp.GetSpans().Snapshots() {
		attrs := map[string]any{}
		for _, a := range s.Attributes() {
			attrs[string(a.Key)] = a.Value.AsInterface()
		}
		if s.Status().Code != codes.Error || attrs["error.type"] != "cancelled" || attrs["launchdarkly.run.cancelled"] != true {
			t.Errorf("%s = %v %v, want ERROR cancelled", s.Name(), s.Status().Code, fmt.Sprint(attrs["error.type"]))
		}
	}
}

// A handler called directly, outside Config, that is cancelled in Invoke or
// whose stream the caller stops reading, by breaking out or by panicking in
// the loop body, ends every span ERROR cancelled,
// with launchdarkly.stream.abandoned on the stream, and tracks nothing.
func TestDirectCallCancelLabelsSpansAndTracksNothing(t *testing.T) {
	for _, tc := range []struct {
		name      string
		abandoned bool
		run       func(*aiserver.ProviderHandler)
	}{
		{"cancelled invoke", false, func(h *aiserver.ProviderHandler) {
			ctx, cancel := context.WithCancel(bg)
			cancel()
			if _, err := h.Invoke(ctx, aiserver.HandlerRequest{Config: cfg(nil), UserInput: "q"}); !errors.Is(err, context.Canceled) {
				t.Errorf("err = %v, want context.Canceled", err)
			}
		}},
		{"abandoned stream", true, func(h *aiserver.ProviderHandler) {
			for range h.Stream(bg, aiserver.HandlerRequest{Config: cfg(nil), UserInput: "q"}) {
				break
			}
		}},
		{"consumer panics", true, func(h *aiserver.ProviderHandler) {
			defer func() {
				if recover() == nil {
					t.Error("the consumer's panic was swallowed")
				}
			}()
			for range h.Stream(bg, aiserver.HandlerRequest{Config: cfg(nil), UserInput: "q"}) {
				panic("consumer bug")
			}
		}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			h, _, exp := setup(t, sse([]string{"a", "b", "c"}, "", 9, 5))
			ld := withLD(t, exp, map[string]any{})
			tc.run(h)
			spans := exp.GetSpans().Snapshots()
			if len(spans) == 0 {
				t.Fatal("no spans")
			}
			for _, s := range spans {
				attrs := map[string]any{}
				for _, a := range s.Attributes() {
					attrs[string(a.Key)] = a.Value.AsInterface()
				}
				if s.Status().Code != codes.Error || attrs["error.type"] != "cancelled" || attrs["launchdarkly.run.cancelled"] != true {
					t.Errorf("%s = %v %v, want ERROR cancelled", s.Name(), s.Status().Code, attrs["error.type"])
				}
				if got := attrs["launchdarkly.stream.abandoned"] == true; got != tc.abandoned {
					t.Errorf("%s abandoned = %v, want %v", s.Name(), got, tc.abandoned)
				}
			}
			ld.mu.Lock()
			defer ld.mu.Unlock()
			for _, c := range ld.tracks {
				if !strings.HasPrefix(c.Event, "$ld:ai:sdk:") {
					t.Errorf("a direct call tracked %s", c.Event)
				}
			}
		})
	}
}
