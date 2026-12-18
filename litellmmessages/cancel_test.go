package litellmmessages

import (
	"context"
	"testing"

	"github.com/launchdarkly/go-sdk-common/v3/ldcontext"
	"go.opentelemetry.io/otel/codes"
	"go.opentelemetry.io/otel/sdk/trace/tracetest"

	"github.com/launchdarkly/go-ai-sdk/aiserver"
)

// A consumer that panics in its loop body on a direct Stream call (outside
// Config) abandons the run: every span ends as a cancelled, abandoned one, not
// as a handler panic.
func TestDirectStreamConsumerPanicAbandons(t *testing.T) {
	h, _, exp := setup(t, "HOLD")
	func() {
		defer func() {
			if recover() == nil {
				t.Error("the consumer's panic was swallowed")
			}
		}()
		for ev, err := range h.Stream(bg, req(cfg("m", "X", nil), "q")) {
			if err == nil && ev.Type == aiserver.EventChunk {
				panic("consumer bug")
			}
		}
	}()
	spans := exp.GetSpans().Snapshots()
	if len(spansByName(exp)[SpanName]) != 1 {
		t.Fatalf("root spans = %d, want 1", len(spansByName(exp)[SpanName]))
	}
	for _, s := range spans {
		a := attrs(s)
		if s.Status().Code != codes.Error || a["error.type"] != "cancelled" || a["launchdarkly.run.cancelled"] != "true" || a["launchdarkly.stream.abandoned"] != "true" {
			t.Errorf("%s = %v %v, want an abandonment (ERROR cancelled)", s.Name(), s.Status(), a)
		}
	}
}

var userCtx = ldcontext.New("u")

func rootOf(t *testing.T, exp *tracetest.InMemoryExporter) (codes.Code, map[string]any) {
	t.Helper()
	for _, s := range exp.GetSpans().Snapshots() {
		if s.Name() == SpanName {
			out := map[string]any{}
			for _, a := range s.Attributes() {
				out[string(a.Key)] = a.Value.AsInterface()
			}
			return s.Status().Code, out
		}
	}
	t.Fatal("no root span")
	return 0, nil
}

// wantFailedWithTokens checks the failed call was tracked as one error with
// its duration and the tokens it spent, and never as a success.
func wantFailedWithTokens(t *testing.T, ld *fakeLD, total, input, output float64) {
	t.Helper()
	if n := len(ld.events("$ld:ai:generation:error")); n != 1 {
		t.Errorf("generation:error tracked %d times, want 1", n)
	}
	if n := len(ld.events("$ld:ai:generation:success")); n != 0 {
		t.Errorf("generation:success tracked %d times, want 0", n)
	}
	if n := len(ld.events("$ld:ai:duration:total")); n != 1 {
		t.Errorf("duration:total tracked %d times, want 1", n)
	}
	for ev, want := range map[string]float64{"$ld:ai:tokens:total": total, "$ld:ai:tokens:input": input, "$ld:ai:tokens:output": output} {
		if got := ld.events(ev); len(got) != 1 || got[0] != want {
			t.Errorf("%s = %v, want [%v]", ev, got, want)
		}
	}
}

func lookupTools(f func(context.Context)) map[string]aiserver.ToolHandler {
	return map[string]aiserver.ToolHandler{
		"a": aiserver.ToolFunc(func(ctx context.Context, _ map[string]any) (any, error) {
			if f != nil {
				f(ctx)
			}
			return "ok", nil
		}),
	}
}

// The first turn calls a tool and the second fails with an API error: the
// first turn's tokens are sent, and the root is labelled with the class name
// the other OpenAI SDKs raise and the HTTP status.
func TestConfigSecondTurnFailureSendsFirstTurnTokens(t *testing.T) {
	h, _, exp := setup(t, completion("", []call{{"c1", "a", `{}`}}, 5, 4), "STATUS400")
	ld := withLD(t, exp, toolVariation())
	_, err := aiserver.Config(aiserver.ConfigArgs{Key: "cfg", Handlers: []*aiserver.ProviderHandler{h}, ToolHandlers: lookupTools(nil)}).Invoke(bg, "q", userCtx)
	if err == nil {
		t.Fatal("want the provider error")
	}
	wantFailedWithTokens(t, ld, 9, 5, 4)
	code, attrs := rootOf(t, exp)
	if code != codes.Error || attrs["error.type"] != "BadRequestError" || attrs["http.response.status_code"] != int64(400) {
		t.Errorf("root = %v %v %v, want ERROR BadRequestError 400", code, attrs["error.type"], attrs["http.response.status_code"])
	}
}

// A streamed call whose second turn fails sends the first turn's tokens too.
func TestConfigStreamSecondTurnFailureSendsFirstTurnTokens(t *testing.T) {
	h, _, exp := setup(t, stream(5, 4, chunk(`{"role":"assistant","tool_calls":[{"index":0,"id":"c1","type":"function","function":{"name":"a","arguments":"{}"}}]}`, "tool_calls")), "STATUS400")
	ld := withLD(t, exp, toolVariation())
	var errs int
	for _, err := range aiserver.Config(aiserver.ConfigArgs{Key: "cfg", Handlers: []*aiserver.ProviderHandler{h}, ToolHandlers: lookupTools(nil)}).Stream(bg, "q", userCtx) {
		if err != nil {
			errs++
		}
	}
	if errs != 1 {
		t.Fatalf("errors = %d, want 1", errs)
	}
	wantFailedWithTokens(t, ld, 9, 5, 4)
	if code, attrs := rootOf(t, exp); code != codes.Error || attrs["error.type"] != "BadRequestError" {
		t.Errorf("root = %v %v, want ERROR BadRequestError", code, attrs["error.type"])
	}
}

// A consumer that stops reading cancels the call: it is tracked as a failure
// with the tokens of the turns that finished, and every span is ERROR
// cancelled.
func TestConfigStreamConsumerStopSendsSpentTokens(t *testing.T) {
	h, _, exp := setup(t,
		stream(5, 4, chunk(`{"role":"assistant","tool_calls":[{"index":0,"id":"c1","type":"function","function":{"name":"a","arguments":"{}"}}]}`, "tool_calls")),
		"HOLD")
	ld := withLD(t, exp, toolVariation())
	for ev, err := range aiserver.Config(aiserver.ConfigArgs{Key: "cfg", Handlers: []*aiserver.ProviderHandler{h}, ToolHandlers: lookupTools(nil)}).Stream(bg, "q", userCtx) {
		if err != nil {
			t.Fatal(err)
		}
		if ev.Type == aiserver.EventChunk {
			break
		}
	}
	wantFailedWithTokens(t, ld, 9, 5, 4)
	assertCancelled(t, exp)
}

// A call cancelled while a tool runs ends the next request with
// context.Canceled: tracked as a failure with the finished turn's tokens, and
// labelled cancelled.
func TestConfigCancelledInvokeSendsSpentTokens(t *testing.T) {
	h, _, exp := setup(t, completion("", []call{{"c1", "a", `{}`}}, 5, 4), text("never", 1, 1))
	ld := withLD(t, exp, toolVariation())
	ctx, cancel := context.WithCancel(bg)
	defer cancel()
	_, err := aiserver.Config(aiserver.ConfigArgs{Key: "cfg", Handlers: []*aiserver.ProviderHandler{h}, ToolHandlers: lookupTools(func(context.Context) { cancel() })}).Invoke(ctx, "q", userCtx)
	if err == nil {
		t.Fatal("want the cancellation error")
	}
	wantFailedWithTokens(t, ld, 9, 5, 4)
	assertCancelled(t, exp)
}

// assertCancelled checks the spans still open at cancellation (the root and
// the interrupted chat) are ERROR cancelled; turns that finished stay OK.
func assertCancelled(t *testing.T, exp *tracetest.InMemoryExporter) {
	t.Helper()
	cancelled := map[string]int{}
	for _, s := range exp.GetSpans().Snapshots() {
		if s.Status().Code == codes.Ok {
			continue
		}
		a := attrs(s)
		if s.Status().Code != codes.Error || a["error.type"] != "cancelled" || a["launchdarkly.run.cancelled"] != "true" {
			t.Errorf("%s = %v %v, want ERROR cancelled", s.Name(), s.Status().Code, a["error.type"])
		}
		cancelled[s.Name()]++
	}
	if cancelled[SpanName] != 1 || cancelled["chat m"] != 1 {
		t.Errorf("cancelled spans = %v, want the root and the interrupted chat", cancelled)
	}
}
