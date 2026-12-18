package openaimessages

import (
	"context"
	"fmt"
	"strings"
	"testing"

	"github.com/launchdarkly/go-sdk-common/v3/ldcontext"
	"go.opentelemetry.io/otel/codes"
	"go.opentelemetry.io/otel/sdk/trace/tracetest"

	"github.com/launchdarkly/go-ai-sdk/aiserver"
)

func (f *fakeLD) metrics(event string) []float64 {
	f.mu.Lock()
	defer f.mu.Unlock()
	var out []float64
	for _, t := range f.tracks {
		if t.event == event {
			out = append(out, t.value)
		}
	}
	return out
}

func wantFailedWithTokens(t *testing.T, ld *fakeLD, total, input, output float64) {
	t.Helper()
	if got := ld.metrics("$ld:ai:generation:error"); len(got) != 1 {
		t.Errorf("generation:error = %v, want one", got)
	}
	if got := ld.metrics("$ld:ai:generation:success"); len(got) != 0 {
		t.Errorf("generation:success = %v, want none", got)
	}
	for ev, want := range map[string]float64{"$ld:ai:tokens:total": total, "$ld:ai:tokens:input": input, "$ld:ai:tokens:output": output} {
		if got := ld.metrics(ev); len(got) != 1 || got[0] != want {
			t.Errorf("%s = %v, want [%v]", ev, got, want)
		}
	}
}

func rootAttrs(t *testing.T, exp *tracetest.InMemoryExporter) (codes.Code, map[string]any) {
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

// A streamed response that fails after reporting usage (response.failed)
// sends the tokens it spent, and the root carries them.
func TestConfigStreamFailedResponseSendsSpentTokens(t *testing.T) {
	failed := fmt.Sprintf(`{"id":"r","object":"response","created_at":0,"status":"failed","model":%q,"output":[],"error":{"code":"server_error","message":"boom"},"usage":{"input_tokens":6,"input_tokens_details":{"cached_tokens":0},"output_tokens":2,"output_tokens_details":{"reasoning_tokens":0},"total_tokens":8}}`, servedModel)
	stream := strings.Replace(sse([]string{"par"}, "{}"), `event: response.completed
data: {"type":"response.completed","sequence_number":99,"response":{}}`, `event: response.failed
data: {"type":"response.failed","sequence_number":99,"response":`+failed+`}`, 1)
	h, _, exp := setup(t, stream)
	ld := &fakeLD{variation: variation}
	installClient(t, ld, exp)
	var errs int
	for _, err := range aiserver.Config(aiserver.ConfigArgs{Key: "cfg", Handlers: []*aiserver.ProviderHandler{h}}).Stream(bg, "q", ldcontext.New("u")) {
		if err != nil {
			errs++
		}
	}
	if errs != 1 {
		t.Fatalf("errors = %d, want 1", errs)
	}
	wantFailedWithTokens(t, ld, 8, 6, 2)
	code, attrs := rootAttrs(t, exp)
	if code != codes.Error || attrs["gen_ai.usage.input_tokens"] != int64(6) || attrs["gen_ai.usage.output_tokens"] != int64(2) {
		t.Errorf("root = %v %v/%v, want ERROR with 6/2 tokens", code, attrs["gen_ai.usage.input_tokens"], attrs["gen_ai.usage.output_tokens"])
	}
}

// A tool turn succeeds and the next turn fails with an API error: the first
// turn's tokens are sent, and the root is labelled with the class name the
// TypeScript and Python OpenAI SDKs raise and the HTTP status.
func TestConfigSecondTurnFailureSendsFirstTurnTokens(t *testing.T) {
	h, _, exp := setup(t, response("r1", callOutput("lookup", `{}`), 5, 0, 4), "STATUS400")
	v := map[string]any{}
	for k, x := range variation {
		v[k] = x
	}
	v["tools"] = map[string]any{"lookup": map[string]any{"name": "lookup", "type": "function", "parameters": map[string]any{}}}
	ld := &fakeLD{variation: v}
	installClient(t, ld, exp)
	_, err := aiserver.Config(aiserver.ConfigArgs{Key: "cfg", Handlers: []*aiserver.ProviderHandler{h},
		ToolHandlers: map[string]aiserver.ToolHandler{"lookup": aiserver.ToolFunc(func(context.Context, map[string]any) (any, error) { return "ok", nil })},
	}).Invoke(bg, "q", ldcontext.New("u"))
	if err == nil {
		t.Fatal("want the provider error")
	}
	wantFailedWithTokens(t, ld, 9, 5, 4)
	code, attrs := rootAttrs(t, exp)
	if code != codes.Error || attrs["error.type"] != "BadRequestError" || attrs["http.response.status_code"] != int64(400) {
		t.Errorf("root = %v %v %v, want ERROR BadRequestError 400", code, attrs["error.type"], attrs["http.response.status_code"])
	}
}
