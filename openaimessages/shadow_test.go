package openaimessages

import (
	"context"
	"slices"
	"sync/atomic"
	"testing"
	"time"

	"github.com/launchdarkly/go-sdk-common/v3/ldcontext"
	"github.com/launchdarkly/go-sdk-common/v3/ldreason"
	"github.com/launchdarkly/go-sdk-common/v3/ldvalue"
	"go.opentelemetry.io/otel/sdk/trace/tracetest"

	"github.com/launchdarkly/go-ai-sdk/aiserver"
	"github.com/launchdarkly/go-ai-sdk/internal/bridge"
)

// shadowFakeLD is fakeLD with JSONVariationDetail, which shadow requests
// need: it reports a fallthrough match.
type shadowFakeLD struct{ *fakeLD }

func (f shadowFakeLD) JSONVariationDetail(key string, c ldcontext.Context, def ldvalue.Value) (ldvalue.Value, ldreason.EvaluationDetail, error) {
	v, err := f.JSONVariation(key, c, def)
	return v, ldreason.NewEvaluationDetail(v, 0, ldreason.NewEvalReasonFallthrough()), err
}

// shadowedVariation serves variation with two fallthrough shadows: one on
// OpenAI in messages mode, which this package's handler serves, and one on
// Anthropic, which it does not.
func shadowedVariation() map[string]any {
	shadowVariation := func(key, provider string) map[string]any {
		return map[string]any{
			"_ldMeta":  map[string]any{"enabled": true, "variationKey": key, "mode": "completion"},
			"model":    map[string]any{"name": "shadow-model"},
			"provider": map[string]any{"name": provider},
			"messages": []any{map[string]any{"role": "user", "content": "shadow {{user_input}}"}},
		}
	}
	entry := func(id, key string) map[string]any {
		return map[string]any{"id": id, "variationKey": key, "samplingRate": 1.0,
			"endsAt": float64(time.Now().Add(time.Hour).UnixMilli()), "ownerKind": "member", "ownerId": "m-1"}
	}
	v := map[string]any{}
	for k, val := range variation {
		v[k] = val
	}
	v["shadowConfiguration"] = map[string]any{
		"shadows": map[string]any{"fallthrough": []any{entry("openai-shadow", "openai-candidate"), entry("anthropic-shadow", "anthropic-candidate")}},
		"variations": map[string]any{
			"openai-candidate":    shadowVariation("openai-candidate", "OpenAI"),
			"anthropic-candidate": shadowVariation("anthropic-candidate", "Anthropic"),
		},
	}
	return v
}

func TestOpenAIMessagesRunsOnlyItsOwnProvidersShadows(t *testing.T) {
	f, client := fakeClient(t, textResp("served", 1, 1), textResp("shadow", 1, 1))
	ld := &fakeLD{variation: shadowedVariation()}
	installClient(t, shadowFakeLD{ld}, tracetest.NewInMemoryExporter())

	res, err := OpenAIMessages(bg, "cfg", "hi", ldcontext.New("u-1"), &InvokeOptions{Handler: Options{Client: client}})
	if err != nil || res.Response != "served" {
		t.Fatalf("response %+v, err %v", res, err)
	}
	bridge.WaitShadows()
	if len(f.requests) != 2 || f.requests[1]["model"] != "shadow-model" {
		t.Fatalf("requests %v, want the served call and the OpenAI shadow", f.requests)
	}
	var shadowIDs []string
	ld.mu.Lock()
	for _, tr := range ld.tracks {
		if id, ok := tr.data["shadowRequestId"].(string); ok && !slices.Contains(shadowIDs, id) {
			shadowIDs = append(shadowIDs, id)
		}
	}
	ld.mu.Unlock()
	if !slices.Equal(shadowIDs, []string{"openai-shadow"}) {
		t.Fatalf("shadow events for %v, want only openai-shadow", shadowIDs)
	}
}

func TestOpenAIMessagesRunsAnotherProvidersShadowFromTheRegistry(t *testing.T) {
	_, client := fakeClient(t, textResp("served", 1, 1), textResp("shadow", 1, 1))
	installClient(t, shadowFakeLD{&fakeLD{variation: shadowedVariation()}}, tracetest.NewInMemoryExporter())
	var anthropicCalls atomic.Int32
	anthropic := &aiserver.ProviderHandler{
		ProvidesFor: aiserver.ProvidesFor{Provider: "Anthropic", Mode: aiserver.ModeMessages},
		Invoke: func(context.Context, aiserver.HandlerRequest) (aiserver.HandlerResult, error) {
			anthropicCalls.Add(1)
			return aiserver.HandlerResult{Output: "anthropic shadow"}, nil
		},
	}
	res, err := OpenAIMessages(bg, "cfg", "hi", ldcontext.New("u-1"), &InvokeOptions{
		Registry: aiserver.NewRegistry(aiserver.RegistryEntries{Handlers: []*aiserver.ProviderHandler{anthropic}}),
		Handler:  Options{Client: client},
	})
	if err != nil || res.Response != "served" {
		t.Fatalf("response %+v, err %v", res, err)
	}
	bridge.WaitShadows()
	if got := anthropicCalls.Load(); got != 1 {
		t.Fatalf("registry Anthropic handler called %d times, want 1", got)
	}
}

func TestOpenAIMessagesShadowTimeout(t *testing.T) {
	for _, tc := range []struct {
		timeout, want time.Duration
	}{{0, 30 * time.Second}, {5 * time.Second, 5 * time.Second}} {
		_, client := fakeClient(t, textResp("served", 1, 1))
		installClient(t, shadowFakeLD{&fakeLD{variation: shadowedVariation()}}, tracetest.NewInMemoryExporter())
		res, err := OpenAIMessages(bg, "cfg", "hi", ldcontext.New("u-1"), &InvokeOptions{
			SkipShadows: true, ShadowTimeout: tc.timeout, Handler: Options{Client: client},
		})
		if err != nil {
			t.Fatal(err)
		}
		if len(res.ShadowTasks) != 1 || res.ShadowTasks[0].ShadowRequestID != "openai-shadow" || res.ShadowTasks[0].Timeout != tc.want {
			t.Fatalf("ShadowTimeout %v: tasks %+v, want one openai-shadow task with timeout %v", tc.timeout, res.ShadowTasks, tc.want)
		}
	}
}

func TestOpenAIMessagesNegativeShadowTimeoutIsAnError(t *testing.T) {
	f, client := fakeClient(t, textResp("served", 1, 1))
	installClient(t, shadowFakeLD{&fakeLD{variation: shadowedVariation()}}, tracetest.NewInMemoryExporter())
	_, err := OpenAIMessages(bg, "cfg", "hi", ldcontext.New("u-1"), &InvokeOptions{
		ShadowTimeout: -time.Second, Handler: Options{Client: client},
	})
	if err == nil || len(f.requests) != 0 {
		t.Fatalf("err %v, requests %d: a negative ShadowTimeout must fail before any request", err, len(f.requests))
	}
}
