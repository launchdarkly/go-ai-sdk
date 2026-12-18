package llms_test

import (
	"context"
	"net/http"
	"net/http/httptest"
	"testing"

	"github.com/anthropics/anthropic-sdk-go"
	anthropicoption "github.com/anthropics/anthropic-sdk-go/option"
	"github.com/launchdarkly/go-sdk-common/v3/ldcontext"
	"github.com/openai/openai-go/v3"
	openaioption "github.com/openai/openai-go/v3/option"
	"github.com/openai/openai-go/v3/responses"
	"go.opentelemetry.io/otel"
	sdktrace "go.opentelemetry.io/otel/sdk/trace"
	"go.opentelemetry.io/otel/sdk/trace/tracetest"

	"github.com/launchdarkly/go-ai-sdk/aiserver"
)

// An application's own provider call fails with the provider SDK's error:
// Track names it as the TypeScript and Python SDKs do, with its HTTP status,
// although no LaunchDarkly wire package is linked here.
func TestResolvedPromptTrackNamesProviderSDKErrors(t *testing.T) {
	cases := []struct {
		name   string
		status int
		body   string
		call   func(ctx context.Context, url string) error
		want   string
	}{
		{"anthropic 429", 429, `{"type":"error","error":{"type":"rate_limit_error","message":"slow down"}}`, func(ctx context.Context, url string) error {
			c := anthropic.NewClient(anthropicoption.WithBaseURL(url), anthropicoption.WithAPIKey("k"), anthropicoption.WithMaxRetries(0))
			_, err := c.Messages.New(ctx, anthropic.MessageNewParams{Model: "m", MaxTokens: 1, Messages: []anthropic.MessageParam{anthropic.NewUserMessage(anthropic.NewTextBlock("q"))}})
			return err
		}, "RateLimitError"},
		{"openai 401", 401, `{"error":{"message":"bad key","type":"invalid_request_error"}}`, func(ctx context.Context, url string) error {
			c := openai.NewClient(openaioption.WithBaseURL(url), openaioption.WithAPIKey("k"), openaioption.WithMaxRetries(0))
			_, err := c.Responses.New(ctx, responses.ResponseNewParams{Model: "m"})
			return err
		}, "AuthenticationError"},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			ctx := context.Background()
			api := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
				w.Header().Set("Content-Type", "application/json")
				w.WriteHeader(tc.status)
				_, _ = w.Write([]byte(tc.body))
			}))
			t.Cleanup(api.Close)
			sink := httptest.NewServer(http.HandlerFunc(func(http.ResponseWriter, *http.Request) {}))
			t.Cleanup(sink.Close)
			f := &trackingLD{tracks: map[string][]float64{}, variant: map[string]any{
				"model": map[string]any{"name": "m"}, "provider": map[string]any{"name": "OpenAI"}, "instructions": "p",
				"_ldMeta": map[string]any{"enabled": true, "variationKey": "code", "version": 1, "mode": "completion"},
			}}
			if _, err := aiserver.InitWithClient(ctx, f, aiserver.InitOptions{SDKKey: "sdk-test", OTLPEndpoint: sink.URL}); err != nil {
				t.Fatal(err)
			}
			t.Cleanup(func() { _ = aiserver.Shutdown(ctx) })
			exp := tracetest.NewInMemoryExporter()
			prev := otel.GetTracerProvider()
			otel.SetTracerProvider(sdktrace.NewTracerProvider(sdktrace.WithSyncer(exp))) // InitWithClient installed its own
			t.Cleanup(func() { otel.SetTracerProvider(prev) })

			rp, err := aiserver.ResolvePrompt(ctx, aiserver.ResolvePromptArgs{
				Key: "cfg", Context: ldcontext.New("u"), LinkedVariation: "code", Prompt: aiserver.Prompt{Text: "p"},
			})
			if err != nil {
				t.Fatal(err)
			}
			if _, err := rp.Track(ctx, "q", func(ctx context.Context) (any, error) { return nil, tc.call(ctx, api.URL) }); err == nil {
				t.Fatal("want the provider error")
			}
			f.mu.Lock()
			n := len(f.tracks["$ld:ai:generation:error"])
			f.mu.Unlock()
			if n != 1 {
				t.Errorf("%d error events, want 1", n)
			}
			for _, s := range exp.GetSpans() {
				if s.Name != "invoke_agent" {
					continue
				}
				attrs := map[string]any{}
				for _, a := range s.Attributes {
					attrs[string(a.Key)] = a.Value.AsInterface()
				}
				if attrs["error.type"] != tc.want || attrs["http.response.status_code"] != int64(tc.status) {
					t.Errorf("root error.type=%v status=%v, want %s %d", attrs["error.type"], attrs["http.response.status_code"], tc.want, tc.status)
				}
				return
			}
			t.Fatal("no invoke_agent span")
		})
	}
}
