package aiserver_test

import (
	"context"
	"fmt"
	"testing"

	"github.com/anthropics/anthropic-sdk-go"
	"github.com/openai/openai-go/v3"
	"go.opentelemetry.io/otel/attribute"
	"google.golang.org/genai"

	_ "github.com/launchdarkly/go-ai-sdk/aiserver" // registers the bridge
	"github.com/launchdarkly/go-ai-sdk/internal/bridge"
)

// An application that calls a provider SDK itself (a code-defined prompt's
// Track) links no wire package, so no classifier is registered: core still
// names the Anthropic, OpenAI and Gemini SDK errors by their package path,
// as the TypeScript and Python SDKs name them. This external test package
// imports no wire package.
func TestProviderErrorsNamedWithoutAClassifier(t *testing.T) {
	failure := bridge.FailureAttributes.(func(context.Context, error) []attribute.KeyValue)
	for name, c := range map[string]struct {
		err    error
		want   string
		status int64
	}{
		"anthropic 429": {fmt.Errorf("app call: %w", &anthropic.Error{StatusCode: 429}), "RateLimitError", 429},
		"openai 401":    {fmt.Errorf("app call: %w", &openai.Error{StatusCode: 401}), "AuthenticationError", 401},
		"openai 503":    {&openai.Error{StatusCode: 503}, "InternalServerError", 503},
		"gemini value":  {fmt.Errorf("app call: %w", genai.APIError{Code: 400}), "ApiError", 400},
		"gemini ptr":    {&genai.APIError{Code: 404}, "ApiError", 404},
	} {
		t.Run(name, func(t *testing.T) {
			a := map[string]attribute.Value{}
			for _, kv := range failure(context.Background(), c.err) {
				a[string(kv.Key)] = kv.Value
			}
			if a["error.type"].AsString() != c.want || a["http.response.status_code"].AsInt64() != c.status {
				t.Errorf("error.type=%q status=%d, want %q %d", a["error.type"].AsString(), a["http.response.status_code"].AsInt64(), c.want, c.status)
			}
		})
	}
}
