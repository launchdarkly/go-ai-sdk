package langchainwire

import (
	"errors"

	"github.com/anthropics/anthropic-sdk-go"
	"github.com/openai/openai-go/v3"
	"google.golang.org/genai"

	"github.com/launchdarkly/go-ai-sdk/internal/handlerkit"
	"github.com/launchdarkly/go-ai-sdk/internal/kitbase"
)

// The built-in llms models return the provider SDKs' own errors. The
// anthropic and openai classifiers match internal/anthropicwire and
// internal/openaiwire, registered under the same names, so whichever
// package registers last installs the same rule.
func init() {
	handlerkit.RegisterErrorClassifier("anthropic", func(err error) (string, int, bool) {
		var apiErr *anthropic.Error
		if !errors.As(err, &apiErr) {
			return "", 0, false
		}
		return kitbase.APIErrorClass(apiErr.StatusCode), apiErr.StatusCode, true
	})
	handlerkit.RegisterErrorClassifier("openai", func(err error) (string, int, bool) {
		var apiErr *openai.Error
		if !errors.As(err, &apiErr) {
			return "", 0, false
		}
		return kitbase.APIErrorClass(apiErr.StatusCode), apiErr.StatusCode, true
	})
	handlerkit.RegisterErrorClassifier("gemini", ClassifyGeminiError)
}

// ClassifyGeminiError names a Gemini API error ApiError, the class the
// TypeScript SDK raises for every status.
func ClassifyGeminiError(err error) (string, int, bool) {
	var apiErr genai.APIError
	if errors.As(err, &apiErr) {
		return "ApiError", apiErr.Code, true
	}
	var ptr *genai.APIError
	if errors.As(err, &ptr) && ptr != nil {
		return "ApiError", ptr.Code, true
	}
	return "", 0, false
}
