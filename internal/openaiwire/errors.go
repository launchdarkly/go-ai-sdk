package openaiwire

import (
	"errors"

	"github.com/openai/openai-go/v3"

	"github.com/launchdarkly/go-ai-sdk/internal/handlerkit"
	"github.com/launchdarkly/go-ai-sdk/internal/kitbase"
)

func init() { handlerkit.RegisterErrorClassifier("openai", ClassifyError) }

// ClassifyError names an OpenAI API error by the class the TypeScript and
// Python SDKs raise for its status (RateLimitError for a 429, and so on).
func ClassifyError(err error) (string, int, bool) {
	var apiErr *openai.Error
	if !errors.As(err, &apiErr) {
		return "", 0, false
	}
	return kitbase.APIErrorClass(apiErr.StatusCode), apiErr.StatusCode, true
}
