package anthropicwire

import (
	"errors"

	"github.com/anthropics/anthropic-sdk-go"

	"github.com/launchdarkly/go-ai-sdk/internal/handlerkit"
	"github.com/launchdarkly/go-ai-sdk/internal/kitbase"
)

func init() { handlerkit.RegisterErrorClassifier("anthropic", ClassifyError) }

// ClassifyError names an Anthropic API error by the class the TypeScript and
// Python SDKs raise for its status (RateLimitError for a 429, and so on).
func ClassifyError(err error) (string, int, bool) {
	var apiErr *anthropic.Error
	if !errors.As(err, &apiErr) {
		return "", 0, false
	}
	return kitbase.APIErrorClass(apiErr.StatusCode), apiErr.StatusCode, true
}
