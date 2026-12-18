package langchainwire

import (
	"errors"
	"fmt"
	"testing"

	"github.com/anthropics/anthropic-sdk-go"
	"google.golang.org/genai"
)

func TestClassifyGeminiError(t *testing.T) {
	for name, err := range map[string]error{
		"value":   fmt.Errorf("langchain: model call: %w", genai.APIError{Code: 429, Status: "RESOURCE_EXHAUSTED"}),
		"pointer": fmt.Errorf("langchain: model call: %w", &genai.APIError{Code: 429}),
	} {
		typ, status, ok := ClassifyGeminiError(err)
		if !ok || typ != "ApiError" || status != 429 {
			t.Errorf("%s: = %q %d %v, want ApiError 429", name, typ, status, ok)
		}
	}
	if _, _, ok := ClassifyGeminiError(errors.New("other")); ok {
		t.Error("a non-Gemini error must not classify")
	}
	if _, _, ok := ClassifyGeminiError(&anthropic.Error{StatusCode: 429}); ok {
		t.Error("an Anthropic error is not a Gemini error")
	}
}
