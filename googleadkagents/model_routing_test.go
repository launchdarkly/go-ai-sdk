package googleadkagents

import (
	"errors"
	"testing"

	"github.com/launchdarkly/go-ai-sdk/aiserver"
)

// A slash-qualified name (openai/gpt-4o, a Vertex resource path) is not a
// Gemini model id, whatever the provider says; it needs an injected Model.
func TestResolveModelSlashNameNeedsInjectedModel(t *testing.T) {
	for _, name := range []string{"openai/gpt-4o", "projects/p/locations/l/models/m"} {
		h := &handler{opts: Options{APIKey: "test-key"}}
		_, err := h.resolveModel(bg, cfg(func(c *aiserver.AiConfig) {
			c.Provider.Name = "gemini"
			c.Model.Name = name
		}))
		if !errors.Is(err, ErrNonGeminiNoModel) {
			t.Errorf("model %q: err = %v, want ErrNonGeminiNoModel", name, err)
		}
	}
}
