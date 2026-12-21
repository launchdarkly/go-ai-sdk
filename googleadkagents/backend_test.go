package googleadkagents

import (
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"testing"

	"google.golang.org/adk/v2/model"
	"google.golang.org/genai"
)

// genai picks Vertex AI for an unset backend when GOOGLE_GENAI_USE_VERTEXAI
// is "true". The default path must pin the Gemini Developer API so the
// environment cannot silently move a caller's API key to another service.
// The request path tells the two backends apart: Vertex addresses
// projects/<p>/locations/<l>/publishers/google/models/<m>.
func TestResolveModelPinsGeminiBackendAgainstVertexEnv(t *testing.T) {
	var mu sync.Mutex
	var paths []string
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		mu.Lock()
		paths = append(paths, r.URL.Path)
		mu.Unlock()
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"candidates":[{"content":{"role":"model","parts":[{"text":"ok"}]},"finishReason":"STOP"}]}`))
	}))
	t.Cleanup(srv.Close)
	t.Setenv("GOOGLE_GENAI_USE_VERTEXAI", "true")
	t.Setenv("GOOGLE_CLOUD_PROJECT", "env-project")
	t.Setenv("GOOGLE_CLOUD_LOCATION", "us-central1")
	t.Setenv("GOOGLE_GEMINI_BASE_URL", srv.URL)
	t.Setenv("GOOGLE_VERTEX_BASE_URL", srv.URL)

	h := &handler{opts: Options{APIKey: "test-key"}}
	m, err := h.resolveModel(bg, cfg(nil))
	if err != nil {
		t.Fatal(err)
	}
	req := &model.LLMRequest{Contents: []*genai.Content{{Role: "user", Parts: []*genai.Part{{Text: "hi"}}}}}
	for _, err := range m.GenerateContent(bg, req, false) {
		if err != nil {
			t.Fatal(err)
		}
	}
	mu.Lock()
	defer mu.Unlock()
	if len(paths) == 0 {
		t.Fatal("no request reached the server")
	}
	for _, p := range paths {
		if strings.Contains(p, "/projects/") || strings.Contains(p, "publishers") {
			t.Errorf("request went to the Vertex AI path %q", p)
		}
	}
}
