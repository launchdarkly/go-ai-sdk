package googleadkagents

import (
	"crypto/rand"
	"crypto/rsa"
	"crypto/x509"
	"encoding/json"
	"encoding/pem"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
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

// fakeServiceAccount writes a service-account key file whose token endpoint
// is tokenURI, so Vertex AI's credential lookup needs no network.
func fakeServiceAccount(t *testing.T, tokenURI string) string {
	t.Helper()
	key, err := rsa.GenerateKey(rand.Reader, 2048)
	if err != nil {
		t.Fatal(err)
	}
	der, err := x509.MarshalPKCS8PrivateKey(key)
	if err != nil {
		t.Fatal(err)
	}
	sa := map[string]string{
		"type":           "service_account",
		"project_id":     "my-project",
		"private_key_id": "k1",
		"private_key":    string(pem.EncodeToMemory(&pem.Block{Type: "PRIVATE KEY", Bytes: der})),
		"client_email":   "sa@my-project.iam.gserviceaccount.com",
		"client_id":      "1",
		"token_uri":      tokenURI,
	}
	b, _ := json.Marshal(sa)
	path := filepath.Join(t.TempDir(), "sa.json")
	if err := os.WriteFile(path, b, 0o600); err != nil {
		t.Fatal(err)
	}
	return path
}

// UseVertexAI is the only way onto Vertex AI: the request goes to the Vertex
// path for the configured project and location.
func TestResolveModelUseVertexAIReachesVertex(t *testing.T) {
	var mu sync.Mutex
	var paths []string
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		if r.URL.Path == "/token" {
			_, _ = w.Write([]byte(`{"access_token":"t","token_type":"Bearer","expires_in":3600}`))
			return
		}
		mu.Lock()
		paths = append(paths, r.URL.Path)
		mu.Unlock()
		_, _ = w.Write([]byte(`{"candidates":[{"content":{"role":"model","parts":[{"text":"ok"}]},"finishReason":"STOP"}]}`))
	}))
	t.Cleanup(srv.Close)
	t.Setenv("GOOGLE_GENAI_USE_VERTEXAI", "")
	t.Setenv("GOOGLE_APPLICATION_CREDENTIALS", fakeServiceAccount(t, srv.URL+"/token"))
	t.Setenv("GOOGLE_VERTEX_BASE_URL", srv.URL)
	t.Setenv("GOOGLE_GEMINI_BASE_URL", srv.URL)

	h := &handler{opts: Options{UseVertexAI: true, Project: "my-project", Location: "us-central1"}}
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
	if len(paths) == 0 || !strings.Contains(paths[0], "/projects/my-project/locations/us-central1/") {
		t.Errorf("request paths = %v, want the Vertex project/location path", paths)
	}
}
