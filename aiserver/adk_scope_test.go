package aiserver

import (
	"compress/gzip"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"testing"

	"go.opentelemetry.io/otel"

	"github.com/launchdarkly/go-ai-sdk/internal/kitbase"
)

// TestTracerProviderDropsAdkScopeUnderRun checks the provider InitClient
// builds: ADK's own spans started inside a handler run are never exported,
// the same scope outside a run is.
func TestTracerProviderDropsAdkScopeUnderRun(t *testing.T) {
	var mu sync.Mutex
	var bodies []string
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var b []byte
		if zr, err := gzip.NewReader(r.Body); err == nil {
			b, _ = io.ReadAll(zr)
		}
		mu.Lock()
		bodies = append(bodies, string(b))
		mu.Unlock()
		w.WriteHeader(http.StatusOK)
	}))
	t.Cleanup(srv.Close)
	prevTP, prevProp := otel.GetTracerProvider(), otel.GetTextMapPropagator()
	t.Cleanup(func() { otel.SetTracerProvider(prevTP); otel.SetTextMapPropagator(prevProp) })
	withLDFactory(t, func(string) (LDClient, error) { return &fakeLD{}, nil })
	if _, err := InitClient(bg, InitOptions{SDKKey: "k", OTLPEndpoint: srv.URL + "/"}); err != nil {
		t.Fatal(err)
	}
	tr := otel.Tracer(kitbase.AdkScope)
	_, dropped := tr.Start(kitbase.SuppressScope(bg, kitbase.AdkScope), "adk-inside-run")
	dropped.End()
	_, kept := tr.Start(bg, "adk-outside-run")
	kept.End()
	if err := Shutdown(bg); err != nil {
		t.Fatal(err)
	}
	mu.Lock()
	defer mu.Unlock()
	all := strings.Join(bodies, "")
	if strings.Contains(all, "adk-inside-run") {
		t.Error("ADK span started inside a handler run was exported")
	}
	if !strings.Contains(all, "adk-outside-run") {
		t.Error("ADK span outside a handler run should still be exported")
	}
}
