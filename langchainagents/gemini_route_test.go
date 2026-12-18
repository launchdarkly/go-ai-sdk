package langchainagents

import (
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"reflect"
	"strings"
	"sync"
	"testing"

	sdktrace "go.opentelemetry.io/otel/sdk/trace"

	"github.com/launchdarkly/go-ai-sdk/aiserver"
)

const geminiOK = `{"candidates":[{"content":{"role":"model","parts":[{"text":"ok"}]},"finishReason":"STOP"}],"usageMetadata":{"promptTokenCount":1,"candidatesTokenCount":1}}`

// geminiOnly are keys only the Gemini route reads, with the generationConfig
// they become.
var geminiOnly = []struct{ params, want map[string]any }{
	{map[string]any{"max_tokens": 10.0, "max_output_tokens": 77.0, "thinking_budget": 512.0, "media_resolution": "media_resolution_low"},
		map[string]any{"maxOutputTokens": 77.0, "thinkingConfig": map[string]any{"thinkingBudget": 512.0}, "mediaResolution": "MEDIA_RESOLUTION_LOW"}},
	{map[string]any{"thinking_level": "high", "thinking_budget": 512.0},
		map[string]any{"thinkingConfig": map[string]any{"thinkingLevel": "HIGH"}}},
}

// fakeGemini points the built-in Gemini model at a server that answers "ok"
// and returns the generationConfig of every request it got.
func fakeGemini(t *testing.T) func() []map[string]any {
	t.Helper()
	var mu sync.Mutex
	var configs []map[string]any
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		b, _ := io.ReadAll(r.Body)
		var body map[string]any
		_ = json.Unmarshal(b, &body)
		gc, _ := body["generationConfig"].(map[string]any)
		mu.Lock()
		configs = append(configs, gc)
		mu.Unlock()
		if strings.HasSuffix(r.URL.Path, ":streamGenerateContent") {
			w.Header().Set("Content-Type", "text/event-stream")
			_, _ = io.WriteString(w, "data: "+geminiOK+"\n\n")
			return
		}
		w.Header().Set("Content-Type", "application/json")
		_, _ = io.WriteString(w, geminiOK)
	}))
	t.Cleanup(srv.Close)
	t.Setenv("GOOGLE_GEMINI_BASE_URL", srv.URL)
	t.Setenv("GOOGLE_API_KEY", "test")
	return func() []map[string]any { mu.Lock(); defer mu.Unlock(); return configs }
}

func wantGeminiSpans(t *testing.T, spans []sdktrace.ReadOnlySpan) {
	t.Helper()
	if len(spans) == 0 {
		t.Fatal("no spans")
	}
	for _, s := range spans {
		if a := spanAttrs(s); a["gen_ai.provider.name"] != "gcp.gemini" {
			t.Errorf("%s gen_ai.provider.name = %q, want gcp.gemini", s.Name(), a["gen_ai.provider.name"])
		}
	}
}

// The handler sends the Gemini-only keys on the built-in Gemini model, on
// invoke and stream, and writes gcp.gemini on its spans.
func TestHandlerGeminiOnlyParameters(t *testing.T) {
	for _, tc := range geminiOnly {
		for _, stream := range []bool{false, true} {
			testHandlerGeminiOnly(t, tc.params, tc.want, stream)
		}
	}
}

func testHandlerGeminiOnly(t *testing.T, params, want map[string]any, stream bool) {
	t.Helper()
	{
		configs := fakeGemini(t)
		exp := withTracer(t)
		c := instr("sys")
		c.Provider.Name = "Gemini"
		c.Model = aiserver.Model{Name: "gemini-x", Parameters: params}
		req := aiserver.HandlerRequest{Config: c, UserInput: "q"}
		h := newHandler(Options{})
		var err error
		if stream {
			_, err = collect(t, h, req)
		} else {
			_, err = h.Invoke(bg, req)
		}
		if err != nil {
			t.Fatal(err)
		}
		if got := configs(); len(got) != 1 || !reflect.DeepEqual(got[0], want) {
			t.Errorf("stream=%v generationConfig = %v, want %v", stream, got, want)
		}
		wantGeminiSpans(t, exp.GetSpans().Snapshots())
	}
}

// A Gemini graph node without a ModelFactory sends the Gemini-only keys on
// the built-in Gemini model and writes gcp.gemini on its spans.
func TestToLangGraphGeminiOnlyParameters(t *testing.T) {
	for _, tc := range geminiOnly {
		testToLangGraphGeminiOnly(t, tc.params, tc.want)
	}
}

func testToLangGraphGeminiOnly(t *testing.T, params, want map[string]any) {
	t.Helper()
	solo := node("Solo", "gemini-x")
	solo["provider"] = map[string]any{"name": "Gemini"}
	solo["model"] = map[string]any{"name": "gemini-x", "parameters": params}
	exp := installClient(t, &fakeLD{variations: map[string]map[string]any{"g": graphFlag("solo", nil), "solo": solo}})
	configs := fakeGemini(t)
	res, err := must(ToLangGraph(resolve("g"), &NativeGraphOptions{})).Invoke(bg, "q")
	if err != nil {
		t.Fatal(err)
	}
	if res.Response != "ok" {
		t.Errorf("response = %q", res.Response)
	}
	if got := configs(); len(got) != 1 || !reflect.DeepEqual(got[0], want) {
		t.Errorf("generationConfig = %v, want %v", got, want)
	}
	var nodeSpans []sdktrace.ReadOnlySpan
	for _, s := range exp.GetSpans().Snapshots() {
		if _, ok := spanAttrs(s)["gen_ai.provider.name"]; ok {
			nodeSpans = append(nodeSpans, s)
		}
	}
	wantGeminiSpans(t, nodeSpans)
}
