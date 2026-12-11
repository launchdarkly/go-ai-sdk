package langchainmessages

import (
	"context"
	"encoding/json"
	"errors"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"testing"

	"github.com/launchdarkly/go-ai-sdk/aiserver"
	"github.com/launchdarkly/go-ai-sdk/internal/langchainwire"
	"github.com/launchdarkly/go-ai-sdk/llms"
)

// geminiServer answers each request with the next reply, as one SSE event on
// a stream request (a reply that starts with "data: " is sent as is, so it
// can hold several events), and records the request paths and bodies.
type geminiServer struct {
	mu     sync.Mutex
	paths  []string
	bodies []map[string]any
}

func (g *geminiServer) requests() ([]string, []map[string]any) {
	g.mu.Lock()
	defer g.mu.Unlock()
	return g.paths, g.bodies
}

func newGeminiServer(t *testing.T, replies ...string) *geminiServer {
	t.Helper()
	g := &geminiServer{}
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		b, _ := io.ReadAll(r.Body)
		var m map[string]any
		_ = json.Unmarshal(b, &m)
		g.mu.Lock()
		g.paths = append(g.paths, r.URL.Path)
		g.bodies = append(g.bodies, m)
		reply := replies[min(len(g.bodies)-1, len(replies)-1)]
		g.mu.Unlock()
		if strings.HasSuffix(r.URL.Path, ":streamGenerateContent") {
			w.Header().Set("Content-Type", "text/event-stream")
			if !strings.HasPrefix(reply, "data: ") {
				reply = "data: " + strings.ReplaceAll(reply, "\n", "") + "\n\n"
			}
			_, _ = io.WriteString(w, reply)
			return
		}
		w.Header().Set("Content-Type", "application/json")
		_, _ = io.WriteString(w, reply)
	}))
	t.Cleanup(srv.Close)
	t.Setenv("GOOGLE_GEMINI_BASE_URL", srv.URL)
	t.Setenv("GOOGLE_API_KEY", "test")
	return g
}

func geminiCfg(model string) aiserver.AiConfig {
	c := instr("base")
	c.Provider.Name = "Gemini"
	c.Model.Name = model
	return c
}

// run sends req through Invoke or Stream and returns the output text.
func run(t *testing.T, h *aiserver.ProviderHandler, req aiserver.HandlerRequest, stream bool) (string, error) {
	t.Helper()
	if !stream {
		res, err := h.Invoke(bg, req)
		out, _ := res.Output.(string)
		return out, err
	}
	var b strings.Builder
	for ev, err := range h.Stream(bg, req) {
		if err != nil {
			return b.String(), err
		}
		b.WriteString(ev.Text)
	}
	return b.String(), nil
}

// Streaming runs the tool loop on the Gemini API too, and sends the thought
// signature back with the function call on the second turn.
func TestGeminiStreamToolLoop(t *testing.T) {
	g := newGeminiServer(t,
		`{"candidates":[{"content":{"role":"model","parts":[{"functionCall":{"name":"lookup","args":{"q":"x"}},"thoughtSignature":"c2lnLTE="}]},"finishReason":"STOP"}],"usageMetadata":{"promptTokenCount":5,"candidatesTokenCount":2}}`,
		`{"candidates":[{"content":{"role":"model","parts":[{"text":"found it"}]},"finishReason":"STOP"}],"usageMetadata":{"promptTokenCount":9,"candidatesTokenCount":3}}`)
	exp := withTracer(t)
	c := geminiCfg("gemini-x")
	c.Tools = map[string]aiserver.Tool{"lookup": {Name: "lookup", Type: "function", Parameters: map[string]any{"type": "object"}}}
	var got map[string]any
	tools := map[string]aiserver.ToolHandler{"lookup": aiserver.ToolFunc(func(_ context.Context, args map[string]any) (any, error) { got = args; return "result", nil })}
	out, err := run(t, must(newHandler(Options{})), aiserver.HandlerRequest{Config: c, UserInput: "q", ToolHandlers: tools}, true)
	if err != nil {
		t.Fatal(err)
	}
	paths, bodies := g.requests()
	if len(bodies) != 2 || !strings.HasSuffix(paths[1], ":streamGenerateContent") {
		t.Fatalf("requests = %v", paths)
	}
	contents := bodies[1]["contents"].([]any)
	call := contents[1].(map[string]any)["parts"].([]any)[0].(map[string]any)
	resp := contents[2].(map[string]any)["parts"].([]any)[0].(map[string]any)["functionResponse"].(map[string]any)
	if call["thoughtSignature"] != "c2lnLTE=" || resp["name"] != "lookup" || got["q"] != "x" {
		t.Errorf("second request contents = %v (tool args %v)", contents, got)
	}
	if out != "found it" {
		t.Errorf("output = %q", out)
	}
	if chat := spansByName(exp)["chat gemini-x"]; len(chat) != 2 || spanAttrs(chat[1])["gen_ai.provider.name"] != "gcp.gemini" {
		t.Errorf("chat spans = %d", len(chat))
	}
}

// A signed text part split across stream chunks, with the signature on the
// first chunk or on a closing chunk of its own, is sent back on the next turn
// of the tool loop as the one signed part the invoke path sends.
func TestGeminiStreamedTextSignatureMatchesInvoke(t *testing.T) {
	const call = `{"functionCall":{"name":"lookup","args":{}},"thoughtSignature":"c2lnLTI="}`
	chunk := func(parts string) string {
		return "data: " + `{"candidates":[{"content":{"role":"model","parts":[` + parts + `]}}]}` + "\n\n"
	}
	end := "data: " + `{"candidates":[{"content":{"role":"model","parts":[]},"finishReason":"STOP"}],"usageMetadata":{"promptTokenCount":5,"candidatesTokenCount":2}}` + "\n\n"
	final := `{"candidates":[{"content":{"role":"model","parts":[{"text":"done"}]},"finishReason":"STOP"}],"usageMetadata":{"promptTokenCount":9,"candidatesTokenCount":3}}`
	replayed := func(t *testing.T, stream bool, first string) string {
		t.Helper()
		g := newGeminiServer(t, first, final)
		c := geminiCfg("gemini-x")
		c.Tools = map[string]aiserver.Tool{"lookup": {Name: "lookup", Type: "function", Parameters: map[string]any{"type": "object"}}}
		tools := map[string]aiserver.ToolHandler{"lookup": aiserver.ToolFunc(func(context.Context, map[string]any) (any, error) { return "result", nil })}
		if out, err := run(t, must(newHandler(Options{})), aiserver.HandlerRequest{Config: c, UserInput: "q", ToolHandlers: tools}, stream); err != nil || !strings.HasSuffix(out, "done") {
			t.Fatalf("output = %q, err = %v", out, err)
		}
		_, bodies := g.requests()
		if len(bodies) != 2 {
			t.Fatalf("requests = %d", len(bodies))
		}
		got, _ := json.Marshal(bodies[1]["contents"].([]any)[1])
		return string(got)
	}
	want := replayed(t, false, `{"candidates":[{"content":{"role":"model","parts":[{"text":"Hello","thoughtSignature":"c2lnLTE="},`+call+`]},"finishReason":"STOP"}],"usageMetadata":{"promptTokenCount":5,"candidatesTokenCount":2}}`)
	if want != `{"parts":[{"text":"Hello","thoughtSignature":"c2lnLTE="},{"functionCall":{"name":"lookup"},"thoughtSignature":"c2lnLTI="}],"role":"model"}` {
		t.Fatalf("invoke model turn sent back = %s", want)
	}
	for name, first := range map[string]string{
		"signature on the first chunk": chunk(`{"text":"Hel","thoughtSignature":"c2lnLTE="}`) + chunk(`{"text":"lo"}`) + chunk(call) + end,
		"trailing signature chunk":     chunk(`{"text":"Hel"}`) + chunk(`{"text":"lo"}`) + chunk(`{"text":"","thoughtSignature":"c2lnLTE="}`) + chunk(call) + end,
	} {
		t.Run(name, func(t *testing.T) {
			if got := replayed(t, true, first); got != want {
				t.Errorf("stream model turn sent back = %s\nwant the invoke's %s", got, want)
			}
		})
	}
}

// An empty model.name requests the default Gemini model.
func TestGeminiEmptyModelName(t *testing.T) {
	for _, p := range paths {
		g := newGeminiServer(t, geminiJSON)
		withTracer(t)
		if _, err := run(t, must(newHandler(Options{})), aiserver.HandlerRequest{Config: geminiCfg(""), UserInput: "q"}, p.stream); err != nil {
			t.Fatal(err)
		}
		if got, _ := g.requests(); len(got) != 1 || !strings.Contains(got[0], "/models/gemini-2.5-flash:") {
			t.Errorf("%s: path = %v, want model gemini-2.5-flash", p.name, got)
		}
	}
}

// A blocked reply has no parts: the turn ends with empty output and a
// content_filter finish reason on the chat span, on invoke and stream.
func TestGeminiBlockedReply(t *testing.T) {
	for _, reason := range []string{"SAFETY", "RECITATION", "BLOCKLIST", "PROHIBITED_CONTENT", "SPII", "IMAGE_SAFETY"} {
		for _, p := range paths {
			newGeminiServer(t, `{"candidates":[{"content":{"role":"model"},"finishReason":"`+reason+`"}],"usageMetadata":{"promptTokenCount":3}}`)
			exp := withTracer(t)
			out, err := run(t, must(newHandler(Options{})), aiserver.HandlerRequest{Config: geminiCfg("gemini-x"), UserInput: "q"}, p.stream)
			if err != nil {
				t.Fatalf("%s %s: %v", reason, p.name, err)
			}
			chat := spansByName(exp)["chat gemini-x"]
			if out != "" || len(chat) != 1 || spanAttrs(chat[0])["gen_ai.response.finish_reasons"] != `["content_filter"]` {
				t.Errorf("%s %s: output %q, chat spans %d %v", reason, p.name, out, len(chat), chat)
			}
		}
	}
}

// Without GOOGLE_API_KEY or GEMINI_API_KEY the handler fails with an error
// that names both, and its invoke_agent span is an ERROR.
func TestGeminiMissingKey(t *testing.T) {
	t.Setenv("GOOGLE_API_KEY", "")
	t.Setenv("GEMINI_API_KEY", "")
	for _, p := range paths {
		exp := withTracer(t)
		_, err := run(t, must(newHandler(Options{})), aiserver.HandlerRequest{Config: geminiCfg("gemini-x"), UserInput: "q"}, p.stream)
		if !errors.Is(err, llms.ErrMissingGeminiKey) || !strings.Contains(err.Error(), "GOOGLE_API_KEY") || !strings.Contains(err.Error(), "GEMINI_API_KEY") {
			t.Errorf("%s: err = %v", p.name, err)
		}
		var root []string
		for name, spans := range spansByName(exp) {
			if strings.HasPrefix(name, "invoke_agent") {
				for _, s := range spans {
					root = append(root, s.Status().Code.String())
				}
			}
		}
		if len(root) != 1 || root[0] != "Error" {
			t.Errorf("%s: invoke_agent status = %v, want one Error", p.name, root)
		}
	}
}

// Provider names that are not exactly Gemini build the OpenAI model.
func TestGeminiNearMissProvidersFallBackToOpenAI(t *testing.T) {
	t.Setenv("OPENAI_API_KEY", "test")
	for _, name := range []string{"Google", "Google AI", "Vertex", "Azure", ""} {
		c := geminiCfg("m")
		c.Provider.Name = name
		m, err := langchainwire.DefaultModel(bg, c, nil, nil)
		if _, ok := m.(*llms.OpenAI); err != nil || !ok {
			t.Errorf("provider %q: %T %v, want *llms.OpenAI", name, m, err)
		}
	}
}

// Thinking tokens count as output on the chat span, on invoke and on a stream
// whose usage arrives as running totals across chunks.
func TestGeminiThinkingUsageOnTheChatSpan(t *testing.T) {
	final := `{"candidates":[{"content":{"role":"model","parts":[{"text":"lo"}]},"finishReason":"STOP"}],"usageMetadata":{"promptTokenCount":10,"candidatesTokenCount":5,"thoughtsTokenCount":3}}`
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		_, _ = io.Copy(io.Discard, r.Body)
		if strings.HasSuffix(r.URL.Path, ":streamGenerateContent") {
			w.Header().Set("Content-Type", "text/event-stream")
			_, _ = io.WriteString(w, "data: "+`{"candidates":[{"content":{"role":"model","parts":[{"text":"Hel"}]}}],"usageMetadata":{"promptTokenCount":10,"candidatesTokenCount":2,"thoughtsTokenCount":3}}`+"\n\n")
			_, _ = io.WriteString(w, "data: "+final+"\n\n")
			return
		}
		w.Header().Set("Content-Type", "application/json")
		_, _ = io.WriteString(w, strings.Replace(final, `"lo"`, `"Hello"`, 1))
	}))
	t.Cleanup(srv.Close)
	t.Setenv("GOOGLE_GEMINI_BASE_URL", srv.URL)
	t.Setenv("GOOGLE_API_KEY", "test")
	for _, p := range paths {
		exp := withTracer(t)
		out, err := run(t, must(newHandler(Options{})), aiserver.HandlerRequest{Config: geminiCfg("gemini-x"), UserInput: "q"}, p.stream)
		if err != nil || out != "Hello" {
			t.Fatalf("%s: output %q, err %v", p.name, out, err)
		}
		chat := spansByName(exp)["chat gemini-x"]
		if len(chat) != 1 {
			t.Fatalf("%s: chat spans = %d", p.name, len(chat))
		}
		a := spanAttrs(chat[0])
		if a["gen_ai.usage.input_tokens"] != "10" || a["gen_ai.usage.output_tokens"] != "8" || a["gen_ai.usage.total_tokens"] != "18" {
			t.Errorf("%s: chat span usage = in %s, out %s, total %s; want 10, 8, 18", p.name,
				a["gen_ai.usage.input_tokens"], a["gen_ai.usage.output_tokens"], a["gen_ai.usage.total_tokens"])
		}
	}
}
