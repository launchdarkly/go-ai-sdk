package llms

import (
	"context"
	"encoding/base64"
	"encoding/json"
	"errors"
	"reflect"
	"strings"
	"testing"
)

const geminiSignature = "sig-1"

func geminiReply(parts string, finish string) string {
	return `{"candidates":[{"content":{"role":"model","parts":[` + parts + `]},"finishReason":"` + finish + `"}],
"usageMetadata":{"promptTokenCount":10,"candidatesTokenCount":5,"thoughtsTokenCount":3,"cachedContentTokenCount":2,"totalTokenCount":18}}`
}

func newTestGemini(t *testing.T, url string, schema map[string]any) *Gemini {
	t.Helper()
	m, err := NewGemini(GeminiOptions{APIKey: "k", BaseURL: url, JSONSchema: schema})
	if err != nil {
		t.Fatal(err)
	}
	return m
}

func TestGeminiRequest(t *testing.T) {
	f, url := newFake(t, "application/json", geminiReply(`{"text":"done"}`, "STOP"))
	msgs := []MessageContent{
		textParts(ChatMessageTypeSystem, "be ", "brief"),
		{Role: ChatMessageTypeHuman, Parts: []ContentPart{TextContent{Text: "look"}, BinaryContent{MIMEType: "image/png", Data: []byte{1, 2}},
			ImageURLContent{URL: "data:image/jpeg;base64,AAA="}}},
		{Role: ChatMessageTypeAI, Parts: []ContentPart{
			ToolCall{ID: "c1", FunctionCall: &FunctionCall{Name: "lookup", Arguments: `{"q":"x"}`}, Signature: geminiSignature},
			ToolCall{ID: geminiLocalIDPrefix + "1", FunctionCall: &FunctionCall{Name: "other", Arguments: ""}},
		}},
		{Role: ChatMessageTypeTool, Parts: []ContentPart{ToolCallResponse{ToolCallID: "c1", Name: "lookup", Content: `{"found":true}`}}},
		{Role: ChatMessageTypeTool, Parts: []ContentPart{ToolCallResponse{ToolCallID: geminiLocalIDPrefix + "1", Name: "other", Content: "plain"}}},
	}
	_, err := newTestGemini(t, url, nil).GenerateContent(bg, msgs, WithModel("gemini-3.1-pro-preview"), WithTemperature(0), WithTopK(5),
		WithMaxTokens(100), WithStopWords([]string{"END"}),
		WithTools([]Tool{{Type: "function", Function: &FunctionDefinition{Name: "lookup", Description: "d",
			Parameters: map[string]any{"type": "object", "properties": map[string]any{"q": map[string]any{"type": "string"}}}}}}))
	if err != nil {
		t.Fatal(err)
	}
	if !strings.HasSuffix(f.paths[0], "/models/gemini-3.1-pro-preview:generateContent") || f.headers[0].Get("X-Goog-Api-Key") != "k" {
		t.Errorf("path %q key %q", f.paths[0], f.headers[0].Get("X-Goog-Api-Key"))
	}
	b := f.bodies[0]
	// Each system text part is its own instruction part, never joined.
	if sys, _ := json.Marshal(b["systemInstruction"].(map[string]any)["parts"]); string(sys) != `[{"text":"be "},{"text":"brief"}]` {
		t.Errorf("systemInstruction parts = %s", sys)
	}
	gc, _ := b["generationConfig"].(map[string]any)
	// An explicit zero temperature is sent; unset top_p is not.
	if gc["temperature"] != 0.0 || gc["topK"] != 5.0 || gc["maxOutputTokens"] != 100.0 || !reflect.DeepEqual(gc["stopSequences"], []any{"END"}) {
		t.Errorf("generationConfig = %v", gc)
	}
	if _, ok := gc["topP"]; ok {
		t.Error("unset topP was sent")
	}
	decl := b["tools"].([]any)[0].(map[string]any)["functionDeclarations"].([]any)[0].(map[string]any)
	if decl["name"] != "lookup" || decl["parametersJsonSchema"] == nil {
		t.Errorf("function declaration = %v", decl)
	}
	contents := b["contents"].([]any)
	if len(contents) != 3 {
		t.Fatalf("contents = %d, want 3 (both tool results share one user turn)", len(contents))
	}
	user := contents[0].(map[string]any)["parts"].([]any)
	if len(user) != 3 || user[1].(map[string]any)["inlineData"].(map[string]any)["data"] != "AQI=" ||
		user[2].(map[string]any)["inlineData"].(map[string]any)["mimeType"] != "image/jpeg" {
		ub, _ := json.Marshal(user)
		t.Errorf("user parts = %s", ub)
	}
	model := contents[1].(map[string]any)
	calls := model["parts"].([]any)
	first := calls[0].(map[string]any)
	if model["role"] != "model" || first["thoughtSignature"] != base64.StdEncoding.EncodeToString([]byte(geminiSignature)) ||
		first["functionCall"].(map[string]any)["id"] != "c1" || !reflect.DeepEqual(first["functionCall"].(map[string]any)["args"], map[string]any{"q": "x"}) {
		t.Errorf("first model part = %v (the thought signature must be sent back)", first)
	}
	second := calls[1].(map[string]any)["functionCall"].(map[string]any)
	if _, ok := second["id"]; ok {
		t.Errorf("a made-up tool call id was sent: %v", second)
	}
	results := contents[2].(map[string]any)["parts"].([]any)
	r0 := results[0].(map[string]any)["functionResponse"].(map[string]any)
	r1 := results[1].(map[string]any)["functionResponse"].(map[string]any)
	if r0["name"] != "lookup" || !reflect.DeepEqual(r0["response"], map[string]any{"found": true}) ||
		!reflect.DeepEqual(r1["response"], map[string]any{"output": "plain"}) {
		t.Errorf("function responses = %v, %v", r0, r1)
	}
}

func TestGeminiResponse(t *testing.T) {
	sig := base64.StdEncoding.EncodeToString([]byte(geminiSignature))
	_, url := newFake(t, "application/json", geminiReply(
		`{"text":"thinking","thought":true},{"text":"Let me look."},{"functionCall":{"name":"lookup","args":{"z":1,"a":"x"}},"thoughtSignature":"`+sig+`"}`, "STOP"))
	resp, err := newTestGemini(t, url, nil).GenerateContent(bg, []MessageContent{textParts(ChatMessageTypeHuman, "hi")})
	if err != nil {
		t.Fatal(err)
	}
	c := resp.Choices[0]
	if c.Content != "Let me look." || c.StopReason != "STOP" || len(c.ToolCalls) != 1 {
		t.Fatalf("choice = %+v", c)
	}
	tc := c.ToolCalls[0]
	if tc.ID != geminiLocalIDPrefix+"0" || tc.FunctionCall.Arguments != `{"a":"x","z":1}` || tc.Signature != geminiSignature {
		t.Errorf("tool call = %+v", tc)
	}
	if !reflect.DeepEqual(c.Parts, []ContentPart{TextContent{Text: "Let me look."}, tc}) {
		t.Errorf("parts = %+v (thought parts are dropped)", c.Parts)
	}
	want := map[string]any{"PromptTokens": 10, "CompletionTokens": 8, "PromptCachedTokens": 2}
	if !reflect.DeepEqual(c.GenerationInfo, want) {
		t.Errorf("usage = %v, want %v", c.GenerationInfo, want)
	}
}

// A blocked or truncated candidate has no parts, but its finish reason still
// reaches the chat span; a plain empty STOP is still an empty response.
func TestGeminiResponseWithoutParts(t *testing.T) {
	for _, finish := range []string{"SAFETY", "MAX_TOKENS"} {
		_, url := newFake(t, "application/json", geminiReply(``, finish))
		resp, err := newTestGemini(t, url, nil).GenerateContent(bg, []MessageContent{textParts(ChatMessageTypeHuman, "hi")})
		if err != nil {
			t.Fatalf("%s: %v", finish, err)
		}
		if c := resp.Choices[0]; c.StopReason != finish || c.Content != "" || len(c.Parts) != 0 {
			t.Errorf("%s: choice = %+v", finish, c)
		}
	}
	_, url := newFake(t, "application/json", geminiReply(``, "STOP"))
	if _, err := newTestGemini(t, url, nil).GenerateContent(bg, []MessageContent{textParts(ChatMessageTypeHuman, "hi")}); !errors.Is(err, ErrEmptyResponse) {
		t.Fatalf("err = %v, want ErrEmptyResponse", err)
	}
}

func TestGeminiJSONSchema(t *testing.T) {
	schema := map[string]any{"type": "object", "properties": map[string]any{"a": map[string]any{"type": "string"}}}
	f, url := newFake(t, "application/json", geminiReply(`{"text":"{}"}`, "STOP"))
	if _, err := newTestGemini(t, url, schema).GenerateContent(bg, []MessageContent{textParts(ChatMessageTypeHuman, "hi")}); err != nil {
		t.Fatal(err)
	}
	gc := f.bodies[0]["generationConfig"].(map[string]any)
	if gc["responseMimeType"] != "application/json" || !reflect.DeepEqual(gc["responseJsonSchema"], schema) {
		t.Errorf("generationConfig = %v", gc)
	}
}

func TestGeminiStreaming(t *testing.T) {
	body := "data: " + `{"candidates":[{"content":{"role":"model","parts":[{"text":"Hel"}]}}]}` + "\n\n" +
		"data: " + `{"candidates":[{"content":{"role":"model","parts":[{"text":"lo"}]},"finishReason":"STOP"}],"usageMetadata":{"promptTokenCount":4,"candidatesTokenCount":2}}` + "\n\n"
	f, url := newFake(t, "text/event-stream", body)
	var chunks []string
	resp, err := newTestGemini(t, url, nil).GenerateContent(bg, []MessageContent{textParts(ChatMessageTypeHuman, "hi")},
		WithStreamingFunc(func(_ context.Context, c []byte) error { chunks = append(chunks, string(c)); return nil }))
	if err != nil {
		t.Fatal(err)
	}
	if !strings.HasSuffix(f.paths[0], ":streamGenerateContent") {
		t.Errorf("path = %q", f.paths[0])
	}
	if !reflect.DeepEqual(chunks, []string{"Hel", "lo"}) || resp.Choices[0].Content != "Hello" || resp.Choices[0].StopReason != "STOP" {
		t.Errorf("chunks %q response %+v", chunks, resp.Choices[0])
	}
	if !reflect.DeepEqual(resp.Choices[0].Parts, []ContentPart{TextContent{Text: "Hello"}}) {
		t.Errorf("parts = %+v (streamed text is joined)", resp.Choices[0].Parts)
	}
	if resp.Choices[0].GenerationInfo["PromptTokens"] != 4 || resp.Choices[0].GenerationInfo["CompletionTokens"] != 2 {
		t.Errorf("usage = %v", resp.Choices[0].GenerationInfo)
	}
}

func TestGeminiStreamingStops(t *testing.T) {
	body := "data: " + `{"candidates":[{"content":{"role":"model","parts":[{"text":"Hel"}]}}]}` + "\n\n"
	_, url := newFake(t, "text/event-stream", body)
	stop := errors.New("stop")
	_, err := newTestGemini(t, url, nil).GenerateContent(bg, []MessageContent{textParts(ChatMessageTypeHuman, "hi")},
		WithStreamingFunc(func(context.Context, []byte) error { return stop }))
	if !errors.Is(err, stop) {
		t.Errorf("err = %v, want the StreamingFunc error", err)
	}
}

func TestGeminiAPIKey(t *testing.T) {
	unsetenv(t, "GOOGLE_API_KEY")
	unsetenv(t, "GEMINI_API_KEY")
	if _, err := NewGemini(GeminiOptions{}); !errors.Is(err, ErrMissingGeminiKey) {
		t.Errorf("err = %v, want ErrMissingGeminiKey", err)
	}
	t.Setenv("GEMINI_API_KEY", "g")
	f, url := newFake(t, "application/json", geminiReply(`{"text":"hi"}`, "STOP"))
	m, err := NewGemini(GeminiOptions{BaseURL: url})
	if err != nil {
		t.Fatal(err)
	}
	if _, err := m.GenerateContent(bg, []MessageContent{textParts(ChatMessageTypeHuman, "hi")}); err != nil {
		t.Fatal(err)
	}
	if f.headers[0].Get("X-Goog-Api-Key") != "g" {
		t.Errorf("key = %q, want the GEMINI_API_KEY value", f.headers[0].Get("X-Goog-Api-Key"))
	}
	t.Setenv("GOOGLE_API_KEY", "google")
	m, err = NewGemini(GeminiOptions{BaseURL: url})
	if err != nil {
		t.Fatal(err)
	}
	if _, err := m.GenerateContent(bg, []MessageContent{textParts(ChatMessageTypeHuman, "hi")}); err != nil {
		t.Fatal(err)
	}
	if f.headers[1].Get("X-Goog-Api-Key") != "google" {
		t.Errorf("key = %q, want GOOGLE_API_KEY to win", f.headers[1].Get("X-Goog-Api-Key"))
	}
}

func TestGeminiRejectsImageURL(t *testing.T) {
	_, url := newFake(t, "application/json", geminiReply(`{"text":"hi"}`, "STOP"))
	_, err := newTestGemini(t, url, nil).GenerateContent(bg, []MessageContent{{Role: ChatMessageTypeHuman,
		Parts: []ContentPart{ImageURLContent{URL: "https://example.com/a.png"}}}})
	if err == nil || !strings.Contains(err.Error(), "data: URL") {
		t.Errorf("err = %v", err)
	}
}

func TestGeminiStreamingKeepsToolCallSignature(t *testing.T) {
	sig := base64.StdEncoding.EncodeToString([]byte(geminiSignature))
	body := "data: " + `{"candidates":[{"content":{"role":"model","parts":[{"text":"Let me look."}]}}]}` + "\n\n" +
		"data: " + `{"candidates":[{"content":{"role":"model","parts":[{"functionCall":{"id":"c1","name":"lookup","args":{"q":"x"}},"thoughtSignature":"` + sig + `"}]},"finishReason":"STOP"}]}` + "\n\n"
	_, url := newFake(t, "text/event-stream", body)
	resp, err := newTestGemini(t, url, nil).GenerateContent(bg, []MessageContent{textParts(ChatMessageTypeHuman, "hi")},
		WithStreamingFunc(func(context.Context, []byte) error { return nil }))
	if err != nil {
		t.Fatal(err)
	}
	c := resp.Choices[0]
	if len(c.ToolCalls) != 1 || c.ToolCalls[0].ID != "c1" || c.ToolCalls[0].Signature != geminiSignature || c.StopReason != "STOP" {
		t.Errorf("streamed choice = %+v (the next turn needs the signature)", c)
	}
	if len(c.Parts) != 2 {
		t.Errorf("parts = %+v, want the text then the tool call", c.Parts)
	}
}

// Gemini 3 can put a thought signature on a text part, or on a part with no
// text at all (a thought summary or an empty closing part). Each reaches the
// next turn unchanged, and invoke and stream agree.
func TestGeminiTextSignatures(t *testing.T) {
	sig := base64.StdEncoding.EncodeToString([]byte(geminiSignature))
	want := []ContentPart{TextContent{Text: "Hello", Signature: geminiSignature}, TextContent{Signature: "sig-2"}}
	sig2 := base64.StdEncoding.EncodeToString([]byte("sig-2"))

	_, url := newFake(t, "application/json", geminiReply(
		`{"text":"Hello","thoughtSignature":"`+sig+`"},{"text":"","thoughtSignature":"`+sig2+`"}`, "STOP"))
	resp, err := newTestGemini(t, url, nil).GenerateContent(bg, []MessageContent{textParts(ChatMessageTypeHuman, "hi")})
	if err != nil {
		t.Fatal(err)
	}
	if c := resp.Choices[0]; c.Content != "Hello" || !reflect.DeepEqual(c.Parts, want) {
		t.Errorf("invoke parts = %+v", c.Parts)
	}

	body := "data: " + `{"candidates":[{"content":{"role":"model","parts":[{"text":"Hel"}]}}]}` + "\n\n" +
		"data: " + `{"candidates":[{"content":{"role":"model","parts":[{"text":"lo","thoughtSignature":"` + sig + `"}]}}]}` + "\n\n" +
		"data: " + `{"candidates":[{"content":{"role":"model","parts":[{"text":"","thoughtSignature":"` + sig2 + `"}]},"finishReason":"STOP"}]}` + "\n\n"
	_, url = newFake(t, "text/event-stream", body)
	resp, err = newTestGemini(t, url, nil).GenerateContent(bg, []MessageContent{textParts(ChatMessageTypeHuman, "hi")},
		WithStreamingFunc(func(context.Context, []byte) error { return nil }))
	if err != nil {
		t.Fatal(err)
	}
	if c := resp.Choices[0]; c.Content != "Hello" || !reflect.DeepEqual(c.Parts, want) {
		t.Errorf("stream parts = %+v", c.Parts)
	}

	f, url := newFake(t, "application/json", geminiReply(`{"text":"ok"}`, "STOP"))
	history := []MessageContent{textParts(ChatMessageTypeHuman, "hi"), {Role: ChatMessageTypeAI, Parts: want}, textParts(ChatMessageTypeHuman, "more")}
	if _, err := newTestGemini(t, url, nil).GenerateContent(bg, history); err != nil {
		t.Fatal(err)
	}
	got, _ := json.Marshal(f.bodies[0]["contents"].([]any)[1])
	if !strings.Contains(string(got), `{"text":"Hello","thoughtSignature":"`+sig+`"}`) || !strings.Contains(string(got), `{"thoughtSignature":"`+sig2+`"}`) {
		t.Errorf("model turn sent back = %s", got)
	}
}

// A signed text part can arrive split across stream chunks with the
// signature on the first chunk, or as text followed by a chunk holding only
// the signature. Either way the stream builds the one signed part an invoke
// returns, and the turn is sent back the same way.
func TestGeminiStreamedTextSignatureOrderings(t *testing.T) {
	sig := base64.StdEncoding.EncodeToString([]byte(geminiSignature))
	want := []ContentPart{TextContent{Text: "Hello", Signature: geminiSignature}}
	chunk := func(part string) string {
		return "data: " + `{"candidates":[{"content":{"role":"model","parts":[` + part + `]}}]}` + "\n\n"
	}
	end := "data: " + `{"candidates":[{"content":{"role":"model","parts":[]},"finishReason":"STOP"}]}` + "\n\n"

	_, url := newFake(t, "application/json", geminiReply(`{"text":"Hello","thoughtSignature":"`+sig+`"}`, "STOP"))
	resp, err := newTestGemini(t, url, nil).GenerateContent(bg, []MessageContent{textParts(ChatMessageTypeHuman, "hi")})
	if err != nil {
		t.Fatal(err)
	}
	if c := resp.Choices[0]; !reflect.DeepEqual(c.Parts, want) {
		t.Fatalf("invoke parts = %+v", c.Parts)
	}
	for name, body := range map[string]string{
		"signature on the first chunk": chunk(`{"text":"Hel","thoughtSignature":"`+sig+`"}`) + chunk(`{"text":"lo"}`) + end,
		"trailing signature chunk":     chunk(`{"text":"Hel"}`) + chunk(`{"text":"lo"}`) + chunk(`{"text":"","thoughtSignature":"`+sig+`"}`) + end,
	} {
		t.Run(name, func(t *testing.T) {
			_, url := newFake(t, "text/event-stream", body)
			resp, err := newTestGemini(t, url, nil).GenerateContent(bg, []MessageContent{textParts(ChatMessageTypeHuman, "hi")},
				WithStreamingFunc(func(context.Context, []byte) error { return nil }))
			if err != nil {
				t.Fatal(err)
			}
			c := resp.Choices[0]
			if c.Content != "Hello" || !reflect.DeepEqual(c.Parts, want) {
				t.Fatalf("stream parts = %+v, want the invoke's %+v", c.Parts, want)
			}
			f, url := newFake(t, "application/json", geminiReply(`{"text":"ok"}`, "STOP"))
			history := []MessageContent{textParts(ChatMessageTypeHuman, "hi"), {Role: ChatMessageTypeAI, Parts: c.Parts}, textParts(ChatMessageTypeHuman, "more")}
			if _, err := newTestGemini(t, url, nil).GenerateContent(bg, history); err != nil {
				t.Fatal(err)
			}
			got, _ := json.Marshal(f.bodies[0]["contents"].([]any)[1])
			if string(got) != `{"parts":[{"text":"Hello","thoughtSignature":"`+sig+`"}],"role":"model"}` {
				t.Errorf("model turn sent back = %s", got)
			}
		})
	}

	// Parts that arrive together in one chunk stay separate, as in an invoke.
	sig2 := base64.StdEncoding.EncodeToString([]byte("sig-2"))
	for name, tc := range map[string]struct {
		parts string
		want  []ContentPart
	}{
		"signed then unsigned": {`{"text":"Hello","thoughtSignature":"` + sig + `"},{"text":" there"}`,
			[]ContentPart{TextContent{Text: "Hello", Signature: geminiSignature}, TextContent{Text: " there"}}},
		"text then signature": {`{"text":"Hello"},{"text":"","thoughtSignature":"` + sig2 + `"}`,
			[]ContentPart{TextContent{Text: "Hello"}, TextContent{Signature: "sig-2"}}},
	} {
		t.Run("one chunk, "+name, func(t *testing.T) {
			_, url := newFake(t, "application/json", geminiReply(tc.parts, "STOP"))
			resp, err := newTestGemini(t, url, nil).GenerateContent(bg, []MessageContent{textParts(ChatMessageTypeHuman, "hi")})
			if err != nil {
				t.Fatal(err)
			}
			if c := resp.Choices[0]; !reflect.DeepEqual(c.Parts, tc.want) {
				t.Fatalf("invoke parts = %+v", c.Parts)
			}
			_, url = newFake(t, "text/event-stream", chunk(tc.parts)+end)
			resp, err = newTestGemini(t, url, nil).GenerateContent(bg, []MessageContent{textParts(ChatMessageTypeHuman, "hi")},
				WithStreamingFunc(func(context.Context, []byte) error { return nil }))
			if err != nil {
				t.Fatal(err)
			}
			if c := resp.Choices[0]; !reflect.DeepEqual(c.Parts, tc.want) {
				t.Errorf("stream parts = %+v, want the invoke's %+v", c.Parts, tc.want)
			}
		})
	}

	// Two different signatures are two parts, as an invoke returns them.
	body := chunk(`{"text":"Hel","thoughtSignature":"`+sig+`"}`) + chunk(`{"text":"lo","thoughtSignature":"`+sig2+`"}`) + end
	_, url = newFake(t, "text/event-stream", body)
	resp, err = newTestGemini(t, url, nil).GenerateContent(bg, []MessageContent{textParts(ChatMessageTypeHuman, "hi")},
		WithStreamingFunc(func(context.Context, []byte) error { return nil }))
	if err != nil {
		t.Fatal(err)
	}
	if c := resp.Choices[0]; !reflect.DeepEqual(c.Parts, []ContentPart{TextContent{Text: "Hel", Signature: geminiSignature}, TextContent{Text: "lo", Signature: "sig-2"}}) {
		t.Errorf("stream parts = %+v, want two signed parts", c.Parts)
	}
}

// A thought summary carries no text into the reply, but its signature does.
func TestGeminiThoughtSignature(t *testing.T) {
	sig := base64.StdEncoding.EncodeToString([]byte(geminiSignature))
	_, url := newFake(t, "application/json", geminiReply(`{"text":"pondering","thought":true,"thoughtSignature":"`+sig+`"},{"text":"done"}`, "STOP"))
	resp, err := newTestGemini(t, url, nil).GenerateContent(bg, []MessageContent{textParts(ChatMessageTypeHuman, "hi")})
	if err != nil {
		t.Fatal(err)
	}
	want := []ContentPart{TextContent{Signature: geminiSignature}, TextContent{Text: "done"}}
	if c := resp.Choices[0]; c.Content != "done" || !reflect.DeepEqual(c.Parts, want) {
		t.Errorf("parts = %+v", c.Parts)
	}
}

// A reply with only a signature and STOP is still empty.
func TestGeminiSignatureOnlyReplyIsEmpty(t *testing.T) {
	sig := base64.StdEncoding.EncodeToString([]byte(geminiSignature))
	_, url := newFake(t, "application/json", geminiReply(`{"text":"","thoughtSignature":"`+sig+`"}`, "STOP"))
	if _, err := newTestGemini(t, url, nil).GenerateContent(bg, []MessageContent{textParts(ChatMessageTypeHuman, "hi")}); !errors.Is(err, ErrEmptyResponse) {
		t.Fatalf("err = %v, want ErrEmptyResponse", err)
	}
}

// Thinking tokens count as output, tool-use prompt tokens as input, and a
// cached count above the prompt count is dropped, as langchain-google-genai
// counts them.
func TestGeminiUsage(t *testing.T) {
	for name, tc := range map[string]struct {
		usage string
		want  map[string]any
	}{
		"thinking": {`{"promptTokenCount":10,"toolUsePromptTokenCount":4,"candidatesTokenCount":5,"thoughtsTokenCount":3,"cachedContentTokenCount":2}`,
			map[string]any{"PromptTokens": 14, "CompletionTokens": 8, "PromptCachedTokens": 2}},
		"cache above prompt": {`{"promptTokenCount":10,"candidatesTokenCount":5,"cachedContentTokenCount":40}`,
			map[string]any{"PromptTokens": 10, "CompletionTokens": 5, "PromptCachedTokens": 0}},
	} {
		t.Run(name, func(t *testing.T) {
			_, url := newFake(t, "application/json", `{"candidates":[{"content":{"role":"model","parts":[{"text":"ok"}]},"finishReason":"STOP"}],"usageMetadata":`+tc.usage+`}`)
			resp, err := newTestGemini(t, url, nil).GenerateContent(bg, []MessageContent{textParts(ChatMessageTypeHuman, "hi")})
			if err != nil {
				t.Fatal(err)
			}
			if got := resp.Choices[0].GenerationInfo; !reflect.DeepEqual(got, tc.want) {
				t.Errorf("usage = %v, want %v", got, tc.want)
			}
		})
	}
}

func TestGeminiThinkingAndMediaResolution(t *testing.T) {
	for name, tc := range map[string]struct {
		opts []CallOption
		want string
	}{
		"level":            {[]CallOption{WithThinkingLevel("low")}, `{"thinkingLevel":"LOW"}`},
		"budget":           {[]CallOption{WithThinkingBudget(-1)}, `{"thinkingBudget":-1}`},
		"budget off":       {[]CallOption{WithThinkingBudget(0)}, `{"thinkingBudget":0}`},
		"level wins":       {[]CallOption{WithThinkingBudget(512), WithThinkingLevel("HIGH")}, `{"thinkingLevel":"HIGH"}`},
		"neither is unset": {nil, `null`},
	} {
		t.Run(name, func(t *testing.T) {
			f, url := newFake(t, "application/json", geminiReply(`{"text":"ok"}`, "STOP"))
			if _, err := newTestGemini(t, url, nil).GenerateContent(bg, []MessageContent{textParts(ChatMessageTypeHuman, "hi")}, tc.opts...); err != nil {
				t.Fatal(err)
			}
			gc, _ := f.bodies[0]["generationConfig"].(map[string]any)
			if got, _ := json.Marshal(gc["thinkingConfig"]); string(got) != tc.want {
				t.Errorf("thinkingConfig = %s, want %s (never includeThoughts)", got, tc.want)
			}
		})
	}
	f, url := newFake(t, "application/json", geminiReply(`{"text":"ok"}`, "STOP"))
	if _, err := newTestGemini(t, url, nil).GenerateContent(bg, []MessageContent{textParts(ChatMessageTypeHuman, "hi")}, WithMediaResolution("media_resolution_low")); err != nil {
		t.Fatal(err)
	}
	if gc, _ := f.bodies[0]["generationConfig"].(map[string]any); gc["mediaResolution"] != "MEDIA_RESOLUTION_LOW" {
		t.Errorf("mediaResolution = %v", gc["mediaResolution"])
	}
}

// Gemini streams a running usage total on each chunk, so the stream reads the
// last one: a streamed turn reports the same usage as the same turn through
// invoke, thinking tokens included.
func TestGeminiStreamedUsageMatchesInvoke(t *testing.T) {
	usage := `{"promptTokenCount":10,"candidatesTokenCount":5,"thoughtsTokenCount":3}`
	_, url := newFake(t, "application/json", `{"candidates":[{"content":{"role":"model","parts":[{"text":"Hello"}]},"finishReason":"STOP"}],"usageMetadata":`+usage+`}`)
	invoked, err := newTestGemini(t, url, nil).GenerateContent(bg, []MessageContent{textParts(ChatMessageTypeHuman, "hi")})
	if err != nil {
		t.Fatal(err)
	}
	body := "data: " + `{"candidates":[{"content":{"role":"model","parts":[{"text":"Hel"}]}}],"usageMetadata":{"promptTokenCount":10,"candidatesTokenCount":2,"thoughtsTokenCount":3}}` + "\n\n" +
		"data: " + `{"candidates":[{"content":{"role":"model","parts":[{"text":"lo"}]},"finishReason":"STOP"}],"usageMetadata":` + usage + `}` + "\n\n"
	_, url = newFake(t, "text/event-stream", body)
	streamed, err := newTestGemini(t, url, nil).GenerateContent(bg, []MessageContent{textParts(ChatMessageTypeHuman, "hi")},
		WithStreamingFunc(func(context.Context, []byte) error { return nil }))
	if err != nil {
		t.Fatal(err)
	}
	want := map[string]any{"PromptTokens": 10, "CompletionTokens": 8, "PromptCachedTokens": 0}
	if !reflect.DeepEqual(invoked.Choices[0].GenerationInfo, want) || !reflect.DeepEqual(streamed.Choices[0].GenerationInfo, want) {
		t.Errorf("invoke usage %v, stream usage %v, want %v", invoked.Choices[0].GenerationInfo, streamed.Choices[0].GenerationInfo, want)
	}
}

// A streamed blocked reply has no parts, and its finish reason still comes
// back with empty content.
func TestGeminiStreamingWithoutParts(t *testing.T) {
	_, url := newFake(t, "text/event-stream", "data: "+`{"candidates":[{"content":{"role":"model"},"finishReason":"SAFETY"}]}`+"\n\n")
	var chunks int
	resp, err := newTestGemini(t, url, nil).GenerateContent(bg, []MessageContent{textParts(ChatMessageTypeHuman, "hi")},
		WithStreamingFunc(func(context.Context, []byte) error { chunks++; return nil }))
	if err != nil {
		t.Fatal(err)
	}
	if c := resp.Choices[0]; c.StopReason != "SAFETY" || c.Content != "" || len(c.Parts) != 0 || chunks != 0 {
		t.Errorf("choice = %+v, chunks %d", c, chunks)
	}
}

// Each text part of a system message is its own instruction part, and an
// empty one is left out.
func TestGeminiSystemMessageParts(t *testing.T) {
	f, url := newFake(t, "application/json", geminiReply(`{"text":"ok"}`, "STOP"))
	system := MessageContent{Role: ChatMessageTypeSystem, Parts: []ContentPart{TextContent{Text: "one"}, TextContent{Text: ""}, TextContent{Text: "two"}}}
	if _, err := newTestGemini(t, url, nil).GenerateContent(bg, []MessageContent{system, textParts(ChatMessageTypeHuman, "hi")}); err != nil {
		t.Fatal(err)
	}
	want := map[string]any{"parts": []any{map[string]any{"text": "one"}, map[string]any{"text": "two"}}}
	if got, _ := f.bodies[0]["systemInstruction"].(map[string]any); !reflect.DeepEqual(got["parts"], want["parts"]) {
		t.Errorf("systemInstruction = %v, want %v", got, want)
	}
}
