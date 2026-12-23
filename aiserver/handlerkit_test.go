package aiserver

import (
	"context"
	"errors"
	"fmt"
	"reflect"
	"testing"

	"go.opentelemetry.io/otel"
	"go.opentelemetry.io/otel/codes"
	sdktrace "go.opentelemetry.io/otel/sdk/trace"
	"go.opentelemetry.io/otel/sdk/trace/tracetest"
	"go.opentelemetry.io/otel/trace/noop"

	"github.com/launchdarkly/go-ai-sdk/internal/kitbase"
)

func roleTexts(p prompt) []string {
	var out []string
	for _, t := range p.Turns {
		out = append(out, t.Role+":"+kitContentText(t))
	}
	return out
}

func TestComposePrompt(t *testing.T) {
	img := Message{Role: "user", Blocks: []ContentBlock{{Type: "image", Source: &ImageSource{Type: "url", URL: "u"}}}}
	cases := []struct {
		name       string
		cfg        AiConfig
		mode       Mode
		input      string
		history    []Message
		wantSystem string
		wantTurns  []string
	}{
		{"instructions, input appended", AiConfig{Instructions: "Hi {{n}} {{missing}}"}, ModeMessages, "q", nil, "Hi Al {{missing}}", []string{"user:q"}},
		{"instructions, empty input still appended", AiConfig{Instructions: "s"}, ModeMessages, "", nil, "s", []string{"user:"}},
		{"messages ending user: not appended", AiConfig{Messages: []Message{{Role: "system", Text: "sys {{n}}"}, {Role: "user", Text: "u {{n}}"}}}, ModeMessages, "q", nil, "sys Al", []string{"user:u Al"}},
		{"messages ending assistant: appended", AiConfig{Messages: []Message{{Role: "assistant", Text: "a"}}}, ModeMessages, "q", nil, "", []string{"assistant:a", "user:q"}},
		{"both present, messages mode: messages win", AiConfig{Instructions: "I", Messages: []Message{{Role: "system", Text: "M"}, {Role: "assistant", Text: "a"}}}, ModeMessages, "q", nil, "M", []string{"assistant:a", "user:q"}},
		{"both present, agent mode: instructions win", AiConfig{Instructions: "I", Messages: []Message{{Role: "system", Text: "M"}}}, ModeAgent, "q", nil, "I", []string{"user:q"}},
		{"history between config and input, system filtered", AiConfig{Messages: []Message{{Role: "assistant", Text: "a"}}}, ModeMessages, "q", []Message{{Role: "system", Text: "x"}, {Role: "user", Text: "h"}}, "", []string{"assistant:a", "user:h", "user:q"}},
		{"history ending user, empty input: not appended", AiConfig{Instructions: "s"}, ModeMessages, "", []Message{img}, "s", []string{"user:"}},
		{"image-only history + question: both", AiConfig{Instructions: "s"}, ModeAgent, "what colour?", []Message{img}, "s", []string{"user:", "user:what colour?"}},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			p := kitComposePrompt(HandlerRequest{Config: c.cfg, UserInput: c.input, History: c.history, Variables: map[string]any{"n": "Al"}}, c.mode)
			if p.System != c.wantSystem || !reflect.DeepEqual(roleTexts(p), c.wantTurns) {
				t.Errorf("got system=%q turns=%v", p.System, roleTexts(p))
			}
		})
	}
	// Empty history behaves exactly like no history.
	cfg := AiConfig{Messages: []Message{{Role: "user", Text: "u"}}}
	if a, b := kitComposePrompt(HandlerRequest{Config: cfg, UserInput: "q"}, ModeMessages), kitComposePrompt(HandlerRequest{Config: cfg, UserInput: "q", History: []Message{}}, ModeMessages); !reflect.DeepEqual(a, b) {
		t.Errorf("empty history changed prompt: %v vs %v", a, b)
	}
	// Multimodal history keeps its blocks.
	p := kitComposePrompt(HandlerRequest{Config: AiConfig{Instructions: "s"}, History: []Message{img}, UserInput: "q"}, ModeMessages)
	if p.Turns[0].Blocks == nil || p.Turns[0].Blocks[0].Source.URL != "u" {
		t.Error("image block lost")
	}
}

func TestWithOutputFormat(t *testing.T) {
	if got := kitbase.WithOutputFormat("base", nil); got != "base" {
		t.Errorf("no schema changed system: %q", got)
	}
	if got := kitbase.WithOutputFormat("base", map[string]any{"type": "object"}); got != "base\n\nRespond with valid JSON matching this schema:\n{\"type\":\"object\"}" {
		t.Errorf("got %q", got)
	}
}

// TestHandlerRunWithoutTracerProvider: with no tracer provider installed, OTel
// hands out no-op span values that cannot be map keys or compared with ==.
// A handler must still run, end its spans and fail cleanly.
func TestHandlerRunWithoutTracerProvider(t *testing.T) {
	prev := otel.GetTracerProvider()
	otel.SetTracerProvider(noop.NewTracerProvider())
	t.Cleanup(func() { otel.SetTracerProvider(prev) })
	req := HandlerRequest{Config: AiConfig{Model: Model{Name: "m"}}}
	for _, fail := range []bool{false, true} {
		r := kitStartHandlerRun(context.Background(), kitbase.HandlerSpanOptions{Tracer: kitbase.TracerPrefix + "/t", Name: "x", System: "s"}, req, prompt{})
		chat := r.StartChat("m")
		r.EndChat(chat, "m", kitbase.SpanUsage{Input: 1}, "stop")
		tool := r.StartTool("t", "id")
		if fail {
			r.Fail(errors.New("boom"))
			continue
		}
		r.EndTool(tool, nil)
		r.Finish("m", "out")
	}
	r := kitStartHandlerRun(context.Background(), kitbase.HandlerSpanOptions{Tracer: kitbase.TracerPrefix + "/t", Name: "x"}, req, prompt{})
	r.StartChat("m")
	r.Abandon()
}

// TestHandlerRunContentEvents pins the content carriers: the prompt event
// holds the system prompt and user input, the completion event the output,
// and the OpenLLMetry indexed attributes mirror both.
func TestHandlerRunContentEvents(t *testing.T) {
	exp := tracetest.NewInMemoryExporter()
	prev := otel.GetTracerProvider()
	otel.SetTracerProvider(sdktrace.NewTracerProvider(sdktrace.WithSyncer(exp)))
	t.Cleanup(func() { otel.SetTracerProvider(prev) })

	p := prompt{System: "Be terse", Turns: []Message{{Role: "user", Text: "what is a flag?"}}}
	r := kitStartHandlerRun(context.Background(), kitbase.HandlerSpanOptions{Tracer: kitbase.TracerPrefix + "/t", Name: "x", System: "s", RequestModel: "m"},
		HandlerRequest{}, p)
	r.Finish("m", "a toggle")

	span := exp.GetSpans().Snapshots()[0]
	events := map[string]string{}
	for _, e := range span.Events() {
		for _, a := range e.Attributes {
			events[e.Name+"/"+string(a.Key)] = a.Value.AsString()
		}
	}
	if got := events["gen_ai.content.prompt/gen_ai.prompt"]; got != "system: Be terse\nuser: what is a flag?" {
		t.Errorf("prompt event = %q", got)
	}
	if got := events["gen_ai.content.completion/gen_ai.completion"]; got != "a toggle" {
		t.Errorf("completion event = %q", got)
	}
	attrs := map[string]string{}
	for _, a := range span.Attributes() {
		attrs[string(a.Key)] = a.Value.Emit()
	}
	for k, want := range map[string]string{
		"gen_ai.prompt.0.role": "system", "gen_ai.prompt.0.content": "Be terse",
		"gen_ai.prompt.1.role": "user", "gen_ai.prompt.1.content": "what is a flag?",
		"gen_ai.completion.0.role": "assistant", "gen_ai.completion.0.content": "a toggle",
	} {
		if attrs[k] != want {
			t.Errorf("%s = %q, want %q", k, attrs[k], want)
		}
	}
}

// TestHandlerRunSpanTree pins the kit's span tree: chat and tool spans
// are siblings under the root, every span ends with the right status on
// success, failure and abandonment, and the root carries run usage.
func TestHandlerRunSpanTree(t *testing.T) {
	exp := withSpans(t)
	opts := kitbase.HandlerSpanOptions{Tracer: kitbase.TracerPrefix + "/t", Name: "invoke_agent", System: "anthropic", RequestModel: "m"}
	req := HandlerRequest{Variables: map[string]any{kitbase.VarLD: TrackData{ConfigKey: "cfg", VariationKey: "v", RunID: "r"}}}
	byName := func() map[string]tracetest.SpanStub {
		out := map[string]tracetest.SpanStub{}
		for _, s := range exp.GetSpans() {
			out[s.Name] = s
		}
		return out
	}
	attr := func(s tracetest.SpanStub, k string) string {
		for _, a := range s.Attributes {
			if string(a.Key) == k {
				return a.Value.Emit()
			}
		}
		return ""
	}

	r := kitStartHandlerRun(bg, opts, req, prompt{})
	chat := r.StartChat("")
	r.EndChat(chat, "m-resp", kitbase.SpanUsage{Input: 3, Output: 2}, "tool_use")
	tool := r.StartTool("lookup", "call-1")
	r.EndTool(tool, nil)
	r.EndChat(r.StartChat("m"), "", kitbase.SpanUsage{Input: 1, Output: 1}, "")
	r.Finish("m-resp", "done")
	s := byName()
	root := s["invoke_agent"]
	if len(exp.GetSpans()) != 4 {
		t.Fatalf("spans = %d, want root + 2 chat + 1 tool", len(exp.GetSpans()))
	}
	for _, c := range exp.GetSpans() {
		if c.Name == root.Name {
			continue
		}
		if c.Parent.SpanID() != root.SpanContext.SpanID() || c.Status.Code != codes.Ok || c.EndTime.IsZero() {
			t.Errorf("%s: parent=%v status=%v", c.Name, c.Parent.SpanID(), c.Status.Code)
		}
		if attr(c, "launchdarkly.config.key") != "" {
			t.Errorf("%s carries LD config attributes; only the root may", c.Name)
		}
	}
	for k, want := range map[string]string{
		"gen_ai.system": "anthropic", "gen_ai.provider.name": "anthropic", "gen_ai.operation.name": "invoke_agent",
		"gen_ai.request.model": "m", "gen_ai.response.model": "m-resp",
		"gen_ai.usage.input_tokens": "4", "gen_ai.usage.output_tokens": "3", "gen_ai.usage.total_tokens": "7",
		"gen_ai.usage.prompt_tokens": "4", "gen_ai.usage.completion_tokens": "3",
		"launchdarkly.operation.type": "gen_ai", "launchdarkly.config.key": "cfg",
		"launchdarkly.variation.key": "v", "launchdarkly.run.id": "r",
	} {
		if got := attr(root, k); got != want {
			t.Errorf("root %s = %q, want %q", k, got, want)
		}
	}
	if root.Status.Code != codes.Ok {
		t.Errorf("root status = %v", root.Status.Code)
	}
	if c := s["execute_tool lookup"]; attr(c, "gen_ai.tool.name") != "lookup" || attr(c, "gen_ai.tool.call.id") != "call-1" || attr(c, "gen_ai.operation.name") != "execute_tool" {
		t.Errorf("tool span attributes = %v", c.Attributes)
	}
	if c := s["chat m"]; attr(c, "gen_ai.usage.input_tokens") == "" || attr(c, "gen_ai.operation.name") != "chat" {
		t.Errorf("chat span attributes = %v", c.Attributes)
	}

	// Failure: every open span and the root end ERROR; usage reported so far survives.
	exp.Reset()
	r = kitStartHandlerRun(bg, opts, req, prompt{})
	r.AddUsage(kitbase.SpanUsage{Input: 5})
	r.StartChat("m")
	r.StartTool("lookup", "call-2")
	r.Fail(errors.New("provider down"))
	for _, c := range exp.GetSpans() {
		if c.Status.Code != codes.Error || c.EndTime.IsZero() {
			t.Errorf("failed run: %s status=%v ended=%v", c.Name, c.Status.Code, !c.EndTime.IsZero())
		}
	}
	if got := attr(byName()["invoke_agent"], "gen_ai.usage.input_tokens"); got != "5" || len(exp.GetSpans()) != 3 {
		t.Errorf("failed root input tokens = %q, spans = %d", got, len(exp.GetSpans()))
	}

	// Abandonment of a directly called handler: every open span ends ERROR
	// as a cancellation, with the abandoned flag.
	exp.Reset()
	r = kitStartHandlerRun(bg, opts, req, prompt{})
	r.StartChat("m")
	r.Abandon()
	r.Fail(errors.New("late")) // ends nothing twice
	if len(exp.GetSpans()) != 2 {
		t.Fatalf("abandoned spans = %d", len(exp.GetSpans()))
	}
	for _, c := range exp.GetSpans() {
		if c.Status.Code != codes.Error || attr(c, "launchdarkly.stream.abandoned") != "true" ||
			attr(c, "error.type") != "cancelled" || attr(c, "launchdarkly.run.cancelled") != "true" {
			t.Errorf("abandoned: %s status=%v", c.Name, c.Status.Code)
		}
	}

	// Abandonment in a judge: every open span ends UNSET with the abandoned
	// flag and no cancellation label.
	exp.Reset()
	inJudge(func(ctx context.Context) {
		r = kitStartHandlerRun(ctx, opts, req, prompt{})
		r.StartChat("m")
		r.Abandon()
	})
	if len(exp.GetSpans()) != 2 {
		t.Fatalf("judge abandoned spans = %d", len(exp.GetSpans()))
	}
	for _, c := range exp.GetSpans() {
		if c.Status.Code != codes.Unset || attr(c, "launchdarkly.stream.abandoned") != "true" || attr(c, "error.type") != "" {
			t.Errorf("judge abandoned: %s status=%v", c.Name, c.Status.Code)
		}
	}
}

// inJudge runs fn under a judge scope, as a judge's handler runs, and ends
// the root the scope holds once fn returns.
func inJudge(fn func(ctx context.Context)) {
	_ = withJudgeEvaluation(bg, "j", TrackData{}, func(ctx context.Context, _ func(string, float64, string)) error {
		fn(ctx)
		return nil
	})
}

// The root reports a response model on failure and abandonment too: the last
// model a turn reported, else the request model.
func TestHandlerRunResponseModelOnFailAndAbandon(t *testing.T) {
	exp := withSpans(t)
	opts := kitbase.HandlerSpanOptions{Tracer: kitbase.TracerPrefix + "/t", Name: "root", System: "s", RequestModel: "req-model"}
	rootModel := func() string {
		for _, s := range exp.GetSpans() {
			if s.Name == "root" {
				for _, a := range s.Attributes {
					if a.Key == "gen_ai.response.model" {
						return a.Value.AsString()
					}
				}
			}
		}
		return ""
	}
	for name, end := range map[string]func(*kitHandlerRun){
		"fail":    func(r *kitHandlerRun) { r.Fail(errors.New("x")) },
		"abandon": func(r *kitHandlerRun) { r.Abandon() },
	} {
		exp.Reset()
		r := kitStartHandlerRun(bg, opts, HandlerRequest{}, prompt{})
		end(r)
		if got := rootModel(); got != "req-model" {
			t.Errorf("%s without a turn: response model = %q", name, got)
		}
		exp.Reset()
		r = kitStartHandlerRun(bg, opts, HandlerRequest{}, prompt{})
		r.EndChat(r.StartChat(""), "resp-model", kitbase.SpanUsage{}, "")
		r.StartChat("")
		end(r)
		if got := rootModel(); got != "resp-model" {
			t.Errorf("%s after a turn: response model = %q", name, got)
		}
	}
}

// A tool span that ends in error carries error.type tool_error, whether its
// own call failed or the run failed while it was open, and OK tool spans
// carry none. Outside a judge the failed chat span and root carry the
// error's type, and an abandoned tool span ends ERROR cancelled. In a judge
// the chat span and root carry none, and an abandoned tool span ends UNSET
// with none.
func TestHandlerRunToolErrorType(t *testing.T) {
	exp := withSpans(t)
	opts := kitbase.HandlerSpanOptions{Tracer: kitbase.TracerPrefix + "/t", Name: "root", System: "s", RequestModel: "m"}
	errorType := func(name string) (codes.Code, string, bool) {
		for _, s := range exp.GetSpans() {
			if s.Name == name {
				for _, a := range s.Attributes {
					if a.Key == "error.type" {
						return s.Status.Code, a.Value.Emit(), true
					}
				}
				return s.Status.Code, "", false
			}
		}
		t.Fatalf("no span %q", name)
		return 0, "", false
	}
	for _, tc := range []struct {
		mode      string
		run       func(func(context.Context))
		failType  string // error.type on the failed chat span and root
		abandoned codes.Code
		abandType string
	}{
		{"direct", func(fn func(context.Context)) { fn(bg) }, "errorString", codes.Error, "cancelled"},
		{"judge", inJudge, "", codes.Unset, ""},
	} {
		exp.Reset()
		tc.run(func(ctx context.Context) {
			r := kitStartHandlerRun(ctx, opts, HandlerRequest{}, prompt{})
			r.EndTool(r.StartTool("ok", "c1"), nil)
			r.EndTool(r.StartTool("bad", "c2"), errors.New("boom"))
			r.StartChat("m")
			r.StartTool("open", "c3")
			r.Fail(errors.New("provider down"))
		})
		for name, want := range map[string]string{"execute_tool bad": "tool_error", "execute_tool open": "tool_error", "chat m": tc.failType, "root": tc.failType} {
			if code, got, _ := errorType(name); code != codes.Error || got != want {
				t.Errorf("%s %s: status=%v error.type=%q, want ERROR %q", tc.mode, name, code, got, want)
			}
		}
		if _, got, has := errorType("execute_tool ok"); has {
			t.Errorf("%s execute_tool ok: error.type=%q, want none", tc.mode, got)
		}

		// A later Fail cannot relabel an abandoned span.
		exp.Reset()
		tc.run(func(ctx context.Context) {
			r := kitStartHandlerRun(ctx, opts, HandlerRequest{}, prompt{})
			r.StartTool("open", "c4")
			r.Abandon()
			r.Fail(errors.New("late"))
		})
		if code, got, _ := errorType("execute_tool open"); code != tc.abandoned || got != tc.abandType {
			t.Errorf("%s abandoned tool: status=%v error.type=%q, want %v %q", tc.mode, code, got, tc.abandoned, tc.abandType)
		}
	}
}

// A cancelled run is not a tool failure. Outside a judge a cancelled tool
// span ends ERROR cancelled, wrapped or not, DeadlineExceeded included; in a
// judge it ends ERROR with no error.type, and DeadlineExceeded gets
// tool_error. Any other error gets tool_error.
func TestHandlerRunToolCancelNoErrorType(t *testing.T) {
	exp := withSpans(t)
	opts := kitbase.HandlerSpanOptions{Tracer: kitbase.TracerPrefix + "/t", Name: "root", System: "s", RequestModel: "m"}
	for _, tc := range []struct {
		mode      string
		run       func(func(context.Context))
		cancelled string
		deadline  string
	}{
		{"direct", func(fn func(context.Context)) { fn(bg) }, "cancelled", "cancelled"},
		{"judge", inJudge, "", "tool_error"},
	} {
		exp.Reset()
		tc.run(func(ctx context.Context) {
			r := kitStartHandlerRun(ctx, opts, HandlerRequest{}, prompt{})
			r.EndTool(r.StartTool("wrapped", "c1"), fmt.Errorf("tool: %w", context.Canceled))
			r.StartTool("open", "c2")
			r.Fail(context.Canceled)
			r.EndTool(r.StartTool("plain", "c3"), errors.New("boom"))
			r.EndTool(r.StartTool("deadline", "c4"), fmt.Errorf("x: %w", context.DeadlineExceeded))
		})
		for name, want := range map[string]string{"execute_tool wrapped": tc.cancelled, "execute_tool open": tc.cancelled, "execute_tool plain": "tool_error", "execute_tool deadline": tc.deadline} {
			found := false
			for _, s := range exp.GetSpans() {
				if s.Name != name {
					continue
				}
				found = true
				got := ""
				for _, a := range s.Attributes {
					if a.Key == "error.type" {
						got = a.Value.Emit()
					}
				}
				if s.Status.Code != codes.Error || got != want {
					t.Errorf("%s %s: status=%v error.type=%q, want ERROR %q", tc.mode, name, s.Status.Code, got, want)
				}
			}
			if !found {
				t.Errorf("%s: no span %q", tc.mode, name)
			}
		}
	}
}

// EndOnPanic ends every open span ERROR and lets the panic continue.
func TestHandlerRunEndOnPanic(t *testing.T) {
	exp := withSpans(t)
	opts := kitbase.HandlerSpanOptions{Tracer: kitbase.TracerPrefix + "/t", Name: "root", System: "s", RequestModel: "m"}
	var got any
	func() {
		defer func() { got = recover() }()
		r := kitStartHandlerRun(bg, opts, HandlerRequest{}, prompt{})
		defer r.EndOnPanic()
		r.StartChat("m")
		r.StartTool("lookup", "c1")
		panic("tool bug")
	}()
	if got != "tool bug" {
		t.Fatalf("panic value = %v", got)
	}
	if n := len(exp.GetSpans()); n != 3 {
		t.Fatalf("ended spans = %d, want 3", n)
	}
	for _, s := range exp.GetSpans() {
		if s.Status.Code != codes.Error {
			t.Errorf("%s status = %v", s.Name, s.Status.Code)
		}
	}
	// No panic: a finished run is left as it was.
	exp.Reset()
	func() {
		r := kitStartHandlerRun(bg, opts, HandlerRequest{}, prompt{})
		defer r.EndOnPanic()
		r.Finish("m", "ok")
	}()
	if s := exp.GetSpans(); len(s) != 1 || s[0].Status.Code != codes.Ok {
		t.Errorf("finished run spans = %v", s)
	}
}

// The root writes usage only once a turn reported it: zeros there would claim
// the run cost nothing. A turn whose response carried no usage still writes
// zeros on its chat span; a turn that reported zero counts as reported.
func TestHandlerRunRootUsageOnlyWhenReported(t *testing.T) {
	exp := withSpans(t)
	opts := kitbase.HandlerSpanOptions{Tracer: kitbase.TracerPrefix + "/t", Name: "root", System: "s", RequestModel: "m"}
	total := func(name string) string {
		for _, s := range exp.GetSpans() {
			if s.Name == name {
				for _, a := range s.Attributes {
					if a.Key == "gen_ai.usage.total_tokens" {
						return a.Value.Emit()
					}
				}
				return "unset"
			}
		}
		return "no span"
	}
	turns := map[string]struct {
		usage []kitbase.SpanUsage
		root  string
	}{
		"no turn":         {nil, "unset"},
		"unreported turn": {[]kitbase.SpanUsage{{Unreported: true}}, "unset"},
		"zero reported":   {[]kitbase.SpanUsage{{}}, "0"},
		"one of two":      {[]kitbase.SpanUsage{{Unreported: true}, {Input: 2, Output: 1}}, "3"},
	}
	for name, end := range map[string]func(*kitHandlerRun){
		"finish":  func(r *kitHandlerRun) { r.Finish("m", "out") },
		"fail":    func(r *kitHandlerRun) { r.Fail(errors.New("x")) },
		"abandon": func(r *kitHandlerRun) { r.Abandon() },
	} {
		for tname, tc := range turns {
			exp.Reset()
			r := kitStartHandlerRun(bg, opts, HandlerRequest{}, prompt{})
			for _, u := range tc.usage {
				r.EndChat(r.StartChat(""), "", u, "stop")
			}
			end(r)
			if got := total("root"); got != tc.root {
				t.Errorf("%s/%s: root total = %s, want %s", name, tname, got, tc.root)
			}
			if len(tc.usage) == 1 && total("chat m") != "0" {
				t.Errorf("%s/%s: chat total = %s, want 0", name, tname, total("chat m"))
			}
		}
		exp.Reset()
		r := kitStartHandlerRun(bg, opts, HandlerRequest{}, prompt{})
		r.AddUsage(kitbase.SpanUsage{Unreported: true})
		end(r)
		if got := total("root"); got != "unset" {
			t.Errorf("%s/unreported AddUsage: root total = %s, want unset", name, got)
		}
	}
}

// With NoRoot the run opens no root span: its chat and execute_tool spans
// are children of the caller's span, and ending the run leaves that span open.
func TestHandlerRunNoRoot(t *testing.T) {
	exp := withSpans(t)
	ctx, parent := otel.Tracer("t").Start(bg, "parent")
	r := kitStartHandlerRun(ctx, kitbase.HandlerSpanOptions{Tracer: kitbase.TracerPrefix + "/t", Name: "root", System: "s", RequestModel: "m", NoRoot: true}, HandlerRequest{}, prompt{System: "sys"})
	r.EndChat(r.StartChat(""), "m", kitbase.SpanUsage{Input: 1, Output: 1}, "stop")
	r.EndTool(r.StartTool("x", "c1"), nil)
	r.Finish("m", "out")
	if got := exp.GetSpans(); len(got) != 2 {
		t.Fatalf("ended spans = %d, want chat and tool only", len(got))
	}
	parent.End()
	for _, s := range exp.GetSpans() {
		if s.Name == "root" {
			t.Error("a root span was opened")
		}
		if s.Name != "parent" && s.Parent.SpanID() != parent.SpanContext().SpanID() {
			t.Errorf("%s is not a child of the caller's span", s.Name)
		}
	}
}

// Consumer marks a panic raised by the stream consumer's callback, so
// EndOnPanic ends the spans as Abandon does, on a run with no call scope;
// a panic raised elsewhere in the handler is still a handler failure.
func TestHandlerRunConsumerPanicIsAbandonment(t *testing.T) {
	exp := withSpans(t)
	opts := kitbase.HandlerSpanOptions{Tracer: kitbase.TracerPrefix + "/t", Name: "root", System: "s", RequestModel: "m"}
	run := func(consumer bool) {
		defer func() { _ = recover() }()
		r := kitStartHandlerRun(bg, opts, HandlerRequest{}, prompt{})
		defer r.EndOnPanic()
		onText := r.Consumer(func(string) bool { panic("consumer bug") })
		r.StartChat("m")
		if consumer {
			onText("a")
		}
		panic("handler bug")
	}
	for _, tc := range []struct {
		consumer  bool
		errorType string
		abandoned bool
	}{{true, "cancelled", true}, {false, "errorString", false}} {
		exp.Reset()
		run(tc.consumer)
		if len(exp.GetSpans()) != 2 {
			t.Fatalf("spans = %d", len(exp.GetSpans()))
		}
		for _, s := range exp.GetSpans() {
			a := attrs(s)
			if s.Status.Code != codes.Error || a["error.type"].AsString() != tc.errorType || a["launchdarkly.stream.abandoned"].AsBool() != tc.abandoned {
				t.Errorf("consumer=%v %s = %v %q abandoned=%v, want ERROR %q abandoned=%v", tc.consumer, s.Name, s.Status.Code,
					a["error.type"].AsString(), a["launchdarkly.stream.abandoned"].AsBool(), tc.errorType, tc.abandoned)
			}
		}
	}
	if r := (&kitHandlerRun{}).Consumer(nil); r != nil {
		t.Error("Consumer(nil) must stay nil, so a blocking run stays blocking")
	}
}
