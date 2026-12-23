package aiserver

import (
	"context"
	"encoding/json"
	"errors"
	"log/slog"
	"reflect"
	"slices"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/launchdarkly/go-sdk-common/v3/ldcontext"
	"github.com/launchdarkly/go-sdk-common/v3/ldreason"
	"github.com/launchdarkly/go-sdk-common/v3/ldvalue"
	ld "github.com/launchdarkly/go-server-sdk/v7"
	"go.opentelemetry.io/otel/sdk/trace/tracetest"
	"go.opentelemetry.io/otel/trace"
)

// --- fixtures -------------------------------------------------------------

const codePromptText = "You are a {{tone}} helper."

func linkedVariation(extra map[string]any) map[string]any {
	v := map[string]any{
		"model":        map[string]any{"name": "gpt-code", "parameters": map[string]any{"temperature": 0.9}},
		"provider":     map[string]any{"name": "OpenAI"},
		"instructions": codePromptText,
		"_ldMeta":      map[string]any{"enabled": true, "variationKey": "code", "version": 2, "mode": "completion"},
	}
	for k, val := range extra {
		v[k] = val
	}
	return v
}

func otherVariation(extra map[string]any) map[string]any {
	v := map[string]any{
		"model":        map[string]any{"name": "claude-x", "parameters": map[string]any{"max_tokens": 100.0, "temperature": 0.5}},
		"provider":     map[string]any{"name": "Anthropic"},
		"instructions": "Be {{tone}} for {{ldContext.key}}.",
		"_ldMeta":      map[string]any{"enabled": true, "variationKey": "candidate", "version": 4, "mode": "completion"},
	}
	for k, val := range extra {
		v[k] = val
	}
	return v
}

func codeArgs() ResolvePromptArgs {
	return ResolvePromptArgs{
		Key: "cfg", Context: userCtx, LinkedVariation: "code",
		Prompt: Prompt{Text: codePromptText}, Model: "gpt-code", Provider: "OpenAI",
		Parameters: map[string]any{"temperature": 0.2, "top_p": 0.8},
		Variables:  map[string]any{"tone": "brief"},
	}
}

// anthropicResponse is an Anthropic Messages response in its JSON shape.
func anthropicResponse() map[string]any {
	return map[string]any{
		"model":       "claude-x-resp",
		"content":     []any{map[string]any{"type": "text", "text": "the answer"}},
		"usage":       map[string]any{"input_tokens": 5.0, "output_tokens": 7.0},
		"stop_reason": "end_turn",
	}
}

func okCall(resp any) func(context.Context) (any, error) {
	return func(context.Context) (any, error) { return resp, nil }
}

// withResolveFake installs a client with JSONVariationDetail (served by the
// fallthrough) holding variations, and clears the once-per-process log state.
func withResolveFake(t *testing.T, variations map[string]any) *detailLD {
	t.Helper()
	_ = Shutdown(context.Background())
	d := &detailLD{fakeLD: &fakeLD{variations: variations}, reason: ldreason.NewEvalReasonFallthrough()}
	setClientForTest(d)
	t.Cleanup(func() {
		backgroundRunning.Wait()
		_ = Shutdown(context.Background())
	})
	return d
}

type logRecord struct {
	level slog.Level
	msg   string
}

type logRecorder struct {
	mu      sync.Mutex
	records []logRecord
}

func (l *logRecorder) Enabled(context.Context, slog.Level) bool { return true }
func (l *logRecorder) Handle(_ context.Context, r slog.Record) error {
	l.mu.Lock()
	defer l.mu.Unlock()
	l.records = append(l.records, logRecord{r.Level, r.Message})
	return nil
}
func (l *logRecorder) WithAttrs([]slog.Attr) slog.Handler { return l }
func (l *logRecorder) WithGroup(string) slog.Handler      { return l }

// matching counts the records at level whose message contains substr.
func (l *logRecorder) matching(level slog.Level, substr string) int {
	l.mu.Lock()
	defer l.mu.Unlock()
	n := 0
	for _, r := range l.records {
		if r.level == level && strings.Contains(r.msg, substr) {
			n++
		}
	}
	return n
}

func recordLogs(t *testing.T) *logRecorder {
	t.Helper()
	l := &logRecorder{}
	SetLogger(slog.New(l))
	t.Cleanup(func() { SetLogger(nil) })
	return l
}

func aiEvents(f *fakeLD) []trackCall {
	f.mu.Lock()
	defer f.mu.Unlock()
	var out []trackCall
	for _, t := range f.tracks {
		if strings.HasPrefix(t.Event, "$ld:ai:") && t.Event != "$ld:ai:sdk:usage" && t.Event != "$ld:ai:sdk:info" {
			out = append(out, t)
		}
	}
	return out
}

func snapshot(t *testing.T, a ResolvePromptArgs) string {
	t.Helper()
	b, err := json.Marshal(struct {
		P    Prompt
		Pm   map[string]any
		Vars map[string]any
	}{a.Prompt, a.Parameters, a.Variables})
	if err != nil {
		t.Fatal(err)
	}
	return string(b)
}

// --- what each served condition returns ----------------------------------

func TestResolvePromptLinkedVariationRunsTheCodeUnchanged(t *testing.T) {
	d := withResolveFake(t, map[string]any{"cfg": linkedVariation(nil)})
	logs := recordLogs(t)
	args := codeArgs()
	before := snapshot(t, args)
	rp, err := ResolvePrompt(bg, args)
	if err != nil {
		t.Fatal(err)
	}
	if rp.Source != ResolvedSourceLinked || rp.VariationKey != "code" {
		t.Fatalf("source %q variation %q", rp.Source, rp.VariationKey)
	}
	// The code's content, not rendered and not LaunchDarkly's parameters.
	if rp.Prompt.Text != codePromptText || rp.Model != "gpt-code" || rp.Provider != "OpenAI" {
		t.Errorf("content changed: %+v", rp)
	}
	if !reflect.DeepEqual(rp.Parameters, args.Parameters) {
		t.Errorf("parameters %v, want the code's %v", rp.Parameters, args.Parameters)
	}
	resp := anthropicResponse()
	got, err := rp.Track(bg, "hi", okCall(resp))
	if err != nil || !reflect.DeepEqual(got, resp) {
		t.Fatalf("Track = %v, %v", got, err)
	}
	if snapshot(t, args) != before {
		t.Error("the code's values were mutated")
	}
	events := aiEvents(d.fakeLD)
	want := map[string]float64{"$ld:ai:generation:success": 1, "$ld:ai:tokens:total": 12, "$ld:ai:tokens:input": 5, "$ld:ai:tokens:output": 7}
	runIDs := map[any]bool{}
	seen := map[string]int{}
	for _, e := range events {
		seen[e.Event]++
		runIDs[e.Data["runId"]] = true
		if e.Data["variationKey"] != "code" || e.Data["version"] != 2.0 || e.Data["configKey"] != "cfg" {
			t.Errorf("%s tracked under %v", e.Event, e.Data)
		}
		if m, ok := want[e.Event]; ok && e.Metric != m {
			t.Errorf("%s = %v, want %v", e.Event, e.Metric, m)
		}
	}
	for _, name := range []string{"$ld:ai:generation:success", "$ld:ai:duration:total", "$ld:ai:tokens:total", "$ld:ai:tokens:input", "$ld:ai:tokens:output"} {
		if seen[name] != 1 {
			t.Errorf("%s sent %d times", name, seen[name])
		}
	}
	if len(runIDs) != 1 {
		t.Errorf("one run has %d runIds", len(runIDs))
	}
	if n := logs.matching(slog.LevelInfo, "differs"); n != 0 {
		t.Errorf("equal content logged drift %d times", n)
	}
}

func TestResolvePromptAnotherVariationAppliesItsContent(t *testing.T) {
	d := withResolveFake(t, map[string]any{"cfg": otherVariation(nil)})
	args := codeArgs()
	before := snapshot(t, args)
	rp, err := ResolvePrompt(bg, args)
	if err != nil {
		t.Fatal(err)
	}
	if rp.Source != ResolvedSourceVariation || rp.VariationKey != "candidate" {
		t.Fatalf("source %q variation %q", rp.Source, rp.VariationKey)
	}
	if rp.Prompt.Text != "Be brief for user-123." {
		t.Errorf("prompt %q: not rendered with variables and ldContext", rp.Prompt.Text)
	}
	if rp.Prompt.isMessages() {
		t.Error("an instruction string came back as messages")
	}
	if rp.Model != "claude-x" || rp.Provider != "Anthropic" {
		t.Errorf("model %q provider %q", rp.Model, rp.Provider)
	}
	wantParams := map[string]any{"temperature": 0.5, "top_p": 0.8, "max_tokens": 100.0}
	if !reflect.DeepEqual(rp.Parameters, wantParams) {
		t.Errorf("parameters %v, want %v (variation wins key by key)", rp.Parameters, wantParams)
	}
	if _, err := rp.Track(bg, "hi", okCall(anthropicResponse())); err != nil {
		t.Fatal(err)
	}
	if snapshot(t, args) != before {
		t.Error("the code's values were mutated")
	}
	succ := d.events("$ld:ai:generation:success")
	if len(succ) != 1 || succ[0].Data["variationKey"] != "candidate" || succ[0].Data["modelName"] != "claude-x" {
		t.Errorf("success events %v", succ)
	}
}

// A served key that differs from LinkedVariation only by case is another
// variation.
func TestResolvePromptLinkedVariationIsCaseSensitive(t *testing.T) {
	v := otherVariation(nil)
	v["_ldMeta"].(map[string]any)["variationKey"] = "Code"
	withResolveFake(t, map[string]any{"cfg": v})
	rp, _ := ResolvePrompt(bg, codeArgs())
	if rp.Source != ResolvedSourceVariation {
		t.Errorf("source %q, want variation", rp.Source)
	}
}

func TestResolvePromptFallbackRows(t *testing.T) {
	off := linkedVariation(nil)
	off["_ldMeta"].(map[string]any)["enabled"] = false
	invalid := linkedVariation(nil)
	delete(invalid, "model")
	cases := []struct {
		name   string
		setup  func(t *testing.T) *fakeLD
		level  slog.Level
		substr string
	}{
		{"off", func(t *testing.T) *fakeLD { return withResolveFake(t, map[string]any{"cfg": off}).fakeLD }, slog.LevelInfo, "turned off"},
		{"missing", func(t *testing.T) *fakeLD { return withResolveFake(t, map[string]any{}).fakeLD }, slog.LevelWarn, "not found"},
		{"invalid", func(t *testing.T) *fakeLD { return withResolveFake(t, map[string]any{"cfg": invalid}).fakeLD }, slog.LevelWarn, "invalid"},
		{"client not ready", func(t *testing.T) *fakeLD {
			d := withResolveFake(t, map[string]any{})
			d.evalErr = ld.ErrClientNotInitialized
			return d.fakeLD
		}, slog.LevelWarn, "unreachable"},
		{"no client and no SDK key", func(t *testing.T) *fakeLD {
			_ = Shutdown(bg)
			t.Setenv("LD_SDK_KEY", "")
			t.Cleanup(func() { _ = Shutdown(bg) })
			return nil
		}, slog.LevelWarn, "unreachable"},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			f := tc.setup(t)
			logs := recordLogs(t)
			args := codeArgs()
			args.Prompt = Prompt{Messages: []Message{{Role: "system", Text: "sys"}}}
			before := snapshot(t, args)
			for range 2 { // the second call logs nothing more
				rp, err := ResolvePrompt(bg, args)
				if err != nil {
					t.Fatal(err)
				}
				if rp.Source != ResolvedSourceFallback || rp.VariationKey != "" {
					t.Fatalf("source %q", rp.Source)
				}
				// The user's own values: the same slice and map.
				if &rp.Prompt.Messages[0] != &args.Prompt.Messages[0] || reflect.ValueOf(rp.Parameters).Pointer() != reflect.ValueOf(args.Parameters).Pointer() {
					t.Error("the fallback is not the code's own values")
				}
				if rp.Model != args.Model || rp.Provider != args.Provider {
					t.Errorf("model %q provider %q", rp.Model, rp.Provider)
				}
				called := 0
				got, err := rp.Track(bg, "hi", func(context.Context) (any, error) { called++; return "r", nil })
				if got != "r" || err != nil || called != 1 {
					t.Errorf("Track = %v, %v after %d calls", got, err, called)
				}
			}
			if snapshot(t, args) != before {
				t.Error("the code's values were mutated")
			}
			if f != nil {
				if ev := aiEvents(f); len(ev) != 0 {
					t.Errorf("fallback tracked %v", ev)
				}
			}
			if n := logs.matching(tc.level, tc.substr); n != 1 {
				t.Errorf("logged %q at %v %d times, want once", tc.substr, tc.level, n)
			}
		})
	}
}

// panicLD's evaluation and tracking panic, as a broken client would.
type panicLD struct{}

func (panicLD) JSONVariation(string, ldcontext.Context, ldvalue.Value) (ldvalue.Value, error) {
	panic("variation exploded")
}
func (panicLD) TrackMetric(string, ldcontext.Context, float64, ldvalue.Value) error {
	panic("track exploded")
}
func (panicLD) Flush()       { panic("flush exploded") }
func (panicLD) Close() error { return nil }

func TestResolvePromptSDKFailureFallsBackAndLogsAnError(t *testing.T) {
	_ = Shutdown(bg)
	setClientForTest(panicLD{})
	t.Cleanup(func() { _ = Shutdown(bg) })
	logs := recordLogs(t)
	for range 2 {
		rp, err := ResolvePrompt(bg, codeArgs())
		if err != nil || rp.Source != ResolvedSourceFallback {
			t.Fatalf("ResolvePrompt = %+v, %v", rp, err)
		}
	}
	if n := logs.matching(slog.LevelError, "SDK failed"); n != 1 {
		t.Errorf("logged the SDK failure %d times, want once", n)
	}
}

func TestResolvePromptInvalidArgumentsReturnAnError(t *testing.T) {
	withResolveFake(t, map[string]any{"cfg": linkedVariation(nil)})
	cases := map[string]func(*ResolvePromptArgs){
		"empty linked variation": func(a *ResolvePromptArgs) { a.LinkedVariation = "" },
		"both prompt shapes":     func(a *ResolvePromptArgs) { a.Prompt.Messages = []Message{} },
		"skip judges, no task":   func(a *ResolvePromptArgs) { a.SkipJudges = true },
		"skip shadows, no task":  func(a *ResolvePromptArgs) { a.SkipShadows = true },
		"negative timeout":       func(a *ResolvePromptArgs) { a.ShadowTimeout = -time.Second },
	}
	for name, mutate := range cases {
		t.Run(name, func(t *testing.T) {
			args := codeArgs()
			mutate(&args)
			rp, err := ResolvePrompt(bg, args)
			if err == nil {
				t.Fatal("no error")
			}
			if rp == nil || rp.Source != ResolvedSourceFallback || rp.Prompt.Text != args.Prompt.Text {
				t.Errorf("the result with the error is not the code's fallback: %+v", rp)
			}
		})
	}
}

// --- drift ----------------------------------------------------------------

func TestResolvePromptDriftIsASignalOnly(t *testing.T) {
	cases := []struct {
		name  string
		edit  func(ResolvePromptArgs) ResolvePromptArgs
		drift bool
	}{
		{"equal", func(a ResolvePromptArgs) ResolvePromptArgs { return a }, false},
		{"trailing whitespace only", func(a ResolvePromptArgs) ResolvePromptArgs { a.Prompt.Text += " \n"; return a }, false},
		{"different prompt", func(a ResolvePromptArgs) ResolvePromptArgs { a.Prompt.Text = "New code prompt."; return a }, true},
		{"different model", func(a ResolvePromptArgs) ResolvePromptArgs { a.Model = "gpt-new"; return a }, true},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			withResolveFake(t, map[string]any{"cfg": linkedVariation(nil)})
			exp := withStampedSpans(t)
			logs := recordLogs(t)
			args := tc.edit(codeArgs())
			for range 2 {
				rp, _ := ResolvePrompt(bg, args)
				if rp.Source != ResolvedSourceLinked || rp.Prompt.Text != args.Prompt.Text || rp.Model != args.Model {
					t.Fatalf("drift changed what runs: %+v", rp)
				}
				_, _ = rp.Track(bg, "hi", okCall("ok"))
			}
			roots := 0
			for _, s := range exp.GetSpans() {
				if s.Name != "invoke_agent" {
					continue
				}
				roots++
				if got := spanAttr(s, codeDriftAttribute) == "true"; got != tc.drift {
					t.Errorf("drift attribute %v, want %v", got, tc.drift)
				}
			}
			if roots != 2 {
				t.Errorf("%d roots", roots)
			}
			want := 0
			if tc.drift {
				want = 1
			}
			if n := logs.matching(slog.LevelInfo, "differs"); n != want {
				t.Errorf("drift logged %d times, want %d", n, want)
			}
		})
	}
}

// --- prompt shapes --------------------------------------------------------

func TestResolvePromptConvertsToTheCodesShape(t *testing.T) {
	t.Run("messages to an instruction string", func(t *testing.T) {
		v := otherVariation(map[string]any{"messages": []any{
			map[string]any{"role": "system", "content": "One {{tone}}."},
			map[string]any{"role": "user", "content": "dropped"},
			map[string]any{"role": "system", "content": "Two."},
		}})
		delete(v, "instructions")
		withResolveFake(t, map[string]any{"cfg": v})
		logs := recordLogs(t)
		for range 2 {
			rp, _ := ResolvePrompt(bg, codeArgs())
			if rp.Prompt.Text != "One brief.\nTwo." || rp.Prompt.isMessages() {
				t.Errorf("prompt %+v", rp.Prompt)
			}
		}
		if n := logs.matching(slog.LevelWarn, "dropped"); n != 1 {
			t.Errorf("dropped messages warned %d times, want once", n)
		}
	})
	t.Run("an instruction string to messages", func(t *testing.T) {
		withResolveFake(t, map[string]any{"cfg": otherVariation(nil)})
		args := codeArgs()
		args.Prompt = Prompt{Messages: []Message{{Role: "system", Text: "code"}, {Role: "user", Text: "q"}}}
		before := snapshot(t, args)
		rp, _ := ResolvePrompt(bg, args)
		want := []Message{{Role: "system", Text: "Be brief for user-123."}}
		if !reflect.DeepEqual(rp.Prompt.Messages, want) {
			t.Errorf("messages %+v, want %+v", rp.Prompt.Messages, want)
		}
		if snapshot(t, args) != before {
			t.Error("mutated")
		}
	})
	t.Run("messages stay messages, rendered", func(t *testing.T) {
		v := otherVariation(map[string]any{"messages": []any{
			map[string]any{"role": "system", "content": "S {{tone}}"},
			map[string]any{"role": "user", "content": "U {{ldContext.key}}"},
		}})
		withResolveFake(t, map[string]any{"cfg": v})
		args := codeArgs()
		args.Prompt = Prompt{Messages: []Message{{Role: "system", Text: "code"}}}
		rp, _ := ResolvePrompt(bg, args)
		want := []Message{{Role: "system", Text: "S brief"}, {Role: "user", Text: "U user-123"}}
		if !reflect.DeepEqual(rp.Prompt.Messages, want) {
			t.Errorf("messages %+v, want %+v", rp.Prompt.Messages, want)
		}
	})
	t.Run("a linked message list is a copy", func(t *testing.T) {
		v := linkedVariation(nil)
		withResolveFake(t, map[string]any{"cfg": v})
		args := codeArgs()
		args.Prompt = Prompt{Messages: []Message{{Role: "system", Text: codePromptText}}}
		rp, _ := ResolvePrompt(bg, args)
		if !reflect.DeepEqual(rp.Prompt, args.Prompt) {
			t.Fatalf("prompt %+v", rp.Prompt)
		}
		rp.Prompt.Messages[0].Text = "changed"
		if args.Prompt.Messages[0].Text != codePromptText {
			t.Error("the linked copy shares the code's slice")
		}
	})
}

// --- tracking -------------------------------------------------------------

func spanAttr(s tracetest.SpanStub, key string) string {
	for _, a := range s.Attributes {
		if string(a.Key) == key {
			return a.Value.Emit()
		}
	}
	return ""
}

func TestResolvedPromptTrackSpans(t *testing.T) {
	withResolveFake(t, map[string]any{"cfg": otherVariation(nil)})
	exp := withStampedSpans(t)
	rp, _ := ResolvePrompt(bg, codeArgs())
	var callSpanOK bool
	_, err := rp.Track(WithConversationID(bg, "conv-1"), "hi", func(ctx context.Context) (any, error) {
		callSpanOK = trace.SpanFromContext(ctx).SpanContext().IsValid()
		return anthropicResponse(), nil
	})
	if err != nil {
		t.Fatal(err)
	}
	spans := exp.GetSpans()
	if len(spans) != 2 {
		t.Fatalf("%d spans, want invoke_agent + one chat", len(spans))
	}
	var root, chat tracetest.SpanStub
	for _, s := range spans {
		switch s.Name {
		case "invoke_agent":
			root = s
		case "chat claude-x":
			chat = s
		}
	}
	if root.Name == "" || chat.Name == "" {
		t.Fatalf("span names %q, %q", spans[0].Name, spans[1].Name)
	}
	if chat.Parent.SpanID() != root.SpanContext.SpanID() {
		t.Error("chat is not a child of the root")
	}
	if !callSpanOK {
		t.Error("the call's ctx does not carry the run's span")
	}
	for k, want := range map[string]string{
		"launchdarkly.config.key": "cfg", "launchdarkly.variation.key": "candidate", "gen_ai.request.model": "claude-x",
		"gen_ai.response.model": "claude-x-resp", "gen_ai.conversation.id": "conv-1", "gen_ai.usage.input_tokens": "5",
		"gen_ai.usage.output_tokens": "7", "gen_ai.completion.0.content": "the answer", "gen_ai.provider.name": "anthropic",
	} {
		if got := spanAttr(root, k); got != want {
			t.Errorf("root %s = %q, want %q", k, got, want)
		}
	}
	if spanAttr(root, "launchdarkly.run.id") == "" {
		t.Error("no run id on the root")
	}
	flagEvent := false
	for _, e := range root.Events {
		flagEvent = flagEvent || e.Name == "feature_flag"
	}
	if !flagEvent {
		t.Error("no feature_flag event on the root")
	}
	if got := spanAttr(chat, "gen_ai.response.finish_reasons"); !strings.Contains(got, "end_turn") {
		t.Errorf("finish reasons %q", got)
	}
}

func TestResolvedPromptTrackFailureAndRuns(t *testing.T) {
	d := withResolveFake(t, map[string]any{"cfg": otherVariation(nil)})
	rp, _ := ResolvePrompt(bg, codeArgs())
	callErr := errors.New("provider down")
	got, err := rp.Track(bg, "hi", func(context.Context) (any, error) { return "partial", callErr })
	if err != callErr || got != "partial" {
		t.Errorf("Track = %v, %v; want the call's own response and error", got, err)
	}
	if n := len(d.events("$ld:ai:generation:error")); n != 1 {
		t.Errorf("%d error events", n)
	}
	if n := len(d.events("$ld:ai:generation:success")); n != 0 {
		t.Errorf("%d success events on a failure", n)
	}
	_, _ = rp.Track(bg, "hi", okCall("ok"))
	_, _ = rp.Track(bg, "hi", okCall("ok"))
	ids := map[any]bool{}
	for _, e := range d.events("$ld:ai:duration:total") {
		ids[e.Data["runId"]] = true
	}
	if len(ids) != 3 {
		t.Errorf("three runs have %d runIds", len(ids))
	}
	// A panic is tracked as a failed run and continues.
	func() {
		defer func() {
			if recover() == nil {
				t.Error("the panic did not continue")
			}
		}()
		_, _ = rp.Track(bg, "hi", func(context.Context) (any, error) { panic("boom") })
	}()
	if n := len(d.events("$ld:ai:generation:error")); n != 2 {
		t.Errorf("%d error events after the panic", n)
	}
	if _, err := rp.Track(bg, "hi", nil); err == nil {
		t.Error("a nil call is not an error")
	}
}

// Tracking never fails the run: a client whose track panics still gets the
// call's own result or error.
func TestResolvedPromptTrackSurvivesAFailingClient(t *testing.T) {
	d := withResolveFake(t, map[string]any{"cfg": linkedVariation(nil)})
	rp, _ := ResolvePrompt(bg, codeArgs())
	d.trackPanic = true
	if got, err := rp.Track(bg, "hi", okCall("ok")); got != "ok" || err != nil {
		t.Errorf("success: %v, %v", got, err)
	}
	callErr := errors.New("down")
	if _, err := rp.Track(bg, "hi", func(context.Context) (any, error) { return nil, callErr }); err != callErr {
		t.Errorf("failure: %v", err)
	}
}

func TestResolvePromptReportsUsageOnce(t *testing.T) {
	d := withResolveFake(t, map[string]any{"cfg": linkedVariation(nil)})
	for range 2 {
		rp, _ := ResolvePrompt(bg, codeArgs())
		_, _ = rp.Track(bg, "hi", okCall("ok"))
	}
	helpers := map[string]int{}
	for _, e := range d.events("$ld:ai:sdk:usage") {
		helpers[e.Data["helper"].(string)]++
	}
	if !reflect.DeepEqual(helpers, map[string]int{"client.resolvePrompt": 1}) {
		t.Errorf("usage %v", helpers)
	}
}

// --- content capture ------------------------------------------------------

func TestResolvePromptContentCapture(t *testing.T) {
	for _, process := range []ContentCapture{CaptureDefault, CaptureOff} {
		for _, call := range []ContentCapture{CaptureDefault, CaptureOn, CaptureOff} {
			want := call == CaptureOn || (call == CaptureDefault && process == CaptureDefault)
			freshOptions(t)
			withResolveFake(t, map[string]any{"cfg": linkedVariation(nil)})
			exp := withStampedSpans(t)
			if err := Configure(SDKOptions{CaptureContent: process}); err != nil {
				t.Fatal(err)
			}
			args := codeArgs()
			args.CaptureContent = call
			rp, _ := ResolvePrompt(bg, args)
			_, _ = rp.Track(bg, "hi", okCall(anthropicResponse()))
			var root tracetest.SpanStub
			for _, s := range exp.GetSpans() {
				if s.Name == "invoke_agent" {
					root = s
				}
			}
			for _, k := range []string{"gen_ai.prompt.0.content", "gen_ai.completion.0.content"} {
				if got := spanAttr(root, k) != ""; got != want {
					t.Errorf("process %d call %d: %s present %v, want %v", process, call, k, got, want)
				}
			}
			value := ""
			for _, e := range root.Events {
				if e.Name == "feature_flag" {
					for _, a := range e.Attributes {
						if a.Key == "feature_flag.result.value" {
							value = a.Value.AsString()
						}
					}
				}
			}
			if full := strings.Contains(value, "instructions"); full != want {
				t.Errorf("process %d call %d: feature_flag.result.value %q", process, call, value)
			}
			if spanAttr(root, "gen_ai.usage.input_tokens") != "5" {
				t.Error("usage is gated")
			}
		}
	}
}

// --- judges ---------------------------------------------------------------

const judgeKey = "judge-quality"

func judgedVariations() map[string]any {
	return map[string]any{
		"cfg": linkedVariation(map[string]any{"judgeConfiguration": map[string]any{
			"judges": []any{map[string]any{"key": judgeKey, "samplingRate": 1.0}}}}),
		judgeKey: map[string]any{
			"model": map[string]any{"name": "judge-model"}, "provider": map[string]any{"name": "Judge"},
			"instructions": "Score it.", "evaluationMetricKey": "$ld:ai:judge:quality",
			"_ldMeta": map[string]any{"enabled": true, "variationKey": "j1", "version": 1, "mode": "completion"},
		},
	}
}

// judgeStub returns a verdict once release is closed.
func judgeStub(release <-chan struct{}, seen *[]HandlerRequest, mu *sync.Mutex) *ProviderHandler {
	return createHandler(ProvidesFor{"Judge", ModeMessages}, func(_ context.Context, req HandlerRequest) (HandlerResult, error) {
		<-release
		mu.Lock()
		*seen = append(*seen, req)
		mu.Unlock()
		return HandlerResult{Output: `{"score":0.8,"reasoning":"good"}`}, nil
	}, nil, CaptureDefault)
}

func scoreEvents(f *fakeLD) []trackCall { return f.events("$ld:ai:judge:quality") }

func TestResolvedPromptJudgesRunInTheBackgroundAfterSuccess(t *testing.T) {
	d := withResolveFake(t, judgedVariations())
	release := make(chan struct{})
	var mu sync.Mutex
	var seen []HandlerRequest
	args := codeArgs()
	args.Handlers = []*ProviderHandler{judgeStub(release, &seen, &mu)}
	rp, _ := ResolvePrompt(bg, args)

	done := make(chan struct{})
	go func() {
		_, _ = rp.Track(bg, "the question", okCall(anthropicResponse()))
		close(done)
	}()
	select {
	case <-done: // Track returned while the judge was still blocked
	case <-time.After(5 * time.Second):
		t.Fatal("Track waited for its judge")
	}
	close(release)
	backgroundRunning.Wait()
	scores := scoreEvents(d.fakeLD)
	if len(scores) != 1 || scores[0].Metric != 0.8 {
		t.Fatalf("scores %v", scores)
	}
	runID := d.events("$ld:ai:generation:success")[0].Data["runId"]
	if scores[0].Data["runId"] != runID || scores[0].Data["judgeConfigKey"] != judgeKey {
		t.Errorf("score tracked under %v, want the run %v", scores[0].Data, runID)
	}
	if len(seen) != 1 || seen[0].Variables["response_to_evaluate"] != "the answer" || seen[0].Variables["input"] != "the question" {
		t.Errorf("judge request %+v", seen)
	}

	// A failed run starts no judge.
	_, _ = rp.Track(bg, "q", func(context.Context) (any, error) { return nil, errors.New("down") })
	backgroundRunning.Wait()
	if n := len(scoreEvents(d.fakeLD)); n != 1 {
		t.Errorf("a failed run was judged: %d scores", n)
	}
}

func TestResolvedPromptJudgesDeferredGiveTheSameEvents(t *testing.T) {
	background := func() []string {
		d := withResolveFake(t, judgedVariations())
		release := make(chan struct{})
		close(release)
		var mu sync.Mutex
		var seen []HandlerRequest
		args := codeArgs()
		args.Handlers = []*ProviderHandler{judgeStub(release, &seen, &mu)}
		rp, _ := ResolvePrompt(bg, args)
		_, _ = rp.Track(bg, "q", okCall(anthropicResponse()))
		backgroundRunning.Wait()
		return judgeEventsOf(d.fakeLD)
	}()

	d := withResolveFake(t, judgedVariations())
	release := make(chan struct{})
	close(release)
	var mu sync.Mutex
	var seen []HandlerRequest
	handlers := []*ProviderHandler{judgeStub(release, &seen, &mu)}
	var tasks []JudgeTask
	args := codeArgs()
	args.Handlers = handlers
	args.SkipJudges = true
	args.OnJudgeTask = func(task JudgeTask) { tasks = append(tasks, task) }
	rp, _ := ResolvePrompt(bg, args)
	_, _ = rp.Track(bg, "q", okCall(anthropicResponse()))
	backgroundRunning.Wait()
	if len(tasks) != 1 || len(seen) != 0 {
		t.Fatalf("%d tasks, %d judge calls; want one task and no judge run", len(tasks), len(seen))
	}
	res, err := RunJudge(bg, tasks[0], handlers)
	if err != nil || res == nil {
		t.Fatalf("RunJudge = %v, %v", res, err)
	}
	Track("$ld:ai:judge:quality", tasks[0].UserContext, res.TrackData, res.Score)
	deferred := judgeEventsOf(d.fakeLD)
	if !reflect.DeepEqual(background, deferred) {
		t.Errorf("background judge events %v, deferred %v", background, deferred)
	}
}

// judgeEventsOf is the judge's events, by name, metric and the fields that
// do not differ between runs.
func judgeEventsOf(f *fakeLD) []string {
	var out []string
	for _, e := range aiEvents(f) {
		if e.Data["configKey"] == judgeKey || e.Data["judgeConfigKey"] == judgeKey {
			if e.Event == "$ld:ai:duration:total" {
				out = append(out, e.Event)
				continue
			}
			b, _ := json.Marshal([]any{e.Event, e.Metric, e.Data["configKey"], e.Data["judgeConfigKey"], e.Data["variationKey"]})
			out = append(out, string(b))
		}
	}
	return out
}

func TestResolvedPromptJudgesNeedAKnownResponseShape(t *testing.T) {
	d := withResolveFake(t, judgedVariations())
	release := make(chan struct{})
	close(release)
	var mu sync.Mutex
	var seen []HandlerRequest
	args := codeArgs()
	args.Handlers = []*ProviderHandler{judgeStub(release, &seen, &mu)}
	rp, _ := ResolvePrompt(bg, args)
	_, _ = rp.Track(bg, "q", okCall(struct{ Weird int }{1}))
	backgroundRunning.Wait()
	if len(seen) != 0 || len(scoreEvents(d.fakeLD)) != 0 {
		t.Error("an unknown response shape was judged")
	}
	if n := len(d.events("$ld:ai:generation:success")); n != 1 {
		t.Errorf("the run was not tracked: %d", n)
	}
}

// --- shadows --------------------------------------------------------------

func shadowedLinked() map[string]any {
	v := linkedVariation(nil)
	v["shadowConfiguration"] = map[string]any{
		"shadows":    map[string]any{"fallthrough": []any{shadowEntryValue("shadow-1")}},
		"variations": map[string]any{"candidate": shadowCandidate()},
	}
	return v
}

func TestResolvedPromptShadows(t *testing.T) {
	t.Run("runs B once after the app's run", func(t *testing.T) {
		d := withResolveFake(t, map[string]any{"cfg": shadowedLinked()})
		b := &shadowStub{out: "shadow"}
		args := codeArgs()
		args.Handlers = []*ProviderHandler{b.handler("Anthropic")}
		rp, _ := ResolvePrompt(bg, args)
		_, _ = rp.Track(bg, "the question", okCall("served"))
		backgroundRunning.Wait()
		if b.count() != 1 || b.calls[0].UserInput != "the question" {
			t.Fatalf("B ran %d times", b.count())
		}
		runID := d.events("$ld:ai:generation:success")[0].Data["runId"]
		shadow := d.events("$ld:ai-shadow:generation:success")
		if len(shadow) != 1 || shadow[0].Data["runId"] != runID || shadow[0].Data["primaryVariationKey"] != "code" {
			t.Errorf("shadow events %v", shadow)
		}
	})
	t.Run("a failed run starts none", func(t *testing.T) {
		withResolveFake(t, map[string]any{"cfg": shadowedLinked()})
		b := &shadowStub{out: "shadow"}
		args := codeArgs()
		args.Handlers = []*ProviderHandler{b.handler("Anthropic")}
		rp, _ := ResolvePrompt(bg, args)
		_, _ = rp.Track(bg, "q", func(context.Context) (any, error) { return nil, errors.New("down") })
		backgroundRunning.Wait()
		if b.count() != 0 {
			t.Errorf("B ran %d times", b.count())
		}
	})
	t.Run("skip shadows hands back one task", func(t *testing.T) {
		withResolveFake(t, map[string]any{"cfg": shadowedLinked()})
		b := &shadowStub{out: "shadow"}
		var tasks []ShadowTask
		args := codeArgs()
		args.Handlers = []*ProviderHandler{b.handler("Anthropic")}
		args.SkipShadows = true
		args.OnShadowTask = func(task ShadowTask) { tasks = append(tasks, task) }
		args.ShadowTimeout = 5 * time.Second
		rp, _ := ResolvePrompt(bg, args)
		_, _ = rp.Track(bg, "q", okCall("served"))
		backgroundRunning.Wait()
		if len(tasks) != 1 || b.count() != 0 || tasks[0].Timeout != 5*time.Second || tasks[0].UserInput != "q" {
			t.Fatalf("%d tasks, B ran %d times", len(tasks), b.count())
		}
		res, err := RunShadow(bg, tasks[0], args.Handlers)
		if err != nil || res.Error != "" || b.count() != 1 {
			t.Errorf("RunShadow = %+v, %v", res, err)
		}
	})
	t.Run("history is only what the app passes to Track", func(t *testing.T) {
		// The served variation is another one whose prompt is a message list
		// with template turns; those are its prompt, never the shadow's history.
		other := otherVariation(map[string]any{"messages": []any{
			map[string]any{"role": "system", "content": "Be brief."},
			map[string]any{"role": "user", "content": "template question"},
			map[string]any{"role": "assistant", "content": "template answer"},
		}})
		delete(other, "instructions")
		other["shadowConfiguration"] = shadowedLinked()["shadowConfiguration"]
		explicit := []Message{{Role: "user", Text: "earlier question"}, {Role: "assistant", Text: "earlier answer"}}
		same := func(got, want []Message) bool {
			return slices.EqualFunc(got, want, func(x, y Message) bool { return x.Role == y.Role && x.Text == y.Text })
		}
		for _, tc := range []struct {
			name string
			opts []TrackOption
			want []Message
		}{
			{"none gives none", nil, nil},
			{"an explicit history", []TrackOption{History(explicit)}, explicit},
		} {
			t.Run(tc.name, func(t *testing.T) {
				withResolveFake(t, map[string]any{"cfg": other})
				b := &shadowStub{out: "shadow"}
				args := codeArgs()
				args.Prompt = Prompt{Messages: []Message{{Role: "system", Text: "code system"}}}
				args.Handlers = []*ProviderHandler{b.handler("Anthropic")}
				rp, _ := ResolvePrompt(bg, args)
				if rp.Source != ResolvedSourceVariation || len(rp.Prompt.Messages) != 3 {
					t.Fatalf("source %s, prompt %+v; want the other variation's template turns", rp.Source, rp.Prompt)
				}
				_, _ = rp.Track(bg, "the question", okCall("served"), tc.opts...)
				backgroundRunning.Wait()
				if b.count() != 1 || !same(b.calls[0].History, tc.want) || b.calls[0].UserInput != "the question" {
					t.Fatalf("background shadow: %d runs, request %+v, want history %+v", b.count(), b.calls, tc.want)
				}

				var tasks []ShadowTask
				args.SkipShadows = true
				args.OnShadowTask = func(task ShadowTask) { tasks = append(tasks, task) }
				rp, _ = ResolvePrompt(bg, args)
				_, _ = rp.Track(bg, "the question", okCall("served"), tc.opts...)
				if len(tasks) != 1 || !same(tasks[0].History, tc.want) || tasks[0].UserInput != "the question" {
					t.Fatalf("deferred task %+v, want history %+v", tasks, tc.want)
				}
				if tc.want != nil {
					explicit[0].Text = "changed after Track"
					defer func() { explicit[0].Text = "earlier question" }()
					if tasks[0].History[0].Text != "earlier question" {
						t.Error("the task's history shares the caller's slice")
					}
				}
			})
		}
	})
	t.Run("a task callback that panics is logged", func(t *testing.T) {
		withResolveFake(t, map[string]any{"cfg": shadowedLinked()})
		logs := recordLogs(t)
		b := &shadowStub{out: "shadow"}
		args := codeArgs()
		args.Handlers = []*ProviderHandler{b.handler("Anthropic")}
		args.SkipShadows = true
		args.OnShadowTask = func(ShadowTask) { panic("queue full") }
		rp, _ := ResolvePrompt(bg, args)
		if got, err := rp.Track(bg, "q", okCall("served")); got != "served" || err != nil {
			t.Errorf("Track = %v, %v", got, err)
		}
		if n := logs.matching(slog.LevelError, "callback panicked"); n != 1 {
			t.Errorf("logged %d", n)
		}
	})
	for _, tc := range []struct {
		name     string
		handlers bool
		input    string
	}{{"no handlers", false, "q"}, {"no input", true, ""}} {
		t.Run(tc.name+" runs none and logs once", func(t *testing.T) {
			withResolveFake(t, map[string]any{"cfg": shadowedLinked()})
			logs := recordLogs(t)
			b := &shadowStub{out: "shadow"}
			args := codeArgs()
			if tc.handlers {
				args.Handlers = []*ProviderHandler{b.handler("Anthropic")}
			}
			rp, _ := ResolvePrompt(bg, args)
			for range 2 {
				_, _ = rp.Track(bg, tc.input, okCall("served"))
			}
			backgroundRunning.Wait()
			if b.count() != 0 {
				t.Errorf("B ran %d times", b.count())
			}
			if n := logs.matching(slog.LevelDebug, "Skipping shadow requests"); n != 1 {
				t.Errorf("logged %d times, want once", n)
			}
		})
	}
	t.Run("shadows start after the run's background judges", func(t *testing.T) {
		vars := judgedVariations()
		v := shadowedLinked()
		v["judgeConfiguration"] = vars["cfg"].(map[string]any)["judgeConfiguration"]
		vars["cfg"] = v
		withResolveFake(t, vars)
		release := make(chan struct{})
		var mu sync.Mutex
		var seen []HandlerRequest
		b := &shadowStub{out: "shadow"}
		args := codeArgs()
		args.Handlers = []*ProviderHandler{judgeStub(release, &seen, &mu), b.handler("Anthropic")}
		rp, _ := ResolvePrompt(bg, args)
		_, _ = rp.Track(bg, "q", okCall("served"))
		time.Sleep(20 * time.Millisecond)
		if b.count() != 0 {
			t.Fatal("a shadow started before the judges finished")
		}
		close(release)
		backgroundRunning.Wait()
		if b.count() != 1 || len(seen) != 1 {
			t.Errorf("B ran %d times, judge %d", b.count(), len(seen))
		}
	})
}

// --- response shapes ------------------------------------------------------

type bedrockText struct{ Value string }
type bedrockMessage struct {
	Content []any
	Role    string
}
type bedrockMember struct{ Value bedrockMessage }
type bedrockUsage struct{ InputTokens, OutputTokens, CacheReadInputTokens int32 }

// bedrockConverse mirrors the AWS SDK's ConverseOutput as encoding/json
// writes it: Go field names, union members under Value.
type bedrockConverse struct {
	Output     any
	Usage      *bedrockUsage
	StopReason string
}

func TestReadResponseShapes(t *testing.T) {
	cases := []struct {
		name   string
		resp   any
		text   string
		input  float64
		output float64
		finish string
	}{
		{"string", "plain", "plain", 0, 0, ""},
		{"chat completions", map[string]any{"model": "gpt", "choices": []any{map[string]any{
			"message": map[string]any{"role": "assistant", "content": "cc"}, "finish_reason": "stop"}},
			"usage": map[string]any{"prompt_tokens": 3, "completion_tokens": 4, "total_tokens": 7}}, "cc", 3, 4, "stop"},
		{"responses", json.RawMessage(`{"model":"gpt","output":[{"type":"reasoning"},{"type":"message","content":[{"type":"output_text","text":"re"},{"type":"output_text","text":"sp"}]}],"usage":{"input_tokens":10,"output_tokens":2}}`), "resp", 10, 2, ""},
		{"anthropic", []byte(`{"model":"claude","content":[{"type":"thinking"},{"type":"text","text":"an"}],"usage":{"input_tokens":2,"output_tokens":3,"cache_read_input_tokens":4},"stop_reason":"end_turn"}`), "an", 6, 3, "end_turn"},
		{"bedrock API JSON", map[string]any{"output": map[string]any{"message": map[string]any{"content": []any{map[string]any{"text": "br"}}}},
			"usage": map[string]any{"inputTokens": 1, "outputTokens": 2, "cacheReadInputTokens": 1}, "stopReason": "end_turn"}, "br", 2, 2, "end_turn"},
		{"bedrock Go struct", &bedrockConverse{Output: bedrockMember{bedrockMessage{Content: []any{bedrockText{"go"}}, Role: "assistant"}},
			Usage: &bedrockUsage{InputTokens: 5, OutputTokens: 6}, StopReason: "max_tokens"}, "go", 5, 6, "max_tokens"},
		{"llms content response", struct {
			Choices []map[string]any
		}{[]map[string]any{{"Content": "ll", "StopReason": "stop", "GenerationInfo": map[string]any{"PromptTokens": 8, "CompletionTokens": 1}}}}, "ll", 8, 1, "stop"},
		{"langchain message", map[string]any{"content": "lc", "usage_metadata": map[string]any{"input_tokens": 1, "output_tokens": 1}}, "lc", 1, 1, ""},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			r := readResponse(tc.resp)
			if !r.ok || r.text != tc.text || r.finish != tc.finish {
				t.Errorf("read %+v, want text %q finish %q", r, tc.text, tc.finish)
			}
			u := kitParseUsage(r.usage)
			if u.Input != tc.input || u.Output != tc.output {
				t.Errorf("usage %+v, want %v/%v", u, tc.input, tc.output)
			}
		})
	}
	for _, unknown := range []any{nil, 42, struct{ X int }{1}, map[string]any{"foo": "bar"}, []byte("not json"), func() {}} {
		if r := readResponse(unknown); r.ok {
			t.Errorf("%T read as known: %+v", unknown, r)
		}
	}
}

// --- who owns the linked variation (_ldMeta.managedInCode) ----------------

func TestParseMetaManagedInCode(t *testing.T) {
	yes, no := true, false
	cases := []struct {
		name  string
		meta  map[string]any
		want  *bool
		owned bool
	}{
		{"absent", map[string]any{}, nil, true},
		{"true", map[string]any{"managedInCode": true}, &yes, true},
		{"false", map[string]any{"managedInCode": false}, &no, false},
		{"string", map[string]any{"managedInCode": "false"}, nil, true},
		{"number", map[string]any{"managedInCode": 0.0}, nil, true},
		{"null", map[string]any{"managedInCode": nil}, nil, true},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			tc.meta["enabled"] = true
			m := parseMeta(tc.meta)
			if !reflect.DeepEqual(m.ManagedInCode, tc.want) || m.codeOwned() != tc.owned {
				t.Errorf("ManagedInCode %v owned %v, want %v %v", m.ManagedInCode, m.codeOwned(), tc.want, tc.owned)
			}
			// A shadow variation reads it the same way, and a non-boolean value
			// does not fail the shadow.
			raw := shadowCandidate()
			for k, v := range tc.meta {
				raw["_ldMeta"].(map[string]any)[k] = v
			}
			_, sm, ok := shadowVariation(raw)
			if !ok || !reflect.DeepEqual(sm.ManagedInCode, tc.want) {
				t.Errorf("shadow variation ok %v ManagedInCode %v", ok, sm.ManagedInCode)
			}
		})
	}
}

// withOwnership is the linked variation with _ldMeta.managedInCode set to
// value; absent leaves the field out.
func withOwnership(value any, absent bool) map[string]any {
	v := linkedVariation(nil)
	if !absent {
		v["_ldMeta"].(map[string]any)["managedInCode"] = value
	}
	return v
}

// The code's prompt differs from the variation's in these tests, so whose
// content runs is visible.
func driftedArgs() ResolvePromptArgs {
	a := codeArgs()
	a.Prompt = Prompt{Text: "The code's newer prompt."}
	return a
}

func TestResolvePromptCodeOwnedLinkedVariation(t *testing.T) {
	cases := []struct {
		name   string
		value  any
		absent bool
	}{{"managedInCode true", true, false}, {"managedInCode absent", nil, true},
		{"managedInCode \"false\"", "false", false}, {"managedInCode 0", 0, false}, {"managedInCode null", nil, false}}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			d := withResolveFake(t, map[string]any{"cfg": withOwnership(tc.value, tc.absent)})
			exp := withStampedSpans(t)
			args := driftedArgs()
			rp, err := ResolvePrompt(bg, args)
			if err != nil {
				t.Fatal(err)
			}
			if rp.Source != ResolvedSourceLinked || rp.VariationKey != "code" || rp.Prompt.Text != args.Prompt.Text ||
				!reflect.DeepEqual(rp.Parameters, args.Parameters) {
				t.Fatalf("code-owned linked variation returned %+v", rp)
			}
			_, _ = rp.Track(bg, "hi", okCall("ok"))
			if succ := d.events("$ld:ai:generation:success"); len(succ) != 1 || succ[0].Data["variationKey"] != "code" {
				t.Errorf("success events %v", succ)
			}
			drift := false
			for _, s := range exp.GetSpans() {
				drift = drift || (s.Name == "invoke_agent" && spanAttr(s, codeDriftAttribute) == "true")
			}
			if !drift {
				t.Error("a code-owned linked variation that differs has no drift attribute")
			}
		})
	}
}

func TestResolvePromptLaunchDarklyOwnedLinkedVariation(t *testing.T) {
	d := withResolveFake(t, map[string]any{"cfg": withOwnership(false, false)})
	exp := withStampedSpans(t)
	logs := recordLogs(t)
	args := driftedArgs()
	before := snapshot(t, args)
	for range 2 {
		rp, err := ResolvePrompt(bg, args)
		if err != nil {
			t.Fatal(err)
		}
		// LaunchDarkly's content, rendered and mapped as for another variation.
		if rp.Source != ResolvedSourceVariation || rp.VariationKey != "code" {
			t.Fatalf("source %q variation %q", rp.Source, rp.VariationKey)
		}
		if rp.Prompt.Text != "You are a brief helper." || rp.Model != "gpt-code" || rp.Provider != "OpenAI" {
			t.Errorf("content %+v", rp)
		}
		if want := map[string]any{"temperature": 0.9, "top_p": 0.8}; !reflect.DeepEqual(rp.Parameters, want) {
			t.Errorf("parameters %v, want %v", rp.Parameters, want)
		}
		_, _ = rp.Track(bg, "hi", okCall("ok"))
	}
	if snapshot(t, args) != before {
		t.Error("the code's values were mutated")
	}
	for _, e := range d.events("$ld:ai:generation:success") {
		if e.Data["variationKey"] != "code" || e.Data["version"] != 2.0 {
			t.Errorf("tracked under %v, want the linked variation", e.Data)
		}
	}
	if n := len(d.events("$ld:ai:generation:success")); n != 2 {
		t.Errorf("%d runs tracked, want 2", n)
	}
	for _, s := range exp.GetSpans() {
		if spanAttr(s, codeDriftAttribute) != "" {
			t.Errorf("a LaunchDarkly-owned linked variation has the drift attribute on %s", s.Name)
		}
	}
	if n := logs.matching(slog.LevelInfo, "differs"); n != 0 {
		t.Errorf("drift logged %d times", n)
	}
	if n := logs.matching(slog.LevelInfo, "owned by LaunchDarkly"); n != 1 {
		t.Errorf("ownership logged %d times, want once", n)
	}
}

// Ownership is read on every evaluation: a flip between two calls takes
// effect on the next call.
func TestResolvePromptOwnershipFlipsBetweenCalls(t *testing.T) {
	d := withResolveFake(t, map[string]any{"cfg": withOwnership(true, false)})
	logs := recordLogs(t)
	args := driftedArgs()
	first, _ := ResolvePrompt(bg, args)
	d.mu.Lock()
	d.variations["cfg"] = withOwnership(false, false)
	d.mu.Unlock()
	second, _ := ResolvePrompt(bg, args)
	if first.Source != ResolvedSourceLinked || first.Prompt.Text != args.Prompt.Text {
		t.Errorf("first call %+v, want the code's content", first)
	}
	if second.Source != ResolvedSourceVariation || second.Prompt.Text != "You are a brief helper." {
		t.Errorf("second call %+v, want LaunchDarkly's content", second)
	}
	if n := logs.matching(slog.LevelInfo, "owned by LaunchDarkly"); n != 1 {
		t.Errorf("ownership logged %d times, want once", n)
	}
}

// managedInCode is read only for the linked variation.
func TestResolvePromptOwnershipIgnoredOnAnotherVariation(t *testing.T) {
	v := otherVariation(nil)
	v["_ldMeta"].(map[string]any)["managedInCode"] = true
	withResolveFake(t, map[string]any{"cfg": v})
	rp, _ := ResolvePrompt(bg, codeArgs())
	if rp.Source != ResolvedSourceVariation || rp.VariationKey != "candidate" || rp.Prompt.Text != "Be brief for user-123." {
		t.Errorf("another variation with managedInCode true returned %+v", rp)
	}
}

// panicMarshaler fails while a template renders it.
type panicMarshaler struct{}

func (panicMarshaler) MarshalJSON() ([]byte, error) { panic("cannot encode") }

// Content that cannot be converted runs the code's own values, untracked,
// with one warning: on a LaunchDarkly-owned linked variation and on another
// variation.
func TestResolvePromptContentThatCannotBeConvertedFallsBack(t *testing.T) {
	for name, variation := range map[string]map[string]any{
		"LaunchDarkly-owned linked variation": withOwnership(false, false),
		"another variation":                   otherVariation(nil),
	} {
		t.Run(name, func(t *testing.T) {
			d := withResolveFake(t, map[string]any{"cfg": variation})
			logs := recordLogs(t)
			args := driftedArgs()
			args.Variables = map[string]any{"tone": panicMarshaler{}}
			for range 2 {
				rp, err := ResolvePrompt(bg, args)
				if err != nil {
					t.Fatal(err)
				}
				if rp.Source != ResolvedSourceFallback || rp.Prompt.Text != args.Prompt.Text || rp.VariationKey != "" {
					t.Fatalf("returned %+v, want the code's fallback", rp)
				}
				_, _ = rp.Track(bg, "hi", okCall("ok"))
			}
			if ev := aiEvents(d.fakeLD); len(ev) != 0 {
				t.Errorf("tracked %v", ev)
			}
			if n := logs.matching(slog.LevelWarn, "cannot be converted"); n != 1 {
				t.Errorf("warned %d times, want once", n)
			}
		})
	}
}

// A linked run whose code names a model and provider other than the
// variation's records the code's on its events, as on its span: the call
// ran the code's model. The variation's model config key is left off.
func TestResolvedPromptLinkedRunTracksTheCodesModel(t *testing.T) {
	v := linkedVariation(nil)
	v["_ldMeta"].(map[string]any)["modelKey"] = "gpt-code-config"
	d := withResolveFake(t, map[string]any{"cfg": v})
	exp := withStampedSpans(t)
	args := codeArgs()
	args.Model, args.Provider = "claude-mine", "Anthropic"
	rp, _ := ResolvePrompt(bg, args)
	if rp.Source != ResolvedSourceLinked {
		t.Fatalf("source %s, want linked", rp.Source)
	}
	if _, err := rp.Track(bg, "hi", okCall(anthropicResponse())); err != nil {
		t.Fatal(err)
	}
	events := aiEvents(d.fakeLD)
	if len(events) == 0 {
		t.Fatal("no events")
	}
	for _, e := range events {
		if e.Data["modelName"] != "claude-mine" || e.Data["providerName"] != "Anthropic" {
			t.Errorf("%s model %v provider %v, want the code's claude-mine and Anthropic", e.Event, e.Data["modelName"], e.Data["providerName"])
		}
		if _, has := e.Data["modelKey"]; has {
			t.Errorf("%s carries the variation's modelKey %v", e.Event, e.Data["modelKey"])
		}
		if e.Data["variationKey"] != "code" {
			t.Errorf("%s variation %v, want the linked one", e.Event, e.Data["variationKey"])
		}
	}
	for _, s := range exp.GetSpans() {
		if s.Name == "invoke_agent" && spanAttr(s, "gen_ai.request.model") != "claude-mine" {
			t.Errorf("root request model %q, want claude-mine", spanAttr(s, "gen_ai.request.model"))
		}
	}
}

// A run's events and root span name the model that ran, and keep the
// variation's model config key and version only when that model is the
// variation's: a linked run whose code runs another model drops them, a
// linked run on the same model and a served variation that is not the
// linked one keep them.
func TestResolvedPromptReportsTheModelThatRan(t *testing.T) {
	stamped := func(v map[string]any) map[string]any {
		v["model"] = map[string]any{"name": "gpt-4o"}
		v["provider"] = map[string]any{"name": "OpenAI"}
		meta := v["_ldMeta"].(map[string]any)
		meta["modelKey"], meta["modelVersion"] = "gpt-4o-key", 2
		return v
	}
	chatResponse := map[string]any{"choices": []any{map[string]any{
		"message": map[string]any{"role": "assistant", "content": "hi"}, "finish_reason": "stop"}},
		"usage": map[string]any{"prompt_tokens": 3, "completion_tokens": 4, "total_tokens": 7}}
	for _, tc := range []struct {
		name       string
		variation  map[string]any
		codeModel  string
		source     ResolvedSource
		wantModel  string
		wantStamps bool
	}{
		{"linked, the code runs another model", stamped(linkedVariation(nil)), "gpt-4o-mini", ResolvedSourceLinked, "gpt-4o-mini", false},
		{"linked, the code runs the variation's model", stamped(linkedVariation(nil)), "gpt-4o", ResolvedSourceLinked, "gpt-4o", true},
		{"another variation served", stamped(otherVariation(nil)), "gpt-4o-mini", ResolvedSourceVariation, "gpt-4o", true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			d := withResolveFake(t, map[string]any{"cfg": tc.variation})
			exp := withStampedSpans(t)
			args := codeArgs()
			args.Model, args.Provider = tc.codeModel, "OpenAI"
			rp, _ := ResolvePrompt(bg, args)
			if rp.Source != tc.source {
				t.Fatalf("source %s, want %s", rp.Source, tc.source)
			}
			if _, err := rp.Track(bg, "hi", okCall(chatResponse)); err != nil {
				t.Fatal(err)
			}
			events := aiEvents(d.fakeLD)
			if len(events) == 0 {
				t.Fatal("no events")
			}
			for _, e := range events {
				if e.Data["modelName"] != tc.wantModel {
					t.Errorf("%s model %v, want %s", e.Event, e.Data["modelName"], tc.wantModel)
				}
				key, hasKey := e.Data["modelKey"]
				version, hasVersion := e.Data["modelVersion"]
				if tc.wantStamps && (key != "gpt-4o-key" || version != 2.0) {
					t.Errorf("%s modelKey %v modelVersion %v, want the variation's gpt-4o-key and 2", e.Event, key, version)
				}
				if !tc.wantStamps && (hasKey || hasVersion) {
					t.Errorf("%s carries the variation's modelKey %v and modelVersion %v for a model that did not run", e.Event, key, version)
				}
			}
			roots := 0
			for _, s := range exp.GetSpans() {
				if s.Name != "invoke_agent" {
					continue
				}
				roots++
				for _, attr := range []string{"gen_ai.request.model", "gen_ai.response.model"} {
					if got := spanAttr(s, attr); got != tc.wantModel {
						t.Errorf("root %s %q, want %s", attr, got, tc.wantModel)
					}
				}
			}
			if roots != 1 {
				t.Errorf("%d invoke_agent spans, want 1", roots)
			}
		})
	}
}

// Track records the whole run before it starts the run's judges: a judge
// handler always finds its run's generation, duration and token events
// already tracked.
func TestResolvedPromptJudgesStartAfterTheRunIsRecorded(t *testing.T) {
	d := withResolveFake(t, judgedVariations())
	var mu sync.Mutex
	var missing []string
	judged := 0
	judge := createHandler(ProvidesFor{"Judge", ModeMessages}, func(context.Context, HandlerRequest) (HandlerResult, error) {
		mu.Lock()
		defer mu.Unlock()
		judged++
		// The nth judge to start needs n of each of the served runs' events.
		for _, ev := range []string{"$ld:ai:generation:success", "$ld:ai:duration:total", "$ld:ai:tokens:total"} {
			n := 0
			for _, e := range d.events(ev) {
				if e.Data["configKey"] == "cfg" {
					n++
				}
			}
			if n < judged {
				missing = append(missing, ev)
			}
		}
		return HandlerResult{Output: `{"score":0.8,"reasoning":"good"}`}, nil
	}, nil, CaptureDefault)
	args := codeArgs()
	args.Handlers = []*ProviderHandler{judge}
	rp, _ := ResolvePrompt(bg, args)
	for range 50 {
		_, _ = rp.Track(bg, "the question", okCall(anthropicResponse()))
	}
	backgroundRunning.Wait()
	mu.Lock()
	defer mu.Unlock()
	if judged != 50 || len(missing) != 0 {
		t.Errorf("judged %d of 50 runs; a judge ran before the run recorded %v", judged, missing)
	}
}

// A served variation that defines no prompt keeps the code's prompt, in
// either shape, and still applies its own model, provider and parameters;
// the run is tracked under the served variation.
func TestResolvePromptVariationWithoutAPromptKeepsTheCodes(t *testing.T) {
	codeMessages := []Message{{Role: "system", Text: "code system"}, {Role: "user", Text: "code turn"}}
	for _, tc := range []struct {
		name   string
		strip  func(v map[string]any)
		prompt Prompt
	}{
		{"empty instructions, instruction string", func(v map[string]any) { v["instructions"] = "" }, Prompt{Text: codePromptText}},
		{"missing instructions, instruction string", func(v map[string]any) { delete(v, "instructions") }, Prompt{Text: codePromptText}},
		{"empty instructions, message list", func(v map[string]any) { v["instructions"] = "" }, Prompt{Messages: codeMessages}},
		{"missing instructions, message list", func(v map[string]any) { delete(v, "instructions") }, Prompt{Messages: codeMessages}},
		{"classifiers only: empty messages, no instructions", func(v map[string]any) { delete(v, "instructions"); v["messages"] = []any{} }, Prompt{Text: codePromptText}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			v := otherVariation(nil)
			tc.strip(v)
			d := withResolveFake(t, map[string]any{"cfg": v})
			args := codeArgs()
			args.Prompt = tc.prompt
			rp, _ := ResolvePrompt(bg, args)
			if !reflect.DeepEqual(rp.Prompt, tc.prompt) {
				t.Errorf("prompt %+v, want the code's %+v", rp.Prompt, tc.prompt)
			}
			if rp.Source != ResolvedSourceVariation || rp.VariationKey != "candidate" || rp.Model != "claude-x" || rp.Provider != "Anthropic" ||
				rp.Parameters["max_tokens"] != 100.0 || rp.Parameters["temperature"] != 0.5 || rp.Parameters["top_p"] != 0.8 {
				t.Errorf("resolved %+v, want the variation's model, provider and parameters", rp)
			}
			if tc.prompt.isMessages() {
				rp.Prompt.Messages[0].Text = "changed"
				if args.Prompt.Messages[0].Text != "code system" {
					t.Error("the resolved prompt shares the code's messages")
				}
			}
			if _, err := rp.Track(bg, "hi", okCall(anthropicResponse())); err != nil {
				t.Fatal(err)
			}
			if ok := d.events("$ld:ai:generation:success"); len(ok) != 1 || ok[0].Data["variationKey"] != "candidate" {
				t.Errorf("success events %v, want one under the served variation", ok)
			}
		})
	}
}

// A variation with empty instructions and messages runs its messages. An
// instruction string can take only system messages, so a variation whose
// messages are all user or assistant turns keeps the code's prompt there,
// with the one warning for dropped messages.
func TestResolvePromptEmptyInstructionsWithMessages(t *testing.T) {
	v := otherVariation(map[string]any{"instructions": "", "messages": []any{
		map[string]any{"role": "user", "content": "Hello {{tone}}."},
	}})
	t.Run("a message list runs them", func(t *testing.T) {
		d := withResolveFake(t, map[string]any{"cfg": v})
		args := codeArgs()
		args.Prompt = Prompt{Messages: []Message{{Role: "system", Text: "code"}}}
		rp, _ := ResolvePrompt(bg, args)
		want := []Message{{Role: "user", Text: "Hello brief."}}
		if !reflect.DeepEqual(rp.Prompt.Messages, want) || rp.Source != ResolvedSourceVariation {
			t.Errorf("prompt %+v source %s, want %+v from the variation", rp.Prompt.Messages, rp.Source, want)
		}
		_, _ = rp.Track(bg, "hi", okCall(anthropicResponse()))
		if ok := d.events("$ld:ai:generation:success"); len(ok) != 1 || ok[0].Data["variationKey"] != "candidate" {
			t.Errorf("success events %v, want one under the served variation", ok)
		}
	})
	t.Run("an instruction string keeps the code's prompt", func(t *testing.T) {
		d := withResolveFake(t, map[string]any{"cfg": v})
		logs := recordLogs(t)
		for range 2 {
			rp, _ := ResolvePrompt(bg, codeArgs())
			if rp.Prompt.Text != codePromptText || rp.Prompt.isMessages() || rp.Model != "claude-x" {
				t.Errorf("prompt %+v model %s, want the code's prompt with the variation's model", rp.Prompt, rp.Model)
			}
			_, _ = rp.Track(bg, "hi", okCall(anthropicResponse()))
		}
		if n := logs.matching(slog.LevelWarn, "dropped"); n != 1 {
			t.Errorf("dropped messages warned %d times, want once", n)
		}
		if ok := d.events("$ld:ai:generation:success"); len(ok) != 2 || ok[0].Data["variationKey"] != "candidate" {
			t.Errorf("success events %v, want two under the served variation", ok)
		}
	})
}

// Only an absent instructions key and absent or empty messages define no
// prompt: malformed instructions or messages still make the variation
// invalid, so the code runs untracked.
func TestResolvePromptMalformedPromptFieldsAreInvalid(t *testing.T) {
	for name, strip := range map[string]func(v map[string]any){
		"numeric instructions": func(v map[string]any) { v["instructions"] = 3.0 },
		"object instructions":  func(v map[string]any) { v["instructions"] = map[string]any{"text": "x"} },
		"array instructions":   func(v map[string]any) { v["instructions"] = []any{"x"} },
		"boolean instructions": func(v map[string]any) { v["instructions"] = true },
		"messages not a list":  func(v map[string]any) { delete(v, "instructions"); v["messages"] = "x" },
	} {
		t.Run(name, func(t *testing.T) {
			v := otherVariation(nil)
			strip(v)
			d := withResolveFake(t, map[string]any{"cfg": v})
			rp, _ := ResolvePrompt(bg, codeArgs())
			if rp.Source != ResolvedSourceFallback || rp.Model != "gpt-code" {
				t.Errorf("source %s model %s, want the code's fallback", rp.Source, rp.Model)
			}
			_, _ = rp.Track(bg, "hi", okCall(anthropicResponse()))
			if n := len(aiEvents(d.fakeLD)); n != 0 {
				t.Errorf("an invalid variation tracked %d events", n)
			}
		})
	}
}

// Every event of a ResolvedPrompt.Track run names the path that produced it,
// so it can be told apart from a Config run's.
func TestResolvedPromptTrackMarksResolveSource(t *testing.T) {
	sources := func(events []trackCall) map[any]bool {
		out := map[any]bool{}
		for _, e := range events {
			out[e.Data["resolveSource"]] = true
		}
		return out
	}
	t.Run("a linked run is linked", func(t *testing.T) {
		d := withResolveFake(t, map[string]any{"cfg": linkedVariation(nil)})
		rp, _ := ResolvePrompt(bg, codeArgs())
		if rp.Source != ResolvedSourceLinked {
			t.Fatalf("source %q", rp.Source)
		}
		_, _ = rp.Track(bg, "hi", okCall(anthropicResponse()))
		events := aiEvents(d.fakeLD)
		if got := sources(events); len(events) == 0 || len(got) != 1 || !got["linked"] {
			t.Errorf("resolveSource on the run's events: %v", got)
		}
	})
	t.Run("another variation is variation", func(t *testing.T) {
		d := withResolveFake(t, map[string]any{"cfg": otherVariation(nil)})
		rp, _ := ResolvePrompt(bg, codeArgs())
		if rp.Source != ResolvedSourceVariation {
			t.Fatalf("source %q", rp.Source)
		}
		_, _ = rp.Track(bg, "hi", okCall(anthropicResponse()))
		events := aiEvents(d.fakeLD)
		if got := sources(events); len(events) == 0 || len(got) != 1 || !got["variation"] {
			t.Errorf("resolveSource on the run's events: %v", got)
		}
	})
	t.Run("a judge score of the run carries it", func(t *testing.T) {
		d := withResolveFake(t, judgedVariations())
		release := make(chan struct{})
		close(release)
		var mu sync.Mutex
		var seen []HandlerRequest
		args := codeArgs()
		args.Handlers = []*ProviderHandler{judgeStub(release, &seen, &mu)}
		rp, _ := ResolvePrompt(bg, args)
		_, _ = rp.Track(bg, "q", okCall(anthropicResponse()))
		backgroundRunning.Wait()
		scores := scoreEvents(d.fakeLD)
		if len(scores) != 1 || scores[0].Data["resolveSource"] != "linked" {
			t.Errorf("scores %v", scores)
		}
	})
	t.Run("a shadow's events do not carry it", func(t *testing.T) {
		d := withResolveFake(t, map[string]any{"cfg": shadowedLinked()})
		b := &shadowStub{out: "shadow"}
		args := codeArgs()
		args.Handlers = []*ProviderHandler{b.handler("Anthropic")}
		rp, _ := ResolvePrompt(bg, args)
		_, _ = rp.Track(bg, "q", okCall("served"))
		backgroundRunning.Wait()
		shadow := d.events("$ld:ai-shadow:generation:success")
		if len(shadow) != 1 {
			t.Fatalf("shadow events %v", shadow)
		}
		if _, ok := shadow[0].Data["resolveSource"]; ok {
			t.Errorf("shadow event carries resolveSource: %v", shadow[0].Data)
		}
	})
	t.Run("a Config run does not carry it", func(t *testing.T) {
		f := withFake(t, map[string]any{"cfg": enabledConfig("Anthropic", "completion", nil)})
		h := stubHandler("Anthropic", ModeMessages, "hi", nil, nil)
		if _, err := Config(ConfigArgs{Key: "cfg", Handlers: []*ProviderHandler{h}}).Invoke(bg, "q", userCtx); err != nil {
			t.Fatal(err)
		}
		events := aiEvents(f)
		if len(events) == 0 {
			t.Fatal("no events")
		}
		for _, e := range events {
			if _, ok := e.Data["resolveSource"]; ok {
				t.Errorf("%s carries resolveSource: %v", e.Event, e.Data)
			}
		}
	})
}
