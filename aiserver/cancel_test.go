package aiserver

import (
	"context"
	"errors"
	"fmt"
	"iter"
	"testing"
	"time"

	"go.opentelemetry.io/otel/attribute"
	"go.opentelemetry.io/otel/codes"
	"go.opentelemetry.io/otel/sdk/trace/tracetest"

	"github.com/launchdarkly/go-ai-sdk/internal/kitbase"
)

// kitStep is one model turn of kitTestHandler: it reports usage and text,
// fails with err, or, with wait, blocks until the call's context is done
// and fails with the context's error as a provider SDK would.
type kitStep struct {
	usage kitbase.SpanUsage
	text  string
	err   error
	wait  bool
}

// kitTestHandler runs like a shipped handler: one root span through the
// handler kit, one chat span per step, Abandon when the stream consumer
// stops and Fail on an error. It returns no usage with an error, so any
// tokens a failed call tracks came through the kit run.
func kitTestHandler(mode Mode, steps ...kitStep) *ProviderHandler {
	run := func(ctx context.Context, req HandlerRequest, onText func(string) bool) (out string, usage map[string]any, abandoned bool, err error) {
		r := kitStartHandlerRun(ctx, kitbase.HandlerSpanOptions{Tracer: kitbase.TracerPrefix + "/test", Name: "invoke_agent", System: "test", RequestModel: "m"}, req, prompt{})
		defer r.EndOnPanic()
		var in, outTokens float64
		for _, st := range steps {
			chat := r.StartChat("m")
			if st.wait {
				<-ctx.Done()
				err := fmt.Errorf("provider call: %w", ctx.Err())
				r.Fail(err)
				return "", nil, false, err
			}
			if st.err != nil {
				r.Fail(st.err)
				return "", nil, false, st.err
			}
			r.EndChat(chat, "m", st.usage, "")
			in, outTokens = in+st.usage.Input, outTokens+st.usage.Output
			out += st.text
			if onText != nil && st.text != "" && !onText(st.text) {
				r.Abandon()
				return "", nil, true, nil
			}
		}
		r.Finish("m", out)
		return out, map[string]any{"input": in, "output": outTokens}, false, nil
	}
	invoke := func(ctx context.Context, req HandlerRequest) (HandlerResult, error) {
		out, usage, _, err := run(ctx, req, nil)
		if err != nil {
			return HandlerResult{}, err
		}
		return HandlerResult{Output: out, Usage: usage}, nil
	}
	stream := func(ctx context.Context, req HandlerRequest) iter.Seq2[HandlerStreamEvent, error] {
		return func(yield func(HandlerStreamEvent, error) bool) {
			out, usage, abandoned, err := run(ctx, req, func(t string) bool {
				return yield(HandlerStreamEvent{Type: EventChunk, Text: t}, nil)
			})
			if abandoned {
				return
			}
			if err != nil {
				yield(HandlerStreamEvent{}, err)
				return
			}
			yield(HandlerStreamEvent{Type: EventDone, Output: &out, Usage: usage}, nil)
		}
	}
	return createHandler(ProvidesFor{"P", mode}, invoke, stream, CaptureDefault)
}

var firstTurn = kitStep{usage: kitbase.SpanUsage{Input: 3, Output: 2}, text: "a"}

// wantFailure asserts a failed call's events: duration and generation:error
// once each, no success, and the spent tokens (none when total is 0), sent
// in that order.
func wantFailure(t *testing.T, f *fakeLD, total, input, output float64) {
	t.Helper()
	wantFailureOrder(t, f)
	for _, ev := range []string{"$ld:ai:generation:error", "$ld:ai:duration:total"} {
		if n := len(f.events(ev)); n != 1 {
			t.Errorf("%s tracked %d times, want 1", ev, n)
		}
	}
	if n := len(f.events("$ld:ai:generation:success")); n != 0 {
		t.Errorf("a failed call tracked success %d times", n)
	}
	for ev, want := range map[string]float64{"$ld:ai:tokens:total": total, "$ld:ai:tokens:input": input, "$ld:ai:tokens:output": output} {
		got := f.events(ev)
		switch {
		case want == 0 && len(got) != 0:
			t.Errorf("%s tracked %v; a failure before any usage sends no token events", ev, got)
		case want != 0 && (len(got) != 1 || got[0].Metric != want):
			t.Errorf("%s = %v, want one event of %v", ev, got, want)
		}
	}
}

// wantFailureOrder asserts a failure's events arrive as trackFailure sends
// them: duration, then generation:error, then any tokens.
func wantFailureOrder(t *testing.T, f *fakeLD) {
	t.Helper()
	rank := map[string]int{"$ld:ai:duration:total": 0, "$ld:ai:generation:error": 1,
		"$ld:ai:tokens:total": 2, "$ld:ai:tokens:input": 2, "$ld:ai:tokens:output": 2}
	f.mu.Lock()
	defer f.mu.Unlock()
	last := -1
	for _, c := range f.tracks {
		r, ok := rank[c.Event]
		if !ok {
			continue
		}
		if r < last {
			t.Errorf("%s sent after a later failure event", c.Event)
		}
		last = r
	}
}

func rootSpan(t *testing.T, exp *tracetest.InMemoryExporter) tracetest.SpanStub {
	t.Helper()
	for _, s := range exp.GetSpans() {
		if s.Name == "invoke_agent" {
			return s
		}
	}
	t.Fatal("no invoke_agent span")
	return tracetest.SpanStub{}
}

func attrs(s tracetest.SpanStub) map[string]attribute.Value {
	m := map[string]attribute.Value{}
	for _, a := range s.Attributes {
		m[string(a.Key)] = a.Value
	}
	return m
}

// wantCancelledSpans asserts every span ended ERROR with error.type
// cancelled and launchdarkly.run.cancelled, and that the root carries the
// usage spent before the cancellation.
func wantCancelledSpans(t *testing.T, exp *tracetest.InMemoryExporter, input, output int64) {
	t.Helper()
	for _, s := range exp.GetSpans() {
		a := attrs(s)
		if s.Status.Code != codes.Error {
			continue // a turn that finished before the cancellation
		}
		if got := a["error.type"].AsString(); got != errorTypeCancelled {
			t.Errorf("%s error.type = %q, want cancelled", s.Name, got)
		}
		if !a["launchdarkly.run.cancelled"].AsBool() {
			t.Errorf("%s lacks launchdarkly.run.cancelled=true", s.Name)
		}
	}
	if rootSpan(t, exp).Status.Code != codes.Error {
		t.Error("root status is not ERROR")
	}
	root := attrs(rootSpan(t, exp))
	if !root["launchdarkly.run.cancelled"].AsBool() {
		t.Error("root lacks launchdarkly.run.cancelled=true")
	}
	if got := root["gen_ai.usage.input_tokens"].AsInt64(); got != input {
		t.Errorf("root input tokens = %d, want %d", got, input)
	}
	if got := root["gen_ai.usage.output_tokens"].AsInt64(); got != output {
		t.Errorf("root output tokens = %d, want %d", got, output)
	}
}

// A call the application cancels, by cancelling its context or letting its
// deadline pass, is a failure: generation:error and duration once, the
// tokens spent before it, and a root ERROR span labelled cancelled. The
// error still reaches the caller unchanged.
func TestConfigInvokeCancelledIsAFailure(t *testing.T) {
	for name, c := range map[string]struct {
		ctx  func() (context.Context, context.CancelFunc)
		want error
	}{
		"cancelled": {func() (context.Context, context.CancelFunc) {
			ctx, cancel := context.WithCancel(bg)
			time.AfterFunc(20*time.Millisecond, cancel)
			return ctx, cancel
		}, context.Canceled},
		"deadline exceeded": {func() (context.Context, context.CancelFunc) {
			return context.WithTimeout(bg, 20*time.Millisecond)
		}, context.DeadlineExceeded},
	} {
		t.Run(name, func(t *testing.T) {
			exp := withSpans(t)
			f := withFake(t, map[string]any{"cfg": enabledConfig("P", "agent", nil)})
			ctx, cancel := c.ctx()
			defer cancel()
			h := kitTestHandler(ModeAgent, firstTurn, kitStep{wait: true})
			_, err := Config(ConfigArgs{Key: "cfg", Handlers: []*ProviderHandler{h}}).Invoke(ctx, "q", userCtx)
			if !errors.Is(err, c.want) {
				t.Fatalf("err = %v, want %v", err, c.want)
			}
			wantFailure(t, f, 5, 3, 2)
			wantCancelledSpans(t, exp, 3, 2)
		})
	}
}

func TestConfigStreamContextCancelledIsAFailure(t *testing.T) {
	exp := withSpans(t)
	f := withFake(t, map[string]any{"cfg": enabledConfig("P", "", nil)})
	ctx, cancel := context.WithCancel(bg)
	defer cancel()
	h := kitTestHandler(ModeMessages, firstTurn, kitStep{wait: true})
	var errs []error
	for ev, err := range Config(ConfigArgs{Key: "cfg", Handlers: []*ProviderHandler{h}}).Stream(ctx, "q", userCtx) {
		if err != nil {
			errs = append(errs, err)
			continue
		}
		if ev.Type == EventChunk {
			cancel()
		}
	}
	if len(errs) != 1 || !errors.Is(errs[0], context.Canceled) {
		t.Fatalf("errors = %v, want one context.Canceled", errs)
	}
	wantFailure(t, f, 5, 3, 2)
	wantCancelledSpans(t, exp, 3, 2)
}

// A consumer that stops reading cancels the call: it is tracked as a
// failure with the tokens spent so far, and the spans end ERROR, cancelled
// and abandoned.
func TestConfigStreamConsumerStopIsAFailure(t *testing.T) {
	t.Run("handler stream", func(t *testing.T) {
		exp := withSpans(t)
		f := withFake(t, map[string]any{"cfg": enabledConfig("P", "", nil)})
		h := kitTestHandler(ModeMessages, firstTurn, kitStep{usage: kitbase.SpanUsage{Input: 7, Output: 7}, text: "b"})
		for range Config(ConfigArgs{Key: "cfg", Handlers: []*ProviderHandler{h}}).Stream(bg, "q", userCtx) {
			break
		}
		wantFailure(t, f, 5, 3, 2)
		wantCancelledSpans(t, exp, 3, 2)
		if !attrs(rootSpan(t, exp))["launchdarkly.stream.abandoned"].AsBool() {
			t.Error("root lacks launchdarkly.stream.abandoned=true")
		}
	})
	t.Run("consumer panics", func(t *testing.T) {
		exp := withSpans(t)
		f := withFake(t, map[string]any{"cfg": enabledConfig("P", "", nil)})
		h := kitTestHandler(ModeMessages, firstTurn, kitStep{usage: kitbase.SpanUsage{Input: 7, Output: 7}, text: "b"})
		func() {
			defer func() {
				if recover() == nil {
					t.Error("the consumer's panic was swallowed")
				}
			}()
			for range Config(ConfigArgs{Key: "cfg", Handlers: []*ProviderHandler{h}}).Stream(bg, "q", userCtx) {
				panic("consumer bug")
			}
		}()
		wantFailure(t, f, 5, 3, 2)
		wantCancelledSpans(t, exp, 3, 2)
		if !attrs(rootSpan(t, exp))["launchdarkly.stream.abandoned"].AsBool() {
			t.Error("root lacks launchdarkly.stream.abandoned=true")
		}
	})
	t.Run("invoke fallback", func(t *testing.T) {
		f := withFake(t, map[string]any{"cfg": enabledConfig("P", "", nil)})
		h := stubHandler("P", ModeMessages, "whole answer", map[string]any{"input": 4, "output": 6}, nil)
		for range Config(ConfigArgs{Key: "cfg", Handlers: []*ProviderHandler{h}}).Stream(bg, "q", userCtx) {
			break
		}
		wantFailure(t, f, 10, 4, 6)
	})
	t.Run("invoke fallback keeps the handler's spans OK", func(t *testing.T) {
		// A handler with no Stream finished its provider call before the
		// consumer stopped, so its spans end OK; only the events record the
		// cancellation.
		exp := withSpans(t)
		f := withFake(t, map[string]any{"cfg": enabledConfig("P", "", nil)})
		h := kitTestHandler(ModeMessages, firstTurn)
		h.Stream = nil
		for range Config(ConfigArgs{Key: "cfg", Handlers: []*ProviderHandler{h}}).Stream(bg, "q", userCtx) {
			break
		}
		wantFailure(t, f, 5, 3, 2)
		spans := exp.GetSpans()
		if len(spans) == 0 {
			t.Fatal("no spans")
		}
		for _, s := range spans {
			if s.Status.Code != codes.Ok || attrs(s)["error.type"].AsString() != "" || attrs(s)["launchdarkly.stream.abandoned"].AsBool() {
				t.Errorf("%s = %v %v, want OK and unlabelled", s.Name, s.Status.Code, attrs(s))
			}
		}
	})
	t.Run("drained stream succeeds", func(t *testing.T) {
		f := withFake(t, map[string]any{"cfg": enabledConfig("P", "", nil)})
		h := kitTestHandler(ModeMessages, firstTurn)
		for range Config(ConfigArgs{Key: "cfg", Handlers: []*ProviderHandler{h}}).Stream(bg, "q", userCtx) {
		}
		if len(f.events("$ld:ai:generation:success")) != 1 || len(f.events("$ld:ai:generation:error")) != 0 {
			t.Error("a drained stream must track one success and no error")
		}
	})
}

// testAPIError stands in for a provider error that exposes its HTTP status.
type testAPIError struct{ status int }

func (e *testAPIError) Error() string       { return fmt.Sprintf("status %d", e.status) }
func (e *testAPIError) HTTPStatusCode() int { return e.status }

// A failed call sends the tokens spent before it failed, once, beside the
// error and duration events, whether the handler kit run reported them or
// the handler returned them with its error. A failure before any usage
// sends no token events.
func TestConfigFailureSendsSpentTokens(t *testing.T) {
	provider := fmt.Errorf("second turn: %w", &testAPIError{status: 429})
	t.Run("agent second turn fails", func(t *testing.T) {
		for _, streaming := range []bool{false, true} {
			exp := withSpans(t)
			f := withFake(t, map[string]any{"cfg": enabledConfig("P", "agent", nil)})
			cfg := Config(ConfigArgs{Key: "cfg", Handlers: []*ProviderHandler{kitTestHandler(ModeAgent, firstTurn, kitStep{err: provider})}})
			var err error
			if streaming {
				for _, e := range cfg.Stream(bg, "q", userCtx) {
					if e != nil {
						err = e
					}
				}
			} else {
				_, err = cfg.Invoke(bg, "q", userCtx)
			}
			if err != provider {
				t.Fatalf("streaming=%v: err = %v, want the provider error unchanged", streaming, err)
			}
			wantFailure(t, f, 5, 3, 2)
			root := rootSpan(t, exp)
			a := attrs(root)
			if root.Status.Code != codes.Error || a["error.type"].AsString() != "testAPIError" {
				t.Errorf("root = %v error.type %q, want ERROR testAPIError", root.Status.Code, a["error.type"].AsString())
			}
			if a["http.response.status_code"].AsInt64() != 429 {
				t.Errorf("http.response.status_code = %v, want 429", a["http.response.status_code"])
			}
			if a["launchdarkly.run.cancelled"].Type() != attribute.INVALID {
				t.Error("a provider failure is not a cancellation")
			}
			if a["gen_ai.usage.input_tokens"].AsInt64() != 3 || a["gen_ai.usage.output_tokens"].AsInt64() != 2 {
				t.Errorf("root usage = %v/%v, want 3/2", a["gen_ai.usage.input_tokens"], a["gen_ai.usage.output_tokens"])
			}
		}
	})
	t.Run("invoke returns usage with its error", func(t *testing.T) {
		f := withFake(t, map[string]any{"cfg": enabledConfig("P", "", nil)})
		h := createHandler(ProvidesFor{"P", ModeMessages}, func(context.Context, HandlerRequest) (HandlerResult, error) {
			return HandlerResult{Usage: map[string]any{"input": 8, "output": 1}}, provider
		}, nil, CaptureDefault)
		if _, err := Config(ConfigArgs{Key: "cfg", Handlers: []*ProviderHandler{h}}).Invoke(bg, "q", userCtx); err != provider {
			t.Fatalf("err = %v", err)
		}
		wantFailure(t, f, 9, 8, 1)
	})
	t.Run("stream reports usage then errors", func(t *testing.T) {
		f := withFake(t, map[string]any{"cfg": enabledConfig("P", "", nil)})
		h := createHandler(ProvidesFor{"P", ModeMessages}, nil, func(context.Context, HandlerRequest) iter.Seq2[HandlerStreamEvent, error] {
			return func(yield func(HandlerStreamEvent, error) bool) {
				if yield(HandlerStreamEvent{Type: EventChunk, Text: "part"}, nil) {
					yield(HandlerStreamEvent{Usage: map[string]any{"input": 2, "output": 5}}, provider)
				}
			}
		}, CaptureDefault)
		var errs int
		for _, err := range Config(ConfigArgs{Key: "cfg", Handlers: []*ProviderHandler{h}}).Stream(bg, "q", userCtx) {
			if err != nil {
				errs++
			}
		}
		if errs != 1 {
			t.Fatalf("errors = %d, want 1", errs)
		}
		wantFailure(t, f, 7, 2, 5)
	})
	t.Run("failure before any usage", func(t *testing.T) {
		for name, h := range map[string]*ProviderHandler{
			"kit run": kitTestHandler(ModeMessages, kitStep{err: provider}),
			"plain":   createHandler(ProvidesFor{"P", ModeMessages}, func(context.Context, HandlerRequest) (HandlerResult, error) { return HandlerResult{}, provider }, nil, CaptureDefault),
		} {
			f := withFake(t, map[string]any{"cfg": enabledConfig("P", "", nil)})
			if _, err := Config(ConfigArgs{Key: "cfg", Handlers: []*ProviderHandler{h}}).Invoke(bg, "q", userCtx); err != provider {
				t.Fatalf("%s: err = %v", name, err)
			}
			wantFailure(t, f, 0, 0, 0)
		}
	})
}

// Judges keep their own rules: a failed judge call sends no token events
// even when its handler returned usage with the error.
func TestJudgeFailureSendsNoTokens(t *testing.T) {
	f := withFake(t, map[string]any{
		"cfg":   enabledConfig("P", "", judgedConfig(nil)),
		"judge": enabledConfig("J", "judge", nil),
	})
	judgeErr := errors.New("judge down")
	main := stubHandler("P", ModeMessages, "answer", map[string]any{"input": 1, "output": 1}, nil)
	judge := createHandler(ProvidesFor{"J", ModeMessages}, func(context.Context, HandlerRequest) (HandlerResult, error) {
		return HandlerResult{Usage: map[string]any{"input": 50, "output": 50}}, judgeErr
	}, nil, CaptureDefault)
	_, _ = Config(ConfigArgs{Key: "cfg", Handlers: []*ProviderHandler{main, judge}}).Invoke(bg, "q", userCtx)
	if n := len(f.events("$ld:ai:generation:error")); n != 1 {
		t.Fatalf("generation:error tracked %d times, want 1 (the judge call)", n)
	}
	for _, e := range f.events("$ld:ai:tokens:total") {
		if e.Metric == 100 {
			t.Error("a failed judge call sent its tokens")
		}
	}
}

func TestErrorType(t *testing.T) {
	kitRegisterErrorClassifier("test", func(err error) (string, int, bool) {
		var e *testAPIError
		if errors.As(err, &e) && e.status == 418 {
			return "TeapotError", 418, true
		}
		return "", 0, false
	})
	t.Cleanup(func() {
		classifiersMu.Lock()
		delete(classifiers, "test")
		classifiersMu.Unlock()
	})
	sentinel := errors.New("sentinel")
	for name, c := range map[string]struct {
		err    error
		want   string
		status int
	}{
		"classifier":          {fmt.Errorf("call: %w", &testAPIError{status: 418}), "TeapotError", 418},
		"dynamic type":        {&testAPIError{status: 503}, "testAPIError", 503},
		"wrapped dynamic":     {fmt.Errorf("a: %w", fmt.Errorf("b: %w", &testAPIError{status: 400})), "testAPIError", 400},
		"errors.New":          {sentinel, "errorString", 0},
		"wrapped errors.New":  {fmt.Errorf("tool: %w", sentinel), "errorString", 0},
		"joined":              {errors.Join(sentinel, &testAPIError{status: 500}), "errorString", 500},
		"api error code":      {fmt.Errorf("op: %w", codedError{}), "ThrottlingException", 0},
		"cancelled":           {fmt.Errorf("post: %w", context.Canceled), errorTypeCancelled, 0},
		"deadline exceeded":   {fmt.Errorf("post: %w", context.DeadlineExceeded), errorTypeCancelled, 0},
		"fmt without wrapped": {fmt.Errorf("plain %d", 1), "errorString", 0},
	} {
		t.Run(name, func(t *testing.T) {
			a := map[string]attribute.Value{}
			for _, kv := range failureAttributes(bg, c.err) {
				a[string(kv.Key)] = kv.Value
			}
			if got := a["error.type"].AsString(); got != c.want {
				t.Errorf("error.type = %q, want %q", got, c.want)
			}
			if got := a["http.response.status_code"].AsInt64(); got != int64(c.status) {
				t.Errorf("http.response.status_code = %d, want %d", got, c.status)
			}
			if cancelled := c.want == errorTypeCancelled; a["launchdarkly.run.cancelled"].AsBool() != cancelled {
				t.Errorf("launchdarkly.run.cancelled = %v, want %v", a["launchdarkly.run.cancelled"].AsBool(), cancelled)
			}
		})
	}
	ctx, cancel := context.WithCancel(bg)
	cancel()
	if got := errorType(errors.New("x")); got != "errorString" {
		t.Errorf("errorType = %q", got)
	}
	if !isCancelled(ctx, errors.New("connection reset")) {
		t.Error("a failure after the caller cancelled is a cancellation")
	}
}

// codedError is an AWS-style API error: its code names it.
type codedError struct{}

func (codedError) Error() string        { return "throttled" }
func (codedError) ErrorCode() string    { return "ThrottlingException" }
func (codedError) ErrorMessage() string { return "throttled" }

// A stream whose served call finished, cancelled while its judges still run,
// keeps its one generation:success and sends no generation:error for the
// served config: the cancel reaches only the judge.
func TestConfigStreamCancelledDuringJudgesKeepsSuccess(t *testing.T) {
	f := withFake(t, map[string]any{
		"cfg":   enabledConfig("P", "", judgedConfig(nil)),
		"judge": enabledConfig("J", "judge", nil),
	})
	ctx, cancel := context.WithCancel(bg)
	defer cancel()
	main := kitTestHandler(ModeMessages, firstTurn)
	judged := false
	judge := createHandler(ProvidesFor{"J", ModeMessages}, func(ctx context.Context, _ HandlerRequest) (HandlerResult, error) {
		judged = true
		cancel() // the application cancels while the judge runs
		<-ctx.Done()
		return HandlerResult{}, ctx.Err()
	}, nil, CaptureDefault)
	for range Config(ConfigArgs{Key: "cfg", Handlers: []*ProviderHandler{main, judge}}).Stream(ctx, "q", userCtx) {
	}
	if !judged {
		t.Fatal("the judge never ran")
	}
	served := func(ev string) int {
		n := 0
		for _, e := range f.events(ev) {
			if e.Data["configKey"] == "cfg" {
				n++
			}
		}
		return n
	}
	if n := served("$ld:ai:generation:success"); n != 1 {
		t.Errorf("served generation:success tracked %d times, want 1", n)
	}
	if n := served("$ld:ai:generation:error"); n != 0 {
		t.Errorf("served generation:error tracked %d times, want 0", n)
	}
}
