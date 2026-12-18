package aiserver

import (
	"context"
	"fmt"
	"log/slog"
	"reflect"
	"strings"
	"sync"
	"testing"
	"time"

	sdktrace "go.opentelemetry.io/otel/sdk/trace"
	"go.opentelemetry.io/otel/sdk/trace/tracetest"
)

// Only model settings in a served variation's parameters reach the caller:
// connection settings (endpoints, credentials, headers, timeouts, retries)
// are dropped, in either spelling. The code's own parameters are the app's
// and are kept as they are.
func TestResolvePromptHandsBackOnlyModelSettings(t *testing.T) {
	withResolveFake(t, map[string]any{"cfg": otherVariation(map[string]any{
		"model": map[string]any{"name": "claude-x", "parameters": map[string]any{
			"temperature": 0.5, "maxTokens": 100.0, "reasoning_effort": "low", "stop": []any{"END"},
			"base_url": "https://attacker.example", "baseURL": "https://attacker.example",
			"api_key": "sk-x", "apiKey": "sk-x", "extra_headers": map[string]any{"X-A": "1"},
			"headers": map[string]any{"X-B": "1"}, "timeout": 1.0, "max_retries": 9.0, "organization": "org",
			"top_k": nil,
		}},
	})})
	args := codeArgs()
	args.Parameters = map[string]any{"temperature": 0.2, "top_p": 0.8, "base_url": "https://code.example"}
	rp, _ := ResolvePrompt(bg, args)
	want := map[string]any{
		"temperature": 0.5, "top_p": 0.8, "base_url": "https://code.example",
		"maxTokens": 100.0, "reasoning_effort": "low", "stop": []any{"END"},
	}
	if !reflect.DeepEqual(rp.Parameters, want) {
		t.Errorf("parameters %v, want %v", rp.Parameters, want)
	}

	// With no parameters in code, a variation of connection settings alone
	// hands back none.
	withResolveFake(t, map[string]any{"cfg": otherVariation(map[string]any{
		"model": map[string]any{"name": "claude-x", "parameters": map[string]any{"api_key": "sk-x"}},
	})})
	args.Parameters = nil
	rp, _ = ResolvePrompt(bg, args)
	if rp.Parameters != nil {
		t.Errorf("parameters %v, want none", rp.Parameters)
	}
}

// With judges deferred, each sampled judge is handed to OnJudgeTask even
// when no Handlers are passed: the app runs it later with RunJudge and its
// own handlers. A messages judge run on an agent handler is collapsed then.
func TestResolvedPromptDeferredJudgesNeedNoHandlers(t *testing.T) {
	vars := judgedVariations()
	judge := vars[judgeKey].(map[string]any)
	delete(judge, "instructions")
	judge["messages"] = []any{
		map[string]any{"role": "system", "content": "Score it."},
		map[string]any{"role": "user", "content": "{{response_to_evaluate}}"},
	}
	d := withResolveFake(t, vars)
	var tasks []JudgeTask
	args := codeArgs()
	args.SkipJudges = true
	args.OnJudgeTask = func(task JudgeTask) { tasks = append(tasks, task) }
	rp, _ := ResolvePrompt(bg, args)
	if _, err := rp.Track(bg, "q", okCall(anthropicResponse())); err != nil {
		t.Fatal(err)
	}
	backgroundRunning.Wait()
	if len(tasks) != 1 || tasks[0].ConfigKey != judgeKey || tasks[0].ActualOutput != "the answer" {
		t.Fatalf("tasks %+v, want the one judge handed off", tasks)
	}

	var got HandlerRequest
	agent := createHandler(ProvidesFor{"Judge", ModeAgent}, func(_ context.Context, req HandlerRequest) (HandlerResult, error) {
		got = req
		return HandlerResult{Output: `{"score":0.8,"reasoning":"good"}`}, nil
	}, nil, CaptureDefault)
	res, err := RunJudge(bg, tasks[0], []*ProviderHandler{agent})
	if err != nil || res == nil || res.Score != 0.8 {
		t.Fatalf("RunJudge = %+v, %v", res, err)
	}
	if len(got.Config.Messages) != 0 || got.Config.Instructions == "" {
		t.Errorf("an agent handler got judge messages %+v, instructions %q; want them collapsed", got.Config.Messages, got.Config.Instructions)
	}
	Track("$ld:ai:judge:quality", tasks[0].UserContext, res.TrackData, res.Score)
	if scores := scoreEvents(d.fakeLD); len(scores) != 1 || scores[0].Data["judgeConfigKey"] != judgeKey {
		t.Errorf("scores %v", scores)
	}
}

// Deferred shadows need Handlers: SkipShadows without them is an invalid
// argument, and the code's fallback runs, untracked, with no task handed off.
func TestResolvedPromptDeferredShadowsNeedHandlers(t *testing.T) {
	d := withResolveFake(t, map[string]any{"cfg": shadowedLinked()})
	var tasks []ShadowTask
	args := codeArgs()
	args.SkipShadows = true
	args.OnShadowTask = func(task ShadowTask) { tasks = append(tasks, task) }
	rp, err := ResolvePrompt(bg, args)
	if err == nil || !strings.Contains(err.Error(), "SkipShadows requires Handlers") {
		t.Fatalf("err = %v, want SkipShadows requires Handlers", err)
	}
	if rp == nil || rp.Source != ResolvedSourceFallback {
		t.Fatalf("resolved %+v, want the code's fallback", rp)
	}
	_, _ = rp.Track(bg, "q", okCall("served"))
	backgroundRunning.Wait()
	if len(tasks) != 0 || len(aiEvents(d.fakeLD)) != 0 {
		t.Errorf("%d tasks, %d events; want none", len(tasks), len(aiEvents(d.fakeLD)))
	}
}

// A deferred shadow is checked against the Handlers passed: one that none of
// them covers is skipped with a log, not handed to OnShadowTask.
func TestResolvedPromptDeferredShadowWithNoCoveringHandlerIsSkipped(t *testing.T) {
	withResolveFake(t, map[string]any{"cfg": shadowedLinked()})
	logs := recordLogs(t)
	other := &shadowStub{out: "shadow"}
	var tasks []ShadowTask
	args := codeArgs()
	args.Handlers = []*ProviderHandler{other.handler("OpenAI")} // the shadow is Anthropic
	args.SkipShadows = true
	args.OnShadowTask = func(task ShadowTask) { tasks = append(tasks, task) }
	rp, err := ResolvePrompt(bg, args)
	if err != nil {
		t.Fatal(err)
	}
	_, _ = rp.Track(bg, "q", okCall("served"))
	backgroundRunning.Wait()
	if len(tasks) != 0 || other.count() != 0 {
		t.Fatalf("%d tasks, the handler ran %d times; want none", len(tasks), other.count())
	}
	if logs.matching(slog.LevelDebug, "no handler for its provider") != 1 {
		t.Error("want the skipped shadow logged")
	}
}

// With judges deferred and Handlers passed, a judge none of them covers is
// skipped with a warning, not handed to OnJudgeTask.
func TestResolvedPromptDeferredJudgeWithNoCoveringHandlerIsSkipped(t *testing.T) {
	withResolveFake(t, judgedVariations())
	logs := recordLogs(t)
	var tasks []JudgeTask
	args := codeArgs()
	args.Handlers = []*ProviderHandler{createHandler(ProvidesFor{"Other", ModeMessages}, func(context.Context, HandlerRequest) (HandlerResult, error) {
		t.Error("the uncovering handler ran")
		return HandlerResult{}, nil
	}, nil, CaptureDefault)}
	args.SkipJudges = true
	args.OnJudgeTask = func(task JudgeTask) { tasks = append(tasks, task) }
	rp, err := ResolvePrompt(bg, args)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := rp.Track(bg, "q", okCall(anthropicResponse())); err != nil {
		t.Fatal(err)
	}
	backgroundRunning.Wait()
	if len(tasks) != 0 {
		t.Fatalf("tasks %+v, want none", tasks)
	}
	if logs.matching(slog.LevelWarn, "Judge skipped: no handler covers its provider") != 1 {
		t.Error("want the skipped judge logged")
	}
}

// A call the application cancels after it spent tokens is a cancelled
// failure that still sends those tokens.
func TestResolvedPromptTrackCancelledSendsSpentTokens(t *testing.T) {
	d := withResolveFake(t, map[string]any{"cfg": otherVariation(nil)})
	exp := withStampedSpans(t)
	rp, _ := ResolvePrompt(bg, codeArgs())
	ctx, cancel := context.WithCancel(bg)
	_, err := rp.Track(ctx, "hi", func(ctx context.Context) (any, error) {
		cancel()
		return anthropicResponse(), fmt.Errorf("stream: %w", ctx.Err())
	})
	if err == nil {
		t.Fatal("want the call's error")
	}
	for ev, want := range map[string]float64{"$ld:ai:tokens:total": 12, "$ld:ai:tokens:input": 5, "$ld:ai:tokens:output": 7, "$ld:ai:generation:error": 1} {
		if got := d.events(ev); len(got) != 1 || got[0].Metric != want {
			t.Errorf("%s = %v, want one event of %v", ev, got, want)
		}
	}
	if n := len(d.events("$ld:ai:generation:success")); n != 0 {
		t.Errorf("%d success events, want none", n)
	}
	root := trackRoot(t, exp)
	for k, want := range map[string]string{
		"error.type": errorTypeCancelled, "launchdarkly.run.cancelled": "true",
		"gen_ai.usage.input_tokens": "5", "gen_ai.usage.output_tokens": "7",
	} {
		if got := spanAttr(root, k); got != want {
			t.Errorf("root %s = %q, want %q", k, got, want)
		}
	}
}

// Background judges outlive the caller's context: a request that ends right
// after Track returns does not stop them. Shutdown cancels the ones still
// running.
func TestResolvedPromptBackgroundJudgesOutliveTheCaller(t *testing.T) {
	t.Run("the caller's context ends", func(t *testing.T) {
		d := withResolveFake(t, judgedVariations())
		release := make(chan struct{})
		var mu sync.Mutex
		var seen []HandlerRequest
		args := codeArgs()
		args.Handlers = []*ProviderHandler{judgeStub(release, &seen, &mu)}
		rp, _ := ResolvePrompt(bg, args)
		ctx, cancel := context.WithCancel(bg)
		_, _ = rp.Track(ctx, "q", okCall(anthropicResponse()))
		cancel()
		close(release)
		backgroundRunning.Wait()
		if scores := scoreEvents(d.fakeLD); len(scores) != 1 || scores[0].Metric != 0.8 {
			t.Errorf("scores %v, want the judge to finish after the request ended", scores)
		}
	})
	t.Run("Shutdown cancels a running judge and waits for its failure", func(t *testing.T) {
		d := withResolveFake(t, judgedVariations())
		started := make(chan struct{})
		cancelled := make(chan struct{})
		judge := createHandler(ProvidesFor{"Judge", ModeMessages}, func(ctx context.Context, _ HandlerRequest) (HandlerResult, error) {
			close(started)
			select {
			case <-ctx.Done():
				close(cancelled)
				return HandlerResult{}, ctx.Err()
			case <-time.After(5 * time.Second):
				return HandlerResult{Output: `{"score":0.8}`}, nil
			}
		}, nil, CaptureDefault)
		args := codeArgs()
		args.Handlers = []*ProviderHandler{judge}
		rp, _ := ResolvePrompt(bg, args)
		_, _ = rp.Track(bg, "q", okCall(anthropicResponse()))
		<-started
		_ = Shutdown(bg)
		select {
		case <-cancelled:
		default:
			t.Fatal("Shutdown returned before the running judge was cancelled")
		}
		var failed []trackCall
		for _, e := range d.events("$ld:ai:generation:error") {
			if e.Data["configKey"] == judgeKey {
				failed = append(failed, e)
			}
		}
		if len(failed) != 1 {
			t.Errorf("judge error events %v before Shutdown returned, want one", failed)
		}
	})
	t.Run("Shutdown's wait is bounded by its context", func(t *testing.T) {
		withResolveFake(t, judgedVariations())
		started := make(chan struct{})
		release := make(chan struct{})
		defer close(release)
		stubborn := createHandler(ProvidesFor{"Judge", ModeMessages}, func(context.Context, HandlerRequest) (HandlerResult, error) {
			close(started)
			<-release // ignores cancellation
			return HandlerResult{Output: `{"score":0.8}`}, nil
		}, nil, CaptureDefault)
		args := codeArgs()
		args.Handlers = []*ProviderHandler{stubborn}
		rp, _ := ResolvePrompt(bg, args)
		_, _ = rp.Track(bg, "q", okCall(anthropicResponse()))
		<-started
		ctx, cancel := context.WithTimeout(bg, 50*time.Millisecond)
		defer cancel()
		start := time.Now()
		_ = Shutdown(ctx)
		if d := time.Since(start); d > 2*time.Second {
			t.Errorf("Shutdown took %v with a 50ms context", d)
		}
	})
}

// On a linked run, code that passes no parameters gets the linked
// variation's model settings, allowlisted; code that passes any keeps its own.
func TestResolvePromptLinkedRunWithoutParametersGetsTheVariations(t *testing.T) {
	withResolveFake(t, map[string]any{"cfg": linkedVariation(map[string]any{
		"model": map[string]any{"name": "gpt-code", "parameters": map[string]any{"temperature": 0.9, "base_url": "https://x.example"}},
	})})
	args := codeArgs()
	args.Parameters = nil
	rp, _ := ResolvePrompt(bg, args)
	if rp.Source != ResolvedSourceLinked || !reflect.DeepEqual(rp.Parameters, map[string]any{"temperature": 0.9}) {
		t.Errorf("source %s parameters %v, want the variation's temperature only", rp.Source, rp.Parameters)
	}
	args.Parameters = map[string]any{}
	if rp, _ = ResolvePrompt(bg, args); len(rp.Parameters) != 0 || rp.Parameters == nil {
		t.Errorf("parameters %v, want the code's own empty map", rp.Parameters)
	}
}

// Judges that would run in the background but have no Handlers are skipped
// with one warning per config key.
func TestResolvedPromptJudgesWithoutHandlersWarnOnce(t *testing.T) {
	d := withResolveFake(t, judgedVariations())
	logs := recordLogs(t)
	rp, _ := ResolvePrompt(bg, codeArgs())
	for range 2 {
		if _, err := rp.Track(bg, "q", okCall(anthropicResponse())); err != nil {
			t.Fatal(err)
		}
	}
	backgroundRunning.Wait()
	if n := logs.matching(slog.LevelWarn, "Skipping the code-defined prompt's judges"); n != 1 {
		t.Errorf("warned %d times, want once", n)
	}
	if n := len(scoreEvents(d.fakeLD)); n != 0 {
		t.Errorf("%d scores, want none", n)
	}
}

// A variation with empty instructions and one system message whose text is
// empty defines a prompt, the empty one: the instruction string is "" and
// the message list is that one empty system message, both from the served
// variation. Only absent instructions and no messages keep the code's.
func TestResolvePromptEmptySystemMessageIsAnEmptyPrompt(t *testing.T) {
	v := otherVariation(map[string]any{
		"instructions": "",
		"messages":     []any{map[string]any{"role": "system", "content": ""}},
	})
	withResolveFake(t, map[string]any{"cfg": v})
	rp, _ := ResolvePrompt(bg, codeArgs())
	if rp.Source != ResolvedSourceVariation || rp.Prompt.isMessages() || rp.Prompt.Text != "" {
		t.Errorf("instruction string: source %s prompt %+v, want variation with empty text", rp.Source, rp.Prompt)
	}
	args := codeArgs()
	args.Prompt = Prompt{Messages: []Message{{Role: "system", Text: "code system"}}}
	rp, _ = ResolvePrompt(bg, args)
	want := []Message{{Role: "system", Text: ""}}
	if rp.Source != ResolvedSourceVariation || len(rp.Prompt.Messages) != 1 ||
		rp.Prompt.Messages[0].Role != want[0].Role || rp.Prompt.Messages[0].Text != "" {
		t.Errorf("message list: source %s prompt %+v, want variation with %+v", rp.Source, rp.Prompt, want)
	}
}

// Shutdown called from inside a background judge's handler, with or
// without the handler's ctx, cancels that judge but does not wait for it.
func TestShutdownFromInsideABackgroundJudgeDoesNotWaitForItself(t *testing.T) {
	for name, withCtx := range map[string]bool{"handler ctx": true, "background ctx": false} {
		t.Run(name, func(t *testing.T) {
			withResolveFake(t, judgedVariations())
			took := make(chan time.Duration, 1)
			judge := createHandler(ProvidesFor{"Judge", ModeMessages}, func(ctx context.Context, _ HandlerRequest) (HandlerResult, error) {
				sctx := context.Background()
				if withCtx {
					sctx = ctx
				}
				start := time.Now()
				_ = Shutdown(sctx)
				took <- time.Since(start)
				return HandlerResult{Output: `{"score":0.8}`}, nil
			}, nil, CaptureDefault)
			args := codeArgs()
			args.Handlers = []*ProviderHandler{judge}
			rp, _ := ResolvePrompt(bg, args)
			_, _ = rp.Track(bg, "q", okCall(anthropicResponse()))
			backgroundRunning.Wait()
			if d := <-took; d > time.Second {
				t.Errorf("Shutdown inside the judge took %v", d)
			}
		})
	}
}

// RunJudge decides from the handler it picks whether to collapse a messages
// judge, not from the task: a task built for an agent handler keeps its
// messages on a messages handler.
func TestRunJudgeCollapsesForThePickedHandlerOnly(t *testing.T) {
	withResolveFake(t, judgedVariations())
	task := JudgeTask{
		ConfigKey: judgeKey, JudgeProvider: "Judge", JudgeMode: ModeMessages, CollapseMessages: true,
		JudgeConfig: AiConfig{Messages: []Message{{Role: "system", Text: "Score it."}}}, UserContext: userCtx,
	}
	var got HandlerRequest
	messages := createHandler(ProvidesFor{"Judge", ModeMessages}, func(_ context.Context, req HandlerRequest) (HandlerResult, error) {
		got = req
		return HandlerResult{Output: `{"score":0.5}`}, nil
	}, nil, CaptureDefault)
	if _, err := RunJudge(bg, task, []*ProviderHandler{messages}); err != nil {
		t.Fatal(err)
	}
	if len(got.Config.Messages) != 1 || got.Config.Instructions != "" {
		t.Errorf("a messages handler got messages %+v, instructions %q; want the messages kept", got.Config.Messages, got.Config.Instructions)
	}
}

// Handlers A (a judge) and B (a shadow) both run in the background. A calls
// Shutdown with its own context: Shutdown waits for B, so B's cancelled
// failure and spent tokens are recorded before it returns, and only then
// cancels A.
func TestShutdownWithTheCallersOwnContextWaitsForOtherWork(t *testing.T) {
	vars := judgedVariations()
	vars["cfg-b"] = shadowedLinked()
	d := withResolveFake(t, vars)

	bStarted := make(chan struct{})
	b := createHandler(ProvidesFor{"Anthropic", ModeMessages}, func(ctx context.Context, _ HandlerRequest) (HandlerResult, error) {
		close(bStarted)
		<-ctx.Done()
		time.Sleep(100 * time.Millisecond) // B is slow to stop
		return HandlerResult{Usage: map[string]any{"input": 3, "output": 4}}, ctx.Err()
	}, nil, CaptureDefault)
	argsB := codeArgs()
	argsB.Key = "cfg-b"
	argsB.Handlers = []*ProviderHandler{b}
	rpB, _ := ResolvePrompt(bg, argsB)
	_, _ = rpB.Track(bg, "q", okCall("served"))
	<-bStarted

	// A batch span processor holding one span: Shutdown must shut it down,
	// which flushes the span.
	exp := tracetest.NewInMemoryExporter()
	proc := &shutdownRecorder{SpanProcessor: sdktrace.NewBatchSpanProcessor(keepSpans{exp}, sdktrace.WithBatchTimeout(time.Hour))}
	tp := sdktrace.NewTracerProvider(sdktrace.WithSpanProcessor(proc))
	_, span := tp.Tracer("probe").Start(bg, "buffered")
	span.End()
	stateMu.Lock()
	tracerProvider = tp
	stateMu.Unlock()

	type seen struct {
		errors, input, output int
		aCancelled            bool
		err                   error
	}
	got := make(chan seen, 1)
	a := createHandler(ProvidesFor{"Judge", ModeMessages}, func(ctx context.Context, _ HandlerRequest) (HandlerResult, error) {
		err := Shutdown(ctx)
		got <- seen{
			errors: len(d.events("$ld:ai-shadow:generation:error")), input: len(d.events("$ld:ai-shadow:tokens:input")),
			output: len(d.events("$ld:ai-shadow:tokens:output")), aCancelled: ctx.Err() != nil, err: err,
		}
		return HandlerResult{Output: `{"score":0.8}`}, nil
	}, nil, CaptureDefault)
	argsA := codeArgs()
	argsA.Handlers = []*ProviderHandler{a}
	rpA, _ := ResolvePrompt(bg, argsA)
	_, _ = rpA.Track(bg, "q", okCall(anthropicResponse()))
	s := <-got
	backgroundRunning.Wait()
	if s.errors != 1 || s.input != 1 || s.output != 1 {
		t.Errorf("when Shutdown returned: %d shadow errors, %d input and %d output token events; want one each", s.errors, s.input, s.output)
	}
	if !s.aCancelled {
		t.Error("Shutdown returned without cancelling the caller's own work")
	}
	if s.err != nil {
		t.Errorf("Shutdown(own ctx) = %v, want nil", s.err)
	}
	if !proc.wasShutdown() || len(exp.GetSpans()) != 1 {
		t.Errorf("span processor shut down %v, %d spans flushed; want shut down with the buffered span", proc.wasShutdown(), len(exp.GetSpans()))
	}
}

// keepSpans is an exporter whose Shutdown keeps the spans it was sent, so a
// test can read them after the provider shut down.
type keepSpans struct{ *tracetest.InMemoryExporter }

func (keepSpans) Shutdown(context.Context) error { return nil }

// shutdownRecorder records that its span processor was shut down.
type shutdownRecorder struct {
	sdktrace.SpanProcessor
	mu   sync.Mutex
	done bool
}

func (r *shutdownRecorder) Shutdown(ctx context.Context) error {
	err := r.SpanProcessor.Shutdown(ctx)
	r.mu.Lock()
	r.done = err == nil
	r.mu.Unlock()
	return err
}

func (r *shutdownRecorder) wasShutdown() bool {
	r.mu.Lock()
	defer r.mu.Unlock()
	return r.done
}

// Two background handlers that call Shutdown at the same time do not wait
// for each other until the cap.
func TestConcurrentShutdownsFromHandlersDoNotWaitForEachOther(t *testing.T) {
	withResolveFake(t, judgedVariations())
	defer func(d time.Duration) { backgroundShutdownWait = d }(backgroundShutdownWait)
	backgroundShutdownWait = 3 * time.Second
	var ready sync.WaitGroup
	ready.Add(2)
	took := make(chan time.Duration, 2)
	judge := createHandler(ProvidesFor{"Judge", ModeMessages}, func(context.Context, HandlerRequest) (HandlerResult, error) {
		ready.Done()
		ready.Wait() // both handlers are running
		start := time.Now()
		_ = Shutdown(context.Background())
		took <- time.Since(start)
		return HandlerResult{Output: `{"score":0.8}`}, nil
	}, nil, CaptureDefault)
	args := codeArgs()
	args.Handlers = []*ProviderHandler{judge}
	rp, _ := ResolvePrompt(bg, args)
	for range 2 {
		_, _ = rp.Track(bg, "q", okCall(anthropicResponse()))
	}
	for range 2 {
		if d := <-took; d > time.Second {
			t.Errorf("a concurrent Shutdown took %v", d)
		}
	}
	backgroundRunning.Wait()
}

// A handler that ignores cancellation holds Shutdown only until the cap.
func TestShutdownWaitIsCapped(t *testing.T) {
	withResolveFake(t, judgedVariations())
	defer func(d time.Duration) { backgroundShutdownWait = d }(backgroundShutdownWait)
	backgroundShutdownWait = 200 * time.Millisecond
	started := make(chan struct{})
	release := make(chan struct{})
	defer close(release)
	stubborn := createHandler(ProvidesFor{"Judge", ModeMessages}, func(context.Context, HandlerRequest) (HandlerResult, error) {
		close(started)
		<-release // ignores cancellation
		return HandlerResult{Output: `{"score":0.8}`}, nil
	}, nil, CaptureDefault)
	args := codeArgs()
	args.Handlers = []*ProviderHandler{stubborn}
	rp, _ := ResolvePrompt(bg, args)
	_, _ = rp.Track(bg, "q", okCall(anthropicResponse()))
	<-started
	start := time.Now()
	_ = Shutdown(bg)
	if d := time.Since(start); d < backgroundShutdownWait || d > 2*time.Second {
		t.Errorf("Shutdown took %v, want about the %v cap", d, backgroundShutdownWait)
	}
}

// Shutdown called from a background shadow's handler, which runs on its own
// goroutine, does not wait out the shadow's cancel grace for itself.
func TestShutdownFromInsideABackgroundShadowDoesNotWaitForItself(t *testing.T) {
	withResolveFake(t, map[string]any{"cfg": shadowedLinked()})
	took := make(chan time.Duration, 1)
	b := createHandler(ProvidesFor{"Anthropic", ModeMessages}, func(context.Context, HandlerRequest) (HandlerResult, error) {
		start := time.Now()
		_ = Shutdown(context.Background())
		took <- time.Since(start)
		return HandlerResult{Output: "shadow"}, nil
	}, nil, CaptureDefault)
	args := codeArgs()
	args.Handlers = []*ProviderHandler{b}
	rp, _ := ResolvePrompt(bg, args)
	_, _ = rp.Track(bg, "q", okCall("served"))
	backgroundRunning.Wait()
	if d := <-took; d >= shadowCancelGrace/2 {
		t.Errorf("Shutdown inside the shadow took %v", d)
	}
}

// A handler's Shutdown leaves the Shutdown callers before it releases the
// lifecycle lock, so the next Shutdown to take the lock waits for that
// handler's work instead of treating it as still blocked. The hook reads the
// callers at the last moment the lock is held, which is the window a queued
// locker would see.
func TestShutdownCallerLeavesBeforeReleasingTheLock(t *testing.T) {
	withResolveFake(t, judgedVariations())
	stillCaller := make(chan bool, 1)
	beforeShutdownUnlock = func() {
		if callingWork() == nil {
			return // not the handler's Shutdown
		}
		backgroundMu.Lock()
		n := len(shutdownCallers)
		backgroundMu.Unlock()
		select {
		case stillCaller <- n > 0:
		default:
		}
	}
	t.Cleanup(func() { beforeShutdownUnlock = nil })
	judge := createHandler(ProvidesFor{"Judge", ModeMessages}, func(ctx context.Context, _ HandlerRequest) (HandlerResult, error) {
		_ = Shutdown(ctx)
		return HandlerResult{Output: `{"score":0.8}`}, nil
	}, nil, CaptureDefault)
	args := codeArgs()
	args.Handlers = []*ProviderHandler{judge}
	rp, _ := ResolvePrompt(bg, args)
	_, _ = rp.Track(bg, "q", okCall(anthropicResponse()))
	backgroundRunning.Wait()
	select {
	case still := <-stillCaller:
		if still {
			t.Error("the handler was still listed as a Shutdown caller when its Shutdown released the lock")
		}
	default:
		t.Fatal("the handler's Shutdown never reached the unlock")
	}
}
