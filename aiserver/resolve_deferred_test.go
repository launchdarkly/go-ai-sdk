package aiserver

import (
	"context"
	"fmt"
	"reflect"
	"sync"
	"testing"
	"time"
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

// With shadows deferred, each sampled shadow is handed to OnShadowTask even
// when no Handlers are passed; RunShadow runs it on the app's handlers.
func TestResolvedPromptDeferredShadowsNeedNoHandlers(t *testing.T) {
	d := withResolveFake(t, map[string]any{"cfg": shadowedLinked()})
	var tasks []ShadowTask
	args := codeArgs()
	args.SkipShadows = true
	args.OnShadowTask = func(task ShadowTask) { tasks = append(tasks, task) }
	rp, _ := ResolvePrompt(bg, args)
	_, _ = rp.Track(bg, "q", okCall("served"))
	backgroundRunning.Wait()
	if len(tasks) != 1 || tasks[0].UserInput != "q" {
		t.Fatalf("tasks %+v, want the one shadow handed off", tasks)
	}
	b := &shadowStub{out: "shadow"}
	res, err := RunShadow(bg, tasks[0], []*ProviderHandler{b.handler("Anthropic")})
	if err != nil || res.Error != "" || b.count() != 1 {
		t.Fatalf("RunShadow = %+v, %v", res, err)
	}
	if n := len(d.events("$ld:ai-shadow:generation:success")); n != 1 {
		t.Errorf("%d shadow success events, want 1", n)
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
	t.Run("Shutdown cancels a running judge", func(t *testing.T) {
		withResolveFake(t, judgedVariations())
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
		case <-time.After(2 * time.Second):
			t.Fatal("Shutdown did not cancel the running judge")
		}
		backgroundRunning.Wait()
	})
}
