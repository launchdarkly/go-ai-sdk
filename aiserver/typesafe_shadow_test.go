package aiserver_test

import (
	"context"
	"strings"
	"testing"
	"time"

	"github.com/launchdarkly/go-sdk-common/v3/ldreason"

	"github.com/launchdarkly/go-ai-sdk/aiserver"
)

const typesafeShadowOut = `{"kind":"typesafe","results":[` +
	`{"key":"migration_intent","eventKey":"ev-intent","score":0.9,"reason":"yes"},` +
	`{"key":"migration","eventKey":"ev-migration","score":0.2,"reason":"no"}]}`

// typesafeJudgeVariation is judgeVariation with classifiers in place of
// instructions, which makes the judge a TypeSafe one.
func typesafeJudgeVariation() map[string]any {
	v := judgeVariation()
	delete(v, "instructions")
	v["classifiers"] = []any{
		map[string]any{"key": "migration_intent", "eventKey": "ev-intent", "type": "noul", "instructions": "intent?"},
		map[string]any{"key": "migration", "eventKey": "ev-migration", "type": "noul", "instructions": "migrated?"},
	}
	return v
}

func typesafeShadowPayload() map[string]any {
	payload := fallthroughPayload()
	variations := payload["shadowConfiguration"].(map[string]any)["variations"].(map[string]any)
	variations["claude-candidate"].(map[string]any)["judgeConfiguration"] = judges(1)
	return payload
}

// A TypeSafe judge on a shadow run sends every label's score on the shadow
// event key with the shadow marker, and nothing on the normal key or on
// evaluationMetricKey. The marker comes from the parent's track data copied
// per label, so a fresh TrackData would send unmarked events.
func TestTypesafeJudgeOnAShadowRunTracksEveryLabelOnTheShadowKey(t *testing.T) {
	f := &shadowLD{value: typesafeShadowPayload(), reason: ldreason.NewEvalReasonFallthrough(),
		values: map[string]any{"quality": typesafeJudgeVariation()}}
	installClient(t, f)
	j := newJudged()
	j.judge.out = typesafeShadowOut
	invokeAndWait(t, aiserver.Config(aiserver.ConfigArgs{Key: "cfg", Handlers: j.handlers()}))
	if j.judge.count() != 1 {
		t.Fatalf("judge calls %d, want 1", j.judge.count())
	}
	want := map[string]struct {
		score float64
		key   string
	}{
		"$ld:ai-shadow:ev-intent":    {0.9, "quality.migration_intent"},
		"$ld:ai-shadow:ev-migration": {0.2, "quality.migration"},
	}
	for ev, w := range want {
		got := f.metrics(ev)
		if len(got) != 1 || got[0].metric != w.score || got[0].data["judgeConfigKey"] != w.key || got[0].data["isShadow"] != true {
			t.Fatalf("%s = %+v, want score %v judgeConfigKey %s isShadow", ev, got, w.score, w.key)
		}
	}
	for _, ev := range []string{"ev-intent", "ev-migration", shadowJudgeMetric} {
		if got := f.metrics(ev); len(got) != 0 {
			t.Fatalf("%s tracked for a TypeSafe judge on a shadow run: %+v", ev, got)
		}
	}
}

// A TypeSafe judge that starts after Shutdown and a new client tracks nothing
// on the new client: its events carry the epoch of the client that began the
// shadow. Same setup as TestShadowJudgeStartedAfterANewClientTracksNothingOnIt.
func TestTypesafeShadowJudgeStartedAfterANewClientTracksNothingOnIt(t *testing.T) {
	payload := typesafeShadowPayload()
	old := &shadowLD{value: payload, reason: ldreason.NewEvalReasonFallthrough(),
		values: map[string]any{"quality": typesafeJudgeVariation()}}
	gate := &gateLD{shadowLD: old, key: "quality", reached: make(chan struct{}), release: make(chan struct{})}
	installClient(t, gate)

	j := newJudged()
	j.judge.out = typesafeShadowOut
	handlers := j.handlers()
	task := judgedTask(t, handlers, time.Hour)
	gate.armed = true

	done := make(chan struct{})
	go func() {
		defer close(done)
		_, _ = aiserver.RunShadow(context.Background(), task, handlers)
	}()
	select {
	case <-gate.reached:
	case <-time.After(5 * time.Second):
		t.Fatal("the shadow's judge never started")
	}
	ctx := context.Background()
	_ = aiserver.Shutdown(ctx)
	next := &shadowLD{value: payload, reason: ldreason.NewEvalReasonFallthrough(),
		values: map[string]any{"quality": typesafeJudgeVariation()}}
	if _, err := aiserver.InitWithClient(ctx, next, aiserver.InitOptions{}); err != nil {
		t.Fatal(err)
	}
	close(gate.release)
	select {
	case <-done:
	case <-time.After(5 * time.Second):
		t.Fatal("the shadow never finished")
	}
	if j.judge.count() != 1 {
		t.Fatalf("the judge ran %d times, want 1 (the test needs it to run)", j.judge.count())
	}
	next.mu.Lock()
	defer next.mu.Unlock()
	for _, e := range next.tracks {
		if strings.HasPrefix(e.event, "$ld:ai-shadow:") || e.event == "ev-intent" || e.event == "ev-migration" {
			t.Errorf("the new client received %s from a TypeSafe shadow judge that began under the old one", e.event)
		}
	}
}
