package aiserver_test

import (
	"context"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/launchdarkly/go-sdk-common/v3/ldcontext"
	"github.com/launchdarkly/go-sdk-common/v3/ldreason"
	"github.com/launchdarkly/go-sdk-common/v3/ldvalue"

	"github.com/launchdarkly/go-ai-sdk/aiserver"
)

// gateLD holds the first lookup of one flag key until release is closed, and
// signals reached when it gets there. Armed after the shadow task is built, so
// only the shadow run is held.
type gateLD struct {
	*shadowLD
	key     string
	armed   bool
	reached chan struct{}
	release chan struct{}
	once    sync.Once
}

func (g *gateLD) JSONVariation(key string, c ldcontext.Context, def ldvalue.Value) (ldvalue.Value, error) {
	if g.armed && key == g.key {
		g.once.Do(func() {
			close(g.reached)
			<-g.release
		})
	}
	return g.shadowLD.JSONVariation(key, c, def)
}

// A shadow's inline judge belongs to the client the shadow began under. If
// Shutdown and a new client land after the shadow's own call finished but
// before its judge starts, the judge's generation, duration and token events
// are dropped too, like the shadow's own, rather than reaching the new client.
// The gate holds the judge's flag lookup, which is the first thing the judge
// does, so the order is fixed by channels and not by timing.
func TestShadowJudgeStartedAfterANewClientTracksNothingOnIt(t *testing.T) {
	payload := fallthroughPayload()
	variations := payload["shadowConfiguration"].(map[string]any)["variations"].(map[string]any)
	variations["claude-candidate"].(map[string]any)["judgeConfiguration"] = judges(1)
	old := &shadowLD{value: payload, reason: ldreason.NewEvalReasonFallthrough(),
		values: map[string]any{"quality": judgeVariation()}}
	gate := &gateLD{shadowLD: old, key: "quality", reached: make(chan struct{}), release: make(chan struct{})}
	installClient(t, gate)

	j := newJudged()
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
	if j.b.count() != 1 {
		t.Fatalf("the shadow's own call ran %d times before its judge, want 1", j.b.count())
	}
	ctx := context.Background()
	_ = aiserver.Shutdown(ctx)
	next := &shadowLD{value: payload, reason: ldreason.NewEvalReasonFallthrough(),
		values: map[string]any{"quality": judgeVariation()}}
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
		if strings.HasPrefix(e.event, "$ld:ai-shadow:") {
			t.Errorf("the new client received %s from a shadow judge that began under the old one", e.event)
		}
	}
}
