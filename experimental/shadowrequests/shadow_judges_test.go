package shadowrequests

import (
	"context"
	"encoding/json"
	"errors"
	"reflect"
	"slices"
	"testing"
	"time"

	"github.com/launchdarkly/go-sdk-common/v3/ldreason"

	"github.com/launchdarkly/go-ai-sdk/aiserver"
	"github.com/launchdarkly/go-ai-sdk/internal/bridge"
)

const (
	judgeMetric = "quality-score"
	// shadowJudgeMetric is judgeMetric as a shadow's judge sends it.
	shadowJudgeMetric = "$ld:ai-shadow:" + judgeMetric
)

var shadowFields = []string{"isShadow", "primaryVariationKey", "shadowRequestId", "ownerKind", "ownerId"}

func judgeVariation() map[string]any {
	return map[string]any{
		"_ldMeta":             map[string]any{"enabled": true, "variationKey": "judge-v1", "version": 1, "mode": "completion"},
		"model":               map[string]any{"name": "judge-model"},
		"provider":            map[string]any{"name": "JudgeCo"},
		"instructions":        "Score {{response_to_evaluate}}",
		"evaluationMetricKey": judgeMetric,
	}
}

func judges(rate float64) map[string]any {
	return map[string]any{"judges": []any{map[string]any{"key": "quality", "samplingRate": rate}}}
}

// installJudged serves a fallthrough shadow whose variation has the quality
// judge at rate. With onServed, A carries the same judge at rate 1.
func installJudged(t *testing.T, rate float64, onServed bool) *shadowLD {
	t.Helper()
	payload := fallthroughPayload()
	variations := payload["shadowConfiguration"].(map[string]any)["variations"].(map[string]any)
	variations["claude-candidate"].(map[string]any)["judgeConfiguration"] = judges(rate)
	if onServed {
		payload["judgeConfiguration"] = judges(1)
	}
	f := &shadowLD{value: payload, reason: ldreason.NewEvalReasonFallthrough(),
		values: map[string]any{"quality": judgeVariation()}}
	installClient(t, f)
	return f
}

type judged struct {
	pair
	judge *stub
}

func newJudged() judged {
	return judged{newPair(), &stub{out: `{"score":0.8,"reasoning":"good"}`}}
}

func (j judged) handlers() []*aiserver.ProviderHandler {
	return append(j.pair.handlers(), j.judge.handler("JudgeCo"))
}

func (f *shadowLD) metrics(event string) []trackedEvent {
	f.mu.Lock()
	defer f.mu.Unlock()
	var out []trackedEvent
	for _, t := range f.tracks {
		if t.event == event {
			out = append(out, t)
		}
	}
	return out
}

func judgedTask(t *testing.T, handlers []*aiserver.ProviderHandler, opts ShadowOptions) ShadowTask {
	t.Helper()
	var tasks []ShadowTask
	opts.OnTask = func(task ShadowTask) { tasks = append(tasks, task) }
	invokeAndWait(t, mustShadow(t, handlers, opts))
	if len(tasks) != 1 {
		t.Fatalf("tasks %d", len(tasks))
	}
	b, err := json.Marshal(tasks[0])
	if err != nil {
		t.Fatal(err)
	}
	var decoded ShadowTask
	if err := json.Unmarshal(b, &decoded); err != nil {
		t.Fatal(err)
	}
	return decoded
}

func must(b []byte, err error) []byte {
	if err != nil {
		panic(err)
	}
	return b
}

func TestShadowJudgeScoresTheShadowResponse(t *testing.T) {
	f := installJudged(t, 1, false)
	j := newJudged()
	resp := invokeAndWait(t, mustShadow(t, j.handlers(), ShadowOptions{}))
	if j.judge.count() != 1 {
		t.Fatalf("judge calls %d", j.judge.count())
	}
	req := j.judge.last()
	if req.UserInput != "shadow" || req.Variables["response_to_evaluate"] != "shadow" || req.Variables["input"] != "hello" {
		t.Fatalf("judge saw input %q, variables %v", req.UserInput, req.Variables)
	}
	scores := f.metrics(shadowJudgeMetric)
	if len(scores) != 1 || scores[0].metric != 0.8 {
		t.Fatalf("judge metrics %+v", scores)
	}
	d := scores[0].data
	if d["variationKey"] != "claude-candidate" || d["judgeConfigKey"] != "quality" || d["runId"] != resp.TrackData.RunID {
		t.Fatalf("shadow judge metric data %v", d)
	}
	var shadowTD map[string]any
	for _, e := range f.metrics("$ld:ai-shadow:generation:success") {
		if e.data["configKey"] == "cfg" {
			shadowTD = e.data
		}
	}
	if shadowTD == nil {
		t.Fatal("no shadow success event")
	}
	for _, k := range shadowFields {
		if d[k] == nil || !reflect.DeepEqual(d[k], shadowTD[k]) {
			t.Errorf("judge metric %s = %v, shadow track data has %v", k, d[k], shadowTD[k])
		}
	}
	if d["isShadow"] != true || d["shadowRequestId"] != "shadow-1" || d["primaryVariationKey"] != "gpt-main" {
		t.Fatalf("shadow judge metric data %v", d)
	}
}

func TestServedJudgeEventsCarryNoShadowField(t *testing.T) {
	f := installJudged(t, 1, true)
	j := newJudged()
	invokeAndWait(t, mustShadow(t, j.handlers(), ShadowOptions{}))
	scores := append(f.metrics(judgeMetric), f.metrics(shadowJudgeMetric)...)
	if len(f.metrics(judgeMetric)) != 1 || len(scores) != 2 {
		t.Fatalf("judge metrics %+v, want one for A on %s and one for B on %s", scores, judgeMetric, shadowJudgeMetric)
	}
	var served, shadow int
	for _, s := range scores {
		if s.event == judgeMetric && s.data["variationKey"] == "gpt-main" {
			served++
			for _, k := range shadowFields {
				if _, ok := s.data[k]; ok {
					t.Errorf("A's judge event carries %s", k)
				}
			}
		} else if s.event == shadowJudgeMetric && s.data["isShadow"] == true && s.data["variationKey"] == "claude-candidate" {
			shadow++
		}
	}
	if served != 1 || shadow != 1 {
		t.Fatalf("served %d, shadow %d: %+v", served, shadow, scores)
	}
}

func TestShadowJudgeSamplingRate(t *testing.T) {
	for _, tc := range []struct {
		rate  float64
		calls int
	}{{0, 0}, {1, 1}} {
		f := installJudged(t, tc.rate, false)
		j := newJudged()
		task := judgedTask(t, j.handlers(), ShadowOptions{})
		res := RunShadow(context.Background(), task, j.handlers())
		if res.Error != "" || j.judge.count() != tc.calls || len(f.metrics(shadowJudgeMetric)) != tc.calls {
			t.Fatalf("rate %v: error %q, judge calls %d", tc.rate, res.Error, j.judge.count())
		}
		if (res.JudgeResults == nil) != (tc.calls == 0) {
			t.Fatalf("rate %v: JudgeResults %v", tc.rate, res.JudgeResults)
		}
		if tc.calls == 1 && (res.JudgeResults["quality"].Score != 0.8 || res.JudgeResults["quality"].Response != "good") {
			t.Fatalf("JudgeResults %+v", res.JudgeResults)
		}
		_ = aiserver.Shutdown(context.Background())
	}
}

func TestNoShadowJudgeWhenTheShadowFails(t *testing.T) {
	for name, set := range map[string]func(*stub){
		"error":   func(s *stub) { s.err = errors.New("provider down") },
		"timeout": func(s *stub) { s.delay = time.Second },
	} {
		t.Run(name, func(t *testing.T) {
			f := installJudged(t, 1, false)
			j := newJudged()
			set(j.b)
			task := judgedTask(t, j.handlers(), ShadowOptions{Timeout: 30 * time.Millisecond})
			res := RunShadow(context.Background(), task, j.handlers())
			if res.Error == "" || j.judge.count() != 0 || len(f.metrics(shadowJudgeMetric)) != 0 || res.JudgeResults != nil {
				t.Fatalf("error %q, judge calls %d, results %v", res.Error, j.judge.count(), res.JudgeResults)
			}
			if name == "timeout" && res.Error != "timeout" {
				t.Fatalf("error %q", res.Error)
			}
		})
	}
}

func TestNoShadowJudgeWithoutAMatchingShadowHandler(t *testing.T) {
	installJudged(t, 1, false)
	j := newJudged()
	task := judgedTask(t, j.handlers(), ShadowOptions{})
	res := RunShadow(context.Background(), task, []*aiserver.ProviderHandler{j.judge.handler("JudgeCo")})
	if res.Error == "" || j.judge.count() != 0 {
		t.Fatalf("error %q, judge calls %d", res.Error, j.judge.count())
	}
}

func TestAShadowJudgeFailureIsNotAShadowFailure(t *testing.T) {
	for name, set := range map[string]func(*stub){
		"raises":      func(s *stub) { s.err = errors.New("judge down") },
		"unparseable": func(s *stub) { s.out = "prose" },
	} {
		t.Run(name, func(t *testing.T) {
			f := installJudged(t, 1, false)
			j := newJudged()
			set(j.judge)
			task := judgedTask(t, j.handlers(), ShadowOptions{})
			res := RunShadow(context.Background(), task, j.handlers())
			if res.Error != "" || res.JudgeResults != nil || j.judge.count() != 1 {
				t.Fatalf("error %q, results %v, judge calls %d", res.Error, res.JudgeResults, j.judge.count())
			}
			var shadowSuccess int
			for _, e := range f.metrics("$ld:ai-shadow:generation:success") {
				if e.data["configKey"] == "cfg" {
					shadowSuccess++
				}
			}
			if shadowSuccess != 1 {
				t.Fatalf("shadow successes %d", shadowSuccess)
			}
		})
	}
}

func TestShadowTimeoutCoversOnlyTheShadowHandler(t *testing.T) {
	installJudged(t, 1, false)
	j := newJudged()
	j.judge.delay = 150 * time.Millisecond
	task := judgedTask(t, j.handlers(), ShadowOptions{Timeout: 50 * time.Millisecond})
	res := RunShadow(context.Background(), task, j.handlers())
	if res.Error != "" || res.JudgeResults["quality"].Score != 0.8 {
		t.Fatalf("error %q, results %v", res.Error, res.JudgeResults)
	}
}

func TestSkipJudgesDoesNotSkipShadowJudges(t *testing.T) {
	f := installJudged(t, 1, true)
	j := newJudged()
	s, err := ShadowConfig(aiserver.ConfigArgs{Key: "cfg", Handlers: j.handlers(), SkipJudges: true}, ShadowOptions{})
	if err != nil {
		t.Fatal(err)
	}
	resp := invokeAndWait(t, s)
	if len(resp.JudgeTasks) != 1 {
		t.Fatalf("A's judge tasks %d", len(resp.JudgeTasks))
	}
	scores := f.metrics(shadowJudgeMetric)
	if len(scores) != 1 || scores[0].data["isShadow"] != true || len(f.metrics(judgeMetric)) != 0 {
		t.Fatalf("judge metrics %+v", scores)
	}
}

func TestInvokeReturnsBeforeTheShadowJudgeRuns(t *testing.T) {
	installJudged(t, 1, false)
	j := newJudged()
	j.judge.delay = 300 * time.Millisecond
	start := time.Now()
	resp, err := mustShadow(t, j.handlers(), ShadowOptions{}).Invoke(context.Background(), "hello", shadowUser)
	if err != nil || resp.Response != "served" {
		t.Fatalf("response %v, error %v", resp.Response, err)
	}
	if elapsed := time.Since(start); elapsed > 150*time.Millisecond {
		t.Fatalf("Invoke waited %v for the shadow judge", elapsed)
	}
	bridge.WaitShadows()
	if j.judge.count() != 1 {
		t.Fatalf("judge calls %d", j.judge.count())
	}
}

func TestBackgroundAndDeferredShadowJudgesAgree(t *testing.T) {
	judgeEvents := func(f *shadowLD) []trackedEvent { return withoutRunID(f.metrics(shadowJudgeMetric)) }
	f := installJudged(t, 1, false)
	j := newJudged()
	invokeAndWait(t, mustShadow(t, j.handlers(), ShadowOptions{}))
	background := judgeEvents(f)
	_ = aiserver.Shutdown(context.Background())

	f = installJudged(t, 1, false)
	j = newJudged()
	task := judgedTask(t, j.handlers(), ShadowOptions{})
	RunShadow(context.Background(), task, j.handlers())
	deferred := judgeEvents(f)
	if len(background) != 1 || !reflect.DeepEqual(background, deferred) {
		t.Fatalf("background %+v\ndeferred %+v", background, deferred)
	}
}

func TestShadowResultJudgeResultsRoundTripJSON(t *testing.T) {
	in := ShadowResult{TrackData: map[string]any{"isShadow": true},
		JudgeResults: map[string]aiserver.JudgeResult{"quality": {Score: 0.8, Response: "good"}}}
	b, _ := json.Marshal(in)
	var out ShadowResult
	if err := json.Unmarshal(b, &out); err != nil || !reflect.DeepEqual(in, out) {
		t.Fatalf("round trip %+v, %v", out, err)
	}
	b, _ = json.Marshal(ShadowResult{})
	if string(b) != string(must(json.Marshal(struct {
		Usage     aiserver.TokenUsage `json:"usage"`
		TrackData map[string]any      `json:"trackData"`
	}{}))) {
		t.Fatalf("a result with no judge has a judgeResults key: %s", b)
	}
}

// installTwoJudges gives the shadow variation two judges: "boom" on BoomCo,
// then "quality" on JudgeCo. It returns boom's stub and all the handlers.
func installTwoJudges(t *testing.T) (*shadowLD, judged, *stub, []*aiserver.ProviderHandler) {
	t.Helper()
	f := installJudged(t, 1, false)
	variations := f.value.(map[string]any)["shadowConfiguration"].(map[string]any)["variations"].(map[string]any)
	variations["claude-candidate"].(map[string]any)["judgeConfiguration"] = map[string]any{"judges": []any{
		map[string]any{"key": "boom", "samplingRate": 1.0},
		map[string]any{"key": "quality", "samplingRate": 1.0},
	}}
	boomVariation := judgeVariation()
	boomVariation["provider"] = map[string]any{"name": "BoomCo"}
	boomVariation["evaluationMetricKey"] = "boom-score"
	f.values["boom"] = boomVariation
	j := newJudged()
	boom := &stub{out: `{"score":0.1,"reasoning":"bad"}`}
	return f, j, boom, append(j.handlers(), boom.handler("BoomCo"))
}

// A judge that panics is logged and skipped like one that returns an error:
// the shadow keeps its result and usage, and the shadow's other judges still
// score.
func TestAFailingFirstShadowJudgeLeavesTheShadowResultIntact(t *testing.T) {
	for name, set := range map[string]func(*stub){
		"returns an error": func(s *stub) { s.err = errors.New("judge down") },
		"panics":           func(s *stub) { s.panics = true },
	} {
		t.Run(name, func(t *testing.T) {
			f, j, boom, handlers := installTwoJudges(t)
			set(boom)

			task := judgedTask(t, handlers, ShadowOptions{})
			res := RunShadow(context.Background(), task, handlers)
			if res.Error != "" || res.Usage.Total != 7 {
				t.Fatalf("error %q, usage %+v", res.Error, res.Usage)
			}
			if boom.count() != 1 || j.judge.count() != 1 {
				t.Fatalf("boom calls %d, quality calls %d", boom.count(), j.judge.count())
			}
			if len(res.JudgeResults) != 1 || res.JudgeResults["quality"].Score != 0.8 {
				t.Fatalf("JudgeResults %+v", res.JudgeResults)
			}
			if len(f.metrics("$ld:ai-shadow:boom-score")) != 0 || len(f.metrics(shadowJudgeMetric)) != 1 {
				t.Fatalf("boom metrics %d, quality metrics %d", len(f.metrics("$ld:ai-shadow:boom-score")), len(f.metrics(shadowJudgeMetric)))
			}
			var boomErrors int
			for _, e := range f.metrics("$ld:ai-shadow:generation:error") {
				if e.data["configKey"] == "boom" {
					boomErrors++
				}
			}
			if boomErrors != 1 {
				t.Fatalf("the failing judge's generation errors %d, want 1", boomErrors)
			}
		})
	}
}

// A shadow whose client shuts down mid-run resolves no further judge, starts
// no client and records no judge score, whether Shutdown lands in B's handler
// or in a judge's, and whether the shadow runs in the background or through
// RunShadow. A judge already running when Shutdown lands still returns.
func TestShadowJudgesAfterAMidRunShutdownStartNoClient(t *testing.T) {
	shutdown := func() { _ = aiserver.Shutdown(context.Background()) }
	for _, tc := range []struct {
		name string
		// in picks the stub whose handler calls Shutdown.
		in func(j judged, boom *stub) *stub
		// boomCalls is how many times the first judge runs.
		boomCalls int
	}{
		{"in B's handler", func(j judged, _ *stub) *stub { return j.b }, 0},
		{"in the first judge's handler", func(_ judged, boom *stub) *stub { return boom }, 1},
	} {
		for _, deferred := range []bool{false, true} {
			name := tc.name + "/background"
			if deferred {
				name = tc.name + "/RunShadow"
			}
			t.Run(name, func(t *testing.T) {
				t.Setenv("LD_SDK_KEY", "sdk-not-a-real-key")
				f, j, boom, handlers := installTwoJudges(t)
				var res ShadowResult
				if deferred {
					task := judgedTask(t, handlers, ShadowOptions{})
					tc.in(j, boom).before = shutdown
					start := time.Now()
					res = RunShadow(context.Background(), task, handlers)
					if time.Since(start) > time.Second {
						t.Fatalf("RunShadow took %v", time.Since(start))
					}
				} else {
					tc.in(j, boom).before = shutdown
					invokeAndWait(t, mustShadow(t, handlers, ShadowOptions{}))
				}
				if j.b.count() != 1 || boom.count() != tc.boomCalls || j.judge.count() != 0 {
					t.Fatalf("shadow calls %d, boom calls %d, quality calls %d", j.b.count(), boom.count(), j.judge.count())
				}
				if _, err := aiserver.GetClient(); err == nil {
					t.Fatal("a shadow judge after Shutdown created a client")
				}
				if len(f.metrics("$ld:ai-shadow:boom-score")) != 0 || len(f.metrics(shadowJudgeMetric)) != 0 {
					t.Fatalf("boom metrics %d, quality metrics %d", len(f.metrics("$ld:ai-shadow:boom-score")), len(f.metrics(shadowJudgeMetric)))
				}
				if _, ok := res.JudgeResults["quality"]; deferred && (res.Error != "" || ok) {
					t.Fatalf("error %q, JudgeResults %+v", res.Error, res.JudgeResults)
				}
			})
		}
	}
}

func TestADeferredShadowJudgeSeesTheTaskConversationID(t *testing.T) {
	installJudged(t, 1, false)
	j := newJudged()
	var tasks []ShadowTask
	s := mustShadow(t, j.handlers(), ShadowOptions{OnTask: func(task ShadowTask) { tasks = append(tasks, task) }})
	if _, err := s.Invoke(aiserver.WithConversationID(context.Background(), "conv-1"), "hello", shadowUser); err != nil {
		t.Fatal(err)
	}
	if len(tasks) != 1 {
		t.Fatalf("tasks %d", len(tasks))
	}
	b := must(json.Marshal(tasks[0]))
	var decoded ShadowTask
	if err := json.Unmarshal(b, &decoded); err != nil {
		t.Fatal(err)
	}

	rec := conversationSpans(t)
	j.judge.span = true
	worker := aiserver.WithConversationID(context.Background(), "worker-conversation")
	if res := RunShadow(worker, decoded, j.handlers()); res.Error != "" || j.judge.count() != 1 {
		t.Fatalf("error %q, judge calls %d", res.Error, j.judge.count())
	}
	if got := spanConversations(rec); !slices.Equal(got, []string{"conv-1"}) {
		t.Fatalf("judge span conversation ids %v", got)
	}
}
