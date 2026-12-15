package shadowrequests

import (
	"context"
	"errors"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/launchdarkly/go-ai-sdk/aiserver"
	"github.com/launchdarkly/go-ai-sdk/internal/bridge"
	"github.com/launchdarkly/go-ai-sdk/internal/kitbase"
)

const (
	usageEvent = "$ld:ai:sdk:usage"
	sdkEvents  = "$ld:ai:sdk:" // usage and SDK info: the caller's, never the shadow's
)

// plainKeys returns the keys, SDK events aside, that a plain
// aiserver.Config Invoke of value sends, with the quality judge resolvable.
func plainKeys(t *testing.T, value map[string]any, handlers []*aiserver.ProviderHandler) []string {
	t.Helper()
	ctx := context.Background()
	f := &shadowLD{value: value, values: map[string]any{"quality": judgeVariation()}}
	if _, err := aiserver.InitWithClient(ctx, f, aiserver.InitOptions{}); err != nil {
		t.Fatal(err)
	}
	_, _ = aiserver.Config(aiserver.ConfigArgs{Key: "cfg", Handlers: handlers}).Invoke(ctx, "hello", shadowUser)
	_ = aiserver.Shutdown(ctx)
	var keys []string
	for _, e := range f.tracks {
		if !strings.HasPrefix(e.event, sdkEvents) {
			keys = append(keys, e.event)
		}
	}
	slices.Sort(keys)
	return keys
}

// plainShadow is the shadow variation as a plain config: no tools, with the
// quality judge.
func plainShadow() map[string]any {
	v := candidate()
	delete(v, "tools")
	v["judgeConfiguration"] = judges(1)
	return v
}

// plainServed is the served variation with the quality judge.
func plainServed() map[string]any {
	v := fallthroughPayload()
	v["judgeConfiguration"] = judges(1)
	return v
}

func shadowKeys(keys []string) []string {
	out := make([]string, len(keys))
	for i, k := range keys {
		out[i] = bridge.ShadowEventKey(k)
	}
	slices.Sort(out)
	return out
}

// split returns the shadow's keys (events with isShadow) and the served
// call's keys, SDK events aside, and the usage helpers reported.
func (f *shadowLD) split() (shadow, served, usage []string) {
	f.mu.Lock()
	defer f.mu.Unlock()
	for _, e := range f.tracks {
		switch {
		case e.event == usageEvent:
			usage = append(usage, e.data["helper"].(string))
		case strings.HasPrefix(e.event, sdkEvents):
		case e.data["isShadow"] == true:
			shadow = append(shadow, e.event)
		default:
			served = append(served, e.event)
		}
	}
	slices.Sort(shadow)
	slices.Sort(served)
	return shadow, served, usage
}

// Every event a shadow sends, B's and its judge's, is on the key a plain
// Invoke sends for the same outcome, mapped into $ld:ai-shadow:. The served
// call's keys are unchanged, and the usage events stay on $ld:ai:sdk:usage.
func TestShadowEventKeys(t *testing.T) {
	failed := func(s *stub) { s.err = errors.New("provider down") }
	for _, o := range []struct {
		name string
		// set makes B's handler produce the outcome; plain makes a plain
		// Invoke's handler produce the same outcome.
		set, plain func(*stub)
	}{
		{"success", func(*stub) {}, func(*stub) {}},
		{"handler failure", failed, failed},
		// A failed handler that returns usage with its error spent those
		// tokens; a shadow that times out has no result, so it spent none
		// the SDK knows of.
		{"timeout", func(s *stub) { s.delay = time.Second }, func(s *stub) { failed(s); s.noUsage = true }},
	} {
		for _, deferred := range []bool{false, true} {
			mode := "background"
			if deferred {
				mode = "RunShadow"
			}
			t.Run(o.name+"/"+mode, func(t *testing.T) {
				pj := newJudged()
				o.plain(pj.b)
				wantShadow := shadowKeys(plainKeys(t, plainShadow(), pj.handlers()))
				wantServed := plainKeys(t, plainServed(), newJudged().handlers())

				f := installJudged(t, 1, true)
				j := newJudged()
				o.set(j.b)
				opts := ShadowOptions{Timeout: 50 * time.Millisecond}
				if deferred {
					res := RunShadow(context.Background(), judgedTask(t, mustShadow(t, j.handlers(), opts)), j.handlers())
					if (res.Error == "") != (o.name == "success") {
						t.Fatalf("error %q", res.Error)
					}
				} else {
					invokeAndWait(t, mustShadow(t, j.handlers(), opts))
				}
				time.Sleep(20 * time.Millisecond) // a timed-out handler's late result must track nothing

				shadow, served, usage := f.split()
				if !slices.Equal(shadow, wantShadow) {
					t.Errorf("shadow keys\n got %v\nwant %v", shadow, wantShadow)
				}
				for _, k := range shadow {
					if strings.HasPrefix(k, "$ld:ai:") {
						t.Errorf("shadow key %s is under $ld:ai:", k)
					}
				}
				if !slices.Equal(served, wantServed) {
					t.Errorf("served keys\n got %v\nwant %v", served, wantServed)
				}
				for _, k := range served {
					if strings.HasPrefix(k, bridge.ShadowEventPrefix) {
						t.Errorf("served key %s is under %s", k, bridge.ShadowEventPrefix)
					}
				}
				wantUsage := []string{"experimental.shadowConfig"}
				if deferred {
					wantUsage = append(wantUsage, "experimental.runShadow")
				}
				if !slices.Equal(usage, wantUsage) {
					t.Errorf("usage %v, want exactly %v on %s", usage, wantUsage, usageEvent)
				}
			})
		}
	}
}

// judgeRunID returns the run id the judge handler was given for the call
// that scored response.
func (s *stub) judgeRunID(t *testing.T, response string) string {
	t.Helper()
	s.mu.Lock()
	defer s.mu.Unlock()
	var ids []string
	for _, req := range s.calls {
		if req.UserInput == response {
			ids = append(ids, req.Variables[kitbase.VarLD].(aiserver.TrackData).RunID)
		}
	}
	if len(ids) != 1 {
		t.Fatalf("judge calls on %q: %d, want 1", response, len(ids))
	}
	return ids[0]
}

// Each shadow event carries the configKey and runId of the run it reports.
// B's run events and its judge's score carry B's configKey and variationKey
// and A's runId. The judge call's own generation, duration and token events
// carry the judge config's configKey and variationKey and the judge call's
// own runId. All of them are on $ld:ai-shadow: keys with the five shadow
// fields. The served call's judge is unchanged.
func TestShadowJudgeCallEventsCarryTheShadowFields(t *testing.T) {
	for _, deferred := range []bool{false, true} {
		t.Run(map[bool]string{false: "background", true: "RunShadow"}[deferred], func(t *testing.T) {
			f := installJudged(t, 1, true)
			j := newJudged()
			var tasks []ShadowTask
			opts := ShadowOptions{}
			if deferred {
				opts.OnTask = func(task ShadowTask) { tasks = append(tasks, task) }
			}
			resp := invokeAndWait(t, mustShadow(t, j.handlers(), opts))
			for _, task := range tasks {
				RunShadow(context.Background(), task, j.handlers())
			}
			servedRunID := resp.TrackData.RunID
			shadowJudgeRunID := j.judge.judgeRunID(t, "shadow")
			servedJudgeRunID := j.judge.judgeRunID(t, "served")
			if shadowJudgeRunID == "" || shadowJudgeRunID == servedRunID || shadowJudgeRunID == servedJudgeRunID {
				t.Fatalf("shadow judge call run id %q; served run %q, served judge call %q",
					shadowJudgeRunID, servedRunID, servedJudgeRunID)
			}
			want := map[string]any{"isShadow": true, "primaryVariationKey": "gpt-main",
				"shadowRequestId": "shadow-1", "ownerKind": "member", "ownerId": "m-1"}

			// Each bucket is keyed by the run id the event carries, so an
			// event with the wrong run id lands in no bucket and is reported.
			var bRun, judgeCall, servedJudgeCall []string
			f.mu.Lock()
			tracks := slices.Clone(f.tracks)
			f.mu.Unlock()
			for _, e := range tracks {
				d := e.data
				shadow := strings.HasPrefix(e.event, bridge.ShadowEventPrefix)
				switch {
				case strings.HasPrefix(e.event, sdkEvents):
					continue
				case shadow && d["runId"] == servedRunID:
					// B's run events and the judge's score.
					bRun = append(bRun, e.event)
					if d["configKey"] != "cfg" || d["variationKey"] != "claude-candidate" {
						t.Errorf("%s: configKey %v, variationKey %v, want B's (cfg, claude-candidate)", e.event, d["configKey"], d["variationKey"])
					}
					if wantJudge := map[bool]any{true: "quality", false: nil}[e.event == shadowJudgeMetric]; d["judgeConfigKey"] != wantJudge {
						t.Errorf("%s: judgeConfigKey %v, want %v", e.event, d["judgeConfigKey"], wantJudge)
					}
				case shadow && d["runId"] == shadowJudgeRunID:
					judgeCall = append(judgeCall, e.event)
					if d["configKey"] != "quality" || d["variationKey"] != "judge-v1" {
						t.Errorf("%s: configKey %v, variationKey %v, want the judge config's (quality, judge-v1)", e.event, d["configKey"], d["variationKey"])
					}
				case shadow:
					t.Errorf("%s: runId %v is neither A's %q nor the shadow judge call's %q: %v", e.event, d["runId"], servedRunID, shadowJudgeRunID, d)
					continue
				case d["runId"] == servedJudgeRunID:
					servedJudgeCall = append(servedJudgeCall, e.event)
				}
				for k, v := range want {
					if !shadow {
						if _, ok := d[k]; ok {
							t.Errorf("served event %s carries %s", e.event, k)
						}
					} else if d[k] != v {
						t.Errorf("%s: %s = %v, want %v", e.event, k, d[k], v)
					}
				}
			}
			calls := []string{"duration:total", "generation:success", "tokens:input", "tokens:output", "tokens:total"}
			keys := func(prefix string, extra ...string) []string {
				out := slices.Clone(extra)
				for _, c := range calls {
					out = append(out, prefix+c)
				}
				slices.Sort(out)
				return out
			}
			for _, b := range []struct {
				name      string
				got, want []string
			}{
				{"B's run and score", bRun, keys(bridge.ShadowEventPrefix, shadowJudgeMetric)},
				{"shadow judge call", judgeCall, keys(bridge.ShadowEventPrefix)},
				{"served judge call", servedJudgeCall, keys("$ld:ai:")},
			} {
				slices.Sort(b.got)
				if !slices.Equal(b.got, b.want) {
					t.Errorf("%s keys %v, want %v", b.name, b.got, b.want)
				}
			}
		})
	}
}

// A judge's metric key maps into $ld:ai-shadow: on a shadow whatever its
// form, never twice. The served call's judge sends it as configured.
func TestShadowJudgeMetricKeyMapping(t *testing.T) {
	for _, tc := range []struct{ key, shadow string }{
		{"my-relevance", "$ld:ai-shadow:my-relevance"},
		{"$ld:ai:judge:relevance", "$ld:ai-shadow:judge:relevance"},
		{"$ld:ai-shadow:judge:relevance", "$ld:ai-shadow:judge:relevance"},
	} {
		t.Run(tc.key, func(t *testing.T) {
			f := installJudged(t, 1, true)
			f.values["quality"].(map[string]any)["evaluationMetricKey"] = tc.key
			invokeAndWait(t, mustShadow(t, newJudged().handlers(), ShadowOptions{}))
			var shadow, served int
			for _, e := range f.metrics(tc.shadow) {
				if e.data["isShadow"] == true {
					shadow++
				}
			}
			for _, e := range f.metrics(tc.key) {
				if e.data["isShadow"] == nil {
					served++
				}
			}
			if shadow != 1 || served != 1 {
				t.Fatalf("shadow scores on %s: %d, served scores on %s: %d", tc.shadow, shadow, tc.key, served)
			}
			f.mu.Lock()
			defer f.mu.Unlock()
			for _, e := range f.tracks {
				if strings.Count(e.event, bridge.ShadowEventPrefix) > 1 {
					t.Errorf("key prefixed twice: %s", e.event)
				}
			}
		})
	}
}
