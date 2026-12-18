package aiserver

import (
	"context"
	"fmt"
	"maps"
	"math/rand/v2"
	"strings"

	"github.com/launchdarkly/go-sdk-common/v3/ldcontext"
	"github.com/launchdarkly/go-sdk-common/v3/ldvalue"

	"github.com/launchdarkly/go-ai-sdk/internal/bridge"
	"github.com/launchdarkly/go-ai-sdk/internal/judging"
	"github.com/launchdarkly/go-ai-sdk/internal/kitbase"
)

// sampled is a seam so tests can make sampling deterministic.
var sampled = func(rate float64) bool { return rand.Float64() < rate }

type judgeArgs struct {
	cfg        AiConfig
	userCtx    ldcontext.Context
	handler    *ProviderHandler
	handlers   []*ProviderHandler
	userInput  string
	output     string
	parentTD   TrackData
	graphKey   string
	trajectory string
	// existingClient resolves judges on the initialized client, never
	// starting one.
	existingClient bool
	// logErrors logs a failed judge and runs the rest instead of returning
	// the failure.
	logErrors bool
	// run is the run options of each judge's own call: zero, except on a
	// shadow run (see judgeRun).
	run bridge.RunOptions
	// deferred builds tasks the application runs later with RunJudge and
	// its own handlers. With no handlers passed, every judge is handed off;
	// with some, a judge none of them covers is skipped, as when running.
	deferred bool
}

func collapseMessages(cfg AiConfig) AiConfig {
	if len(cfg.Messages) == 0 || cfg.Instructions != "" {
		return cfg
	}
	texts := make([]string, len(cfg.Messages))
	for i, m := range cfg.Messages {
		texts[i] = kitContentText(m)
	}
	cfg.Instructions = strings.Join(texts, "\n\n")
	cfg.Messages = nil
	return cfg
}

func providerMatches(p ProvidesFor, provider string) bool {
	return p.Provider == provider || p.Provider == kitbase.WildcardProvider
}

// pickJudgeHandler applies the judge handler priority: exact provider+mode
// (or wildcard), then an agent handler for a messages judge (collapsing its
// messages), then the parent handler when it covers the provider. ok=false
// skips the judge rather than send a model to the wrong provider's API.
func pickJudgeHandler(parent *ProviderHandler, handlers []*ProviderHandler, provider string, mode Mode) (h *ProviderHandler, collapse, ok bool) {
	if handlers == nil {
		if parent == nil || !providerMatches(parent.ProvidesFor, provider) {
			return nil, false, false
		}
		return parent, mode == ModeMessages && handlerMode(parent) == ModeAgent, true
	}
	for _, c := range handlers {
		if providerMatches(c.ProvidesFor, provider) && handlerMode(c) == mode {
			return c, false, true
		}
	}
	if mode == ModeMessages {
		for _, c := range handlers {
			if providerMatches(c.ProvidesFor, provider) && handlerMode(c) == ModeAgent {
				return c, true, true
			}
		}
	}
	if parent != nil && providerMatches(parent.ProvidesFor, provider) {
		return parent, mode == ModeMessages && handlerMode(parent) == ModeAgent, true
	}
	return nil, false, false
}

func activeJudges(cfg AiConfig) []JudgeRef {
	if cfg.JudgeConfiguration == nil {
		return nil
	}
	var out []JudgeRef
	for _, j := range cfg.JudgeConfiguration.Judges {
		if j.SamplingRate > 0 && sampled(j.SamplingRate) {
			out = append(out, j)
		}
	}
	return out
}

// resolveJudge fetches a judge's config. A judge runs after the response is
// already produced and paid for, so a judge that cannot be resolved (most
// often one toggled off in LaunchDarkly) is logged and skipped rather than
// failing the call, as in the JavaScript SDK.
func resolveJudge(ctx context.Context, key string, userCtx ldcontext.Context, existingClient bool) (AiConfig, VariationMeta, ldvalue.Value, bool) {
	cfg, meta, value, err := extractVariation(ctx, key, userCtx, nil, existingClient)
	if err != nil {
		sdkLogger().Error("judge skipped: its config could not be resolved", "judge", key, "error", err)
		return AiConfig{}, VariationMeta{}, ldvalue.Null(), false
	}
	if judging.HasOutputFormat(cfg.OutputFormat, cfg.Raw) {
		sdkLogger().Warn("judge outputFormat is ignored: a judge always returns {score, reasoning}", "judge", key)
		cfg = withoutOutputFormat(cfg)
	}
	return cfg, meta, value, true
}

// withoutOutputFormat drops a judge's own outputFormat, which would conflict
// with the {score, reasoning} verdict. Raw is cloned so the cached source
// config keeps it.
func withoutOutputFormat(cfg AiConfig) AiConfig {
	cfg.OutputFormat = nil
	cfg.Raw = maps.Clone(cfg.Raw)
	delete(cfg.Raw, "outputFormat")
	return cfg
}

// runJudges executes the configured judges inline. Judges never get
// the caller's tools. A provider failure is returned; an unparseable verdict
// is logged and that judge is skipped.
func runJudges(ctx context.Context, a judgeArgs) (map[string]JudgeResult, error) {
	results := map[string]JudgeResult{}
	for _, j := range activeJudges(a.cfg) {
		err := recoverJudgePanic(a.logErrors, func() error {
			return runJudge(ctx, a, j, results)
		})
		if err != nil && a.logErrors {
			sdkLogger().Error("judge failed", "judge", j.Key, "error", err)
			continue
		}
		if err != nil {
			return results, err
		}
	}
	return results, nil
}

// runJudge is one judge's whole step: resolve its config, pick its handler,
// build its input, run it, and record a numeric verdict in results. A judge
// that cannot be resolved or has no handler is skipped with a nil error.
func runJudge(ctx context.Context, a judgeArgs, j JudgeRef, results map[string]JudgeResult) error {
	jcfg, jmeta, jvalue, ok := resolveJudge(ctx, j.Key, a.userCtx, a.existingClient)
	if !ok {
		return nil
	}
	h, collapse, ok := pickJudgeHandler(a.handler, a.handlers, jcfg.Provider.Name, kitNormalizeMode(jmeta.Mode))
	if !ok {
		return nil
	}
	effective := jcfg
	if collapse {
		effective = collapseMessages(jcfg)
	}
	history := judging.BuildMessageHistory(a.userInput, a.trajectory, a.output)
	return withJudgeEvaluation(ctx, j.Key, a.parentTD, func(ctx context.Context, record func(string, float64, string)) error {
		res, err := executeAndTrack(ctx, execArgs{
			configKey: j.Key, config: effective, meta: jmeta, value: jvalue, userCtx: a.userCtx, handler: h,
			userInput: a.output, graphKey: a.graphKey, run: a.run, epoch: parentEpoch(a.parentTD),
			// input is always sent ("" when there is none), so a rubric's {{input}}
			// never renders as the literal placeholder.
			variables: map[string]any{"message_history": history, "response_to_evaluate": a.output, "input": a.userInput},
		})
		if err != nil {
			return err
		}
		entries, terr := judging.TypesafeEntries(res.Output)
		if terr != nil {
			sdkLogger().Error("judge returned invalid output", "judge", j.Key, "error", terr)
			return nil
		}
		// One TypeSafe call: every label gets the call's full usage and is
		// tracked on its own eventKey, never on evaluationMetricKey.
		for _, e := range entries {
			key := j.Key + "." + e.Key
			results[key] = JudgeResult{Score: e.Score, Response: e.Reason, Usage: res.Usage, EventKey: e.EventKey}
			record(key, e.Score, judgeExplanation(h, e.Reason))
			td := a.parentTD
			td.JudgeConfigKey = key
			track(e.EventKey, a.userCtx, td, e.Score)
		}
		if entries != nil {
			return nil
		}
		rawScore, reasoning, perr := judging.ParseVerdict(res.Output)
		score, numeric := judging.NumericScore(rawScore)
		if perr != nil || !numeric {
			sdkLogger().Error("judge returned invalid output", "judge", j.Key)
			return nil
		}
		results[j.Key] = JudgeResult{Score: score, Response: reasoning, Usage: res.Usage}
		record("", score, judgeExplanation(h, reasoning))
		if jcfg.EvaluationMetricKey != "" {
			td := a.parentTD
			td.JudgeConfigKey = j.Key
			track(jcfg.EvaluationMetricKey, a.userCtx, td, score)
		}
		return nil
	})
}

// parentEpoch is the client epoch the graded run began under: 0 (take the
// current one) when it carried no shadow marker.
func parentEpoch(td TrackData) uint64 {
	if td.extra == nil {
		return 0
	}
	return td.extra.epoch
}

// recoverJudgePanic runs one judge's whole step. With recoverIt, a panic
// anywhere in it (resolving the judge, picking its handler, building its
// input, or the run) becomes that judge's error, so the caller logs it and
// runs the other judges, as JS and Python do. A panic in the run was already
// tracked as a failed generation by trackPanic before it reached here.
// Without recoverIt, the panic propagates as before.
func recoverJudgePanic(recoverIt bool, run func() error) (err error) {
	if recoverIt {
		defer func() {
			if r := recover(); r != nil {
				err = fmt.Errorf("judge panicked: %v", r)
			}
		}()
	}
	return run()
}

// buildJudgeTasksArgs are the inputs to buildJudgeTasksFromArgs: the parent
// invocation's config, context, handlers, input, output and track data.
type buildJudgeTasksArgs struct {
	Config      AiConfig
	UserContext ldcontext.Context
	Handler     *ProviderHandler
	Handlers    []*ProviderHandler
	UserInput   string
	Output      string
	TrackData   TrackData
	Trajectory  string
}

// buildJudgeTasksFromArgs resolves the configured judges into serialisable tasks
// without running them (prepareAsyncJudge in JS and Python). Sampling applies.
func buildJudgeTasksFromArgs(ctx context.Context, args buildJudgeTasksArgs) ([]JudgeTask, error) {
	reportUsage("client.buildJudgeTasks", "", "")
	return buildJudgeTasks(ctx, judgeArgs{
		cfg: args.Config, userCtx: args.UserContext, handler: args.Handler, handlers: args.Handlers,
		userInput: args.UserInput, output: args.Output, parentTD: args.TrackData, trajectory: args.Trajectory,
	})
}

func buildJudgeTasks(ctx context.Context, a judgeArgs) ([]JudgeTask, error) {
	tasks := []JudgeTask{}
	for _, j := range activeJudges(a.cfg) {
		jcfg, jmeta, jvalue, ok := resolveJudge(ctx, j.Key, a.userCtx, a.existingClient)
		if !ok {
			continue
		}
		mode := kitNormalizeMode(jmeta.Mode)
		_, collapse, ok := pickJudgeHandler(a.handler, a.handlers, jcfg.Provider.Name, mode)
		if !ok && (!a.deferred || len(a.handlers) > 0) {
			if len(a.handlers) > 0 {
				sdkLogger().Warn("Judge skipped: no handler covers its provider", "judgeKey", j.Key, "provider", jcfg.Provider.Name)
			}
			continue
		}
		tasks = append(tasks, JudgeTask{
			ConfigKey: j.Key, JudgeConfig: jcfg, JudgeMeta: jmeta, JudgeValue: jvalue, ActualOutput: a.output,
			UserInput: a.userInput, Trajectory: a.trajectory, UserContext: a.userCtx,
			JudgeProvider: jcfg.Provider.Name, JudgeMode: mode, CollapseMessages: collapse,
			EvaluationMetricKey: jcfg.EvaluationMetricKey, ParentTrackData: a.parentTD,
		})
	}
	return tasks, nil
}

// judgeExplanation is the reason, or "" when h does not capture content.
func judgeExplanation(h *ProviderHandler, reason string) string {
	if h.CaptureContent.enabled() {
		return reason
	}
	return ""
}

// JudgeRunResult is a deferred judge's verdict. TrackData has
// judgeConfigKey merged in, ready for Track on the caller's goroutine.
//
// For a multi-label (TypeSafe) judge, Score, Response, EventKey and
// TrackData.JudgeConfigKey are the first label's. Track each entry of
// Metrics, not those top-level fields and not evaluationMetricKey.
type JudgeRunResult struct {
	Score     float64
	Response  string
	Usage     TokenUsage
	TrackData TrackData
	// EventKey is the first label's metric; "" for a classic judge.
	EventKey string
	// Results holds one result per label, keyed `<judge key>.<label key>`;
	// nil for a classic judge.
	Results map[string]JudgeResult
	// Metrics holds one LaunchDarkly metric per label; nil for a classic judge.
	Metrics []JudgeMetric
}

// JudgeMetric is one label's metric from a multi-label judge: track Score
// under EventKey with JudgeConfigKey in the track data.
type JudgeMetric struct {
	EventKey       string  `json:"eventKey"`
	Score          float64 `json:"score"`
	JudgeConfigKey string  `json:"judgeConfigKey"`
}

// RunJudge executes a deferred judge task with an explicit handler list and
// no global registry. It returns (nil, nil) when no handler fits or the
// verdict is not a finite numeric score, and an error for provider failures.
func RunJudge(ctx context.Context, task JudgeTask, handlers []*ProviderHandler) (*JudgeRunResult, error) {
	reportUsage("client.runJudge", "", "")
	var h *ProviderHandler
	for _, c := range handlers {
		if providerMatches(c.ProvidesFor, task.JudgeProvider) && handlerMode(c) == task.JudgeMode {
			h = c
			break
		}
	}
	if h == nil && task.JudgeMode == ModeMessages {
		for _, c := range handlers {
			if providerMatches(c.ProvidesFor, task.JudgeProvider) && handlerMode(c) == ModeAgent {
				h = c
				break
			}
		}
	}
	if h == nil {
		return nil, nil
	}
	cfg := withoutOutputFormat(task.JudgeConfig) // a task from an older SDK may still carry it
	// A messages judge on an agent handler gets its messages collapsed. The
	// handler picked here decides, not task.CollapseMessages: the task may
	// have been built with other handlers, or none.
	if task.JudgeMode == ModeMessages && handlerMode(h) == ModeAgent {
		cfg = collapseMessages(cfg)
	}
	vars := map[string]any{}
	vars["message_history"] = judging.BuildMessageHistory(task.UserInput, task.Trajectory, task.ActualOutput)
	vars["response_to_evaluate"] = task.ActualOutput
	vars["input"] = task.UserInput // always present, "" when there is none

	var out *JudgeRunResult
	err := withJudgeEvaluation(ctx, task.ConfigKey, task.ParentTrackData, func(ctx context.Context, record func(string, float64, string)) error {
		res, err := executeAndTrack(ctx, execArgs{
			configKey: task.ConfigKey, config: cfg, meta: task.JudgeMeta, value: task.JudgeValue, userCtx: task.UserContext,
			handler: h, userInput: task.ActualOutput, variables: vars,
		})
		if err != nil {
			return err
		}
		// The score belongs to the evaluated (parent) config, exactly as in the inline path.
		td := task.ParentTrackData
		entries, terr := judging.TypesafeEntries(res.Output)
		if terr != nil {
			return nil
		}
		if entries != nil {
			first := entries[0]
			td.JudgeConfigKey = task.ConfigKey + "." + first.Key
			out = &JudgeRunResult{Score: first.Score, Response: first.Reason, Usage: res.Usage, TrackData: td,
				EventKey: first.EventKey, Results: map[string]JudgeResult{}}
			for _, e := range entries {
				key := task.ConfigKey + "." + e.Key
				out.Results[key] = JudgeResult{Score: e.Score, Response: e.Reason, Usage: res.Usage, EventKey: e.EventKey}
				out.Metrics = append(out.Metrics, JudgeMetric{EventKey: e.EventKey, Score: e.Score, JudgeConfigKey: key})
				record(key, e.Score, judgeExplanation(h, e.Reason))
			}
			return nil
		}
		rawScore, reasoning, perr := judging.ParseVerdict(res.Output)
		score, numeric := judging.NumericScore(rawScore)
		if perr != nil || !numeric {
			return nil
		}
		record("", score, judgeExplanation(h, reasoning))
		td.JudgeConfigKey = task.ConfigKey
		out = &JudgeRunResult{Score: score, Response: reasoning, Usage: res.Usage, TrackData: td}
		return nil
	})
	return out, err
}
