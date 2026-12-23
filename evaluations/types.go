// Package evaluations implements Evaluations from Code: it
// runs a dataset through caller-supplied handlers, scores the outputs against
// judges and scorers, reports every result to LaunchDarkly as custom events,
// and polls the run summary until every row is accounted for. When the
// summary reports a pass rate threshold, it then reads LaunchDarkly's verdict
// from the run itself.
//
// Import it as github.com/launchdarkly/go-ai-sdk/evaluations. Start with
// InitEvaluations, then call EvaluationsModule.Run.
package evaluations

import (
	"context"
	"errors"
	"fmt"
	"math"
	"strings"
	"time"

	"github.com/launchdarkly/go-ai-sdk/aiserver"
)

// Sentinel errors; every error the package returns wraps one of them.
var (
	// ErrInvalidArgument: a run argument failed validation before any I/O.
	ErrInvalidArgument = errors.New("invalid argument")
	// ErrMissingCredential: InitEvaluations could not resolve LD_PROJECT_KEY, LD_API_TOKEN or LD_SDK_KEY.
	ErrMissingCredential = errors.New("missing credential")
	// ErrNoClient: no LaunchDarkly client is available to emit result events.
	ErrNoClient = errors.New("no LaunchDarkly client")
	// ErrAPI: the management API answered with a non-2xx status (see APIError).
	ErrAPI = errors.New("management API error")
	// ErrTransport: a management API request failed without a response.
	ErrTransport = errors.New("management API transport failure")
	// ErrInvalidResponse: a management API response had an unexpected shape.
	ErrInvalidResponse = errors.New("invalid management API response")
	// ErrNotFound: a referenced AI Config, variation, model config, tool or
	// dataset does not exist in the project.
	ErrNotFound = errors.New("not found")
	// ErrInvalidConfig: an AI Config read from LaunchDarkly cannot be run
	// with the supplied handlers or tools.
	ErrInvalidConfig = errors.New("invalid AI Config for this run")
	// ErrJudgeResolution: a judge could not be resolved or has no handler.
	ErrJudgeResolution = errors.New("judge resolution failed")
	// ErrUploadFailed: an inline dataset batch did not upload; the run was cancelled.
	ErrUploadFailed = errors.New("inline dataset upload failed")
	// ErrPollTimeout: the run summary never became terminal.
	ErrPollTimeout = errors.New("summary polling timed out")
)

func invalid(format string, args ...any) error {
	return fmt.Errorf("evaluations: %w: "+format, append([]any{ErrInvalidArgument}, args...)...)
}

// GenerationMode is the mode of a generation written in code, as the
// LaunchDarkly UI shows it: GenerationModeCompletion or GenerationModeAgent.
type GenerationMode string

// Generation modes accepted by GenerationConfig.Mode.
const (
	GenerationModeCompletion GenerationMode = "completion"
	GenerationModeAgent      GenerationMode = "agent"
)

// GenerationConfig holds the generation settings written in code.
type GenerationConfig struct {
	// Provider names the generation provider (for example "OpenAI"). Required.
	Provider string
	// Model is the provider's model ID. Required.
	Model string
	// Mode is required and has no default. Choose "completion" when the AI
	// Config uses a list of messages and the handler sends one request to a
	// chat or messages API. Choose "agent" when the AI Config uses one
	// instructions block and an agent framework runs the model, for example
	// OpenAI Agents, Claude Agents, or LangChain agents. The value must match
	// the mode of a handler in the pool; when unsure, use the AI Config's mode
	// in LaunchDarkly. Mode selects the handler only and is never sent to
	// LaunchDarkly.
	Mode GenerationMode
	// Parameters are model parameters; nil when none.
	Parameters map[string]any
	// Instructions is the agent prompt. Mutually exclusive with Messages.
	Instructions string
	// Messages is the completion prompt. Mutually exclusive with Instructions.
	Messages []aiserver.Message
	// PromptSnippets fill {{snippet.<name>}} placeholders at config-build time.
	PromptSnippets map[string]string
	// OutputFormat is a JSON Schema forwarded to the handler config.
	OutputFormat map[string]any
}

// GenerationOverrides replace single fields of the settings read from an AI
// Config variation. There is no Mode: the AI Config supplies it. Setting
// Instructions or Messages replaces both fetched prompt fields; Parameters
// merge key by key.
type GenerationOverrides struct {
	Provider       string
	Model          string
	Parameters     map[string]any
	Instructions   string
	Messages       []aiserver.Message
	PromptSnippets map[string]string
	OutputFormat   map[string]any
}

// AIConfigRef identifies an existing AI Config variation whose latest
// version seeds the run's generation settings.
type AIConfigRef struct {
	// Key is the AI Config key.
	Key string
	// Variation is the variation key.
	Variation string
}

// ToolSource says where an EvalTool came from.
type ToolSource string

const (
	// ToolSourceInline is a tool defined in code.
	ToolSourceInline ToolSource = "inline"
	// ToolSourceLibrary is a tool read from the LaunchDarkly tool library
	// with ToolsClient.Get.
	ToolSourceLibrary ToolSource = "library"
)

// EvalTool is a tool a run gives to its handler. Pass a slice of these in
// RunOptions.Tools.
//
// Write a struct literal to define a tool in code. Schema is required, and
// an empty map is valid. Source is then ToolSourceInline and Version is 0.
// Neither can be set in a literal, so a literal is always inline.
//
// Call EvaluationsModule.Tools().Get instead to use a tool from the
// LaunchDarkly tool library. That returns a tool with Source
// ToolSourceLibrary and the version it pinned.
//
// A key must be lowercase. An *aiserver.NativeTool implementation is valid
// only for a library tool, because the provider supplies its schema. Run
// copies Schema when it validates the tool, so later changes to the caller's
// map do not reach the run. Do not change Key, Schema or Description of a
// library tool: Run rejects it, because the run would record the pinned
// version for a different tool. Define an inline tool instead.
type EvalTool struct {
	// Key is the tool key. Must be lowercase.
	Key string
	// Implementation is what the handler calls: an aiserver.ToolFunc, or an
	// *aiserver.NativeTool for a library tool.
	Implementation aiserver.ToolHandler
	// Schema is the JSON Schema of the tool's parameters.
	Schema map[string]any
	// Description is shown to the model. Default "".
	Description string

	library *libraryPin // set only by ToolsClient.Get
}

// libraryPin is what ToolsClient.Get read. Run checks the exported fields
// against it, so a copy edited after Get cannot be recorded as this version.
type libraryPin struct {
	key, description string
	schema           map[string]any
	version          int
	projectKey       string
}

// Source is ToolSourceLibrary for a tool from ToolsClient.Get, else
// ToolSourceInline.
func (t EvalTool) Source() ToolSource {
	if t.library != nil {
		return ToolSourceLibrary
	}
	return ToolSourceInline
}

// Version is the library version ToolsClient.Get pinned; 0 for an inline
// tool.
func (t EvalTool) Version() int {
	if t.library != nil {
		return t.library.version
	}
	return 0
}

// ProjectKey is the project ToolsClient.Get read a library tool from; "" for
// an inline tool.
func (t EvalTool) ProjectKey() string {
	if t.library != nil {
		return t.library.projectKey
	}
	return ""
}

// DatasetRow is the public dataset row type: what a scorer receives. It is
// not an inline row type; InlineRows takes map[string]any rows.
type DatasetRow struct {
	RowIndex       int
	Input          string
	ExpectedOutput string
	Variables      map[string]any
	Metadata       map[string]any
}

// Dataset is the run's row source: a DatasetKey or InlineRows.
type Dataset interface{ isDataset() }

// DatasetKey is the key of a dataset hosted in LaunchDarkly.
type DatasetKey string

func (DatasetKey) isDataset() {}

// InlineRows is a dataset defined in code. Each element is a map[string]any
// in the upload wire shape: input, expectedOutput, variables, metadata and an
// optional rowIdx. A DatasetRow is what a scorer receives; Run rejects one here.
type InlineRows []any

func (InlineRows) isDataset() {}

// SuccessDirection is which way a scorer's score points.
type SuccessDirection string

// Scorer success directions.
const (
	HigherIsBetter SuccessDirection = "higher_is_better"
	LowerIsBetter  SuccessDirection = "lower_is_better"
)

// Default thresholds.
const (
	defaultJudgeThreshold    = 0.5
	defaultScorerThreshold   = 1.0
	defaultPassRateThreshold = 0.95
)

// Criterion is a Judge or a Scorer.
type Criterion interface {
	criterionType() string
	validate() error
	wire() map[string]any
}

// JudgeOptions are the optional fields of a judge reference. A nil
// threshold takes its default.
type JudgeOptions struct {
	Threshold          *float64
	PassRateThreshold  *float64
	GroundTruthContext string
}

// Judge references a LaunchDarkly AI Judge config. Its success direction is
// the judge's own (isInverted) and cannot be set here.
type Judge struct {
	key                string
	threshold          float64
	passRate           float64
	groundTruthContext string
}

// NewJudge validates and returns a judge reference.
func NewJudge(key string, opts *JudgeOptions) (*Judge, error) {
	if opts == nil {
		opts = &JudgeOptions{}
	}
	j := &Judge{key: key, threshold: orDefault(opts.Threshold, defaultJudgeThreshold),
		passRate: orDefault(opts.PassRateThreshold, defaultPassRateThreshold), groundTruthContext: opts.GroundTruthContext}
	if err := j.validate(); err != nil {
		return nil, err
	}
	return j, nil
}

// Key is the judge config key, which is also its criterion identity.
func (j *Judge) Key() string { return j.key }

func (j *Judge) criterionType() string { return j.key }

func (j *Judge) validate() error {
	if strings.TrimSpace(j.key) == "" {
		return invalid("judge key must not be blank")
	}
	return validateThresholds(j.threshold, j.passRate)
}

func (j *Judge) wire() map[string]any {
	opts := map[string]any{"threshold": j.threshold, "passRateThreshold": j.passRate}
	if j.groundTruthContext != "" {
		opts["groundTruthContext"] = j.groundTruthContext
	}
	return map[string]any{"criterionType": j.key, "kind": "judge", "judgeKey": j.key, "options": opts}
}

// ScorerFunc scores one generated output. It must return a finite number in
// 0–1; an error or panic becomes a scorer_raised result.
type ScorerFunc func(ctx context.Context, row DatasetRow, output any) (float64, error)

// ScorerOptions are the optional fields of a scorer. A nil threshold takes
// its default; an empty direction is HigherIsBetter.
type ScorerOptions struct {
	Threshold         *float64
	PassRateThreshold *float64
	SuccessDirection  SuccessDirection
}

// Scorer is a local deterministic criterion; it makes no model call.
type Scorer struct {
	name      string
	fn        ScorerFunc
	threshold float64
	passRate  float64
	direction SuccessDirection
}

// NewScorer validates and returns a scorer.
func NewScorer(name string, fn ScorerFunc, opts *ScorerOptions) (*Scorer, error) {
	if opts == nil {
		opts = &ScorerOptions{}
	}
	dir := opts.SuccessDirection
	if dir == "" {
		dir = HigherIsBetter
	}
	s := &Scorer{name: name, fn: fn, threshold: orDefault(opts.Threshold, defaultScorerThreshold),
		passRate: orDefault(opts.PassRateThreshold, defaultPassRateThreshold), direction: dir}
	if err := s.validate(); err != nil {
		return nil, err
	}
	return s, nil
}

// Name is the scorer's name, which is also its criterion identity.
func (s *Scorer) Name() string { return s.name }

func (s *Scorer) criterionType() string { return s.name }

func (s *Scorer) validate() error {
	if strings.TrimSpace(s.name) == "" {
		return invalid("scorer name must not be blank")
	}
	if s.fn == nil {
		return invalid("scorer %q fn must be callable", s.name)
	}
	if s.direction != HigherIsBetter && s.direction != LowerIsBetter {
		return invalid("scorer %q success direction must be %q or %q, got %q", s.name, HigherIsBetter, LowerIsBetter, s.direction)
	}
	return validateThresholds(s.threshold, s.passRate)
}

func (s *Scorer) wire() map[string]any {
	return map[string]any{"criterionType": s.name, "kind": "scorer", "successDirection": string(s.direction),
		"options": map[string]any{"threshold": s.threshold, "passRateThreshold": s.passRate}}
}

func orDefault(p *float64, def float64) float64 {
	if p == nil {
		return def
	}
	return *p
}

// validateThresholds rejects NaN and ±Inf explicitly: NaN compares false
// against both range bounds.
func validateThresholds(threshold, passRate float64) error {
	for _, f := range []struct {
		name string
		v    float64
	}{{"threshold", threshold}, {"passRateThreshold", passRate}} {
		if math.IsNaN(f.v) || math.IsInf(f.v, 0) || f.v < 0 || f.v > 1 {
			return invalid("%s must be a finite number between 0 and 1, got %v", f.name, f.v)
		}
	}
	return nil
}

// RunOptions are the arguments to EvaluationsModule.Run.
type RunOptions struct {
	// Key names the offline evaluation Run reuses. The same key on a later
	// Run updates that evaluation and creates only a new run. It must match
	// ^[a-z0-9][a-z0-9._-]*$ and be at most 128 characters.
	Key string
	// Dataset is a DatasetKey or InlineRows. Required.
	Dataset Dataset
	// Handler and Handlers supply the pool; set exactly one. Handler h is
	// the same as Handlers []{h}. Every config selects its handler by
	// provider and mode.
	Handler  *aiserver.ProviderHandler
	Handlers []*aiserver.ProviderHandler
	// Generation (settings in code) or AIConfig (read from LaunchDarkly):
	// set exactly one. Overrides apply only with AIConfig.
	Generation *GenerationConfig
	AIConfig   *AIConfigRef
	Overrides  *GenerationOverrides
	// Tools are the tools the handler may call: inline tools written as
	// literals, and library tools from Tools().Get. Run issues no tool
	// request. A key may appear once, compared without case. With AIConfig,
	// nil Tools while the variation lists tools is an ErrInvalidConfig,
	// because the run has no implementation for them; a variation tool
	// missing from Tools is logged as unused. An empty non-nil slice runs
	// with no tools, even when the variation lists some.
	Tools []EvalTool
	// Criteria are judges and scorers. nil with AIConfig uses the
	// variation's judges; a non-nil empty slice runs generation only.
	Criteria []Criterion
	// Concurrency bounds in-flight handler calls, and separately in-flight
	// judge and scorer calls. 0 means 10.
	Concurrency int
	// PollInterval and PollTimeout govern summary polling. 0 means the
	// default (2s and 3m).
	PollInterval time.Duration
	PollTimeout  time.Duration
	// PollIntervalExact and PollTimeoutExact, when non-nil, replace
	// PollInterval and PollTimeout and are used as given, so zero is a real
	// zero: no wait between polls, or a single poll before the deadline.
	// A negative PollInterval or PollTimeout is still rejected when its
	// Exact field is set.
	PollIntervalExact *time.Duration
	PollTimeoutExact  *time.Duration
	// GitHub links the run to the GitHub repository, commit and pull
	// request it came from. In GitHub Actions these are detected from
	// GITHUB_REPOSITORY, GITHUB_SHA, and GITHUB_REF or the event payload; a
	// field set here overrides the detected value, and outside GitHub
	// Actions only the fields set here are sent. A run with any of them is
	// recorded with source "github". nil detects; set Disable to turn
	// detection off and record an ordinary API run. Checked before any
	// network I/O.
	GitHub *GitHubOptions
}

// EvalVerdict is LaunchDarkly's ruling on a run, or on one criterion, against a
// pass rate threshold. The zero value means no verdict: none was recorded,
// none was served, or LaunchDarkly returned a value this release does not
// recognise.
type EvalVerdict string

// The verdicts this release recognises.
const (
	EvalVerdictPass EvalVerdict = "pass"
	EvalVerdictFail EvalVerdict = "fail"
)

// CriterionSummary is one criterion's row counts and pass-rate outcome.
// Errored rows count against the pass rate.
type CriterionSummary struct {
	// CriterionType is the judge key or scorer name.
	CriterionType string
	// PassRateThreshold is the threshold pinned on the run's evaluation, or nil.
	PassRateThreshold *float64
	PassedRows        int
	FailedRows        int
	ErrorRows         int
	// PassRate is the criterion's passed rows over all rows, or nil.
	PassRate *float64
	// PassRateVerdict is the criterion's verdict, or "" when there is none.
	PassRateVerdict EvalVerdict
}

// RunSummary are the run's row counts and per-criterion summaries.
type RunSummary struct {
	TotalRows   int
	PassedRows  int
	FailedRows  int
	ErrorRows   int
	PendingRows int
	// Criteria hold one entry per criterion on the run's evaluation, in the
	// order LaunchDarkly returned them. Empty when LaunchDarkly does not
	// serve them for the project.
	Criteria []CriterionSummary
}

// EvalRunResult is the outcome of a run.
type EvalRunResult struct {
	// Passed follows Verdict when there is one. Without one, it is true iff
	// the terminal summary has no error and no failed rows.
	Passed  bool
	URL     string
	RunID   string
	Summary RunSummary
	// Verdict is LaunchDarkly's ruling on the run: EvalVerdictFail when any
	// criterion missed its pass rate threshold, EvalVerdictPass otherwise. It is
	// "" when no criterion on the run's evaluation has a pass rate threshold,
	// when LaunchDarkly does not serve verdicts for the project, or when the
	// verdict could not be read in time.
	Verdict EvalVerdict
}
