package openaiagents

import (
	"context"
	"fmt"
	"slices"
	"strings"
	"time"

	"github.com/google/uuid"
	"github.com/launchdarkly/go-sdk-common/v3/ldcontext"
	"github.com/openai/openai-go/v3"
	"github.com/openai/openai-go/v3/responses"
	"go.opentelemetry.io/otel"
	"go.opentelemetry.io/otel/attribute"
	"go.opentelemetry.io/otel/codes"

	"github.com/launchdarkly/go-ai-sdk/aiserver"
	"github.com/launchdarkly/go-ai-sdk/internal/handlerkit"
	"github.com/launchdarkly/go-ai-sdk/internal/kitbase"
	"github.com/launchdarkly/go-ai-sdk/internal/openaiwire"
	"github.com/launchdarkly/go-ai-sdk/internal/sdkapi"
)

// OpenAIGraph returns aiserver's model-driven graph runner with this
// package's agent handler as the only handler (openaiGraph). Any
// options.Handlers value is replaced, so the graph cannot be bound to a
// different handler. handler configures that agent handler.
// The error is NewHandler's, and nil for now.
func OpenAIGraph(key string, options aiserver.GraphOptions, handler Options) (*aiserver.AgentGraph, error) {
	handlerkit.ReportUsage("openai-agents.openaiGraph", PackageName, PackageVersion)
	options.Handlers = []*aiserver.ProviderHandler{newHandler(handler)}
	return sdkapi.Graph(key, options), nil
}

// NativeGraphOptions configure ToOpenAIAgents.
type NativeGraphOptions struct {
	// ToolHandlers supply each node's tools by config tool key.
	ToolHandlers map[string]aiserver.ToolHandler
	// Context is the LaunchDarkly context events are tracked for. Without
	// one (the zero value), the runner tracks no events.
	Context ldcontext.Context
	// Handler supplies the OpenAI client and the default MaxTurns.
	Handler Options
}

var _ aiserver.NativeGraphRunner = (*NativeGraph)(nil)

// NativeGraph runs a resolved graph as one multi-agent run: one agent per
// node, a handoff tool per outgoing edge, starting at the root.
type NativeGraph struct {
	def    *aiserver.GraphDefinition
	opts   NativeGraphOptions
	client *openai.Client
}

// ToOpenAIAgents translates def into an agent tree run natively on the
// Responses API (toOpenAIAgents). opts may be nil. Errors for
// a nil, disabled or rootless definition are returned by Invoke.
// The error is for an invalid option, and nil for now.
func ToOpenAIAgents(def *aiserver.GraphDefinition, opts *NativeGraphOptions) (*NativeGraph, error) {
	handlerkit.ReportUsage("openai-agents.toOpenAIAgents", PackageName, PackageVersion)
	if opts == nil {
		opts = &NativeGraphOptions{}
	}
	return &NativeGraph{def: def, opts: *opts, client: opts.Handler.client()}, nil
}

// buildAgents makes one agent per reachable node, then wires a handoff for
// each outgoing edge, so cycles need no build order. Instructions come from
// each node's config with variables applied. Tools are wrapped for tracking
// on each entry into the node (agentStart), under that entry's run id.
func (g *NativeGraph) buildAgents(ctx context.Context, variables map[string]any) (map[string]*agent, error) {
	agents := map[string]*agent{}
	var order []*aiserver.GraphNode
	if _, err := g.def.Traverse(ctx, func(_ context.Context, n *aiserver.GraphNode, _ map[string]any) (any, error) {
		system := handlerkit.ComposePrompt(aiserver.HandlerRequest{Config: n.Config, Variables: variables}, aiserver.ModeAgent).System
		a := newAgent(sanitizeName(n.Key), system, handlerkit.MergeSkillTools(n.Key, n.Config), g.opts.ToolHandlers)
		a.key = n.Key
		agents[n.Key] = a
		order = append(order, n)
		return nil, nil
	}); err != nil {
		return nil, err
	}
	for _, n := range order {
		for _, e := range g.def.EdgesFrom(n.Key) {
			target := agents[e.TargetKey]
			if target == nil {
				return nil, fmt.Errorf("openaiagents: graph %q: edge %s targets unknown node %q", g.def.Key, e.Key, e.TargetKey)
			}
			desc, _ := e.Handoff["description"].(string)
			agents[n.Key].addHandoff(target, e.TargetKey, desc)
		}
	}
	return agents, nil
}

// Invoke runs the graph from the root with input; variables fill each node's
// instruction templates and history (root only) precedes input as
// structured items. It returns the final agent's output and the
// run's total usage. variables and history may be nil.
func (g *NativeGraph) Invoke(ctx context.Context, input string, opts ...aiserver.CallOption) (aiserver.GraphResponse, error) {
	co := aiserver.NewCallOptions(opts...)
	variables, history := co.Variables, co.History
	def := g.def
	switch {
	case def == nil:
		return aiserver.GraphResponse{}, ErrNilGraph
	case !def.Enabled:
		return aiserver.GraphResponse{}, fmt.Errorf("%w: %q", aiserver.ErrGraphDisabled, def.Key)
	case def.Root == nil:
		return aiserver.GraphResponse{}, fmt.Errorf("%w: %q", ErrNoRoot, def.Key)
	}
	userCtx := g.opts.Context
	graphTD := handlerkit.GraphTrackData(def)
	graphTD.RunID = uuid.NewString()

	// Nodes run the agent loop directly, not through a handler, so the run
	// binds Handler.CaptureContent itself.
	ctx = sdkapi.StartInvocation(ctx, g.opts.Handler.CaptureContent)
	spanCtx, span := otel.Tracer(PackageName).Start(ctx, kitbase.GraphSpanName)
	defer span.End()
	span.SetAttributes(attribute.String("launchdarkly.graph.key", def.Key))
	// The graph flag is not an AI Config, so its span has no variation, as in the
	// other SDKs: no variation key and no feature_flag.result.* attributes.
	spanTD := graphTD
	spanTD.VariationKey = ""
	handlerkit.SetLDSpanAttributesFor(span, spanTD, userCtx) // a node opens no root span, so the run's context identity goes here
	start := time.Now()

	n := &nativeRun{g: g, ctx: spanCtx, userCtx: userCtx, tracking: userCtx.IsDefined(), graphTD: graphTD}
	defer func() { // node spans open in hooks, so a panic is caught here, not at handlerkit.StartHandlerRun
		if p := recover(); p != nil {
			if n.seg != nil {
				n.seg.span.Fail(fmt.Errorf("panic: %v", p))
			}
			span.SetStatus(codes.Error, fmt.Sprint("panic: ", p))
			panic(p)
		}
	}()
	res, err := g.run(spanCtx, variables, n, input, history)
	if err != nil {
		n.endSegment(err, "")
	}
	n.graphEvent("$ld:ai:graph:duration:total", nil, float64(time.Since(start).Milliseconds()))
	if err != nil {
		span.SetAttributes(handlerkit.FailureAttributes(spanCtx, err)...)
		span.RecordError(err)
		span.SetStatus(codes.Error, err.Error())
		n.graphEvent("$ld:ai:graph:invocation_failure", nil, 1)
		return aiserver.GraphResponse{}, err
	}
	usage := aiserver.TokenUsage{Input: float64(res.usage.Input), Output: float64(res.usage.Output)}
	usage.Total = usage.Input + usage.Output
	span.SetAttributes(attribute.String("launchdarkly.graph.path", strings.Join(n.path, "->")))
	kitbase.SetUsageSpanAttributes(span, kitbase.SpanUsage{Input: usage.Input, Output: usage.Output})
	if usage.Total > 0 {
		n.graphEvent("$ld:ai:graph:total_tokens", nil, usage.Total)
	}
	n.graphEvent("$ld:ai:graph:invocation_success", nil, 1)
	span.SetStatus(codes.Ok, "")
	return aiserver.GraphResponse{Response: aiserver.ToolResultString(res.output), Usage: usage}, nil
}

// nativeRun is one Invoke's tracking state. Each stretch of the run one agent
// is active (from agent_start to its handoff or its final answer) is a node
// run: it gets its own root span and its own per-node events, as a node run
// by aiserver.Graph does.
type nativeRun struct {
	g         *NativeGraph
	ctx       context.Context // the graph span's; node spans start under it
	userCtx   ldcontext.Context
	tracking  bool               // a run without a context tracks no events
	graphTD   aiserver.TrackData // carries the graph run id; each node entry mints its own
	runner    *runner
	rootTurns []aiserver.Message // the root's input, for its span's prompt content

	path []string
	seg  *segment // the active agent's node run
	from *agent   // the agent that handed off to the next one
}

type segment struct {
	a     *agent
	from  *agent             // nil for the root
	td    aiserver.TrackData // the node's track data under this entry's own run id
	span  kitbase.Run
	start time.Time
	usage kitbase.SpanUsage
	model string
	text  string                     // the last turn's text
	spent func() aiserver.TokenUsage // what the node run reported, for a failed entry's token events
}

func (n *nativeRun) graphEvent(event string, extra map[string]any, metric float64) {
	if n.tracking {
		handlerkit.TrackGraphEvent(event, n.userCtx, n.graphTD, extra, metric)
	}
}

func (n *nativeRun) nodeEvent(event string, td aiserver.TrackData, metric float64) {
	if n.tracking {
		aiserver.Track(event, n.userCtx, td, metric)
	}
}

func (n *nativeRun) hooks() hooks {
	return hooks{
		agentStart: n.agentStart,
		agentEnd:   func(a *agent, output any) { n.endSegment(nil, aiserver.ToolResultString(output)) },
		// A hand-off and its target's start are one node entry: this hook
		// only ends the source's run, and the runner then calls agentStart
		// for the target, which alone mints the target's run id.
		handoff: func(from, _ *agent) {
			n.endSegment(nil, n.seg.text)
			n.from = from
		},
		turnEnd: func(a *agent, resp *responses.Response) {
			n.seg.usage.Add(openaiwire.Usage(resp.Usage))
			n.seg.model = openaiwire.ResponseModel(resp, a.model)
			n.seg.text = resp.OutputText()
		},
	}
}

// agentStart records a node's first entry ($ld:ai:graph:node, once per node)
// and opens the node run. Each entry is its own model call, so it is tracked
// as its own run: it mints a run id, and the node's tools are rewrapped so
// their $ld:ai:tool_call events carry it. The runner calls tools only on its
// own goroutine, after this hook, so the swap needs no lock.
func (n *nativeRun) agentStart(a *agent) {
	if !slices.Contains(n.path, a.key) {
		n.path = append(n.path, a.key)
		n.graphEvent("$ld:ai:graph:node", map[string]any{"nodeKey": a.key, "index": len(n.path) - 1}, 1)
	}
	def := n.g.def
	td := handlerkit.NodeTrackData(def.GetNode(a.key), def.Key, uuid.NewString())
	if n.tracking {
		a.handlers = handlerkit.WrapToolHandlers(n.g.opts.ToolHandlers, n.userCtx, td)
	}
	p := handlerkit.Prompt{System: a.instructions}
	if n.from == nil {
		p.Turns = n.rootTurns // a handoff target continues the conversation through previous_response_id
	}
	scoped, spent := handlerkit.WithCallScope(n.ctx) // the node's spans label its failure; spent is what it cost
	span := handlerkit.StartHandlerRun(scoped, kitbase.HandlerSpanOptions{
		Tracer: PackageName, System: "openai", Operation: operation, RequestModel: a.model, NoRoot: true,
	}, aiserver.HandlerRequest{}, p) // a node's spans nest under the graph span; its $ld:ai:graph:node event names it
	n.runner.span = span
	n.seg = &segment{a: a, from: n.from, td: td, span: span, start: time.Now(), spent: spent}
}

// endSegment ends the active node run: its span, its per-node events, and
// the handoff into it, which succeeded only if this node answered.
func (n *nativeRun) endSegment(err error, output string) {
	s := n.seg
	if s == nil {
		return
	}
	n.seg = nil
	td := s.td
	n.nodeEvent("$ld:ai:duration:total", td, float64(time.Since(s.start).Milliseconds()))
	handoff := "$ld:ai:graph:handoff_success"
	if err != nil {
		s.span.Fail(err)
		n.nodeEvent("$ld:ai:generation:error", td, 1)
		if n.tracking {
			handlerkit.TrackTokens(n.userCtx, td, s.spent()) // tokens spent before the node failed
		}
		handoff = "$ld:ai:graph:handoff_failure"
	} else {
		s.span.Finish(s.model, output)
		n.nodeEvent("$ld:ai:generation:success", td, 1)
		for event, v := range map[string]float64{"$ld:ai:tokens:total": s.usage.Input + s.usage.Output, "$ld:ai:tokens:input": s.usage.Input, "$ld:ai:tokens:output": s.usage.Output} {
			if v > 0 {
				n.nodeEvent(event, td, v)
			}
		}
	}
	if s.from != nil {
		n.graphEvent(handoff, map[string]any{"sourceKey": s.from.key, "targetKey": s.a.key}, 1)
	}
}

// run builds the agents and runs the root; one run spans every handoff, so
// the turn cap is the root node's (as in the JavaScript and Python adapters).
func (g *NativeGraph) run(ctx context.Context, variables map[string]any, n *nativeRun, input string, history []aiserver.Message) (runResult, error) {
	agents, err := g.buildAgents(ctx, variables)
	if err != nil {
		return runResult{}, err
	}
	root := g.def.Root
	// History seeds the root only; handoff targets see the conversation
	// through previous_response_id, never the original history array.
	turns := handlerkit.ComposePrompt(aiserver.HandlerRequest{UserInput: input, History: history}, aiserver.ModeAgent).Turns
	n.rootTurns = turns
	r := &runner{client: g.client, maxTurns: maxTurns(root.Config.Model.Parameters, g.opts.Handler.MaxTurns)}
	n.runner, r.hooks = r, n.hooks()
	res, _, err := r.run(ctx, agents[root.Key], openaiwire.Turns(turns))
	return res, err
}
