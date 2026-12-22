package googleadkagents

import (
	"context"
	"fmt"
	"strings"
	"sync"
	"time"

	"github.com/google/uuid"
	"github.com/launchdarkly/go-sdk-common/v3/ldcontext"
	"go.opentelemetry.io/otel"
	"go.opentelemetry.io/otel/attribute"
	"go.opentelemetry.io/otel/codes"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/agent/llmagent"
	"google.golang.org/adk/v2/model"
	"google.golang.org/adk/v2/plugin"
	"google.golang.org/adk/v2/runner"
	"google.golang.org/adk/v2/session"
	"google.golang.org/adk/v2/tool"
	"google.golang.org/adk/v2/tool/functiontool"
	"google.golang.org/genai"

	"github.com/launchdarkly/go-ai-sdk/aiserver"
	"github.com/launchdarkly/go-ai-sdk/internal/handlerkit"
	"github.com/launchdarkly/go-ai-sdk/internal/kitbase"
	"github.com/launchdarkly/go-ai-sdk/internal/sdkapi"
)

// GoogleAdkGraph returns aiserver's model-driven graph runner with this
// package's agent handler as the only handler (googleAdkGraph).
func GoogleAdkGraph(key string, options aiserver.GraphOptions, handlerOpts Options) (*aiserver.AgentGraph, error) {
	handlerkit.ReportUsage("google-adk-agents.googleAdkGraph", PackageName, PackageVersion)
	h, err := newHandler(handlerOpts)
	if err != nil {
		return nil, err
	}
	options.Handlers = []*aiserver.ProviderHandler{h}
	return sdkapi.Graph(key, options), nil
}

// NativeGraphOptions configure ToAdkAgents.
type NativeGraphOptions struct {
	ToolHandlers map[string]aiserver.ToolHandler
	Context      ldcontext.Context
	Handler      Options
}

var _ aiserver.NativeGraphRunner = (*NativeGraph)(nil)

// NativeGraph runs a resolved graph as one multi-agent run with ADK.
type NativeGraph struct {
	def  *aiserver.GraphDefinition
	opts NativeGraphOptions
}

// routingSuffix matches aiserver's graph routing guidance so transfer tools
// end the source turn instead of answering for the next node.
const routingSuffix = "\n\nComplete your task using your available tools first. Only once your own part is done, call exactly one transfer tool to route to the next agent. Do not answer the parts of the request that belong to the agent you route to."

// ToAdkAgents translates def into an agent tree run natively on the ADK
// runner (toAdkAgents). opts may be nil. Errors for a nil, disabled or
// rootless definition are returned by Invoke.
func ToAdkAgents(def *aiserver.GraphDefinition, opts *NativeGraphOptions) *NativeGraph {
	handlerkit.ReportUsage("google-adk-agents.toAdkAgents", PackageName, PackageVersion)
	if opts == nil {
		opts = &NativeGraphOptions{}
	}
	return &NativeGraph{def: def, opts: *opts}
}

// Invoke runs the graph from the root with input.
func (g *NativeGraph) Invoke(ctx context.Context, input string, opts ...aiserver.CallOption) (aiserver.GraphResponse, error) {
	co := aiserver.NewCallOptions(opts...)
	variables := co.Variables
	history := co.History
	def := g.def
	switch {
	case def == nil:
		return aiserver.GraphResponse{}, ErrNilGraph
	case !def.Enabled:
		return aiserver.GraphResponse{}, fmt.Errorf("%w: %q", aiserver.ErrGraphDisabled, def.Key)
	case def.Root == nil:
		return aiserver.GraphResponse{}, fmt.Errorf("%w: %q", ErrNoRoot, def.Key)
	}
	// Copy handler opts so Vertex project/location resolution does not race
	// concurrent Invokes of the same NativeGraph.
	handlerOpts := g.opts.Handler
	if err := validateOptions(&handlerOpts); err != nil {
		return aiserver.GraphResponse{}, err
	}
	run := *g
	run.opts.Handler = handlerOpts

	userCtx := g.opts.Context
	runID := uuid.NewString()
	graphTD := handlerkit.GraphTrackData(def)
	graphTD.RunID = runID

	ctx = sdkapi.StartInvocation(ctx, handlerOpts.CaptureContent)
	spanCtx, span := otel.Tracer(PackageName).Start(ctx, kitbase.GraphSpanName)
	defer span.End()
	span.SetAttributes(attribute.String("launchdarkly.graph.key", def.Key))
	// The graph flag is not an AI Config, so its span has no variation, as in the
	// other SDKs: no variation key and no feature_flag.result.* attributes.
	spanTD := graphTD
	spanTD.VariationKey = ""
	handlerkit.SetLDSpanAttributesFor(span, spanTD, userCtx)
	start := time.Now()
	tracking := userCtx.IsDefined()

	output, usage, path, err := run.runGraph(spanCtx, variables, history, input, runID, tracking, userCtx, graphTD)
	g.trackDuration(tracking, userCtx, graphTD, start)
	if err != nil {
		span.SetAttributes(handlerkit.FailureAttributes(spanCtx, err)...)
		span.RecordError(err)
		span.SetStatus(codes.Error, err.Error())
		if tracking {
			handlerkit.TrackGraphEvent("$ld:ai:graph:invocation_failure", userCtx, graphTD, nil, 1)
		}
		return aiserver.GraphResponse{}, err
	}
	tokenUsage := aiserver.TokenUsage{Input: float64(usage.input), Output: float64(usage.output)}
	tokenUsage.Total = tokenUsage.Input + tokenUsage.Output
	span.SetAttributes(attribute.String("launchdarkly.graph.path", strings.Join(path, "->")))
	kitbase.SetUsageSpanAttributes(span, kitbase.SpanUsage{Input: tokenUsage.Input, Output: tokenUsage.Output})
	if tokenUsage.Total > 0 && tracking {
		handlerkit.TrackGraphEvent("$ld:ai:graph:total_tokens", userCtx, graphTD, nil, tokenUsage.Total)
	}
	if tracking {
		handlerkit.TrackGraphEvent("$ld:ai:graph:invocation_success", userCtx, graphTD, nil, 1)
	}
	span.SetStatus(codes.Ok, "")
	return aiserver.GraphResponse{Response: output, Usage: tokenUsage}, nil
}

func (g *NativeGraph) trackDuration(tracking bool, userCtx ldcontext.Context, graphTD aiserver.TrackData, start time.Time) {
	if tracking {
		handlerkit.TrackGraphEvent("$ld:ai:graph:duration:total", userCtx, graphTD, nil, float64(time.Since(start).Milliseconds()))
	}
}

func (g *NativeGraph) runGraph(ctx context.Context, variables map[string]any, history []aiserver.Message, input, runID string, tracking bool, userCtx ldcontext.Context, graphTD aiserver.TrackData) (string, usageAccum, []string, error) {
	def := g.def
	var path []string
	var totalUsage usageAccum
	current := def.Root
	currentInput := input
	originalInput := input
	var lastOutput string
	visited := map[string]bool{}
	seed := history // root visit only

	for current != nil {
		// Cycle guard: error if we revisit a node.
		if visited[current.Key] {
			return "", totalUsage, path, fmt.Errorf("%w: node %q already visited in path %v", ErrGraphCycle, current.Key, path)
		}
		visited[current.Key] = true

		if tracking {
			handlerkit.TrackGraphEvent("$ld:ai:graph:node", userCtx, graphTD, map[string]any{"nodeKey": current.Key, "index": len(path)}, 1)
		}
		path = append(path, current.Key)

		handlers := g.opts.ToolHandlers
		nodeTD := handlerkit.NodeTrackData(current, def.Key, runID)
		if tracking {
			handlers = handlerkit.WrapToolHandlers(handlers, userCtx, nodeTD)
		}

		nodeStart := time.Now()
		nodeCtx, spent := handlerkit.WithCallScope(ctx)

		ho := &handoff{}
		nodeOutput, nodeUsage, err := g.runNode(nodeCtx, current, currentInput, variables, seed, handlers, ho)
		handoffTarget := ho.get()
		seed = nil
		totalUsage.add(usageCounts{input: nodeUsage.input, output: nodeUsage.output, total: nodeUsage.total})

		// Per-node duration.
		if tracking {
			aiserver.Track("$ld:ai:duration:total", userCtx, nodeTD, float64(time.Since(nodeStart).Milliseconds()))
		}

		if err != nil {
			if tracking {
				aiserver.Track("$ld:ai:generation:error", userCtx, nodeTD, 1)
				handlerkit.TrackTokens(userCtx, nodeTD, spent())
			}
			return "", totalUsage, path, err
		}
		if tracking {
			aiserver.Track("$ld:ai:generation:success", userCtx, nodeTD, 1)
			// Per-node token events.
			for event, v := range map[string]float64{
				"$ld:ai:tokens:total":  float64(nodeUsage.total),
				"$ld:ai:tokens:input":  float64(nodeUsage.input),
				"$ld:ai:tokens:output": float64(nodeUsage.output),
			} {
				if v > 0 {
					aiserver.Track(event, userCtx, nodeTD, v)
				}
			}
		}

		lastOutput = nodeOutput
		if handoffTarget != "" {
			targetNode := def.GetNode(handoffTarget)
			// Nil-check handoff target: error instead of panic.
			if targetNode == nil {
				if tracking {
					handlerkit.TrackGraphEvent("$ld:ai:graph:handoff_failure", userCtx, graphTD, map[string]any{"sourceKey": current.Key, "targetKey": handoffTarget}, 1)
				}
				return "", totalUsage, path, fmt.Errorf("googleadkagents: graph %q: handoff target %q not found", def.Key, handoffTarget)
			}
			// Handoff success tracked after target is confirmed valid.
			if tracking {
				handlerkit.TrackGraphEvent("$ld:ai:graph:handoff_success", userCtx, graphTD, map[string]any{"sourceKey": current.Key, "targetKey": handoffTarget}, 1)
			}
			// Same threading as aiserver.Graph: keep the original request for the next node.
			currentInput = "[Original request]\n" + originalInput + "\n\n[Previous agent response]\n" + nodeOutput
			current = targetNode
		} else {
			current = nil
		}
	}
	if len(path) == 0 {
		return "", totalUsage, path, nil
	}
	return lastOutput, totalUsage, path, nil
}

func (g *NativeGraph) runNode(ctx context.Context, node *aiserver.GraphNode, input string, variables map[string]any, history []aiserver.Message, handlers map[string]aiserver.ToolHandler, ho *handoff) (string, usageAccum, error) {
	cfg := node.Config
	p := handlerkit.ComposePrompt(aiserver.HandlerRequest{Config: cfg, Variables: variables, History: history, UserInput: input}, aiserver.ModeAgent)

	m, err := (&handler{opts: g.opts.Handler}).resolveModel(ctx, cfg)
	if err != nil {
		return "", usageAccum{}, err
	}

	// Per-node telemetry: open a handler run span.
	span := handlerkit.StartHandlerRun(ctx, kitbase.HandlerSpanOptions{
		Tracer:       PackageName,
		System:       GenAISystem,
		ProviderName: servingProvider(cfg.Provider.Name),
		Operation:    SpanName,
		RequestModel: cfg.Model.Name,
		NoRoot:       true,
	}, aiserver.HandlerRequest{}, p)
	defer span.EndOnPanic()

	tp := newTelemetryPlugin(cfg, span, handlers)
	tp.instruction = p.System

	edges := g.def.EdgesFrom(node.Key)
	nodeTools := buildTools(cfg, handlers)
	for _, e := range edges {
		targetKey := e.TargetKey
		desc, _ := e.Handoff["description"].(string)
		if desc == "" {
			targetNode := g.def.GetNode(targetKey)
			if targetNode != nil {
				desc = "Transfer control to " + targetKey
			}
		}
		tt := makeTransferTool(targetKey, ho, desc)
		if tt != nil {
			nodeTools = append(nodeTools, tt)
		}
	}

	instruction := p.System
	hasTransferEdges := len(edges) > 0
	if hasTransferEdges {
		instruction += routingSuffix
	} else {
		// Prompt-level outputFormat hint only on terminal nodes (no transfer
		// edges). On transfer nodes the JSON-only prompt prevents handoff
		// tool calls.
		instruction = kitbase.WithOutputFormat(instruction, cfg.OutputFormat)
	}

	agentName := sanitizeName(node.Key)
	agentCfg := llmagent.Config{
		Name:        agentName,
		Model:       m,
		Instruction: instruction,
		Tools:       nodeTools,
	}
	if gcc := buildGenerateContentConfig(cfg.Model.Parameters); gcc != nil {
		agentCfg.GenerateContentConfig = gcc
	}
	// OutputSchema only on terminal nodes (no transfer edges); on transfer
	// nodes it forces JSON-only finish and blocks handoff tool calls.
	if !hasTransferEdges {
		if os := buildOutputSchema(cfg.OutputFormat); os != nil {
			agentCfg.OutputSchema = os
		}
	}

	a, err := llmagent.New(agentCfg)
	if err != nil {
		span.Fail(err)
		return "", usageAccum{}, fmt.Errorf("googleadkagents: graph node %q: %w", node.Key, err)
	}

	adkPlugin, err := plugin.New(plugin.Config{
		Name:                "launchdarkly",
		BeforeModelCallback: tp.beforeModel,
		AfterModelCallback: func(c agent.Context, resp *model.LLMResponse, respErr error) (*model.LLMResponse, error) {
			ho.observe(resp)
			return tp.afterModel(c, resp, respErr)
		},
		OnModelErrorCallback: tp.onModelError,
		BeforeToolCallback:   tp.beforeTool,
		AfterToolCallback:    tp.afterTool,
		OnToolErrorCallback:  tp.onToolError,
	})
	if err != nil {
		span.Fail(err)
		return "", usageAccum{}, err
	}

	// Seed history turns on the session so the model sees the full
	// conversation, not a flattened string.
	userMsg, seedContents := splitSeedAndUser(p.Turns)
	sessService := session.InMemoryService()
	sessionID, err := seedSession(ctx, sessService, seedContents, agentName)
	if err != nil {
		span.Fail(err)
		return "", usageAccum{}, fmt.Errorf("googleadkagents: session seed: %w", err)
	}

	var r Runner
	if g.opts.Handler.RunnerFactory != nil {
		r, err = g.opts.Handler.RunnerFactory(ctx, a, adkPlugin, sessService)
	} else {
		r, err = runner.New(runner.Config{
			AppName:        appName,
			Agent:          a,
			SessionService: sessService,
			PluginConfig:   runner.PluginConfig{Plugins: []*plugin.Plugin{adkPlugin}},
		})
	}
	if err != nil {
		span.Fail(err)
		return "", usageAccum{}, err
	}

	var output string
	var usage usageAccum
	for ev, runErr := range r.Run(kitbase.SuppressScope(ctx, kitbase.AdkScope), "user", sessionID, userMsg, agent.RunConfig{}) {
		if runErr != nil {
			span.Fail(runErr)
			return "", usage, runErr
		}
		if ev == nil {
			continue
		}
		// Only accumulate usage from non-partial events, before the ErrorCode
		// check so a failing event's own tokens are counted.
		if !ev.LLMResponse.Partial {
			um := eventUsage(ev)
			usage.add(usageCounts{input: um.input, output: um.output, total: um.total})
		}
		// ErrorCode events are failures.
		if ev.LLMResponse.ErrorCode != "" {
			runErr = modelResponseError(&ev.LLMResponse, ctxAborted(ctx))
			if !ev.LLMResponse.Partial {
				// The failed chat span carries no usage, so hand the error
				// event's tokens to the run for the node span and tracking.
				u, _ := spanUsageFromResponse(&ev.LLMResponse)
				span.AddUsage(kitbase.Partial(u))
			}
			span.Fail(runErr)
			return "", usage, runErr
		}
		if !ev.LLMResponse.Partial && isFinal(ev) {
			text := eventText(ev)
			if text != "" {
				output = text
			}
		}
		// Transfer ends the source turn: stop consuming further model output.
		if ho.get() != "" {
			break
		}
	}
	span.Finish(cfg.Model.Name, output)
	return output, usage, nil
}

// handoff records the transfer a node's turn asked for. ADK runs the tool calls
// of one model turn on separate goroutines, so every access goes through mu.
// The first transfer wins: the earliest model turn, and within a turn the call
// that comes first in the model's response, whichever goroutine finishes first.
type handoff struct {
	mu     sync.Mutex
	turn   int            // model turns seen so far
	pos    map[string]int // position of each function call in the current turn's response, by tool name
	target string
	at     [2]int // turn and position of the call that set target
}

// observe records where each function call sits in a finished model response.
// It runs before ADK starts that response's tool calls.
func (h *handoff) observe(resp *model.LLMResponse) {
	if resp == nil || resp.Partial || resp.Content == nil {
		return
	}
	h.mu.Lock()
	defer h.mu.Unlock()
	h.turn++
	h.pos = map[string]int{}
	for i, part := range resp.Content.Parts {
		if part != nil && part.FunctionCall != nil {
			if _, dup := h.pos[part.FunctionCall.Name]; !dup {
				h.pos[part.FunctionCall.Name] = i
			}
		}
	}
}

func (h *handoff) set(target, tool string) {
	h.mu.Lock()
	defer h.mu.Unlock()
	at := [2]int{h.turn, h.pos[tool]}
	if h.target == "" || at[0] < h.at[0] || (at[0] == h.at[0] && at[1] < h.at[1]) {
		h.target, h.at = target, at
	}
}

func (h *handoff) get() string {
	h.mu.Lock()
	defer h.mu.Unlock()
	return h.target
}

// beforeHandoff is a test seam that runs before a transfer call records its
// target, so a test can make one concurrent call finish before another.
var beforeHandoff func(target string)

// makeTransferTool creates a transfer_to_<target> function tool for graph edges.
func makeTransferTool(targetKey string, ho *handoff, description string) tool.Tool {
	wrapper := func(ctx agent.Context, args map[string]any) (map[string]any, error) {
		if beforeHandoff != nil {
			beforeHandoff(targetKey)
		}
		ho.set(targetKey, "transfer_to_"+sanitizeName(targetKey))
		return map[string]any{
			"transferred": targetKey,
			"message":     "Handoff to " + targetKey + " recorded. " + targetKey + " takes over when your turn ends. Finish your own part, then end your turn. Do not answer for " + targetKey + ".",
		}, nil
	}
	t, err := functiontool.New(functiontool.Config{
		Name:        "transfer_to_" + sanitizeName(targetKey),
		Description: description,
	}, wrapper)
	if err != nil {
		return nil
	}
	return t
}

// sanitizeName cleans a node key into a valid ADK agent name.
func sanitizeName(key string) string {
	var b strings.Builder
	for _, ch := range key {
		if (ch >= 'a' && ch <= 'z') || (ch >= 'A' && ch <= 'Z') || (ch >= '0' && ch <= '9') || ch == '_' {
			b.WriteRune(ch)
		} else {
			b.WriteRune('_')
		}
	}
	if b.Len() == 0 {
		return "agent"
	}
	return b.String()
}

// liveModel is a test-injectable model that always returns a canned response.
type liveModel struct {
	name string
}

func (m *liveModel) Name() string                     { return m.name }
func (m *liveModel) Capabilities() model.Capabilities { return model.Capabilities{} }
func (m *liveModel) GenerateContent(ctx context.Context, req *model.LLMRequest, stream bool) func(func(*model.LLMResponse, error) bool) {
	return func(yield func(*model.LLMResponse, error) bool) {
		yield(&model.LLMResponse{
			Content: &genai.Content{
				Role:  "model",
				Parts: []*genai.Part{{Text: "mock response"}},
			},
		}, nil)
	}
}
