package googleadkagents

import (
	"strconv"
	"strings"
	"sync"

	"go.opentelemetry.io/otel/trace"
	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/model"
	"google.golang.org/adk/v2/tool"
	"google.golang.org/genai"

	"github.com/launchdarkly/go-ai-sdk/aiserver"
	"github.com/launchdarkly/go-ai-sdk/internal/handlerkit"
	"github.com/launchdarkly/go-ai-sdk/internal/kitbase"
)

// telemetryPlugin hooks into the ADK runner lifecycle to emit OTel spans
// for model calls and tool calls, mirroring the Python handler's
// LaunchDarklyTelemetryPlugin.
type telemetryPlugin struct {
	cfg         aiserver.AiConfig
	span        kitbase.Run
	handlers    map[string]aiserver.ToolHandler
	instruction string

	mu       sync.Mutex
	chat     trace.Span
	tools    map[string][]trace.Span // tool name → open spans (FIFO for parallel same-name calls)
	toolArgs map[string][]map[string]any
	toolSeq  int
}

func newTelemetryPlugin(cfg aiserver.AiConfig, span kitbase.Run, handlers map[string]aiserver.ToolHandler) *telemetryPlugin {
	return &telemetryPlugin{
		cfg:      cfg,
		span:     span,
		handlers: handlers,
		tools:    map[string][]trace.Span{},
		toolArgs: map[string][]map[string]any{},
	}
}

func (tp *telemetryPlugin) beforeModel(_ agent.Context, _ *model.LLMRequest) (*model.LLMResponse, error) {
	if tp.span == nil {
		return nil, nil
	}
	tp.mu.Lock()
	defer tp.mu.Unlock()
	if tp.chat != nil {
		// Overlapping model calls: end the previous chat span without usage.
		tp.span.EndChat(tp.chat, tp.cfg.Model.Name, kitbase.SpanUsage{}, "")
	}
	tp.chat = tp.span.StartChat(tp.cfg.Model.Name)
	return nil, nil
}

func (tp *telemetryPlugin) afterModel(_ agent.Context, resp *model.LLMResponse, respErr error) (*model.LLMResponse, error) {
	if tp.span == nil {
		return resp, nil
	}
	tp.mu.Lock()
	defer tp.mu.Unlock()
	if tp.chat == nil {
		return resp, nil
	}
	chat := tp.chat
	tp.chat = nil
	if respErr != nil {
		tp.span.EndTool(chat, respErr) // end() ERROR path
		return resp, nil
	}
	if resp != nil && resp.Partial {
		// SSE: after_model fires per chunk; keep the span open until the
		// first non-partial response (§2.x.3).
		tp.chat = chat
		return resp, nil
	}
	u, reason := spanUsageFromResponse(resp)
	tp.span.EndChat(chat, tp.cfg.Model.Name, u, reason)
	return resp, nil
}

func (tp *telemetryPlugin) onModelError(_ agent.Context, _ *model.LLMRequest, err error) (*model.LLMResponse, error) {
	if tp.span == nil {
		return nil, err
	}
	tp.mu.Lock()
	defer tp.mu.Unlock()
	if tp.chat != nil {
		tp.span.EndTool(tp.chat, err)
		tp.chat = nil
	}
	return nil, err
}

func (tp *telemetryPlugin) beforeTool(_ agent.Context, t tool.Tool, args map[string]any) (map[string]any, error) {
	name := t.Name()
	for key, fn := range tp.handlers {
		if nt, ok := fn.(*aiserver.NativeTool); ok {
			if nt.ToolName == name || key == name {
				handlerkit.TrackNativeTool(nt)
				break
			}
		}
	}
	if tp.span == nil {
		return nil, nil
	}
	tp.mu.Lock()
	defer tp.mu.Unlock()
	tp.toolSeq++
	id := name + "#" + strconv.Itoa(tp.toolSeq)
	s := tp.span.StartTool(name, id)
	tp.tools[name] = append(tp.tools[name], s)
	tp.toolArgs[name] = append(tp.toolArgs[name], args)
	tp.span.ToolArguments(s, args)
	return nil, nil
}

func (tp *telemetryPlugin) takeToolSpan(name string) trace.Span {
	queue := tp.tools[name]
	if len(queue) == 0 {
		return nil
	}
	s := queue[0]
	tp.tools[name] = queue[1:]
	if args := tp.toolArgs[name]; len(args) > 0 {
		tp.toolArgs[name] = args[1:]
	}
	return s
}

func (tp *telemetryPlugin) afterTool(_ agent.Context, t tool.Tool, args, result map[string]any, err error) (map[string]any, error) {
	if tp.span == nil {
		return result, nil
	}
	tp.mu.Lock()
	defer tp.mu.Unlock()
	s := tp.takeToolSpan(t.Name())
	if s == nil {
		return result, nil
	}
	if err == nil {
		tp.span.ToolResult(s, result)
	}
	tp.span.EndTool(s, err)
	return result, nil
}

func (tp *telemetryPlugin) onToolError(_ agent.Context, t tool.Tool, args map[string]any, err error) (map[string]any, error) {
	if tp.span == nil {
		return nil, err
	}
	tp.mu.Lock()
	defer tp.mu.Unlock()
	s := tp.takeToolSpan(t.Name())
	if s != nil {
		tp.span.EndTool(s, err)
	}
	return nil, err
}

func spanUsageFromResponse(resp *model.LLMResponse) (kitbase.SpanUsage, string) {
	if resp == nil {
		return kitbase.SpanUsage{}, ""
	}
	var u kitbase.SpanUsage
	if m := resp.UsageMetadata; m != nil {
		u.Input = float64(m.PromptTokenCount)
		u.Output = float64(m.CandidatesTokenCount)
	}
	return u, mapFinishReason(resp.FinishReason)
}

func mapFinishReason(r genai.FinishReason) string {
	switch strings.ToUpper(string(r)) {
	case "", "FINISH_REASON_UNSPECIFIED":
		return ""
	case "STOP":
		return "stop"
	case "MAX_TOKENS":
		return "length"
	case "SAFETY", "RECITATION", "BLOCKLIST", "PROHIBITED_CONTENT", "SPII",
		"IMAGE_SAFETY", "IMAGE_PROHIBITED_CONTENT", "IMAGE_RECITATION":
		return "content_filter"
	default:
		return strings.ToLower(string(r))
	}
}
