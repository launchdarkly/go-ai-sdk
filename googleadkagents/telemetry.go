package googleadkagents

import (
	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/model"
	"google.golang.org/adk/v2/tool"

	"github.com/launchdarkly/go-ai-sdk/aiserver"
)

// telemetryPlugin hooks into the ADK runner lifecycle to emit OTel spans
// for model calls and tool calls, mirroring the Python handler's
// LaunchDarklyTelemetryPlugin.
type telemetryPlugin struct {
	cfg         aiserver.AiConfig
	span        *aiserver.HandlerRun
	handlers    map[string]aiserver.ToolHandler
	instruction string
}

func newTelemetryPlugin(cfg aiserver.AiConfig, span *aiserver.HandlerRun, handlers map[string]aiserver.ToolHandler) *telemetryPlugin {
	return &telemetryPlugin{cfg: cfg, span: span, handlers: handlers}
}

func (tp *telemetryPlugin) beforeModel(ctx agent.Context, req *model.LLMRequest) (*model.LLMResponse, error) {
	return nil, nil
}

func (tp *telemetryPlugin) afterModel(ctx agent.Context, resp *model.LLMResponse, respErr error) (*model.LLMResponse, error) {
	return nil, nil
}

func (tp *telemetryPlugin) onModelError(ctx agent.Context, req *model.LLMRequest, err error) (*model.LLMResponse, error) {
	return nil, err
}

func (tp *telemetryPlugin) beforeTool(ctx agent.Context, t tool.Tool, args map[string]any) (map[string]any, error) {
	name := t.Name()
	for key, fn := range tp.handlers {
		if nt, ok := fn.(*aiserver.NativeTool); ok {
			if nt.ToolName == name || key == name {
				nt.Track()
				break
			}
		}
	}
	return nil, nil
}

func (tp *telemetryPlugin) afterTool(ctx agent.Context, t tool.Tool, args, result map[string]any, err error) (map[string]any, error) {
	return nil, nil
}

func (tp *telemetryPlugin) onToolError(ctx agent.Context, t tool.Tool, args map[string]any, err error) (map[string]any, error) {
	return nil, err
}
