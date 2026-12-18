# langchainagents

LangChain agent handler for the LaunchDarkly AI SDK for Go, plus the `LangChainGraph`
wrapper and the `ToLangGraph` native graph adapter. Models, messages and tool calling come
from the SDK's own [`llms`](../llms) package, and graphs run on the SDK's own state-graph
runner. LangChain publishes no official Go SDK, so this package does not depend on a
community port.

```bash
go get github.com/launchdarkly/go-ai-sdk/langchainagents
```

## providesFor

The handler's `ProvidesFor` field is `{Provider: "*", Mode: "agent"}`. The `*` wildcard makes this the fallback for
any variation whose `_ldMeta.mode` is `agent`: the router picks it when no handler names the
variation's `provider.name` exactly. List exact-provider agent handlers (`claudeagents`,
`openaiagents`, `bedrockagents`) first if you want them to win.

To scope the wildcard to some providers, set `Options.Providers`, for example `[]string{"Bedrock"}`. The
handler then serves only variations whose `provider.name` is in the list (compared exactly), so two
scoped handlers of this package, one per provider, can be registered together. An exact-provider
handler still wins, and among wildcards the shortest list that names the provider wins. `NewHandler`,
`LangChainAgents` and `LangChainGraph` return an error wrapping `aiserver.ErrInvalidProviders` for an empty list, a blank name or a name
with surrounding whitespace.

## Examples

Single handler, through the convenience wrapper:

```go
package main

import (
	"context"
	"fmt"

	"github.com/launchdarkly/go-sdk-common/v3/ldcontext"

	"github.com/launchdarkly/go-ai-sdk/aiserver"
	"github.com/launchdarkly/go-ai-sdk/langchainagents"
)

func main() {
	ctx := context.Background()
	defer aiserver.Shutdown(ctx)
	resp, err := langchainagents.LangChainAgents(ctx, "my-agent", "Find my last order",
		ldcontext.New("user-1"), &langchainagents.InvokeOptions{
			Variables: map[string]any{"tone": "brief"},
			ToolHandlers: map[string]aiserver.ToolHandler{
				"lookup_order": aiserver.ToolFunc(func(ctx context.Context, args map[string]any) (any, error) {
					return map[string]any{"id": 42, "status": "shipped"}, nil
				}),
			},
		})
	if err != nil {
		panic(err)
	}
	fmt.Println(resp.Text())
}
```

Single handler with `aiserver.Config` and an injected model:

```go
import "github.com/launchdarkly/go-ai-sdk/llms"

llm, err := llms.NewOpenAI(llms.OpenAIOptions{Model: "gpt-4o"}) // reads OPENAI_API_KEY
if err != nil {
	return err
}
h, err := langchainagents.NewHandler(langchainagents.Options{Model: llm})
if err != nil {
	return err
}
resp, err := aiserver.Config(aiserver.ConfigArgs{Key: "my-agent", Handlers: []*aiserver.ProviderHandler{h}}).
	Invoke(ctx, "Hello", ldcontext.New("user-1"))
```

Multi-handler: exact-provider agents first, LangChain as the `*` fallback:

```go
import "github.com/launchdarkly/go-ai-sdk/claudeagents"

claude, err := claudeagents.NewHandler(claudeagents.Options{}) // Anthropic/agent
if err != nil {
	return err
}
lc, err := langchainagents.NewHandler(langchainagents.Options{}) // */agent: OpenAI, Bedrock, Gemini, ...
if err != nil {
	return err
}
cfg := aiserver.Config(aiserver.ConfigArgs{Key: "my-agent", Handlers: []*aiserver.ProviderHandler{claude, lc}})
for ev, err := range cfg.Stream(ctx, "Hello", ldcontext.New("user-1")) {
	if err != nil {
		return err
	}
	fmt.Print(ev.Text)
}
```

Graph convenience wrapper (every node runs on this handler; the `Options` value supplies
the model):

```go
g, err := langchainagents.LangChainGraph("support-graph",
	aiserver.GraphOptions{ToolHandlers: tools}, langchainagents.Options{Model: llm})
if err != nil {
	return err
}
out, err := g.Invoke(ctx, "I was double charged", ldcontext.New("user-1"))
```

Native LangGraph runner: the resolved graph becomes one state graph on the SDK's own runner.

```go
user := ldcontext.New("user-1")
def, err := aiserver.ResolveGraph(ctx, "support-graph", user, aiserver.GraphOptions{})
if err != nil {
	log.Fatal(err)
}
g, err := langchainagents.ToLangGraph(def, &langchainagents.NativeGraphOptions{
	ToolHandlers: tools,
	Context:      user, // without it, no LaunchDarkly events are tracked
})
if err != nil {
	log.Fatal(err)
}
out, err := g.Invoke(ctx, "I was double charged", aiserver.WithHistory(history))
```

## API

```go
func NewHandler(opts Options) (*aiserver.ProviderHandler, error)
type Options struct {
	Model          llms.Model   // used for every call when set
	ModelFactory   ModelFactory // func(cfg aiserver.AiConfig) (llms.Model, error), per call
	CaptureContent aiserver.ContentCapture // CaptureDefault follows aiserver.Configure, else on
	Providers      []string // scopes the wildcard to these provider names; nil = any provider
}
func LangChainAgents(ctx, configKey, userInput string, userCtx ldcontext.Context, opts *InvokeOptions) (aiserver.ProviderResponse, error)
func LangChainGraph(key string, options aiserver.GraphOptions, handler Options) (*aiserver.AgentGraph, error)
func ToLangGraph(def *aiserver.GraphDefinition, opts *NativeGraphOptions) (*LangGraph, error)
func (g *LangGraph) Invoke(ctx context.Context, input string, opts ...aiserver.CallOption) (aiserver.GraphResponse, error)
```

`LangChainAgents` runs the config's sampled shadow requests in the background, each bounded by `ShadowTimeout` (zero means 30 seconds; a negative value is an error). It passes only its own handler, which serves every provider in agent mode, so a shadow in messages mode runs only if `Registry` has a handler for it, and is otherwise skipped with a debug log.

Errors for `errors.Is`: `ErrRecursionLimit` (more than 25 node executions in one run, LangGraph's
default), `ErrNoToolHandler`, `ErrEmptyResponse`, `ErrNoRoot`, `ErrNilGraph`,
`ErrNodeName` (a node key that, with characters outside `[a-zA-Z0-9_-]` replaced by `_`, is
`END` or another node's name), and `aiserver.ErrGraphDisabled` from `ToLangGraph` on a disabled graph.

A `NativeTool` in `ToolHandlers` is not offered to the model by `ToLangGraph` nodes: the node skips it and logs one `WARN` per tool key per process.

## Model selection

| Source | Model used |
|---|---|
| `Options.Model` / `NativeGraphOptions.ModelFactory` | the model you supply |
| `Options.ModelFactory` | `ModelFactory(config)` per call |
| neither | built from lowercased `provider.name`: `anthropic` → `llms.NewAnthropic` (Messages API), `bedrock` → `llms.NewBedrock` (Converse API; model id prefixed with `model.region`), `gemini` → `llms.NewGemini` (Gemini API `generateContent`), anything else → `llms.NewOpenAI` (Chat Completions, so any OpenAI-compatible endpoint works through `OPENAI_BASE_URL`) |

`config.model.parameters` maps to `llms` call options (`max_tokens`, `temperature`,
`top_p`, `top_k`, `seed`, `frequency_penalty`, `presence_penalty`, `stop`). An explicit `0`
is sent; an unset value is left to the provider's default. `config.model.custom` is never read.

The Gemini route also reads `max_output_tokens` (it wins over `max_tokens`), `thinking_level`
(`minimal`, `low`, `medium`, `high` or `xhigh`, any case, sent upper case; it wins over
`thinking_budget`), `thinking_budget` (a whole number: `-1` dynamic, `0` off) and `media_resolution`
(`MEDIA_RESOLUTION_LOW`, `_MEDIUM` or `_HIGH`). A value outside a key's set is dropped, and a nested
`thinking_config` or `include_thoughts` is never read. The other routes ignore these keys.

## Telemetry

The handler's root span is `invoke_agent` (blocking and streaming), with `chat <model>` and
`execute_tool <name>` children. `gen_ai.system` is `langchain` on every span, and
`gen_ai.provider.name` is the lowercased `provider.name` (`openai` when empty; `aws.bedrock` for `bedrock`; `gcp.gemini` for `gemini`). `ToLangGraph` opens one `launchdarkly.graph` span carrying `launchdarkly.graph.key`. A node
opens no root span of its own: its `chat` and `execute_tool` spans are children of the graph span.

## Environment variables

| Variable | Read by | Required |
|---|---|---|
| `LD_SDK_KEY` | `aiserver` lazy init | Required unless you call `aiserver.InitWithClient` |
| `OPENAI_API_KEY` | built-in OpenAI model | Required for OpenAI / fallback providers without an injected model |
| `GOOGLE_API_KEY` (or `GEMINI_API_KEY`) | built-in Gemini model | Required for `provider.name = Gemini` without an injected model |
| `GOOGLE_GEMINI_BASE_URL` | built-in Gemini model | Optional: Gemini API endpoint |
| `ANTHROPIC_API_KEY` | built-in Anthropic model | Required for `provider.name = Anthropic` without an injected model |
| `OPENAI_BASE_URL` (or `OPENAI_API_BASE`) / `OPENAI_ORGANIZATION` / `OPENAI_MODEL` | built-in OpenAI model | Optional |
| AWS credential chain (`AWS_REGION`, `AWS_PROFILE`, `AWS_BEARER_TOKEN_BEDROCK`, ...) | built-in Bedrock model | Required for `provider.name = Bedrock` without an injected model |

The handler package reads no environment variables itself; the built-in `llms` models and the
core client do.
