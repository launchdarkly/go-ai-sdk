# openaiagents

LaunchDarkly AI SDK agent handler for OpenAI, built on the
[`openai-go`](https://github.com/openai/openai-go) Responses API. Go has no official OpenAI
Agents SDK, so this package runs its own agent loop with the same observable behavior: an agent
has instructions, tools, handoffs and an optional output type; a run executes tools, follows
handoffs, and ends at the first turn with no tool calls.

```sh
go get github.com/launchdarkly/go-ai-sdk/openaiagents
```

## providesFor

`{Provider: "OpenAI", Mode: "agent"}`. The handler runs for AI Config variations whose
`provider.name` is `OpenAI` and whose mode is `agent`.

## Examples

Single handler with `config()`:

```go
package main

import (
	"context"
	"fmt"
	"log"

	"github.com/launchdarkly/go-sdk-common/v3/ldcontext"

	"github.com/launchdarkly/go-ai-sdk/aiserver"
	"github.com/launchdarkly/go-ai-sdk/openaiagents"
)

func main() {
	ctx := context.Background()
	if _, err := aiserver.InitClient(ctx, aiserver.InitOptions{}); err != nil { // reads LD_SDK_KEY
		log.Fatal(err)
	}
	defer aiserver.Shutdown(ctx)

	h, err := openaiagents.NewHandler(openaiagents.Options{}) // reads OPENAI_API_KEY
	if err != nil {
		log.Fatal(err)
	}
	tools := map[string]aiserver.ToolHandler{
		"get_weather": aiserver.ToolFunc(func(ctx context.Context, args map[string]any) (any, error) {
			return map[string]any{"city": args["city"], "forecast": "sunny"}, nil
		}),
	}
	res, err := aiserver.Config(aiserver.ConfigArgs{Key: "my-agent", Handlers: []*aiserver.ProviderHandler{h}, ToolHandlers: tools}).
		Invoke(ctx, "What is the weather in Paris?", ldcontext.New("user-123"))
	if err != nil {
		log.Fatal(err)
	}
	fmt.Println(res.Response)
}
```

Multiple handlers: the variation's provider and mode pick one.

```go
agents, err := openaiagents.NewHandler(openaiagents.Options{})
if err != nil {
	log.Fatal(err)
}
messages, err := openaimessages.NewHandler(openaimessages.Options{}) // github.com/launchdarkly/go-ai-sdk/openaimessages
if err != nil {
	log.Fatal(err)
}
handlers := []*aiserver.ProviderHandler{agents, messages}
res, err := aiserver.Config(aiserver.ConfigArgs{Key: "my-ai-config", Handlers: handlers}).
	Invoke(ctx, "Hello", ldcontext.New("user-123"))
```

Convenience wrapper:

```go
res, err := openaiagents.OpenAIAgents(ctx, "my-agent", "Hello", ldcontext.New("user-123"),
	&openaiagents.InvokeOptions{Variables: map[string]any{"user_input": "Hello"}})
```

Graph convenience wrapper (`aiserver.Graph` with this handler pre-bound):

```go
g, err := openaiagents.OpenAIGraph("support-graph", aiserver.GraphOptions{ToolHandlers: tools}, openaiagents.Options{})
if err != nil {
	log.Fatal(err)
}
out, err := g.Invoke(ctx, "I was double charged", ldcontext.New("user-123"))
fmt.Println(out.Response, out.Usage.Total)
```

Native graph adapter (one multi-agent run with handoffs):

```go
userCtx := ldcontext.New("user-123")
def, err := aiserver.ResolveGraph(ctx, "support-graph", userCtx, aiserver.GraphOptions{})
if err != nil {
	log.Fatal(err)
}
g, err := openaiagents.ToOpenAIAgents(def, &openaiagents.NativeGraphOptions{
	ToolHandlers: tools,
	Context:      userCtx, // omit to track no events
})
if err != nil {
	log.Fatal(err)
}
out, err := g.Invoke(ctx, "I was double charged")
```

Hosted (built-in) tools: register a `NativeTool` under the config tool's key. Its `ToolName` is
the Responses API tool type, and the config tool's `customParameters` are sent with it.

```go
tools := map[string]aiserver.ToolHandler{"search": &aiserver.NativeTool{ToolName: "web_search"}}
```

## Environment variables

| Variable | Required | Description |
| --- | --- | --- |
| `OPENAI_API_KEY` | Yes, unless `Options.Client` or `Options.APIKey` is set | OpenAI API key, read by `openai-go`. |
| `OPENAI_BASE_URL` | Optional | Overrides the API base URL (read by `openai-go`). |
| `OPENAI_ORG_ID`, `OPENAI_PROJECT_ID` | Optional | Organization and project headers (read by `openai-go`). |
| `LD_SDK_KEY` | Yes, unless `InitOptions.SDKKey` or `aiserver.InitWithClient` is used | LaunchDarkly server SDK key, read by `aiserver`. |

## API

```go
const PackageName = "github.com/launchdarkly/go-ai-sdk/openaiagents"
const PackageVersion = "1.2.0" // x-release-please-version
const SpanName = "invoke_agent" // root span, blocking and streaming
var ErrMaxTurns, ErrToolNotOffered, ErrNoRoot, ErrNilGraph error

type Options struct {
	Client         *openai.Client // used for every call when set
	APIKey         string         // used when Client is nil; else OPENAI_API_KEY
	CaptureContent aiserver.ContentCapture // CaptureDefault follows aiserver.Configure, else on
	MaxTurns       int            // 0 means 10; a variation's max_turns wins
}
func NewHandler(opts Options) (*aiserver.ProviderHandler, error)

type InvokeOptions struct {
	ToolHandlers  map[string]aiserver.ToolHandler
	Registry      *aiserver.Registry
	SkipJudges    bool
	SkipShadows   bool
	ShadowTimeout time.Duration
	Variables     map[string]any
	Handler       Options
}
func OpenAIAgents(ctx context.Context, configKey, userInput string, userCtx ldcontext.Context, opts *InvokeOptions) (aiserver.ProviderResponse, error)

func OpenAIGraph(key string, options aiserver.GraphOptions, handler Options) (*aiserver.AgentGraph, error)

type NativeGraphOptions struct {
	ToolHandlers map[string]aiserver.ToolHandler
	Context      ldcontext.Context
	Handler      Options
}
func ToOpenAIAgents(def *aiserver.GraphDefinition, opts *NativeGraphOptions) (*NativeGraph, error)
func (g *NativeGraph) Invoke(ctx context.Context, input string, opts ...aiserver.CallOption) (aiserver.GraphResponse, error)
```

`OpenAIAgents` runs the config's sampled shadow requests in the background, each bounded by `ShadowTimeout` (zero means 30 seconds; a negative value is an error). It passes only its own handler, so a shadow on another provider or mode runs only if `Registry` has a handler for it, and is otherwise skipped with a debug log.

Behavior:

- The system prompt (instructions win over `config.messages` system entries) is sent as the
  Responses API `instructions`. Config turns, history and `userInput` are input items; history
  images become `input_image` parts.
- Config tools are sent as function tools only when `ToolHandlers` holds a `ToolFunc` for them; a
  `NativeTool` becomes a hosted tool. A run stops after `max_turns` model turns (default 10) with
  `ErrMaxTurns`.
- `outputFormat` is sent as `text.format` (`{"type": "json_schema", "name": "output", "strict":
  false, "schema": ...}`; the schema root gets `type: "object"`, and when `properties` is an object,
  `required` lists every property, or is omitted when `properties` is empty), and the parsed
  JSON value is returned. Unparseable output is returned as the raw string. Streaming ignores
  `outputFormat`.
- Forwarded `model.parameters`: `temperature`, `top_p`, `max_output_tokens` (also from
  `max_tokens` / `max_completion_tokens`), `parallel_tool_calls`, `tool_choice` (a string only),
  `reasoning` (`effort` and `summary` only), and `verbosity` (or
  `text.verbosity`, which wins) as `text.verbosity`. `max_turns` caps the run. camelCase spellings
  (`topP`, `maxTokens`) are accepted; the snake_case key wins when both are set.
- Some keys a config may already set are not forwarded, so OpenAI's defaults apply:
  - `store`: OpenAI stores responses when `store` is omitted, so a config's `store: false` no
    longer stops that.
  - `truncation` and `context_management`: truncation defaults to `disabled`, so a long agent run
    that relied on `truncation: "auto"` or compaction can fail with a context-length error.

  To send one of these anyway, pass a `Client` built with `option.WithJSONSet`, for example
  `option.WithJSONSet("store", false)`. It is applied after the handler serializes the request, so
  the handler cannot overwrite it. It applies to every request the client sends, including the
  turns after a tool call or handoff, which chain with `previous_response_id`, so `store: false`
  there breaks tool loops and handoffs.
- Usage is `input_tokens` (uncached), `output_tokens` and, when OpenAI reports cached tokens,
  `cache_read_input_tokens` and `cache_creation_input_tokens` (always 0), summed over every turn.
  `handlerkit.ParseUsage` adds the cache back, so the reported input still equals OpenAI's count.
