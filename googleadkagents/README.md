# googleadkagents

LaunchDarkly AI SDK agent handler for Google ADK, built on the
[`google.golang.org/adk/v2`](https://pkg.go.dev/google.golang.org/adk/v2) Go SDK. The handler
builds one ADK `LlmAgent` and one ADK runner per call, and registers a plugin on that runner to
report model turns and tool calls to LaunchDarkly. ADK's runner runs your tools and drives the
agent loop; the handler adds no second tool loop.

## Install

> **Not released yet.** This module has no published version. It comes in a follow-up release
> after the root module release, so `go get` does not work yet (see Release order below).

```sh
go get github.com/launchdarkly/go-ai-sdk/googleadkagents
```

`googleadkagents` is a **nested Go module**: it has its own `go.mod` and its own version tags
(`googleadkagents/vX.Y.Z`), separate from the root module `github.com/launchdarkly/go-ai-sdk`.
The root module does not import this package, so applications that use other handlers do not pull in ADK.

**Release order.** This package ships after the root module release that contains the root-module
code it relies on. Until that release is out, `go get` cannot resolve the package: its `go.mod`
pins the root module with a placeholder version and a `replace` directive that points at the
parent directory, and Go ignores `replace` directives in dependencies. Until then, use it from a
local checkout or a `go.work` workspace.

Requirements:

- Go 1.26.12 or later (the module's `go` directive).
- `google.golang.org/adk/v2` v2.10.0 and `google.golang.org/genai` v1.79.1, installed with the module.
- The LaunchDarkly core package, `github.com/launchdarkly/go-ai-sdk/aiserver`, at the release this package was tagged with (see Release order above).

## providesFor

`{Provider: "*", Mode: "agent"}`. The handler matches an agent-mode variation of any provider
when no more specific handler is registered.

## Examples

Single handler with `Config`:

```go
package main

import (
	"context"
	"fmt"
	"log"

	"github.com/launchdarkly/go-sdk-common/v3/ldcontext"

	"github.com/launchdarkly/go-ai-sdk/aiserver"
	"github.com/launchdarkly/go-ai-sdk/googleadkagents"
)

func main() {
	ctx := context.Background()
	if _, err := aiserver.InitClient(ctx, aiserver.InitOptions{}); err != nil { // reads LD_SDK_KEY
		log.Fatal(err)
	}
	defer aiserver.Shutdown(ctx)

	h, err := googleadkagents.NewHandler(googleadkagents.Options{}) // reads GOOGLE_API_KEY or GEMINI_API_KEY
	if err != nil {
		log.Fatal(err)
	}
	tools := map[string]aiserver.ToolHandler{
		"get_weather": aiserver.ToolFunc(func(ctx context.Context, args map[string]any) (any, error) {
			return map[string]any{"city": args["city"], "forecast": "sunny"}, nil
		}),
	}
	res, err := aiserver.Config(aiserver.ConfigArgs{
		Key:          "my-agent-config",
		Handlers:     []*aiserver.ProviderHandler{h},
		ToolHandlers: tools,
	}).Invoke(ctx, "What is the weather in Paris?", ldcontext.New("user-123"))
	if err != nil {
		log.Fatal(err)
	}
	fmt.Println(res.Response)
}
```

The three examples below are fragments. Each assumes `ctx` and `tools` from the example above and imports `fmt`
and `log`; each declares its own `err`, so use them in separate functions rather than pasting them together.

Convenience wrapper:

```go
res, err := googleadkagents.GoogleAdkAgents(ctx, "my-agent-config", "Hello", ldcontext.New("user-123"),
	&googleadkagents.InvokeOptions{ToolHandlers: tools})
if err != nil {
	log.Fatal(err)
}
fmt.Println(res.Response)
```

Graph convenience wrapper (`aiserver.Graph` with this handler pre-bound):

```go
g, err := googleadkagents.GoogleAdkGraph("support-graph", aiserver.GraphOptions{ToolHandlers: tools}, googleadkagents.Options{})
if err != nil {
	log.Fatal(err)
}
out, err := g.Invoke(ctx, "I was double charged", ldcontext.New("user-123"))
if err != nil {
	log.Fatal(err)
}
fmt.Println(out.Response)
```

Native graph adapter (see [Graph support](#graph-support)):

```go
def, err := aiserver.ResolveGraph(ctx, "support-graph", ldcontext.New("user-123"), aiserver.GraphOptions{})
if err != nil {
	log.Fatal(err)
}
out, err := googleadkagents.ToAdkAgents(def, &googleadkagents.NativeGraphOptions{
	ToolHandlers: tools,
	Context:      ldcontext.New("user-123"),
}).Invoke(ctx, "I was double charged")
if err != nil {
	log.Fatal(err)
}
fmt.Println(out.Response)
```

## Model resolution

The handler picks the ADK model from the variation's `provider.name` and `model.name`.

| Provider | Model source |
|---|---|
| empty, `google`, `gemini`, `vertex`, `google-genai`, `gcp.gemini` (case-insensitive) | `gemini.NewModel` with the variation's model name. Gemini Developer API, or Vertex AI when `Options.UseVertexAI` is set. The provider name alone does not select Vertex. |
| any other, or a model name that contains `/` (for example `openai/gpt-4o`) | Requires an injected `Options.Model` (any ADK `model.LLM`). ADK for Go has no LiteLLM adapter. Without one the run fails with `ErrNonGeminiNoModel`. |

When `Options.Model` is set it is used for every call and `APIKey` and `UseVertexAI` are not used to build a model (they are still validated by `NewHandler`).

## Authentication

| Setting | Required | Description |
|---|---|---|
| `Options.APIKey`, or `GOOGLE_API_KEY` / `GEMINI_API_KEY` | Gemini Developer API, unless `Options.Model` is set | The key is passed to the Google Gen AI client when `APIKey` is set. When it is empty, the Gen AI client reads the two environment variables. |
| `Options.UseVertexAI` with `Options.Project` and `Options.Location`, or `GOOGLE_CLOUD_PROJECT` / `GOOGLE_CLOUD_LOCATION` | Vertex AI only | Project and location come from the options first, then the environment. Credentials come from the Gen AI client's usual Google Cloud sources. |
| `LD_SDK_KEY` | Yes, unless `InitOptions.SDKKey` or `aiserver.InitWithClient` is used | LaunchDarkly server SDK key, read by `aiserver`. |

**Vertex AI is an explicit opt-in.** The handler uses the Gemini Developer API unless
`Options.UseVertexAI` is set. The Google Gen AI environment variables `GOOGLE_GENAI_USE_VERTEXAI` and
`GOOGLE_GENAI_USE_ENTERPRISE` do not change this: the handler always passes the backend explicitly, so
setting either variable does not move a default handler to Vertex.

Vertex mode never sends an API key. `NewHandler` fails before any run if `UseVertexAI` is set together
with `APIKey` (`ErrVertexAPIKey`), or without a project and location (`ErrVertexMissingProject`).
A failed call is not retried on the other backend.

## Options

```go
type Options struct {
	APIKey         string                  // Gemini API key; unused when Model is set; an error with UseVertexAI (ErrVertexAPIKey)
	UseVertexAI    bool                    // Vertex AI instead of the Developer API
	Project        string                  // Vertex project; else GOOGLE_CLOUD_PROJECT
	Location       string                  // Vertex region; else GOOGLE_CLOUD_LOCATION
	Model          model.LLM               // injected ADK model; required for non-Gemini providers
	CaptureContent aiserver.ContentCapture // CaptureDefault follows aiserver.Configure, else on
	RunnerFactory  RunnerFactory           // replaces the ADK runner (a test seam); see the Runner interface
}
```

## Tools

ADK's runner executes your tools. The handler turns each variation tool that has a handler in
`ToolHandlers` into an ADK function tool with the variation's name, description and parameter
schema, and the model calls it inside the ADK run. A variation tool with no handler is not offered
to the model.

- A `ToolFunc` that returns a `map[string]any` is sent back as is. A string is sent as
  `{"result": "..."}`, and any other value is formatted with `%v` into `{"result": "..."}`.
- Provider built-ins: register a `*aiserver.NativeTool` under the config tool's key. `ToolName` is one of
  `google_search`, `google_maps`, `url_context` or `enterprise_web_search`. These four are the only built-ins
  the handler wires; ADK's function-style built-ins such as `exit_loop` and `load_memory` are skipped like any
  unknown name, with one log line per tool key per process (in graph runs too). The handler forwards the four to
  ADK, which hands them to the model: they run inside the model, so in a normal run no tool callback fires for
  them and no `$ld:ai:tool_call` event or `execute_tool` span is produced. (Your own function tools still get
  both. A tool that goes through ADK's function-call path under a registered `NativeTool`'s name or key does
  send `$ld:ai:tool_call`. If a model calls one of the four as a function anyway, ADK has no such tool to run
  and answers with a tool-not-found error, but the callback still fires, so `$ld:ai:tool_call` is sent.)

  ```go
  tools := map[string]aiserver.ToolHandler{"search": &aiserver.NativeTool{ToolName: "google_search"}}
  ```

## Telemetry

For each call the handler opens an `invoke_agent` span. An ADK plugin on the runner adds one
`chat <model>` child span per model turn and one `execute_tool <name>` child span per tool call, with
token usage, finish reason, and, unless content capture is off, prompts, completions and tool
arguments and results. Tool spans are keyed by the ADK `FunctionCallID`, so concurrent calls of
the same tool keep separate spans.

- `gen_ai.system` is `google_adk`.
- `gen_ai.provider.name` is `gcp.gemini` for Google, Gemini and Vertex, `aws.bedrock` for Bedrock,
  otherwise the lower-cased provider name.
- **No duplicate spans.** ADK also emits its own spans (instrumentation scope `gcp.vertex.agent`). The SDK's
  tracer provider (set up by `aiserver.InitClient` or `aiserver.InitWithClient`) drops those while a handler run or a graph node is in progress, so a run exports one
  `chat` span per model turn and one `execute_tool` span per tool call, and nothing else from ADK. ADK
  spans from agents your own code runs outside a LaunchDarkly handler are still exported. There is no
  option to keep ADK's spans inside a handler run.
- **Token usage.** Thinking tokens count as output tokens. Tool-use prompt tokens count as input tokens.
  Total is input plus output. This is the same on the run's usage, the `chat` and `invoke_agent` spans, each
  graph node's token events and the graph total.
- Set `CaptureContent: aiserver.CaptureOff` to keep prompts, completions and tool content off spans.
  Model, usage and status are written either way.

## Streaming

`Config(...).Stream` yields text chunks as ADK streams them, then one `done` event. Ending the
loop early abandons the run; its spans end as a cancellation. `outputFormat` is ignored on the
streaming path. Token usage is summed over every complete (non-partial) ADK event.

## Model parameters

Forwarded, in snake_case or camelCase: `temperature`, `top_p`, `top_k`, `presence_penalty`,
`frequency_penalty`, `seed` and `stop_sequences` (also `stop`). Max tokens uses the first of
`max_output_tokens`, `max_completion_tokens` and `max_tokens` that is set. Other keys are ignored.

## outputFormat

On the blocking path, `config.OutputFormat` becomes the agent's native ADK `OutputSchema`
(the root keeps the type you wrote, or is an object when you set none; for an object root every property is
required) and a structured-output instruction is appended to the
system prompt. The streaming path ignores it.

In a graph, `OutputSchema` and the prompt-level hint are applied only to **terminal nodes**
(nodes with no outgoing edges). Transfer nodes skip both so the model is free to call a
`transfer_to_*` tool instead of being forced into JSON-only output.

## History seeding

User and assistant config messages and runtime history are added to the ADK session as individual
events before the user message, so the model sees the full multi-turn conversation. System messages go
into the agent's instruction instead (and are replaced by the variation's `instructions` when it sets them).

## Graph support

`GoogleAdkGraph` wraps the core model-driven graph runner with this handler as the only handler.

`ToAdkAgents` runs a resolved `*aiserver.GraphDefinition` natively. Each node becomes an ADK
`LlmAgent` with `transfer_to_<target>` tools for its outgoing edges. The root runs first; when a
node calls a transfer tool, the next node runs with the original request and the previous
agent's answer. When a node's model response asks for several transfers, the first transfer call of a node's run
decides the next node: within one response, the transfer call earliest in the response wins, regardless of
which tool call finishes first. Later transfers, even in a later model turn of the same node, are ignored. Each node runs in its own ADK runner and in-memory session. A node that revisits
an earlier node fails with `ErrGraphCycle`, a graph with no root with `ErrNoRoot`, and a nil
definition with `ErrNilGraph`.

## Errors

- A model error event from ADK fails the run (`googleadkagents: model error: <code>: <message>`)
  and the `chat` span ends ERROR. A model response is a cancellation, not a failure, when its code is exactly
  `CANCELLED` or `canceled`, its message contains "abort" in any case, or the run was already aborted: the run
  and the `chat` span then end as cancelled (`error.type` `cancelled`) and the returned error wraps
  `context.Canceled`. If a failed run had already used tokens, `Invoke` returns that usage with the error.
- `ErrNonGeminiNoModel`, `ErrVertexAPIKey`, `ErrVertexMissingProject`, `ErrNoRoot`, `ErrNilGraph` and
  `ErrGraphCycle` are exported sentinels; match them with `errors.Is`.

## API

```go
const PackageVersion = "0.0.0" // set by the release process
const PackageName = "github.com/launchdarkly/go-ai-sdk/googleadkagents"
const SpanName = "invoke_agent"
const GenAISystem = "google_adk"
var ProvidesFor aiserver.ProvidesFor
var ErrNonGeminiNoModel, ErrVertexAPIKey, ErrVertexMissingProject, ErrNoRoot, ErrNilGraph, ErrGraphCycle error

func NewHandler(opts Options) (*aiserver.ProviderHandler, error)

type InvokeOptions struct {
	ToolHandlers map[string]aiserver.ToolHandler
	Registry     *aiserver.Registry
	SkipJudges   bool
	Variables    map[string]any
	Handler      Options
}
func GoogleAdkAgents(ctx context.Context, configKey, userInput string, userCtx ldcontext.Context, opts *InvokeOptions) (aiserver.ProviderResponse, error)

func GoogleAdkGraph(key string, options aiserver.GraphOptions, handlerOpts Options) (*aiserver.AgentGraph, error)

type NativeGraphOptions struct {
	ToolHandlers map[string]aiserver.ToolHandler
	Context      ldcontext.Context // omit to track no events
	Handler      Options
}
func ToAdkAgents(def *aiserver.GraphDefinition, opts *NativeGraphOptions) *NativeGraph
func (g *NativeGraph) Invoke(ctx context.Context, input string, opts ...aiserver.CallOption) (aiserver.GraphResponse, error)
```
