# aiserver — LaunchDarkly AI SDK for Go (core client)

Resolves LaunchDarkly AI Config variations, routes each call to a provider
handler by the variation's provider and mode, and records LaunchDarkly metrics,
OpenTelemetry spans and judge evaluations around it.

```bash
go get github.com/launchdarkly/go-ai-sdk/aiserver
```

Pair it with one or more handler packages:
[`claudemessages`](../claudemessages), [`openaimessages`](../openaimessages),
[`bedrockmessages`](../bedrockmessages), [`langchainmessages`](../langchainmessages),
[`claudeagents`](../claudeagents), [`openaiagents`](../openaiagents),
[`bedrockagents`](../bedrockagents).

## Quick start

### Single handler

```go
import (
	"github.com/launchdarkly/go-ai-sdk/aiserver"
	"github.com/launchdarkly/go-ai-sdk/claudemessages"
	"github.com/launchdarkly/go-sdk-common/v3/ldcontext"
)

ctx := context.Background()
if _, err := aiserver.InitClient(ctx, aiserver.InitOptions{}); err != nil { // reads LD_SDK_KEY
	log.Fatal(err)
}
defer aiserver.Shutdown(ctx)

h, err := claudemessages.NewHandler(claudemessages.Options{})
if err != nil {
	log.Fatal(err)
}
resp, err := aiserver.Config(aiserver.ConfigArgs{
	Key:      "my-ai-config",
	Handlers: []*aiserver.ProviderHandler{h},
}).Invoke(ctx, "Summarise feature flags", ldcontext.New("user-123"),
	aiserver.WithVariables(map[string]any{"tone": "brief"}), // optional: fills {{tone}} in the config's messages
	aiserver.WithHistory(previousMessages))                          // optional
if err != nil {
	log.Fatal(err) // errors.Is(err, aiserver.ErrConfigDisabled) etc. — see Errors
}
fmt.Println(resp.Text(), resp.Usage.Total) // Text: string response, or structured output as JSON
```

### Multiple providers

The variation's `provider.name` and `_ldMeta.mode` pick the handler. A `*`
provider (LangChain) is the fallback when no handler names the provider.

```go
oa, err := openaimessages.NewHandler(openaimessages.Options{})
if err != nil {
	log.Fatal(err)
}
cl, err := claudemessages.NewHandler(claudemessages.Options{})
if err != nil {
	log.Fatal(err)
}
cfg := aiserver.Config(aiserver.ConfigArgs{Key: "my-ai-config", Handlers: []*aiserver.ProviderHandler{oa, cl}})
```

### Streaming

```go
for ev, err := range cfg.Stream(ctx, "Hello", userCtx) {
	if err != nil {
		return err
	}
	if ev.Type == aiserver.EventChunk {
		fmt.Print(ev.Text)
	}
}
```

Breaking out of the loop, or panicking in its body, stops the stream, and the
call counts as cancelled: it is tracked as a failure (below), and its spans are
marked `launchdarkly.stream.abandoned` as well. Drain to the `done` event for a
success. A handler that panics is tracked as a generation error (and a graph
run as a failure) before the panic continues to your code.

### Failed and cancelled calls

A call that fails, or that you cancel (its `ctx` is cancelled or its deadline
passes during `Invoke` or `Stream`, or you stop reading a stream), sends
`$ld:ai:generation:error` and `$ld:ai:duration:total` once each, plus the
`$ld:ai:tokens:*` events for the tokens it had already spent: a stream that
reported usage and then failed, or an agent run whose first model turn
succeeded and whose second failed. A failure before any usage sends no token
events. The error still returns to you unchanged. A shadow follows the same
rules on its `$ld:ai-shadow:*` events, and so does every graph node, in
`Graph(...)` and in the native runners (`ToClaudeAgents`, `ToOpenAIAgents`,
`ToLangGraph`); judges do not. A graph run that fails, or that you cancel
(its `ctx` is cancelled or passes its deadline, or you stop reading a
`Graph(...).Stream`), sends `$ld:ai:graph:invocation_failure` once under the
graph's run id, and the `launchdarkly.graph` span ends ERROR with
`error.type` (`cancelled` and `launchdarkly.run.cancelled = true` for a
cancellation; an abandoned stream also keeps
`launchdarkly.stream.abandoned = true`). The node you stopped reports its own
cancelled failure too.

The root span ends ERROR and carries the usage spent so far. A cancelled call
has `error.type` `cancelled` and `launchdarkly.run.cancelled=true`; any other
failure has `error.type` set to the error's type, and
`http.response.status_code` when the error carries one. Anthropic and OpenAI
API errors are named like the TypeScript and Python SDKs name them
(`RateLimitError` for a 429, `BadRequestError` for a 400, and so on), Gemini
API errors `ApiError`, AWS errors by their error code (`ThrottlingException`),
and any other error by its Go type name without package or pointer
(`errorString` for `errors.New`, seen through `fmt.Errorf` wrapping).

A handler you build with `CreateHandler` reports the tokens a failed call spent
by returning `HandlerResult.Usage` with its error, or, from `Stream`, by putting
`Usage` on the item that carries the error.

### Multi-agent graph

```go
g := aiserver.Graph("travel-agent-flow", aiserver.GraphOptions{Handlers: handlers})
out, err := g.Invoke(ctx, "Plan a trip to Lisbon", userCtx)
```

`Graph(...).Stream` yields `node_start`, `chunk`, `node_done`, `handoff` and a
final `done`. A node's own judge scores are on its `node_done` event
(`JudgeResults`, nil when none produced a result). `done.JudgeResults` holds only
the graph-level judge (`GraphJudge`), so to collect every score, read each
`node_done`. Framework-native runners take `aiserver.ResolveGraph(...)`.

### Registry

```go
registry := aiserver.NewRegistry(aiserver.RegistryEntries{
	Handlers: []*aiserver.ProviderHandler{oa, cl},
	Tools:    map[string]aiserver.ToolHandler{"get-weather": aiserver.ToolFunc(getWeather)},
})
aiserver.Config(aiserver.ConfigArgs{Key: "my-ai-config", Registry: registry})
```

Unlike the JavaScript and Python SDKs, Go has no SDK-owned global registry:
packages cannot register into shared state on import, so you build a
`*Registry` and pass it explicitly. If you want one per process, keep it in a
variable in your own package.

Tool keys must match the keys in the variation's `tools` map exactly. A tool
with no registered function is never shown to the model.

## Configuration

Each variable fills the matching `InitOptions` field only when that field is
empty; a blank value counts as unset.

| Variable | Required | Description |
|---|---|---|
| `LD_SDK_KEY` | yes, unless `InitOptions.SDKKey` or `InitWithClient` | LaunchDarkly server-side SDK key; also the `launchdarkly.project_id` resource attribute |
| `LD_BASE_URI` | no | LaunchDarkly polling/base URI (`InitOptions.BaseURI`) for non-production environments |
| `LD_STREAM_URI` | no | LaunchDarkly streaming URI (`InitOptions.StreamURI`) |
| `LD_EVENTS_URI` | no | LaunchDarkly events URI (`InitOptions.EventsURI`) |
| `OTEL_EXPORTER_OTLP_ENDPOINT` | no | OTLP/HTTP trace endpoint (`InitOptions.OTLPEndpoint`; `/v1/traces` is appended); default `https://otel.observability.app.launchdarkly.com` |
| `LD_SERVICE_NAME` | no | `service.name` resource attribute (`InitOptions.ServiceName`); default `go-sdk` |
| `LD_ENVIRONMENT` | no | `deployment.environment` resource attribute (`InitOptions.Environment`); omitted when unset |
| `LD_ENVIRONMENT_ID` | no | LaunchDarkly environment ID, sent as `environmentId` on every `$ld:ai:*` event, as `feature_flag.set.id` on the root span's `feature_flag` event, and as `launchdarkly.environment.id` on the root span itself, shadow roots included for AI Config Monitoring; omitted when unset (the Go server SDK does not expose it) |

`InitOptions` fields: `SDKKey`, `BaseURI`, `StreamURI`, `EventsURI` (non-production
LaunchDarkly endpoints), `OTLPEndpoint`, `ServiceName`, `Environment`, `WaitFor`
(initialization timeout; zero or negative means the 10s default).

Initialization paths:

- **Lazy** — the first `Config(...)` or `Graph(...)` call, `ResolveGraph` or
  `InspectConfig` calls `InitClient` with an empty `InitOptions`, so every
  setting comes from the environment variables above.
- **Explicit** — `InitClient(ctx, opts)` to pass options or fail fast at startup.
- **Bring your own client** — `InitWithClient(ctx, ldClient, opts)` with any value
  that satisfies `aiserver.LDClient` (a `*ldclient.LDClient` does). Like
  `InitClient`, it returns the installed client if there already is one, so
  call `Shutdown` first to switch clients.

## Telemetry

`InitClient` / `InitWithClient` register a global OpenTelemetry tracer provider:
an OTLP/HTTP exporter with gzip compression, a resource carrying
`launchdarkly.project_id` (the SDK key), `service.name` and
`deployment.environment` when set, W3C trace-context and baggage propagators,
and `ConversationIDSpanProcessor` ahead of the batch exporter.

Bind a conversation id with `aiserver.WithConversationID(ctx, id)`; SDK spans
started under that context get `gen_ai.conversation.id`.

> **Content is recorded on spans by default.** Handler spans carry prompt and
> completion text (`gen_ai.prompt.N.*`, `gen_ai.completion.0.*`,
> `gen_ai.content.*` events), tool spans carry `gen_ai.tool.call.arguments` and
> `gen_ai.tool.call.result`, and judge spans carry `gen_ai.evaluation.explanation`.
> One gate controls all of it: the handler's `CaptureContent` (`CaptureOn` /
> `CaptureOff`), else the process default set with
> `aiserver.Configure(aiserver.SDKOptions{CaptureContent: ...})`, else on.
> The same gate covers the AI Config variation itself, which holds the prompt:
> with capture on, the `feature_flag` span event's `feature_flag.result.value`
> is the evaluated variation as JSON; with capture off it is the variation key as
> a JSON string, and it is left off when there is no key. The graph span has no
> handler, so it follows the process default.
> Model, provider, usage, status and tool names are written either way.
> After the first handler call, `Configure` accepts only options with the same
> effect (`CaptureDefault` and `CaptureOn` both mean on) and returns
> `ErrConfigureLocked` otherwise; a value other than the three constants is an
> error. `Shutdown` resets it. It is not an `InitOptions` field.

## Errors

Match failures with `errors.Is`; each is wrapped with the key or provider it
concerns, and keeps the LaunchDarkly SDK's own reason when there is one.

| Error | Meaning |
|---|---|
| `ErrNotInitialized` | `GetClient` before `InitClient` / `InitWithClient` |
| `ErrConfigNotFound` | the flag returned no AI Config (missing, wrong type, or not evaluable) |
| `ErrConfigDisabled` | the AI Config variation is turned off |
| `ErrNoHandler` | no handler serves the variation's provider and mode |
| `ErrGraphDisabled` | the graph flag, or a node it references, is not enabled |

```go
resp, err := cfg.Invoke(ctx, input, user)
if errors.Is(err, aiserver.ErrConfigDisabled) {
	return fallbackAnswer(input)
}
```

## API reference

| Function | Purpose |
|---|---|
| `Config(ConfigArgs) *AIConfig` | Bind a config key; `.Invoke(ctx, input, ldctx, ...CallOption) (ProviderResponse, error)` / `.Stream(ctx, input, ldctx, ...CallOption) iter.Seq2[StreamEvent, error]` |
| `Graph(key, GraphOptions) *AgentGraph` | Model-driven multi-agent router; `.Invoke` / `.Stream` |
| `ResolveGraph(ctx, key, ldctx, GraphOptions) (*GraphDefinition, error)` | Topology + node configs for native runners. A turned-off graph or node is `Enabled == false` and a nil error |
| `InspectConfig(ctx, key, ldctx) (InspectResult, error)` | Read a variation without invoking a model. A turned-off variation is `Enabled == false` and a nil error |
| `CreateHandler(ProvidesFor, invoke, stream, ContentCapture) *ProviderHandler` | Build a custom handler |
| `Configure(SDKOptions) error` | Set the process-wide content-capture default |
| `RunJudge` | Run a deferred judge task (`ProviderResponse.JudgeTasks`) on your own goroutine |
| `InitClient` / `InitWithClient` / `GetClient` / `Shutdown` | Lifecycle |
| `ParseTemplate` | Utilities |

Optional per-call inputs are functional options:
`Invoke(ctx, input, user, aiserver.WithVariables(vars), aiserver.WithHistory(history))`.
Stream events carry an `EventType` (`EventChunk`, `EventDone`, `EventNodeStart`,
`EventNodeDone`, `EventHandoff`), and `ProviderResponse.Text()` returns the
response as text whether it is a string or parsed structured output.

`ConfigArgs{Key, Handlers, ToolHandlers, Registry, SkipJudges}`. With
`SkipJudges`, `Invoke` returns `JudgeTasks` (JSON-serialisable) instead of
`JudgeResults`. A judge whose own AI Config cannot be resolved (missing, or
turned off) is skipped and logged, so it never fails a call whose answer is
already produced; a judge's provider failure is returned. A judge always
returns `{score, reasoning}`, so a judge config's own `outputFormat` is
dropped with a warning.

## Development

```bash
go test -race ./...
go vet ./...
```

Experimental features (shadow requests) live in
[`experimental/shadowrequests`](../experimental/shadowrequests).
