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

A handler you call directly, outside `Config`, ends its spans the same way
when it fails or is cancelled, or when you stop reading its stream
(`launchdarkly.stream.abandoned = true` too), and sends no events.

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

Registering a handler with the identity of one already registered replaces it
in its slot and logs a warning. Identity is `ProvidesFor` (mode normalized), plus
the provider set on a `"*"` handler.

Tool keys must match the keys in the variation's `tools` map exactly. A tool
with no registered function is never shown to the model.

### Scoped wildcard handlers

A `"*"` handler serves any provider. `WithProviders` returns a copy that serves
only the listed `provider.name` values, compared exactly:

```go
wildcard := aiserver.ProvidesFor{Provider: "*", Mode: aiserver.ModeMessages}
bedrock, err := aiserver.CreateHandler(wildcard, invokeBedrock, nil, aiserver.CaptureDefault).WithProviders("Bedrock")
if err != nil {
	return err
}
anthropic, err := aiserver.CreateHandler(wildcard, invokeAnthropic, nil, aiserver.CaptureDefault).WithProviders("Anthropic")
if err != nil {
	return err
}
aiserver.Config(aiserver.ConfigArgs{Key: "my-ai-config", Handlers: []*aiserver.ProviderHandler{bedrock, anthropic}})
```

Selection is the same for configs, graph nodes, judges and offline evaluations:
an exact provider handler first, then the wildcard with the shortest list that
names the provider (equal lengths keep the earlier handler), then an unscoped
wildcard. An unlisted provider gets the same `ErrNoHandler` as no handler at all.
An empty list, a blank name or a name with surrounding whitespace returns an error
wrapping `ErrInvalidProviders`. The LangChain packages take the list as
`Options.Providers`.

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

- **Lazy.** The first `Config(...)` or `Graph(...)` call, `ResolveGraph`, `ResolvePrompt` or
  `InspectConfig` calls `InitClient` with an empty `InitOptions`, so every
  setting comes from the environment variables above.
- **Explicit.** Call `InitClient(ctx, opts)` to pass options or fail fast at startup.
- **Bring your own client.** Call `InitWithClient(ctx, ldClient, opts)` with any value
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
| `ErrInvalidProviders` | `WithProviders` (or a LangChain `Options.Providers`) got an empty list, a blank name or a name with surrounding whitespace |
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
| `ResolvePrompt(ctx, ResolvePromptArgs) (*ResolvedPrompt, error)` | Resolve a prompt kept in code against its AI Config; `.Track(ctx, input, call, opts...)` records your own provider call as one run. See [Code-defined prompts](#code-defined-prompts) |
| `CreateHandler(ProvidesFor, invoke, stream, ContentCapture) *ProviderHandler` | Build a custom handler |
| `Configure(SDKOptions) error` | Set the process-wide content-capture default |
| `RunJudge` | Run a deferred judge task (`ProviderResponse.JudgeTasks`) on your own goroutine |
| `RunShadow(ctx, ShadowTask, handlers) (*ShadowResult, error)` | Run and track a deferred shadow request (`ProviderResponse.ShadowTasks`) on your own goroutine |
| `InitClient` / `InitWithClient` / `GetClient` / `Shutdown` | Lifecycle |
| `ParseTemplate` | Utilities |

Optional per-call inputs are functional options:
`Invoke(ctx, input, user, aiserver.WithVariables(vars), aiserver.WithHistory(history))`.
Stream events carry an `EventType` (`EventChunk`, `EventDone`, `EventNodeStart`,
`EventNodeDone`, `EventHandoff`), and `ProviderResponse.Text()` returns the
response as text whether it is a string or parsed structured output.

`ConfigArgs{Key, Handlers, ToolHandlers, Registry, SkipJudges, SkipShadows, ShadowTimeout}`. With
`SkipJudges`, `Invoke` returns `JudgeTasks` (JSON-serialisable) instead of
`JudgeResults`. A judge whose own AI Config cannot be resolved (missing, or
turned off) is skipped and logged, so it never fails a call whose answer is
already produced; a judge's provider failure is returned. A judge always
returns `{score, reasoning}`, so a judge config's own `outputFormat` is
dropped with a warning.

## Code-defined prompts

To get runtime control over a prompt you keep in code, pass it through
`ResolvePrompt` (one call); without that call, a prompt synced with
`ldcli sync` gets offline evaluations and visibility only. The code's prompt
is the default and LaunchDarkly decides per request, like a feature flag's
in-code default. You make the provider call yourself, inside `Track`.

```go
rp, err := aiserver.ResolvePrompt(ctx, aiserver.ResolvePromptArgs{
	Key:             "support-bot",
	Context:         user,
	LinkedVariation: "code", // the variation `ldcli sync prompts link` linked this code to
	Prompt:          aiserver.Prompt{Text: supportPrompt},
	Model:           "gpt-4o",
	Provider:        "OpenAI",
	Parameters:      map[string]any{"temperature": 0.2},
	Handlers:        []*aiserver.ProviderHandler{judgeHandler}, // optional: for judges and shadows
})
if err != nil {
	log.Fatal(err) // invalid arguments only, such as an empty LinkedVariation
}
resp, err := rp.Track(ctx, question, func(ctx context.Context) (any, error) {
	return client.Chat.Completions.New(ctx, openai.ChatCompletionNewParams{
		Model: rp.Model,
		Messages: []openai.ChatCompletionMessageParamUnion{
			openai.SystemMessage(rp.Prompt.Text), openai.UserMessage(question),
		},
	})
})
```

| Served | `ResolvePrompt` returns | `Track` records | Log (once per process and config key) |
| --- | --- | --- | --- |
| The linked variation (its key equals `LinkedVariation`, exactly), owned by code: `_ldMeta.managedInCode` is `true`, missing, or not a JSON boolean | The code's prompt, model, provider and parameters, unchanged and unrendered (nil `Parameters` get the variation's model settings instead); `Source` is `ResolvedSourceLinked` | One run under the linked variation | Info when the code's prompt or model differs from the variation's, once per variation version |
| The linked variation, owned by LaunchDarkly: `_ldMeta.managedInCode` is `false` (after `ldcli sync prompts detach`, or when a rule gives it to LaunchDarkly) | LaunchDarkly's content, mapped exactly as for another variation; `Source` is `ResolvedSourceVariation` and `VariationKey` is the linked key | One run under the linked variation, with no drift attribute | Info, once per variation version, naming the variation as owned by LaunchDarkly |
| Another variation (an experiment arm, a guarded rollout's candidate); its `managedInCode` is not read | That variation's prompt, rendered with `Variables` and `ldContext` and converted to the code's shape; its model and provider; its model settings (temperature, token limits, stop sequences, reasoning and the like) merged key by key over the code's parameters; connection settings such as `base_url`, `api_key` or headers in the variation's parameters are never handed back. `Source` is `ResolvedSourceVariation` | One run under that variation | None |
| A served variation (another, or LaunchDarkly-owned linked) whose content cannot be converted | The code's own values; `Source` is `ResolvedSourceFallback` | Nothing | Warning, once per variation key |
| Off (flag off or `_ldMeta.enabled` not true) | The code's own values; `Source` is `ResolvedSourceFallback` | Nothing: `Track` just runs the call | Info |
| Missing, unreachable (no SDK key, init failed, client not ready) or invalid | The code's own values | Nothing | Warning |
| The SDK fails while resolving | The code's own values | Nothing | Error |

Ownership is read on every evaluation, so a detach takes effect on the next
`ResolvePrompt` with no app change: the same `LinkedVariation` then runs
LaunchDarkly's content, and LaunchDarkly edits to it reach production with no
deploy. Only an explicit `false` moves the linked variation off the code, so
payloads from older servers, caches and test data keep running the code.
`VariationMeta.ManagedInCode` is the parsed field (`nil` when it is missing or
not a boolean).

There is no kill switch: a turned-off config runs the code. To stop the
prompt from LaunchDarkly, check `InspectConfig` yourself.

`Prompt` holds an instruction string (`Text`) or a message list (`Messages`),
never both. A served variation in the other shape is converted: system
messages are joined with `"\n"` into one string (its other messages are
dropped, with one warning), and an instruction string becomes one `system`
message.

A served variation that defines no prompt (empty or missing `instructions`
and no `messages`, such as one that only changes the model or adds judges)
keeps the code's prompt and applies only its model, provider and
parameters; the run is still tracked under that variation. A variation with
empty `instructions` and a `messages` list runs its messages. For an
instruction string only its `system` messages can become the text, so if
they are all user or assistant turns the code's prompt runs, with the one
warning for dropped messages.

`Track(ctx, input, call, opts...)` returns `call`'s response and error unchanged. A
run is one `Track` call with its own `runId`: `$ld:ai:generation:success` or
`:error`, `$ld:ai:duration:total` and `$ld:ai:tokens:*` (when reported), and an
`invoke_agent` root span with one `chat` span, the `feature_flag` event and
the `launchdarkly.*` attributes, under the span in `ctx`. The events and
spans name the model and provider the call used: on a linked run, the code's
`Model` and `Provider`, even when the variation names others. The run's
judges and shadows start only after `Track` has recorded it. A shadow runs
on the `Track` input plus the conversation history you pass with
`aiserver.History` (`rp.Track(ctx, input, call, aiserver.History(h))`),
and none when you pass none. The resolved prompt's messages are never a
shadow's history. When the linked
variation's prompt or model differs from the code's, the root also carries
`launchdarkly.code.drift = true`. Output text and usage are read from OpenAI
Chat Completions and Responses, Anthropic Messages, Bedrock Converse and
`llms.ContentResponse` responses, a LangChain-style `{content, usage_metadata}`
message, or a string; another shape records no output or usage and skips the
judges. A call that returns an error follows the rules in
[Failed and cancelled calls](#failed-and-cancelled-calls): the root span ends
ERROR with `error.type` (an Anthropic, OpenAI or Gemini SDK error is named as
the TypeScript and Python SDKs name it, with `http.response.status_code`,
even though your code calls the SDK directly), or `cancelled` with
`launchdarkly.run.cancelled = true` when `ctx` was cancelled or passed its
deadline. When `call` returns a response beside its error and that response
reports usage, `$ld:ai:tokens:*` are sent for it and the root carries it.
Wrap errors with `%w` so their type stays visible. A call that panics is
tracked as a failed run and the panic continues. `ResolvePrompt` reports `client.resolvePrompt`; `Track` reports
nothing. Content capture follows `ResolvePromptArgs.CaptureContent`, else the
process default (`Configure`), else on, and gates exactly what it gates for a
handler.

After a successful run, the served variation's judges run in the background
on `Handlers` (the prompt form has no handler of its own), and then its
sampled shadow requests run, which also need a non-empty `input`. A failed
run starts neither. Without `Handlers` the judges are skipped (unless
`SkipJudges` hands them to `OnJudgeTask`), with one warning per config key.
`Shutdown` cancels background work and waits for it to record its cancelled
failures before it flushes the client.

| Option | Meaning |
| --- | --- |
| `SkipJudges` + `OnJudgeTask` | Run no judge: each `JudgeTask` goes to `OnJudgeTask`, for `RunJudge`, with or without `Handlers`. The callback must only enqueue. `SkipJudges` without it is an error |
| `SkipShadows` + `OnShadowTask` | Run no shadow: each `ShadowTask` goes to `OnShadowTask`, for `RunShadow`, on a non-empty `input`. `SkipShadows` without `OnShadowTask`, or without `Handlers`, is an error |
| `ShadowTimeout` | As for `Config`: zero means 30 seconds, negative is an error |
| `Variables` | Render a served variation other than the linked one |
| `CaptureContent` | Content capture for the run's spans |

## Shadow requests

A shadow request runs a candidate variation on real traffic without serving it. LaunchDarkly
attaches shadow requests to a targeting rule or the fallthrough, and `Config` runs them: when the
context matches a rule or the fallthrough that has shadows, each sampled shadow runs the same
input, history and variables on its own variation in the background, once the served call and its
judges succeed. Nothing else is needed at the call site. Its response is discarded. A shadow sends
the same events a plain `Invoke` of that variation sends, but on `$ld:ai-shadow:*` keys instead of
`$ld:ai:*`, so nothing that reads AI events counts shadow traffic unless it reads those keys on
purpose. The shadow's events carry the config's `configKey`, the shadow variation's
`variationKey`, the served call's `runId` (so you can compare the two runs on the same input) and
five shadow fields: `isShadow: true`, `primaryVariationKey` (the served variation's key),
`shadowRequestId`, `ownerKind` and `ownerId`. A shadow never delays or changes the served
response, and its failures are only tracked.

| Event the served call sends | The same event from a shadow |
| --- | --- |
| `$ld:ai:<rest>`, for example `$ld:ai:tokens:input` or `$ld:ai:judge:relevance` | `$ld:ai-shadow:<rest>` |
| Any other key, such as a judge's custom metric key `my-relevance` | `$ld:ai-shadow:my-relevance` |
| A key already under `$ld:ai-shadow:` | Unchanged |

This covers the shadow's generation, duration and token events, each of its judges' own model
calls, and their scores, on the background path and through `RunShadow`, including a timeout or
a failed handler. The served call's events, its judges' events, and usage events keep their usual
keys. The shadow's root span carries `launchdarkly.is_shadow`, `launchdarkly.shadow.request.id`
and `launchdarkly.shadow.primary.variation.key`, and no `feature_flag` event.

```go
// Shadows run in the background by default.
resp, err := aiserver.Config(aiserver.ConfigArgs{
	Key:      "my-ai-config",
	Handlers: []*aiserver.ProviderHandler{openai, anthropic},
}).Invoke(ctx, "Summarize this document", userCtx)

// Or take them as tasks and run them from your own worker.
resp, err = aiserver.Config(aiserver.ConfigArgs{Key: "my-ai-config", Handlers: handlers, SkipShadows: true}).
	Invoke(ctx, "Summarize this document", userCtx)
for _, task := range resp.ShadowTasks {
	queue <- task // a ShadowTask survives encoding/json
}
result, err := aiserver.RunShadow(ctx, <-queue, handlers) // shadow failures are on result.Error
```

| Option | Meaning |
| --- | --- |
| `ShadowTimeout` | How long each shadow's handler may run before it is tracked as an error with `Error: "timeout"`. The handler then gets up to a second to return, so the tokens it had spent are sent as `$ld:ai-shadow:tokens:*`. Zero means 30 seconds; a negative value makes `Invoke` and `Stream` return an error. |
| `SkipShadows` | Run shadows yourself. `Invoke` returns a `ShadowTask` per sampled shadow in `ProviderResponse.ShadowTasks`, and `Stream` puts them on its done event's `ShadowTasks`; both are empty when no shadow was sampled, and nothing runs in the background. A `ShadowTask` survives `encoding/json`, including unmodeled variation fields, and carries the caller's conversation id. |

`RunShadow` runs and tracks one task under exactly the task's conversation id, then runs the
shadow's judges. It reports `client.runShadow`. It uses the client already set up and never
starts one. It never fails because of the shadow: every failure (a failed or panicking handler,
the timeout, no handler for the shadow's provider, a done `ctx`, no client after `Shutdown`) is on
`ShadowResult.Error`, which is never empty then, with a nil error. The returned error is reserved
for a task that cannot run at all, such as a zero `ShadowTask`.

Background shadows run in their own goroutine, detached from the caller's cancellation, and each
one ends at its timeout. `Shutdown` cancels any that are still running and waits for them, up to its
`ctx` deadline and at most 5 seconds, before it flushes the client: each cancelled shadow records
its failure with `error.type` `cancelled` and the tokens it had spent. A shadow always runs as a plain invoke, even when the served call streamed, with
no tools. Pass handlers for every provider your shadow variations use, since a shadow with no
matching handler is skipped and logged at debug level.

When a shadow variation has judges attached, they score the shadow's response after it succeeds,
the same way they score the served variation's, with each judge's own sampling rate. Their metric
events are on the judge's key mapped into `$ld:ai-shadow:` and carry the shadow's track data, so
the scores show under the shadow variation and never mix into the served variation's results.
The scores are also on `ShadowResult.JudgeResults`, which is nil unless at least one judge scored.
The shadow's timeout covers only its own handler, a judge that fails or panics is logged and
skipped without setting `Error`, and `SkipJudges` applies only to the served variation.

Shadows need a client with `JSONVariationDetail`, which `*ld.LDClient` has: `Config` evaluates
the flag with it to find the matched rule. With any other client the served call still runs and no
shadow does. `shadowConfiguration` is removed from the served variation before its handler runs.

Shadows see your variables as JSON values. Each task copies them through `encoding/json`, so a
shadow shares no map with the caller, and a background shadow and a queued one see the same
values. A number arrives as a `float64`, except a whole number beyond ±2^53, which arrives as an
`int64` (a `uint64` above that range) with its exact value. `ShadowTask.Variables` is a
`ShadowVariables`, which decodes this way from JSON. A struct or a typed map such as
`map[string]string` becomes a `map[string]any`, and a `time.Time` becomes a string, so in those
cases a shadow can render a prompt slightly differently from the served call.

The former `experimental/shadowrequests` package is deprecated and kept until the next major
release as thin wrappers over these names.

## Development

```bash
go test -race ./...
go vet ./...
```
