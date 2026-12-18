# aiserver — agents.md

## Role and tier

Tier 0 — core client. Every handler package (Tier 1) depends on it; it imports
no handler package. Go has no barrel package (Tier 2): applications import the
handler packages they use.

## File map

| File | Responsibility |
|---|---|
| `types.go` | Public value types: `AiConfig`, `Message`, `ProviderHandler`, `HandlerRequest`, `ToolHandler`, `TrackData`, results |
| `parse.go` | `kitParseAiConfig` — variation validation incl. fail-closed `skills` refs |
| `errors.go` | Exported sentinel errors for `errors.Is` |
| `utils.go` | `ParseTemplate`, `kitParseUsage`, `kitNormalizeMode` |
| `registry.go` | `Registry`, `Compose`, handler/tool resolution |
| `lifecycle.go` | `InitClient` / `InitWithClient` / `GetClient` / `Shutdown`, OTel setup, sdk-info and helper-usage events |
| `config.go` | `Config().Invoke/Stream`, handler selection, `InspectConfig`, variation reading |
| `tracking.go` | Tracked execution, `$ld:ai:*` events, tool-call tracking wrapper, trajectory capture, the call scope that carries a failed call's spent usage |
| `errtype.go` | A failed span's `error.type` (provider classifiers, AWS error codes, dynamic type name), `http.response.status_code` and cancellation labels |
| `judges.go` | Inline judges, `buildJudgeTasks`, `RunJudge`, judge handler selection |
| `judgeeval.go` | Holds a judge's root span open to write `gen_ai.evaluation.result`; binds the graded run's `launchdarkly.judge.target.run.id` / `.config.key` / `.variation.key` (non-empty only) so `ConversationIDSpanProcessor` stamps them on every SDK span the judge starts |
| `graph.go` | `ResolveGraph`, `GraphDefinition`, `Graph().Invoke/Stream`, handoff routing |
| `telemetry.go` | Conversation-id processor, LD span attributes (`setLDSpanAttributesFromVars`, `kitSetLDSpanAttributesFor`) |
| `skilltools.go` | `withSkillTools`: adds the tools of a variation's attached skills (read through `bridge.SkillTools`, set by `skills`) to the `Config.Tools` of every `Config` run (`resolve`) and graph node (`ResolveGraph`), once per resolution; so `GraphNode.Config` includes them. It marks the config whose skills it read through a store (unexported `AiConfig.skillToolsMerged`) and returns a marked config unchanged, reading no skill and logging nothing; a config some attached skill went unanswered for is returned unmarked with nothing added, so a later call retries. `RunNode` / `Route` (`streamRoute`) merge the node config they run too, so a node config the caller replaced still gets its skill tools. Registered as `bridge.MergeSkillTools`; the native graph adapters call it on every node config through `handlerkit.MergeSkillTools` and never decide for themselves whether to merge. Not judges (`resolveJudge`), not shadow runs (`RunOptions.NoSkillTools`), not `InspectConfig`. Variation wins a key conflict, first skill wins a skill conflict, each warned once per process; `InspectConfig` is unaffected |
| `handlerkit.go` | The handler kit, unexported: `kitComposePrompt`, the span tree (`kitStartHandlerRun`, `kitHandlerRun`), `kitCallableTools` |
| `kitexport.go` | Registers the handler kit in `internal/bridge` for `internal/handlerkit` |
| `capture.go` | `Configure`, `SDKOptions`, `ContentCapture`, `ErrConfigureLocked`; binds a handler's capture setting per call |
| `shadow.go` | Shadow requests: selection, `ShadowTask`, `RunShadow`, and `goBackground` (detached work that `Shutdown` cancels, also used for a code-defined run's judges) |
| `resolve.go` | Code-defined prompts: `ResolvePrompt`, `ResolvedPrompt.Track`, the linked-variation decision, fallback logging, drift |
| `resolve_response.go` | Reads output text, usage, model and finish reason from the known provider response shapes for `Track` |

Internal packages: `internal/trajectory`, `internal/judging`
(judge message history and verdict parsing), `internal/bridge` (shutdown hooks and
the shared logger, used by `skills`, the deprecated shadow requests wrappers and handler
packages), `internal/telemetry` (the content gate's state and per-call binding, GenAI chat/tool content writers, span-attribute and
span-counter bindings, tracer flush), `internal/sdkapi` (handler-package entry
points: `CreateHandler` without a usage report, `StartInvocation` for native
graph runners), `internal/kitbase` (type-free handler-kit helpers: `SpanUsage`,
`HandlerSpanOptions`, the `Run` span-tree interface, `VarLD`, `TracerPrefix`,
`ContextIdentity`, `WithOutputFormat`, `WildcardProvider`, ...; imports nothing from
`aiserver`), `internal/handlerkit` (typed access for handler packages to the kit that
stays unexported here: `StartHandlerRun`, `handlerkit.ComposePrompt`/`Prompt`, `ReportUsage`,
`ParseUsage`, `WrapToolHandlers`, `TrackGraphEvent`, ...; `aiserver` never imports it).

## Public exports

```go
// lifecycle
InitClient, InitWithClient, GetClient, Shutdown, SetLogger, InitOptions, LDClient
// configs
Config, ConfigArgs, AIConfig, InspectConfig, InspectResult
// graphs
Graph, ResolveGraph, AgentGraph, GraphDefinition, GraphNode, GraphEdge,
GraphOptions, GraphResponse, GraphStreamEvent, RouteResult, RunNodeOptions,
TraverseVisitor
// content capture
Configure, SDKOptions, ContentCapture, CaptureDefault, CaptureOn, CaptureOff
// errors
ErrNotInitialized, ErrConfigNotFound, ErrConfigDisabled, ErrNoHandler, ErrGraphDisabled,
ErrConfigureLocked
// call options and events
CallOption, CallOptions, NewCallOptions, WithVariables, WithHistory, EventType,
EventChunk, EventDone, EventNodeStart, EventNodeDone, EventHandoff
// handlers
ProviderHandler, ProvidesFor, Mode, ModeMessages, ModeAgent,
CreateHandler, InvokeFunc, StreamFunc, HandlerRequest,
HandlerResult, HandlerStreamEvent, ToolHandler, ToolFunc, NativeTool, ToolResultString
// code-defined prompts
ResolvePrompt, ResolvePromptArgs, ResolvedPrompt, Prompt, ResolvedSource,
ResolvedSourceLinked, ResolvedSourceVariation, ResolvedSourceFallback
// judges
RunJudge, JudgeTask, JudgeResult, JudgeRunResult
// shadow requests
RunShadow, ShadowTask, ShadowResult, ShadowVariables
// registry, utils, telemetry
Registry, RegistryEntries, NewRegistry, Compose, ParseTemplate, WithConversationID,
ConversationIDSpanProcessor, Track, PackageName, PackageVersion
```

## Implementation details

### Lifecycle invariants

- One client per process. `InitClient` is idempotent and serialised by
  `lifecycleMu`; a failed call stores nothing and closes any client it built,
  so the next call retries. `stateMu` guards the client only briefly, so
  `GetClient` and tracking never wait on a slow initialization.
- `Shutdown` swaps state out under the lock, runs the bridge shutdown hooks
  (Agent Skills state, running shadow requests; panics recovered), shuts the
  tracer provider down, then flushes and closes the client. Calling it twice is a no-op.
- `$ld:ai:sdk:info` is sent once per registered package per client;
  `$ld:ai:sdk:usage` once per helper per client, held until a client exists.

### `Config().Invoke` flow

1. Resolve handlers (local first, then registry) and tools (local overlays registry).
2. `extractVariation`: variation with default `{enabled:false}`, require
   `_ldMeta.enabled`, `kitParseAiConfig`. An `AIConfig` built through
   `bridge.ConfigWithOptions` calls its `RunOptions.Variation` instead of
   `JSONVariation`, and its tracked runs use the options' run id, extra track
   data and span attributes.
3. Select the handler: exact `[provider, mode]`, then `["*", mode]`, else error.
   `RunOptions.WrapHandler` wraps only this handler, in `Invoke` and `Stream`,
   and panics if it is not `func(*ProviderHandler) *ProviderHandler`; judges
   get the unwrapped handler and the full handler list.
   `RunOptions.ExistingClient` also applies to judge resolution, and
   `RunOptions.LogJudgeErrors` logs a judge that fails or panics and runs the
   rest instead of returning the error. A judge's panic is still tracked by
   `trackPanic`; without `LogJudgeErrors` it propagates as before.
   `RunOptions.ShadowEvents` marks the run's `TrackData`, and `track` sends
   every event with marked data on `bridge.ShadowEventKey(event)`: the run's
   events and its judges' scores. Each judge's own call runs with
   `judgeRun()` (the run's `TrackData` and `ShadowEvents`), so it is marked
   too; without `ShadowEvents` a judge call gets zero `RunOptions`.
4. Tracked execution: mint `TrackData`, wrap tools (trajectory recorder inside
   the `$ld:ai:tool_call` wrapper), inject `variables.ldContext` and `__ld`,
   call the handler, track duration, success/error and tokens. A `Config`
   call or a graph node (`execArgs.failureRules`) gives the handler a `callScope` in its
   `ctx`; the first `kitHandlerRun` started under it claims it and copies
   every usage it accumulates there. A failed or cancelled call
   (`trackFailure`) sends duration and `generation:error` once, then the
   tokens it spent: the usage the handler returned with its error, else the
   scope's. A stream whose consumer stops reading (breaks out, or panics in
   its loop body) is tracked the same way; a consumer panic sets the scope's
   `consumerPanicked` as it unwinds through `emit`, so the handler's
   `EndOnPanic` ends its spans as `Abandon` does. With a handler that has no
   `Stream`, `Invoke` has already finished and its spans ended OK when the
   consumer stops, so only the events record the cancellation. A handler panic is tracked as an
   error and re-raised. Judges run without a scope and keep the old rules:
   no tokens on failure, and an abandoned stream tracks nothing. Native
   graph runners (`claudeagents`, `openaiagents`, `langchainagents`) track
   their own node events, so each node entry opens its run under
   `handlerkit.WithCallScope` and, on failure, sends `spent()` with
   `handlerkit.TrackTokens`. At graph level a cancel is a failure too: a
   failed, cancelled or abandoned graph run sends
   `$ld:ai:graph:invocation_failure` once, and its graph span ends ERROR with
   `failureAttributes` (`handlerkit.FailureAttributes` in the native
   runners). An abandoned `Graph(...).Stream` fails with
   `errStreamAbandoned`, which `isCancelled` counts as a cancellation, and
   keeps `launchdarkly.stream.abandoned`.
   On every run but a judge's (`kitHandlerRun.labelled`: one that holds a
   scope, or a handler called directly) the kit labels every span it ends
   with an error: `error.type` `cancelled` and `launchdarkly.run.cancelled=true`
   when `isCancelled` (the error wraps `context.Canceled` or
   `context.DeadlineExceeded`, or the run's `ctx` is done), else `tool_error`
   on a tool span and `errorType(err)` with `http.response.status_code`
   (`errorStatusCode`) on the others; `Abandon` ends spans ERROR cancelled.
   A direct call sends no events, since nothing tracks it. A judge's run
   keeps the old rules: no `error.type` beyond `tool_error`, and `Abandon`
   leaves the status UNSET.
   `errtype.go` holds the naming: registered provider classifiers first,
   then the Anthropic, OpenAI and Gemini SDK error types recognized by
   package path through reflection (`providerErrors`, for calls an
   application makes itself, with no wire package linked), then an
   `ErrorCode()` (AWS), then the dynamic type name.
5. Parse JSON output when `outputFormat` is set (best effort).
6. Run judges inline, or build `JudgeTasks` when `SkipJudges`. A judge's own
   `outputFormat` is dropped (warned once at resolution; `RunJudge` also drops it
   from older tasks), since the verdict is always `{score, reasoning}`.
7. Shadow requests (`shadow.go`). A run with no `RunOptions.Variation`
   evaluates its flag through `shadowEval.variation`: `JSONVariationDetail`
   when the client has it (type assertion; `LDClient` does not declare it),
   recording the reason and removing the `shadowConfiguration` key (even when
   it is null) before the served variation (A) runs. After A and its judges succeed, `selectShadowTasks` picks
   the slot (rule id or `fallthrough`), drops expired, unsampled, invalid and
   unroutable entries, and builds `ShadowTask`s with A's `runId` and variation
   key. With `SkipShadows` they go on `ProviderResponse.ShadowTasks` / the done
   event's `ShadowTasks`; otherwise `startShadow` runs each through
   `goBackground` on `context.WithoutCancel`, tracked in `backgroundRunning` and cancelled by
   `Shutdown` through `bridge.OnShutdown`. `runShadow` (background and
   `RunShadow`) runs B through core `Invoke` with a fixed `Variation`,
   `ExistingClient`, `NoUsage`, `NoFlagEvent`, `LogJudgeErrors`,
   `ShadowEvents`, the shadow track data and span attributes, and
   `WrapHandler` = `withDeadline`, so the timeout covers only B's handler and
   is tracked once. A shadow's own run has a `Variation`, so it never runs
   shadows. Preparing shadows never fails A (panics recovered and logged).
   Sampling is `sha1("<id>.<canonical key>")[:15] / 0xFFFFFFFFFFFFFFF`
   (`inShadowSample`). `bridge.WaitShadows` lets other packages' tests wait.

### `ResolvePrompt` / `Track` flow

1. Report `client.resolvePrompt`, then validate the arguments: an empty
   `LinkedVariation`, both prompt shapes, `SkipJudges` / `SkipShadows`
   without their callback, or a negative `ShadowTimeout` return an error with
   the code's fallback. No other condition returns an error.
2. Evaluate once through `readVariationWith` with `shadowEval.variation`
   (lazy `InitClient`, the detail reason, `shadowConfiguration` removed).
   An init error or `ld.ErrClientNotInitialized` / a `CLIENT_NOT_READY`
   reason is unreachable, another `ErrConfigNotFound` is missing, then off,
   then invalid (`kitParseAiConfig`). Each falls back to the code's own values
   (`run == nil`) and is logged once per process through `logOnce`, keyed by
   config key and condition; `Shutdown` clears the keys. A panic anywhere is
   recovered, logged at error and falls back.
3. The served key equal to `LinkedVariation` (exact match) and code-owned
   (`VariationMeta.codeOwned`: `ManagedInCode` nil or true; `parseMeta` sets it
   through `parseManagedInCode` only for a JSON boolean, and `shadowVariation`
   reads it the same way so a non-boolean never fails a shadow) returns copies of
   the code's values; `codeDrifts` compares the code's prompt and model with
   the variation's (trailing whitespace trimmed, model only when the code
   names one) and sets `launchdarkly.code.drift` on the run's root through
   `RunOptions.SpanAttributes`. A LaunchDarkly-owned linked variation
   (`ManagedInCode` false) logs once per variation version and takes the next
   path, with no drift. `mapVariation` (another key, or the detached linked
   one) returns `servedPrompt` (rendered, converted to the code's shape) and
   its model, provider and merged parameters; a panic while converting falls
   back to the code's values with one "cannot run" warning per variation key.
4. `Track` builds a one-off `ProviderHandler` (via `createHandler`, with the
   args' `CaptureContent`) whose `Invoke` opens the kit span tree, runs the
   app's call under the root's context as one `chat` turn, and reads the
   response with `readResponse`; `executeAndTrack` then does all the event
   bookkeeping, as for `Config`. The call's own response and error are
   returned unchanged.
5. `afterRun`: with judges and `SkipJudges`, `buildJudgeTasks` goes to
   `OnJudgeTask`; otherwise `goBackground` runs `runJudges`
   (`existingClient`, `logErrors`) and then dispatches shadows. Shadows
   (`selectShadowTasks` through `AIConfig.shadowTasks`) need `Handlers` and a
   non-empty input, else one debug log. Callback panics are logged.

### Content capture

Prompt, completion, tool argument/result and judge-explanation content is
written on spans only when capture is enabled for the call's `ctx`
(`telemetry.Enabled`). Precedence: the handler's `CaptureContent`
(`CaptureOn` / `CaptureOff`), else the process default from
`Configure(SDKOptions{CaptureContent: ...})`, else on.

- **Evaluated variation.** `prepare` passes the variation as the SDK returned
  it to a handler that captures content, as `__ldValue` (unexported value type,
  so template variables cannot set it), and the root span writes it as
  `feature_flag.result.value`; otherwise the value is the JSON-quoted variation
  key. Judges carry it in `JudgeTask.JudgeValue`; the graph span follows the
  process default.
- **Binding.** Each handler call binds its resolved setting on `ctx`. The core
  path (`executeAndTrack`, `executeAndStream`, evaluations) binds the value of
  the handler it routed to, marked pending; the `CreateHandler` wrapper
  consumes that mark and keeps the core's binding, so a copied handler with a
  different `CaptureContent` is honoured. A direct `Invoke`/`Stream` call (no
  mark) binds the handler's own setting. The `$ld:ai:tool_call` tool wrapper
  clears an unconsumed mark, so a handler called from a tool binds its own.
  A nested `CaptureDefault` handler follows the process default, not the
  enclosing handler's explicit value.
- **Native graph runners** (`openaiagents.ToOpenAIAgents`,
  `claudeagents.ToClaudeAgents`, `langchainagents.ToLangGraph`) run agent loops
  without a handler call, so they bind with `sdkapi.StartInvocation` before
  the graph span: `Handler.CaptureContent` for the OpenAI and Claude runners,
  `CaptureDefault` for LangGraph.
- **Configure lock.** The first binding latches `Configure`. After that,
  `Configure` compares resolved values (`CaptureDefault` == `CaptureOn`) and
  returns `ErrConfigureLocked` on a change; values above `CaptureOff` are
  rejected. `Shutdown` restores the built-in default and clears the lock.
- Model, provider, usage, status and tool names are written either way.

### `Graph().Invoke` / `Stream` flow

Both drain one walk: track `$ld:ai:graph:node` on entry, run the node (handoff
tools on multi-edge nodes), track `handoff_success`, thread
`[Original request]` / `[Previous agent response]` into the next node, stop on
a terminal answer, leaf, revisit, or 100 steps; then graph duration, tokens,
success, and the optional graph judge. History reaches the root only.

## OTel setup

The tracer provider is registered by `InitClient` / `InitWithClient` here;
handler packages only start spans. OTel SDK modules are regular Go
dependencies — nothing extra to install.

## InitClient — when to call it

Lazy initialization is the default. Call `InitClient` explicitly to pass
options, to fail fast at startup, or to pre-warm; call `InitWithClient` to
reuse an LD client you already built.

## Dependencies

| Module | Why |
|---|---|
| `github.com/launchdarkly/go-server-sdk/v7` | Default LaunchDarkly client |
| `github.com/launchdarkly/go-sdk-common/v3` | `ldcontext`, `ldvalue` |
| `go.opentelemetry.io/otel` (+ `sdk`, `otlptracehttp`) | Spans, tracer provider, OTLP export |
| `github.com/google/uuid` | Run ids |

## Common pitfalls

- **Defer `EndOnPanic` after `handlerkit.StartHandlerRun`.** Without it a panicking
  provider call or tool leaves the run's spans unended; with it every open
  span ends ERROR and the panic continues.
- **Tool keys are the contract.** The model sees the `tools` map key from the
  variation; a `ToolHandlers` key that differs by case is silently not offered.
- **Context is explicit.** Spans and conversation ids follow the `ctx` you
  pass. Starting a stream with `context.Background()` detaches it from your
  request span.
- **Content is on spans by default**. Set the handler's
  `CaptureContent: CaptureOff`, or call `Configure` before the first handler
  call, before exporting to a collector that must not hold prompt text.
- **Configure after the first call cannot change the effective value.** It
  returns `ErrConfigureLocked` until `Shutdown`.
- **`ResolvePrompt` has no handler of its own.** Its judges and shadows run
  only on `ResolvePromptArgs.Handlers`, and shadows also need a non-empty
  `input` on `Track`. A shadow's history is only what the app passes with
  `History` on `Track`, never the resolved prompt's messages (another
  variation's are its template turns).
- **Judges need a handler for their own provider.** A judge whose provider no
  handler covers is skipped, not run against the wrong API.
