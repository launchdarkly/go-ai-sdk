# LaunchDarkly AI SDK for Go — agents.md

Architectural contract for contributors and coding agents. Behaviour follows
the LaunchDarkly AI SDK contract shared with the JavaScript and Python SDKs;
where it leaves a public detail open, follow the JavaScript SDK, then Python.
Internals follow Go idiom (see [Language idioms](#language-idioms)).

## Package hierarchy

```
Tier 0  aiserver                 core: no provider SDK imports
        experimental/shadowrequests  deprecated: wrappers over the core shadow requests
        internal/{bridge,trajectory,judging}   shared internals
        internal/kitbase     type-free handler-kit helpers (SpanUsage, HandlerSpanOptions, Run, ...); imports nothing from aiserver
        internal/handlerkit  typed access to the handler kit that stays unexported in aiserver; imports aiserver, never imported by it
        internal/conndiag    test-only: on a failed test, logs who closed each client connection (imported by _test.go files only)
Tier 1  claudemessages openaimessages bedrockmessages langchainmessages
        claudeagents   openaiagents   bedrockagents
        googleadkagents (nested module, own go.mod with google.golang.org/adk/v2; released separately, tagged googleadkagents/vX.Y.Z)
        internal/{anthropicwire,openaiwire,bedrockwire}  provider wire helpers for each provider's messages/agents pair; bedrockwire is also used by llms and langchainwire
        internal/procgroup  runs a child in its own process group, killed as a group on cancel (Unix; no-op elsewhere)
        internal/langchainwire  LangChain wire helper for langchainmessages/langchainagents; builds the built-in llms models (imports llms and internal/bedrockwire, plus the anthropic/openai option packages, bedrockruntime and genai for retries)
        skills         Agent Skills (core; imports aiserver and golang.org/x/sys, no provider SDK)
        evaluations    Evaluations from Code (core; imports aiserver and golang.org/x/text, no provider SDK)
```

Tier 1 packages import `aiserver` and their provider SDK only (`skills` and `evaluations` have none). `aiserver`
never imports a Tier 1 package, and core never names an experimental type:
the two meet only through `internal/bridge`. The handler kit (prompt
composition, span tree, usage reporting, tool wrapping) is not public API:
handler packages reach it through `internal/handlerkit` and `internal/kitbase`.

## The ProviderHandler contract

```go
type ProviderHandler struct {
	ProvidesFor    ProvidesFor // {Provider, Mode}; Provider "*" = any provider
	CaptureContent ContentCapture // CaptureOn / CaptureOff; CaptureDefault follows Configure, else on
	Invoke         InvokeFunc  // func(ctx, HandlerRequest) (HandlerResult, error)
	Stream         StreamFunc  // optional: func(ctx, HandlerRequest) iter.Seq2[HandlerStreamEvent, error]
}

type HandlerRequest struct {
	Config       AiConfig               // the resolved variation
	UserInput    string                 // "" when absent
	ToolHandlers map[string]ToolHandler // already wrapped for tracking and trajectory
	Variables    map[string]any         // caller variables + ldContext + __ld (TrackData)
	History      []Message              // runtime conversation; may hold image blocks
}
```

`ProvidesFor` is required for routing: the core matches the variation's
`provider.name` and normalised mode (`agent`, else `messages`). Build handlers
with `CreateHandler` (applications). SDK packages call `internal/sdkapi`,
which does not report usage; they report their own helper usage instead.

A handler must: compose its prompt with `handlerkit.ComposePrompt`; offer only
config tools that have a `ToolFunc` (`handlerkit.CallableTools`); run the tool loop and
propagate tool errors; open its span tree with `handlerkit.StartHandlerRun`; return
provider usage in a shape `handlerkit.ParseUsage` reads (uncached `input_tokens` plus
cache buckets, via `kitbase.HandlerUsage`; `ParseUsage` folds the cache back in once); and on
streaming, yield `chunk` events then exactly one `done`, stopping cleanly when
the consumer stops, through a callback wrapped with `Run.Consumer` so a panic in
the consumer's loop body ends the spans as an abandonment. On a failed or abandoned turn, add the usage the provider
already reported (`Run.AddUsage(kitbase.Partial(...))`) before `Fail` or
`Abandon`: on a `Config` call the kit run's usage is what a failed call reports
as spent. A handler built without the kit returns `HandlerResult.Usage` with its
error, or `Usage` on its stream's error item, instead. Wire packages register
their provider's error classifier (`handlerkit.RegisterErrorClassifier`) so a
failed span's `error.type` names the provider error the way TypeScript and Python do.

## NativeTool sentinel

A `*aiserver.NativeTool{ToolName}` value in `ToolHandlers` marks a provider
built-in instead of a local function. After the core wraps it, the handler
detects it with a type switch (`case *aiserver.NativeTool`), wires the
provider's built-in named `ToolName`, and calls `handlerkit.TrackNativeTool` when the model uses
it so `$ld:ai:tool_call` is sent with the LaunchDarkly tool key; the table below says when each provider does that.
In `googleadkagents` the four built-ins run inside the model, so in a normal run they fire no tool callback and send no
`$ld:ai:tool_call`. This replaces
the JS `NATIVE_TOOL_KEY` symbol.

Built-ins per provider (only the agent handlers wire `NativeTool`; every
`*messages` handler offers only `ToolFunc` tools via `handlerkit.CallableTools`, so a
`NativeTool` there is not sent to the model):

| Provider | Package | Sentinel → provider built-in | Unsupported |
|---|---|---|---|
| Anthropic | `claudeagents` (`builtins.go`, `handler.go` `serverTool`, `hosttools.go`) | `ClaudeWebSearch` (`WebSearch`) → `web_search_20250305`; `ClaudeWebFetch` (`WebFetch`) → `web_fetch_20250910` server tools. `ClaudeBash`, `ClaudeRead`, `ClaudeEdit`, `ClaudeWrite`, `ClaudeGlob`, `ClaudeGrep`, `ClaudeTodoWrite`, `ClaudeNotebookEdit` → function tools under the Claude Code name and schema, executed on the host; file tools confined to `Options.WorkDir` (`os.Root`), Bash not sandboxed. `handlerkit.TrackNativeTool` fires per call. | Any other `ToolName`: the config fails with `ErrUnsupportedNativeTool` |
| OpenAI | `openaiagents` (`runner.go` `newAgent`, `openaiwire.HostedTool`) | No exported sentinels: `&aiserver.NativeTool{ToolName: "web_search"}` (or any hosted Responses tool type, e.g. `file_search`, `code_interpreter`) becomes a hosted tool `{"type": ToolName, ...customParameters}`. `handlerkit.TrackNativeTool` fires on the matching `<type>_call` output item. | — (the type is passed through; the API rejects unknown types) |
| Google ADK | `googleadkagents` (nested module, released separately, `handler.go` `buildTools`, `telemetry.go`) | `&aiserver.NativeTool{ToolName: "google_search"}` → `geminitool.GoogleSearch{}`; `google_maps` → `GoogleMaps{}`; `url_context` → `UrlContext{}`; `enterprise_web_search` → `EnterpriseWebSearch{}`. These four are model-side built-ins: they run inside the model, so no tool callback fires and no `$ld:ai:tool_call` is sent for them. The plugin does send it for any tool that comes through ADK's function-call path under a registered `NativeTool`'s name or key. In a normal run none of the four goes through that path; if a model calls one as a function anyway, ADK answers with a tool-not-found error but the callback still fires, so the event is sent. Tool spans keyed by `FunctionCallID`. | Unknown `ToolName`: skipped with one `sync.Once` log warning |
| Bedrock | `bedrockagents` | none | `NativeTool` is not wired |
| LangChain | `langchainmessages`, `langchainagents` (`ToLangGraph`) | none | `NativeTool` is not wired: the messages handler and the `langchainagents` agent handler drop it silently; a `ToLangGraph` node skips it with one `WARN` per tool key per process |

## Lifecycle

`InitClient` (lazy on first `Invoke`) → `Config` / `Graph` → `Shutdown`.
`InitWithClient` installs an existing `aiserver.LDClient` (BYOC) and still sets
up telemetry. A failed init is never cached.

## Agent graphs

A graph flag holds a topology (`root` + `edges`). `ResolveGraph`
evaluates every referenced node config; any disabled node disables the graph.
`GraphDefinition` exposes `Root`, `GetNode`, `GetChildNodes`,
`GetParentNodes`, `TerminalNodes`, `EdgesFrom`, `Traverse` (root first),
`ReverseTraverse` (leaves first, root last), `RunNode` and `Route`. Agent
packages build `XxxGraph` wrappers on `internal/sdkapi.Graph` and native runners on
`ResolveGraph`, emitting graph events with `handlerkit.TrackGraphEvent`.

## OTel setup

`aiserver.InitClient` / `InitWithClient` register the global tracer provider
(OTLP/HTTP + gzip, `launchdarkly.project_id` / `service.name` /
`deployment.environment` resource, W3C propagators,
`ConversationIDSpanProcessor`). Handler packages only start spans through
`handlerkit.StartHandlerRun`; they never configure OTel. The OTel SDK modules are ordinary
`go.mod` dependencies, so there is nothing extra to install. Endpoint and
resource configuration (`OTEL_EXPORTER_OTLP_ENDPOINT`, `LD_SERVICE_NAME`,
`LD_ENVIRONMENT`): see [aiserver/agents.md](aiserver/agents.md#otel-setup) and
[aiserver/README.md](aiserver/README.md#configuration).

## Dependencies

One module (`go.mod`); each package imports only what it needs.

| Module | Used by | Why |
|---|---|---|
| `github.com/launchdarkly/go-server-sdk/v7` | `aiserver` | Default LaunchDarkly client |
| `github.com/launchdarkly/go-sdk-common/v3` | all | `ldcontext`, `ldvalue` |
| `go.opentelemetry.io/otel` (+ `sdk`, `trace`, `otlptracehttp`) | `aiserver`, handlers | Tracer provider, spans, OTLP export |
| `github.com/google/uuid` | `aiserver` | Run ids |
| `github.com/anthropics/anthropic-sdk-go` | `claudemessages`, `claudeagents`, `llms`, `internal/langchainwire` (`option` only) | Anthropic Messages API; `internal/langchainwire` sets `option.WithMaxRetries` on the built-in Anthropic model |
| `github.com/openai/openai-go/v3` | `openaimessages`, `openaiagents`, `llms`, `internal/langchainwire` (`option` only) | OpenAI Responses API; Chat Completions in `llms`; `internal/langchainwire` sets `option.WithMaxRetries` on the built-in OpenAI model |
| `github.com/aws/aws-sdk-go-v2` (+ `config`, `credentials`, `service/bedrockruntime`, `eventstream`), `github.com/aws/smithy-go` | `bedrockmessages`, `bedrockagents`, `llms`, `internal/langchainwire` (`service/bedrockruntime` only) | Bedrock Converse / ConverseStream; `internal/langchainwire` sets `RetryMaxAttempts` on the AWS client for the built-in Bedrock model |
| `google.golang.org/genai` | `llms`, `internal/langchainwire` (`HTTPRetryOptions` only) | Gemini API (`generateContent` / `streamGenerateContent`) for the built-in Gemini model; `internal/langchainwire` sets retry attempts on it |
| `golang.org/x/sys` | `skills` | `*at()` filesystem calls for skill materialization |
| `golang.org/x/text` | `evaluations` | Unicode case folding for the tool key collision check |

## Language idioms

The public contract is shared with the JavaScript and Python SDKs. Everything
else is written the way a Go developer expects: see [Effective Go](https://go.dev/doc/effective_go)
and [Go Code Review Comments](https://go.dev/wiki/CodeReviewComments). Do not port
another SDK's shape into Go. If the contract and a Go idiom conflict, the contract
wins: raise the conflict instead of bending either one.

### What never varies

Public behaviour, defaults, telemetry (span names, attributes, events), wire
payloads, usage IDs and error *conditions* (what fails, and before or after which
I/O). A name is the contract's name in Go casing. A Go-only exported name is fine
when Go needs a named type for a field, parameter or result.

### Errors

- Return `error` last. SDK code does not panic. A panic in caller code
  (handlers, tools, scorers) is recorded and re-raised when it ran on the
  caller's goroutine, and recovered and returned as an error when the SDK ran
  it on its own goroutine.
- Export `ErrXxx` sentinels for conditions callers branch on, and a struct type
  (`evaluations.APIError`) when they need fields. Wrap with
  `fmt.Errorf("…: %w", err)` so `errors.Is` / `errors.As` work. Callers never
  match error strings.
- Where the other SDKs raise one error class, Go exports sentinels instead.
- Return an error where the other SDKs return a safe fallback only when the
  contract says so. Then the result returned with the error is still safe to
  use: `ResolveGraph` returns a non-nil, disabled `*GraphDefinition`.

### Layout

One module. A core feature may be its own package next to `aiserver` (for
example `skills`, `evaluations`) that imports `aiserver`. Experimental names live
only in an `experimental/<feature>` package (none today; `experimental/shadowrequests`
keeps deprecated wrappers of the core shadow requests until the next major release).
Shared code goes in `internal/`. The tier rules are in Package hierarchy above.

### Naming

MixedCaps with Go initialisms (`AIConfig`, `URL`, `ID`); `AiConfig`,
`ParseAiConfig` and `RegisterAiSdkPackage` are existing exceptions, not a
pattern to copy. Handler constructors are `NewHandler(Options)`; an entry point
the contract names keeps that name (`Graph`, `ClaudeGraph`). An exported name may
repeat its package name when that keeps it aligned with the other SDKs. A name
that would collide with a core type gets a suffix (`AIConfigRef`), never a
different meaning.

### Concurrency

A call that makes or waits on a network request takes `ctx context.Context`
first and honours cancellation. The exception is `skills.LaunchDarklySkillStore`,
which streams in the background from `Start` until `Close`; `WaitForSkills`
takes a timeout. Calls block until done; callers add goroutines. A goroutine
that outlives its call has an owner the caller can stop: `Close`
(`skills.SkillWatcher`, `LaunchDarklySkillStore`) or `aiserver.Shutdown` (shadow
requests, and a `ResolvePrompt` run's background judges). Streams are `iter.Seq2[T, error]` and stop cleanly when the consumer
breaks.

### Options

An `XxxOptions` struct, with zero values meaning the default; a `*XxxOptions`
parameter may be nil for all defaults. Per-call extras on `Config` and `Graph`
runs are `...CallOption` (`WithVariables`, `WithHistory`). Durations are
`time.Duration`. Use a pointer field (`*float64`) only when zero is a valid
explicit value. A closed set is a named type with constants (`GenerationMode`).
A one-of-several argument is a sealed interface (`Dataset`), not `any`.

### Testing

Standard `testing`, table tests, hand-written fakes (`fake_test.go`); no network
(`httptest` for HTTP). Core packages pin their exported names in a surface test
(`surface_test.go`; `shadow_requests_surface_test.go` for the deprecated shadow requests wrappers). CI runs
`go test -race -shuffle=on ./...`, so a test of a once-per-process effect (usage
reporting, the global tracer) must not depend on test order: reset the global
first (`aiserver.Shutdown` clears the usage records and the SDK's tracer provider).

### Docs

Every new exported name gets a doc comment that starts with the name. Each
package has a package comment (in `doc.go` or its main file). A feature or
handler package also has a `README.md` and an `agents.md`. Reuse the other SDKs'
wording for the same concept.

### Dependencies

Standard library first, then `golang.org/x`. A new module needs a row in the
Dependencies table above saying why. A provider SDK is imported only by that
provider's Tier 1 packages, their `internal/*wire` helper and `llms`.

### References

`make lint` (gofmt check and `go vet`), `make test` (`go test -race ./...`),
`make build`, `make vulncheck`.

## Common pitfalls

- **A `NativeTool` on a messages handler, the `langchainagents` agent handler or Bedrock is dropped silently; on a
  LangChain `ToLangGraph` node it is skipped with one `WARN` per tool key per
  process.** Only `claudeagents`, `openaiagents` and `googleadkagents` wire built-ins; elsewhere
  the tool is just not offered. In `googleadkagents` the four built-ins run inside the model, so in a normal run they send no
  `$ld:ai:tool_call`; `claudeagents` and `openaiagents` send it as their rows describe.
- **Tool keys must match the variation's `tools` map exactly.** A handler
  under a differently-cased key is never offered to the model.
- **Prompt, completion and tool content is on spans by default**. Set the handler's `CaptureContent: aiserver.CaptureOff`, or `aiserver.Configure` before the first call, to keep it off spans. Model, usage and status are written either way.
- **Pass the request `ctx`.** Spans, the conversation id and cancellation follow
  it; `context.Background()` detaches the call from the caller's trace.
- **Breaking out of a `Config(...).Stream` loop cancels the run**: it is tracked as a
  failure (`$ld:ai:generation:error`, duration and the tokens spent so far), and the spans
  end ERROR with `error.type` `cancelled`. Drain to the `done` event for a success.
- **One disabled node disables the whole graph** (`ErrGraphDisabled`).

## Commit and PR titles

PRs are squash-merged and the title becomes the commit, which release-please turns into the public changelog.

- Use conventional commits: `feat`, `fix`, `perf`, `revert` show in the changelog; `docs`, `chore`, `refactor`, `test`, `build`, `ci`, `style` are hidden. Add `!` for breaking changes.
- The scope names the package or area (`graph`, `lifecycle`, `evaluations`). Never put a ticket key in the PR title, commit scope or PR body. The branch name carries it (`user/TICKET/description`).
- An experimental feature's scope routes `feat`/`fix`/`perf` to **Experimental** through `changelog-sections` in `release-please-config.json`. No feature is experimental today; shadow requests (`shadow-requests`) are core, so that scope is listed under Features.
- Wrong title after merge? Add a `BEGIN_COMMIT_OVERRIDE` / `END_COMMIT_OVERRIDE` block to the PR body before the release PR merges.

## Releases

release-please bumps every line marked `// x-release-please-version` in the
files listed under `extra-files` in `release-please-config.json`. That covers
the `PackageVersion` constants and the `PackageVersion` snippets in package
`README.md` and `agents.md` files. A new file that shows the version needs the
marker and an `extra-files` entry.

Text the markers do not reach drifts, so check it by hand. The release PR does
not merge until the root `README.md`, every package `README.md`, `AGENTS.md`
and `agents.md`, the examples, the `go get` lines and any maturity banner
(early-development or experimental notes) match the version being released.
Paste the output of both greps in the release PR. The first lists every
`PackageVersion` snippet that is not the released version (it must print
nothing); the second lists maturity banners and version mentions to explain,
one by one (shadow requests is the one experimental package):

```sh
V=$(jq -r '."."' .release-please-manifest.json)
grep -rnE 'PackageVersion *= *"[0-9]+\.[0-9]+\.[0-9]+"' --include='*.md' . | grep -vF "\"$V\""
grep -rnE '[0-9]+\.[0-9]+\.[0-9]+|0\.x|early development|experimental' --include='*.md' . | grep -v CHANGELOG
```
