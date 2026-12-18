# openaimessages: agent guide

## Role and tier

Tier 1 handler package. `providesFor` is `{Provider: "OpenAI", Mode: "messages"}`. It wraps the
OpenAI Responses API (`client.Responses.New` / `NewStreaming`) from `github.com/openai/openai-go/v3`.

## File map

| File | Responsibility |
| --- | --- |
| `handler.go` | Factory, convenience wrapper, prompt/tool mapping, the tool loop, streaming, and span calls. |
| `handler_test.go` | Spec tests against an `httptest` OpenAI server and an in-memory span exporter. |
| `fake_ld_test.go` | In-memory LaunchDarkly client that serves one variation and records track calls. |
| `README.md` | User-facing install, examples, environment, and API reference. |
| `agents.md` | This file. |

Shared Responses API mapping (input items, tool params, usage, finish reasons, streamed turn)
lives in `internal/openaiwire`, also used by `openaiagents`.

## Public exports

```go
const PackageName, PackageVersion, SpanName
var ErrMaxSteps error
type Options struct{ Client *openai.Client; APIKey string; MaxRetries *int; CaptureContent aiserver.ContentCapture }
func NewHandler(Options) (*aiserver.ProviderHandler, error)
type InvokeOptions struct{ ToolHandlers; Registry; SkipJudges; SkipShadows; ShadowTimeout; Variables; Handler Options }
func OpenAIMessages(ctx, configKey, userInput string, userCtx ldcontext.Context, *InvokeOptions) (aiserver.ProviderResponse, error)
```

`Options.MaxRetries` is the retry count on the client `NewHandler` builds (`option.WithMaxRetries`); nil keeps the SDK default, 0 means one attempt. `NewHandler` and the convenience function refuse a negative count, or `MaxRetries` with `Client`, with an error naming `MaxRetries`.

`Options.CaptureContent` gates prompt, completion, tool and judge-explanation content on spans:
`aiserver.CaptureDefault` (the zero value) follows `aiserver.Configure`, else on;
`aiserver.CaptureOn` and `aiserver.CaptureOff` force it on or off. Model, usage, status and
`gen_ai.tool.name` are written either way.

`init()` calls `handlerkit.RegisterAiSdkPackage(PackageName, PackageVersion)`.

## Implementation details

The handler receives `aiserver.HandlerRequest{Config, UserInput, ToolHandlers, Variables, History}`.

- **`Config`**: `handlerkit.ComposePrompt(req, ModeMessages)` builds the system prompt and turns
  (messages win over instructions; prompt and history rules live there). `Model.Name` is the request
  model. `Tools` is filtered by `handlerkit.CallableTools`. `OutputFormat` becomes `text.format` on
  the first blocking call. Allowlisted `Model.Parameters` go out as extra JSON fields.
- **`UserInput`**: appended by `handlerkit.ComposePrompt`; never absent, `""` when empty.
- **`ToolHandlers`**: only `ToolFunc` values are offered and executed. A model call for a tool that
  was not offered fails the run; the raw map is never consulted for it.
- **`Variables`**: template values for `ParseTemplate`, plus the `__ld` / `ldContext` entries that
  `handlerkit.StartHandlerRun` writes onto the root span.
- **`History`**: spliced by `handlerkit.ComposePrompt`; `toInput` maps image blocks to `input_image`.

Tool loop: each provider turn gets a `chat <model>` span, each tool call an `execute_tool <name>`
span, all direct children of the `invoke_agent` root. Follow-ups send only the
`function_call_output` items with `previous_response_id`. Blocking output is the final response's
`output_text`; streaming `done.output` is the concatenation of every streamed delta.

## OTel setup

Handler packages emit spans through the global tracer provider and do not configure OTel. The
provider is installed by `aiserver.InitClient` / `aiserver.InitWithClient` (OTLP over HTTP via
`InitOptions.OTLPEndpoint`). The OTel SDK is already a dependency of `aiserver`; there is no extra
to install. See the core client's [aiserver/agents.md](../aiserver/agents.md) for endpoint configuration.

## `InitClient()`: when to call it

Lazy initialization is the default: `aiserver.Config(...).Invoke` initializes the client from
`LD_SDK_KEY` on first use. Call `aiserver.InitClient` explicitly for custom options (base URIs,
OTLP endpoint, service name), call `aiserver.InitWithClient` to bring your own LaunchDarkly client
(BYOC, including edge runtimes), or call it at startup to pre-warm the connection.

## Dependencies

| Dependency | Why |
| --- | --- |
| `github.com/launchdarkly/go-ai-sdk/aiserver` | Handler contract, prompt composition, span kit, usage reporting. |
| `github.com/launchdarkly/go-ai-sdk/internal/openaiwire` | Responses API mapping shared with `openaiagents`. |
| `github.com/openai/openai-go/v3` | Responses API client and types. |
| `github.com/launchdarkly/go-sdk-common/v3` | `ldcontext.Context` for the convenience wrapper. |

## Common pitfalls

- **Return cached tokens as `cache_read_input_tokens` and take them out of `input_tokens`.** OpenAI's
  input count includes them; `kitbase.HandlerUsage` does the subtraction. Returning the inclusive
  input and the cache key together makes `handlerkit.ParseUsage` count the cache twice.
- **Follow-up turns rely on `previous_response_id`** for the conversation; `tools` and
  `text.format` are re-sent each turn because the Responses API does not carry them over.
  `store` in `model.parameters`, including `store: false`, is not forwarded; the handler never
  sets `store`.
- **Streaming ignores `outputFormat`.** A streamed structured-output config returns free text.
- **Tool results are strings.** Non-string results are JSON-encoded (`aiserver.ToolResultString`);
  a tool returning a struct without JSON tags sends Go field names to the model.
