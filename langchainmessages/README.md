# langchainmessages

LangChain messages handler for the LaunchDarkly AI SDK for Go, built on the SDK's own
[`llms`](../llms) package. LangChain publishes no official Go SDK, so this package does not
depend on a community port. One handler serves any provider: it picks a built-in `llms` model
from the AI Config's `provider.name`, or uses the model you inject.

```bash
go get github.com/launchdarkly/go-ai-sdk/langchainmessages
```

## providesFor

The handler's `ProvidesFor` field is `{Provider: "*", Mode: "messages"}`. The `*` wildcard makes this the fallback
handler for any variation whose `_ldMeta.mode` is `messages` (or absent): the router picks it
when no handler names the variation's `provider.name` exactly. Put it last in a handler list
so exact-provider handlers win.

To scope the wildcard to some providers, set `Options.Providers`, for example `[]string{"Bedrock"}`. The
handler then serves only variations whose `provider.name` is in the list (compared exactly), so two
scoped handlers of this package, one per provider, can be registered together. An exact-provider
handler still wins, and among wildcards the shortest list that names the provider wins. `NewHandler`
and `LangChainMessages` (through `InvokeOptions.Handler`) return an error wrapping `aiserver.ErrInvalidProviders` for an empty list, a blank name or a name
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
	"github.com/launchdarkly/go-ai-sdk/langchainmessages"
)

func main() {
	ctx := context.Background()
	defer aiserver.Shutdown(ctx)
	resp, err := langchainmessages.LangChainMessages(ctx, "my-config", "What's the weather?",
		ldcontext.New("user-1"), &langchainmessages.InvokeOptions{
			Variables: map[string]any{"city": "Paris"},
			ToolHandlers: map[string]aiserver.ToolHandler{
				"get_weather": aiserver.ToolFunc(func(ctx context.Context, args map[string]any) (any, error) {
					return "sunny in " + fmt.Sprint(args["city"]), nil
				}),
			},
		})
	if err != nil {
		panic(err)
	}
	fmt.Println(resp.Response)
}
```

Single handler with `aiserver.Config`, an injected model, and streaming:

```go
import "github.com/launchdarkly/go-ai-sdk/llms"

llm, err := llms.NewOpenAI(llms.OpenAIOptions{Model: "gpt-4o"}) // reads OPENAI_API_KEY
if err != nil {
	return err
}
h, err := langchainmessages.NewHandler(langchainmessages.Options{Model: llm})
if err != nil {
	return err
}
cfg := aiserver.Config(aiserver.ConfigArgs{Key: "my-config", Handlers: []*aiserver.ProviderHandler{h}})
for ev, err := range cfg.Stream(ctx, "Hello", ldcontext.New("user-1")) {
	if err != nil {
		return err
	}
	fmt.Print(ev.Text)
}
```

Multi-handler: exact-provider handlers first, LangChain as the `*` fallback:

```go
import "github.com/launchdarkly/go-ai-sdk/claudemessages"

claude, err := claudemessages.NewHandler(claudemessages.Options{}) // Anthropic/messages
if err != nil {
	return err
}
lc, err := langchainmessages.NewHandler(langchainmessages.Options{}) // */messages: OpenAI, Bedrock, Gemini, ...
if err != nil {
	return err
}
cfg := aiserver.Config(aiserver.ConfigArgs{Key: "my-config", Handlers: []*aiserver.ProviderHandler{claude, lc}})
resp, err := cfg.Invoke(ctx, "Hello", ldcontext.New("user-1"))
```

Build the model per request from the evaluated config:

```go
h, err := langchainmessages.NewHandler(langchainmessages.Options{
	ModelFactory: func(c aiserver.AiConfig) (llms.Model, error) {
		return llms.NewAnthropic(llms.AnthropicOptions{Model: c.Model.Name, APIKey: key})
	},
})
if err != nil {
	return err
}
```

Any type with `GenerateContent(ctx, []llms.MessageContent, ...llms.CallOption)` is a model. The
`llms` names follow `github.com/tmc/langchaingo/llms`, so an existing langchaingo model can be
wrapped in a short adapter that converts the messages and options.

## Model selection

| `Options` | Model used |
|---|---|
| `Model` set | that `llms.Model` for every call |
| `ModelFactory` set | `ModelFactory(config)` per call |
| neither | built from lowercased `provider.name`: `anthropic` → `llms.NewAnthropic` (Messages API), `bedrock` → `llms.NewBedrock` (Converse API; model id prefixed with `model.region`), `gemini` → `llms.NewGemini` (Gemini API `generateContent`), anything else → `llms.NewOpenAI` (Chat Completions, so any OpenAI-compatible endpoint works through `OPENAI_BASE_URL`) |

`config.model.parameters` maps to `llms` call options: `max_tokens`,
`temperature`, `top_p`, `top_k`, `seed`, `frequency_penalty`, `presence_penalty`,
`stop`/`stop_sequences`. Keys are read in snake_case only: a camelCase spelling such as
`maxTokens` is dropped. An explicit `0` is sent, not dropped; an unset
value is left to the provider's default. Bedrock sends `top_k` to Anthropic models only, as
an additional model request field. `config.model.custom` is never read.

The Gemini route also reads `max_output_tokens` (it wins over `max_tokens`), `thinking_level`
(`minimal`, `low`, `medium`, `high` or `xhigh`, any case, sent upper case; it wins over
`thinking_budget`), `thinking_budget` (a whole number: `-1` dynamic, `0` off) and `media_resolution`
(`MEDIA_RESOLUTION_LOW`, `_MEDIUM` or `_HIGH`). A value outside a key's set is dropped, and a nested
`thinking_config` or `include_thoughts` is never read. The other routes ignore these keys.

## Environment variables

| Variable | Read by | Required |
|---|---|---|
| `LD_SDK_KEY` | `aiserver` lazy init | Required unless you call `aiserver.InitWithClient` |
| `ANTHROPIC_API_KEY` | built-in Anthropic model | Required for `provider.name = Anthropic` without an injected model |
| `OPENAI_API_KEY` | built-in OpenAI model | Required for OpenAI / fallback providers without an injected model |
| `GOOGLE_API_KEY` (or `GEMINI_API_KEY`) | built-in Gemini model | Required for `provider.name = Gemini` without an injected model |
| `GOOGLE_GEMINI_BASE_URL` | built-in Gemini model | Optional: Gemini API endpoint |
| `OPENAI_BASE_URL` / `OPENAI_API_BASE` | built-in OpenAI model | Optional: OpenAI-compatible endpoint (`OPENAI_API_BASE` applies only when `OPENAI_BASE_URL` is unset) |
| `OPENAI_ORGANIZATION` | built-in OpenAI model | Optional |
| `OPENAI_MODEL` | built-in OpenAI model | Optional: model when the config names none (default `gpt-4o`) |
| AWS credential chain (`AWS_REGION`, `AWS_PROFILE`, `AWS_ACCESS_KEY_ID`, ...) | built-in Bedrock model | Required for `provider.name = Bedrock` without an injected model |

The handler package reads no environment variables itself; the built-in `llms` models and the
core client do.

## API reference

```go
const PackageName = "github.com/launchdarkly/go-ai-sdk/langchainmessages"
const PackageVersion = "0.1.0"
const SpanName = "invoke_agent" // root span, blocking and streaming
var ErrMaxSteps, ErrNoToolHandler, ErrEmptyResponse error

type ModelFactory func(cfg aiserver.AiConfig) (llms.Model, error)
type Options struct {
	Model          llms.Model
	ModelFactory   ModelFactory
	MaxRetries     *int // retries on the built-in model; nil = SDK default; refused with Model, ModelFactory or < 0
	CaptureContent aiserver.ContentCapture // CaptureDefault follows aiserver.Configure, else on
	Providers      []string // scopes the wildcard to these provider names; nil = any provider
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
func LangChainMessages(ctx context.Context, configKey, userInput string, userCtx ldcontext.Context, opts *InvokeOptions) (aiserver.ProviderResponse, error)
```

`LangChainMessages` runs the config's sampled shadow requests in the background, each bounded by `ShadowTimeout` (zero means 30 seconds; a negative value is an error). It passes only its own handler, which serves every provider in messages mode, so a shadow in agent mode runs only if `Registry` has a handler for it, and is otherwise skipped with a debug log.

`config.outputFormat` (blocking only): with no callable tools the model runs in JSON mode with
the schema in the system prompt (built-in OpenAI models also bind a `json_schema`
`response_format`, and the built-in Gemini model a `responseJsonSchema`) and `Invoke` returns the decoded JSON value. With tools, OpenAI providers
keep JSON mode on every turn and return the string for the client to parse; other providers
run the tool loop without enforcement. Streaming ignores `outputFormat`.
