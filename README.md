# LaunchDarkly AI SDK for Go

LaunchDarkly AI SDK for Go. Manage prompts, models, tools, and agent graphs as AI
Configs, target and roll them out per user, score quality with judges, and track
cost, latency, and errors. Handlers for OpenAI, Anthropic, Bedrock, and LangChain.

```bash
go get github.com/launchdarkly/go-ai-sdk/aiserver
go get github.com/launchdarkly/go-ai-sdk/claudemessages   # plus the handlers you use
```

Requires Go 1.26.

## Layout

| Package | Tier | What it does |
|---|---|---|
| [`aiserver`](aiserver) | 0 | Core client: `Config`, `Graph`, `ResolveGraph`, `ResolvePrompt`, `InspectConfig`, registry, lifecycle, judges, shadow requests, telemetry |
| [`experimental/shadowrequests`](experimental/shadowrequests) | 0 | Deprecated: wrappers over the core shadow requests in `aiserver` |
| [`skills`](skills) | 1 | Agent Skills: skill references on AI Configs, verified content, materialization to disk, delivery store, watcher |
| [`evaluations`](evaluations) | 1 | Evaluations from Code: run a dataset through a handler, score it with judges and scorers, gate CI on the verdict |
| [`claudemessages`](claudemessages) | 1 | Anthropic Messages API handler — `{Anthropic, messages}` |
| [`openaimessages`](openaimessages) | 1 | OpenAI Responses API handler — `{OpenAI, messages}` |
| [`bedrockmessages`](bedrockmessages) | 1 | Amazon Bedrock Converse handler — `{Bedrock, messages}` |
| [`langchainmessages`](langchainmessages) | 1 | LangChain-style handler for any provider — `{*, messages}` |
| [`claudeagents`](claudeagents) | 1 | Anthropic agent handler, skills handler (`NewSkillsHandler`), `ClaudeGraph`, `ToClaudeAgents` — `{Anthropic, agent}` |
| [`openaiagents`](openaiagents) | 1 | OpenAI agent handler, `OpenAIGraph`, `ToOpenAIAgents` — `{OpenAI, agent}` |
| [`bedrockagents`](bedrockagents) | 1 | Bedrock agent handler, `BedrockGraph` — `{Bedrock, agent}` |
| [`langchainagents`](langchainagents) | 1 | LangChain-style agent handler, `LangChainGraph`, `ToLangGraph` — `{*, agent}` |
| [`llms`](llms) | 1 | Chat-model interface and built-in OpenAI / Anthropic / Bedrock / Gemini models for the LangChain handlers |
| [`examples`](examples) | — | Integration entry point |

The nested module [googleadkagents](googleadkagents) (Google ADK handler) has its own version
tags (`googleadkagents/vX.Y.Z`) and is released separately from the root module.

LangChain publishes no official Go SDK. `langchainmessages` and `langchainagents` keep the
LangChain handler contract (the `*` fallback for any provider) on the SDK's own `llms` package
and state-graph runner, with no community port. `claudeagents` runs the
Claude Code built-in tools on the host itself (see its README's security note). Each
package README lists what its Go version does differently.

<!-- experimental-features:start (generated; do not edit by hand) -->
## Experimental features

This SDK has no experimental features.
<!-- experimental-features:end -->

## Quick start

```go
ctx := context.Background()
if _, err := aiserver.InitClient(ctx, aiserver.InitOptions{}); err != nil { // LD_SDK_KEY
	log.Fatal(err)
}
defer aiserver.Shutdown(ctx)
user := ldcontext.New("user-123")

// 1. One handler.
claude, err := claudemessages.NewHandler(claudemessages.Options{})
if err != nil {
	log.Fatal(err)
}
resp, err := aiserver.Config(aiserver.ConfigArgs{Key: "summariser", Handlers: []*aiserver.ProviderHandler{claude}}).
	Invoke(ctx, "What is a feature flag?", user,
		aiserver.WithVariables(map[string]any{"tone": "brief"})) // optional; also WithHistory(msgs)
if errors.Is(err, aiserver.ErrConfigDisabled) {
	// the variation is off: serve a fallback
}
fmt.Println(resp.Text()) // string response, or structured output as JSON

// 2. Several providers: the variation's provider and mode choose.
openai, err := openaimessages.NewHandler(openaimessages.Options{})
if err != nil {
	log.Fatal(err)
}
cfg := aiserver.Config(aiserver.ConfigArgs{Key: "summariser", Handlers: []*aiserver.ProviderHandler{claude, openai}})
for ev, err := range cfg.Stream(ctx, "Hello", user) {
	if err != nil {
		log.Fatal(err)
	}
	if ev.Type == aiserver.EventChunk {
		fmt.Print(ev.Text)
	}
}

// 3. A multi-agent graph.
claudeAgent, err := claudeagents.NewHandler(claudeagents.Options{})
if err != nil {
	log.Fatal(err)
}
openaiAgent, err := openaiagents.NewHandler(openaiagents.Options{})
if err != nil {
	log.Fatal(err)
}
agents := []*aiserver.ProviderHandler{claudeAgent, openaiAgent}
out, err := aiserver.Graph("travel-agent-flow", aiserver.GraphOptions{Handlers: agents}).
	Invoke(ctx, "Plan a week in Lisbon", user)

// 4. A registry: build handlers and tools once, then share them.
registry := aiserver.NewRegistry(aiserver.RegistryEntries{
	Handlers: []*aiserver.ProviderHandler{claude, openai},
	Tools:    map[string]aiserver.ToolHandler{"get-weather": aiserver.ToolFunc(getWeather)},
})
resp, err = aiserver.Config(aiserver.ConfigArgs{Key: "summariser", Registry: registry}).Invoke(ctx, "Hi", user)
out, err = aiserver.Graph("travel-agent-flow", aiserver.GraphOptions{Registry: registry}).Invoke(ctx, "Plan a week in Lisbon", user)
```

A prompt you keep in code gets the same runtime control through
`aiserver.ResolvePrompt`: the code's prompt is the default, LaunchDarkly
decides per request, and you make the provider call yourself inside
`Track` ([details](aiserver/README.md#code-defined-prompts)).

```go
rp, err := aiserver.ResolvePrompt(ctx, aiserver.ResolvePromptArgs{
	Key: "summariser", Context: user, LinkedVariation: "code",
	Prompt: aiserver.Prompt{Text: summariserPrompt}, Model: "gpt-4o", Provider: "OpenAI",
})
resp, err := rp.Track(ctx, question, func(ctx context.Context) (any, error) {
	return callOpenAI(ctx, rp.Model, rp.Prompt.Text, rp.Parameters, question)
})
```

`ResolveGraph` takes the same `GraphOptions.Registry`. Handlers and tools passed
directly on a call take precedence over the registry's.

Failures are sentinel errors for `errors.Is`: `ErrNotInitialized`,
`ErrConfigNotFound`, `ErrConfigDisabled`, `ErrNoHandler`, `ErrGraphDisabled`
(see [aiserver/README.md](aiserver/README.md#errors)).

## Configuration

- **SDK key:** `LD_SDK_KEY`, or `aiserver.InitOptions{SDKKey: ...}`, or bring your
  own client with `aiserver.InitWithClient`.
- **Non-production LaunchDarkly:** `InitOptions{BaseURI, StreamURI, EventsURI}`, or
  the `LD_*_URI` variables below.

An `InitOptions` field that is set wins over its variable. Blank values count as
unset.

| Variable | Required | Description |
|---|---|---|
| `LD_SDK_KEY` | yes, unless `InitOptions.SDKKey` or `InitWithClient` | LaunchDarkly server-side SDK key; also stamped as `launchdarkly.project_id` |
| `LD_BASE_URI` | no | LaunchDarkly polling/base URI for non-production environments |
| `LD_STREAM_URI` | no | LaunchDarkly streaming URI |
| `LD_EVENTS_URI` | no | LaunchDarkly events URI |
| `OTEL_EXPORTER_OTLP_ENDPOINT` | no | OTLP/HTTP trace endpoint (`/v1/traces` is appended); default `https://otel.observability.app.launchdarkly.com` |
| `LD_SERVICE_NAME` | no | `service.name` resource attribute; default `go-sdk` |
| `LD_ENVIRONMENT` | no | `deployment.environment` resource attribute; omitted when unset |
| `LD_ENVIRONMENT_ID` | no | LaunchDarkly environment ID for AI Config Monitoring trace correlation (`environmentId`, `feature_flag.set.id` and `launchdarkly.environment.id`); omitted when unset |
| `LD_PROJECT_KEY` | only for Evaluations from Code | LaunchDarkly project key ([evaluations](evaluations/README.md)) |
| `LD_API_TOKEN` | only for Evaluations from Code | LaunchDarkly API access token ([evaluations](evaluations/README.md)) |
| `LD_API_BASE_URI` | no | Evaluations management API host; default `https://app.launchdarkly.com`; never taken from `LD_BASE_URI` ([evaluations](evaluations/README.md)) |
| `LD_UI_BASE_URI` | no | Host of evaluation run links; default `https://app.launchdarkly.com` ([evaluations](evaluations/README.md)) |

- **Providers:** each handler reads its provider's usual environment
  (`ANTHROPIC_API_KEY`, `OPENAI_API_KEY`, the AWS credential chain /
  `AWS_BEARER_TOKEN_BEDROCK`) unless you inject a client.

## Telemetry

`InitClient` registers a global OpenTelemetry tracer provider: OTLP/HTTP with
gzip to `InitOptions.OTLPEndpoint`, else `OTEL_EXPORTER_OTLP_ENDPOINT`, else
`https://otel.observability.app.launchdarkly.com`; resource attributes `launchdarkly.project_id` (SDK
key), `service.name` (`LD_SERVICE_NAME`, default `go-sdk`) and
`deployment.environment` (`LD_ENVIRONMENT`, when set); W3C propagators; and a span
processor that stamps `gen_ai.conversation.id` from
`aiserver.WithConversationID`. Handler spans carry prompt and completion
content.

## Development

```bash
go mod download   # fetch dependencies
make build        # build every package, including the examples
make test         # go test -race ./...
make lint         # gofmt check + go vet
```

`.env.example` lists the environment variables the SDK and the examples read; the SDK does not load a `.env` file itself, so export them in your shell or with your own tooling.
Contributor and architecture notes are in [AGENTS.md](AGENTS.md).

## License

Apache 2.0. See [LICENSE](LICENSE).

Examples run against a real LaunchDarkly environment — see
[examples/README.md](examples/README.md).
