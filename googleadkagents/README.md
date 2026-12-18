# googleadkagents

LaunchDarkly AI SDK agent handler for Google ADK, built on the
[`google.golang.org/adk/v2`](https://pkg.go.dev/google.golang.org/adk/v2) Go SDK. This
package drives one ADK runner per handler call with an `LlmAgent`, wiring
hook-based telemetry via an ADK plugin.

```sh
go get github.com/launchdarkly/go-ai-sdk/googleadkagents
```

## providesFor

`{Provider: "*", Mode: "agent"}` — wildcard: the handler matches any provider name when no
more specific handler is registered.

## Model resolution

| Provider | Model source |
|---|---|
| empty / Google / Gemini / Vertex / gcp.gemini | Gemini Developer API (or Vertex when `UseVertexAI`); `BackendGeminiAPI` is set explicitly when not Vertex |
| any other | Requires an injected `Options.Model`; no LiteLLM in Go ADK |

## Examples

Single handler with `config()`:

```go
h, err := googleadkagents.NewHandler(googleadkagents.Options{
    APIKey: os.Getenv("GOOGLE_API_KEY"),
})
if err != nil {
    log.Fatal(err)
}
res, err := aiserver.Config(aiserver.ConfigArgs{
    Key:      "my-config",
    Handlers: []*aiserver.ProviderHandler{h},
}).Invoke(ctx, "Hello!", ldCtx)
```

## Telemetry

`gen_ai.system = "google_adk"`. `gen_ai.provider.name` is `gcp.gemini` for
Google/Gemini/Vertex, `aws.bedrock` for Bedrock, else the provider name
lowercased. Tool spans are keyed by the ADK `FunctionCallID`, not by
name+sequence, so concurrent same-name calls do not steal each other's spans.

## Model parameters

`temperature`, `top_p`, `top_k`, `stop_sequences` are forwarded directly.
Max tokens priority: `max_output_tokens` > `max_completion_tokens` > `max_tokens`.
`presence_penalty`, `frequency_penalty`, and `seed` are forwarded.

## outputFormat

The blocking path appends a structured-output instruction to the system prompt
when `config.OutputFormat` is set. The streaming path ignores it, matching
the claudeagents pattern.

In a graph, `OutputSchema` and the prompt-level `WithOutputFormat` hint are
applied only to **terminal nodes** (nodes with no outgoing edges). Transfer
nodes skip both so the model is free to call a `transfer_to_*` tool instead
of being forced into JSON-only output, matching the JavaScript SDK behaviour.

## History seeding

Config messages and runtime history from `ComposePrompt` are seeded on the ADK
session as individual events before the user message, so the model sees the full
multi-turn conversation.

## Graph support

`GoogleAdkGraph` wraps the core model-driven graph runner.
`ToAdkAgents` translates a resolved `*aiserver.GraphDefinition` into one ADK
agent per node with `transfer_to_<target>` tools for edges.

## Nested module

This package is a nested Go module (`googleadkagents/go.mod`) with a
`replace` directive pointing at the parent module during development.
Release-please manages the `googleadkagents/vX.Y.Z` tag prefix.

**Important:** consumers' `go.mod` files ignore `replace` directives from
dependencies, so the `replace` only works for local development. Before
tagging a `googleadkagents/vX.Y.Z` release:

1. Remove the `replace github.com/launchdarkly/go-ai-sdk => ..` directive
   from `googleadkagents/go.mod`.
2. Pin the `require github.com/launchdarkly/go-ai-sdk` line to a real
   published root module tag (e.g. `v0.5.0`), not a pseudo-version.
3. Run `go mod tidy` inside `googleadkagents/` to update `go.sum`.

Until both steps are done, only local checkouts (with `replace`) or
`go.work` workspaces can consume this module. `go get` from an external
project will fail because the root module version does not resolve.
