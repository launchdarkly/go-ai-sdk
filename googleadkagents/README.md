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
| empty / Google / Gemini / Vertex / gcp.gemini | Gemini Developer API (or Vertex when `UseVertexAI`) |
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
lowercased.

## Graph support

`GoogleAdkGraph` wraps the core model-driven graph runner.
`ToAdkAgents` translates a resolved `*aiserver.GraphDefinition` into one ADK
agent per node with `transfer_to_<target>` tools for edges.

## Nested module

This package is a nested Go module (`go/googleadkagents/go.mod`) with a
`replace` directive pointing at the parent `go/` module. This is by design
per A.30 — the monorepo publishes the parent module; release tags for this
sub-module are TBD.
