# googleadkagents: agent guide

## Role and tier

Nested-module handler package. `providesFor` is `{Provider: "*", Mode: "agent"}`. It wraps
the Google ADK Go SDK (`google.golang.org/adk/v2`) with a package-local handler that creates
an ADK `LlmAgent` and `Runner` per call.

## File map

| File | Responsibility |
| --- | --- |
| `handler.go` | Package doc, constants, sentinel errors, `Options`, `NewHandler`, `GoogleAdkAgents`, tool building, model resolution, the blocking and streaming entry points. |
| `telemetry.go` | ADK plugin callbacks: `BeforeModel`, `AfterModel`, `BeforeTool`, `AfterTool`, `OnModelError`, `OnToolError`. Tracks `NativeTool` calls. |
| `graph.go` | `GoogleAdkGraph`, `ToAdkAgents` / `NativeGraph`, transfer tools, `sanitizeName`. |
| `fake_test.go` | `fakeModel`, `fakeRunnerFactory`, `fakeLD`, span exporter helpers. |
| `handler_test.go` | Handler, streaming, abandon, provider validation, usage-report tests. |
| `graph_test.go` | Graph wrapper and native adapter tests. |

## NativeTool

An `*aiserver.NativeTool` in `ToolHandlers` is looked up as an ADK built-in export.
The handler wires only the four model-side built-ins (`google_search`, `google_maps`, `url_context`,
`enterprise_web_search`). Any other name, including ADK's function-style built-ins such as `exit_loop` and
`load_memory`, is skipped with one log warning per tool key per process; graph runs warn too, through the same
`buildTools` and the same per-key once-map. The four run inside the model, so in a normal run no tool callback
fires and no `$ld:ai:tool_call` event or `execute_tool` span is produced for them. `beforeTool` sends the event
for a tool that arrives through ADK's function-call path under a registered `NativeTool`'s name or key. If a
model calls one of the four as a function anyway, ADK answers with a tool-not-found error, but the callback
still fires, so the event is sent.

## Module layout

This package lives in its own `go.mod` (nested module) so the root module does
not depend on `google.golang.org/adk/v2`. The root `go.mod` must NOT
require or import `googleadkagents`.

The package imports `internal/kitbase` from the root module (the ADK scope filter
and span helpers), so it needs a root release that contains them.

## Release steps

This module is not released yet and is not part of the release-please setup. It is released in a
follow-up after the root release, which adds it to release-please.
Consumers' `go.mod` files ignore `replace` directives from dependencies, so before
tagging a `googleadkagents/vX.Y.Z` release:

1. Remove the `replace github.com/launchdarkly/go-ai-sdk => ..` directive
   from `googleadkagents/go.mod`.
2. Pin the `require github.com/launchdarkly/go-ai-sdk` line to a published
   root module tag that contains the code this package uses, not a pseudo-version.
3. Run `go mod tidy` inside `googleadkagents/` to update `go.sum`.

## Behaviour notes

- ADK spans (scope `gcp.vertex.agent`) are dropped inside handler runs and graph nodes by the
  filter that `aiserver` installs on the tracer provider; the handler marks the run context with
  `kitbase.SuppressScope`.
- Usage: input = prompt + tool-use prompt tokens; output = candidates + thinking tokens; total = input + output.
- Backend: the handler always sets the genai backend explicitly; Vertex only through `Options.UseVertexAI`.
- Graph handoff: the first transfer call of a node run decides the next node: the earliest model turn, then the
  call earliest in that response; later transfers are ignored (`handoff` in `graph.go`).
