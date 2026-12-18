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
If the name does not match any known ADK built-in, the tool is skipped with one log
warning. `Track()` fires when the tool is invoked through the `BeforeToolCallback`.

## Module layout

This package lives in its own `go.mod` (nested module) so the root module does
not depend on `google.golang.org/adk/v2`. The root `go.mod` must NOT
require or import `googleadkagents`.
