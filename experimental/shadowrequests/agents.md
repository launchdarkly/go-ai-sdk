# shadowrequests — contributor and agent guide

Deprecated. Shadow requests are core (`aiserver/shadow.go`; see
[aiserver/agents.md](../../aiserver/agents.md)). This package only keeps its names as thin
wrappers over `aiserver` until the next major release, then it is deleted.

`shadow_requests.go` holds every name, each with a `// Deprecated:` paragraph. `ShadowTask`,
`ShadowResult` and `ShadowVariables` are type aliases of the `aiserver` types. `ShadowConfig`
returns a `ShadowAIConfig` over `aiserver.Config(args)`, with `Timeout` mapped to
`ConfigArgs.ShadowTimeout`; with `OnTask` it sets `ConfigArgs.SkipShadows` and hands each
`ShadowTasks` entry to `OnTask` (panics recovered and logged), then clears `ShadowTasks`.
`RunShadow` calls `aiserver.RunShadow` and returns its result by value. No wrapper reports a usage
ID of its own, so only the core IDs are sent. Add no behaviour here.

Tests: `shadow_requests_test.go` covers only what the wrappers add (`ShadowOptions`, `OnTask`,
the by-value `RunShadow`, and that a wrapper call matches `aiserver.Config`), and
`shadow_requests_surface_test.go` pins the deprecated surface. The feature's behaviour is tested in
`aiserver` against `Config` directly: `shadow_test.go`, `shadow_config_test.go`,
`shadow_judges_test.go` and `shadow_event_keys_test.go`.

Check: `go vet ./... && go test -race ./aiserver/ ./experimental/shadowrequests/`.
