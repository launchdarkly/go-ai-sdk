# shadowrequests (deprecated)

Shadow requests are part of the core client now: `aiserver.Config` runs them, and
`aiserver.RunShadow` runs a deferred one. See
[Shadow requests in the aiserver README](../../aiserver/README.md#shadow-requests).

This package (`github.com/launchdarkly/go-ai-sdk/experimental/shadowrequests`) keeps its names as
deprecated wrappers over `aiserver` until the next major release:

| Deprecated name | Use instead |
| --- | --- |
| `ShadowConfig(args, ShadowOptions{})` | `aiserver.Config(args)`, which runs shadows itself |
| `ShadowOptions.Timeout` | `aiserver.ConfigArgs.ShadowTimeout` |
| `ShadowOptions.OnTask` | `aiserver.ConfigArgs.SkipShadows` and `ProviderResponse.ShadowTasks` (or the stream done event's `ShadowTasks`) |
| `ShadowAIConfig` | `*aiserver.AIConfig` |
| `RunShadow(ctx, task, handlers) ShadowResult` | `aiserver.RunShadow(ctx, task, handlers) (*ShadowResult, error)` |
| `ShadowTask`, `ShadowResult`, `ShadowVariables` | The `aiserver` types of the same names (these are type aliases) |

`ShadowConfig` calls `aiserver.Config` with the same arguments and `Timeout` as `ShadowTimeout`.
With `OnTask` it sets `SkipShadows` and passes each returned task to `OnTask` before `Invoke`
returns (or before `Stream` yields its done event), then removes the tasks from the result, so
its results match what it returned before. A panic in `OnTask` is logged. The wrappers report the
core usage IDs only: `client.config.invoke`, `client.config.stream` and `client.runShadow`.
