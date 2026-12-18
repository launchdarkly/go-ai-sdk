// Package shadowrequests is the former home of shadow requests for the
// LaunchDarkly AI SDK for Go.
//
// Deprecated: Shadow requests are in core. aiserver.Config runs them, with
// ConfigArgs.SkipShadows, ConfigArgs.ShadowTimeout,
// ProviderResponse.ShadowTasks and aiserver.RunShadow. Every name here is a
// thin wrapper over aiserver, kept until the next major release.
package shadowrequests
