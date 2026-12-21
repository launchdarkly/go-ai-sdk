package kitbase

import (
	"context"

	"go.opentelemetry.io/otel/attribute"
	sdktrace "go.opentelemetry.io/otel/sdk/trace"
)

// AdkScope is the instrumentation scope Google ADK's own tracer uses.
const AdkScope = "gcp.vertex.agent"

type suppressKey struct{}

// dropAttr tags a span the filter will not forward to its exporter.
const dropAttr = attribute.Key("launchdarkly.internal.drop")

// SuppressScope marks ctx so spans of the given instrumentation scope started
// beneath it are dropped by a ScopeFilter. Spans of that scope started outside
// the marked context (a caller's own ADK agents) are untouched.
func SuppressScope(ctx context.Context, scope string) context.Context {
	return context.WithValue(ctx, suppressKey{}, scope)
}

type scopeFilter struct{ inner sdktrace.SpanProcessor }

// NewScopeFilter wraps inner so spans under a SuppressScope context whose
// instrumentation scope matches are never forwarded to inner's OnEnd.
// It must wrap the exporting processor.
func NewScopeFilter(inner sdktrace.SpanProcessor) sdktrace.SpanProcessor {
	return scopeFilter{inner: inner}
}

func (f scopeFilter) OnStart(ctx context.Context, s sdktrace.ReadWriteSpan) {
	if scope, _ := ctx.Value(suppressKey{}).(string); scope != "" && s.InstrumentationScope().Name == scope {
		s.SetAttributes(dropAttr.Bool(true))
	}
	f.inner.OnStart(ctx, s)
}

func (f scopeFilter) OnEnd(s sdktrace.ReadOnlySpan) {
	for _, a := range s.Attributes() {
		if a.Key == dropAttr && a.Value.AsBool() {
			return
		}
	}
	f.inner.OnEnd(s)
}

func (f scopeFilter) Shutdown(ctx context.Context) error   { return f.inner.Shutdown(ctx) }
func (f scopeFilter) ForceFlush(ctx context.Context) error { return f.inner.ForceFlush(ctx) }
