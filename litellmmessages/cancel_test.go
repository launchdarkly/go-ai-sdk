package litellmmessages

import (
	"testing"

	"go.opentelemetry.io/otel/codes"

	"github.com/launchdarkly/go-ai-sdk/aiserver"
)

// A consumer that panics in its loop body on a direct Stream call (outside
// Config) abandons the run: every span ends as a cancelled, abandoned one, not
// as a handler panic.
func TestDirectStreamConsumerPanicAbandons(t *testing.T) {
	h, _, exp := setup(t, "HOLD")
	func() {
		defer func() {
			if recover() == nil {
				t.Error("the consumer's panic was swallowed")
			}
		}()
		for ev, err := range h.Stream(bg, req(cfg("m", "X", nil), "q")) {
			if err == nil && ev.Type == aiserver.EventChunk {
				panic("consumer bug")
			}
		}
	}()
	spans := exp.GetSpans().Snapshots()
	if len(spansByName(exp)[SpanName]) != 1 {
		t.Fatalf("root spans = %d, want 1", len(spansByName(exp)[SpanName]))
	}
	for _, s := range spans {
		a := attrs(s)
		if s.Status().Code != codes.Error || a["error.type"] != "cancelled" || a["launchdarkly.run.cancelled"] != "true" || a["launchdarkly.stream.abandoned"] != "true" {
			t.Errorf("%s = %v %v, want an abandonment (ERROR cancelled)", s.Name(), s.Status(), a)
		}
	}
}
