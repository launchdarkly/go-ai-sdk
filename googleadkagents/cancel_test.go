package googleadkagents

import (
	"context"
	"iter"
	"testing"

	"go.opentelemetry.io/otel/codes"
	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/plugin"
	"google.golang.org/adk/v2/runner"
	"google.golang.org/adk/v2/session"
	"google.golang.org/genai"

	"github.com/launchdarkly/go-ai-sdk/aiserver"
)

// cancelRunner yields events, then blocks on the context, simulating a model
// call that is interrupted by cancellation.
type cancelRunner struct {
	before []*session.Event // yielded before blocking
}

func (c cancelRunner) Run(ctx context.Context, userID, sessionID string, msg *genai.Content, cfg agent.RunConfig, opts ...runner.RunOption) iter.Seq2[*session.Event, error] {
	return func(yield func(*session.Event, error) bool) {
		for _, ev := range c.before {
			if !yield(ev, nil) {
				return
			}
		}
		<-ctx.Done()
		yield(nil, ctx.Err())
	}
}

// TestCancelMidModel verifies that cancelling the context during a model call
// ends the run with an error and marks the root span ERROR.
func TestCancelMidModel(t *testing.T) {
	exp := tracer(t)
	ctx, cancel := context.WithCancel(bg)

	h, err := newHandler(Options{
		Model: newFakeModel("gemini-2.0-flash"),
		RunnerFactory: func(_ context.Context, a agent.Agent, p *plugin.Plugin, _ session.Service) (Runner, error) {
			return cancelRunner{before: []*session.Event{
				llmEvent("partial", true, 1, 1),
			}}, nil
		},
	})
	if err != nil {
		t.Fatal(err)
	}

	// Cancel immediately — the cancelRunner will block until ctx is done.
	cancel()

	_, invokeErr := h.Invoke(ctx, aiserver.HandlerRequest{Config: cfg(nil), UserInput: "hi"})
	if invokeErr == nil {
		t.Fatal("expected error from cancelled context")
	}

	roots := spansByName(exp)[SpanName]
	if len(roots) != 1 {
		t.Fatalf("want 1 root span, got %d", len(roots))
	}
	if roots[0].Status().Code != codes.Error {
		t.Errorf("root status = %v, want Error", roots[0].Status())
	}
}

// TestCancelMidTool uses a cancelRunner to simulate cancellation after the
// model has responded but while the runner is still processing.
func TestCancelMidTool(t *testing.T) {
	exp := tracer(t)
	ctx, cancel := context.WithCancel(bg)

	h, err := newHandler(Options{
		Model: newFakeModel("gemini-2.0-flash"),
		RunnerFactory: func(_ context.Context, a agent.Agent, p *plugin.Plugin, _ session.Service) (Runner, error) {
			return cancelRunner{before: []*session.Event{
				llmEvent("thinking", false, 2, 1),
			}}, nil
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	cancel()
	_, invokeErr := h.Invoke(ctx, aiserver.HandlerRequest{Config: cfg(nil), UserInput: "hi"})
	if invokeErr == nil {
		t.Fatal("expected error")
	}
	roots := spansByName(exp)[SpanName]
	if len(roots) != 1 {
		t.Fatalf("want 1 root, got %d", len(roots))
	}
	if roots[0].Status().Code != codes.Error {
		t.Errorf("root status = %v, want Error", roots[0].Status())
	}
}

// TestStreamAbandonSpanAttributes verifies that breaking out of a streaming
// iterator marks the root span as abandoned with the correct attributes.
func TestStreamAbandonSpanAttributes(t *testing.T) {
	exp := tracer(t)
	m := newFakeModel("gemini-2.0-flash", textResponse("hello world", 5, 3))
	h, herr := newHandler(Options{
		Model:         m,
		RunnerFactory: fakeRunnerFactory(m),
	})
	if herr != nil {
		t.Fatal(herr)
	}

	for range h.Stream(bg, aiserver.HandlerRequest{Config: cfg(nil), UserInput: "hi"}) {
		break
	}

	roots := spansByName(exp)[SpanName]
	if len(roots) != 1 {
		t.Fatalf("want 1 root span, got %d", len(roots))
	}
	a := attrs(roots[0])
	if a["launchdarkly.stream.abandoned"] != "true" {
		t.Errorf("missing launchdarkly.stream.abandoned=true, attrs=%v", a)
	}
}

// cancelableSeqRunner is like seqRunner but fires a cancel function after
// yielding a specified number of events.
type cancelableSeqRunner struct {
	events   []*session.Event
	cancelAt int // cancel context after yielding this many events
	cancel   context.CancelFunc
}

func (c cancelableSeqRunner) Run(ctx context.Context, userID, sessionID string, msg *genai.Content, cfg agent.RunConfig, opts ...runner.RunOption) iter.Seq2[*session.Event, error] {
	return func(yield func(*session.Event, error) bool) {
		for i, ev := range c.events {
			if i == c.cancelAt && c.cancel != nil {
				c.cancel()
			}
			if ctx.Err() != nil {
				yield(nil, ctx.Err())
				return
			}
			if !yield(ev, nil) {
				return
			}
		}
	}
}

// TestCancelAfterFirstEventKeepsUsage verifies that tokens from events
// processed before cancellation are still reflected in the internal run.
func TestCancelAfterFirstEventKeepsUsage(t *testing.T) {
	tracer(t)
	ctx, cancel := context.WithCancel(bg)
	defer cancel()

	hh := &handler{opts: Options{
		Model: newFakeModel("gemini-2.0-flash"),
		RunnerFactory: func(_ context.Context, a agent.Agent, p *plugin.Plugin, _ session.Service) (Runner, error) {
			return cancelableSeqRunner{
				events: []*session.Event{
					llmEvent("first", false, 7, 3),
					llmEvent("second", false, 10, 5),
				},
				cancelAt: 1,
				cancel:   cancel,
			}, nil
		},
	}}

	_, usage, _, runErr := hh.run(ctx, aiserver.HandlerRequest{Config: cfg(nil), UserInput: "hi"}, nil)
	if runErr == nil {
		t.Fatal("expected error from cancelled context")
	}
	// The first event's usage (7 input, 3 output) should be accumulated.
	if usage.input != 7 || usage.output != 3 {
		t.Errorf("usage = {input:%d output:%d}, want input=7 output=3 from pre-cancel events", usage.input, usage.output)
	}
}
