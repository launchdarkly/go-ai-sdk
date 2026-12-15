package aiserver

import (
	"context"
	"errors"
	"fmt"
	"iter"
	"testing"
	"time"

	"go.opentelemetry.io/otel/codes"
	"go.opentelemetry.io/otel/sdk/trace/tracetest"

	"github.com/launchdarkly/go-ai-sdk/internal/kitbase"
)

func oneNode() map[string]any {
	return map[string]any{
		"g":         map[string]any{"root": "root-node", "edges": map[string]any{}},
		"root-node": nodeCfg("root work"),
	}
}

func graphOutcomes(f *fakeLD) (failure, success int) {
	return len(f.events("$ld:ai:graph:invocation_failure")), len(f.events("$ld:ai:graph:invocation_success"))
}

func graphAttrs(t *testing.T, exp *tracetest.InMemoryExporter) (codes.Code, string, bool) {
	t.Helper()
	s := graphSpan(t, exp)
	a := attrs(s)
	return s.Status.Code, a["error.type"].AsString(), a["launchdarkly.run.cancelled"].AsBool()
}

// A graph node follows the Config rules: a node the caller stops reading,
// a cancelled node, and a node that fails after reporting usage each send
// the node's generation:error, duration and spent tokens, with its spans
// labelled. At graph level each is a failed run: invocation_failure once,
// and a cancelled or abandoned run's graph span labelled cancelled.
func TestGraphNodeFailureRules(t *testing.T) {
	t.Run("deadline exceeded", func(t *testing.T) {
		f := withFake(t, oneNode())
		exp := withSpans(t)
		ctx, cancel := context.WithTimeout(bg, 20*time.Millisecond)
		defer cancel()
		h := kitTestHandler(ModeAgent, firstTurn, kitStep{wait: true})
		var gotErr error
		for _, err := range Graph("g", GraphOptions{Handlers: []*ProviderHandler{h}}).Stream(ctx, "q", userCtx) {
			if err != nil {
				gotErr = err
			}
		}
		if !errors.Is(gotErr, context.DeadlineExceeded) {
			t.Fatalf("err = %v, want context.DeadlineExceeded", gotErr)
		}
		if fail, ok := graphOutcomes(f); fail != 1 || ok != 0 {
			t.Errorf("graph outcomes failure=%d success=%d, want one failure", fail, ok)
		}
		if code, typ, cancelled := graphAttrs(t, exp); code != codes.Error || typ != errorTypeCancelled || !cancelled {
			t.Errorf("graph span = %v %q cancelled=%v, want ERROR cancelled", code, typ, cancelled)
		}
	})
	t.Run("consumer stops reading", func(t *testing.T) {
		f := withFake(t, oneNode())
		exp := withSpans(t)
		h := kitTestHandler(ModeAgent, firstTurn, kitStep{usage: kitbase.SpanUsage{Input: 7, Output: 7}, text: "b"})
		for ev := range Graph("g", GraphOptions{Handlers: []*ProviderHandler{h}}).Stream(bg, "q", userCtx) {
			if ev.Type == EventChunk {
				break
			}
		}
		wantFailure(t, f, 5, 3, 2)
		wantCancelledSpans(t, exp, 3, 2)
		if fail, ok := graphOutcomes(f); fail != 1 || ok != 0 {
			t.Errorf("graph outcomes failure=%d success=%d, want one failure for an abandoned run", fail, ok)
		}
		if s := graphSpan(t, exp); s.Status.Code != codes.Error || !spanAbandoned(s) {
			t.Errorf("graph span = %v abandoned=%v, want ERROR abandoned", s.Status.Code, spanAbandoned(s))
		}
		if code, typ, cancelled := graphAttrs(t, exp); code != codes.Error || typ != errorTypeCancelled || !cancelled {
			t.Errorf("graph span = %v %q cancelled=%v, want ERROR cancelled", code, typ, cancelled)
		}
	})
	t.Run("cancelled context", func(t *testing.T) {
		f := withFake(t, oneNode())
		exp := withSpans(t)
		ctx, cancel := context.WithCancel(bg)
		defer cancel()
		time.AfterFunc(20*time.Millisecond, cancel)
		h := kitTestHandler(ModeAgent, firstTurn, kitStep{wait: true})
		_, err := Graph("g", GraphOptions{Handlers: []*ProviderHandler{h}}).Invoke(ctx, "q", userCtx)
		if !errors.Is(err, context.Canceled) {
			t.Fatalf("err = %v, want context.Canceled", err)
		}
		wantFailure(t, f, 5, 3, 2)
		wantCancelledSpans(t, exp, 3, 2)
		if fail, _ := graphOutcomes(f); fail != 1 {
			t.Errorf("invocation_failure tracked %d times, want 1", fail)
		}
		if code, typ, cancelled := graphAttrs(t, exp); code != codes.Error || typ != errorTypeCancelled || !cancelled {
			t.Errorf("graph span = %v %q cancelled=%v, want ERROR cancelled", code, typ, cancelled)
		}
	})
	t.Run("fails after reporting usage", func(t *testing.T) {
		f := withFake(t, oneNode())
		exp := withSpans(t)
		provider := fmt.Errorf("second turn: %w", &testAPIError{status: 429})
		h := kitTestHandler(ModeAgent, firstTurn, kitStep{err: provider})
		if _, err := Graph("g", GraphOptions{Handlers: []*ProviderHandler{h}}).Invoke(bg, "q", userCtx); !errors.Is(err, provider) {
			t.Fatalf("err = %v, want the provider error", err)
		}
		wantFailure(t, f, 5, 3, 2)
		if fail, ok := graphOutcomes(f); fail != 1 || ok != 0 {
			t.Errorf("graph outcomes failure=%d success=%d, want one failure", fail, ok)
		}
		if a := attrs(rootSpan(t, exp)); a["error.type"].AsString() != "testAPIError" || a["http.response.status_code"].AsInt64() != 429 {
			t.Errorf("node root error.type=%q status=%v", a["error.type"].AsString(), a["http.response.status_code"])
		}
		if code, typ, _ := graphAttrs(t, exp); code != codes.Error || typ != "testAPIError" {
			t.Errorf("graph span = %v %q, want ERROR testAPIError", code, typ)
		}
	})
}

// In a two-node graph whose second node fails after a reported turn, the
// first node keeps its success and sends no failure, the second sends its
// own failure with the tokens it spent, and the run fails once.
func TestGraphEarlierNodeKeepsItsSuccess(t *testing.T) {
	f := withFake(t, twoNode(nil))
	exp := withSpans(t)
	ok := kitTestHandler(ModeAgent, firstTurn)
	failing := kitTestHandler(ModeAgent, firstTurn, kitStep{err: &testAPIError{status: 500}})
	pick := func(req HandlerRequest) *ProviderHandler {
		if req.Config.Instructions == "leaf work" {
			return failing
		}
		return ok
	}
	h := &ProviderHandler{ProvidesFor: ok.ProvidesFor,
		Invoke: func(ctx context.Context, req HandlerRequest) (HandlerResult, error) {
			return pick(req).Invoke(ctx, req)
		},
		Stream: func(ctx context.Context, req HandlerRequest) iter.Seq2[HandlerStreamEvent, error] {
			return pick(req).Stream(ctx, req)
		},
	}
	if _, err := Graph("g", GraphOptions{Handlers: []*ProviderHandler{h}}).Invoke(bg, "q", userCtx); err == nil {
		t.Fatal("want the leaf node's error")
	}
	byNode := func(ev, node string) []trackCall {
		var out []trackCall
		for _, e := range f.events(ev) {
			if e.Data["configKey"] == node {
				out = append(out, e)
			}
		}
		return out
	}
	if n, e := len(byNode("$ld:ai:generation:success", "root-node")), len(byNode("$ld:ai:generation:error", "root-node")); n != 1 || e != 0 {
		t.Errorf("root-node success=%d error=%d, want 1 and 0", n, e)
	}
	if n, e := len(byNode("$ld:ai:generation:success", "leaf-node")), len(byNode("$ld:ai:generation:error", "leaf-node")); n != 0 || e != 1 {
		t.Errorf("leaf-node success=%d error=%d, want 0 and 1", n, e)
	}
	if got := byNode("$ld:ai:tokens:total", "leaf-node"); len(got) != 1 || got[0].Metric != 5 {
		t.Errorf("leaf-node tokens:total = %v, want one event of 5", got)
	}
	if fail, succ := graphOutcomes(f); fail != 1 || succ != 0 {
		t.Errorf("graph outcomes failure=%d success=%d, want one failure", fail, succ)
	}
	var okRoots, errRoots int
	for _, s := range exp.GetSpans() {
		if s.Name != "invoke_agent" {
			continue
		}
		switch s.Status.Code {
		case codes.Ok:
			okRoots++
		case codes.Error:
			errRoots++
		}
	}
	if okRoots != 1 || errRoots != 1 {
		t.Errorf("node roots ok=%d error=%d, want 1 and 1", okRoots, errRoots)
	}
}
