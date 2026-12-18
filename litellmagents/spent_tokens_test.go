package litellmagents

import (
	"fmt"
	"testing"

	"go.opentelemetry.io/otel/codes"

	"github.com/launchdarkly/go-ai-sdk/aiserver"
)

// A response with no choice fails the call, but it reported usage: the root
// span still carries the tokens the call spent, blocking and streaming.
func TestNoChoiceResponseKeepsSpentTokens(t *testing.T) {
	noChoice := fmt.Sprintf(`{"id":"c","object":"chat.completion","created":0,"model":%q,"choices":[],"usage":%s}`, servedModel, usageJSON(6, 0, 2))
	noChoiceStream := fmt.Sprintf("data: {\"id\":\"c\",\"object\":\"chat.completion.chunk\",\"created\":0,\"model\":%q,\"choices\":[],\"usage\":%s}\n\ndata: [DONE]\n\n", servedModel, usageJSON(6, 0, 2))
	for name, tc := range map[string]struct {
		resp   string
		stream bool
	}{"blocking": {noChoice, false}, "streaming": {noChoiceStream, true}} {
		t.Run(name, func(t *testing.T) {
			h, _, exp := setup(t, tc.resp)
			req := aiserver.HandlerRequest{Config: cfg(nil), UserInput: "hi"}
			var err error
			if tc.stream {
				_, err = collect(t, h, req)
			} else {
				_, err = h.Invoke(bg, req)
			}
			if err == nil {
				t.Fatal("want the no-choice error")
			}
			roots := spansByName(exp)[SpanName]
			if len(roots) != 1 {
				t.Fatalf("spans = %v", spansByName(exp))
			}
			a := attrs(roots[0])
			if roots[0].Status().Code != codes.Error || a["gen_ai.usage.input_tokens"] != "6" || a["gen_ai.usage.output_tokens"] != "2" {
				t.Errorf("root = %v in %q out %q, want ERROR with 6/2 tokens", roots[0].Status().Code, a["gen_ai.usage.input_tokens"], a["gen_ai.usage.output_tokens"])
			}
		})
	}
}

// The handler result reports cache reads apart from uncached input, so the
// caller's usage parsing folds them in once.
func TestInvokeUsageReportsCacheRead(t *testing.T) {
	h, _, _ := setup(t, completion(`{"role":"assistant","content":"done"}`, "stop", 10, 4, 3))
	res := invoke(t, h, aiserver.HandlerRequest{Config: cfg(nil), UserInput: "hi"})
	if res.Usage["input_tokens"] != 6.0 || res.Usage["cache_read_input_tokens"] != 4.0 || res.Usage["output_tokens"] != 3.0 {
		t.Errorf("usage = %v, want input 6 (uncached), cache_read 4, output 3", res.Usage)
	}
}
