package openaiagents

import (
	"fmt"
	"strings"
	"testing"

	"go.opentelemetry.io/otel/codes"

	"github.com/launchdarkly/go-ai-sdk/aiserver"
)

// A streamed response that fails after reporting usage (response.failed)
// still counts the tokens it spent: the root span carries them.
func TestStreamFailedResponseKeepsSpentTokens(t *testing.T) {
	failed := fmt.Sprintf(`{"id":"r","object":"response","created_at":0,"status":"failed","model":%q,"output":[],"error":{"code":"server_error","message":"boom"},"usage":{"input_tokens":6,"input_tokens_details":{"cached_tokens":0},"output_tokens":2,"output_tokens_details":{"reasoning_tokens":0},"total_tokens":8}}`, servedModel)
	completed := `event: response.completed
data: {"type":"response.completed","sequence_number":99,"response":{}}`
	failedEvent := `event: response.failed
data: {"type":"response.failed","sequence_number":99,"response":` + failed + `}`
	stream := strings.Replace(sse([]string{"par"}, "{}"), completed, failedEvent, 1)
	h, _, exp := setup(t, stream)
	_, err := collect(t, h, aiserver.HandlerRequest{Config: cfg(nil), UserInput: "hi"})
	if err == nil {
		t.Fatal("want the failed response's error")
	}
	roots := spansByName(exp)["invoke_agent"]
	if len(roots) != 1 {
		t.Fatalf("want one invoke_agent span, got %v", spansByName(exp))
	}
	a := attrs(roots[0])
	if roots[0].Status().Code != codes.Error || a["gen_ai.usage.input_tokens"] != "6" || a["gen_ai.usage.output_tokens"] != "2" {
		t.Errorf("root = %v in %q out %q, want ERROR with 6/2 tokens", roots[0].Status().Code, a["gen_ai.usage.input_tokens"], a["gen_ai.usage.output_tokens"])
	}
}
