package llms_test

import (
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"sync"
	"testing"

	"github.com/anthropics/anthropic-sdk-go"
	"github.com/aws/aws-sdk-go-v2/aws"
	"github.com/aws/aws-sdk-go-v2/service/bedrockruntime"
	"github.com/aws/aws-sdk-go-v2/service/bedrockruntime/types"
	"github.com/launchdarkly/go-sdk-common/v3/ldcontext"
	"github.com/launchdarkly/go-sdk-common/v3/ldvalue"
	"github.com/openai/openai-go/v3"
	"github.com/openai/openai-go/v3/responses"

	"github.com/launchdarkly/go-ai-sdk/aiserver"
	"github.com/launchdarkly/go-ai-sdk/llms"
)

// This package imports every provider SDK, so it checks that
// aiserver.ResolvedPrompt.Track reads output and usage from the SDKs' own
// response types, which aiserver itself cannot import.

type trackingLD struct {
	mu      sync.Mutex
	variant map[string]any
	tracks  map[string][]float64
}

func (f *trackingLD) JSONVariation(string, ldcontext.Context, ldvalue.Value) (ldvalue.Value, error) {
	b, _ := json.Marshal(f.variant)
	return ldvalue.Parse(b), nil
}

func (f *trackingLD) TrackMetric(event string, _ ldcontext.Context, m float64, _ ldvalue.Value) error {
	f.mu.Lock()
	defer f.mu.Unlock()
	f.tracks[event] = append(f.tracks[event], m)
	return nil
}
func (f *trackingLD) Flush()       {}
func (f *trackingLD) Close() error { return nil }

func decode[T any](t *testing.T, raw string) *T {
	t.Helper()
	var v T
	if err := json.Unmarshal([]byte(raw), &v); err != nil {
		t.Fatal(err)
	}
	return &v
}

func TestResolvedPromptTrackReadsProviderSDKResponses(t *testing.T) {
	cases := []struct {
		name          string
		resp          func(t *testing.T) any
		input, output float64
	}{
		{"openai chat completion", func(t *testing.T) any {
			return decode[openai.ChatCompletion](t, `{"id":"c","object":"chat.completion","created":1,"model":"gpt-4o",
				"choices":[{"index":0,"finish_reason":"stop","message":{"role":"assistant","content":"hi"}}],
				"usage":{"prompt_tokens":11,"completion_tokens":3,"total_tokens":14}}`)
		}, 11, 3},
		{"openai response", func(t *testing.T) any {
			return decode[responses.Response](t, `{"id":"r","object":"response","created_at":1,"model":"gpt-4o","status":"completed",
				"output":[{"type":"message","id":"m","role":"assistant","status":"completed","content":[{"type":"output_text","text":"hi","annotations":[]}]}],
				"usage":{"input_tokens":9,"output_tokens":2,"total_tokens":11,"input_tokens_details":{"cached_tokens":4},"output_tokens_details":{"reasoning_tokens":0}}}`)
		}, 9, 2},
		{"anthropic message", func(t *testing.T) any {
			return decode[anthropic.Message](t, `{"id":"m","type":"message","role":"assistant","model":"claude-x","stop_reason":"end_turn",
				"content":[{"type":"text","text":"hi"}],
				"usage":{"input_tokens":5,"output_tokens":7,"cache_read_input_tokens":2,"cache_creation_input_tokens":1}}`)
		}, 8, 7},
		{"bedrock converse output", func(*testing.T) any {
			return &bedrockruntime.ConverseOutput{
				Output: &types.ConverseOutputMemberMessage{Value: types.Message{
					Role: types.ConversationRoleAssistant, Content: []types.ContentBlock{&types.ContentBlockMemberText{Value: "hi"}}}},
				Usage:      &types.TokenUsage{InputTokens: aws.Int32(6), OutputTokens: aws.Int32(4), TotalTokens: aws.Int32(10)},
				StopReason: types.StopReasonEndTurn,
			}
		}, 6, 4},
		{"llms content response", func(*testing.T) any {
			return &llms.ContentResponse{Choices: []*llms.ContentChoice{{Content: "hi", StopReason: "stop",
				GenerationInfo: map[string]any{"PromptTokens": 12, "CompletionTokens": 1}}}}
		}, 12, 1},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			ctx := context.Background()
			sink := httptest.NewServer(http.HandlerFunc(func(http.ResponseWriter, *http.Request) {}))
			t.Cleanup(sink.Close)
			f := &trackingLD{tracks: map[string][]float64{}, variant: map[string]any{
				"model": map[string]any{"name": "m"}, "provider": map[string]any{"name": "OpenAI"}, "instructions": "p",
				"_ldMeta": map[string]any{"enabled": true, "variationKey": "code", "version": 1, "mode": "completion"},
			}}
			if _, err := aiserver.InitWithClient(ctx, f, aiserver.InitOptions{SDKKey: "sdk-test", OTLPEndpoint: sink.URL}); err != nil {
				t.Fatal(err)
			}
			t.Cleanup(func() { _ = aiserver.Shutdown(ctx) })
			rp, err := aiserver.ResolvePrompt(ctx, aiserver.ResolvePromptArgs{
				Key: "cfg", Context: ldcontext.New("u"), LinkedVariation: "code", Prompt: aiserver.Prompt{Text: "p"},
			})
			if err != nil || rp.Source != aiserver.ResolvedSourceLinked {
				t.Fatalf("ResolvePrompt = %+v, %v", rp, err)
			}
			resp := tc.resp(t)
			got, err := rp.Track(ctx, "q", func(context.Context) (any, error) { return resp, nil })
			if err != nil || got != resp {
				t.Fatalf("Track = %v, %v", got, err)
			}
			f.mu.Lock()
			defer f.mu.Unlock()
			if in := f.tracks["$ld:ai:tokens:input"]; len(in) != 1 || in[0] != tc.input {
				t.Errorf("input tokens %v, want %v", in, tc.input)
			}
			if out := f.tracks["$ld:ai:tokens:output"]; len(out) != 1 || out[0] != tc.output {
				t.Errorf("output tokens %v, want %v", out, tc.output)
			}
		})
	}
}
