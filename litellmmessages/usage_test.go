package litellmmessages

import (
	"fmt"
	"reflect"
	"testing"

	"github.com/launchdarkly/go-sdk-common/v3/ldcontext"

	"github.com/launchdarkly/go-ai-sdk/aiserver"
)

// cached100 is a proxy reply whose prompt_tokens (100) include 40 cached ones.
func cachedCompletion() string {
	return `{"id":"c","object":"chat.completion","created":0,"model":"` + servedModel + `","choices":[{"index":0,"finish_reason":"stop","message":{"role":"assistant","content":"ok"}}],` +
		`"usage":{"prompt_tokens":100,"completion_tokens":10,"total_tokens":110,"prompt_tokens_details":{"cached_tokens":40}}}`
}

func cachedStream() string {
	return "data: " + chunk(`{"role":"assistant","content":"ok"}`, "stop") + "\n\n" +
		fmt.Sprintf(`data: {"id":"s","object":"chat.completion.chunk","created":0,"model":"%s","choices":[],"usage":{"prompt_tokens":100,"completion_tokens":10,"total_tokens":110,"prompt_tokens_details":{"cached_tokens":40}}}`+"\n\n", servedModel) +
		"data: [DONE]\n\n"
}

// The returned usage is the handler-kit shape: input_tokens is uncached, with
// the cache buckets beside it, so the core folds them back in exactly once.
var wantCachedUsage = map[string]any{"input_tokens": 60.0, "output_tokens": 10.0, "cache_read_input_tokens": 40.0, "cache_creation_input_tokens": 0.0}

func TestUsageCarriesCacheBuckets(t *testing.T) {
	t.Run("invoke", func(t *testing.T) {
		h, _, _ := setup(t, cachedCompletion())
		res, err := h.Invoke(bg, req(cfg("m", "X", nil), "q"))
		if err != nil || !reflect.DeepEqual(res.Usage, wantCachedUsage) {
			t.Errorf("usage = %v (err %v), want %v", res.Usage, err, wantCachedUsage)
		}
	})
	t.Run("stream done event", func(t *testing.T) {
		h, _, _ := setup(t, cachedStream())
		evs, err := drain(h, req(cfg("m", "X", nil), "q"))
		if err != nil {
			t.Fatal(err)
		}
		if last := evs[len(evs)-1]; last.Type != aiserver.EventDone || !reflect.DeepEqual(last.Usage, wantCachedUsage) {
			t.Errorf("done = %+v, want usage %v", last, wantCachedUsage)
		}
	})
}

// Through Config the breakdown reaches the caller: the total is the proxy's
// prompt_tokens, and InputDetails splits it into uncached and cached.
func TestConfigUsageHasInputDetails(t *testing.T) {
	want := aiserver.TokenUsage{Input: 100, Output: 10, Total: 110, InputDetails: &aiserver.InputDetails{Uncached: 60, CacheRead: 40}}
	variation := map[string]any{
		"model": map[string]any{"name": "m"}, "provider": map[string]any{"name": "X"},
		"messages": []any{map[string]any{"role": "system", "content": "sys"}},
		"_ldMeta":  map[string]any{"enabled": true, "variationKey": "v"},
	}
	t.Run("invoke", func(t *testing.T) {
		h, _, _ := setup(t, cachedCompletion())
		installClient(t, &fakeLD{variation: variation})
		res, err := aiserver.Config(aiserver.ConfigArgs{Key: "cfg", Handlers: []*aiserver.ProviderHandler{h}}).Invoke(bg, "q", ldcontext.New("u"))
		if err != nil || !reflect.DeepEqual(res.Usage, want) {
			t.Errorf("usage = %+v (err %v), want %+v", res.Usage, err, want)
		}
	})
	t.Run("stream", func(t *testing.T) {
		h, _, _ := setup(t, cachedStream())
		installClient(t, &fakeLD{variation: variation})
		var done aiserver.StreamEvent
		for ev, err := range aiserver.Config(aiserver.ConfigArgs{Key: "cfg", Handlers: []*aiserver.ProviderHandler{h}}).Stream(bg, "q", ldcontext.New("u")) {
			if err != nil {
				t.Fatal(err)
			}
			done = ev
		}
		if done.Type != aiserver.EventDone || !reflect.DeepEqual(done.Usage, want) {
			t.Errorf("done usage = %+v, want %+v", done.Usage, want)
		}
	})
}
