package litellmmessages

import (
	"testing"
	"time"

	"github.com/launchdarkly/go-sdk-common/v3/ldcontext"
)

func TestLiteLLMMessagesForwardsShadowOptions(t *testing.T) {
	shadow := map[string]any{
		"model": map[string]any{"name": "m"}, "provider": map[string]any{"name": "X"},
		"messages": []any{map[string]any{"role": "system", "content": "Shadow."}},
		"_ldMeta":  map[string]any{"enabled": true, "variationKey": "shadow-v", "version": 1, "mode": "completion"},
	}
	served := map[string]any{
		"model": map[string]any{"name": "m"}, "provider": map[string]any{"name": "X"},
		"messages": []any{map[string]any{"role": "system", "content": "Answer."}},
		"_ldMeta":  map[string]any{"enabled": true, "variationKey": "v", "version": 2, "mode": "completion"},
		"shadowConfiguration": map[string]any{
			"shadows": map[string]any{"fallthrough": []any{map[string]any{
				"id": "s-1", "variationKey": "shadow-v", "samplingRate": 1.0,
				"endsAt": time.Now().Add(time.Hour).UnixMilli(), "ownerKind": "member", "ownerId": "m-1"}}},
			"variations": map[string]any{"shadow-v": shadow},
		},
	}
	p := newProxy(t, text("the answer", 1, 1), text("shadow answer", 1, 1))
	installClient(t, &fakeLD{variation: served})
	res, err := LiteLLMMessages(bg, "cfg", "q", ldcontext.New("u"), &InvokeOptions{
		Handler: Options{BaseURL: p.url, MaxRetries: retries(0)}, SkipShadows: true, ShadowTimeout: time.Minute,
	})
	if err != nil || res.Response != "the answer" {
		t.Fatalf("res = %+v, err = %v", res, err)
	}
	if len(res.ShadowTasks) != 1 || res.ShadowTasks[0].ShadowRequestID != "s-1" {
		t.Errorf("shadow tasks = %+v, want the one sampled shadow", res.ShadowTasks)
	}
	if n := p.count(); n != 1 {
		t.Errorf("proxy requests = %d, want only the served call (the shadow must not run)", n)
	}
}
