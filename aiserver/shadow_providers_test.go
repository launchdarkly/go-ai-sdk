package aiserver

import (
	"slices"
	"testing"
	"time"
)

// The deadline wrapper is what a shadow run routes with, so it must keep the
// handler's provider list: dropping it would let a scoped wildcard run a
// provider outside its list.
func TestWithDeadlineKeepsProviders(t *testing.T) {
	h := &ProviderHandler{ProvidesFor: ProvidesFor{Provider: "*", Mode: ModeMessages}, Providers: []string{"Bedrock"}}
	if got := withDeadline(h, time.Second); !slices.Equal(got.Providers, []string{"Bedrock"}) {
		t.Errorf("Providers = %v, want [Bedrock]", got.Providers)
	}
}
