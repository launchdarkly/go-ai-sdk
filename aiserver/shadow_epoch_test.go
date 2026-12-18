package aiserver

import (
	"context"
	"strings"
	"testing"

	"github.com/launchdarkly/go-sdk-common/v3/ldcontext"
)

// A shadow event whose run began under an earlier client is dropped, so a
// shadow that Shutdown cancelled never reports to the client installed after
// it, however late its goroutine runs. Events of a run under the current
// client, and every non-shadow event, still go out.
func TestShadowEventFromEarlierClientIsDropped(t *testing.T) {
	ctx := ldcontext.New("u")
	setClientForTest(&fakeLD{})
	t.Cleanup(func() { _ = Shutdown(context.Background()) })
	_, epoch := clientAndEpoch()
	stale := TrackData{extra: &extraTrackData{shadow: true, epoch: epoch}}

	if err := Shutdown(context.Background()); err != nil {
		t.Fatal(err)
	}
	next := &fakeLD{}
	setClientForTest(next)
	_, nextEpoch := clientAndEpoch()
	current := TrackData{extra: &extraTrackData{shadow: true, epoch: nextEpoch}}

	track("$ld:ai:generation:error", ctx, stale, 1)
	track("$ld:ai:generation:error", ctx, current, 1)
	track("$ld:ai:generation:error", ctx, TrackData{}, 1)

	var got []string
	for _, c := range next.tracks {
		got = append(got, c.Event)
	}
	want := "$ld:ai-shadow:generation:error,$ld:ai:generation:error"
	if strings.Join(got, ",") != want {
		t.Fatalf("next client events %v, want %s", got, want)
	}
}
