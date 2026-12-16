package googleadkagents

import (
	"errors"
	"testing"

	"github.com/launchdarkly/go-ai-sdk/aiserver"
)

func TestToAdkAgentsNilGraph(t *testing.T) {
	g := ToAdkAgents(nil, nil)
	_, err := g.Invoke(bg, "hi")
	if !errors.Is(err, ErrNilGraph) {
		t.Errorf("err = %v, want ErrNilGraph", err)
	}
}

func TestToAdkAgentsDisabledGraph(t *testing.T) {
	def := &aiserver.GraphDefinition{Key: "g", Enabled: false}
	g := ToAdkAgents(def, nil)
	_, err := g.Invoke(bg, "hi")
	if !errors.Is(err, aiserver.ErrGraphDisabled) {
		t.Errorf("err = %v, want ErrGraphDisabled", err)
	}
}

func TestToAdkAgentsNoRoot(t *testing.T) {
	def := &aiserver.GraphDefinition{Key: "g", Enabled: true, Root: nil}
	g := ToAdkAgents(def, nil)
	_, err := g.Invoke(bg, "hi")
	if !errors.Is(err, ErrNoRoot) {
		t.Errorf("err = %v, want ErrNoRoot", err)
	}
}

func TestSanitizeName(t *testing.T) {
	for _, tc := range []struct {
		in, want string
	}{
		{"hello", "hello"},
		{"hello-world", "hello_world"},
		{"", "agent"},
		{"a b c", "a_b_c"},
		{"hello_123", "hello_123"},
	} {
		got := sanitizeName(tc.in)
		if got != tc.want {
			t.Errorf("sanitizeName(%q) = %q, want %q", tc.in, got, tc.want)
		}
	}
}

func TestGoogleAdkGraphUsage(t *testing.T) {
	ld := &fakeLD{}
	installClient(t, ld)
	m := newFakeModel("test", textResponse("ok", 1, 1))
	_, err := GoogleAdkGraph("g", aiserver.GraphOptions{}, Options{Model: m, RunnerFactory: fakeRunnerFactory(m)})
	if err != nil {
		t.Fatal(err)
	}
	helpers := ld.usageHelpers()
	found := false
	for _, h := range helpers {
		if h == "google-adk-agents.googleAdkGraph" {
			found = true
		}
	}
	if !found {
		t.Errorf("usage helpers = %v, missing google-adk-agents.googleAdkGraph", helpers)
	}
}
