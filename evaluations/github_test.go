package evaluations

import (
	"context"
	"errors"
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"testing"

	"github.com/launchdarkly/go-ai-sdk/aiserver"
)

const testSHA = "0123456789abcdef0123456789abcdef01234567"

// actionsEnv is a GitHub Actions job environment with overrides applied.
func actionsEnv(overrides map[string]string) func(string) string {
	env := map[string]string{
		"GITHUB_ACTIONS":    "true",
		"GITHUB_REPOSITORY": "launchdarkly/go-ai-sdk",
		"GITHUB_SHA":        testSHA,
	}
	for k, v := range overrides {
		env[k] = v
	}
	return func(name string) string { return env[name] }
}

func noFile(path string) ([]byte, error) { return nil, os.ErrNotExist }

func fileWith(body string) func(string) ([]byte, error) {
	return func(string) ([]byte, error) { return []byte(body), nil }
}

func TestDetectGitHub(t *testing.T) {
	base := githubContext{repository: "launchdarkly/go-ai-sdk", commitSHA: testSHA}
	withPR := func(n int) githubContext { g := base; g.pullRequestNumber = n; return g }
	tests := []struct {
		name     string
		getenv   func(string) string
		readFile func(string) ([]byte, error)
		want     githubContext
	}{
		{"outside GitHub Actions", func(string) string { return "" }, noFile, githubContext{}},
		{"GITHUB_ACTIONS not true", actionsEnv(map[string]string{"GITHUB_ACTIONS": "false"}), noFile, githubContext{}},
		{"repository and commit", actionsEnv(nil), noFile, base},
		{"PR from merge ref wins over event file",
			actionsEnv(map[string]string{"GITHUB_REF": "refs/pull/123/merge", "GITHUB_EVENT_PATH": "/e.json"}),
			fileWith(`{"pull_request":{"number":99}}`), withPR(123)},
		{"PR from event file",
			actionsEnv(map[string]string{"GITHUB_REF": "refs/heads/main", "GITHUB_EVENT_PATH": "/e.json"}),
			fileWith(`{"action":"opened","pull_request":{"number":42,"head":{}}}`), withPR(42)},
		{"missing event file", actionsEnv(map[string]string{"GITHUB_EVENT_PATH": "/e.json"}), noFile, base},
		{"values LaunchDarkly would reject are dropped",
			actionsEnv(map[string]string{"GITHUB_REPOSITORY": "not a repo", "GITHUB_SHA": "XYZ", "GITHUB_REF": "refs/pull/0/merge"}),
			noFile, githubContext{}},
		{"PR above the Postgres integer max is dropped",
			actionsEnv(map[string]string{"GITHUB_REF": "refs/pull/2147483648/merge"}), noFile, base},
		{"PR at the Postgres integer max is kept",
			actionsEnv(map[string]string{"GITHUB_REF": "refs/pull/2147483647/merge"}), noFile, withPR(2147483647)},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			if got := detectGitHub(tc.getenv, tc.readFile); got != tc.want {
				t.Fatalf("detectGitHub = %+v, want %+v", got, tc.want)
			}
		})
	}
}

func TestDetectGitHubNoPRForNonPRRefs(t *testing.T) {
	for _, ref := range []string{"refs/heads/main", "refs/tags/v1.0.0", "refs/pull/12/head", "refs/pull/abc/merge"} {
		g := detectGitHub(actionsEnv(map[string]string{"GITHUB_REF": ref, "GITHUB_EVENT_PATH": "/e.json"}), fileWith(`{"ref":"x"}`))
		if g.pullRequestNumber != 0 {
			t.Errorf("ref %q: pull request number %d", ref, g.pullRequestNumber)
		}
	}
}

func TestDetectGitHubSkipsBadEventFiles(t *testing.T) {
	bodies := []string{"not json", "", "null", "[]", `{"pull_request":null}`, `{"pull_request":{"number":"7"}}`,
		`{"pull_request":{"number":true}}`, `{"pull_request":{"number":7.5}}`, `{"pull_request":{"number":-3}}`}
	for _, body := range bodies {
		g := detectGitHub(actionsEnv(map[string]string{"GITHUB_EVENT_PATH": "/e.json"}), fileWith(body))
		if g.pullRequestNumber != 0 {
			t.Errorf("event %q: pull request number %d", body, g.pullRequestNumber)
		}
	}
}

func TestDetectGitHubWithoutEventPathReadsNoFile(t *testing.T) {
	read := func(path string) ([]byte, error) {
		t.Fatalf("read the event file %q", path)
		return nil, nil
	}
	detectGitHub(actionsEnv(nil), read)
}

func TestDetectGitHubReadsARealEventFile(t *testing.T) {
	path := filepath.Join(t.TempDir(), "event.json")
	if err := os.WriteFile(path, []byte(`{"pull_request":{"number":7}}`), 0o600); err != nil {
		t.Fatal(err)
	}
	if g := detectGitHub(actionsEnv(map[string]string{"GITHUB_EVENT_PATH": path}), os.ReadFile); g.pullRequestNumber != 7 {
		t.Fatalf("pull request number %d, want 7", g.pullRequestNumber)
	}
	missing := filepath.Join(t.TempDir(), "missing.json")
	if g := detectGitHub(actionsEnv(map[string]string{"GITHUB_EVENT_PATH": missing}), os.ReadFile); g.pullRequestNumber != 0 {
		t.Fatalf("missing file: pull request number %d", g.pullRequestNumber)
	}
}

func TestResolveGitHub(t *testing.T) {
	detected := githubContext{repository: "launchdarkly/go-ai-sdk", commitSHA: testSHA, pullRequestNumber: 5}
	detect := func() githubContext { return detected }
	tests := []struct {
		name string
		opt  *GitHubOptions
		want githubContext
	}{
		{"nil uses detection", nil, detected},
		{"a field the caller sets wins", &GitHubOptions{Repository: "acme/app", PullRequestNumber: 8},
			githubContext{repository: "acme/app", commitSHA: testSHA, pullRequestNumber: 8}},
		{"Disable turns provenance off", &GitHubOptions{Disable: true}, githubContext{}},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			if got := resolveGitHub(tc.opt, detect); got != tc.want {
				t.Fatalf("resolveGitHub = %+v, want %+v", got, tc.want)
			}
		})
	}
	resolveGitHub(&GitHubOptions{Disable: true}, func() githubContext {
		t.Fatal("Disable detected GitHub provenance")
		return githubContext{}
	})
	if got := resolveGitHub(&GitHubOptions{CommitSHA: "abc1234"}, func() githubContext { return githubContext{} }); got != (githubContext{commitSHA: "abc1234"}) {
		t.Fatalf("caller fields outside Actions = %+v", got)
	}
}

// githubRun runs one inline row with GitHub detection seams and returns the
// run create body.
func githubRun(t *testing.T, getenv func(string) string, readFile func(string) ([]byte, error), opt *GitHubOptions) any {
	t.Helper()
	e := newEnv(t, 1)
	m := e.module()
	m.getenv, m.readFile = getenv, readFile
	args := baseArgs(handler("OpenAI", aiserver.ModeMessages, nil))
	args.Dataset = InlineRows{map[string]any{"input": "a"}}
	args.GitHub = opt
	mustRun(t, m, args)
	return e.body("POST", "projects/proj/evaluations/eval-1/runs")
}

func TestRunCreateBodyFromGitHubActions(t *testing.T) {
	tests := []struct {
		name     string
		getenv   func(string) string
		readFile func(string) ([]byte, error)
		opt      *GitHubOptions
		want     map[string]any
	}{
		{"detected fields", actionsEnv(map[string]string{"GITHUB_REF": "refs/pull/12/merge"}), noFile, nil,
			map[string]any{"source": "github", "repository": "launchdarkly/go-ai-sdk", "commitSha": testSHA, "pullRequestNumber": 12.0}},
		{"PR from the event file",
			actionsEnv(map[string]string{"GITHUB_REF": "refs/heads/main", "GITHUB_EVENT_PATH": "/e.json"}),
			fileWith(`{"pull_request":{"number":34}}`), nil,
			map[string]any{"source": "github", "repository": "launchdarkly/go-ai-sdk", "commitSha": testSHA, "pullRequestNumber": 34.0}},
		{"a field the caller sets overrides detection", actionsEnv(map[string]string{"GITHUB_REF": "refs/pull/12/merge"}), noFile,
			&GitHubOptions{Repository: "acme/app", PullRequestNumber: 99},
			map[string]any{"source": "github", "repository": "acme/app", "commitSha": testSHA, "pullRequestNumber": 99.0}},
		{"caller fields outside GitHub Actions", func(string) string { return "" }, noFile, &GitHubOptions{CommitSHA: "abc1234"},
			map[string]any{"source": "github", "commitSha": "abc1234"}},
		{"Disable sends an api run", actionsEnv(map[string]string{"GITHUB_REF": "refs/pull/12/merge"}), noFile,
			&GitHubOptions{Disable: true}, map[string]any{"source": "api"}},
		{"an unreadable event file does not fail the run", actionsEnv(map[string]string{"GITHUB_EVENT_PATH": "/e.json"}), noFile, nil,
			map[string]any{"source": "github", "repository": "launchdarkly/go-ai-sdk", "commitSha": testSHA}},
		{"outside GitHub Actions is unchanged", func(string) string { return "" }, noFile, nil, map[string]any{"source": "api"}},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			if got := githubRun(t, tc.getenv, tc.readFile, tc.opt); !reflect.DeepEqual(got, tc.want) {
				t.Fatalf("run body\n got %v\nwant %v", got, tc.want)
			}
		})
	}
}

func TestRunRejectsBadGitHubOptionsBeforeAnyIO(t *testing.T) {
	tests := []struct {
		opt  GitHubOptions
		want string
	}{
		{GitHubOptions{Repository: "not a repo"}, "GitHub.Repository"},
		{GitHubOptions{Repository: strings.Repeat("a", 100) + "/" + strings.Repeat("b", 100)}, "GitHub.Repository"},
		{GitHubOptions{CommitSHA: "ABC1234"}, "GitHub.CommitSHA"},
		{GitHubOptions{PullRequestNumber: -1}, "GitHub.PullRequestNumber"},
		{GitHubOptions{PullRequestNumber: 2147483648}, "GitHub.PullRequestNumber"},
		{GitHubOptions{Disable: true, CommitSHA: "abc1234"}, "GitHub.Disable"},
	}
	for _, tc := range tests {
		t.Run(tc.want, func(t *testing.T) {
			e := newEnv(t, 1)
			args := baseArgs(handler("OpenAI", aiserver.ModeMessages, nil))
			args.Dataset = InlineRows{map[string]any{"input": "a"}}
			opt := tc.opt
			args.GitHub = &opt
			_, err := e.module().Run(context.Background(), args)
			if !errors.Is(err, ErrInvalidArgument) || !strings.Contains(err.Error(), tc.want) {
				t.Fatalf("err = %v, want ErrInvalidArgument naming %s", err, tc.want)
			}
			if reqs := e.requests(); len(reqs) != 0 {
				t.Fatalf("requests before validation failed: %v", e.sequence())
			}
		})
	}
}
