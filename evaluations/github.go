package evaluations

import (
	"encoding/json"
	"regexp"
	"strconv"
	"strings"
)

// GitHubOptions link an evaluation run to the GitHub repository, commit and
// pull request it came from. Set it as RunOptions.GitHub. A zero field is
// unset: in GitHub Actions it is detected, elsewhere it is not sent.
type GitHubOptions struct {
	// Repository is owner/name, at most 200 characters. Default:
	// GITHUB_REPOSITORY.
	Repository string
	// CommitSHA is a lowercase hex SHA of 7 to 64 characters. Default:
	// GITHUB_SHA.
	CommitSHA string
	// PullRequestNumber is from 1 to 2147483647. Default: the number in a
	// GITHUB_REF of refs/pull/<n>/merge, else pull_request.number in the
	// event payload at GITHUB_EVENT_PATH.
	PullRequestNumber int
	// Disable turns GitHub detection off and records an ordinary API run.
	// No other field may be set with it.
	Disable bool
}

// githubContext is the provenance sent on the run create request.
type githubContext struct {
	repository        string
	commitSHA         string
	pullRequestNumber int
}

func (g githubContext) isZero() bool { return g == githubContext{} }

var (
	pullRequestRefPattern = regexp.MustCompile(`^refs/pull/(\d+)/merge$`)
	repositoryPattern     = regexp.MustCompile(`^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$`)
	commitSHAPattern      = regexp.MustCompile(`^[0-9a-f]{7,64}$`)
)

const (
	repositoryMaxLen = 200
	// pullRequestNumberMax is the largest value the server's Postgres
	// integer column holds.
	pullRequestNumberMax = 2_147_483_647
)

func validRepository(s string) bool {
	return len(s) <= repositoryMaxLen && repositoryPattern.MatchString(s)
}

func validCommitSHA(s string) bool { return commitSHAPattern.MatchString(s) }

func validPullRequestNumber(n int64) bool { return n >= 1 && n <= pullRequestNumberMax }

// validateGitHub checks RunOptions.GitHub before any network I/O.
func validateGitHub(g *GitHubOptions) error {
	if g == nil {
		return nil
	}
	if g.Disable {
		if *g != (GitHubOptions{Disable: true}) {
			return invalid("GitHub.Disable cannot be combined with Repository, CommitSHA or PullRequestNumber")
		}
		return nil
	}
	if g.Repository != "" && !validRepository(g.Repository) {
		return invalid("GitHub.Repository must be owner/name, got %q", g.Repository)
	}
	if g.CommitSHA != "" && !validCommitSHA(g.CommitSHA) {
		return invalid("GitHub.CommitSHA must be a lowercase hex SHA of 7 to 64 characters, got %q", g.CommitSHA)
	}
	if g.PullRequestNumber != 0 && !validPullRequestNumber(int64(g.PullRequestNumber)) {
		return invalid("GitHub.PullRequestNumber must be from 1 to 2147483647, got %d", g.PullRequestNumber)
	}
	return nil
}

// detectGitHub reads the GitHub Actions job this process runs in. It returns
// the zero context outside GitHub Actions (GITHUB_ACTIONS is not "true").
// A value LaunchDarkly would reject is dropped rather than sent, and a
// missing or unreadable event payload only costs the pull request number,
// so detection never fails a run.
func detectGitHub(getenv func(string) string, readFile func(string) ([]byte, error)) githubContext {
	if getenv("GITHUB_ACTIONS") != "true" {
		return githubContext{}
	}
	var g githubContext
	if s := strings.TrimSpace(getenv("GITHUB_REPOSITORY")); validRepository(s) {
		g.repository = s
	}
	if s := strings.TrimSpace(getenv("GITHUB_SHA")); validCommitSHA(s) {
		g.commitSHA = s
	}
	if m := pullRequestRefPattern.FindStringSubmatch(strings.TrimSpace(getenv("GITHUB_REF"))); m != nil {
		if n, err := strconv.ParseInt(m[1], 10, 64); err == nil && validPullRequestNumber(n) {
			g.pullRequestNumber = int(n)
		}
	}
	if g.pullRequestNumber == 0 {
		g.pullRequestNumber = pullRequestFromEvent(strings.TrimSpace(getenv("GITHUB_EVENT_PATH")), readFile)
	}
	return g
}

// pullRequestFromEvent is pull_request.number in the event payload at path,
// or 0 when there is none.
func pullRequestFromEvent(path string, readFile func(string) ([]byte, error)) int {
	if path == "" {
		return 0
	}
	b, err := readFile(path)
	if err != nil {
		return 0
	}
	var event struct {
		PullRequest *struct {
			Number json.RawMessage `json:"number"`
		} `json:"pull_request"`
	}
	if json.Unmarshal(b, &event) != nil || event.PullRequest == nil {
		return 0
	}
	// Only a JSON integer counts; "7", true and 7.5 are not pull request numbers.
	n, err := strconv.ParseInt(string(event.PullRequest.Number), 10, 64)
	if err != nil || !validPullRequestNumber(n) {
		return 0
	}
	return int(n)
}

// resolveGitHub merges the caller's option with detected provenance: a field
// the caller sets wins, and Disable turns provenance off without detecting.
func resolveGitHub(opt *GitHubOptions, detect func() githubContext) githubContext {
	if opt != nil && opt.Disable {
		return githubContext{}
	}
	g := detect()
	if opt == nil {
		return g
	}
	if opt.Repository != "" {
		g.repository = opt.Repository
	}
	if opt.CommitSHA != "" {
		g.commitSHA = opt.CommitSHA
	}
	if opt.PullRequestNumber != 0 {
		g.pullRequestNumber = opt.PullRequestNumber
	}
	return g
}
