package litellmmessages

import (
	"encoding/json"
	"os"
	"testing"
)

// PackageVersion is rewritten by release-please together with the manifest, so
// the two always agree; a hand-set value reports a release that never held
// this package.
func TestPackageVersionMatchesTheReleaseManifest(t *testing.T) {
	raw, err := os.ReadFile("../.release-please-manifest.json")
	if err != nil {
		t.Fatal(err)
	}
	var manifest map[string]string
	if err := json.Unmarshal(raw, &manifest); err != nil {
		t.Fatal(err)
	}
	if manifest["."] != PackageVersion {
		t.Errorf("PackageVersion = %q, the release manifest says %q", PackageVersion, manifest["."])
	}
}
