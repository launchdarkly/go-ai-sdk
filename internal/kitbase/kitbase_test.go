package kitbase

import "testing"

func TestAPIErrorClass(t *testing.T) {
	for status, want := range map[int]string{
		400: "BadRequestError", 401: "AuthenticationError", 403: "PermissionDeniedError",
		404: "NotFoundError", 409: "ConflictError", 422: "UnprocessableEntityError",
		429: "RateLimitError", 500: "InternalServerError", 529: "InternalServerError",
		418: "APIError", 0: "APIError",
	} {
		if got := APIErrorClass(status); got != want {
			t.Errorf("APIErrorClass(%d) = %q, want %q", status, got, want)
		}
	}
}

func TestPartial(t *testing.T) {
	if !Partial(SpanUsage{}).Unreported {
		t.Error("an empty turn must stay off the root")
	}
	if Partial(SpanUsage{Input: 3}).Unreported {
		t.Error("input tokens already reported are spent")
	}
	if !Partial(SpanUsage{Input: 3, Unreported: true}).Unreported {
		t.Error("Partial must keep an explicit Unreported")
	}
}
