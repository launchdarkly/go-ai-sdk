package googleadkagents

import (
	"context"
	"fmt"
	"strings"

	"google.golang.org/adk/v2/model"
)

// isCancelledResponse reports whether a model response that carries an error
// code is a cancellation rather than a model failure: the run was already
// aborted, the code is exactly CANCELLED or canceled, or the message mentions
// "abort" in any case.
func isCancelledResponse(resp *model.LLMResponse, aborted bool) bool {
	return aborted ||
		resp.ErrorCode == "CANCELLED" || resp.ErrorCode == "canceled" ||
		strings.Contains(strings.ToLower(resp.ErrorMessage), "abort")
}

// modelResponseError turns a model response that carries an error code into
// an error. A cancellation wraps context.Canceled so the span helpers end the
// spans as cancelled instead of failed.
func modelResponseError(resp *model.LLMResponse, aborted bool) error {
	err := fmt.Errorf("googleadkagents: model error: %s: %s", resp.ErrorCode, resp.ErrorMessage)
	if isCancelledResponse(resp, aborted) {
		return fmt.Errorf("%w: %w", err, context.Canceled)
	}
	return err
}

// ctxAborted reports whether the run's context is already done.
func ctxAborted(ctx context.Context) bool { return ctx != nil && ctx.Err() != nil }
