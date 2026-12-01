package main

import (
	"context"
	"errors"
	"fmt"
	"strings"

	"github.com/launchdarkly/go-ai-sdk/aiserver"
	"github.com/launchdarkly/go-ai-sdk/evaluations"
)

// evaluationsRun demonstrates a keyed offline evaluation with no model call:
// a local handler echoes the row input and a local scorer checks it. The first
// argument is the stable evaluation key, so a second run reuses the same
// evaluation and adds only a run. It needs LD_PROJECT_KEY and LD_API_TOKEN
// (plus LD_SDK_KEY, which main already used) and exits non-zero when the run fails.
func evaluationsRun(ctx context.Context, key, input string) error {
	if input == "" {
		input = "hello"
	}
	evals, err := evaluations.InitEvaluations(evaluations.InitEvaluationsOptions{})
	if err != nil {
		return err
	}
	echo := aiserver.CreateHandler(
		aiserver.ProvidesFor{Provider: "Example", Mode: aiserver.ModeMessages},
		func(_ context.Context, req aiserver.HandlerRequest) (aiserver.HandlerResult, error) {
			return aiserver.HandlerResult{Output: req.UserInput}, nil
		}, nil, aiserver.CaptureDefault)
	exact, err := evaluations.NewScorer("exact-match",
		func(_ context.Context, row evaluations.DatasetRow, output any) (float64, error) {
			if s, _ := output.(string); strings.TrimSpace(s) == row.ExpectedOutput {
				return 1, nil
			}
			return 0, nil
		}, nil)
	if err != nil {
		return err
	}
	res, err := evals.Run(ctx, evaluations.RunOptions{
		Key:     key,
		Dataset: evaluations.InlineRows{map[string]any{"input": input, "expectedOutput": input}},
		Handler: echo,
		Generation: &evaluations.GenerationConfig{
			Provider: "Example", Model: "echo",
			Mode:     evaluations.GenerationModeCompletion,
			Messages: []aiserver.Message{{Role: "system", Text: "Repeat the user's message."}},
		},
		Criteria: []evaluations.Criterion{exact},
	})
	if err != nil {
		return err
	}
	fmt.Println("run:", res.URL)
	if !res.Passed {
		return errors.New("evaluation run did not pass")
	}
	return nil
}
