package shadowrequests

import (
	"context"
	"errors"
	"iter"
	"time"

	"github.com/launchdarkly/go-sdk-common/v3/ldcontext"

	"github.com/launchdarkly/go-ai-sdk/aiserver"
	"github.com/launchdarkly/go-ai-sdk/internal/bridge"
)

// Shadow requests are in core: aiserver.Config runs them, and
// aiserver.RunShadow runs a deferred one. Every name in this file is a
// deprecated wrapper over aiserver, kept until the next major release.

// ShadowOptions are ShadowConfig's options beyond Config's.
//
// Deprecated: Use aiserver.ConfigArgs.ShadowTimeout, and
// aiserver.ConfigArgs.SkipShadows with ProviderResponse.ShadowTasks in place
// of OnTask.
type ShadowOptions struct {
	// Timeout bounds each shadow run. Zero means 30 seconds.
	Timeout time.Duration
	// OnTask, when set, receives each sampled shadow instead of the SDK
	// running it. It runs before Invoke returns, so it must not block: only
	// enqueue the task, for example with a select on a buffered channel, and
	// run it with RunShadow.
	OnTask func(ShadowTask)
}

// ShadowAIConfig is the value ShadowConfig returns. Its Invoke and Stream
// return what Config's would.
//
// Deprecated: Use aiserver.AIConfig, which runs shadow requests itself.
type ShadowAIConfig struct {
	cfg    *aiserver.AIConfig
	onTask func(ShadowTask)
}

// ShadowTask is everything needed to run and track one sampled shadow.
//
// Deprecated: Use aiserver.ShadowTask.
type ShadowTask = aiserver.ShadowTask

// ShadowResult is the outcome of one shadow run.
//
// Deprecated: Use aiserver.ShadowResult.
type ShadowResult = aiserver.ShadowResult

// ShadowVariables are a ShadowTask's template variables.
//
// Deprecated: Use aiserver.ShadowVariables.
type ShadowVariables = aiserver.ShadowVariables

// ShadowConfig calls aiserver.Config with args, and Timeout as
// ConfigArgs.ShadowTimeout. With OnTask it sets ConfigArgs.SkipShadows and
// passes each returned task to OnTask before Invoke returns, or before Stream
// yields its done event, and removes the tasks from the result. It returns
// an error for a negative Timeout.
//
// Deprecated: Use aiserver.Config, which runs shadow requests, with
// ConfigArgs.ShadowTimeout, and ConfigArgs.SkipShadows in place of OnTask.
func ShadowConfig(args aiserver.ConfigArgs, opts ShadowOptions) (*ShadowAIConfig, error) {
	if opts.Timeout < 0 {
		return nil, errors.New("ShadowOptions.Timeout must not be negative")
	}
	if opts.Timeout > 0 {
		args.ShadowTimeout = opts.Timeout
	}
	if opts.OnTask != nil {
		args.SkipShadows = true
	}
	return &ShadowAIConfig{cfg: aiserver.Config(args), onTask: opts.OnTask}, nil
}

// RunShadow calls aiserver.RunShadow. It never fails: a failure is returned
// in ShadowResult.Error.
//
// Deprecated: Use aiserver.RunShadow.
func RunShadow(ctx context.Context, task ShadowTask, handlers []*aiserver.ProviderHandler) ShadowResult {
	res, err := aiserver.RunShadow(ctx, task, handlers)
	if res == nil {
		return ShadowResult{Error: err.Error()}
	}
	return *res
}

// Invoke is aiserver.AIConfig.Invoke.
//
// Deprecated: Use aiserver.Config(args).Invoke.
func (s *ShadowAIConfig) Invoke(ctx context.Context, userInput string, userCtx ldcontext.Context, opts ...aiserver.CallOption) (aiserver.ProviderResponse, error) {
	resp, err := s.cfg.Invoke(ctx, userInput, userCtx, opts...)
	if s.onTask != nil {
		s.handOver(resp.ShadowTasks)
		resp.ShadowTasks = nil
	}
	return resp, err
}

// Stream is aiserver.AIConfig.Stream.
//
// Deprecated: Use aiserver.Config(args).Stream.
func (s *ShadowAIConfig) Stream(ctx context.Context, userInput string, userCtx ldcontext.Context, opts ...aiserver.CallOption) iter.Seq2[aiserver.StreamEvent, error] {
	stream := s.cfg.Stream(ctx, userInput, userCtx, opts...)
	if s.onTask == nil {
		return stream
	}
	return func(yield func(aiserver.StreamEvent, error) bool) {
		for ev, err := range stream {
			if err == nil && ev.Type == aiserver.EventDone {
				s.handOver(ev.ShadowTasks)
				ev.ShadowTasks = nil
			}
			if !yield(ev, err) {
				return
			}
		}
	}
}

// handOver passes each task to OnTask. A panic in OnTask is logged and the
// remaining tasks are still handed over.
func (s *ShadowAIConfig) handOver(tasks []ShadowTask) {
	for _, task := range tasks {
		func() {
			defer func() {
				if r := recover(); r != nil {
					bridge.Logger().Warn("The shadow requests OnTask callback failed", "panic", r)
				}
			}()
			s.onTask(task)
		}()
	}
}
