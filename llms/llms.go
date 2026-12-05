// Package llms is the chat-model interface behind the LangChain handlers
// (langchainmessages, langchainagents): messages, tools, call options and
// the Model a handler calls. Its names follow the subset of
// github.com/tmc/langchaingo/llms those handlers used, so a langchaingo
// model ports with a small adapter. The built-in models for OpenAI,
// Anthropic, Bedrock and Gemini are in this package too (NewOpenAI,
// NewAnthropic, NewBedrock, NewGemini).
package llms

import (
	"context"
	"errors"
)

// ErrEmptyResponse is returned when a model's reply has no content.
var ErrEmptyResponse = errors.New("llms: model returned no content")

// Model is a chat model. GenerateContent sends messages and returns the
// model's reply; a set CallOptions.StreamingFunc receives text deltas as
// they arrive, and the returned response is still the complete reply.
type Model interface {
	GenerateContent(ctx context.Context, messages []MessageContent, options ...CallOption) (*ContentResponse, error)
}

// ChatMessageType is a message's role.
type ChatMessageType string

const (
	ChatMessageTypeSystem ChatMessageType = "system"
	ChatMessageTypeHuman  ChatMessageType = "human"
	ChatMessageTypeAI     ChatMessageType = "ai"
	ChatMessageTypeTool   ChatMessageType = "tool"
)

// MessageContent is one message: a role and its content parts.
type MessageContent struct {
	Role  ChatMessageType
	Parts []ContentPart
}

// ContentPart is one piece of a message: TextContent, ImageURLContent,
// BinaryContent, ToolCall or ToolCallResponse.
type ContentPart interface{ isPart() }

// TextContent is text. Signature is an opaque provider value returned with
// the text that the next turn must send back unchanged (Gemini's thought
// signature, which can arrive on a part with no text); other models leave it
// empty. It holds raw bytes in a string so TextContent stays comparable.
type TextContent struct {
	Text      string
	Signature string
}

// ImageURLContent is an image by URL (including data: URLs).
type ImageURLContent struct {
	URL    string
	Detail string
}

// BinaryContent is inline data, used for images.
type BinaryContent struct {
	MIMEType string
	Data     []byte
}

// ToolCall is a tool call the model made, on an AI message. Signature is
// an opaque provider value returned with the call that the next turn must
// send back unchanged (Gemini's thought signature); other models leave it
// empty. It holds raw bytes in a string so ToolCall stays comparable.
type ToolCall struct {
	ID           string
	Type         string
	FunctionCall *FunctionCall
	Signature    string
}

// FunctionCall names the function and carries its JSON arguments.
type FunctionCall struct {
	Name      string
	Arguments string
}

// ToolCallResponse answers a ToolCall, on a tool message.
type ToolCallResponse struct {
	ToolCallID string
	Name       string
	Content    string
}

func (TextContent) isPart()      {}
func (ImageURLContent) isPart()  {}
func (BinaryContent) isPart()    {}
func (ToolCall) isPart()         {}
func (ToolCallResponse) isPart() {}

// Tool is a tool the model may call. Type is "function".
type Tool struct {
	Type     string
	Function *FunctionDefinition
}

// FunctionDefinition describes a function tool; Parameters is a JSON Schema.
type FunctionDefinition struct {
	Name        string
	Description string
	Parameters  any
}

// ContentResponse is a model's reply.
type ContentResponse struct {
	Choices []*ContentChoice
}

// ContentChoice is one choice of a reply. GenerationInfo carries token
// usage under the provider's key names (see the built-in models).
type ContentChoice struct {
	Content        string
	StopReason     string
	GenerationInfo map[string]any
	ToolCalls      []ToolCall
	// Parts, when set, is the choice's content in order (text and tool
	// calls); the conversation's AI message prefers it over Content and
	// ToolCalls.
	Parts []ContentPart
}

// CallOptions are the per-call settings. A nil pointer is unset; a set
// pointer is sent even when it is zero.
type CallOptions struct {
	Model            string
	MaxTokens        int
	Temperature      *float64
	TopP             *float64
	TopK             *int
	Seed             *int
	FrequencyPenalty *float64
	PresencePenalty  *float64
	StopWords        []string
	// ThinkingBudget, ThinkingLevel and MediaResolution are read by Gemini
	// only. ThinkingBudget is a token count (-1 dynamic, 0 off), ThinkingLevel
	// is MINIMAL, LOW, MEDIUM, HIGH or XHIGH, and MediaResolution is
	// MEDIA_RESOLUTION_LOW, _MEDIUM or _HIGH.
	ThinkingBudget  *int
	ThinkingLevel   string
	MediaResolution string
	// JSONMode asks for a JSON object reply where the provider supports it.
	JSONMode bool
	Tools    []Tool
	// StreamingFunc receives each text delta; returning an error stops the
	// call, which then returns that error.
	StreamingFunc func(ctx context.Context, chunk []byte) error
}

// CallOption sets a CallOptions field.
type CallOption func(*CallOptions)

// Apply returns the options with every opt applied.
func Apply(opts ...CallOption) CallOptions {
	var o CallOptions
	for _, opt := range opts {
		opt(&o)
	}
	return o
}

func WithModel(model string) CallOption { return func(o *CallOptions) { o.Model = model } }
func WithMaxTokens(n int) CallOption    { return func(o *CallOptions) { o.MaxTokens = n } }
func WithTemperature(t float64) CallOption {
	return func(o *CallOptions) { o.Temperature = &t }
}
func WithTopP(p float64) CallOption { return func(o *CallOptions) { o.TopP = &p } }
func WithTopK(k int) CallOption     { return func(o *CallOptions) { o.TopK = &k } }
func WithSeed(s int) CallOption     { return func(o *CallOptions) { o.Seed = &s } }
func WithFrequencyPenalty(p float64) CallOption {
	return func(o *CallOptions) { o.FrequencyPenalty = &p }
}
func WithPresencePenalty(p float64) CallOption {
	return func(o *CallOptions) { o.PresencePenalty = &p }
}
func WithStopWords(words []string) CallOption { return func(o *CallOptions) { o.StopWords = words } }
func WithJSONMode() CallOption                { return func(o *CallOptions) { o.JSONMode = true } }

// WithThinkingBudget sets the thinking token budget. The Gemini model sends it
// as thinkingConfig.thinkingBudget unless a thinking level is also set.
func WithThinkingBudget(n int) CallOption {
	return func(o *CallOptions) { o.ThinkingBudget = &n }
}

// WithThinkingLevel sets the thinking level, such as LOW or HIGH. The Gemini
// model sends it upper-cased as thinkingConfig.thinkingLevel, in place of a
// thinking budget.
func WithThinkingLevel(level string) CallOption {
	return func(o *CallOptions) { o.ThinkingLevel = level }
}

// WithMediaResolution sets the media resolution the Gemini model sends as
// generationConfig.mediaResolution.
func WithMediaResolution(r string) CallOption {
	return func(o *CallOptions) { o.MediaResolution = r }
}
func WithTools(tools []Tool) CallOption { return func(o *CallOptions) { o.Tools = tools } }
func WithStreamingFunc(f func(ctx context.Context, chunk []byte) error) CallOption {
	return func(o *CallOptions) { o.StreamingFunc = f }
}
