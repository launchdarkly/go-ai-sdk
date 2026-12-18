package aiserver

import (
	"encoding/json"
	"strings"
	"unicode"
	"unicode/utf8"

	"github.com/launchdarkly/go-ai-sdk/internal/kitbase"
)

// responseRead is what ResolvedPrompt.Track reads from the application's
// provider response.
type responseRead struct {
	ok     bool // the shape is known, so text is the output
	text   string
	model  string
	finish string
	usage  map[string]any // in a shape kitParseUsage reads; nil when unreported
}

func (r responseRead) spanUsage() kitbase.SpanUsage {
	if r.usage == nil {
		return kitbase.SpanUsage{Unreported: true}
	}
	u := kitParseUsage(r.usage)
	s := kitbase.SpanUsage{Input: u.Input, Output: u.Output}
	if u.InputDetails != nil {
		s.CacheRead, s.CacheCreation = u.InputDetails.CacheRead, u.InputDetails.CacheCreation
	}
	return s
}

// readResponse reads output text, usage, model and finish reason from the
// known response shapes, through their JSON form so core imports no provider
// SDK: OpenAI Chat Completions and Responses, Anthropic Messages, Bedrock
// Converse (the API's JSON or the AWS SDK's Go struct), the llms package's
// ContentResponse, a LangChain-style AI message ({content, usage_metadata})
// and a plain string. Go struct field names are matched with their first
// letter lowercased.
func readResponse(resp any) responseRead {
	var v any
	switch t := resp.(type) {
	case nil:
		return responseRead{}
	case string:
		return responseRead{ok: true, text: t}
	case []byte:
		if json.Unmarshal(t, &v) != nil {
			return responseRead{}
		}
	case json.RawMessage:
		if json.Unmarshal(t, &v) != nil {
			return responseRead{}
		}
	default:
		b, err := json.Marshal(resp)
		if err != nil || json.Unmarshal(b, &v) != nil {
			return responseRead{}
		}
	}
	m, _ := lowerFirstKeys(v).(map[string]any)
	if m == nil {
		return responseRead{}
	}
	r := responseRead{}
	r.model, _ = m["model"].(string)
	usage, _ := m["usage"].(map[string]any)
	switch {
	case isList(m["choices"]):
		return readChoices(r, m["choices"].([]any), usage)
	case isList(m["output"]): // OpenAI Responses
		var b strings.Builder
		for _, item := range m["output"].([]any) {
			im, _ := item.(map[string]any)
			if im["type"] != "message" {
				continue
			}
			for _, part := range list(im["content"]) {
				pm, _ := part.(map[string]any)
				if pm["type"] == "output_text" {
					s, _ := pm["text"].(string)
					b.WriteString(s)
				}
			}
		}
		r.ok, r.text = true, b.String()
		r.usage = pair(usage, "input_tokens", "output_tokens")
		return r
	case isMap(m["output"]): // Bedrock Converse
		out := m["output"].(map[string]any)
		msg, _ := out["message"].(map[string]any)
		if msg == nil {
			msg, _ = out["value"].(map[string]any) // the AWS SDK's union member
		}
		if msg == nil {
			return responseRead{}
		}
		var b strings.Builder
		for _, block := range list(msg["content"]) {
			bm, _ := block.(map[string]any)
			if s, ok := bm["text"].(string); ok {
				b.WriteString(s)
			} else if s, ok := bm["value"].(string); ok {
				b.WriteString(s)
			}
		}
		r.ok, r.text = true, b.String()
		if _, ok := usage["inputTokens"]; ok {
			r.usage = usage
		}
		r.finish, _ = m["stopReason"].(string)
		return r
	case isList(m["content"]): // Anthropic Messages
		var b strings.Builder
		for _, block := range m["content"].([]any) {
			bm, _ := block.(map[string]any)
			if bm["type"] == "text" {
				s, _ := bm["text"].(string)
				b.WriteString(s)
			}
		}
		r.ok, r.text = true, b.String()
		if _, ok := usage["input_tokens"]; ok {
			r.usage = usage
		}
		r.finish, _ = m["stop_reason"].(string)
		return r
	case isString(m["content"]): // a LangChain-style AI message
		r.ok, r.text = true, m["content"].(string)
		meta, _ := m["usage_metadata"].(map[string]any)
		r.usage = pair(meta, "input_tokens", "output_tokens")
		return r
	}
	return responseRead{}
}

// readChoices reads Chat Completions ({message: {content}}) or an llms
// ContentResponse ({content, generationInfo}).
func readChoices(r responseRead, choices []any, usage map[string]any) responseRead {
	first, _ := firstOf(choices).(map[string]any)
	if msg, ok := first["message"].(map[string]any); ok { // Chat Completions
		s, _ := msg["content"].(string)
		r.ok, r.text = true, s
		r.finish, _ = first["finish_reason"].(string)
		r.usage = pair(usage, "prompt_tokens", "completion_tokens") // cache-inclusive
		return r
	}
	var b strings.Builder
	for _, c := range choices {
		cm, _ := c.(map[string]any)
		s, ok := cm["content"].(string)
		if !ok {
			return responseRead{}
		}
		b.WriteString(s)
		if r.usage == nil {
			info, _ := cm["generationInfo"].(map[string]any)
			r.usage = generationUsage(info)
		}
	}
	r.ok, r.text = true, b.String()
	r.finish, _ = first["stopReason"].(string)
	return r
}

// generationUsage reads the llms models' GenerationInfo key families
// (first letter lowercased): Anthropic (inputTokens, uncached), OpenAI
// (promptTokens, cache-inclusive) and Bedrock (input_tokens).
func generationUsage(info map[string]any) map[string]any {
	if _, ok := info["inputTokens"]; ok {
		u := map[string]any{"inputTokens": info["inputTokens"], "outputTokens": info["outputTokens"]}
		for _, k := range []string{"cacheReadInputTokens", "cacheCreationInputTokens"} {
			if v, ok := info[k]; ok {
				u[k] = v
			}
		}
		return u
	}
	if u := pair(info, "promptTokens", "completionTokens"); u != nil {
		return u
	}
	return pair(info, "input_tokens", "output_tokens")
}

// pair maps two token counts to the {input, output} usage pair, which
// kitParseUsage takes as cache-inclusive; nil when in is absent.
func pair(m map[string]any, in, out string) map[string]any {
	i, ok := m[in]
	if !ok {
		return nil
	}
	o, _ := m[out]
	return map[string]any{"input": i, "output": o}
}

func lowerFirstKeys(v any) any {
	switch t := v.(type) {
	case map[string]any:
		out := make(map[string]any, len(t))
		for k, val := range t {
			r, n := utf8.DecodeRuneInString(k)
			key := k
			if unicode.IsUpper(r) {
				key = string(unicode.ToLower(r)) + k[n:]
			}
			if _, exists := out[key]; !exists || key == k {
				out[key] = lowerFirstKeys(val)
			}
		}
		return out
	case []any:
		for i, val := range t {
			t[i] = lowerFirstKeys(val)
		}
	}
	return v
}

func isList(v any) bool   { _, ok := v.([]any); return ok && len(v.([]any)) > 0 }
func isMap(v any) bool    { _, ok := v.(map[string]any); return ok }
func isString(v any) bool { _, ok := v.(string); return ok }
func list(v any) []any    { l, _ := v.([]any); return l }
func firstOf(l []any) any {
	if len(l) == 0 {
		return nil
	}
	return l[0]
}
