package bedrockwire

import (
	"maps"
	"regexp"
	"slices"
	"strconv"

	"github.com/aws/aws-sdk-go-v2/aws"
	"github.com/aws/aws-sdk-go-v2/service/bedrockruntime"
	"github.com/aws/aws-sdk-go-v2/service/bedrockruntime/types"
)

var novaModel = regexp.MustCompile(`(^|[./:])amazon\.nova([-.]|$)`)
var novaToolName = regexp.MustCompile(`^[a-zA-Z0-9_]{1,64}$`)
var nonNovaToolChar = regexp.MustCompile(`[^a-zA-Z0-9_]`)

// AliasNovaTools adapts the Converse request and returns its reverse name map.
func AliasNovaTools(in *bedrockruntime.ConverseInput) map[string]string {
	if !novaModel.MatchString(aws.ToString(in.ModelId)) {
		return nil
	}
	names := map[string]bool{}
	if in.ToolConfig != nil {
		for _, tool := range in.ToolConfig.Tools {
			if spec, ok := tool.(*types.ToolMemberToolSpec); ok {
				names[aws.ToString(spec.Value.Name)] = true
			}
		}
	}
	for _, msg := range in.Messages {
		for _, block := range msg.Content {
			if use, ok := block.(*types.ContentBlockMemberToolUse); ok {
				names[aws.ToString(use.Value.Name)] = true
			}
		}
	}
	aliases, keys := map[string]string{}, map[string]string{}
	for _, name := range slices.Sorted(maps.Keys(names)) {
		if novaToolName.MatchString(name) {
			continue
		}
		base := nonNovaToolChar.ReplaceAllString(name, "_")
		if base == "" {
			base = "_"
		}
		alias := base[:min(len(base), 64)]
		for n := 2; names[alias]; n++ {
			suffix := "_" + strconv.Itoa(n)
			alias = base[:min(len(base), 64-len(suffix))] + suffix
		}
		names[alias] = true
		aliases[name], keys[alias] = alias, name
	}
	if len(aliases) == 0 {
		return nil
	}
	if in.ToolConfig != nil {
		tc := *in.ToolConfig
		tc.Tools = slices.Clone(tc.Tools)
		for i, tool := range tc.Tools {
			if spec, ok := tool.(*types.ToolMemberToolSpec); ok {
				if alias, ok := aliases[aws.ToString(spec.Value.Name)]; ok {
					copy := *spec
					copy.Value.Name = aws.String(alias)
					tc.Tools[i] = &copy
				}
			}
		}
		if choice, ok := tc.ToolChoice.(*types.ToolChoiceMemberTool); ok {
			if alias, ok := aliases[aws.ToString(choice.Value.Name)]; ok {
				copy := *choice
				copy.Value.Name = aws.String(alias)
				tc.ToolChoice = &copy
			}
		}
		in.ToolConfig = &tc
	}
	in.Messages = slices.Clone(in.Messages)
	for i, msg := range in.Messages {
		in.Messages[i] = RenameToolUses(msg, aliases)
	}
	return keys
}

// RenameToolUses returns a message with just the mapped tool names changed.
func RenameToolUses(msg types.Message, names map[string]string) types.Message {
	cloned := false
	for i, block := range msg.Content {
		if use, ok := block.(*types.ContentBlockMemberToolUse); ok {
			if name, ok := names[aws.ToString(use.Value.Name)]; ok {
				if !cloned {
					msg.Content = slices.Clone(msg.Content)
					cloned = true
				}
				copy := *use
				copy.Value.Name = aws.String(name)
				msg.Content[i] = &copy
			}
		}
	}
	return msg
}
