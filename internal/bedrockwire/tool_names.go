package bedrockwire

import (
	"context"
	"maps"
	"regexp"
	"slices"
	"strconv"
	"strings"

	"github.com/aws/aws-sdk-go-v2/aws"
	"github.com/aws/aws-sdk-go-v2/service/bedrockruntime"
	"github.com/aws/aws-sdk-go-v2/service/bedrockruntime/types"
)

var novaModel = regexp.MustCompile(`(^|[./:])amazon\.nova([-.]|$)`)
var novaToolName = regexp.MustCompile(`^[a-zA-Z0-9_]{1,64}$`)
var nonNovaToolChar = regexp.MustCompile(`[^a-zA-Z0-9_]`)

// HandoffTools identifies trailing handoff specs and internal IDs for regular
// tools whose configured names are also handoff names.
type HandoffTools struct {
	Count      int
	RegularIDs map[int]string
}

type handoffToolsKey struct{}

// WithHandoffTools passes graph tool identities to the Bedrock request adapter.
func WithHandoffTools(ctx context.Context, handoffs HandoffTools) context.Context {
	return context.WithValue(ctx, handoffToolsKey{}, handoffs)
}

// HandoffToolsFromContext returns any graph tool identities for this turn.
func HandoffToolsFromContext(ctx context.Context) HandoffTools {
	handoffs, _ := ctx.Value(handoffToolsKey{}).(HandoffTools)
	return handoffs
}

// AliasNovaTools adapts the Converse request and returns its reverse name map.
func AliasNovaTools(in *bedrockruntime.ConverseInput, handoffs HandoffTools) map[string]string {
	if !novaModel.MatchString(aws.ToString(in.ModelId)) {
		return nil
	}
	regular, priority := map[string]string{}, map[string]string{}
	if in.ToolConfig != nil {
		for i, tool := range in.ToolConfig.Tools {
			if spec, ok := tool.(*types.ToolMemberToolSpec); ok {
				name := aws.ToString(spec.Value.Name)
				switch {
				case i >= len(in.ToolConfig.Tools)-handoffs.Count:
					priority[name] = name
				case handoffs.RegularIDs[i] != "":
					id := handoffs.RegularIDs[i]
					regular[id] = name
				default:
					regular[name] = name
				}
			}
		}
	}
	for _, msg := range in.Messages {
		for _, block := range msg.Content {
			if use, ok := block.(*types.ContentBlockMemberToolUse); ok {
				name := aws.ToString(use.Value.Name)
				if _, handoff := priority[name]; !handoff {
					if _, offered := regular[name]; !offered {
						regular[name] = name
					}
				}
			}
		}
	}
	aliases, keys := map[string]string{}, map[string]string{}
	taken := map[string]bool{}
	for _, group := range []map[string]string{priority, regular} {
		ids := slices.SortedFunc(maps.Keys(group), func(a, b string) int {
			if c := strings.Compare(group[a], group[b]); c != 0 {
				return c
			}
			return strings.Compare(a, b)
		})
		unchanged := map[string]bool{}
		for _, id := range ids {
			if name := group[id]; id == name && novaToolName.MatchString(name) && !taken[name] {
				taken[name], unchanged[id] = true, true
			}
		}
		for _, id := range ids {
			if unchanged[id] {
				continue
			}
			base := nonNovaToolChar.ReplaceAllString(group[id], "_")
			if base == "" {
				base = "tool"
			}
			alias := base[:min(len(base), 64)]
			for n := 2; taken[alias]; n++ {
				suffix := "_" + strconv.Itoa(n)
				alias = base[:min(len(base), 64-len(suffix))] + suffix
			}
			taken[alias] = true
			aliases[id], keys[alias] = alias, id
		}
	}
	if len(aliases) == 0 {
		return nil
	}
	if in.ToolConfig != nil {
		tc := *in.ToolConfig
		tc.Tools = slices.Clone(tc.Tools)
		for i, tool := range tc.Tools {
			if spec, ok := tool.(*types.ToolMemberToolSpec); ok {
				id := aws.ToString(spec.Value.Name)
				if regularID := handoffs.RegularIDs[i]; regularID != "" {
					id = regularID
				}
				if alias, ok := aliases[id]; ok {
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
