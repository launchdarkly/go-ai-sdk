package bedrockwire

import (
	"testing"

	"github.com/aws/aws-sdk-go-v2/aws"
	"github.com/aws/aws-sdk-go-v2/service/bedrockruntime"
	"github.com/aws/aws-sdk-go-v2/service/bedrockruntime/types"
)

func TestAliasNovaEmptyToolName(t *testing.T) {
	in := &bedrockruntime.ConverseInput{
		ModelId: aws.String("amazon.nova-pro-v1:0"),
		ToolConfig: &types.ToolConfiguration{Tools: []types.Tool{
			&types.ToolMemberToolSpec{Value: types.ToolSpecification{Name: aws.String("")}},
		}},
	}
	keys := AliasNovaTools(in, HandoffTools{})
	if got := aws.ToString(in.ToolConfig.Tools[0].(*types.ToolMemberToolSpec).Value.Name); got != "tool" {
		t.Errorf("tool name = %q, want tool", got)
	}
	if got, ok := keys["tool"]; !ok || got != "" {
		t.Errorf("reverse map = %v, want tool mapped to empty name", keys)
	}
}
