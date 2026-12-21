package googleadkagents

import (
	"testing"

	"google.golang.org/genai"
)

func TestBuildOutputSchemaKeepsAuthoredRootType(t *testing.T) {
	s := buildOutputSchema(map[string]any{"type": "array", "items": map[string]any{"type": "string"}})
	if s == nil {
		t.Fatal("array schema dropped")
	}
	if s.Type != genai.TypeArray {
		t.Errorf("authored array root became %q", s.Type)
	}
	if s.Items == nil || s.Items.Type != genai.TypeString {
		t.Errorf("items lost: %+v", s.Items)
	}
}

func TestBuildOutputSchemaDefaultsRootToObject(t *testing.T) {
	s := buildOutputSchema(map[string]any{"properties": map[string]any{"a": map[string]any{"type": "string"}}})
	if s == nil || s.Type != genai.TypeObject {
		t.Fatalf("untyped root with properties = %+v, want OBJECT", s)
	}
}

func TestBuildOutputSchemaLeavesAnyOfRootUntyped(t *testing.T) {
	s := buildOutputSchema(map[string]any{"anyOf": []any{map[string]any{"type": "string"}, map[string]any{"type": "integer"}}})
	if s == nil {
		t.Fatal("anyOf schema dropped")
	}
	if s.Type != "" || len(s.AnyOf) != 2 {
		t.Errorf("anyOf root = type %q anyOf %d, want untyped with 2 branches", s.Type, len(s.AnyOf))
	}
}

func TestBuildOutputSchemaNullableTypeArray(t *testing.T) {
	s := buildOutputSchema(map[string]any{
		"type":       []any{"object", "null"},
		"properties": map[string]any{"a": map[string]any{"type": []string{"string", "null"}}},
	})
	if s == nil {
		t.Fatal("nullable object schema dropped: outputFormat would be silently lost")
	}
	if s.Type != genai.TypeObject || s.Nullable == nil || !*s.Nullable {
		t.Errorf("root = type %q nullable %v, want OBJECT nullable", s.Type, s.Nullable)
	}
	a := s.Properties["a"]
	if a == nil || a.Type != genai.TypeString || a.Nullable == nil || !*a.Nullable {
		t.Errorf("nested nullable property = %+v, want nullable STRING", a)
	}
	if len(s.Required) != 1 || s.Required[0] != "a" {
		t.Errorf("required = %v, want [a]", s.Required)
	}
}

func TestBuildOutputSchemaMultiTypeArrayBecomesAnyOf(t *testing.T) {
	s := buildOutputSchema(map[string]any{"type": []any{"string", "integer", "null"}})
	if s == nil {
		t.Fatal("schema dropped")
	}
	if s.Type != "" || len(s.AnyOf) != 2 || s.Nullable == nil || !*s.Nullable {
		t.Errorf("got type %q anyOf %d nullable %v, want anyOf of 2 and nullable", s.Type, len(s.AnyOf), s.Nullable)
	}
}

func TestBuildOutputSchemaDoesNotMutateInput(t *testing.T) {
	in := map[string]any{"type": []any{"object", "null"}, "properties": map[string]any{"a": map[string]any{"type": "string"}}}
	_ = buildOutputSchema(in)
	if _, ok := in["type"].([]any); !ok {
		t.Errorf("caller's outputFormat was rewritten: %v", in["type"])
	}
}
