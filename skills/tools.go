package skills

import (
	"fmt"
	"reflect"
	"regexp"
	"sync"

	"github.com/launchdarkly/go-ai-sdk/aiserver"
	"github.com/launchdarkly/go-ai-sdk/internal/bridge"
)

func init() {
	// The core adds an attached skill's tools to the tools a handler receives.
	bridge.SkillTools = skillTools
}

// skillTools returns the tools of one attached skill, read through the core
// retrieval path so no usage is reported. The second value is false when no
// ready store answered — none is set, or the one set has not finished its
// first payload — so the caller merges no tools for that skill but can retry
// once the store is ready; it is false for every skill while the store is
// not initialized, even one it can already read, so a partially filled store
// never looks final. A ready store answers true even when the skill is
// unreadable or holds no tools: the envelope never changes, so a retry would
// find the same answer.
func skillTools(key string, version int) ([]aiserver.Tool, bool) {
	s := currentStore()
	if s == nil {
		return nil, false
	}
	res := resolveFromStore(s, key, version)
	if !storeIsInitialized(s) {
		// The store has not answered its first payload yet. This warns once
		// for the skill in this state; once the store is ready, an
		// unreadable skill warns once more on the unreadable kind.
		msg := fmt.Sprintf("skill '%s' version %d adds no tools yet (%s): the skill store is not initialized; a later run may offer them", safeKey(key), version, res.reason)
		warnOnce(toolWarning{key, version, "", warnNotReady}, msg, "reason", string(res.reason))
		return nil, false
	}
	if res.skill == nil {
		msg := fmt.Sprintf("skill '%s' version %d adds no tools (%s): %s", safeKey(key), version, res.reason, res.err)
		warnOnce(toolWarning{key, version, "", warnUnreadable}, msg, "reason", string(res.reason))
		return nil, true
	}
	return res.skill.tools, true
}

// decodeSkillTools reads an envelope's optional tools array with the
// per-entry rule kitParseAiConfig applies to config.tools. A malformed entry
// is dropped with a warning; the skill is still returned and no integrity
// signal is recorded, because contentHash does not cover tools.
func decodeSkillTools(key string, version int, v any, present bool) []aiserver.Tool {
	if !present {
		return nil
	}
	entries, ok := v.([]any)
	if !ok {
		warnOnce(toolWarning{key, version, "", warnNotArray}, fmt.Sprintf("skill '%s' version %d has a tools value that is not an array; no tools are offered", safeKey(key), version))
		return nil
	}
	var out []aiserver.Tool
	seen := map[string]bool{}
	for i, e := range entries {
		obj, _ := e.(map[string]any)
		name, nameOK := obj["name"].(string)
		tool := toolLabel(i, name)
		params, paramsOK := obj["parameters"].(map[string]any)
		var problem string
		switch {
		case !nameOK:
			problem = "has no string name"
		case !paramsOK:
			problem = "has no object parameters"
		case obj["type"] != "function":
			problem = `has a type that is not "function"`
		case seen[name]:
			problem = "repeats an earlier tool's name"
		}
		if problem != "" {
			warnOnce(toolWarning{key, version, tool, warnDropped}, fmt.Sprintf("skill '%s' version %d: tool %s %s and is dropped", safeKey(key), version, tool, problem))
			continue
		}
		seen[name] = true
		t := aiserver.Tool{Name: name, Type: "function", Parameters: deepCloneMap(params)}
		// A wrongly typed optional field is dropped, keeping the tool.
		if d, present := obj["description"]; present && d != nil {
			if t.Description, ok = d.(string); !ok {
				warnOnce(toolWarning{key, version, tool, warnBadDescription}, fmt.Sprintf("skill '%s' version %d: tool %s has a description that is not a string; it is offered without one", safeKey(key), version, tool))
			}
		}
		if cp, present := obj["customParameters"]; present && cp != nil {
			m, isMap := cp.(map[string]any)
			if !isMap {
				warnOnce(toolWarning{key, version, tool, warnBadCustomParameters}, fmt.Sprintf("skill '%s' version %d: tool %s has customParameters that is not an object; it is offered without them", safeKey(key), version, tool))
			}
			t.CustomParameters = deepCloneMap(m)
		}
		out = append(out, t)
	}
	return out
}

// The envelope for a key and version never changes and skills are read on
// every run, so each drop warns once per process (until aiserver.Shutdown).
var (
	toolWarnMu sync.Mutex
	toolWarned = map[toolWarning]bool{}
)

type toolWarning struct {
	key     string
	version int
	tool    string
	kind    int
}

const (
	warnUnreadable = iota
	warnNotReady   // the store is set but has not answered its first payload yet
	warnNotArray
	warnDropped
	warnBadDescription
	warnBadCustomParameters
)

func warnOnce(id toolWarning, msg string, attrs ...any) {
	toolWarnMu.Lock()
	seen := toolWarned[id]
	toolWarned[id] = true
	toolWarnMu.Unlock()
	if seen {
		return
	}
	attrs = append([]any{"skill_key", safeKey(id.key), "skill_version", id.version}, attrs...)
	if id.kind >= warnDropped {
		attrs = append(attrs, "tool", id.tool)
	}
	currentLogger().Warn(msg, attrs...)
}

func clearToolWarnings() {
	toolWarnMu.Lock()
	defer toolWarnMu.Unlock()
	clear(toolWarned)
}

// logSafeToolName is the shape a tool name must have to be quoted in a log
// line, so a name from the wire cannot inject into it.
var logSafeToolName = regexp.MustCompile(`^[A-Za-z0-9._-]{1,256}$`)

// toolLabel names a skill's tool by position, with its name only when the
// name is log-safe: tools[1] ('get-weather').
func toolLabel(i int, name string) string {
	if logSafeToolName.MatchString(name) {
		return fmt.Sprintf("tools[%d] ('%s')", i, name)
	}
	return fmt.Sprintf("tools[%d]", i)
}

// cloneTools deep-copies tools so no caller shares a schema map, slice or
// typed collection with a Skill. A schema that holds a cycle is copied as a
// cycle, never recursing without end.
// It never returns nil.
func cloneTools(tools []aiserver.Tool) []aiserver.Tool {
	out := make([]aiserver.Tool, len(tools))
	for i, t := range tools {
		t.Parameters = deepCloneMap(t.Parameters)
		t.CustomParameters = deepCloneMap(t.CustomParameters)
		out[i] = t
	}
	return out
}

func deepCloneMap(m map[string]any) map[string]any {
	if m == nil {
		return nil
	}
	c := &deepCloner{copies: map[cloneKey]any{}}
	return c.mapAny(m)
}

// deepCloner deep-copies one schema value. copies remembers every map and
// slice it has already copied: a value reachable twice is copied once and
// shared inside the copy, and a cycle is copied as a cycle instead of
// recursing until the stack overflows. A hand-built schema from NewSkill or
// a custom SkillStore can hold one; decoded envelopes cannot.
type deepCloner struct {
	copies map[cloneKey]any
}

// cloneKey identifies one collection being copied. A slice's pointer names
// only its first element, and a map's only its header, so the key carries
// the collection's type as well: two views of one array — fields[:1] and
// fields, or a named slice type and its underlying type — are different
// values and must be copied each at its own type and length.
type cloneKey struct {
	typ reflect.Type
	ptr uintptr
	len int // slices only; a map's header is already unique
}

func mapKey(v reflect.Value) cloneKey {
	return cloneKey{typ: v.Type(), ptr: v.Pointer()}
}

func sliceKey(v reflect.Value) cloneKey {
	return cloneKey{typ: v.Type(), ptr: v.Pointer(), len: v.Len()}
}

// remember records cloned as the copy of key's collection, so a later
// revisit of that collection inside the same clone returns it. A nil
// backing array (an empty slice) has no address to key on and is skipped.
func (c *deepCloner) remember(key cloneKey, cloned any) {
	if key.ptr != 0 {
		c.copies[key] = cloned
	}
}

func (c *deepCloner) mapAny(m map[string]any) map[string]any {
	out := make(map[string]any, len(m))
	c.remember(mapKey(reflect.ValueOf(m)), out)
	for k, v := range m {
		out[k] = c.value(v)
	}
	return out
}

func (c *deepCloner) sliceAny(s []any) []any {
	out := make([]any, len(s))
	c.remember(sliceKey(reflect.ValueOf(s)), out)
	for i, e := range s {
		out[i] = c.value(e)
	}
	return out
}

func (c *deepCloner) value(v any) any {
	switch x := v.(type) {
	case nil:
		return nil
	case map[string]any:
		if x == nil {
			return nil
		}
		if cloned, ok := c.copies[mapKey(reflect.ValueOf(x))]; ok {
			return cloned
		}
		return c.mapAny(x)
	case []any:
		if x == nil {
			return nil
		}
		if cloned, ok := c.copies[sliceKey(reflect.ValueOf(x))]; ok {
			return cloned
		}
		return c.sliceAny(x)
	}
	// A hand-built schema may hold typed collections ([]string,
	// map[string]string, []map[string]any); copy them keeping their type.
	return c.reflect(reflect.ValueOf(v)).Interface()
}

func (c *deepCloner) reflect(v reflect.Value) reflect.Value {
	switch v.Kind() {
	case reflect.Interface:
		if v.IsNil() {
			return v
		}
		out := reflect.New(v.Type()).Elem()
		out.Set(c.reflect(v.Elem()))
		return out
	case reflect.Map:
		if v.IsNil() {
			return v
		}
		if cloned, ok := c.copies[mapKey(v)]; ok {
			return reflect.ValueOf(cloned)
		}
		out := reflect.MakeMapWithSize(v.Type(), v.Len())
		c.remember(mapKey(v), out.Interface())
		for it := v.MapRange(); it.Next(); {
			out.SetMapIndex(it.Key(), c.reflect(it.Value()))
		}
		return out
	case reflect.Slice:
		if v.IsNil() {
			return v
		}
		if cloned, ok := c.copies[sliceKey(v)]; ok {
			return reflect.ValueOf(cloned)
		}
		out := reflect.MakeSlice(v.Type(), v.Len(), v.Len())
		c.remember(sliceKey(v), out.Interface())
		for i := range v.Len() {
			out.Index(i).Set(c.reflect(v.Index(i)))
		}
		return out
	case reflect.Array:
		out := reflect.New(v.Type()).Elem()
		for i := range v.Len() {
			out.Index(i).Set(c.reflect(v.Index(i)))
		}
		return out
	}
	return v
}
