package aiserver

import (
	"context"
	"errors"
	"reflect"
	"strings"
	"sync"

	"go.opentelemetry.io/otel/attribute"

	"github.com/launchdarkly/go-ai-sdk/internal/kitbase"
)

// errorTypeCancelled is the error.type of a call the application cancelled:
// its context was cancelled or its deadline passed, or it stopped reading a
// stream. TypeScript and Python use the same value.
const errorTypeCancelled = "cancelled"

// errorClassifier names a provider SDK's error: its type as the TypeScript
// and Python SDKs name it, and its HTTP status, 0 when it has none. ok is
// false for an error the classifier does not know.
type errorClassifier func(err error) (errorType string, statusCode int, ok bool)

var (
	classifiersMu sync.RWMutex
	classifiers   = map[string]errorClassifier{}
)

// kitRegisterErrorClassifier installs a provider error classifier under
// name. The provider wire packages register theirs at init, so core never
// imports a provider SDK. A second registration under one name replaces the
// first, so two packages that know one provider may both register it.
func kitRegisterErrorClassifier(name string, fn func(error) (string, int, bool)) {
	classifiersMu.Lock()
	defer classifiersMu.Unlock()
	classifiers[name] = fn
}

func classify(err error) (string, int, bool) {
	classifiersMu.RLock()
	for _, fn := range classifiers {
		if typ, status, ok := fn(err); ok {
			classifiersMu.RUnlock()
			return typ, status, true
		}
	}
	classifiersMu.RUnlock()
	return classifyByPackage(err)
}

// providerErrors are the provider SDK error types core recognizes without
// importing them, for a call the application makes itself (a code-defined
// prompt's Track) when no wire package has registered a classifier: the
// package path prefix, the type name, the int field that holds the HTTP
// status, and how the TypeScript and Python SDKs name the error.
var providerErrors = []struct {
	pkgPrefix, typeName, statusField string
	name                             func(status int) string
}{
	{"github.com/anthropics/anthropic-sdk-go", "Error", "StatusCode", kitbase.APIErrorClass},
	{"github.com/openai/openai-go", "Error", "StatusCode", kitbase.APIErrorClass},
	{"google.golang.org/genai", "APIError", "Code", func(int) string { return "ApiError" }},
}

// classifyByPackage walks err's chain for a providerErrors type.
func classifyByPackage(err error) (string, int, bool) {
	for err != nil {
		v := reflect.ValueOf(err)
		for v.Kind() == reflect.Pointer && !v.IsNil() {
			v = v.Elem()
		}
		if v.Kind() == reflect.Struct {
			t := v.Type()
			for _, p := range providerErrors {
				if t.Name() != p.typeName || !strings.HasPrefix(t.PkgPath(), p.pkgPrefix) {
					continue
				}
				f := v.FieldByName(p.statusField)
				if !f.IsValid() || !f.CanInt() {
					continue
				}
				status := int(f.Int())
				return p.name(status), status, true
			}
		}
		switch u := err.(type) {
		case interface{ Unwrap() error }:
			err = u.Unwrap()
		case interface{ Unwrap() []error }:
			for _, e := range u.Unwrap() {
				if typ, status, ok := classifyByPackage(e); ok {
					return typ, status, true
				}
			}
			return "", 0, false
		default:
			return "", 0, false
		}
	}
	return "", 0, false
}

// isCancelled reports whether a failure is the application's cancellation:
// the error is (or wraps) context.Canceled, context.DeadlineExceeded or a
// stream consumer stopping (errStreamAbandoned), or ctx is already done, so
// whatever the provider returned came of it.
func isCancelled(ctx context.Context, err error) bool {
	if errors.Is(err, context.Canceled) || errors.Is(err, context.DeadlineExceeded) || errors.Is(err, errStreamAbandoned) {
		return true
	}
	return ctx != nil && ctx.Err() != nil
}

// errorType is a failure's error.type: a registered provider classifier's
// name, else a known provider SDK error recognized by package path
// (providerErrors), else the code of an AWS-style API error, else the dynamic type name
// of the first error in the chain that is not a standard-library wrapper
// (fmt.Errorf, errors.Join). The name has no package or pointer, the Go form
// of a TypeScript class name: "errorString" for errors.New.
func errorType(err error) string {
	if typ, _, ok := classify(err); ok {
		return typ
	}
	var coded interface {
		ErrorCode() string
		ErrorMessage() string
	}
	if errors.As(err, &coded) {
		if code := coded.ErrorCode(); code != "" {
			return code
		}
	}
	if name := dynamicTypeName(err); name != "" {
		return name
	}
	return "Error"
}

// errorStatusCode is the HTTP status a failure carries, from a registered
// classifier or an error with an HTTPStatusCode method (AWS SDK responses).
func errorStatusCode(err error) (int, bool) {
	if _, status, ok := classify(err); ok && status > 0 {
		return status, true
	}
	var withStatus interface{ HTTPStatusCode() int }
	if errors.As(err, &withStatus) {
		if status := withStatus.HTTPStatusCode(); status > 0 {
			return status, true
		}
	}
	return 0, false
}

func dynamicTypeName(err error) string {
	if err == nil {
		return ""
	}
	t := reflect.TypeOf(err)
	for t.Kind() == reflect.Pointer {
		t = t.Elem()
	}
	wrapper := t.PkgPath() == "fmt" || (t.PkgPath() == "errors" && t.Name() == "joinError")
	if !wrapper {
		if t.Name() != "" {
			return t.Name()
		}
		return t.String()
	}
	switch u := err.(type) {
	case interface{ Unwrap() error }:
		if name := dynamicTypeName(u.Unwrap()); name != "" {
			return name
		}
	case interface{ Unwrap() []error }:
		for _, e := range u.Unwrap() {
			if name := dynamicTypeName(e); name != "" {
				return name
			}
		}
	}
	return t.Name()
}

// failureAttributes are the attributes a span ended by err carries:
// error.type cancelled and launchdarkly.run.cancelled for a cancellation,
// else the error's type and, when it has one, http.response.status_code.
func failureAttributes(ctx context.Context, err error) []attribute.KeyValue {
	if isCancelled(ctx, err) {
		return []attribute.KeyValue{
			attribute.String("error.type", errorTypeCancelled),
			attribute.Bool("launchdarkly.run.cancelled", true),
		}
	}
	attrs := []attribute.KeyValue{attribute.String("error.type", errorType(err))}
	if status, ok := errorStatusCode(err); ok {
		attrs = append(attrs, attribute.Int("http.response.status_code", status))
	}
	return attrs
}
