package proxy

import (
	"os"
	"path/filepath"
	"reflect"
	"slices"
	"strings"
	"testing"

	"github.com/nchapman/lleme/internal/config"
)

func TestLlamaBuildArgsDefaults(t *testing.T) {
	t.Setenv("LLEME_HOME", t.TempDir())
	rt := NewLlamaRuntime(&config.Config{})
	backend := &Backend{
		ModelName: "user/repo:Q4_K_M",
		ModelPath: "/nonexistent/model.gguf",
		Port:      49152,
	}

	args := rt.BuildArgs(backend, "127.0.0.1")

	if !slices.Contains(args, "--no-ui") {
		t.Errorf("Expected --no-ui in args, got: %v", args)
	}
	if slices.Contains(args, "--no-webui") {
		t.Errorf("Expected deprecated --no-webui to be omitted, got: %v", args)
	}
	if slices.Contains(args, "--embeddings") {
		t.Errorf("Expected --embeddings to be omitted by default, got: %v", args)
	}

	// Explicit backend option enables --embeddings on demand (e.g. /v1/embeddings).
	embdBackend := &Backend{
		ModelName: "user/embed:Q4_K_M",
		ModelPath: "/nonexistent/embed.gguf",
		Port:      49153,
		Options:   map[string]any{"embeddings": true},
	}
	embdArgs := rt.BuildArgs(embdBackend, "127.0.0.1")
	if !slices.Contains(embdArgs, "--embeddings") {
		t.Errorf("Expected --embeddings when requested via backend options, got: %v", embdArgs)
	}
}

func TestLlamaBuildArgsTranslatesLegacyMlock(t *testing.T) {
	t.Setenv("LLEME_HOME", t.TempDir())
	rt := NewLlamaRuntime(&config.Config{
		LlamaCpp: config.LlamaCpp{Options: map[string]any{"mlock": true}},
	})
	backend := &Backend{
		ModelName: "user/repo:Q4_K_M",
		ModelPath: "/nonexistent/model.gguf",
		Port:      49152,
	}

	args := rt.BuildArgs(backend, "127.0.0.1")

	if slices.Contains(args, "--mlock") {
		t.Errorf("Expected --mlock to be dropped, got args: %v", args)
	}
	i := slices.Index(args, "--load-mode")
	if i < 0 || i+1 >= len(args) || args[i+1] != "mlock" {
		t.Errorf("Expected --load-mode mlock in args, got: %v", args)
	}
}

func TestTranslateLegacyOptions(t *testing.T) {
	tests := []struct {
		name     string
		in       map[string]any
		expected map[string]any
	}{
		{
			name:     "legacy mlock true becomes load-mode mlock",
			in:       map[string]any{"mlock": true},
			expected: map[string]any{"load-mode": "mlock"},
		},
		{
			name:     "legacy mlock false is dropped without adding load-mode",
			in:       map[string]any{"mlock": false},
			expected: map[string]any{},
		},
		{
			name:     "explicit load-mode wins over legacy mlock",
			in:       map[string]any{"mlock": true, "load-mode": "mmap+mlock"},
			expected: map[string]any{"load-mode": "mmap+mlock"},
		},
		{
			name:     "snake_case load_mode also suppresses legacy mlock",
			in:       map[string]any{"mlock": true, "load_mode": "mmap"},
			expected: map[string]any{"load_mode": "mmap"},
		},
		{
			name:     "non-bool mlock still dropped",
			in:       map[string]any{"mlock": "true"},
			expected: map[string]any{},
		},
		{
			name:     "legacy no-mmap true becomes load-mode none",
			in:       map[string]any{"no-mmap": true},
			expected: map[string]any{"load-mode": "none"},
		},
		{
			name:     "legacy snake_case no_mmap true becomes load-mode none",
			in:       map[string]any{"no_mmap": true},
			expected: map[string]any{"load-mode": "none"},
		},
		{
			name:     "legacy mmap false becomes load-mode none",
			in:       map[string]any{"mmap": false},
			expected: map[string]any{"load-mode": "none"},
		},
		{
			name:     "legacy mmap true becomes load-mode mmap",
			in:       map[string]any{"mmap": true},
			expected: map[string]any{"load-mode": "mmap"},
		},
		{
			name:     "legacy mmap true and mlock true becomes load-mode mmap+mlock",
			in:       map[string]any{"mmap": true, "mlock": true},
			expected: map[string]any{"load-mode": "mmap+mlock"},
		},
		{
			name:     "legacy no-mmap true and mlock true becomes load-mode mlock",
			in:       map[string]any{"no-mmap": true, "mlock": true},
			expected: map[string]any{"load-mode": "mlock"},
		},
		{
			name:     "legacy direct-io true becomes load-mode dio",
			in:       map[string]any{"direct-io": true},
			expected: map[string]any{"load-mode": "dio"},
		},
		{
			name:     "legacy snake_case direct_io true becomes load-mode dio",
			in:       map[string]any{"direct_io": true},
			expected: map[string]any{"load-mode": "dio"},
		},
		{
			name:     "legacy no-direct-io dropped without adding load-mode",
			in:       map[string]any{"no-direct-io": true},
			expected: map[string]any{},
		},
		{
			name:     "explicit load-mode wins over legacy no-mmap and direct-io",
			in:       map[string]any{"no-mmap": true, "direct-io": true, "load-mode": "auto"},
			expected: map[string]any{"load-mode": "auto"},
		},
		{
			name:     "removed defrag-thold dropped",
			in:       map[string]any{"defrag-thold": 0.1, "ctx-size": 4096},
			expected: map[string]any{"ctx-size": 4096},
		},
		{
			name:     "removed snake_case defrag_thold dropped",
			in:       map[string]any{"defrag_thold": 0.1},
			expected: map[string]any{},
		},
		{
			name:     "unrelated options untouched",
			in:       map[string]any{"ctx-size": 8192, "temp": 0.7},
			expected: map[string]any{"ctx-size": 8192, "temp": 0.7},
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			translateLegacyOptions(tt.in)
			if !reflect.DeepEqual(tt.in, tt.expected) {
				t.Errorf("translateLegacyOptions() = %v, want %v", tt.in, tt.expected)
			}
		})
	}
}

func TestBuildLlamaServerArgs(t *testing.T) {
	tests := []struct {
		name     string
		config   map[string]any
		expected map[string]string // flag -> value ("" for boolean flags)
	}{
		{
			name:     "nil config",
			config:   nil,
			expected: map[string]string{},
		},
		{
			name:     "empty config",
			config:   map[string]any{},
			expected: map[string]string{},
		},
		{
			name: "boolean true",
			config: map[string]any{
				"mlock": true,
			},
			expected: map[string]string{"mlock": ""},
		},
		{
			name: "boolean false omitted",
			config: map[string]any{
				"mlock": false,
			},
			expected: map[string]string{},
		},
		{
			name: "integer value",
			config: map[string]any{
				"parallel": 4,
			},
			expected: map[string]string{"parallel": "4"},
		},
		{
			name: "float64 whole number as int",
			config: map[string]any{
				"threads": float64(8),
			},
			expected: map[string]string{"threads": "8"},
		},
		{
			name: "float64 decimal",
			config: map[string]any{
				"temp": 0.7,
			},
			expected: map[string]string{"temp": "0.7"},
		},
		{
			name: "string value",
			config: map[string]any{
				"flash-attn": "off",
			},
			expected: map[string]string{"flash-attn": "off"},
		},
		{
			name: "empty string omitted",
			config: map[string]any{
				"api-key": "",
			},
			expected: map[string]string{},
		},
		{
			name: "multiple options",
			config: map[string]any{
				"parallel": float64(4),
				"mlock":    true,
				"threads":  float64(8),
			},
			expected: map[string]string{
				"parallel": "4",
				"mlock":    "",
				"threads":  "8",
			},
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			result := buildLlamaServerArgs(tt.config)
			resultMap := parseArgsToMap(result)

			if !reflect.DeepEqual(resultMap, tt.expected) {
				t.Errorf("buildLlamaServerArgs() = %v (parsed: %v), want %v", result, resultMap, tt.expected)
			}
		})
	}
}

// parseArgsToMap converts ["--flag", "value", "--bool"] to {"flag": "value", "bool": ""}
func parseArgsToMap(args []string) map[string]string {
	m := make(map[string]string)
	for i := 0; i < len(args); i++ {
		if key, ok := strings.CutPrefix(args[i], "--"); ok {
			if i+1 < len(args) && !strings.HasPrefix(args[i+1], "--") {
				m[key] = args[i+1]
				i++
			} else {
				m[key] = "" // boolean flag
			}
		}
	}
	return m
}

func TestSetStateChangeCallback(t *testing.T) {
	cfg := DefaultConfig()
	manager := NewModelManager(cfg, nil)

	callCount := 0
	manager.SetStateChangeCallback(func() {
		callCount++
	})

	// Verify callback is set (we can't trigger it without starting a real backend,
	// but we can verify the mechanism works)
	if manager.onStateChange == nil {
		t.Error("expected onStateChange callback to be set")
	}

	// Call it directly to verify it works
	manager.onStateChange()
	if callCount != 1 {
		t.Errorf("expected callback to be called once, got %d", callCount)
	}
}

func TestOptionsChanged(t *testing.T) {
	tests := []struct {
		name     string
		current  map[string]any
		new      map[string]any
		expected bool
	}{
		{
			name:     "both nil",
			current:  nil,
			new:      nil,
			expected: false,
		},
		{
			name:     "new nil",
			current:  map[string]any{"ctx-size": 4096},
			new:      nil,
			expected: false,
		},
		{
			name:     "new empty",
			current:  map[string]any{"ctx-size": 4096},
			new:      map[string]any{},
			expected: false,
		},
		{
			name:     "current nil new has values",
			current:  nil,
			new:      map[string]any{"ctx-size": 4096},
			expected: true,
		},
		{
			name:     "same values",
			current:  map[string]any{"ctx-size": 4096},
			new:      map[string]any{"ctx-size": 4096},
			expected: false,
		},
		{
			name:     "different values",
			current:  map[string]any{"ctx-size": 4096},
			new:      map[string]any{"ctx-size": 8192},
			expected: true,
		},
		{
			name:     "int vs float64 same value",
			current:  map[string]any{"ctx-size": 4096},
			new:      map[string]any{"ctx-size": float64(4096)},
			expected: false,
		},
		{
			name:     "new key added",
			current:  map[string]any{"ctx-size": 4096},
			new:      map[string]any{"ctx-size": 4096, "gpu-layers": 35},
			expected: true,
		},
		{
			name:     "non-server option ignored",
			current:  map[string]any{"ctx-size": 4096},
			new:      map[string]any{"ctx-size": 4096, "custom-option": "value"},
			expected: false,
		},
	}

	rt := NewLlamaRuntime(nil)
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			result := optionsChanged(rt, tt.current, tt.new)
			if result != tt.expected {
				t.Errorf("optionsChanged(%v, %v) = %v, want %v", tt.current, tt.new, result, tt.expected)
			}
		})
	}
}

// Each runtime has its own reload-worthy key list; only keys on the
// runtime's SignificantOptions list trigger a reload.
func TestOptionsChangedPerRuntime(t *testing.T) {
	// Keys off the llama list must not trigger a reload.
	cur := map[string]any{"turbo-kv": false}
	next := map[string]any{"turbo-kv": true}

	if optionsChanged(NewLlamaRuntime(nil), cur, next) {
		t.Error("llama: turbo-kv is not a llama option; should not trigger a reload")
	}

	// Symmetric check: flash-attn and embeddings matter to llama.
	cur = map[string]any{"flash-attn": "auto"}
	next = map[string]any{"flash-attn": "on"}
	if !optionsChanged(NewLlamaRuntime(nil), cur, next) {
		t.Error("llama: flash-attn change should trigger a reload")
	}

	if !optionsChanged(NewLlamaRuntime(nil), map[string]any{"ctx-size": 4096}, map[string]any{"ctx-size": 4096, "embeddings": true}) {
		t.Error("llama: enabling embeddings should trigger a reload")
	}
}

func TestHasStartupError(t *testing.T) {
	tests := []struct {
		name    string
		content string
		want    bool
	}{
		{
			name:    "normal startup log",
			content: "0.00.001 I srv server_run_i: model loaded\n0.00.002 I srv server_on_li: listening on http://127.0.0.1:49152\n",
			want:    false,
		},
		{
			name:    "error and failed",
			content: "E llama_model_load: error loading model: failed to load model\n",
			want:    true,
		},
		{
			name:    "could not load model",
			content: "could not load model from disk\n",
			want:    true,
		},
		{
			name:    "invalid CLI argument",
			content: "error: invalid argument: --defrag-thold\n",
			want:    true,
		},
		{
			name:    "invalid option value",
			content: "error while handling argument \"--load-mode\": invalid value\n",
			want:    true,
		},
		{
			name:    "exiting due to model loading error",
			content: "0.00.038 E srv server_run_i: exiting due to model loading error\n",
			want:    true,
		},
	}

	dir := t.TempDir()
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			path := filepath.Join(dir, strings.ReplaceAll(tt.name, " ", "_")+".log")
			if err := os.WriteFile(path, []byte(tt.content), 0644); err != nil {
				t.Fatal(err)
			}
			if got := hasStartupError(path); got != tt.want {
				t.Errorf("hasStartupError() = %v, want %v", got, tt.want)
			}
		})
	}
}

func TestOptionValuesEqual(t *testing.T) {
	tests := []struct {
		name string
		a, b any
		want bool
	}{
		{"int equal", 42, 42, true},
		{"int not equal", 42, 43, false},
		{"int vs float64 equal", 42, float64(42), true},
		{"float64 equal", 3.14, 3.14, true},
		{"float64 not equal", 3.14, 3.15, false},
		{"string equal", "test", "test", true},
		{"string not equal", "test", "other", false},
		{"bool equal", true, true, true},
		{"bool not equal", true, false, false},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got := optionValuesEqual(tt.a, tt.b)
			if got != tt.want {
				t.Errorf("optionValuesEqual(%v, %v) = %v, want %v", tt.a, tt.b, got, tt.want)
			}
		})
	}
}

func TestToFloat64(t *testing.T) {
	tests := []struct {
		name   string
		input  any
		want   float64
		wantOk bool
	}{
		{"int", 42, 42.0, true},
		{"int64", int64(42), 42.0, true},
		{"float64", 3.14, 3.14, true},
		{"float32", float32(3.14), float64(float32(3.14)), true},
		{"string", "42", 0, false},
		{"bool", true, 0, false},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got, ok := toFloat64(tt.input)
			if ok != tt.wantOk {
				t.Errorf("toFloat64(%v) ok = %v, want %v", tt.input, ok, tt.wantOk)
			}
			if ok && got != tt.want {
				t.Errorf("toFloat64(%v) = %v, want %v", tt.input, got, tt.want)
			}
		})
	}
}
