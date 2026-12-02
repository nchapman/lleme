package proxy

import (
	"bufio"
	"fmt"
	"maps"
	"os"
	"strings"

	"github.com/nchapman/lleme/internal/config"
	"github.com/nchapman/lleme/internal/hf"
	"github.com/nchapman/lleme/internal/llama"
)

// LlamaRuntime implements Runtime for llama.cpp's llama-server.
type LlamaRuntime struct {
	appConfig *config.Config
}

// NewLlamaRuntime constructs a llama-server runtime. appConfig supplies the
// LlamaCpp.Options map that's merged into per-backend options at start time.
func NewLlamaRuntime(appConfig *config.Config) *LlamaRuntime {
	return &LlamaRuntime{appConfig: appConfig}
}

func (r *LlamaRuntime) Kind() BackendKind { return BackendKindLlama }

func (r *LlamaRuntime) HFAppName() string { return "llama.cpp" }

func (r *LlamaRuntime) BinaryPath() string { return llama.ServerPath() }

func (r *LlamaRuntime) WorkingDir() string { return config.BinPath() }

func (r *LlamaRuntime) HealthURL(host string, port int) string {
	return fmt.Sprintf("http://%s:%d/health", host, port)
}

func (r *LlamaRuntime) BuildArgs(backend *Backend, host string) []string {
	args := []string{
		"--model", backend.ModelPath,
		"--host", host,
		"--port", fmt.Sprintf("%d", backend.Port),
		"--no-ui", // Disable built-in web UI (lleme serves its own)
	}

	// Check for mmproj file (vision model support)
	if mmprojPath := findMMProjForModel(backend.ModelName); mmprojPath != "" {
		args = append(args, "--mmproj", mmprojPath)
	}

	// Apply template patches to work around llama-server issues.
	// See template.go for the patch registry and documentation.
	if templatePath, err := ExtractAndPatchTemplate(backend.ModelPath); err == nil && templatePath != "" {
		args = append(args, "--chat-template-file", templatePath)
	}

	// Merge config options with backend-specific options (backend overrides config)
	mergedOptions := make(map[string]any)
	if r.appConfig != nil {
		maps.Copy(mergedOptions, r.appConfig.LlamaCpp.Options)
	}
	maps.Copy(mergedOptions, backend.Options)
	translateLegacyOptions(mergedOptions)

	args = append(args, buildLlamaServerArgs(mergedOptions)...)
	return args
}

func (r *LlamaRuntime) IsStartupError(logPath string) bool {
	return hasStartupError(logPath)
}

// SignificantOptions returns llama-server flags that change model-load
// behavior. Sampling knobs (temp, top-p, ...) are overridable per-request
// and stay off the list — changing them shouldn't force a reload.
func (r *LlamaRuntime) SignificantOptions() []string {
	return []string{
		"ctx-size",
		"gpu-layers",
		"threads",
		"batch-size",
		"ubatch-size",
		"flash-attn",
		"mlock",
		"load-mode",
		"cache-type-k",
		"cache-type-v",
		"embeddings",
	}
}

// translateLegacyOptions rewrites or drops options for flags llama.cpp has
// removed so older user configs keep starting cleanly:
//   - --mlock, --mmap, --no-mmap, --direct-io, --no-direct-io were replaced
//     by --load-mode (auto, none, mmap, mlock, mmap+mlock, dio) in v0.4.1.
//   - --defrag-thold was removed in v1.0.0.
//
// An explicit load-mode / load_mode always wins; legacy keys are always
// dropped so removed flags are never passed to current llama-server builds.
func translateLegacyOptions(opts map[string]any) {
	_, hasKebab := opts["load-mode"]
	_, hasSnake := opts["load_mode"]
	if !hasKebab && !hasSnake {
		mlockVal, _ := boolOpt(opts, "mlock")
		mmapVal, hasMmap := boolOpt(opts, "mmap")
		noMmapVal, _ := boolOpt(opts, "no-mmap", "no_mmap")
		dioVal, _ := boolOpt(opts, "direct-io", "direct_io")

		mmapEnabled := hasMmap && mmapVal && !noMmapVal
		mmapDisabled := noMmapVal || (hasMmap && !mmapVal)

		switch {
		case mlockVal && mmapEnabled:
			opts["load-mode"] = "mmap+mlock"
		case mlockVal:
			opts["load-mode"] = "mlock"
		case dioVal:
			opts["load-mode"] = "dio"
		case mmapDisabled:
			opts["load-mode"] = "none"
		case mmapEnabled:
			opts["load-mode"] = "mmap"
		}
	}

	for _, legacyKey := range []string{
		"mlock",
		"mmap",
		"no-mmap",
		"no_mmap",
		"direct-io",
		"direct_io",
		"no-direct-io",
		"no_direct_io",
		"defrag-thold",
		"defrag_thold",
	} {
		delete(opts, legacyKey)
	}
}

func boolOpt(opts map[string]any, keys ...string) (bool, bool) {
	for _, k := range keys {
		if raw, ok := opts[k]; ok {
			if b, isBool := raw.(bool); isBool {
				return b, true
			}
		}
	}
	return false, false
}

// findMMProjForModel parses the model name and checks if an mmproj file exists.
// ModelName format: "user/repo:quant" (e.g., "ggml-org/gemma-3-4b-it-GGUF:Q4_K_M")
func findMMProjForModel(modelName string) string {
	parts := strings.Split(modelName, ":")
	if len(parts) != 2 {
		return ""
	}

	repoRef := parts[0]
	quant := parts[1]

	repoParts := strings.Split(repoRef, "/")
	if len(repoParts) != 2 {
		return ""
	}

	user := repoParts[0]
	repo := repoParts[1]

	return hf.FindMMProjFile(user, repo, quant)
}

// buildLlamaServerArgs converts the llama_server config map to command-line arguments.
func buildLlamaServerArgs(config map[string]any) []string {
	if config == nil {
		return nil
	}

	var args []string
	for key, value := range config {
		flag := "--" + key

		switch v := value.(type) {
		case bool:
			if v {
				args = append(args, flag)
			}
			// false booleans are omitted (use default)
		case int:
			args = append(args, flag, fmt.Sprintf("%d", v))
		case float64:
			// YAML parses numbers as float64, check if it's a whole number
			if v == float64(int(v)) {
				args = append(args, flag, fmt.Sprintf("%d", int(v)))
			} else {
				args = append(args, flag, fmt.Sprintf("%g", v))
			}
		case string:
			if v != "" {
				args = append(args, flag, v)
			}
		}
	}

	return args
}

func hasStartupError(logFile string) bool {
	file, err := os.Open(logFile)
	if err != nil {
		return false
	}
	defer file.Close()

	scanner := bufio.NewScanner(file)
	for scanner.Scan() {
		line := strings.ToLower(scanner.Text())
		if strings.Contains(line, "error") && strings.Contains(line, "failed") {
			return true
		}
		if strings.Contains(line, "could not load model") {
			return true
		}
		if strings.Contains(line, "error: invalid argument") ||
			strings.Contains(line, "error while handling argument") ||
			strings.Contains(line, "exiting due to") {
			return true
		}
	}
	return false
}
