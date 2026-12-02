package proxy

import (
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net"
	"net/http"
	"os"
	"strconv"
	"strings"
	"syscall"
	"testing"
	"time"

	"github.com/nchapman/lleme/internal/config"
)

// The lifecycle tests exercise the full backend machinery — process spawn,
// health polling, ready handoff, reuse, options reload, LRU eviction, idle
// unload, graceful stop — against a fake "llama-server". The fake is this
// test binary itself, re-exec'd with --fake-backend ADDR, which serves
// /health on the port the manager allocated for it.

const fakeBackendFlag = "--fake-backend"

func TestMain(m *testing.M) {
	for i, arg := range os.Args {
		if arg == fakeBackendFlag && i+1 < len(os.Args) {
			runFakeBackendProcess(os.Args[i+1])
			os.Exit(0)
		}
	}
	os.Exit(m.Run())
}

func runFakeBackendProcess(addr string) {
	mux := http.NewServeMux()
	mux.HandleFunc("/health", func(w http.ResponseWriter, _ *http.Request) {
		w.WriteHeader(http.StatusOK)
	})
	// Minimal OpenAI-compatible completion the proxy can pass through and
	// the Anthropic translator can convert back. A "slow":true marker holds
	// the request open so tests can exercise in-flight behavior.
	mux.HandleFunc("/v1/chat/completions", func(w http.ResponseWriter, r *http.Request) {
		body, _ := io.ReadAll(r.Body)
		var req map[string]any
		_ = json.Unmarshal(body, &req)
		if slow, _ := req["slow"].(bool); slow {
			time.Sleep(2 * time.Second)
		}
		w.Header().Set("Content-Type", "application/json")
		fmt.Fprint(w, `{"id":"chatcmpl-fake","object":"chat.completion","created":1700000000,"model":"fake",`+
			`"choices":[{"index":0,"message":{"role":"assistant","content":"hello from fake backend"},"finish_reason":"stop"}],`+
			`"usage":{"prompt_tokens":4,"completion_tokens":5,"total_tokens":9}}`)
	})
	mux.HandleFunc("/v1/completions", func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		fmt.Fprint(w, `{"id":"cmpl-fake","object":"text_completion","created":1700000000,"model":"fake",`+
			`"choices":[{"index":0,"text":"hello from fake backend","finish_reason":"stop"}],`+
			`"usage":{"prompt_tokens":2,"completion_tokens":5,"total_tokens":7}}`)
	})
	// Like llama-server, the embeddings endpoint only exists when the
	// process was launched with --embeddings, so a 200 through the proxy
	// proves the on-demand flag reached BuildArgs.
	for _, arg := range os.Args {
		if arg == "--embeddings" {
			mux.HandleFunc("/v1/embeddings", func(w http.ResponseWriter, _ *http.Request) {
				w.Header().Set("Content-Type", "application/json")
				fmt.Fprint(w, `{"object":"list","model":"fake",`+
					`"data":[{"object":"embedding","index":0,"embedding":[0.1,0.2,0.3]}],`+
					`"usage":{"prompt_tokens":2,"total_tokens":2}}`)
			})
			break
		}
	}
	ln, err := net.Listen("tcp", addr)
	if err != nil {
		// Manager treats an unbindable port as a startup failure.
		os.Exit(1)
	}
	// Blocks until the manager's SIGTERM kills us with the default
	// disposition (immediate exit), which cmd.Wait observes.
	_ = (&http.Server{Handler: mux}).Serve(ln)
}

// fakeRuntime is a Runtime whose "binary" is this test binary re-exec'd as
// the fake backend server.
type fakeRuntime struct{}

func (fakeRuntime) Kind() BackendKind          { return BackendKindLlama }
func (fakeRuntime) HFAppName() string          { return "llama.cpp" }
func (fakeRuntime) WorkingDir() string         { return "" }
func (fakeRuntime) IsStartupError(string) bool { return false }
func (fakeRuntime) SignificantOptions() []string {
	return []string{"ctx-size", "embeddings"}
}

func (fakeRuntime) BinaryPath() string {
	exe, err := os.Executable()
	if err != nil {
		panic(err)
	}
	return exe
}

func (fakeRuntime) BuildArgs(b *Backend, host string) []string {
	args := []string{fakeBackendFlag, net.JoinHostPort(host, strconv.Itoa(b.Port))}
	if b.Options["embeddings"] == true {
		args = append(args, "--embeddings")
	}
	return args
}

func (fakeRuntime) HealthURL(host string, port int) string {
	return fmt.Sprintf("http://%s:%d/health", host, port)
}

// writeFakeModel lays down a single-file GGUF model with gguf metadata under
// the given LLEME_HOME.
func writeFakeModel(t *testing.T, home, user, repo, quant string) {
	t.Helper()
	dir := fmt.Sprintf("%s/models/%s/%s", home, user, repo)
	if err := os.MkdirAll(dir, 0755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(fmt.Sprintf("%s/%s.gguf", dir, quant), []byte("gguf"), 0644); err != nil {
		t.Fatal(err)
	}
	meta := fmt.Sprintf("quants:\n  %s:\n    backend: gguf\n", quant)
	if err := os.WriteFile(dir+"/metadata.yaml", []byte(meta), 0644); err != nil {
		t.Fatal(err)
	}
}

// newLifecycleManager builds a manager backed by the fake runtime with two
// local models (alpha, beta) under an isolated LLEME_HOME.
func newLifecycleManager(t *testing.T, maxModels int) *ModelManager {
	t.Helper()
	home := t.TempDir()
	t.Setenv("LLEME_HOME", home)
	writeFakeModel(t, home, "testuser", "alpha", "Q4_K_M")
	writeFakeModel(t, home, "testuser", "beta", "Q8_0")

	old := newLlamaRuntime
	newLlamaRuntime = func(*config.Config) Runtime { return fakeRuntime{} }
	t.Cleanup(func() { newLlamaRuntime = old })

	cfg := DefaultConfig()
	cfg.MaxModels = maxModels
	cfg.StartupTimeout = 15 * time.Second
	return NewModelManager(cfg, &config.Config{})
}

func mustLoad(t *testing.T, m *ModelManager, query string, options map[string]any) *Backend {
	t.Helper()
	b, err := m.GetOrLoadBackend(query, options)
	if err != nil {
		t.Fatalf("GetOrLoadBackend(%q): %v", query, err)
	}
	return b
}

// backendSnapshot returns the registered backend regardless of status,
// unlike GetBackend which only exposes ready backends.
func backendSnapshot(m *ModelManager, name string) *Backend {
	m.mu.RLock()
	defer m.mu.RUnlock()
	return m.backends[name]
}

func processAlive(pid int) bool {
	proc, err := os.FindProcess(pid)
	if err != nil {
		return false
	}
	return proc.Signal(syscall.Signal(0)) == nil
}

func TestBackendLoadAndReuse(t *testing.T) {
	m := newLifecycleManager(t, 3)
	t.Cleanup(func() { _ = m.StopAllBackends() })

	b1 := mustLoad(t, m, "testuser/alpha", nil)
	defer b1.ReleaseRequest()
	if b1.GetStatus() != BackendReady {
		t.Fatalf("status = %s, want ready", b1.GetStatus())
	}
	if b1.PID() == 0 {
		t.Error("PID not set after ready")
	}

	// Second load of the same model must reuse the running backend.
	b2 := mustLoad(t, m, "alpha:Q4_K_M", nil)
	b2.ReleaseRequest()
	if b2 != b1 {
		t.Error("second GetOrLoadBackend returned a different backend instance")
	}
	if m.LoadedCount() != 1 {
		t.Errorf("LoadedCount = %d, want 1", m.LoadedCount())
	}

	// The fake backend process must actually be serving health.
	resp, err := (&http.Client{Timeout: 2 * time.Second}).Get(b1.Runtime.HealthURL("127.0.0.1", b1.Port))
	if err != nil {
		t.Fatalf("backend health check: %v", err)
	}
	resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		t.Errorf("backend health = %d, want 200", resp.StatusCode)
	}
}

func TestBackendOptionsReload(t *testing.T) {
	m := newLifecycleManager(t, 3)
	t.Cleanup(func() { _ = m.StopAllBackends() })

	b1 := mustLoad(t, m, "testuser/alpha", map[string]any{"ctx-size": 100})
	oldPID := b1.PID()
	oldPort := b1.Port
	b1.ReleaseRequest()

	// ctx-size is a significant option for the fake runtime: loading again
	// with a different value must restart the backend process.
	b2 := mustLoad(t, m, "testuser/alpha", map[string]any{"ctx-size": 200})
	defer b2.ReleaseRequest()
	if b2.PID() == oldPID {
		t.Error("backend was not restarted for changed significant option")
	}
	_ = oldPort
	if m.LoadedCount() != 1 {
		t.Errorf("LoadedCount = %d, want 1 (replaced in place)", m.LoadedCount())
	}
	if processAlive(oldPID) {
		t.Error("old backend process still alive after options reload")
	}

	// Same significant value again must reuse, not restart.
	pid := b2.PID()
	b3 := mustLoad(t, m, "testuser/alpha", map[string]any{"ctx-size": 200})
	b3.ReleaseRequest()
	if b3.PID() != pid {
		t.Error("backend restarted although significant options were unchanged")
	}
}

func TestBackendReloadBlockedByInFlight(t *testing.T) {
	m := newLifecycleManager(t, 3)
	t.Cleanup(func() { _ = m.StopAllBackends() })

	b1 := mustLoad(t, m, "testuser/alpha", map[string]any{"ctx-size": 100})

	// A reload for changed options must not SIGTERM a backend that is
	// serving an in-flight request; the new request fails with busy.
	if _, err := m.GetOrLoadBackend("testuser/alpha", map[string]any{"ctx-size": 200}); !errors.Is(err, ErrBackendBusy) {
		t.Fatalf("err = %v, want ErrBackendBusy", err)
	}
	if _, err := m.GetOrLoadBackendWithOverrides("testuser/alpha", map[string]any{"embeddings": true}); !errors.Is(err, ErrBackendBusy) {
		t.Fatalf("overrides err = %v, want ErrBackendBusy", err)
	}
	if m.GetBackend("testuser/alpha:Q4_K_M") != b1 || b1.GetStatus() != BackendReady {
		t.Fatal("busy backend was stopped or replaced")
	}
	if !processAlive(b1.PID()) {
		t.Fatal("busy backend process was killed")
	}

	// Once idle, the same reload proceeds.
	b1.ReleaseRequest()
	b2 := mustLoad(t, m, "testuser/alpha", map[string]any{"ctx-size": 200})
	b2.ReleaseRequest()
	if b2.PID() == b1.PID() {
		t.Error("reload after idle did not restart the backend")
	}
}

func TestOverridesReloadPreservesLoadOptions(t *testing.T) {
	m := newLifecycleManager(t, 3)
	t.Cleanup(func() { _ = m.StopAllBackends() })

	b1 := mustLoad(t, m, "testuser/alpha", map[string]any{"ctx-size": 100})
	oldPID := b1.PID()
	b1.ReleaseRequest()

	// Embeddings-style additive overrides must reload with the new flag
	// merged over the options the model was loaded with, not replace them.
	b2, err := m.GetOrLoadBackendWithOverrides("testuser/alpha", map[string]any{"embeddings": true})
	if err != nil {
		t.Fatalf("GetOrLoadBackendWithOverrides: %v", err)
	}
	if b2.PID() == oldPID {
		t.Error("backend was not restarted for embeddings override")
	}
	if got := b2.Options["ctx-size"]; got != 100 {
		t.Errorf("ctx-size = %v, want 100 preserved from original load", got)
	}
	if got := b2.Options["embeddings"]; got != true {
		t.Errorf("embeddings = %v, want true", got)
	}
	if _, ok := b1.Options["embeddings"]; ok {
		t.Error("merge mutated the original backend's options map")
	}

	b2.ReleaseRequest()

	// A plain chat request (nil options) reuses the merged backend.
	b3 := mustLoad(t, m, "testuser/alpha", nil)
	b3.ReleaseRequest()
	if b3 != b2 {
		t.Error("nil-options request reloaded instead of reusing")
	}

	// A second identical overrides request must also reuse, not reload:
	// the merged options already satisfy the overrides.
	b4, err := m.GetOrLoadBackendWithOverrides("testuser/alpha", map[string]any{"embeddings": true})
	if err != nil {
		t.Fatalf("second GetOrLoadBackendWithOverrides: %v", err)
	}
	b4.ReleaseRequest()
	if b4 != b2 {
		t.Error("repeated identical overrides reloaded the backend")
	}
}

func TestShutdownDoesNotClobberReplacement(t *testing.T) {
	// Both race orderings between cleanupFailedBackend / entry overwrite and
	// a concurrent StopBackend's shutdownBackend must leave the replacement
	// intact and release the old backend's port exactly once.
	for _, order := range []string{"cleanup-first", "overwrite-first"} {
		t.Run(order, func(t *testing.T) {
			m := newLifecycleManager(t, 3)
			t.Cleanup(func() { _ = m.StopAllBackends() })

			b1 := mustLoad(t, m, "testuser/alpha", nil)
			b1.ReleaseRequest()
			name := b1.ModelName

			if order == "cleanup-first" {
				m.cleanupFailedBackend(b1)
			}
			// A replacement takes the slot while b1's shutdown is pending.
			p2, err := m.portAllocator.Allocate()
			if err != nil {
				t.Fatal(err)
			}
			b2 := &Backend{ModelName: name, Port: p2, Status: BackendReady, ReadyChan: make(chan struct{})}
			m.mu.Lock()
			m.backends[name] = b2
			m.lruOrder = append([]string{name}, m.lruOrder...)
			m.mu.Unlock()

			if err := m.shutdownBackend(name, b1); err != nil {
				t.Fatalf("shutdownBackend: %v", err)
			}

			m.mu.Lock()
			current := m.backends[name]
			m.mu.Unlock()
			if current != b2 {
				t.Fatal("shutdown deleted the replacement backend")
			}
			m.portAllocator.mu.Lock()
			reserved := m.portAllocator.inUse[p2]
			oldReleased := !m.portAllocator.inUse[b1.Port]
			m.portAllocator.mu.Unlock()
			if !reserved {
				t.Error("shutdown released a port owned by the replacement")
			}
			if !oldReleased {
				t.Error("shutdown leaked the stopped backend's port")
			}
		})
	}
}

func TestHandoffReloadBlockedByInFlight(t *testing.T) {
	m := newLifecycleManager(t, 3)
	t.Cleanup(func() { _ = m.StopAllBackends() })

	type loadResult struct {
		b   *Backend
		err error
	}
	load := func(ctxSize int) <-chan loadResult {
		ch := make(chan loadResult, 1)
		go func() {
			b, err := m.GetOrLoadBackend("testuser/alpha", map[string]any{"ctx-size": ctxSize})
			ch <- loadResult{b, err}
		}()
		return ch
	}
	wait := func(ch <-chan loadResult) loadResult {
		t.Helper()
		select {
		case r := <-ch:
			return r
		case <-time.After(20 * time.Second):
			t.Fatal("concurrent load never returned")
			return loadResult{}
		}
	}

	first := load(100)
	// Catch the load mid-startup so the second request takes the
	// BackendStarting handoff path into finalizeReadyBackend.
	deadline := time.Now().Add(10 * time.Second)
	for {
		b := backendSnapshot(m, "testuser/alpha:Q4_K_M")
		if b != nil && b.GetStatus() == BackendStarting {
			break
		}
		if time.Now().After(deadline) {
			t.Fatal("backend never observed in starting state")
		}
		time.Sleep(2 * time.Millisecond)
	}
	second := load(200)

	r1, r2 := wait(first), wait(second)
	// Conflicting significant options: one request wins and holds the
	// reservation; the other must get ErrBackendBusy, never a killed backend.
	busy := 0
	var winner *Backend
	for _, r := range []loadResult{r1, r2} {
		switch {
		case r.err == nil:
			winner = r.b
		case errors.Is(r.err, ErrBackendBusy):
			busy++
		default:
			t.Fatalf("unexpected load error: %v", r.err)
		}
	}
	if busy != 1 || winner == nil {
		t.Fatalf("want one winner and one busy error, got winner=%v busy=%d (%v / %v)", winner != nil, busy, r1.err, r2.err)
	}
	if winner.GetStatus() != BackendReady || !processAlive(winner.PID()) {
		t.Fatal("winning backend was torn down")
	}
	winner.ReleaseRequest()
}

func TestLoadWaitsForStoppingBackend(t *testing.T) {
	m := newLifecycleManager(t, 3)
	t.Cleanup(func() { _ = m.StopAllBackends() })

	b1 := mustLoad(t, m, "testuser/alpha", nil)
	b1.ReleaseRequest()
	name := b1.ModelName
	// Ensure b1's process dies even if the test fails before shutting it down.
	t.Cleanup(func() { _ = m.shutdownBackend(name, b1) })
	b1.SetStatus(BackendStopping)

	type loadResult struct {
		b   *Backend
		err error
	}
	done := make(chan loadResult, 1)
	go func() {
		b, err := m.GetOrLoadBackend("testuser/alpha", nil)
		done <- loadResult{b, err}
	}()

	// A load arriving mid-stop must wait for the stop to finish, not
	// clobber the entry with a second backend for the same model.
	select {
	case <-done:
		t.Fatal("load proceeded while the backend was stopping")
	case <-time.After(200 * time.Millisecond):
	}
	if b := backendSnapshot(m, name); b != b1 {
		t.Fatal("stopping backend's entry was clobbered by a concurrent load")
	}

	if err := m.shutdownBackend(name, b1); err != nil {
		t.Fatalf("shutdownBackend: %v", err)
	}
	select {
	case r := <-done:
		if r.err != nil {
			t.Fatalf("load after stop: %v", r.err)
		}
		if r.b == b1 {
			t.Error("waiter received the stopped backend")
		}
		r.b.ReleaseRequest()
	case <-time.After(20 * time.Second):
		t.Fatal("waiter never woke after stop completed")
	}
}

func TestBackendLRUEviction(t *testing.T) {
	m := newLifecycleManager(t, 1)
	t.Cleanup(func() { _ = m.StopAllBackends() })

	alpha := mustLoad(t, m, "testuser/alpha", nil)
	alphaPID := alpha.PID()
	alpha.ReleaseRequest()

	// Slot limit is 1: loading beta must evict the idle alpha.
	beta := mustLoad(t, m, "testuser/beta", nil)
	defer beta.ReleaseRequest()

	if m.GetBackend("testuser/alpha:Q4_K_M") != nil {
		t.Error("alpha still loaded after LRU eviction")
	}
	if processAlive(alphaPID) {
		t.Error("evicted alpha process still alive")
	}
	if m.LoadedCount() != 1 {
		t.Errorf("LoadedCount = %d, want 1", m.LoadedCount())
	}
}

func TestBackendEvictionBlockedByInFlight(t *testing.T) {
	m := newLifecycleManager(t, 1)
	t.Cleanup(func() { _ = m.StopAllBackends() })

	alpha := mustLoad(t, m, "testuser/alpha", nil)
	defer alpha.ReleaseRequest() // hold the request slot for the whole test

	// All slots busy with an in-flight request: eviction must fail closed
	// rather than kill the backend mid-request.
	if _, err := m.GetOrLoadBackend("testuser/beta", nil); err == nil {
		t.Fatal("expected error when all model slots have in-flight requests")
	} else if !strings.Contains(err.Error(), "busy") {
		t.Errorf("err = %v, want slots-busy error", err)
	}
	if m.GetBackend("testuser/alpha:Q4_K_M") == nil {
		t.Error("alpha must stay loaded while its request is in flight")
	}
}

func TestBackendStopLifecycle(t *testing.T) {
	m := newLifecycleManager(t, 3)

	b := mustLoad(t, m, "testuser/alpha", nil)
	pid := b.PID()
	b.ReleaseRequest()

	if err := m.StopBackend("testuser/alpha:Q4_K_M"); err != nil {
		t.Fatalf("StopBackend: %v", err)
	}
	if processAlive(pid) {
		t.Error("backend process still alive after StopBackend")
	}
	if m.GetBackend("testuser/alpha:Q4_K_M") != nil {
		t.Error("backend still registered after StopBackend")
	}
	if m.LoadedCount() != 0 {
		t.Errorf("LoadedCount = %d, want 0", m.LoadedCount())
	}

	if err := m.StopBackend("testuser/alpha:Q4_K_M"); err == nil {
		t.Error("stopping an unknown backend must error")
	}
}

func TestStopIfIdle(t *testing.T) {
	m := newLifecycleManager(t, 3)

	b := mustLoad(t, m, "testuser/alpha", nil)

	// In-flight request pins the backend.
	if err := m.StopIfIdle("testuser/alpha:Q4_K_M"); err == nil {
		t.Fatal("StopIfIdle must refuse while a request is in flight")
	}
	b.ReleaseRequest()

	if err := m.StopIfIdle("testuser/alpha:Q4_K_M"); err != nil {
		t.Fatalf("StopIfIdle after release: %v", err)
	}
	if m.LoadedCount() != 0 {
		t.Errorf("LoadedCount = %d, want 0", m.LoadedCount())
	}
}

func TestIdleMonitorEvictsIdleBackend(t *testing.T) {
	m := newLifecycleManager(t, 3)

	b := mustLoad(t, m, "testuser/alpha", nil)
	b.ReleaseRequest()

	monitor := NewIdleMonitor(m, 50*time.Millisecond, 50*time.Millisecond)
	monitor.Start()
	defer monitor.Stop()

	deadline := time.Now().Add(5 * time.Second)
	for m.LoadedCount() != 0 && time.Now().Before(deadline) {
		time.Sleep(50 * time.Millisecond)
	}
	if m.LoadedCount() != 0 {
		t.Fatal("idle monitor did not unload the idle backend")
	}

	// A backend with an in-flight request must never be evicted by the monitor.
	busy := mustLoad(t, m, "testuser/beta", nil)
	defer busy.ReleaseRequest()
	time.Sleep(200 * time.Millisecond)
	if m.GetBackend("testuser/beta:Q8_0") == nil {
		t.Error("idle monitor evicted a backend with an in-flight request")
	}
}

func TestGetOrLoadBackendUnknownModel(t *testing.T) {
	m := newLifecycleManager(t, 3)

	_, err := m.GetOrLoadBackend("testuser/gamma", nil)
	if err == nil {
		t.Fatal("expected error for unknown model")
	}
	if _, ok := err.(*ModelNotFoundError); !ok {
		t.Errorf("err = %T (%v), want *ModelNotFoundError", err, err)
	}
}

func TestGetOrLoadBackendStartupFailure(t *testing.T) {
	home := t.TempDir()
	t.Setenv("LLEME_HOME", home)
	writeFakeModel(t, home, "testuser", "alpha", "Q4_K_M")

	// This runtime's child exits immediately (port 1 is unbindable), so the
	// manager must surface a startup failure promptly rather than waiting out
	// the full StartupTimeout.
	old := newLlamaRuntime
	newLlamaRuntime = func(*config.Config) Runtime { return brokenRuntime{} }
	t.Cleanup(func() { newLlamaRuntime = old })

	cfg := DefaultConfig()
	cfg.StartupTimeout = 10 * time.Second
	m := NewModelManager(cfg, &config.Config{})

	start := time.Now()
	if _, err := m.GetOrLoadBackend("testuser/alpha", nil); err == nil {
		t.Fatal("expected startup error for backend that never becomes healthy")
	}
	if elapsed := time.Since(start); elapsed >= 3*time.Second {
		t.Errorf("startup failure took %v, want fast exit detection well under StartupTimeout (%v)", elapsed, cfg.StartupTimeout)
	}
	if m.LoadedCount() != 0 {
		t.Errorf("LoadedCount = %d, want 0 after failed start", m.LoadedCount())
	}
}

// brokenRuntime spawns a child that can never bind its port.
type brokenRuntime struct{ fakeRuntime }

func (brokenRuntime) BuildArgs(b *Backend, host string) []string {
	return []string{fakeBackendFlag, net.JoinHostPort(host, "1")}
}
