// SPDX-Licence-Identifier: EUPL-1.2

package main

import (
	"context"
	"sync"
	"time"

	core "github.com/dappcore/go"
	"github.com/dappcore/go-inference/go/serving"
	"github.com/dappcore/go-inference/gui/internal/serve"
	"github.com/wailsapp/wails/v3/pkg/application"
)

// serveStatusPoll is how often the tray refreshes the serve daemon's status.
const serveStatusPoll = 5 * time.Second

// ServeService is the Wails service backing the tray's `lem serve` controls. It
// wraps internal/serve — the status client, the managed-process controller and
// model discovery — and mirrors DockerService's shape (Start/Stop/GetSnapshot
// plus a background statusLoop) so the tray drives it identically.
type ServeService struct {
	client     *serve.Client
	manager    *serve.Manager
	modelsDirs []string

	mu     sync.RWMutex
	status serve.Status
}

// ServeSnapshot is the tray-facing serve state. Up comes from the live status
// probe; Managed reports whether this app spawned the running daemon (versus one
// started externally by lem.sh or launchd, which shows Up but not Managed).
type ServeSnapshot struct {
	Up        bool   `json:"up"`
	Managed   bool   `json:"managed"`
	ModelPath string `json:"modelPath"`
	ModelName string `json:"modelName"`
	Runtime   string `json:"runtime"`
}

// NewServeService builds a serve service for a daemon on addr (e.g. ":36911"),
// spawning lemBinary and discovering models under modelsDir. An empty modelsDir
// means the lem model store plus the Hugging Face cache; an empty lemBinary
// means a lem beside the app, else "lem" on PATH (serve.ResolveBinary).
func NewServeService(addr, lemBinary, modelsDir string) *ServeService {
	dirs := []string{modelsDir}
	if modelsDir == "" {
		dirs = []string{serve.DefaultModelsDir(), serve.HubCacheDir()}
	}
	return &ServeService{
		client:     serve.NewClient(statusURL(addr), readAdminToken),
		manager:    serve.NewManager(serve.ResolveBinary(lemBinary), addr),
		modelsDirs: dirs,
	}
}

// ServiceName returns the Wails service name.
func (s *ServeService) ServiceName() string { return "ServeService" }

// ServiceStartup starts the background status poll loop.
func (s *ServeService) ServiceStartup(ctx context.Context, options application.ServiceOptions) core.Result {
	core.Print(core.Stderr(), "ServeService started\n")
	go s.statusLoop(ctx)
	return core.Ok(nil)
}

// ServiceShutdown terminates a daemon this app spawned so quitting the tray does
// not leave an orphaned serve process. A daemon we did not spawn is untouched
// (Manager.Stop is a no-op there).
func (s *ServeService) ServiceShutdown() core.Result {
	return s.manager.Stop()
}

// Status probes the daemon and records the result. A client error (auth reject,
// transient failure) is folded to "down" for the tray — the status endpoint is
// the source of truth for up/down.
func (s *ServeService) Status(ctx context.Context) serve.Status {
	st, err := s.client.Status(ctx)
	if err != nil {
		st = serve.Status{Up: false}
	}
	s.mu.Lock()
	s.status = st
	s.mu.Unlock()
	return st
}

// GetSnapshot returns the last polled serve state for the tray.
func (s *ServeService) GetSnapshot() ServeSnapshot {
	s.mu.RLock()
	st := s.status
	s.mu.RUnlock()
	return ServeSnapshot{
		Up:        st.Up,
		Managed:   s.manager.Managed(),
		ModelPath: st.ModelPath,
		ModelName: serve.ModelName(st.ModelPath),
		Runtime:   st.Runtime,
	}
}

// ListModels returns the discoverable models the picker offers (walked fresh so
// a just-downloaded model appears without a restart).
func (s *ServeService) ListModels() []serve.Model {
	return serve.DiscoverAll(s.modelsDirs...)
}

// ServeModel is the page's "Start": serve modelPath, replacing a daemon this
// app started on another model. A serve started elsewhere (lem.sh, launchd) is
// left alone and reported as an error.
//
//	await Call.ByName('main.ServeService.ServeModel', path)
func (s *ServeService) ServeModel(modelPath string) error {
	if modelPath == "" {
		return core.E("ServeService.ServeModel", "pick a model first", nil)
	}
	snap := s.GetSnapshot()
	if snap.Up && !snap.Managed {
		return core.E("ServeService.ServeModel", "a lem serve this app didn't start is already running on that port", nil)
	}
	if snap.Managed {
		if r := s.manager.Stop(); !r.OK {
			return r.Err()
		}
	}
	if r := s.manager.Start(modelPath, "", ""); !r.OK {
		return r.Err()
	}
	return nil
}

// StopServe is the page's "Stop": the daemon this app started, if any.
func (s *ServeService) StopServe() error {
	if r := s.manager.Stop(); !r.OK {
		return r.Err()
	}
	return nil
}

// Start spawns a managed `lem serve` with optional chat model, embeddings model
// and scheduler mode. Empty scheduler means off; supported enabled values are
// serial, batch and interleave, matching the lem serve flag.
func (s *ServeService) Start(modelPath, embedModelPath, scheduler string) core.Result {
	return s.manager.Start(modelPath, embedModelPath, scheduler)
}

// Stop terminates the managed serve daemon.
func (s *ServeService) Stop() core.Result {
	return s.manager.Stop()
}

// IsUp reports whether the last poll saw the daemon running.
func (s *ServeService) IsUp() bool {
	s.mu.RLock()
	defer s.mu.RUnlock()
	return s.status.Up
}

func (s *ServeService) statusLoop(ctx context.Context) {
	s.Status(ctx)

	ticker := time.NewTicker(serveStatusPoll)
	defer ticker.Stop()

	for {
		select {
		case <-ctx.Done():
			return
		case <-ticker.C:
			s.Status(ctx)
		}
	}
}

// statusURL turns a serve listen address into the localhost admin base URL the
// client polls. A bare ":port" binds all interfaces, reached on 127.0.0.1; a
// host:port form is used as given.
func statusURL(addr string) string {
	if core.HasPrefix(addr, ":") {
		return "http://127.0.0.1" + addr
	}
	return "http://" + addr
}

// readAdminToken reads the serve admin Bearer token from its canonical file
// (~/Lethean/lem/admin.token), or "" when absent. Read fresh per poll so a token
// serve mints on first boot is picked up without restarting the tray.
func readAdminToken() string {
	return readTokenFile(serving.AdminTokenPath())
}

// readTokenFile reads and trims a Bearer token from path, returning "" for any
// read failure (a missing token file simply means serve has not run yet).
func readTokenFile(path string) string {
	r := core.ReadFile(path)
	if !r.OK {
		return ""
	}
	data, ok := r.Value.([]byte)
	if !ok {
		return ""
	}
	return core.Trim(string(data))
}
