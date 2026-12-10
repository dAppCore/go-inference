# The LEM desktop app (`gui/`)

`gui/` is **LEM**, the desktop app: pick a local model, serve it, chat with it.
A second view, the lab, drives and watches training (metrics, the scoring agent,
the Docker stack). It is its own module, `github.com/dappcore/go-inference/gui`,
built on **Wails v3** with an Angular + Lit frontend (`gui/frontend/`), and it
resolves `github.com/dappcore/go-inference/go` and the rest of the estate from
released tags: it builds with `GOWORK=off`.

Source: `gui/`. The bridge to go-inference's libraries: `gui/internal/lem/`.

## Chat (the home view)

The model bar lists every model it can find, in lem's store
(`~/Lethean/lem/models`) and the Hugging Face cache (`$HF_HUB_CACHE`, else
`$HF_HOME/hub`, else `~/.cache/huggingface/hub`), named by repo id
(`mlx-community/gemma-4-e4b-it-4bit`). MTP drafters (`*-assistant*`) are left
out: `lem serve` pairs them by itself. Gemma 4 E4B is preselected.

**Serve** starts `lem serve --model <path>` on `:36911` (replacing a serve the
app started; one started elsewhere is left alone), and chat streams from it,
reasoning in the dim channel and the answer below. The serve only accepts
browser calls from the app's own window (`--cors wails://localhost,http://wails.localhost`).

The app finds `lem` as `LEM_BINARY`, else beside its own executable, else on
PATH. A plain (non-embed) `lem` needs its GPU kernels: when
`MLX_METALLIB_PATH` isn't set, the app points it at an `mlx.metallib` beside
the binary, in `../lib`, or in a dev tree's `build/dist/lib`.

## Architecture

`main.go` wires six Wails services, sets up the system tray and four windows,
and runs the app with the macOS activation policy set to *accessory* (a
menu-bar/tray app, no dock icon). Configuration is read from the environment
(see below), with sensible fallbacks.

### Services

| Service | File | Role |
|---------|------|------|
| `DashboardService` | `dashboard.go` | reads training + generation metrics, exposes snapshots to the frontend |
| `AgentRunner` | `agent_runner.go` | starts/stops the scoring agent loop |
| `DockerService` | `docker.go` | controls the Docker Compose stack (Forgejo, InfluxDB, inference) |
| `ContainerService` | `container_apple.go` | controls a single Apple container via go-container |
| `ServeService` | `serve.go` | finds models, starts/stops the managed `lem serve`, polls its status |
| `TrayService` | `tray.go` | the system tray icon, menu, and aggregate snapshot |

#### DashboardService

Bridges the metrics store for the UI. On startup it runs a refresh loop **every
30 seconds** that queries InfluxDB (through the `lem.InfluxClient` bridge) for:

- `training_status` — per-model run progress (model, run id, status, iteration,
  total iterations, pct)
- `training_loss` — latest train loss per model
- `golden_gen_progress` and `expansion_progress` — dataset-generation progress
- `capability_score` — the model inventory (name, label/tag, accuracy,
  iteration)

`GetSnapshot` returns the assembled `DashboardSnapshot`; `RunQuery` runs an
ad-hoc SQL query against the read-only DuckDB metrics store (`lem.OpenDB`) when a
`LEM_DB` path is configured.

#### AgentRunner

Wraps the scoring agent for desktop use with `Start` / `Stop` / `IsRunning` /
`CurrentTask`. `Start` builds CLI-style args from its config
(`--api-url`, `--influx`, `--influx-db`, `--m3-host`, `--base-model`,
`--work-dir`) and runs `lem.RunAgent(args)` in a background goroutine; that call
blocks until the loop exits. Note: the agent loop does not yet honour context
cancellation, so `Stop` marks the runner stopped but the underlying loop is not
interrupted mid-flight (flagged in the code).

#### DockerService

Manages the LEM Docker Compose stack. `Start`/`Stop` shell out to
`docker compose -f <deploy>/docker-compose.yml up -d` / `down` (via
`golang.org/x/sys/execabs`), with per-service start/stop/restart, `Logs`, and
`Pull`. A status loop **every 15 seconds** parses `docker compose ps --format
json` into per-service `ContainerStatus`.

#### ContainerService

The first slice toward shipping the LEM Runtime GUI on the App Store via **Apple
Containerisation**. It mirrors `DockerService`'s shape but is backed by
go-container's `AppleProvider` (the `container` CLI shipped with macOS 26+)
rather than `docker compose`, and it runs **alongside** DockerService rather than
replacing it. `Start` launches a detached OCI container (default image
`docker.io/library/alpine:latest`), with `Stop`/`Restart`/`Logs`/`GetStatus` and
a 15-second status loop that prefers the provider's tracked set and falls back to
a CLI inspect.

#### TrayService

Owns the system tray. `GetSnapshot` aggregates the other services into a
`TraySnapshot` (stack running, contained running + status, agent running + task,
training rows, generation stats, models, docker service count). The tray menu
offers: Start/Stop Services (Docker stack), Start/Stop Contained Service,
Start/Stop Scoring Agent, Open Dashboard / Workbench / Forge (opens
`http://localhost:3000` in the browser), a Training submenu, Settings, and Quit.

### Windows and frontend

The frontend is one Angular app (`gui/frontend/src`, standalone, zoneless,
signals throughout) that hosts the design pack's Lit components
(`gui/frontend/lit`). It calls the Go services by name through the runtime the
app serves itself (`/wails/runtime.js`, `Call.ByName("main.ServeService.ListModels")`),
and loads nothing from the network: fonts and icons are bundled from npm. The
built `gui/frontend/dist` is committed and embedded.

`tray.go` registers the windows: `tray-panel` (frameless, attached to the tray
icon), `dashboard` (titled "LEM", shown on launch), `workbench` and
`settings`. The SPA has no router, so every window renders the same app.

## The `gui/internal/lem` bridge

`gui/internal/lem/lem.go` is the shim between the desktop GUI and go-inference's
consolidated packages. It is the new home of what the GUI used to import from
`dappco.re/lthn/lem/pkg/lem` before the AI features consolidated into
go-inference:

- the metrics client + DuckDB store now live in `github.com/dappcore/go-inference/go/eval/datapipe`,
- the scoring agent loop in `github.com/dappcore/go-inference/go/agent`.

The shim keeps the GUI's call sites (`lem.NewInfluxClient`, `lem.OpenDB`,
`lem.InfluxClient`, `lem.DB`, `lem.RunAgent`) intact, and adapts datapipe's
`core.Result` returns into the `(value, error)` pairs the dashboard code expects.

## Configuration (environment)

| Variable | Default | Used for |
|----------|---------|----------|
| `INFLUX_URL` | `http://localhost:8181` | metrics source |
| `INFLUX_DB` | `training` | metrics database |
| `LEM_API_URL` | `http://localhost:8080` | inference/API endpoint for the agent |
| `M3_HOST` | `10.69.69.108` | remote MLX host for the scoring agent |
| `BASE_MODEL` | `deepseek-ai/DeepSeek-R1-Distill-Qwen-7B` | agent base model |
| `LEM_DB` | `""` | DuckDB metrics store path (enables `RunQuery`) |
| `WORK_DIR` | `<tmp>/scoring-agent` | scoring-agent work directory |
| `LEM_DEPLOY_DIR` | auto-detected | directory holding `docker-compose.yml` |
| `LEM_CONTAINER_NAME` | `lem-contained` | Apple container name |
| `LEM_CONTAINER_IMAGE` | (unset → `alpine:latest`) | Apple container image |
| `LEM_BINARY` | beside the app, else `lem` on PATH | the `lem` the app serves with |
| `LEM_SERVE_ADDR` | `:36911` | where the managed `lem serve` listens |
| `LEM_MODELS_DIR` | lem's store + the Hugging Face cache | where the model bar looks |

`LEM_DEPLOY_DIR` is auto-located by `findDeployDir`: it looks for a `deploy/`
directory containing `docker-compose.yml` next to the executable, then relative
to the working directory, falling back to the literal `deploy`. That deploy tree
(the Compose stack) is not part of this repository, so the Docker features expect
it to be provided at deploy time.

## Building

```bash
cd gui/frontend && npm ci && npx ng build   # only when the frontend changed: dist/ is committed
cd gui && go build -o lem-gui .             # or: wails3 build
LEM_BINARY=$PWD/../bin/lem ./lem-gui        # a dev-tree lem; its metallib is found for it
```

CI runs the gui suite on macOS (`go test ./...` in `gui/`).
