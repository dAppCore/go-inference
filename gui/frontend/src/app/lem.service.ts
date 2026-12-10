// SPDX-Licence-Identifier: EUPL-1.2

import { Injectable, signal } from '@angular/core';

/* The Go-side wire shapes (gui/tray.go, dashboard.go, docker.go). */
export interface TrainingRow {
  model: string;
  runId: string;
  status: string;
  iteration: number;
  totalIters: number;
  pct: number;
  loss: number;
}
export interface GenerationStats {
  goldenCompleted: number;
  goldenTarget: number;
  goldenPct: number;
  expansionCompleted: number;
  expansionTarget: number;
  expansionPct: number;
}
export interface ModelRow {
  name: string;
  tag: string;
  accuracy: number;
  iterations: number;
  status: string;
}
export interface ContainerStatus {
  name: string;
  image: string;
  status: string;
  health: string;
  ports: string;
  running: boolean;
}
export interface TraySnapshot {
  stackRunning: boolean;
  containedRunning: boolean;
  agentRunning: boolean;
  agentTask: string;
  training: TrainingRow[];
  generation: GenerationStats;
  models: ModelRow[];
  dockerServices: number;
}

/* The Wails v3 binding surface the embedded page sees. */
interface WailsBindings {
  main: {
    TrayService: {
      GetSnapshot(): Promise<TraySnapshot>;
      StartStack(): Promise<void>;
      StopStack(): Promise<void>;
      StartAgent(): Promise<void>;
      StopAgent(): Promise<void>;
    };
    DockerService: {
      GetStatus(): Promise<{ running: boolean; services: Record<string, ContainerStatus> }>;
    };
  };
}

const emptySnapshot: TraySnapshot = {
  stackRunning: false,
  containedRunning: false,
  agentRunning: false,
  agentTask: '',
  training: [],
  generation: {
    goldenCompleted: 0,
    goldenTarget: 0,
    goldenPct: 0,
    expansionCompleted: 0,
    expansionTarget: 0,
    expansionPct: 0,
  },
  models: [],
  dockerServices: 0,
};

/** The local lem serve, as ServeService reports it. */
export interface ServeSnapshot {
  up: boolean;
  managed: boolean;
  modelPath: string;
  modelName: string;
  runtime: string;
}

/** A model the picker offers (lem's store and the Hugging Face cache). */
export interface LocalModel {
  name: string;
  path: string;
  type: string;
  quant: number;
}

/** The model the picker starts on when nothing is serving yet. */
const preferredModel = /gemma-4-e4b-it-4bit$/i;

/**
 * The Wails-bindings bridge as Angular signals: one poll loop feeds the whole
 * dashboard. Outside the Wails webview (ng serve in a plain browser) the
 * bindings are absent — state stays empty and `bridge` reports it honestly.
 */
@Injectable({ providedIn: 'root' })
export class LemService {
  readonly snapshot = signal<TraySnapshot>(emptySnapshot);
  readonly services = signal<ContainerStatus[]>([]);
  readonly bridge = signal<'connected' | 'absent'>('absent');
  readonly error = signal('');
  readonly updatedAt = signal('');

  readonly serve = signal<ServeSnapshot>({ up: false, managed: false, modelPath: '', modelName: '', runtime: '' });
  readonly localModels = signal<LocalModel[]>([]);
  /** The picker's choice: what's serving, else Gemma 4 E4B, else any Gemma 4. */
  readonly chosenModel = signal('');
  readonly serveBusy = signal(false);
  readonly serveError = signal('');

  /* Inside the app the page is served from Wails' own origin (wails://localhost,
     or http://wails.localhost on Windows); anywhere else there is no Go side. */
  readonly inWails =
    location.protocol === 'wails:' || location.hostname === 'wails.localhost';

  /* The Go services, called by name through the runtime the app itself serves
     (/wails/runtime.js, always the Go side's own version): "main.TrayService.GetSnapshot".
     v3 has no window.go: that was v2. */
  private runtime?: Promise<{ Call: { ByName(name: string, ...args: unknown[]): Promise<unknown> } }>;

  private call<T>(name: string, ...args: unknown[]): Promise<T> {
    const url = '/wails/runtime.js';
    this.runtime ??= import(/* @vite-ignore */ url);
    return this.runtime.then((rt) => rt.Call.ByName('main.' + name, ...args) as Promise<T>);
  }

  private readonly calls: WailsBindings['main'] = {
    TrayService: {
      GetSnapshot: () => this.call<TraySnapshot>('TrayService.GetSnapshot'),
      StartStack: () => this.call<void>('TrayService.StartStack'),
      StopStack: () => this.call<void>('TrayService.StopStack'),
      StartAgent: () => this.call<void>('TrayService.StartAgent'),
      StopAgent: () => this.call<void>('TrayService.StopAgent'),
    },
    DockerService: {
      GetStatus: () =>
        this.call<{ running: boolean; services: Record<string, ContainerStatus> }>('DockerService.GetStatus'),
    },
  };

  private get bindings(): WailsBindings['main'] | null {
    return this.inWails ? this.calls : null;
  }

  constructor() {
    void this.refresh();
    setInterval(() => void this.refresh(), 10_000);
    void this.loadModels();
    void this.refreshServe();
    setInterval(() => void this.refreshServe(), 2_000);
  }

  async loadModels(): Promise<void> {
    if (!this.inWails) return;
    try {
      const models = (await this.call<LocalModel[]>('ServeService.ListModels')) ?? [];
      this.localModels.set(models);
      if (this.chosenModel() === '') {
        const pick =
          models.find((m) => preferredModel.test(m.name)) ?? models.find((m) => m.type.startsWith('gemma4')) ?? models[0];
        if (pick) this.chosenModel.set(pick.path);
      }
    } catch (err) {
      this.serveError.set(String(err));
    }
  }

  async refreshServe(): Promise<void> {
    if (!this.inWails) return;
    try {
      const snap = await this.call<ServeSnapshot>('ServeService.GetSnapshot');
      this.serve.set(snap);
      if (snap.up && snap.modelPath && !this.serveBusy()) this.chosenModel.set(snap.modelPath);
    } catch {
      /* the next poll retries */
    }
  }

  /** Serve the picked model (replacing one this app started). */
  async serveChosen(): Promise<void> {
    const path = this.chosenModel();
    if (!path || this.serveBusy()) return;
    this.serveBusy.set(true);
    this.serveError.set('');
    try {
      await this.call<void>('ServeService.ServeModel', path);
      // Loading takes seconds; poll until the daemon reports this model up.
      for (let i = 0; i < 120; i++) {
        await new Promise((r) => setTimeout(r, 1000));
        await this.refreshServe();
        if (this.serve().up && this.serve().modelPath === path) break;
      }
      if (!this.serve().up) this.serveError.set('lem serve did not come up — check the terminal log');
    } catch (err) {
      this.serveError.set(String(err));
    } finally {
      this.serveBusy.set(false);
    }
  }

  async stopServe(): Promise<void> {
    this.serveBusy.set(true);
    try {
      await this.call<void>('ServeService.StopServe');
    } catch (err) {
      this.serveError.set(String(err));
    } finally {
      this.serveBusy.set(false);
      await this.refreshServe();
    }
  }

  async refresh(): Promise<void> {
    const b = this.bindings;
    if (!b) {
      this.bridge.set('absent');
      return;
    }
    this.bridge.set('connected');
    try {
      const snap = await b.TrayService.GetSnapshot();
      this.snapshot.set({ ...snap, training: snap.training ?? [], models: snap.models ?? [] });
      const docker = await b.DockerService.GetStatus();
      this.services.set(Object.values(docker.services ?? {}));
      this.error.set('');
      this.updatedAt.set(new Date().toLocaleTimeString());
    } catch (err) {
      this.error.set(String(err));
    }
  }

  async toggleStack(): Promise<void> {
    const b = this.bindings;
    if (!b) return;
    try {
      if (this.snapshot().stackRunning) {
        await b.TrayService.StopStack();
      } else {
        await b.TrayService.StartStack();
      }
    } catch (err) {
      this.error.set(String(err));
    }
    setTimeout(() => void this.refresh(), 1000);
  }

  async toggleAgent(): Promise<void> {
    const b = this.bindings;
    if (!b) return;
    try {
      if (this.snapshot().agentRunning) {
        await b.TrayService.StopAgent();
      } else {
        await b.TrayService.StartAgent();
      }
    } catch (err) {
      this.error.set(String(err));
    }
    setTimeout(() => void this.refresh(), 500);
  }
}
