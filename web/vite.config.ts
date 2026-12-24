import fs from "node:fs";
import path from "node:path";
import { spawn, type ChildProcessWithoutNullStreams } from "node:child_process";
import type { IncomingMessage, ServerResponse } from "node:http";
import { defineConfig, type Plugin } from "vite";

interface ReplayEntry {
  path: string;
  name: string;
  weapon: string;
  size: number;
  mtimeMs: number;
}

interface ReplayVersionGroup {
  version: string;
  mtimeMs: number;
  replays: ReplayEntry[];
}

function boutPriority(name: string): number {
  const u = name.toUpperCase();
  if (u.includes("GOLD") || u.includes("FINAL")) return 0;
  if (u.includes("BRONZE")) return 1;
  if (u.includes("_SF") || u.includes("SEMI")) return 2;
  if (u.includes("_QF")) return 3;
  return 4;
}

function scanReplayLibrary(replaysRoot: string): ReplayVersionGroup[] {
  if (!fs.existsSync(replaysRoot)) return [];
  const groups: ReplayVersionGroup[] = [];
  const topEntries = fs.readdirSync(replaysRoot, { withFileTypes: true });

  for (const dirent of topEntries) {
    if (!dirent.isDirectory() || dirent.name.startsWith(".")) continue;
    const version = dirent.name;
    const versionDir = path.join(replaysRoot, version);
    const replays: ReplayEntry[] = [];
    let latestMtime = fs.statSync(versionDir).mtimeMs;

    const walk = (dir: string, weaponHint: string) => {
      for (const entry of fs.readdirSync(dir, { withFileTypes: true })) {
        if (entry.name.startsWith(".")) continue;
        const full = path.join(dir, entry.name);
        if (entry.isDirectory()) {
          const lower = entry.name.toLowerCase();
          const nextWeapon =
            lower === "epee" || lower === "foil" || lower === "sabre" ? lower : weaponHint;
          walk(full, nextWeapon);
        } else if (entry.isFile() && entry.name.endsWith(".replay.json")) {
          const st = fs.statSync(full);
          if (st.mtimeMs > latestMtime) latestMtime = st.mtimeMs;
          const relPath = path.relative(replaysRoot, full).split(path.sep).join("/");
          replays.push({
            path: relPath,
            name: entry.name.replace(/\.replay\.json$/i, ""),
            weapon: weaponHint,
            size: st.size,
            mtimeMs: st.mtimeMs,
          });
        }
      }
    };

    walk(versionDir, "");
    if (replays.length === 0) continue;

    replays.sort((a, b) => {
      if (a.weapon !== b.weapon) return a.weapon.localeCompare(b.weapon);
      const pa = boutPriority(a.name);
      const pb = boutPriority(b.name);
      if (pa !== pb) return pa - pb;
      return a.name.localeCompare(b.name);
    });

    groups.push({ version, mtimeMs: latestMtime, replays });
  }

  // Newest versions first
  groups.sort((a, b) => b.mtimeMs - a.mtimeMs || b.version.localeCompare(a.version));
  return groups;
}

function replayLibraryMiddleware(replaysRoot: string) {
  const resolvedRoot = path.resolve(replaysRoot);

  return (req: IncomingMessage, res: ServerResponse, next: () => void) => {
    const rawUrl = req.url ?? "";
    if (!rawUrl.startsWith("/api/replays")) {
      next();
      return;
    }

    const url = new URL(rawUrl, "http://127.0.0.1");

    if (url.pathname === "/api/replays") {
      try {
        const versions = scanReplayLibrary(resolvedRoot);
        res.statusCode = 200;
        res.setHeader("Content-Type", "application/json; charset=utf-8");
        res.setHeader("Cache-Control", "no-store");
        res.end(JSON.stringify({ versions }));
      } catch (err) {
        res.statusCode = 500;
        res.setHeader("Content-Type", "application/json; charset=utf-8");
        res.end(JSON.stringify({ error: String(err) }));
      }
      return;
    }

    if (url.pathname === "/api/replays/file") {
      const rel = url.searchParams.get("path") ?? "";
      if (!rel || !rel.endsWith(".replay.json")) {
        res.statusCode = 400;
        res.end("Invalid replay path");
        return;
      }
      const target = path.resolve(resolvedRoot, rel);
      if (!target.startsWith(resolvedRoot + path.sep) || !fs.existsSync(target)) {
        res.statusCode = 404;
        res.end("Replay not found");
        return;
      }
      try {
        const data = fs.readFileSync(target, "utf-8");
        res.statusCode = 200;
        res.setHeader("Content-Type", "application/json; charset=utf-8");
        res.setHeader("Cache-Control", "no-store");
        res.end(data);
      } catch (err) {
        res.statusCode = 500;
        res.end(String(err));
      }
      return;
    }

    next();
  };
}

function replayLibraryPlugin(): Plugin {
  const replaysRoot = path.resolve(__dirname, "../replays");
  return {
    name: "fencing-replay-library",
    configureServer(server) {
      server.middlewares.use(replayLibraryMiddleware(replaysRoot));
    },
    configurePreviewServer(server) {
      server.middlewares.use(replayLibraryMiddleware(replaysRoot));
    },
  };
}

class PythonBotBridge {
  private proc: ChildProcessWithoutNullStreams | null = null;
  private scriptMtimeMs = 0;
  private buf = "";
  private nextId = 1;
  private pending = new Map<number, { resolve: (v: unknown) => void; reject: (e: Error) => void }>();

  constructor(private readonly repoRoot: string) {}

  private latestBridgeMtime(): number {
    const paths = [
      path.join(this.repoRoot, "web", "scripts", "bot_bridge.py"),
      path.join(this.repoRoot, "python", "drills", "coach_bot.py"),
    ];
    let latest = 0;
    for (const p of paths) {
      try {
        latest = Math.max(latest, fs.statSync(p).mtimeMs);
      } catch {
        // Ignore missing optional file
      }
    }
    return latest;
  }

  private ensureRunning(): ChildProcessWithoutNullStreams {
    const curMtime = this.latestBridgeMtime();
    if (this.proc && !this.proc.killed && this.proc.exitCode === null) {
      if (curMtime <= this.scriptMtimeMs) {
        return this.proc;
      }
      this.dispose();
    }
    this.scriptMtimeMs = curMtime;
    const venvPy = path.join(this.repoRoot, ".venv", "bin", "python");
    const pythonBin = fs.existsSync(venvPy) ? venvPy : "python3";
    const scriptPath = path.join(this.repoRoot, "web", "scripts", "bot_bridge.py");
    const pythonPath = path.join(this.repoRoot, "python");

    const proc = spawn(pythonBin, [scriptPath], {
      cwd: this.repoRoot,
      env: {
        ...process.env,
        PYTHONPATH: process.env.PYTHONPATH
          ? `${pythonPath}${path.delimiter}${process.env.PYTHONPATH}`
          : pythonPath,
      },
      stdio: ["pipe", "pipe", "pipe"],
    });

    this.buf = "";
    proc.stderr.on("data", (chunk: Buffer) => {
      process.stderr.write(chunk);
    });
    proc.stdout.setEncoding("utf8");
    proc.stdout.on("data", (chunk: string) => {
      if (this.proc !== proc) return;
      this.buf += chunk;
      let nl = this.buf.indexOf("\n");
      while (nl !== -1) {
        const line = this.buf.slice(0, nl).trim();
        this.buf = this.buf.slice(nl + 1);
        nl = this.buf.indexOf("\n");
        if (!line) continue;
        try {
          const msg = JSON.parse(line) as { reqId?: number; ok?: boolean; error?: string };
          const id = msg.reqId;
          if (typeof id === "number" && this.pending.has(id)) {
            const p = this.pending.get(id)!;
            this.pending.delete(id);
            if (msg.ok) {
              p.resolve(msg);
            } else {
              p.reject(new Error(msg.error ?? "Bot bridge error"));
            }
          }
        } catch {
          // Ignore malformed stdout lines
        }
      }
    });

    proc.on("exit", () => {
      if (this.proc !== proc) return;
      for (const p of this.pending.values()) {
        p.reject(new Error("Python bot bridge exited"));
      }
      this.pending.clear();
      this.proc = null;
    });

    this.proc = proc;
    return proc;
  }

  public call(payload: Record<string, unknown>): Promise<unknown> {
    const proc = this.ensureRunning();
    const reqId = this.nextId++;
    return new Promise((resolve, reject) => {
      this.pending.set(reqId, { resolve, reject });
      proc.stdin.write(JSON.stringify({ ...payload, reqId }) + "\n");
    });
  }

  public dispose(): void {
    const old = this.proc;
    this.proc = null;
    if (old && !old.killed) {
      old.kill();
    }
    for (const p of this.pending.values()) {
      p.reject(new Error("Python bot bridge restarted"));
    }
    this.pending.clear();
  }
}

function readJsonBody(req: IncomingMessage): Promise<Record<string, unknown>> {
  return new Promise((resolve, reject) => {
    let raw = "";
    req.setEncoding("utf8");
    req.on("data", (chunk: string) => {
      raw += chunk;
      if (raw.length > 256 * 1024) {
        reject(new Error("Request body too large"));
      }
    });
    req.on("end", () => {
      try {
        resolve(raw ? (JSON.parse(raw) as Record<string, unknown>) : {});
      } catch (e) {
        reject(e instanceof Error ? e : new Error(String(e)));
      }
    });
    req.on("error", reject);
  });
}

function botBridgePlugin(): Plugin {
  const repoRoot = path.resolve(__dirname, "..");
  const bridge = new PythonBotBridge(repoRoot);

  const middleware = async (req: IncomingMessage, res: ServerResponse, next: () => void) => {
    const rawUrl = req.url ?? "";
    if (!rawUrl.startsWith("/api/bot/")) {
      next();
      return;
    }

    const url = new URL(rawUrl, "http://127.0.0.1");
    res.setHeader("Content-Type", "application/json; charset=utf-8");
    res.setHeader("Cache-Control", "no-store");

    try {
      if (url.pathname === "/api/bot/catalog" && req.method === "GET") {
        const result = await bridge.call({ cmd: "catalog" });
        res.statusCode = 200;
        res.end(JSON.stringify(result));
        return;
      }
      if (url.pathname === "/api/bot/select" && req.method === "POST") {
        const body = await readJsonBody(req);
        const result = await bridge.call({
          cmd: "select",
          botId: body.botId,
          seed: body.seed ?? 42,
          options: body.options,
        });
        res.statusCode = 200;
        res.end(JSON.stringify(result));
        return;
      }
      if (url.pathname === "/api/bot/reset" && req.method === "POST") {
        const body = await readJsonBody(req);
        const result = await bridge.call({ cmd: "reset", seed: body.seed ?? 42 });
        res.statusCode = 200;
        res.end(JSON.stringify(result));
        return;
      }
      if (url.pathname === "/api/bot/act" && req.method === "POST") {
        const body = await readJsonBody(req);
        const result = await bridge.call({ cmd: "act", obs: body.obs });
        res.statusCode = 200;
        res.end(JSON.stringify(result));
        return;
      }
      next();
    } catch (err) {
      res.statusCode = 500;
      res.end(JSON.stringify({ ok: false, error: err instanceof Error ? err.message : String(err) }));
    }
  };

  return {
    name: "fencing-bot-bridge",
    configureServer(server) {
      server.middlewares.use(middleware);
      server.httpServer?.once("close", () => bridge.dispose());
    },
    configurePreviewServer(server) {
      server.middlewares.use(middleware);
      server.httpServer?.once("close", () => bridge.dispose());
    },
  };
}

function onnxRuntimeAssetsPlugin(): Plugin {
  const ortDistDir = path.resolve(__dirname, "node_modules/onnxruntime-web/dist");
  const ortFiles = ["ort-wasm-simd-threaded.wasm", "ort-wasm-simd-threaded.mjs"];

  const serveOrt = (req: IncomingMessage, res: ServerResponse, next: () => void) => {
    const rawUrl = (req.url ?? "").split("?")[0];
    const match = ortFiles.find((f) => rawUrl.endsWith(`/ort/${f}`));
    if (!match) {
      next();
      return;
    }
    const full = path.join(ortDistDir, match);
    if (!fs.existsSync(full)) {
      next();
      return;
    }
    res.statusCode = 200;
    res.setHeader(
      "Content-Type",
      match.endsWith(".wasm") ? "application/wasm" : "application/javascript; charset=utf-8",
    );
    fs.createReadStream(full).pipe(res);
  };

  return {
    name: "fencing-ort-wasm-assets",
    configureServer(server) {
      server.middlewares.use(serveOrt);
    },
    configurePreviewServer(server) {
      server.middlewares.use(serveOrt);
    },
    closeBundle() {
      const outDir = path.resolve(__dirname, "dist/ort");
      if (!fs.existsSync(path.resolve(__dirname, "dist"))) return;
      fs.mkdirSync(outDir, { recursive: true });
      for (const f of ortFiles) {
        const src = path.join(ortDistDir, f);
        if (fs.existsSync(src)) {
          fs.copyFileSync(src, path.join(outDir, f));
        }
      }
    },
  };
}

export default defineConfig({
  base: "./",
  plugins: [replayLibraryPlugin(), botBridgePlugin(), onnxRuntimeAssetsPlugin()],
  server: {
    host: "127.0.0.1",
    port: 5173,
  },
  optimizeDeps: {
    exclude: ["./src/wasm-pkg/sim_wasm.js", "onnxruntime-web", "onnxruntime-web/wasm"],
  },
});
