import fs from "node:fs";
import path from "node:path";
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

export default defineConfig({
  plugins: [replayLibraryPlugin()],
  server: {
    host: "127.0.0.1",
    port: 5173,
  },
  optimizeDeps: {
    exclude: ["./src/wasm-pkg/sim_wasm.js"],
  },
});
