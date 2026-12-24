#!/usr/bin/env node
/**
 * Headless CLI renderer for `.replay.json` -> `.webm` using Chrome `--headless=new` + WebGPU.
 * Zero external npm/pip dependencies — serves `web/dist` locally and streams the rendered WebM to disk.
 */

import http from "node:http";
import fs from "node:fs";
import path from "node:path";
import os from "node:os";
import { spawn, execFileSync } from "node:child_process";
import { fileURLToPath } from "node:url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const REPO_ROOT = path.resolve(__dirname, "..");
const WEB_DIR = path.join(REPO_ROOT, "web");
const DIST_DIR = path.join(WEB_DIR, "dist");

const HELP = `Usage:
  node scripts/render_replay.mjs <replay.json> [output.webm | output_dir] [options]

Options:
  -o, --out <path>       Output .webm file or directory (default: /tmp/)
  --cel / --no-cel       Toggle cel-shaded models vs. 3D models (default: --no-cel)
  --style <mode>         Alias for visual style: model3d | cel3d (default: model3d)
  --overhead / --no-overhead
                         Toggle overhead arena lighting (default: --overhead)
  --lightsaber / --no-lightsaber
                         Toggle lightsaber mode; --lightsaber implies --no-overhead (default: --no-lightsaber)
  --lightning            Enable electricity/lightning blade trail effect
  --fire                 Enable fire/wind blade trail effect
  --camera <mode>        Camera view: side | front34 | shoulder | firstPerson (default: side)
  --first-person         Shorthand for --camera firstPerson
  --slowmo, --slowmo-replays
                         Insert 0.25x slow-motion replays of the ref-called phrase after each touch
  --pixel-art            Enable 2D pixel-art postprocess
  --width <px>           Video width in pixels (default: 854)
  --height <px>          Video height in pixels (default: 480)
  --chrome <path>        Path to Chrome/Chromium binary (auto-detected if omitted)
  --rebuild              Force rebuild of web/dist before rendering
  -h, --help             Show this help message

Examples:
  node scripts/render_replay.mjs replays/v9_rr15/epee/bout.replay.json
  node scripts/render_replay.mjs replays/bout.replay.json /tmp/saber.webm --cel --lightsaber
  node scripts/render_replay.mjs replays/bout.replay.json /tmp/dark.webm --no-overhead --no-lightsaber
`;

const MIME = {
  ".html": "text/html; charset=utf-8",
  ".js": "application/javascript; charset=utf-8",
  ".mjs": "application/javascript; charset=utf-8",
  ".css": "text/css; charset=utf-8",
  ".wasm": "application/wasm",
  ".json": "application/json; charset=utf-8",
  ".glb": "model/gltf-binary",
  ".jpg": "image/jpeg",
  ".jpeg": "image/jpeg",
  ".png": "image/png",
  ".svg": "image/svg+xml",
  ".woff2": "font/woff2",
};

function parseArgs(argv) {
  const opts = {
    replayPath: null,
    outPath: "/tmp",
    style: "model3d",
    width: 854,
    height: 480,
    overhead: true,
    pixelArt: false,
    lightsaber: false,
    lightning: false,
    fire: false,
    camera: "side",
    slowmo: false,
    chrome: null,
    rebuild: false,
    help: false,
  };
  const positional = [];
  for (let i = 0; i < argv.length; i++) {
    const a = argv[i];
    if (a === "-h" || a === "--help") opts.help = true;
    else if (a === "-o" || a === "--out") opts.outPath = argv[++i];
    else if (a === "--cel") opts.style = "cel3d";
    else if (a === "--no-cel") opts.style = "model3d";
    else if (a === "--style") opts.style = argv[++i];
    else if (a === "--width") opts.width = Number(argv[++i]);
    else if (a === "--height") opts.height = Number(argv[++i]);
    else if (a === "--overhead") opts.overhead = true;
    else if (a === "--no-overhead") opts.overhead = false;
    else if (a === "--pixel-art") opts.pixelArt = true;
    else if (a === "--lightsaber") {
      opts.lightsaber = true;
      opts.overhead = false;
    } else if (a === "--no-lightsaber") {
      opts.lightsaber = false;
    } else if (a === "--lightning") opts.lightning = true;
    else if (a === "--fire") opts.fire = true;
    else if (a === "--camera") opts.camera = argv[++i];
    else if (a === "--first-person" || a === "--1p") opts.camera = "firstPerson";
    else if (a === "--slowmo" || a === "--slowmo-replays") opts.slowmo = true;
    else if (a === "--chrome") opts.chrome = argv[++i];
    else if (a === "--rebuild") opts.rebuild = true;
    else if (a.startsWith("-")) {
      console.error(`Unknown option: ${a}\n`);
      console.error(HELP);
      process.exit(2);
    } else {
      positional.push(a);
    }
  }
  if (positional.length >= 1) opts.replayPath = positional[0];
  if (positional.length >= 2) opts.outPath = positional[1];
  return opts;
}

function findChrome(explicitPath) {
  if (explicitPath) {
    if (!fs.existsSync(explicitPath)) throw new Error(`Chrome not found at: ${explicitPath}`);
    return explicitPath;
  }
  const candidates = [
    process.env.CHROME_PATH,
    "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
    "/Applications/Google Chrome Canary.app/Contents/MacOS/Google Chrome Canary",
    "/Applications/Chromium.app/Contents/MacOS/Chromium",
    "/usr/bin/google-chrome",
    "/usr/bin/chromium",
    "/usr/bin/chromium-browser",
  ].filter(Boolean);
  for (const c of candidates) {
    if (fs.existsSync(c)) return c;
  }
  throw new Error("Could not find Chrome/Chromium. Pass --chrome <path> or set CHROME_PATH.");
}

function resolveOutputFile(replayPath, outArg) {
  const baseName = path
    .basename(replayPath)
    .replace(/\.replay\.json$/i, "")
    .replace(/\.json$/i, "");
  const resolvedOut = path.resolve(outArg || "/tmp");
  const isDir =
    (fs.existsSync(resolvedOut) && fs.statSync(resolvedOut).isDirectory()) ||
    !resolvedOut.toLowerCase().endsWith(".webm");
  const outFile = isDir ? path.join(resolvedOut, `${baseName}_headless.webm`) : resolvedOut;
  fs.mkdirSync(path.dirname(outFile), { recursive: true });
  return { outFile, baseName };
}

async function main() {
  const opts = parseArgs(process.argv.slice(2));
  if (opts.help || !opts.replayPath) {
    process.stdout.write(HELP);
    process.exit(opts.help ? 0 : 1);
  }

  if (!Number.isFinite(opts.width) || opts.width < 160) opts.width = 854;
  if (!Number.isFinite(opts.height) || opts.height < 120) opts.height = 480;
  opts.width = Math.round(opts.width);
  opts.height = Math.round(opts.height);

  const replayAbs = path.resolve(opts.replayPath);
  if (!fs.existsSync(replayAbs)) {
    console.error(`Error: replay JSON not found: ${replayAbs}`);
    process.exit(1);
  }
  const replayBytes = fs.readFileSync(replayAbs);
  const { outFile, baseName } = resolveOutputFile(replayAbs, opts.outPath);
  const chromeBin = findChrome(opts.chrome);

  if (opts.rebuild || !fs.existsSync(path.join(DIST_DIR, "index.html"))) {
    console.error("Building web frontend (web/dist)...");
    execFileSync("npm", ["--prefix", WEB_DIR, "run", "build"], { stdio: "inherit" });
  }

  let resolveDone;
  let rejectDone;
  const donePromise = new Promise((res, rej) => {
    resolveDone = res;
    rejectDone = rej;
  });

  const server = http.createServer((req, res) => {
    const url = new URL(req.url || "/", "http://127.0.0.1");
    const pathname = decodeURIComponent(url.pathname);

    if (pathname === "/__cli/replay.json") {
      res.writeHead(200, { "Content-Type": "application/json; charset=utf-8" });
      res.end(replayBytes);
      return;
    }
    if (pathname === "/__cli/progress" && req.method === "POST") {
      let body = "";
      req.on("data", (c) => (body += c));
      req.on("end", () => {
        try {
          const p = JSON.parse(body);
          process.stderr.write(`\r[${String(p.pct).padStart(3)}%] ${p.status}   `);
        } catch {
          // ignore
        }
        res.writeHead(204);
        res.end();
      });
      return;
    }
    if (pathname === "/__cli/upload" && req.method === "POST") {
      const ws = fs.createWriteStream(outFile);
      const onErr = (err) => {
        ws.destroy();
        if (!res.headersSent) {
          res.writeHead(500);
          res.end(String(err));
        }
        rejectDone(err);
      };
      req.on("error", onErr);
      ws.on("error", onErr);
      req.pipe(ws);
      ws.on("finish", () => {
        res.writeHead(200);
        res.end("ok");
        resolveDone();
      });
      return;
    }
    if (pathname === "/__cli/error" && req.method === "POST") {
      let body = "";
      req.on("data", (c) => (body += c));
      req.on("end", () => {
        res.writeHead(200);
        res.end("ok");
        rejectDone(new Error(body || "Unknown browser render error"));
      });
      return;
    }

    // Static files from web/dist
    const rel = pathname === "/" ? "index.html" : pathname.replace(/^\/+/, "");
    const filePath = path.resolve(DIST_DIR, rel);
    if (
      (filePath !== DIST_DIR && !filePath.startsWith(DIST_DIR + path.sep)) ||
      !fs.existsSync(filePath) ||
      fs.statSync(filePath).isDirectory()
    ) {
      res.writeHead(404);
      res.end("Not found");
      return;
    }
    const ext = path.extname(filePath).toLowerCase();
    res.writeHead(200, { "Content-Type": MIME[ext] || "application/octet-stream" });
    fs.createReadStream(filePath).pipe(res);
  });

  await new Promise((resolve) => server.listen(0, "127.0.0.1", resolve));
  const { port } = server.address();
  const profileDir = fs.mkdtempSync(path.join(os.tmpdir(), "fencing-cli-chrome-"));

  const query = new URLSearchParams({
    cliRender: "1",
    style: opts.style,
    width: String(opts.width),
    height: String(opts.height),
    overhead: opts.overhead ? "1" : "0",
    pixelArt: opts.pixelArt ? "1" : "0",
    lightsaber: opts.lightsaber ? "1" : "0",
    lightning: opts.lightning ? "1" : "0",
    fire: opts.fire ? "1" : "0",
    camera: opts.camera,
    slowmo: opts.slowmo ? "1" : "0",
    baseName,
  });
  const targetUrl = `http://127.0.0.1:${port}/?${query.toString()}`;

  const chromeArgs = [
    "--headless=new",
    "--enable-unsafe-webgpu",
    "--no-first-run",
    "--no-default-browser-check",
    "--disable-background-timer-throttling",
    "--disable-renderer-backgrounding",
    "--disable-backgrounding-occluded-windows",
    "--autoplay-policy=no-user-gesture-required",
    `--user-data-dir=${profileDir}`,
    `--window-size=${Math.max(960, opts.width)},${Math.max(600, opts.height)}`,
  ];
  if (process.platform === "darwin") {
    chromeArgs.push("--use-angle=metal");
  }
  chromeArgs.push(targetUrl);

  const chrome = spawn(chromeBin, chromeArgs, { stdio: ["ignore", "ignore", "pipe"] });
  let chromeStderr = "";
  chrome.stderr.on("data", (chunk) => {
    chromeStderr += chunk.toString();
    if (chromeStderr.length > 16384) {
      chromeStderr = chromeStderr.slice(-16384);
    }
  });
  chrome.on("error", (err) => rejectDone(err));
  chrome.on("exit", (code, signal) => {
    rejectDone(
      new Error(`Chrome exited prematurely (code=${code}, signal=${signal}): ${chromeStderr.slice(-500)}`),
    );
  });

  const onSignal = (sig) => {
    rejectDone(new Error(`Interrupted by ${sig}`));
  };
  process.once("SIGINT", onSignal);
  process.once("SIGTERM", onSignal);

  try {
    await donePromise;
    const sizeMb = (fs.statSync(outFile).size / (1024 * 1024)).toFixed(2);
    process.stderr.write("\n");
    console.log(`Saved ${outFile} (${sizeMb} MB)`);
  } finally {
    process.off("SIGINT", onSignal);
    process.off("SIGTERM", onSignal);
    if (chrome.exitCode === null) {
      chrome.kill("SIGTERM");
      await new Promise((resolve) => {
        const t = setTimeout(() => {
          try {
            chrome.kill("SIGKILL");
          } catch {
            // ignore
          }
          resolve();
        }, 1500);
        chrome.once("exit", () => {
          clearTimeout(t);
          resolve();
        });
      });
    }
    server.close();
    try {
      fs.rmSync(profileDir, { recursive: true, force: true, maxRetries: 5, retryDelay: 50 });
    } catch {
      // ignore residual temp files
    }
  }
}

main().catch((err) => {
  process.stderr.write("\n");
  console.error("Render failed:", err instanceof Error ? err.message : String(err));
  process.exit(1);
});
