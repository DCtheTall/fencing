#!/usr/bin/env node
/**
 * Copies ONLY the latest v14_0 replays into `web/public/replays/v14_0/`
 * and writes `web/public/replays/manifest.json` for static GitHub Pages Theatre mode.
 */
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const repoRoot = path.resolve(__dirname, "..");
const srcDir = path.join(repoRoot, "replays", "v14_2");
const destRoot = path.join(repoRoot, "web", "public", "replays");
const destVersionDir = path.join(destRoot, "v14_2");

function boutPriority(name) {
  const u = name.toUpperCase();
  if (u.includes("GOLD") || u.includes("FINAL")) return 0;
  if (u.includes("BRONZE")) return 1;
  if (u.includes("_SF") || u.includes("SEMI")) return 2;
  if (u.includes("_QF")) return 3;
  return 4;
}

if (!fs.existsSync(srcDir)) {
  console.error(`Source replay folder not found: ${srcDir}`);
  process.exit(1);
}

// Clean previous staged replays so ONLY v14_0 is bundled
fs.rmSync(destRoot, { recursive: true, force: true });
fs.mkdirSync(destVersionDir, { recursive: true });

const replays = [];
let latestMtime = 0;

function walk(dir, weaponHint) {
  for (const entry of fs.readdirSync(dir, { withFileTypes: true })) {
    if (entry.name.startsWith(".")) continue;
    const full = path.join(dir, entry.name);
    if (entry.isDirectory()) {
      const lower = entry.name.toLowerCase();
      const nextWeapon =
        lower === "epee" || lower === "foil" || lower === "sabre" ? lower : weaponHint;
      walk(full, nextWeapon);
    } else if (entry.isFile() && entry.name.endsWith(".replay.json")) {
      const relFromVersion = path.relative(srcDir, full);
      const destFile = path.join(destVersionDir, relFromVersion);
      fs.mkdirSync(path.dirname(destFile), { recursive: true });
      fs.copyFileSync(full, destFile);
      const st = fs.statSync(destFile);
      if (st.mtimeMs > latestMtime) latestMtime = st.mtimeMs;
      const relPath = path.join("v14_2", relFromVersion).split(path.sep).join("/");
      replays.push({
        path: relPath,
        name: entry.name.replace(/\.replay\.json$/i, ""),
        weapon: weaponHint,
        size: st.size,
        mtimeMs: Math.round(st.mtimeMs),
      });
    }
  }
}

walk(srcDir, "");

replays.sort((a, b) => {
  if (a.weapon !== b.weapon) return a.weapon.localeCompare(b.weapon);
  const pa = boutPriority(a.name);
  const pb = boutPriority(b.name);
  if (pa !== pb) return pa - pb;
  return a.name.localeCompare(b.name);
});

const manifest = {
  versions: [
    {
      version: "v14_2",
      mtimeMs: Math.round(latestMtime),
      replays,
    },
  ],
};

fs.writeFileSync(path.join(destRoot, "manifest.json"), JSON.stringify(manifest, null, 2));
const totalMb = replays.reduce((acc, r) => acc + r.size, 0) / (1024 * 1024);
console.log(`Prepared ${replays.length} v14_2 replays (${totalMb.toFixed(2)} MB) in ${destRoot}`);
