/** Replay Theatre browser UI: lists replays by version from `/api/replays` and loads selected bouts. */
import type { FencerGender, WireframeStyle } from "../renderer/wireframePipeline";

export interface TheatreVisualSettings {
  style: WireframeStyle;
  pixelArt: boolean;
  overheadLight: boolean;
  lightsaber: boolean;
  lightningTrail: boolean;
  fireTrail: boolean;
  slowMoTouchReplays?: boolean;
  fencerGender: FencerGender;
  fencerGenders: [FencerGender, FencerGender];
}

export interface TheatreVisualCallbacks {
  onStyleChange: (style: WireframeStyle) => void;
  onGenderChange: (idx: 0 | 1, gender: FencerGender) => void;
  onPixelArtChange: (enabled: boolean) => void;
  onOverheadLightChange: (enabled: boolean) => void;
  onLightsaberChange: (enabled: boolean) => void;
  onLightningTrailChange?: (enabled: boolean) => void;
  onFireTrailChange?: (enabled: boolean) => void;
  onSlowMoReplayChange?: (enabled: boolean) => void;
}

export interface ReplayLibraryEntry {
  path: string;
  name: string;
  weapon: string;
  size: number;
  mtimeMs: number;
}

export interface ReplayLibraryVersion {
  version: string;
  mtimeMs: number;
  replays: ReplayLibraryEntry[];
}

interface ReplayLibraryResponse {
  versions: ReplayLibraryVersion[];
}

function formatBoutLabel(entry: ReplayLibraryEntry): { title: string; tag: string } {
  // Strip trailing seed suffix (_s14504) for cleaner display
  let clean = entry.name.replace(/_s\d+$/i, "");
  let tag = "";
  const upper = clean.toUpperCase();
  if (upper.includes("GOLD") || upper.includes("FINAL")) {
    tag = "FINAL";
  } else if (upper.includes("BRONZE")) {
    tag = "BRONZE";
  } else if (upper.includes("_SF") || upper.includes("SEMI")) {
    tag = "SF";
  }
  // Strip redundant prefix like DE_V5_GOLD_, V5_, P_R1_B1_
  clean = clean
    .replace(/^DE_(?:V\d+(?:_\d+)?_)?(?:GOLD|FINAL|BRONZE|SF\d*)_/i, "")
    .replace(/^V\d+(?:_\d+)?_/i, "")
    .replace(/_vs_/gi, " vs ")
    .replace(/_/g, " ");
  return { title: clean, tag };
}

export class ReplayTheatreBrowser {
  private root: HTMLElement;
  private pillBtn: HTMLButtonElement;
  private drawer: HTMLElement;
  private versionSelect: HTMLSelectElement;
  private weaponBar: HTMLElement;
  private searchInput: HTMLInputElement;
  private listEl: HTMLElement;
  private countBadge: HTMLElement;
  private statusEl: HTMLElement;
  private prevBtn: HTMLButtonElement;
  private nextBtn: HTMLButtonElement;
  private renderBtn: HTMLButtonElement;
  private renderProgressWrap: HTMLElement;
  private renderProgressFill: HTMLElement;
  private styleButtons: HTMLButtonElement[];
  private genderRow: HTMLElement;
  private genderButtons: HTMLButtonElement[];
  private chkPixelArt: HTMLInputElement;
  private chkLights: HTMLInputElement;
  private chkSaber: HTMLInputElement;
  private chkLightning: HTMLInputElement;
  private chkFire: HTMLInputElement;
  private chkSlowMo: HTMLInputElement;

  private versions: ReplayLibraryVersion[] = [];
  private selectedVersion = "";
  private selectedWeapon = "all";
  private searchQuery = "";
  private filteredReplays: ReplayLibraryEntry[] = [];
  private activePath = "";
  private enabled = false;
  private hasLoadedReplay = false;
  private rendering = false;
  private staticMode = false;

  private onSelectReplay: (json: string, fileName: string) => void;
  private onRenderHeadless?: () => void;

  constructor(
    container: HTMLElement,
    onSelectReplay: (json: string, fileName: string) => void,
    onRenderHeadless?: () => void,
    visualCb?: TheatreVisualCallbacks,
  ) {
    this.onSelectReplay = onSelectReplay;
    this.onRenderHeadless = onRenderHeadless;

    this.root = document.createElement("div");
    this.root.id = "replay-theatre-root";
    this.root.className = "theatre-root";
    this.root.style.display = "none";
    this.root.innerHTML = `
      <button id="btn-theatre-pill" class="theatre-pill" type="button" title="Open Replay Theatre">
        <span class="theatre-pill-dot"></span>
        <span id="theatre-pill-label">Replay Theatre</span>
      </button>
      <div id="theatre-drawer" class="theatre-drawer">
        <div class="theatre-head">
          <div class="theatre-head-left">
            <span class="theatre-title">Replay Theatre</span>
            <span id="theatre-count" class="badge">0</span>
          </div>
          <div class="theatre-head-actions">
            <a href="./" class="theatre-icon-btn" style="text-decoration:none;font-size:11px;width:auto;padding:0 8px" title="Back to Home">&larr; Home</a>
            <button id="btn-theatre-refresh" class="theatre-icon-btn" type="button" title="Refresh replay list">&#x21bb;</button>
            <button id="btn-theatre-collapse" class="theatre-icon-btn" type="button" title="Hide Theatre Drawer">&times;</button>
          </div>
        </div>
        <div class="theatre-controls">
          <select id="theatre-version-select" class="theatre-select" aria-label="Replay Version"></select>
          <div id="theatre-weapon-bar" class="btn-row theatre-weapon-bar" style="display:none">
            <button data-tweapon="all" class="active">All</button>
            <button data-tweapon="epee">Épée</button>
            <button data-tweapon="foil">Foil</button>
            <button data-tweapon="sabre">Sabre</button>
          </div>
          <input id="theatre-search" class="theatre-search" type="search" placeholder="Filter bouts or bots..." autocomplete="off" />
        </div>
        <div id="theatre-status" class="theatre-status"></div>
        <div id="theatre-list" class="theatre-list"></div>
        <div class="theatre-visuals">
          <div class="theatre-visuals-label">Model &amp; Shader</div>
          <div class="btn-row" id="theatre-style-btns">
            <button data-tstyle="model3d" type="button" class="active">3D</button>
            <button data-tstyle="cel3d" type="button">Cel</button>
            <button data-tstyle="octaTaper" type="button">Wire</button>
          </div>
          <div class="btn-row" id="theatre-gender-btns">
            <button data-tidx="0" data-tgender="female" type="button" class="active">P1 F</button>
            <button data-tidx="0" data-tgender="male" type="button">P1 M</button>
            <button data-tidx="1" data-tgender="female" type="button" class="active">P2 F</button>
            <button data-tidx="1" data-tgender="male" type="button">P2 M</button>
          </div>
          <div class="theatre-toggles">
            <label class="toggle-inline" style="color:#93e5ff"><input type="checkbox" id="theatre-chk-pixel" /> Pixel Art</label>
            <label class="toggle-inline"><input type="checkbox" id="theatre-chk-lights" checked /> Lights</label>
            <label class="toggle-inline" style="color:#ff9e9e"><input type="checkbox" id="theatre-chk-saber" /> Saber</label>
            <label class="toggle-inline" style="color:#7dd3fc"><input type="checkbox" id="theatre-chk-lightning" /> Lightning</label>
            <label class="toggle-inline" style="color:#fb923c"><input type="checkbox" id="theatre-chk-fire" /> Fire</label>
            <label class="toggle-inline" style="color:#ecd08e" title="Play a 0.25x slow-motion replay of the actions in the ref call after each touch"><input type="checkbox" id="theatre-chk-slowmo" /> 0.25× Touch Replays</label>
          </div>
        </div>
        <div class="theatre-render-row">
          <button id="btn-theatre-render" class="theatre-render-btn" type="button" disabled title="Render the loaded replay to a headless 854×480 canvas with scoreboard &amp; ref calls and download .webm">
            Render Video (.webm)
          </button>
          <div id="theatre-render-progress" class="theatre-progress" style="display:none">
            <div id="theatre-render-fill" class="theatre-progress-fill"></div>
          </div>
        </div>
        <div class="theatre-foot">
          <button id="btn-theatre-prev" type="button">&larr; Prev Bout</button>
          <button id="btn-theatre-next" type="button">Next Bout &rarr;</button>
        </div>
      </div>
    `;
    container.appendChild(this.root);

    this.pillBtn = this.root.querySelector("#btn-theatre-pill") as HTMLButtonElement;
    this.drawer = this.root.querySelector("#theatre-drawer") as HTMLElement;
    this.versionSelect = this.root.querySelector("#theatre-version-select") as HTMLSelectElement;
    this.weaponBar = this.root.querySelector("#theatre-weapon-bar") as HTMLElement;
    this.searchInput = this.root.querySelector("#theatre-search") as HTMLInputElement;
    this.listEl = this.root.querySelector("#theatre-list") as HTMLElement;
    this.countBadge = this.root.querySelector("#theatre-count") as HTMLElement;
    this.statusEl = this.root.querySelector("#theatre-status") as HTMLElement;
    this.prevBtn = this.root.querySelector("#btn-theatre-prev") as HTMLButtonElement;
    this.nextBtn = this.root.querySelector("#btn-theatre-next") as HTMLButtonElement;
    this.renderBtn = this.root.querySelector("#btn-theatre-render") as HTMLButtonElement;
    this.renderProgressWrap = this.root.querySelector("#theatre-render-progress") as HTMLElement;
    this.renderProgressFill = this.root.querySelector("#theatre-render-fill") as HTMLElement;
    this.styleButtons = Array.from(this.root.querySelectorAll<HTMLButtonElement>("#theatre-style-btns button"));
    this.genderRow = this.root.querySelector("#theatre-gender-btns") as HTMLElement;
    this.genderButtons = Array.from(this.root.querySelectorAll<HTMLButtonElement>("#theatre-gender-btns button"));
    this.chkPixelArt = this.root.querySelector("#theatre-chk-pixel") as HTMLInputElement;
    this.chkLights = this.root.querySelector("#theatre-chk-lights") as HTMLInputElement;
    this.chkSaber = this.root.querySelector("#theatre-chk-saber") as HTMLInputElement;
    this.chkLightning = this.root.querySelector("#theatre-chk-lightning") as HTMLInputElement;
    this.chkFire = this.root.querySelector("#theatre-chk-fire") as HTMLInputElement;
    this.chkSlowMo = this.root.querySelector("#theatre-chk-slowmo") as HTMLInputElement;

    this.pillBtn.addEventListener("click", () => this.setDrawerOpen(true));
    this.root.querySelector("#btn-theatre-collapse")?.addEventListener("click", () => this.setDrawerOpen(false));
    this.root.querySelector("#btn-theatre-refresh")?.addEventListener("click", () => {
      void this.refresh();
    });

    this.versionSelect.addEventListener("change", () => {
      this.selectedVersion = this.versionSelect.value;
      this.selectedWeapon = "all";
      this.syncWeaponButtons();
      this.renderBoutList();
    });

    const wBtns = Array.from(this.weaponBar.querySelectorAll<HTMLButtonElement>("button"));
    for (const btn of wBtns) {
      btn.addEventListener("click", () => {
        this.selectedWeapon = btn.dataset.tweapon ?? "all";
        this.syncWeaponButtons();
        this.renderBoutList();
      });
    }

    this.searchInput.addEventListener("input", () => {
      this.searchQuery = this.searchInput.value.trim().toLowerCase();
      this.renderBoutList();
    });

    this.prevBtn.addEventListener("click", () => this.stepBout(-1));
    this.nextBtn.addEventListener("click", () => this.stepBout(1));
    this.renderBtn.addEventListener("click", () => this.onRenderHeadless?.());

    for (const btn of this.styleButtons) {
      btn.addEventListener("click", () => {
        visualCb?.onStyleChange(btn.dataset.tstyle as WireframeStyle);
      });
    }
    for (const btn of this.genderButtons) {
      btn.addEventListener("click", () => {
        const idx = btn.dataset.tidx === "1" ? 1 : 0;
        visualCb?.onGenderChange(idx, btn.dataset.tgender as FencerGender);
      });
    }
    this.chkPixelArt.addEventListener("change", () => {
      visualCb?.onPixelArtChange(this.chkPixelArt.checked);
    });
    this.chkLights.addEventListener("change", () => {
      visualCb?.onOverheadLightChange(this.chkLights.checked);
    });
    this.chkSaber.addEventListener("change", () => {
      visualCb?.onLightsaberChange(this.chkSaber.checked);
    });
    this.chkLightning.addEventListener("change", () => {
      visualCb?.onLightningTrailChange?.(this.chkLightning.checked);
    });
    this.chkFire.addEventListener("change", () => {
      visualCb?.onFireTrailChange?.(this.chkFire.checked);
    });
    this.chkSlowMo.addEventListener("change", () => {
      visualCb?.onSlowMoReplayChange?.(this.chkSlowMo.checked);
    });
  }

  public syncVisualSettings(s: TheatreVisualSettings): void {
    const activeStyleBtn = s.style === "model3d" || s.style === "cel3d" ? s.style : "octaTaper";
    for (const btn of this.styleButtons) {
      btn.classList.toggle("active", btn.dataset.tstyle === activeStyleBtn);
    }
    this.genderRow.style.display = s.style === "model3d" ? "flex" : "none";
    for (const btn of this.genderButtons) {
      const idx = btn.dataset.tidx === "1" ? 1 : 0;
      btn.classList.toggle("active", btn.dataset.tgender === s.fencerGenders[idx]);
    }
    this.chkPixelArt.checked = s.pixelArt;
    this.chkLights.checked = s.overheadLight;
    this.chkSaber.checked = s.lightsaber && !s.overheadLight;
    this.chkLightning.checked = s.lightningTrail;
    this.chkFire.checked = s.fireTrail;
    if (s.slowMoTouchReplays !== undefined) {
      this.chkSlowMo.checked = s.slowMoTouchReplays;
    }
  }

  public setReplayAvailable(available: boolean): void {
    this.hasLoadedReplay = available;
    if (!this.rendering) {
      this.renderBtn.disabled = !available;
    }
  }

  public setRenderState(rendering: boolean, pct = 0, status = ""): void {
    this.rendering = rendering;
    if (rendering) {
      this.renderBtn.disabled = false;
      this.renderBtn.classList.add("active");
      this.renderBtn.textContent = `Cancel Render (${pct}%)`;
      this.renderProgressWrap.style.display = "block";
      this.renderProgressFill.style.width = `${Math.max(0, Math.min(100, pct))}%`;
    } else {
      this.renderBtn.disabled = !this.hasLoadedReplay;
      this.renderBtn.classList.remove("active");
      this.renderBtn.textContent = "Render Video (.webm)";
      this.renderProgressWrap.style.display = "none";
      this.renderProgressFill.style.width = "0%";
    }
    if (status) {
      this.setStatus(status);
    }
  }

  public open(autoLoadPath?: string): void {
    this.enabled = true;
    this.root.style.display = "block";
    this.setDrawerOpen(true);
    void this.refresh(autoLoadPath);
  }

  public setDrawerOpen(open: boolean): void {
    this.drawer.style.display = open ? "flex" : "none";
    this.pillBtn.style.display = !open && this.enabled ? "inline-flex" : "none";
  }

  public async refresh(autoLoadPath?: string): Promise<void> {
    this.setStatus("Loading replay library...");
    try {
      let data: ReplayLibraryResponse | null = null;
      if (!import.meta.env.PROD) {
        try {
          const resp = await fetch("/api/replays", { cache: "no-store" });
          const ct = resp.headers.get("content-type") ?? "";
          if (resp.ok && ct.includes("application/json")) {
            data = (await resp.json()) as ReplayLibraryResponse;
            this.staticMode = false;
          }
        } catch {
          // Fall back to static manifest below
        }
      }
      if (!data) {
        const manifestUrl = new URL("./replays/manifest.json", window.location.href).href;
        const resp = await fetch(manifestUrl, { cache: "no-cache" });
        if (!resp.ok) {
          throw new Error(`HTTP ${resp.status}`);
        }
        data = (await resp.json()) as ReplayLibraryResponse;
        this.staticMode = true;
      }
      this.versions = data.versions ?? [];

      this.versionSelect.innerHTML = "";
      if (this.versions.length === 0) {
        this.setStatus("No .replay.json files found in replays/");
        this.listEl.innerHTML = "";
        this.countBadge.textContent = "0";
        return;
      }

      for (const v of this.versions) {
        const opt = document.createElement("option");
        opt.value = v.version;
        opt.textContent = `${v.version} (${v.replays.length})`;
        this.versionSelect.appendChild(opt);
      }

      const hasPrev = this.versions.some((v) => v.version === this.selectedVersion);
      this.selectedVersion = hasPrev ? this.selectedVersion : this.versions[0].version;
      this.versionSelect.value = this.selectedVersion;
      this.syncWeaponButtons();
      this.renderBoutList();
      this.setStatus("");

      if (autoLoadPath) {
        const match = this.versions
          .flatMap((v) => v.replays)
          .find((r) => r.path === autoLoadPath);
        if (match) {
          await this.loadEntry(match);
        }
      }
    } catch (err) {
      this.setStatus(`Unable to fetch /api/replays (${String(err)})`);
    }
  }

  private getCurrentVersionGroup(): ReplayLibraryVersion | undefined {
    return this.versions.find((v) => v.version === this.selectedVersion);
  }

  private syncWeaponButtons(): void {
    const group = this.getCurrentVersionGroup();
    const weapons = new Set((group?.replays ?? []).map((r) => r.weapon).filter(Boolean));
    this.weaponBar.style.display = weapons.size > 1 ? "flex" : "none";
    const wBtns = Array.from(this.weaponBar.querySelectorAll<HTMLButtonElement>("button"));
    for (const btn of wBtns) {
      btn.classList.toggle("active", (btn.dataset.tweapon ?? "all") === this.selectedWeapon);
    }
  }

  private renderBoutList(): void {
    const group = this.getCurrentVersionGroup();
    const all = group?.replays ?? [];
    this.filteredReplays = all.filter((r) => {
      if (this.selectedWeapon !== "all" && r.weapon !== this.selectedWeapon) return false;
      if (this.searchQuery) {
        const hay = `${r.name} ${r.weapon}`.toLowerCase();
        if (!hay.includes(this.searchQuery)) return false;
      }
      return true;
    });

    this.countBadge.textContent = `${this.filteredReplays.length}`;
    this.listEl.innerHTML = "";

    for (const entry of this.filteredReplays) {
      const { title, tag } = formatBoutLabel(entry);
      const item = document.createElement("button");
      item.type = "button";
      item.className = "theatre-item";
      if (entry.path === this.activePath) {
        item.classList.add("active");
      }

      const badges: string[] = [];
      if (entry.weapon) {
        badges.push(`<span class="theatre-chip chip-${entry.weapon}">${entry.weapon.toUpperCase()}</span>`);
      }
      if (tag) {
        badges.push(`<span class="theatre-chip chip-de">${tag}</span>`);
      }

      item.innerHTML = `
        <span class="theatre-item-title">${this.escapeHtml(title)}</span>
        ${badges.length > 0 ? `<span class="theatre-item-chips">${badges.join("")}</span>` : ""}
      `;
      item.title = entry.path;
      item.addEventListener("click", () => {
        void this.loadEntry(entry);
      });
      this.listEl.appendChild(item);
    }

    this.updateNavButtons();
  }

  private async loadEntry(entry: ReplayLibraryEntry): Promise<void> {
    this.setStatus(`Loading ${entry.name}...`);
    try {
      const url = this.staticMode
        ? new URL(`./replays/${entry.path}`, window.location.href).href
        : `/api/replays/file?path=${encodeURIComponent(entry.path)}`;
      const resp = await fetch(url, { cache: this.staticMode ? "default" : "no-store" });
      if (!resp.ok) {
        throw new Error(`HTTP ${resp.status}`);
      }
      const jsonText = await resp.text();
      this.activePath = entry.path;
      const { title } = formatBoutLabel(entry);
      const pillLabel = this.root.querySelector("#theatre-pill-label") as HTMLElement | null;
      if (pillLabel) {
        pillLabel.textContent = `${this.selectedVersion} · ${title}`;
      }
      this.renderBoutList();
      this.setStatus("");
      this.onSelectReplay(jsonText, `${entry.name}.replay.json`);
    } catch (err) {
      this.setStatus(`Failed to load bout: ${String(err)}`);
    }
  }

  private stepBout(delta: number): void {
    if (this.filteredReplays.length === 0) return;
    const idx = this.filteredReplays.findIndex((r) => r.path === this.activePath);
    const nextIdx =
      idx < 0
        ? 0
        : (idx + delta + this.filteredReplays.length) % this.filteredReplays.length;
    void this.loadEntry(this.filteredReplays[nextIdx]);
  }

  private updateNavButtons(): void {
    const empty = this.filteredReplays.length === 0;
    this.prevBtn.disabled = empty;
    this.nextBtn.disabled = empty;
  }

  private setStatus(msg: string): void {
    this.statusEl.textContent = msg;
    this.statusEl.style.display = msg ? "block" : "none";
  }

  private escapeHtml(str: string): string {
    return str
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }
}
