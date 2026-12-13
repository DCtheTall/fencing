/**
 * Drill Studio UI (`?drill` mode):
 * 1. Drill Selector Overlay — lets the player filter & choose a footwork, defensive bladework,
 *    or offensive bladework drill, read its coaching explanation & explicit pass/fail criteria,
 *    see which coach bot they'll drill against, and launch the drill.
 * 2. In-Drill Live Coach HUD — minimal non-blocking overlay displaying the drill title,
 *    rep counter, expandable criteria reminder, contextual live gauge, and instant rep toast.
 */

import { DRILL_CATALOG, getNextDrill } from "../drills/catalog";
import { loadDrillProgress } from "../drills/evaluator";
import {
  drillSupportsWeapon,
  getSupportedWeapons,
  resolveDrillWeapon,
  type DrillCategory,
  type DrillDefinition,
  type DrillSessionSnapshot,
  type DrillStage,
  type DrillWeaponScope,
} from "../drills/types";
import type { FencerGender } from "../renderer/wireframePipeline";
import type { WeaponMode } from "./formSandbox";

export interface DrillPlayerConfig {
  leftHanded: boolean;
  heightM: number;
  gender: FencerGender;
}

export interface DrillStudioCallbacks {
  onStartDrill: (drill: DrillDefinition, weapon: WeaponMode, player: DrillPlayerConfig) => Promise<void>;
  onPlayerConfigChange?: (player: DrillPlayerConfig) => void;
  onResetRep: () => void;
  onRestartDrill: () => void;
  onExitToLobby: () => void;
  onOpenSelector: () => void;
  onAimAssistChange: (enabled: boolean) => void;
  onParryAssistChange: (enabled: boolean) => void;
}

const CATEGORY_LABELS: Record<DrillCategory, string> = {
  footwork: "Footwork",
  defensive: "Defensive Bladework",
  offensive: "Offensive Bladework",
};

const WEAPON_LABELS: Record<WeaponMode, string> = {
  epee: "Épée",
  foil: "Foil",
  sabre: "Sabre",
};

const WEAPON_STORAGE_KEY = "fencing_drill_weapon_v1";
const PLAYER_STORAGE_KEY = "fencing_drill_player_v1";

function loadSavedPlayerConfig(): DrillPlayerConfig {
  try {
    const raw = window.localStorage.getItem(PLAYER_STORAGE_KEY);
    if (raw) {
      const parsed = JSON.parse(raw) as Partial<DrillPlayerConfig>;
      const h = Number(parsed.heightM);
      const g: FencerGender = parsed.gender === "male" ? "male" : "female";
      return {
        leftHanded: Boolean(parsed.leftHanded),
        heightM: Number.isFinite(h) ? Math.max(1.6, Math.min(2.05, h)) : 1.8,
        gender: g,
      };
    }
  } catch {
    // Ignore storage access errors
  }
  return { leftHanded: false, heightM: 1.8, gender: "female" };
}

function savePlayerConfig(cfg: DrillPlayerConfig): void {
  try {
    window.localStorage.setItem(PLAYER_STORAGE_KEY, JSON.stringify(cfg));
  } catch {
    // Ignore storage errors
  }
}

function loadSavedWeapon(): WeaponMode | null {
  try {
    const raw = window.localStorage.getItem(WEAPON_STORAGE_KEY);
    if (raw === "epee" || raw === "foil" || raw === "sabre") return raw;
  } catch {
    // Ignore storage access errors
  }
  return null;
}

function savePreferredWeapon(weapon: WeaponMode): void {
  try {
    window.localStorage.setItem(WEAPON_STORAGE_KEY, weapon);
  } catch {
    // Ignore storage errors
  }
}

function weaponScopeLabel(scope: DrillWeaponScope): string {
  if (scope === "any") return "Any Weapon";
  if (scope === "point") return "Épée / Foil";
  return WEAPON_LABELS[scope];
}

export class DrillStudioUI {
  private readonly cb: DrillStudioCallbacks;
  private readonly selectorRoot: HTMLElement;
  private readonly hudRoot: HTMLElement;
  private readonly controlsHudRoot: HTMLElement;
  private lastControlsKey = "";

  private filterStage: "all" | DrillStage = "all";
  private filterCategory: "all" | DrillCategory = "all";
  private filterWeapon: "all" | WeaponMode = "all";
  private chosenWeapon: WeaponMode = loadSavedWeapon() ?? "epee";
  private playerConfig: DrillPlayerConfig = loadSavedPlayerConfig();
  private selectedId: string = DRILL_CATALOG[0]?.id ?? "";
  private activeDrillId: string | null = null;
  private selectorVisible = false;
  private hudVisible = false;
  private starting = false;

  // Selector DOM
  private listEl!: HTMLElement;
  private detailEl!: HTMLElement;
  private statusEl!: HTMLElement;
  private startBtn!: HTMLButtonElement;
  private heightSliderEl!: HTMLInputElement;
  private heightValEl!: HTMLElement;
  private aimAssistChkEl!: HTMLInputElement;
  private parryAssistChkEl!: HTMLInputElement;

  // In-drill HUD DOM
  private hudTitleEl!: HTMLElement;
  private hudCatEl!: HTMLElement;
  private hudCoachEl!: HTMLElement;
  private hudRepsEl!: HTMLElement;
  private hudStatusEl!: HTMLElement;
  private hudProgressFillEl!: HTMLElement;
  private hudCriteriaListEl!: HTMLElement;
  private hudCriteriaBoxEl!: HTMLElement;
  private controlsHudBodyEl!: HTMLElement;
  private hudGaugeWrapEl!: HTMLElement;
  private hudGaugeLabelEl!: HTMLElement;
  private hudGaugeValEl!: HTMLElement;
  private hudGaugeZoneEl!: HTMLElement;
  private hudGaugeMarkerEl!: HTMLElement;
  private hudToastEl!: HTMLElement;
  private hudCompleteEl!: HTMLElement;
  private hudNextBtnEl!: HTMLButtonElement;

  constructor(container: HTMLElement, cb: DrillStudioCallbacks) {
    this.cb = cb;

    this.selectorRoot = document.createElement("div");
    this.selectorRoot.id = "drill-selector-overlay";
    this.selectorRoot.className = "drill-selector-overlay hidden";
    this.selectorRoot.innerHTML = this.buildSelectorMarkup();
    container.appendChild(this.selectorRoot);

    this.hudRoot = document.createElement("div");
    this.hudRoot.id = "drill-live-hud";
    this.hudRoot.className = "drill-live-hud hidden";
    this.hudRoot.innerHTML = this.buildHudMarkup();
    container.appendChild(this.hudRoot);

    this.controlsHudRoot = document.createElement("div");
    this.controlsHudRoot.id = "drill-controls-hud";
    this.controlsHudRoot.className = "drill-controls-hud hidden";
    this.controlsHudRoot.innerHTML = `
      <div class="drill-controls-hud-kicker">CURRENT CONTROLS</div>
      <div class="drill-controls-hud-body" id="drill-controls-hud-body"></div>
    `;
    container.appendChild(this.controlsHudRoot);

    this.bindDom();
    this.renderList();
    this.renderDetail();
  }

  private buildSelectorMarkup(): string {
    return `
      <div class="drill-selector-card">
        <div class="drill-selector-header">
          <div class="bout-lobby-brand">
            <span class="bout-lobby-kicker">TRAINING DRILLS (?DRILL)</span>
            <h2>SELECT A DRILL &amp; COACH</h2>
          </div>
          <div class="drill-header-actions" style="display:flex;align-items:center;gap:12px;">
            <label class="lobby-chk" title="Subtle magnetic snap to target when extending your arm (player only)"><input type="checkbox" id="drill-chk-aim-assist" checked /> Aim Assist</label>
            <label class="lobby-chk" title="Tap LB (or E) for a brief line-locked geometric auto-parry (player only)"><input type="checkbox" id="drill-chk-parry-assist" checked /> Auto-Parry (LB / E)</label>
            <button type="button" class="lobby-ghost-btn" id="drill-back-lobby">Bout Lobby</button>
          </div>
        </div>

        <div class="drill-filters">
          <div class="lobby-mini-seg" id="drill-stage-seg">
            <button type="button" data-stage="all" class="active">All Stages</button>
            <button type="button" data-stage="0">S0 · Fundamentals</button>
            <button type="button" data-stage="1">S1 · Bladework</button>
          </div>
          <div class="lobby-mini-seg" id="drill-cat-seg">
            <button type="button" data-cat="all" class="active">All Skills</button>
            <button type="button" data-cat="footwork">Footwork</button>
            <button type="button" data-cat="defensive">Defensive</button>
            <button type="button" data-cat="offensive">Offensive</button>
          </div>
          <div class="lobby-mini-seg" id="drill-weapon-seg">
            <button type="button" data-weapon="all" class="active">All Weapons</button>
            <button type="button" data-weapon="epee">Épée</button>
            <button type="button" data-weapon="foil">Foil</button>
            <button type="button" data-weapon="sabre">Sabre</button>
          </div>
        </div>

        <div class="drill-player-bar">
          <span class="drill-player-label">Your Fencer</span>
          <div class="lobby-mini-seg" id="drill-gender-seg">
            <button type="button" data-gender="female" class="${this.playerConfig.gender === "female" ? "active" : ""}">Female</button>
            <button type="button" data-gender="male" class="${this.playerConfig.gender === "male" ? "active" : ""}">Male</button>
          </div>
          <div class="lobby-mini-seg" id="drill-hand-seg">
            <button type="button" data-lh="0" class="${this.playerConfig.leftHanded ? "" : "active"}">Right-Handed</button>
            <button type="button" data-lh="1" class="${this.playerConfig.leftHanded ? "active" : ""}">Left-Handed</button>
          </div>
          <label class="drill-height-control">
            <span>Height</span>
            <input type="range" id="drill-height-slider" min="1.60" max="2.05" step="0.01" value="${this.playerConfig.heightM.toFixed(2)}" />
            <strong id="drill-height-val">${this.playerConfig.heightM.toFixed(2)} m</strong>
          </label>
        </div>

        <div class="drill-selector-grid">
          <section class="lobby-col">
            <div class="lobby-col-head">
              <h3>Available Drills</h3>
            </div>
            <div class="lobby-scroll" id="drill-list"></div>
          </section>
          <section class="lobby-col drill-brief-col">
            <div class="lobby-col-head">
              <h3>Drill Briefing &amp; Success Criteria</h3>
            </div>
            <div class="drill-brief-body" id="drill-detail"></div>
          </section>
        </div>

        <div class="bout-lobby-footer">
          <div class="lobby-status-msg" id="drill-status-msg">Choose a drill to practice specific footwork or bladework criteria.</div>
          <button type="button" class="lobby-start-btn" id="drill-start-btn">
            START DRILL <span class="start-hint">or press Enter</span>
          </button>
        </div>
      </div>
    `;
  }

  private buildHudMarkup(): string {
    return `
      <div class="drill-hud-bar">
        <div class="drill-hud-top">
          <div class="drill-hud-title-group">
            <span class="drill-cat-pill" id="dhud-cat">Footwork</span>
            <strong id="dhud-title">Drill</strong>
            <span class="drill-coach-tag" id="dhud-coach">Coach</span>
          </div>
          <div class="drill-hud-right">
            <span class="drill-rep-pill" id="dhud-reps">Rep 1 / 3</span>
            <button type="button" class="drill-hud-btn" id="dhud-toggle-criteria" title="Toggle criteria explanation">Criteria</button>
            <button type="button" class="drill-hud-btn" id="dhud-reset-rep" title="Reset current rep (R)">Reset (R)</button>
            <button type="button" class="drill-hud-btn" id="dhud-change-drill" title="Back to drill selector (Esc)">Drills (Esc)</button>
          </div>
        </div>

        <div class="drill-hud-status-row">
          <span class="drill-hud-status" id="dhud-status">Ready</span>
          <div class="drill-progress-track"><div class="drill-progress-fill" id="dhud-progress"></div></div>
        </div>

        <div class="drill-gauge-wrap hidden" id="dhud-gauge-wrap">
          <div class="drill-gauge-head">
            <span id="dhud-gauge-label">Measure</span>
            <strong id="dhud-gauge-val">2.00 m</strong>
          </div>
          <div class="drill-gauge-track">
            <div class="drill-gauge-zone" id="dhud-gauge-zone"></div>
            <div class="drill-gauge-marker" id="dhud-gauge-marker"></div>
          </div>
        </div>

        <div class="drill-criteria-box" id="dhud-criteria-box">
          <ul id="dhud-criteria-list"></ul>
        </div>
      </div>

      <div class="drill-toast hidden" id="dhud-toast"></div>

      <div class="drill-complete-banner hidden" id="dhud-complete">
        <div class="drill-complete-title">DRILL COMPLETE!</div>
        <div class="drill-complete-actions">
          <button type="button" class="lobby-start-btn" id="dhud-next-drill">Next Drill →</button>
          <button type="button" class="lobby-ghost-btn" id="dhud-run-again">Run Again</button>
          <button type="button" class="lobby-ghost-btn" id="dhud-all-drills">All Drills</button>
        </div>
      </div>
    `;
  }

  private bindDom(): void {
    this.listEl = this.selectorRoot.querySelector("#drill-list") as HTMLElement;
    this.detailEl = this.selectorRoot.querySelector("#drill-detail") as HTMLElement;
    this.statusEl = this.selectorRoot.querySelector("#drill-status-msg") as HTMLElement;
    this.startBtn = this.selectorRoot.querySelector("#drill-start-btn") as HTMLButtonElement;
    this.heightSliderEl = this.selectorRoot.querySelector("#drill-height-slider") as HTMLInputElement;
    this.heightValEl = this.selectorRoot.querySelector("#drill-height-val") as HTMLElement;
    this.aimAssistChkEl = this.selectorRoot.querySelector("#drill-chk-aim-assist") as HTMLInputElement;
    this.parryAssistChkEl = this.selectorRoot.querySelector("#drill-chk-parry-assist") as HTMLInputElement;

    this.hudTitleEl = this.hudRoot.querySelector("#dhud-title") as HTMLElement;
    this.hudCatEl = this.hudRoot.querySelector("#dhud-cat") as HTMLElement;
    this.hudCoachEl = this.hudRoot.querySelector("#dhud-coach") as HTMLElement;
    this.hudRepsEl = this.hudRoot.querySelector("#dhud-reps") as HTMLElement;
    this.hudStatusEl = this.hudRoot.querySelector("#dhud-status") as HTMLElement;
    this.hudProgressFillEl = this.hudRoot.querySelector("#dhud-progress") as HTMLElement;
    this.hudCriteriaBoxEl = this.hudRoot.querySelector("#dhud-criteria-box") as HTMLElement;
    this.hudCriteriaListEl = this.hudRoot.querySelector("#dhud-criteria-list") as HTMLElement;
    this.controlsHudBodyEl = this.controlsHudRoot.querySelector("#drill-controls-hud-body") as HTMLElement;
    this.hudGaugeWrapEl = this.hudRoot.querySelector("#dhud-gauge-wrap") as HTMLElement;
    this.hudGaugeLabelEl = this.hudRoot.querySelector("#dhud-gauge-label") as HTMLElement;
    this.hudGaugeValEl = this.hudRoot.querySelector("#dhud-gauge-val") as HTMLElement;
    this.hudGaugeZoneEl = this.hudRoot.querySelector("#dhud-gauge-zone") as HTMLElement;
    this.hudGaugeMarkerEl = this.hudRoot.querySelector("#dhud-gauge-marker") as HTMLElement;
    this.hudToastEl = this.hudRoot.querySelector("#dhud-toast") as HTMLElement;
    this.hudCompleteEl = this.hudRoot.querySelector("#dhud-complete") as HTMLElement;
    this.hudNextBtnEl = this.hudRoot.querySelector("#dhud-next-drill") as HTMLButtonElement;

    this.selectorRoot.querySelector("#drill-back-lobby")?.addEventListener("click", () => {
      this.hideSelector();
      this.hideHud();
      this.cb.onExitToLobby();
    });
    this.aimAssistChkEl.addEventListener("change", () => {
      this.cb.onAimAssistChange(this.aimAssistChkEl.checked);
    });
    this.parryAssistChkEl.addEventListener("change", () => {
      this.cb.onParryAssistChange(this.parryAssistChkEl.checked);
    });

    this.selectorRoot.querySelectorAll<HTMLButtonElement>("#drill-stage-seg button").forEach((btn) => {
      btn.addEventListener("click", () => {
        const raw = btn.dataset.stage ?? "all";
        this.filterStage = raw === "all" ? "all" : (Number(raw) as DrillStage);
        this.selectorRoot
          .querySelectorAll<HTMLButtonElement>("#drill-stage-seg button")
          .forEach((b) => b.classList.toggle("active", b === btn));
        this.renderList();
        this.renderDetail();
      });
    });

    this.selectorRoot.querySelectorAll<HTMLButtonElement>("#drill-cat-seg button").forEach((btn) => {
      btn.addEventListener("click", () => {
        this.filterCategory = (btn.dataset.cat ?? "all") as "all" | DrillCategory;
        this.selectorRoot
          .querySelectorAll<HTMLButtonElement>("#drill-cat-seg button")
          .forEach((b) => b.classList.toggle("active", b === btn));
        this.renderList();
        this.renderDetail();
      });
    });

    this.selectorRoot.querySelectorAll<HTMLButtonElement>("#drill-weapon-seg button").forEach((btn) => {
      btn.addEventListener("click", () => {
        this.filterWeapon = (btn.dataset.weapon ?? "all") as "all" | WeaponMode;
        if (this.filterWeapon !== "all") {
          this.chosenWeapon = this.filterWeapon;
          savePreferredWeapon(this.chosenWeapon);
        }
        this.selectorRoot
          .querySelectorAll<HTMLButtonElement>("#drill-weapon-seg button")
          .forEach((b) => b.classList.toggle("active", b === btn));
        this.renderList();
        this.renderDetail();
      });
    });

    this.selectorRoot.querySelectorAll<HTMLButtonElement>("#drill-gender-seg button").forEach((btn) => {
      btn.addEventListener("click", () => {
        this.playerConfig.gender = btn.dataset.gender === "male" ? "male" : "female";
        savePlayerConfig(this.playerConfig);
        this.selectorRoot
          .querySelectorAll<HTMLButtonElement>("#drill-gender-seg button")
          .forEach((b) => b.classList.toggle("active", b === btn));
        this.cb.onPlayerConfigChange?.({ ...this.playerConfig });
      });
    });

    this.selectorRoot.querySelectorAll<HTMLButtonElement>("#drill-hand-seg button").forEach((btn) => {
      btn.addEventListener("click", () => {
        this.playerConfig.leftHanded = btn.dataset.lh === "1";
        savePlayerConfig(this.playerConfig);
        this.selectorRoot
          .querySelectorAll<HTMLButtonElement>("#drill-hand-seg button")
          .forEach((b) => b.classList.toggle("active", b === btn));
        this.cb.onPlayerConfigChange?.({ ...this.playerConfig });
      });
    });

    this.heightSliderEl.addEventListener("input", () => {
      const h = Number(this.heightSliderEl.value);
      if (!Number.isFinite(h)) return;
      this.playerConfig.heightM = Math.max(1.6, Math.min(2.05, h));
      this.heightValEl.textContent = `${this.playerConfig.heightM.toFixed(2)} m`;
      savePlayerConfig(this.playerConfig);
      this.cb.onPlayerConfigChange?.({ ...this.playerConfig });
    });

    this.startBtn.addEventListener("click", () => {
      void this.triggerStartSelected();
    });

    this.hudRoot.querySelector("#dhud-toggle-criteria")?.addEventListener("click", () => {
      this.hudCriteriaBoxEl.classList.toggle("hidden");
    });
    this.hudRoot.querySelector("#dhud-reset-rep")?.addEventListener("click", () => {
      this.cb.onResetRep();
    });
    this.hudRoot.querySelector("#dhud-change-drill")?.addEventListener("click", () => {
      this.cb.onOpenSelector();
    });
    this.hudNextBtnEl.addEventListener("click", () => {
      if (this.starting || !this.activeDrillId) return;
      const next = getNextDrill(this.activeDrillId);
      if (!next) return;
      this.selectedId = next.id;
      const nextWeapon = resolveDrillWeapon(next.weapon, this.chosenWeapon);
      this.starting = true;
      this.hudNextBtnEl.disabled = true;
      void this.cb
        .onStartDrill(next, nextWeapon, { ...this.playerConfig })
        .finally(() => {
          this.starting = false;
          this.hudNextBtnEl.disabled = false;
        });
    });
    this.hudRoot.querySelector("#dhud-run-again")?.addEventListener("click", () => {
      this.cb.onRestartDrill();
    });
    this.hudRoot.querySelector("#dhud-all-drills")?.addEventListener("click", () => {
      this.cb.onOpenSelector();
    });
  }

  private filteredDrills(): DrillDefinition[] {
    return DRILL_CATALOG.filter((d) => {
      if (this.filterStage !== "all" && d.stage !== this.filterStage) return false;
      if (this.filterCategory !== "all" && d.category !== this.filterCategory) return false;
      if (this.filterWeapon !== "all" && !drillSupportsWeapon(d.weapon, this.filterWeapon)) {
        return false;
      }
      return true;
    });
  }

  public getPlayerConfig(): DrillPlayerConfig {
    return { ...this.playerConfig };
  }

  public setDefaultWeapon(weapon: WeaponMode, force = false): void {
    if (force || loadSavedWeapon() === null) {
      this.chosenWeapon = weapon;
      if (force) savePreferredWeapon(weapon);
    }
    this.renderDetail();
  }

  public getSelectedDrill(): DrillDefinition | null {
    const list = this.filteredDrills();
    return list.find((d) => d.id === this.selectedId) ?? list[0] ?? null;
  }

  public selectDrillById(id: string): void {
    const found = DRILL_CATALOG.find((d) => d.id === id);
    if (found) {
      this.selectedId = found.id;
      this.renderList();
      this.renderDetail();
    }
  }

  private renderList(): void {
    const drills = this.filteredDrills();
    const progress = loadDrillProgress();
    if (drills.length === 0) {
      this.listEl.innerHTML = `<div class="drill-empty-msg">No drills match the current filter.</div>`;
      return;
    }
    if (!drills.some((d) => d.id === this.selectedId)) {
      this.selectedId = drills[0].id;
    }

    this.listEl.innerHTML = drills
      .map((d) => {
        const active = d.id === this.selectedId ? "active" : "";
        const done = progress[d.id]?.completed ? `<span class="drill-done-badge">✓ Done</span>` : "";
        return `
          <button type="button" class="lobby-choice-card drill-card ${active}" data-drill="${d.id}">
            <div class="choice-top">
              <strong>${d.title}</strong>
              <span class="choice-badge drill-cat-${d.category}">${CATEGORY_LABELS[d.category]}</span>
            </div>
            <div class="choice-sub">Stage ${d.stage} · ${weaponScopeLabel(d.weapon)} · ${d.targetReps} reps ${done}</div>
            <div class="drill-card-summary">${d.summary}</div>
          </button>
        `;
      })
      .join("");

    this.listEl.querySelectorAll<HTMLButtonElement>(".drill-card").forEach((btn) => {
      btn.addEventListener("click", () => {
        this.selectedId = btn.dataset.drill ?? this.selectedId;
        this.renderList();
        this.renderDetail();
      });
    });
  }

  private renderDetail(): void {
    const drill = this.getSelectedDrill();
    if (!drill) {
      this.detailEl.innerHTML = `<div class="drill-empty-msg">Select a drill to inspect its criteria.</div>`;
      this.startBtn.disabled = true;
      return;
    }
    this.startBtn.disabled = false;
    const criteriaHtml = drill.criteria.map((c) => `<li>${c}</li>`).join("");
    const coachKindLabel =
      drill.coach.kind === "python-coach"
        ? `Python Coach (${drill.coach.botId})`
        : drill.coach.kind === "scripted"
          ? "Scripted Coach"
          : "Built-in Sparring Partner";

    const supportedWeapons = getSupportedWeapons(drill.weapon);
    const activeWeapon = resolveDrillWeapon(drill.weapon, this.chosenWeapon);
    const weaponPickerHtml =
      supportedWeapons.length > 1
        ? `
      <div class="drill-brief-section">
        <div class="drill-brief-label">Practice Weapon</div>
        <div class="lobby-mini-seg" id="drill-brief-weapon-seg">
          ${supportedWeapons
            .map(
              (w) =>
                `<button type="button" data-w="${w}" class="${w === activeWeapon ? "active" : ""}">${WEAPON_LABELS[w]}</button>`,
            )
            .join("")}
        </div>
      </div>`
        : "";

    const controlsHtml =
      drill.controls && drill.controls.length > 0
        ? `
      <div class="drill-brief-section">
        <div class="drill-brief-label">Controls (Gamepad · Keyboard / Mouse)</div>
        <div class="drill-controls-list">
          ${drill.controls
            .map(
              (c) => `
            <div class="drill-control-row">
              <span class="drill-ctrl-action">${c.action}</span>
              <span class="drill-ctrl-gp">🎮 ${c.gamepad}</span>
              <span class="drill-ctrl-kbm">⌨ ${c.kbm}</span>
            </div>`,
            )
            .join("")}
        </div>
      </div>`
        : "";

    this.detailEl.innerHTML = `
      <div class="drill-brief-head">
        <span class="choice-badge drill-cat-${drill.category}">${CATEGORY_LABELS[drill.category]}</span>
        <span class="drill-meta-chip">Stage ${drill.stage}</span>
        <span class="drill-meta-chip">${weaponScopeLabel(drill.weapon)}</span>
        <span class="drill-meta-chip">${drill.targetReps} Reps</span>
      </div>
      <h4 class="drill-brief-title">${drill.title}</h4>
      <p class="drill-brief-instructions">${drill.instructions}</p>
      ${weaponPickerHtml}
      ${controlsHtml}
      <div class="drill-brief-section">
        <div class="drill-brief-label">Success &amp; Failure Criteria</div>
        <ul class="drill-brief-criteria">${criteriaHtml}</ul>
      </div>

      <div class="drill-brief-section drill-coach-box">
        <div class="drill-brief-label">Coach Partner · ${coachKindLabel}</div>
        <div class="drill-coach-name">${drill.coach.label}</div>
        <div class="drill-coach-desc">${drill.coach.description}</div>
      </div>
    `;

    this.detailEl
      .querySelectorAll<HTMLButtonElement>("#drill-brief-weapon-seg button")
      .forEach((btn) => {
        btn.addEventListener("click", () => {
          const w = btn.dataset.w as WeaponMode | undefined;
          if (!w) return;
          this.chosenWeapon = w;
          savePreferredWeapon(w);
          this.detailEl
            .querySelectorAll<HTMLButtonElement>("#drill-brief-weapon-seg button")
            .forEach((b) => b.classList.toggle("active", b === btn));
        });
      });
  }

  public async triggerStartSelected(): Promise<void> {
    if (this.starting) return;
    const drill = this.getSelectedDrill();
    if (!drill) return;
    const activeWeapon = resolveDrillWeapon(drill.weapon, this.chosenWeapon);
    this.starting = true;
    this.startBtn.disabled = true;
    this.statusEl.textContent = `Starting ${drill.title} (${WEAPON_LABELS[activeWeapon]} · ${drill.coach.label})…`;
    try {
      await this.cb.onStartDrill(drill, activeWeapon, { ...this.playerConfig });
      this.hideSelector();
      if (!this.hudVisible) {
        this.showHud(drill, activeWeapon);
      }
    } catch (err) {
      this.statusEl.textContent = `Failed to start drill: ${err instanceof Error ? err.message : String(err)}`;
    } finally {
      this.starting = false;
      this.startBtn.disabled = false;
    }
  }

  public syncAssistSettings(aimAssist: boolean, parryAssist: boolean): void {
    this.aimAssistChkEl.checked = aimAssist;
    this.parryAssistChkEl.checked = parryAssist;
  }

  public showSelector(): void {
    this.selectorVisible = true;
    this.selectorRoot.classList.remove("hidden");
    this.renderList();
    this.renderDetail();
    this.statusEl.textContent = "Choose a drill to practice specific footwork or bladework criteria.";
  }

  public hideSelector(): void {
    this.selectorVisible = false;
    this.selectorRoot.classList.add("hidden");
  }

  public isSelectorVisible(): boolean {
    return this.selectorVisible;
  }

  public showHud(
    drill: DrillDefinition,
    activeWeapon: WeaponMode,
    coachFallbackNotice?: string,
  ): void {
    this.hudVisible = true;
    this.activeDrillId = drill.id;
    this.hudRoot.classList.remove("hidden");
    this.hudTitleEl.textContent = drill.title;
    this.hudCatEl.textContent = `${WEAPON_LABELS[activeWeapon]} · ${CATEGORY_LABELS[drill.category]}`;
    this.hudCatEl.className = `drill-cat-pill drill-cat-${drill.category}`;
    this.hudCoachEl.textContent = coachFallbackNotice
      ? `${drill.coach.label} (${coachFallbackNotice})`
      : drill.coach.label;
    this.hudCriteriaListEl.innerHTML = drill.criteria.map((c) => `<li>${c}</li>`).join("");
    this.hudCriteriaBoxEl.classList.remove("hidden");
    this.lastControlsKey = "";
    this.renderActiveControls(drill.controls ? [drill.controls[0]] : []);
    this.hudCompleteEl.classList.add("hidden");
    this.hudToastEl.classList.add("hidden");

    const next = getNextDrill(drill.id);
    if (next) {
      const nextWeapon = resolveDrillWeapon(next.weapon, this.chosenWeapon);
      this.hudNextBtnEl.classList.remove("hidden");
      this.hudNextBtnEl.textContent = `Next: ${next.title} (${WEAPON_LABELS[nextWeapon]}) →`;
    } else {
      this.hudNextBtnEl.classList.add("hidden");
    }
  }

  public hideHud(): void {
    this.hudVisible = false;
    this.hudRoot.classList.add("hidden");
    this.controlsHudRoot.classList.add("hidden");
    this.lastControlsKey = "";
  }

  private renderActiveControls(
    controls: readonly { action: string; gamepad: string; kbm: string }[],
  ): void {
    if (!this.hudVisible || controls.length === 0) {
      this.controlsHudRoot.classList.add("hidden");
      this.lastControlsKey = "";
      return;
    }
    const key = controls.map((c) => `${c.action}|${c.gamepad}|${c.kbm}`).join(";;");
    this.controlsHudRoot.classList.remove("hidden");
    if (key === this.lastControlsKey) return;
    this.lastControlsKey = key;
    this.controlsHudBodyEl.innerHTML = controls
      .map(
        (c) => `
        <div class="drill-chud-item">
          <div class="drill-chud-action">${c.action}</div>
          <div class="drill-chud-bindings">
            <span class="drill-chud-gp">🎮 ${c.gamepad}</span>
            <span class="drill-chud-kbm">⌨ ${c.kbm}</span>
          </div>
        </div>`,
      )
      .join("");
  }

  public isHudVisible(): boolean {
    return this.hudVisible;
  }

  public updateHud(session: DrillSessionSnapshot): void {
    if (!this.hudVisible) return;
    const { drill, passedReps, currentRep, streak, completed, outcome, toast } = session;

    const streakTag = streak >= 2 ? ` · 🔥${streak}` : "";
    this.hudRepsEl.textContent = completed
      ? `Done ${passedReps} / ${drill.targetReps}`
      : `Rep ${currentRep} / ${drill.targetReps} (${passedReps}✓${streakTag})`;
    this.hudStatusEl.textContent = outcome.statusText;
    this.hudProgressFillEl.style.width = `${Math.round(Math.max(0, Math.min(1, outcome.progress)) * 100)}%`;

    if (outcome.gauge) {
      const g = outcome.gauge;
      this.hudGaugeWrapEl.classList.remove("hidden");
      this.hudGaugeLabelEl.textContent = g.label;
      this.hudGaugeValEl.textContent = g.textValue ?? `${g.value.toFixed(2)}${g.unit ? " " + g.unit : ""}`;
      this.hudGaugeValEl.classList.toggle("in-zone", Boolean(g.inZone));

      const span = Math.max(1e-5, g.max - g.min);
      const pct = Math.max(0, Math.min(100, ((g.value - g.min) / span) * 100));
      this.hudGaugeMarkerEl.style.left = `${pct.toFixed(1)}%`;
      this.hudGaugeMarkerEl.classList.toggle("in-zone", Boolean(g.inZone));

      if (g.targetMin !== undefined && g.targetMax !== undefined) {
        const zLeft = Math.max(0, Math.min(100, ((g.targetMin - g.min) / span) * 100));
        const zRight = Math.max(zLeft, Math.min(100, ((g.targetMax - g.min) / span) * 100));
        this.hudGaugeZoneEl.style.display = "block";
        this.hudGaugeZoneEl.style.left = `${zLeft.toFixed(1)}%`;
        this.hudGaugeZoneEl.style.width = `${(zRight - zLeft).toFixed(1)}%`;
      } else {
        this.hudGaugeZoneEl.style.display = "none";
      }
    } else {
      this.hudGaugeWrapEl.classList.add("hidden");
    }

    if (toast) {
      this.hudToastEl.classList.remove("hidden", "passed", "failed");
      this.hudToastEl.classList.add(toast.kind);
      this.hudToastEl.textContent = `${toast.kind === "passed" ? "✓" : "✗"} ${toast.message}`;
    } else {
      this.hudToastEl.classList.add("hidden");
    }

    this.hudCompleteEl.classList.toggle("hidden", !completed);
    if (completed) {
      this.renderActiveControls([]);
    } else if (outcome.activeControls && outcome.activeControls.length > 0) {
      this.renderActiveControls(outcome.activeControls);
    } else if (drill.controls && drill.controls.length > 0) {
      this.renderActiveControls([drill.controls[0]]);
    } else {
      this.renderActiveControls([]);
    }
  }
}
