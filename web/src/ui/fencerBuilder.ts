/**
 * Build Your Fencer UI: live-previewed fencer customization drawer backed by DOM `localStorage`,
 * with height, weapon, handedness, gender, preset stat archetypes, shoe colorway, black/white mask,
 * and a Reset to Default confirmation modal.
 */
import { SHOE_COLORWAYS, type ShoeColorwayId } from "../renderer/shoeColorways";
import type { FencerGender } from "../renderer/wireframePipeline";
import { ARCHETYPE_PRESETS } from "./boutLobby";
import type { BladeFirmnessId, WeaponMode } from "./formSandbox";
import {
  resetPlayerProfile,
  savePlayerProfile,
  type PlayerProfile,
} from "./playerProfile";

export interface FencerBuilderCallbacks {
  onChange: (profile: PlayerProfile) => void;
  onBackHome: () => void;
  onGoDrills: () => void;
  onGoBout: () => void;
}

const STAT_LABELS = ["Torque", "Whip", "Speed", "Reversal", "Stam Eff", "Regen"] as const;

export class FencerBuilderUI {
  private readonly root: HTMLElement;
  private readonly cb: FencerBuilderCallbacks;
  private profile: PlayerProfile;
  private visible = false;

  private heightSliderEl!: HTMLInputElement;
  private heightValEl!: HTMLElement;
  private gripRowEl!: HTMLElement;
  private maskRowEl!: HTMLElement;
  private maskNoteEl!: HTMLElement;
  private archListEl!: HTMLElement;
  private shoeLabelEl!: HTMLElement;
  private shoeWrapEl!: HTMLElement;
  private confirmModalEl!: HTMLElement;

  constructor(container: HTMLElement, initialProfile: PlayerProfile, cb: FencerBuilderCallbacks) {
    this.cb = cb;
    this.profile = { ...initialProfile, stats: [...initialProfile.stats] };

    this.root = document.createElement("div");
    this.root.id = "fencer-builder-overlay";
    this.root.className = "fencer-builder-overlay hidden";
    this.root.innerHTML = this.buildHtml();
    container.appendChild(this.root);

    this.bindDom();
    this.syncDomFromProfile();
  }

  private buildHtml(): string {
    const shoeButtons = SHOE_COLORWAYS.map(
      (c) => `
      <button type="button" data-shoe="${c.id}" title="${c.label}" style="display:inline-flex;align-items:center;gap:4px;padding:4px 7px;border-radius:6px;border:1px solid rgba(255,255,255,0.24);background:rgba(15,23,42,0.58);cursor:pointer">
        <span style="width:12px;height:12px;border-radius:3px;background:${c.primaryHex};border:1px solid rgba(255,255,255,0.35);display:inline-block"></span>
        <span style="width:8px;height:12px;border-radius:2px;background:${c.secondaryHex};border:1px solid rgba(255,255,255,0.25);display:inline-block"></span>
      </button>`,
    ).join("");

    return `
      <div class="fencer-builder-panel">
        <div class="fb-header">
          <div>
            <div class="fb-kicker">SAVED TO BROWSER STORAGE</div>
            <h2>Build Your Fencer</h2>
          </div>
          <button type="button" class="lobby-ghost-btn" id="fb-back-home">&larr; Home</button>
        </div>

        <div class="fb-body">
          <div class="fb-section">
            <div class="lobby-label">Weapon</div>
            <div class="lobby-seg" id="fb-weapon-seg">
              <button type="button" data-weapon="epee">Épée</button>
              <button type="button" data-weapon="foil">Foil</button>
              <button type="button" data-weapon="sabre">Sabre</button>
            </div>
          </div>

          <div class="fb-grid-2">
            <div class="fb-section">
              <div class="lobby-label">Handedness</div>
              <div class="lobby-seg" id="fb-hand-seg">
                <button type="button" data-lh="0">Right</button>
                <button type="button" data-lh="1">Left</button>
              </div>
            </div>
            <div class="fb-section">
              <div class="lobby-label">Model</div>
              <div class="lobby-seg" id="fb-gender-seg">
                <button type="button" data-gender="female">Female</button>
                <button type="button" data-gender="male">Male</button>
              </div>
            </div>
          </div>

          <div class="fb-section">
            <div class="lobby-slider-row">
              <span class="lobby-label">Height</span>
              <span class="lobby-val" id="fb-height-val">1.80 m</span>
            </div>
            <input type="range" id="fb-height-slider" min="1.60" max="2.05" step="0.01" value="1.80" />
          </div>

          <div class="fb-grid-2">
            <div class="fb-section" id="fb-mask-row">
              <div class="lobby-label">Mask <span id="fb-mask-note" style="font-weight:400;opacity:0.65"></span></div>
              <div class="lobby-seg" id="fb-mask-seg">
                <button type="button" data-wm="0">Black</button>
                <button type="button" data-wm="1">White</button>
              </div>
            </div>
            <div class="fb-section" id="fb-grip-row">
              <div class="lobby-label">Épée Grip</div>
              <div class="lobby-seg" id="fb-grip-seg">
                <button type="button" data-fg="0">Pistol</button>
                <button type="button" data-fg="1">French</button>
              </div>
            </div>
          </div>

          <div class="fb-section">
            <div class="lobby-label">Blade Firmness</div>
            <div class="lobby-seg" id="fb-firm-seg">
              <button type="button" data-firm="flexible">Flex</button>
              <button type="button" data-firm="medium">Med</button>
              <button type="button" data-firm="firm">Firm</button>
              <button type="button" data-firm="extraFirm">Stiff</button>
            </div>
          </div>

          <div class="fb-section">
            <div class="lobby-slider-row">
              <span class="lobby-label">Shoe Color</span>
              <span class="lobby-val" id="fb-shoe-val">Classic White</span>
            </div>
            <div id="fb-shoe-seg" style="display:flex;flex-wrap:wrap;gap:5px;margin-top:4px">${shoeButtons}</div>
          </div>

          <div class="fb-section">
            <div class="lobby-label">Stat Build (Preset Archetypes)</div>
            <div class="lobby-scroll fb-arch-list" id="fb-arch-list"></div>
          </div>
        </div>

        <div class="fb-footer">
          <button type="button" class="fb-reset-btn" id="fb-reset-btn">Reset to Default</button>
          <div class="fb-footer-actions">
            <button type="button" class="lobby-ghost-btn" id="fb-go-drills">Drills</button>
            <button type="button" class="fb-primary-btn" id="fb-go-bout">Practice Bout &rarr;</button>
          </div>
        </div>
      </div>

      <div class="fb-confirm-backdrop hidden" id="fb-confirm-modal">
        <div class="fb-confirm-dialog" role="dialog" aria-modal="true" aria-labelledby="fb-confirm-title">
          <h3 id="fb-confirm-title">Reset Fencer Preferences?</h3>
          <p>This will delete your saved fencer settings from browser storage and restore all defaults (Épée, 1.80 m, Right-handed, Balanced stats, Classic White shoes, Black mask).</p>
          <div class="fb-confirm-actions">
            <button type="button" class="lobby-ghost-btn" id="fb-confirm-cancel">Cancel</button>
            <button type="button" class="fb-danger-btn" id="fb-confirm-ok">Delete &amp; Restore Defaults</button>
          </div>
        </div>
      </div>
    `;
  }

  private bindDom(): void {
    this.heightSliderEl = this.root.querySelector("#fb-height-slider") as HTMLInputElement;
    this.heightValEl = this.root.querySelector("#fb-height-val") as HTMLElement;
    this.gripRowEl = this.root.querySelector("#fb-grip-row") as HTMLElement;
    this.maskRowEl = this.root.querySelector("#fb-mask-row") as HTMLElement;
    this.maskNoteEl = this.root.querySelector("#fb-mask-note") as HTMLElement;
    this.archListEl = this.root.querySelector("#fb-arch-list") as HTMLElement;
    this.shoeLabelEl = this.root.querySelector("#fb-shoe-val") as HTMLElement;
    this.shoeWrapEl = this.root.querySelector("#fb-shoe-seg") as HTMLElement;
    this.confirmModalEl = this.root.querySelector("#fb-confirm-modal") as HTMLElement;

    const wireSeg = (selector: string, onPick: (btn: HTMLButtonElement) => void) => {
      const wrap = this.root.querySelector(selector);
      if (!wrap) return;
      wrap.querySelectorAll<HTMLButtonElement>("button").forEach((btn) => {
        btn.addEventListener("click", () => {
          onPick(btn);
          this.commitChange();
        });
      });
    };

    wireSeg("#fb-weapon-seg", (btn) => {
      const w = (btn.dataset.weapon ?? "epee") as WeaponMode;
      this.profile.weapon = w;
      if (w !== "epee") this.profile.frenchGrip = false;
      const curArch = ARCHETYPE_PRESETS.find((a) => a.id === this.profile.archetypeId);
      if (curArch && curArch.weapon !== "all" && curArch.weapon !== w) {
        this.profile.archetypeId = "balanced";
        this.profile.stats = [0, 0, 0, 0, 0, 0];
      }
    });

    wireSeg("#fb-hand-seg", (btn) => {
      this.profile.leftHanded = btn.dataset.lh === "1";
    });

    wireSeg("#fb-gender-seg", (btn) => {
      this.profile.gender = (btn.dataset.gender === "male" ? "male" : "female") as FencerGender;
    });

    wireSeg("#fb-mask-seg", (btn) => {
      this.profile.whiteMask = btn.dataset.wm === "1";
    });

    wireSeg("#fb-grip-seg", (btn) => {
      this.profile.frenchGrip = this.profile.weapon === "epee" && btn.dataset.fg === "1";
    });

    wireSeg("#fb-firm-seg", (btn) => {
      this.profile.firmness = (btn.dataset.firm ?? "medium") as BladeFirmnessId;
    });

    this.heightSliderEl.addEventListener("input", () => {
      this.profile.heightM = Number(this.heightSliderEl.value);
      this.heightValEl.textContent = `${this.profile.heightM.toFixed(2)} m`;
      this.commitChange();
    });

    this.shoeWrapEl.querySelectorAll<HTMLButtonElement>("button").forEach((btn) => {
      btn.addEventListener("click", () => {
        this.profile.shoeColorway = (btn.dataset.shoe ?? "classic_white") as ShoeColorwayId;
        this.commitChange();
      });
    });

    this.root.querySelector("#fb-back-home")?.addEventListener("click", () => this.cb.onBackHome());
    this.root.querySelector("#fb-go-drills")?.addEventListener("click", () => this.cb.onGoDrills());
    this.root.querySelector("#fb-go-bout")?.addEventListener("click", () => this.cb.onGoBout());

    this.root.querySelector("#fb-reset-btn")?.addEventListener("click", () => {
      this.confirmModalEl.classList.remove("hidden");
    });
    this.root.querySelector("#fb-confirm-cancel")?.addEventListener("click", () => {
      this.confirmModalEl.classList.add("hidden");
    });
    this.confirmModalEl.addEventListener("click", (e) => {
      if (e.target === this.confirmModalEl) {
        this.confirmModalEl.classList.add("hidden");
      }
    });
    this.root.querySelector("#fb-confirm-ok")?.addEventListener("click", () => {
      this.profile = resetPlayerProfile();
      this.confirmModalEl.classList.add("hidden");
      this.syncDomFromProfile();
      this.cb.onChange({ ...this.profile, stats: [...this.profile.stats] });
    });
  }

  private commitChange(): void {
    savePlayerProfile(this.profile);
    this.syncDomFromProfile();
    this.cb.onChange({ ...this.profile, stats: [...this.profile.stats] });
  }

  private syncSeg(selector: string, attr: string, val: string): void {
    const wrap = this.root.querySelector(selector);
    if (!wrap) return;
    wrap.querySelectorAll<HTMLButtonElement>("button").forEach((b) => {
      b.classList.toggle("active", b.dataset[attr] === val);
    });
  }

  private syncDomFromProfile(): void {
    this.syncSeg("#fb-weapon-seg", "weapon", this.profile.weapon);
    this.syncSeg("#fb-hand-seg", "lh", this.profile.leftHanded ? "1" : "0");
    this.syncSeg("#fb-gender-seg", "gender", this.profile.gender);
    this.syncSeg("#fb-mask-seg", "wm", this.profile.whiteMask ? "1" : "0");
    this.syncSeg("#fb-grip-seg", "fg", this.profile.frenchGrip ? "1" : "0");
    this.syncSeg("#fb-firm-seg", "firm", this.profile.firmness);

    this.heightSliderEl.value = this.profile.heightM.toFixed(2);
    this.heightValEl.textContent = `${this.profile.heightM.toFixed(2)} m`;

    const isEpee = this.profile.weapon === "epee";
    this.gripRowEl.style.opacity = isEpee ? "1" : "0.4";
    this.gripRowEl.style.pointerEvents = isEpee ? "auto" : "none";

    const isSabre = this.profile.weapon === "sabre";
    this.maskRowEl.style.opacity = isSabre ? "0.45" : "1";
    this.maskRowEl.style.pointerEvents = isSabre ? "none" : "auto";
    this.maskNoteEl.textContent = isSabre ? "(Sabre uses metallic)" : "";

    const shoeSpec = SHOE_COLORWAYS.find((c) => c.id === this.profile.shoeColorway);
    this.shoeLabelEl.textContent = shoeSpec?.label ?? "Classic White";
    this.shoeWrapEl.querySelectorAll<HTMLButtonElement>("button").forEach((b) => {
      const on = b.dataset.shoe === this.profile.shoeColorway;
      b.classList.toggle("active", on);
      b.style.borderColor = on ? "#d9b46a" : "rgba(255,255,255,0.22)";
    });

    this.renderArchetypes();
  }

  private renderArchetypes(): void {
    const items = ARCHETYPE_PRESETS.filter(
      (a) => a.weapon === "all" || a.weapon === this.profile.weapon,
    );
    this.archListEl.innerHTML = items
      .map((a) => {
        const active = a.id === this.profile.archetypeId ? "active" : "";
        const bars = a.stats
          .map((v, idx) => {
            const pct = Math.round(((v + 1) / 2) * 100);
            const cls = v > 0.12 ? "pos" : v < -0.12 ? "neg" : "mid";
            return `
              <div class="arch-stat">
                <span>${STAT_LABELS[idx]}</span>
                <div class="arch-bar"><div class="arch-bar-fill ${cls}" style="width:${pct}%"></div></div>
              </div>`;
          })
          .join("");
        return `
          <button type="button" class="lobby-choice-card ${active}" data-arch="${a.id}">
            <div class="choice-top"><strong>${a.name}</strong></div>
            <div class="choice-sub">${a.subtitle}</div>
            <div class="arch-stat-grid">${bars}</div>
          </button>`;
      })
      .join("");

    this.archListEl.querySelectorAll<HTMLButtonElement>(".lobby-choice-card").forEach((btn) => {
      btn.addEventListener("click", () => {
        const id = btn.dataset.arch ?? "balanced";
        const preset = ARCHETYPE_PRESETS.find((a) => a.id === id) ?? ARCHETYPE_PRESETS[0];
        this.profile.archetypeId = preset.id;
        this.profile.stats = [...preset.stats];
        this.commitChange();
      });
    });
  }

  public setProfile(profile: PlayerProfile): void {
    this.profile = { ...profile, stats: [...profile.stats] };
    this.syncDomFromProfile();
  }

  public getProfile(): PlayerProfile {
    return { ...this.profile, stats: [...this.profile.stats] };
  }

  public show(): void {
    this.visible = true;
    this.root.classList.remove("hidden");
  }

  public hide(): void {
    this.visible = false;
    this.confirmModalEl.classList.add("hidden");
    this.root.classList.add("hidden");
  }

  public isVisible(): boolean {
    return this.visible;
  }
}
