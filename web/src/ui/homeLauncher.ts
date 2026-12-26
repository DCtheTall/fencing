/**
 * Index / Home Launcher UI: top-level entry menu over the live 3D Grand Palais piste
 * letting the player pick between Build Your Fencer, Drills, Practice Bout, and Theatre.
 */
import { ARCHETYPE_PRESETS } from "./boutLobby";
import { formatProfileSummary, type PlayerProfile } from "./playerProfile";

export type HomeDestination = "builder" | "drills" | "bout" | "theatre" | "sandbox";

export interface HomeLauncherCallbacks {
  onSelect: (dest: HomeDestination) => void;
}

export class HomeLauncherUI {
  private readonly root: HTMLElement;
  private readonly profilePillEl: HTMLElement;
  private visible = false;

  constructor(container: HTMLElement, cb: HomeLauncherCallbacks) {
    this.root = document.createElement("div");
    this.root.id = "home-launcher-overlay";
    this.root.className = "home-launcher-overlay hidden";
    this.root.innerHTML = `
      <div class="home-launcher-card">
        <div class="home-launcher-head">
          <div class="home-brand">
            <div class="home-kicker">GRAND PALAIS · 480 HZ FENCING ENGINE</div>
            <h1>EN GARDE</h1>
            <p class="home-sub">Choose your mode — your fencer profile is saved locally and carries into Drills &amp; Practice Bouts.</p>
          </div>
          <div class="home-profile-chip" id="home-profile-pill"></div>
        </div>

        <div class="home-mode-grid">
          <button type="button" class="home-mode-card" data-dest="builder">
            <span class="home-mode-tag">PROFILE · SAVED</span>
            <strong>Build Your Fencer</strong>
            <span class="home-mode-desc">Customize height, weapon, handedness, archetype stats, shoes, and black or white mask.</span>
          </button>
          <button type="button" class="home-mode-card" data-dest="drills">
            <span class="home-mode-tag">TRAINING · NADIBOT COACH</span>
            <strong>Drills</strong>
            <span class="home-mode-desc">Footwork, defensive bladework, and offensive curriculum against Coach NadiBot.</span>
          </button>
          <button type="button" class="home-mode-card" data-dest="bout">
            <span class="home-mode-tag">5T · 15T · PRACTICE</span>
            <strong>Practice Bout</strong>
            <span class="home-mode-desc">Fence 5-touch, 15-touch, or free practice against starter &amp; v14.2 Olympic bots.</span>
          </button>
          <button type="button" class="home-mode-card" data-dest="theatre">
            <span class="home-mode-tag">REPLAYS · VIDEO EXPORT</span>
            <strong>Theatre</strong>
            <span class="home-mode-desc">Watch, scrub, and render recorded AI tournament bouts on the Grand Palais piste.</span>
          </button>
        </div>

        <div class="home-launcher-foot">
          <span class="home-foot-note">Gamepad + Keyboard &amp; Mouse supported</span>
          <button type="button" class="home-sandbox-link" data-dest="sandbox">Dev Sandbox</button>
        </div>
      </div>
    `;
    container.appendChild(this.root);

    this.profilePillEl = this.root.querySelector("#home-profile-pill") as HTMLElement;
    this.root.querySelectorAll<HTMLButtonElement>("[data-dest]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const dest = btn.dataset.dest as HomeDestination | undefined;
        if (dest) cb.onSelect(dest);
      });
    });
  }

  public syncProfile(profile: PlayerProfile): void {
    const preset = ARCHETYPE_PRESETS.find((a) => a.id === profile.archetypeId);
    this.profilePillEl.textContent = formatProfileSummary(profile, preset?.name);
  }

  public show(): void {
    this.visible = true;
    this.root.classList.remove("hidden");
  }

  public hide(): void {
    this.visible = false;
    this.root.classList.add("hidden");
  }

  public isVisible(): boolean {
    return this.visible;
  }
}
