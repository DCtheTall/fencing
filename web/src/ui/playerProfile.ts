/**
 * Persistent DOM `localStorage` player fencer profile shared across
 * Build Your Fencer, Drills, and Practice Bout modes.
 */
import type { ShoeColorwayId } from "../renderer/shoeColorways";
import { SHOE_COLORWAYS } from "../renderer/shoeColorways";
import type { FencerGender } from "../renderer/wireframePipeline";
import type { BladeFirmnessId, WeaponMode } from "./formSandbox";

export const PLAYER_PROFILE_STORAGE_KEY = "fencing_player_profile_v1";

export interface PlayerProfile {
  weapon: WeaponMode;
  heightM: number;
  gender: FencerGender;
  leftHanded: boolean;
  archetypeId: string;
  stats: [number, number, number, number, number, number];
  frenchGrip: boolean;
  firmness: BladeFirmnessId;
  shoeColorway: ShoeColorwayId;
  whiteMask: boolean;
}

export const DEFAULT_PLAYER_PROFILE: Readonly<PlayerProfile> = {
  weapon: "epee",
  heightM: 1.80,
  gender: "female",
  leftHanded: false,
  archetypeId: "balanced",
  stats: [0, 0, 0, 0, 0, 0],
  frenchGrip: false,
  firmness: "medium",
  shoeColorway: "classic_white",
  whiteMask: false,
};

const VALID_WEAPONS = new Set<string>(["epee", "foil", "sabre"]);
const VALID_FIRMNESS = new Set<string>(["flexible", "medium", "firm", "extraFirm"]);
const VALID_SHOES = new Set<string>(SHOE_COLORWAYS.map((c) => c.id));

export function cloneDefaultPlayerProfile(): PlayerProfile {
  return {
    ...DEFAULT_PLAYER_PROFILE,
    stats: [...DEFAULT_PLAYER_PROFILE.stats] as [number, number, number, number, number, number],
  };
}

export function loadPlayerProfile(): PlayerProfile {
  const def = cloneDefaultPlayerProfile();
  try {
    const raw = window.localStorage.getItem(PLAYER_PROFILE_STORAGE_KEY);
    if (!raw) return def;
    const parsed = JSON.parse(raw) as Partial<PlayerProfile>;
    const weapon: WeaponMode =
      typeof parsed.weapon === "string" && VALID_WEAPONS.has(parsed.weapon)
        ? (parsed.weapon as WeaponMode)
        : def.weapon;
    const rawH = Number(parsed.heightM);
    const heightM = Number.isFinite(rawH) ? Math.max(1.60, Math.min(2.05, rawH)) : def.heightM;
    const gender: FencerGender = parsed.gender === "male" ? "male" : "female";
    const leftHanded = Boolean(parsed.leftHanded);
    const archetypeId =
      typeof parsed.archetypeId === "string" && parsed.archetypeId.trim().length > 0
        ? parsed.archetypeId
        : def.archetypeId;
    const rawStats = Array.isArray(parsed.stats) && parsed.stats.length === 6 ? parsed.stats : def.stats;
    const stats: [number, number, number, number, number, number] = [
      Number.isFinite(Number(rawStats[0])) ? Number(rawStats[0]) : 0,
      Number.isFinite(Number(rawStats[1])) ? Number(rawStats[1]) : 0,
      Number.isFinite(Number(rawStats[2])) ? Number(rawStats[2]) : 0,
      Number.isFinite(Number(rawStats[3])) ? Number(rawStats[3]) : 0,
      Number.isFinite(Number(rawStats[4])) ? Number(rawStats[4]) : 0,
      Number.isFinite(Number(rawStats[5])) ? Number(rawStats[5]) : 0,
    ];
    const frenchGrip = weapon === "epee" && Boolean(parsed.frenchGrip);
    const firmness: BladeFirmnessId =
      typeof parsed.firmness === "string" && VALID_FIRMNESS.has(parsed.firmness)
        ? (parsed.firmness as BladeFirmnessId)
        : def.firmness;
    const shoeColorway: ShoeColorwayId =
      typeof parsed.shoeColorway === "string" && VALID_SHOES.has(parsed.shoeColorway)
        ? (parsed.shoeColorway as ShoeColorwayId)
        : def.shoeColorway;
    const whiteMask = Boolean(parsed.whiteMask);
    return {
      weapon,
      heightM,
      gender,
      leftHanded,
      archetypeId,
      stats,
      frenchGrip,
      firmness,
      shoeColorway,
      whiteMask,
    };
  } catch {
    return def;
  }
}

export function savePlayerProfile(profile: PlayerProfile): void {
  try {
    window.localStorage.setItem(PLAYER_PROFILE_STORAGE_KEY, JSON.stringify(profile));
  } catch {
    // Ignore quota / privacy mode storage errors
  }
}

export function resetPlayerProfile(): PlayerProfile {
  try {
    window.localStorage.removeItem(PLAYER_PROFILE_STORAGE_KEY);
  } catch {
    // Ignore storage errors
  }
  return cloneDefaultPlayerProfile();
}

export function formatProfileSummary(p: PlayerProfile, archetypeName?: string): string {
  const wLabel = p.weapon === "epee" ? "Épée" : p.weapon === "foil" ? "Foil" : "Sabre";
  const hand = p.leftHanded ? "L" : "R";
  const mask = p.whiteMask && p.weapon !== "sabre" ? "White Mask" : "Black Mask";
  const arch = archetypeName ?? p.archetypeId;
  return `${wLabel} · ${p.heightM.toFixed(2)}m ${hand} · ${arch} · ${mask}`;
}
