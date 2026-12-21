/**
 * 8 authentic 2-material fencing shoe colorways for v2 fencer models.
 * Mapped onto each model's lossless `*_v2_custom_map.png`:
 *   - Blue = 1.0 marks shoe texels
 *   - Cyan (0, 1, 1)    -> Primary material (upper / vamp)
 *   - Magenta (1, 0, 1) -> Secondary detail (sole, heel, collar, laces, side stripes/decal)
 * Metallic flags boost the specular map strictly on that material zone.
 */

export type ShoeColorwayId =
  | "classic_white"
  | "white_uni_blue"
  | "white_uni_red"
  | "white_metallic_gold"
  | "metallic_grey_matte_black"
  | "matte_grey_white"
  | "electric_blue_black"
  | "deep_blue_neon_green";

export interface ShoeColorwaySpec {
  id: ShoeColorwayId;
  label: string;
  /** Linear-ish sRGB-calibrated RGB in [0, 1] for shoe upper/vamp */
  primary: [number, number, number];
  /** Boost specular map on primary material so it reads as metallic */
  primaryMetallic: boolean;
  /** Linear-ish sRGB-calibrated RGB in [0, 1] for sole, heel, collar, laces & side decal */
  secondary: [number, number, number];
  /** Boost specular map on secondary detail so it reads as metallic */
  secondaryMetallic: boolean;
  /** UI swatch hexes */
  primaryHex: string;
  secondaryHex: string;
}

export const SHOE_COLORWAYS: readonly ShoeColorwaySpec[] = [
  {
    id: "classic_white",
    label: "Classic White",
    primary: [0.93, 0.93, 0.92],
    primaryMetallic: false,
    secondary: [0.89, 0.89, 0.88],
    secondaryMetallic: false,
    primaryHex: "#ededeb",
    secondaryHex: "#dcdcd9",
  },
  {
    id: "white_uni_blue",
    label: "White / University Blue",
    primary: [0.93, 0.93, 0.93],
    primaryMetallic: false,
    secondary: [0.22, 0.52, 0.84],
    secondaryMetallic: false,
    primaryHex: "#eeeeee",
    secondaryHex: "#3885d6",
  },
  {
    id: "white_uni_red",
    label: "White / University Red",
    primary: [0.93, 0.93, 0.93],
    primaryMetallic: false,
    secondary: [0.78, 0.08, 0.16],
    secondaryMetallic: false,
    primaryHex: "#eeeeee",
    secondaryHex: "#c71429",
  },
  {
    id: "white_metallic_gold",
    label: "White / Metallic Gold",
    primary: [0.94, 0.93, 0.91],
    primaryMetallic: false,
    secondary: [0.85, 0.68, 0.24],
    secondaryMetallic: true,
    primaryHex: "#f0ede8",
    secondaryHex: "#d9ad3d",
  },
  {
    id: "metallic_grey_matte_black",
    label: "Metallic Grey / Matte Black",
    primary: [0.64, 0.67, 0.72],
    primaryMetallic: true,
    secondary: [0.10, 0.11, 0.13],
    secondaryMetallic: false,
    primaryHex: "#a3abb8",
    secondaryHex: "#1a1c21",
  },
  {
    id: "matte_grey_white",
    label: "Matte Grey / White",
    primary: [0.46, 0.49, 0.53],
    primaryMetallic: false,
    secondary: [0.94, 0.94, 0.95],
    secondaryMetallic: false,
    primaryHex: "#757d87",
    secondaryHex: "#f0f0f2",
  },
  {
    id: "electric_blue_black",
    label: "Electric Blue / Black",
    primary: [0.08, 0.40, 0.90],
    primaryMetallic: false,
    secondary: [0.10, 0.11, 0.14],
    secondaryMetallic: false,
    primaryHex: "#1466e6",
    secondaryHex: "#1a1c24",
  },
  {
    id: "deep_blue_neon_green",
    label: "Deep Blue / Neon Green",
    primary: [0.08, 0.18, 0.44],
    primaryMetallic: false,
    secondary: [0.62, 0.94, 0.08],
    secondaryMetallic: false,
    primaryHex: "#142e70",
    secondaryHex: "#9ef014",
  },
] as const;

export const SHOE_COLORWAY_BY_ID: Record<ShoeColorwayId, ShoeColorwaySpec> = Object.fromEntries(
  SHOE_COLORWAYS.map((c) => [c.id, c]),
) as Record<ShoeColorwayId, ShoeColorwaySpec>;

/**
 * Per-fencer competition-inspired shoe colorway assignments across all 3 weapons.
 * Nedo Nadi uses Classic White in all 3 weapons.
 */
const FENCER_SHOE_MAP: Record<string, ShoeColorwayId> = {
  // All 3 weapons
  nadi: "classic_white",

  // Épée (8 modern Olympians)
  kano: "white_uni_red",              // Koki Kano (JPN) — white/red competition Ballestra
  borel: "white_uni_blue",            // Yannick Borel (FRA) — France white/blue
  kong: "white_metallic_gold",        // Vivian Kong (HKG) — Paris 2024 gold white/gold
  cannone: "electric_blue_black",     // Romain Cannone (FRA) — electric blue/black
  mallo: "matte_grey_white",          // Auriane Mallo-Breton (FRA) — matte grey/white
  park: "deep_blue_neon_green",       // Park Sang-young (KOR) — navy/volt Ballestra
  siklosi: "metallic_grey_matte_black", // Gergely Siklósi (HUN) — metallic silver/black
  limardo: "white_uni_red",           // Rubén Limardo (VEN) — white/red

  // Foil (8 modern Olympians)
  cheung: "white_metallic_gold",      // Cheung Ka Long (HKG) — 2x Olympic gold Nike white/gold
  kiefer: "white_uni_blue",           // Lee Kiefer (USA) — Team USA white/blue
  massialas: "white_uni_red",         // Alexander Massialas (USA) — Team USA white/red
  errigo: "electric_blue_black",      // Arianna Errigo (ITA) — Azzurri electric blue/black
  foconi: "metallic_grey_matte_black", // Alessio Foconi (ITA) — metallic grey/matte black
  bianchi: "deep_blue_neon_green",    // Guillaume Bianchi (ITA) — deep blue/neon green
  choupenitch: "matte_grey_white",    // Alexander Choupenitch (CZE) — matte grey/white
  shikine: "white_uni_red",           // Takahiro Shikine (JPN) — Japan white/red

  // Sabre (8 modern Olympians)
  oh: "electric_blue_black",          // Oh Sang-uk (KOR) — Paris 2024 gold electric blue/black
  szilagyi: "white_uni_red",          // Áron Szilágyi (HUN) — Hungary white/red
  kharlan: "white_metallic_gold",     // Olga Kharlan (UKR) — white/metallic gold
  apithy: "white_uni_blue",           // Manon Apithy-Brunet (FRA) — France white/blue
  bazadze: "metallic_grey_matte_black", // Sandro Bazadze (GEO) — metallic grey/matte black
  dershwitz: "deep_blue_neon_green",  // Eli Dershwitz (USA) — navy/volt Ballestra
  heathcock: "matte_grey_white",      // Colin Heathcock (USA) — matte grey/white
  samele: "electric_blue_black",      // Luigi Samele (ITA) — Azzurri electric blue/black
};

export function resolveFencerShoeColorway(nameOrId?: string | null): ShoeColorwayId | null {
  if (!nameOrId) return null;
  const s = nameOrId.toLowerCase();
  for (const [key, colorway] of Object.entries(FENCER_SHOE_MAP)) {
    if (s.includes(key)) return colorway;
  }
  return null;
}

/**
 * Every modern Olympian uses the painted white wire-mesh base mask (Épée & Foil; Sabre stays metallic grey),
 * while Nedo Nadi keeps his hallmark classical black wire-mesh mask + classic white shoes.
 */
export function resolveFencerWhiteMask(nameOrId?: string | null): boolean {
  if (!nameOrId) return false;
  const s = nameOrId.toLowerCase();
  if (s.includes("nadi")) return false;
  for (const key of Object.keys(FENCER_SHOE_MAP)) {
    if (key !== "nadi" && s.includes(key)) return true;
  }
  return false;
}

export type MaskFlagId = "none" | "usa" | "fra" | "ita" | "jpn" | "kor" | "hun" | "cze" | "geo" | "ukr" | "ven";

const FENCER_FLAG_MAP: Record<string, MaskFlagId> = {
  // Team USA Olympians (Foil: Kiefer, Massialas; Sabre: Dershwitz, Heathcock)
  kiefer: "usa",
  massialas: "usa",
  dershwitz: "usa",
  heathcock: "usa",
  // Team France Olympians (Épée: Borel, Cannone, Mallo-Breton; Sabre: Apithy-Brunet)
  borel: "fra",
  cannone: "fra",
  mallo: "fra",
  apithy: "fra",
  // Team Italy Olympians (Foil: Bianchi, Errigo, Foconi; Sabre: Samele; Nadi stays classical black)
  bianchi: "ita",
  errigo: "ita",
  foconi: "ita",
  samele: "ita",
  // Team Japan Olympians (Épée: Kano; Foil: Shikine) — red front mesh, white side meshes
  kano: "jpn",
  shikine: "jpn",
  // Team South Korea Olympians (Épée: Park; Sabre: Oh) — Taegeuk red/blue front mesh
  park: "kor",
  oh: "kor",
  // Team Hungary Olympians (Épée: Siklósi; Sabre: Szilágyi) — red/white/green chevron front mesh
  siklosi: "hun",
  szilagyi: "hun",
  // Team Czech Republic Olympian (Foil: Choupenitch) — blue top wedge, white left / red right
  choupenitch: "cze",
  // Team Georgia Olympian (Sabre: Bazadze) — Five-Cross Georgian flag front mesh
  bazadze: "geo",
  // Team Ukraine Olympian (Sabre: Kharlan) — blue over yellow front mesh
  kharlan: "ukr",
  // Team Venezuela Olympian (Épée: Limardo) — yellow / blue 8-star arc / red front mesh
  limardo: "ven",
};

/** Returns true for country masks that paint BOTH the front AND side white wire-mesh shells (e.g. Italy Azzurri). */
export function isFullShellMaskFlag(id: MaskFlagId): boolean {
  return id === "ita";
}

export function resolveFencerMaskFlag(nameOrId?: string | null): MaskFlagId {
  if (!nameOrId) return "none";
  const s = nameOrId.toLowerCase();
  for (const [key, flag] of Object.entries(FENCER_FLAG_MAP)) {
    if (s.includes(key)) return flag;
  }
  return "none";
}

/**
 * Fallback mapper from legacy single-RGB `shoeColor` tuples (e.g. old replay files without fencer names)
 * onto the 8 authentic 2-color shoe colorways.
 */
export function resolveLegacyShoeRgbToColorway(rgb?: [number, number, number] | null): ShoeColorwayId {
  if (!rgb) return "classic_white";
  const [r, g, b] = rgb;
  // Legacy Nedo Nadi gold -> Classic White
  if (Math.abs(r - 0.85) < 0.03 && Math.abs(g - 0.70) < 0.03 && Math.abs(b - 0.20) < 0.03) {
    return "classic_white";
  }
  // White / near-white
  if (r > 0.80 && g > 0.80 && b > 0.80) return "classic_white";
  // Gold / yellow / orange
  if (r > 0.75 && g > 0.42 && b < 0.30) return "white_metallic_gold";
  // Red / crimson / magenta
  if (r > 0.65 && g < 0.32) return "white_uni_red";
  // Green / teal
  if (g > 0.58 && r < 0.35) return "deep_blue_neon_green";
  // Cyan / light blue
  if (b > 0.65 && g > 0.55) return "white_uni_blue";
  // Deep / electric blue
  if (b > 0.60 && r < 0.35) return "electric_blue_black";
  // Purple / dark -> metallic grey / matte black
  if (b > 0.55 && r > 0.35) return "metallic_grey_matte_black";
  return "matte_grey_white";
}
