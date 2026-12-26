#!/usr/bin/env python3
"""Export v14.0 trained neural bots to ONNX for client-side browser inference (GitHub Pages).

Exports ONLY the 9 frozen v14.0 inference networks + compact metadata + 27-bot roster manifest
into `web/public/bots/v14/` so the static web demo can lazily load each weapon's weights
on demand with zero RL training code and zero Python backend required.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import onnx
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "python") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "python"))

from bots.epee_v14_2 import ALL_EPEE_V142_BOTS
from bots.foil_v14_2 import ALL_FOIL_V142_BOTS
from bots.sabre_v14_2 import ALL_SABRE_V142_BOTS

OUT_DIR = REPO_ROOT / "web" / "public" / "bots" / "v14"
CKPT_ROOT = REPO_ROOT / "checkpoints"

FIRMNESS_TO_WEB = {
    "FLEXIBLE": "flexible",
    "MEDIUM": "medium",
    "FIRM": "firm",
    "EXTRA_FIRM": "extraFirm",
}

BOT_METADATA: dict[str, dict[str, str]] = {
    # Epee
    "KanoBot": {"display": "Koki Kano", "tag": "French Grip · Hand Sniper · v14.2"},
    "BorelBot": {"display": "Yannick Borel", "tag": "1.96 m · Prise de Fer · v14.2"},
    "LimardoBot": {"display": "Rubén Limardo", "tag": "Lefty · Low Line & Tempo · v14.2"},
    "CannoneBot": {"display": "Romain Cannone", "tag": "Flexible · Broken-Time · v14.2"},
    "KongBot": {"display": "Vivian Kong", "tag": "Lefty · Counter-Absorb · v14.2"},
    "ParkBot": {"display": "Sangyoung Park", "tag": "Balestra Reprise · v14.2"},
    "MalloBot": {"display": "Auriane Mallo", "tag": "Centerline March · v14.2"},
    "SiklosiBot": {"display": "Gergely Siklósi", "tag": "1.94 m · Fortress Counter · v14.2"},
    "NadiBot": {"display": "Nedo Nadi", "tag": "Classical Master · v14.2"},
    # Foil
    "FoconiBot": {"display": "Alessio Foconi", "tag": "Italian March & Parry · v14.2"},
    "CheungBot": {"display": "Cheung Ka Long", "tag": "Lefty · 1.93 m · Floating Point · v14.2"},
    "KieferBot": {"display": "Lee Kiefer", "tag": "Lefty · Pocket In-Fighter · v14.2"},
    "ChoupenitchBot": {"display": "Alexander Choupenitch", "tag": "1.94 m · Absence Trap · v14.2"},
    "BianchiBot": {"display": "Guillaume Bianchi", "tag": "Duck Void & Infight · v14.2"},
    "MassialasBot": {"display": "Alexander Massialas", "tag": "Lefty · Counter-Time · v14.2"},
    "ErrigoBot": {"display": "Arianna Errigo", "tag": "Heavy Beat March · v14.2"},
    "ShikineBot": {"display": "Takahiro Shikine", "tag": "Slow Crawl & Flick · v14.2"},
    # Sabre
    "OhBot": {"display": "Oh Sang-uk", "tag": "1.92 m · Dual-Gear Box · v14.2"},
    "SzilagyiBot": {"display": "Áron Szilágyi", "tag": "Razor Pull-Short · v14.2"},
    "BazadzeBot": {"display": "Sandro Bazadze", "tag": "Stand-Ground Box Wall · v14.2"},
    "DershwitzBot": {"display": "Eli Dershwitz", "tag": "High-Prep Whip-Over · v14.2"},
    "HeathcockBot": {"display": "Colin Heathcock", "tag": "Stutter Box & Balestra · v14.2"},
    "SameleBot": {"display": "Luigi Samele", "tag": "Lefty · 1.93 m · Counter-Time · v14.2"},
    "ApithyBot": {"display": "Manon Apithy-Brunet", "tag": "Micro-Pull & Clean Riposte · v14.2"},
    "KharlanBot": {"display": "Olga Kharlan", "tag": "Prep Crash & Skyhook · v14.2"},
}


def export_onnx(
    ts_path: Path,
    out_path: Path,
    dummy_inputs: tuple[torch.Tensor, ...],
    input_names: list[str],
    output_names: list[str],
) -> None:
    model = torch.jit.load(str(ts_path), map_location="cpu").eval()
    with torch.no_grad():
        torch.onnx.export(
            model,
            dummy_inputs,
            str(out_path),
            opset_version=17,
            dynamo=False,
            do_constant_folding=True,
            input_names=input_names,
            output_names=output_names,
        )
    onnx.checker.check_model(str(out_path))
    size_mb = out_path.stat().st_size / (1024 * 1024)
    print(f"  [OK] {out_path.name} ({size_mb:.2f} MB)")


def export_tier1() -> None:
    print("Exporting Tier-1 shared micro-skill GRUs...")
    base = CKPT_ROOT / "skills_v14_2b_adversarial"
    specs = [
        ("skills_a.onnx", base / "skills_v11_2_footwork_evasion" / "skills_v11_2_footwork_evasion_policy.ts.pt", 15, 192),
        ("skills_b.onnx", base / "skills_v11_2_blade_defense" / "skills_v11_2_blade_defense_policy.ts.pt", 19, 256),
        ("skills_c.onnx", base / "skills_v11_2_offense_execution" / "skills_v11_2_offense_execution_policy.ts.pt", 24, 256),
    ]
    for out_name, ts_path, num_skills, hidden_dim in specs:
        # in_dim = 71 (obs) + 9 (kinematics) + 3 (weapon_oh) + num_skills + 6 (goal)
        in_dim = 71 + 9 + 3 + num_skills + 6
        x = torch.zeros(1, in_dim, dtype=torch.float32)
        h = torch.zeros(1, 1, hidden_dim, dtype=torch.float32)
        sab = torch.tensor([False], dtype=torch.bool)
        export_onnx(
            ts_path,
            OUT_DIR / out_name,
            (x, h, sab),
            input_names=["x", "h_in", "is_sabre"],
            output_names=["act", "h_out"],
        )


def export_weapon_tiers(weapon: str) -> None:
    print(f"Exporting Tier-2 & Tier-3 Transformers for {weapon}...")
    t2_dir = CKPT_ROOT / (f"tactics_v14_2_league_{weapon}" if weapon == "sabre" else f"tactics_v14_2b_league_{weapon}")
    t2_ts = t2_dir / f"tactics_v6_{weapon}_policy.ts.pt"
    t2_meta = json.loads((t2_dir / f"tactics_v6_{weapon}_meta.json").read_text())

    in_dim = int(t2_meta["in_dim"])
    n_layers = int(t2_meta.get("n_layers", 2))
    seq_len = int(t2_meta.get("seq_len", 64))
    hidden_dim = int(t2_meta.get("hidden_dim", 192))

    export_onnx(
        t2_ts,
        OUT_DIR / f"tactics_{weapon}.onnx",
        (
            torch.zeros(1, in_dim, dtype=torch.float32),
            torch.zeros(2 * n_layers, 1, seq_len, hidden_dim, dtype=torch.float32),
            torch.zeros(1, seq_len, dtype=torch.float32),
        ),
        input_names=["x", "kv_cache", "kv_mask"],
        output_names=["logits", "kv_cache_out", "kv_mask_out"],
    )

    compact_t2_meta = {
        "weapon": weapon,
        "in_dim": in_dim,
        "num_skills": int(t2_meta["num_skills"]),
        "num_options": int(t2_meta["num_options"]),
        "hidden_dim": hidden_dim,
        "n_layers": n_layers,
        "seq_len": seq_len,
        "decision_every": int(t2_meta.get("decision_every", 3)),
        "num_a": int(t2_meta.get("num_a", 15)),
        "num_b": int(t2_meta.get("num_b", 19)),
        "num_c": int(t2_meta.get("num_c", 24)),
        "micro_obs_dim": int(t2_meta.get("micro_obs_dim", 71)),
        "skills": [
            {
                "name": s["name"],
                "options": [
                    {
                        "kind": o["kind"],
                        "local_id": int(o["local_id"]),
                        "goal": [round(float(v), 4) for v in o.get("goal", [])],
                        "label": o.get("label", ""),
                    }
                    for o in s["options"]
                ],
            }
            for s in t2_meta["skills"]
        ],
    }
    (OUT_DIR / f"tactics_{weapon}_meta.json").write_text(
        json.dumps(compact_t2_meta, separators=(",", ":"))
    )

    t3_dir = CKPT_ROOT / (f"meta_v14_2_league_{weapon}" if weapon == "sabre" else f"meta_v14_2b_league_{weapon}")
    t3_ts = t3_dir / f"meta_v7_1_{weapon}_policy.ts.pt"
    t3_meta = json.loads((t3_dir / f"meta_v7_1_{weapon}_meta.json").read_text())

    m_in_dim = int(t3_meta["in_dim"])
    m_cache_layers = int(t3_meta.get("cache_layers", t3_meta.get("n_layers", 2)))
    m_seq_len = int(t3_meta.get("seq_len", 64))
    m_d_model = int(t3_meta.get("d_model", 128))

    export_onnx(
        t3_ts,
        OUT_DIR / f"meta_{weapon}.onnx",
        (
            torch.zeros(1, m_in_dim, dtype=torch.float32),
            torch.zeros(m_cache_layers, 1, m_seq_len, m_d_model, dtype=torch.float32),
            torch.zeros(m_cache_layers, 1, m_seq_len, m_d_model, dtype=torch.float32),
            torch.zeros(1, m_seq_len, dtype=torch.float32),
        ),
        input_names=["x", "k_cache", "v_cache", "kv_mask"],
        output_names=["logits", "gate", "k_cache_out", "v_cache_out", "kv_mask_out"],
    )

    bias_arr = np.asarray(t3_meta["mode_logit_bias"], dtype=np.float32)
    compact_t3_meta = {
        "weapon": weapon,
        "in_dim": m_in_dim,
        "num_modes": int(t3_meta.get("num_modes", 6)),
        "v9_mode": bool(t3_meta.get("v9_mode", True)),
        "cache_layers": m_cache_layers,
        "seq_len": m_seq_len,
        "d_model": m_d_model,
        "seg_decs": int(t3_meta.get("seg_decs", 5)),
        "mode_temps": [round(float(x), 4) for x in t3_meta.get("mode_temps", [1.0] * 6)],
        "gate_levels": [round(float(x), 4) for x in t3_meta.get("gate_levels", [0.35, 0.70, 1.0])],
        "mode_logit_bias": np.round(bias_arr, 4).tolist(),
    }
    (OUT_DIR / f"meta_{weapon}_meta.json").write_text(
        json.dumps(compact_t3_meta, separators=(",", ":"))
    )


def export_roster() -> None:
    print("Exporting 27-bot v14.0 roster manifest...")
    roster: list[dict[str, Any]] = []
    weapon_groups = [
        ("epee", ALL_EPEE_V142_BOTS),
        ("foil", ALL_FOIL_V142_BOTS),
        ("sabre", ALL_SABRE_V142_BOTS),
    ]
    for weapon, bot_classes in weapon_groups:
        for idx, cls in enumerate(bot_classes):
            bot = cls()
            lo = bot.loadout
            info = BOT_METADATA.get(cls.name, {"display": cls.name, "tag": "Olympic v14.0"})
            roster.append(
                {
                    "id": f"v14_2:{weapon}:{cls.name}",
                    "name": cls.name,
                    "label": info["display"],
                    "tag": info["tag"],
                    "weapon": weapon,
                    "gen": "v14.2",
                    "primarySkillId": idx * 2,
                    "defensiveSkillId": idx * 2 + 1,
                    "perceptionDelayTicks": int(bot.perception_delay_ticks),
                    "loadout": {
                        "weapon": weapon,
                        "heightM": round(float(lo.height_m), 3),
                        "leftHanded": bool(lo.left_handed),
                        "frenchGrip": bool(lo.french_grip),
                        "firmness": FIRMNESS_TO_WEB[lo.firmness.name],
                        "restArcCm": round(float(lo.rest_arc_cm), 3),
                        "stats": [round(float(x), 4) for x in lo.stats.to_list()],
                        "gender": lo.gender,
                        "shoeColor": list(lo.shoe_color) if lo.shoe_color is not None else None,
                    },
                }
            )
    (OUT_DIR / "roster.json").write_text(json.dumps({"version": "v14.2", "bots": roster}, indent=2))
    print(f"  [OK] roster.json ({len(roster)} bots)")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    export_tier1()
    for weapon in ("epee", "foil", "sabre"):
        export_weapon_tiers(weapon)
    export_roster()
    total_mb = sum(p.stat().st_size for p in OUT_DIR.glob("*")) / (1024 * 1024)
    print(f"\nAll v14.0 ONNX assets exported to {OUT_DIR} ({total_mb:.2f} MB total).")


if __name__ == "__main__":
    main()
