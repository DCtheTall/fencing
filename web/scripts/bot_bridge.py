#!/usr/bin/env python3
"""Persistent line-delimited JSON inference worker for playing live against Python RL bots in the web UI.

Spawned lazily by Vite dev server middleware (`/api/bot/*`) so the browser can play 60 Hz bouts
against current `v7` League bots and choice prior-generation (`v6.1`, `v5.2`, `v4.5`) bots.
"""

from __future__ import annotations

import importlib
import json
import sys
import traceback
from typing import Any

import numpy as np


# Curated neural bot roster per weapon: all 4 current v7 bots + choice prior-gen benchmarks.
BOT_SPECS: list[dict[str, Any]] = [
    # --- ÉPÉE ---
    {"id": "v7:epee:HandSniperBot", "weapon": "epee", "gen": "v7", "module": "bots.epee_v7", "cls": "HandSniperBot", "label": "Hand Sniper", "tag": "Kano · French Grip · 1.73m"},
    {"id": "v7:epee:PriseDeFerBot", "weapon": "epee", "gen": "v7", "module": "bots.epee_v7", "cls": "PriseDeFerBot", "label": "Prise de Fer", "tag": "Power Bind · 1.96m"},
    {"id": "v7:epee:FootTouchBot", "weapon": "epee", "gen": "v7", "module": "bots.epee_v7", "cls": "FootTouchBot", "label": "Foot Touch", "tag": "Agile Tempo · 1.79m"},
    {"id": "v7:epee:FlecheFlickerBot", "weapon": "epee", "gen": "v7", "module": "bots.epee_v7", "cls": "FlecheFlickerBot", "label": "Flèche Flicker", "tag": "Whip & Flèche · 1.80m"},
    {"id": "v6.1:epee:HandSniperBot", "weapon": "epee", "gen": "v6.1", "module": "bots.epee_v6_1", "cls": "HandSniperBot", "label": "Hand Sniper (v6.1)", "tag": "Prior Gen · Transformer"},
    {"id": "v5.2:epee:PriseDeFerBot", "weapon": "epee", "gen": "v5.2", "module": "bots.epee_v5_2", "cls": "PriseDeFerBot", "label": "Prise de Fer (v5.2)", "tag": "Prior Gen · GRU League"},
    {"id": "v4.5:epee:FootTouchBot", "weapon": "epee", "gen": "v4.5", "module": "bots.epee_v4_5", "cls": "FootTouchBot", "label": "Foot Touch (v4.5)", "tag": "Classic · Skill Hybrid"},
    # --- FOIL ---
    {"id": "v7:foil:PointControlBot", "weapon": "foil", "gen": "v7", "module": "bots.foil_v7", "cls": "PointControlBot", "label": "Point Control", "tag": "Precision · 1.74m"},
    {"id": "v7:foil:DynamicFlickerBot", "weapon": "foil", "gen": "v7", "module": "bots.foil_v7", "cls": "DynamicFlickerBot", "label": "Dynamic Flicker", "tag": "Tall Flick · 1.93m"},
    {"id": "v7:foil:InFighterBot", "weapon": "foil", "gen": "v7", "module": "bots.foil_v7", "cls": "InFighterBot", "label": "In-Fighter", "tag": "Compact Infight · 1.66m"},
    {"id": "v7:foil:AbsenceBaiterBot", "weapon": "foil", "gen": "v7", "module": "bots.foil_v7", "cls": "AbsenceBaiterBot", "label": "Absence Baiter", "tag": "Long Distance · 1.94m"},
    {"id": "v6.1:foil:PointControlBot", "weapon": "foil", "gen": "v6.1", "module": "bots.foil_v6_1", "cls": "PointControlBot", "label": "Point Control (v6.1)", "tag": "Prior Gen · Transformer"},
    {"id": "v5.2:foil:InFighterBot", "weapon": "foil", "gen": "v5.2", "module": "bots.foil_v5_2", "cls": "InFighterBot", "label": "In-Fighter (v5.2)", "tag": "Prior Gen · GRU League"},
    {"id": "v4.5:foil:DynamicFlickerBot", "weapon": "foil", "gen": "v4.5", "module": "bots.foil_v4_5", "cls": "DynamicFlickerBot", "label": "Dynamic Flicker (v4.5)", "tag": "Classic · Skill Hybrid"},
    # --- SABRE ---
    {"id": "v7:sabre:OffTheLineBot", "weapon": "sabre", "gen": "v7", "module": "bots.sabre_v7", "cls": "OffTheLineBot", "label": "Off The Line", "tag": "Explosive Box · 1.92m"},
    {"id": "v7:sabre:PullShortBot", "weapon": "sabre", "gen": "v7", "module": "bots.sabre_v7", "cls": "PullShortBot", "label": "Pull Short", "tag": "Distance Trap · 1.80m"},
    {"id": "v7:sabre:BoxParryBot", "weapon": "sabre", "gen": "v7", "module": "bots.sabre_v7", "cls": "BoxParryBot", "label": "Box Parry", "tag": "Parry-Riposte · 1.86m"},
    {"id": "v7:sabre:SkyHookBot", "weapon": "sabre", "gen": "v7", "module": "bots.sabre_v7", "cls": "SkyHookBot", "label": "Sky Hook", "tag": "Whip Cut · 1.83m"},
    {"id": "v6.1:sabre:OffTheLineBot", "weapon": "sabre", "gen": "v6.1", "module": "bots.sabre_v6_1", "cls": "OffTheLineBot", "label": "Off The Line (v6.1)", "tag": "Prior Gen · Transformer"},
    {"id": "v5.2:sabre:PullShortBot", "weapon": "sabre", "gen": "v5.2", "module": "bots.sabre_v5_2", "cls": "PullShortBot", "label": "Pull Short (v5.2)", "tag": "Prior Gen · GRU League"},
    {"id": "v4.5:sabre:SkyHookBot", "weapon": "sabre", "gen": "v4.5", "module": "bots.sabre_v4_5", "cls": "SkyHookBot", "label": "Sky Hook (v4.5)", "tag": "Classic · Skill Hybrid"},
]

SPEC_BY_ID: dict[str, dict[str, Any]] = {s["id"]: s for s in BOT_SPECS}


def serialize_loadout(loadout: Any) -> dict[str, Any]:
    return {
        "weapon": loadout.weapon.value,
        "heightM": round(float(loadout.height_m), 3),
        "leftHanded": bool(loadout.left_handed),
        "frenchGrip": bool(loadout.effective_french_grip()),
        "firmness": loadout.firmness.value,
        "restArcCm": float(loadout.rest_arc_cm),
        "stats": [round(float(x), 4) for x in loadout.stats.to_list()],
        "shoeColor": list(loadout.shoe_color) if loadout.shoe_color is not None else None,
        "gender": getattr(loadout, "gender", None),
    }


def main() -> None:
    active_bot: Any = None
    active_id: str | None = None
    loaded_bots: dict[str, Any] = {}

    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        req_id = None
        try:
            req = json.loads(line)
            req_id = req.get("reqId")
            cmd = req.get("cmd")

            if cmd == "catalog":
                bots_out = [
                    {
                        "id": s["id"],
                        "weapon": s["weapon"],
                        "gen": s["gen"],
                        "label": s["label"],
                        "tag": s["tag"],
                    }
                    for s in BOT_SPECS
                ]
                resp = {"reqId": req_id, "ok": True, "bots": bots_out}

            elif cmd == "select":
                bot_id = str(req.get("botId", ""))
                seed = int(req.get("seed", 42))
                options = req.get("options") if isinstance(req.get("options"), dict) else None
                if bot_id.startswith("coach:"):
                    coach_mod = importlib.import_module("drills.coach_bot")
                    active_bot = coach_mod.create_coach_bot(bot_id, options=options)
                else:
                    spec = SPEC_BY_ID.get(bot_id)
                    if spec is None:
                        raise ValueError(f"Unknown botId: {bot_id}")
                    if bot_id not in loaded_bots:
                        mod = importlib.import_module(spec["module"])
                        cls = getattr(mod, spec["cls"])
                        loaded_bots[bot_id] = cls()
                    active_bot = loaded_bots[bot_id]
                active_id = bot_id
                active_bot.reset(seed=seed, side=1)
                resp = {
                    "reqId": req_id,
                    "ok": True,
                    "botId": bot_id,
                    "loadout": serialize_loadout(active_bot.loadout),
                }

            elif cmd == "reset":
                seed = int(req.get("seed", 42))
                if active_bot is not None:
                    active_bot.reset(seed=seed, side=1)
                resp = {"reqId": req_id, "ok": True, "botId": active_id}

            elif cmd == "act":
                if active_bot is None:
                    raise RuntimeError("No active bot selected")
                obs = np.asarray(req["obs"], dtype=np.float32)
                act = active_bot.act_raw(obs)
                resp = {
                    "reqId": req_id,
                    "ok": True,
                    "action": {
                        "footwork": int(round(float(act[0]))),
                        "arm": int(round(float(act[1]))),
                        "line": int(round(float(act[2]))),
                        "wristPitch": float(act[3]),
                        "wristYaw": float(act[4]),
                        "stance": int(round(float(act[5]))) if len(act) > 5 else 0,
                    },
                }

            else:
                raise ValueError(f"Unknown cmd: {cmd}")

        except Exception as exc:
            sys.stderr.write(traceback.format_exc())
            sys.stderr.flush()
            resp = {"reqId": req_id, "ok": False, "error": str(exc)}

        sys.stdout.write(json.dumps(resp) + "\n")
        sys.stdout.flush()


if __name__ == "__main__":
    main()
