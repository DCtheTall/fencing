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


# Active Olympic RL bot roster per weapon (27 fencers: v14.1 En-Garde v2 + Aerobic Stamina Flèche-Free Tier 1->3 + 2-Loop Meta-Transformer Épée, Foil & Sabre; 8 Modern Olympians + Nedo Nadi per weapon).
BOT_SPECS: list[dict[str, Any]] = [
    # --- ÉPÉE (v14.1) ---
    {"id": "v14.1:epee:KanoBot", "weapon": "epee", "gen": "v14.1", "module": "bots.epee_v14_1", "cls": "KanoBot", "label": "Koki Kano", "tag": "1.73m R · French Grip · Hand Sniper"},
    {"id": "v14.1:epee:BorelBot", "weapon": "epee", "gen": "v14.1", "module": "bots.epee_v14_1", "cls": "BorelBot", "label": "Yannick Borel", "tag": "1.96m R · Power Prise-de-Fer"},
    {"id": "v14.1:epee:LimardoBot", "weapon": "epee", "gen": "v14.1", "module": "bots.epee_v14_1", "cls": "LimardoBot", "label": "Rubén Limardo", "tag": "1.79m L · Counter-Attack Sniper"},
    {"id": "v14.1:epee:CannoneBot", "weapon": "epee", "gen": "v14.1", "module": "bots.epee_v14_1", "cls": "CannoneBot", "label": "Romain Cannone", "tag": "1.80m R · Foot Picks & Balestra"},
    {"id": "v14.1:epee:KongBot", "weapon": "epee", "gen": "v14.1", "module": "bots.epee_v14_1", "cls": "KongBot", "label": "Vivian Kong", "tag": "1.78m L · Distance & Blade Takes"},
    {"id": "v14.1:epee:ParkBot", "weapon": "epee", "gen": "v14.1", "module": "bots.epee_v14_1", "cls": "ParkBot", "label": "Park Sang-young", "tag": "1.77m R · Tempo Breaks & 4-Binds"},
    {"id": "v14.1:epee:MalloBot", "weapon": "epee", "gen": "v14.1", "module": "bots.epee_v14_1", "cls": "MalloBot", "label": "Auriane Mallo", "tag": "1.83m L · Versatile Picks & Foot"},
    {"id": "v14.1:epee:SiklosiBot", "weapon": "epee", "gen": "v14.1", "module": "bots.epee_v14_1", "cls": "SiklosiBot", "label": "Gergely Siklósi", "tag": "1.94m R · High/Low Feints & Rushes"},
    {"id": "v14.1:epee:NadiBot", "weapon": "epee", "gen": "v14.1", "module": "bots.epee_v14_1", "cls": "NadiBot", "label": "Nedo Nadi", "tag": "1.88m R · Classical Italian Spada"},
    # --- FOIL (v14.1) ---
    {"id": "v14.1:foil:FoconiBot", "weapon": "foil", "gen": "v14.1", "module": "bots.foil_v14_1", "cls": "FoconiBot", "label": "Alessio Foconi", "tag": "1.74m R · Counter-Parry & Flank"},
    {"id": "v14.1:foil:CheungBot", "weapon": "foil", "gen": "v14.1", "module": "bots.foil_v14_1", "cls": "CheungBot", "label": "Cheung Ka Long", "tag": "1.93m L · Long-Reach Flicker"},
    {"id": "v14.1:foil:KieferBot", "weapon": "foil", "gen": "v14.1", "module": "bots.foil_v14_1", "cls": "KieferBot", "label": "Lee Kiefer", "tag": "1.66m L · Flank & Infight Lockout"},
    {"id": "v14.1:foil:ChoupenitchBot", "weapon": "foil", "gen": "v14.1", "module": "bots.foil_v14_1", "cls": "ChoupenitchBot", "label": "Alexander Choupenitch", "tag": "1.94m R · Long-Distance Absence"},
    {"id": "v14.1:foil:BianchiBot", "weapon": "foil", "gen": "v14.1", "module": "bots.foil_v14_1", "cls": "BianchiBot", "label": "Guillaume Bianchi", "tag": "1.78m R · Broken-Time Infighter"},
    {"id": "v14.1:foil:MassialasBot", "weapon": "foil", "gen": "v14.1", "module": "bots.foil_v14_1", "cls": "MassialasBot", "label": "Alexander Massialas", "tag": "1.89m R · Counter-Parry & Riposte"},
    {"id": "v14.1:foil:ErrigoBot", "weapon": "foil", "gen": "v14.1", "module": "bots.foil_v14_1", "cls": "ErrigoBot", "label": "Arianna Errigo", "tag": "1.80m R · Tempo-Break Counters"},
    {"id": "v14.1:foil:ShikineBot", "weapon": "foil", "gen": "v14.1", "module": "bots.foil_v14_1", "cls": "ShikineBot", "label": "Takahiro Shikine", "tag": "1.74m R · Agile Leap Tempo-Breaks"},
    {"id": "v14.1:foil:NadiBot", "weapon": "foil", "gen": "v14.1", "module": "bots.foil_v14_1", "cls": "NadiBot", "label": "Nedo Nadi", "tag": "1.88m R · Classical Italian Fioretto"},
    # --- SABRE (v14.1) ---
    {"id": "v14.1:sabre:OhBot", "weapon": "sabre", "gen": "v14.1", "module": "bots.sabre_v14_1", "cls": "OhBot", "label": "Oh Sanguk", "tag": "1.92m R · Box Blitz & Tempo March"},
    {"id": "v14.1:sabre:SzilagyiBot", "weapon": "sabre", "gen": "v14.1", "module": "bots.sabre_v14_1", "cls": "SzilagyiBot", "label": "Áron Szilágyi", "tag": "1.80m R · Parry-Riposte & Pull-Short"},
    {"id": "v14.1:sabre:BazadzeBot", "weapon": "sabre", "gen": "v14.1", "module": "bots.sabre_v14_1", "cls": "BazadzeBot", "label": "Sandro Bazadze", "tag": "1.86m R · 4-Bind & Overhead Cut"},
    {"id": "v14.1:sabre:DershwitzBot", "weapon": "sabre", "gen": "v14.1", "module": "bots.sabre_v14_1", "cls": "DershwitzBot", "label": "Eli Dershwitz", "tag": "1.83m R · Whip-Cut Arm Picks"},
    {"id": "v14.1:sabre:HeathcockBot", "weapon": "sabre", "gen": "v14.1", "module": "bots.sabre_v14_1", "cls": "HeathcockBot", "label": "Colin Heathcock", "tag": "1.85m R · Absence & Beat Mixups"},
    {"id": "v14.1:sabre:SameleBot", "weapon": "sabre", "gen": "v14.1", "module": "bots.sabre_v14_1", "cls": "SameleBot", "label": "Luigi Samele", "tag": "1.93m L · Distance Parry & Line"},
    {"id": "v14.1:sabre:ApithyBot", "weapon": "sabre", "gen": "v14.1", "module": "bots.sabre_v14_1", "cls": "ApithyBot", "label": "Boladé Apithy", "tag": "1.78m R · Guard-6 Wrist Picks"},
    {"id": "v14.1:sabre:KharlanBot", "weapon": "sabre", "gen": "v14.1", "module": "bots.sabre_v14_1", "cls": "KharlanBot", "label": "Olga Kharlan", "tag": "1.73m R · Attack-on-Prep & Whip Cut"},
    {"id": "v14.1:sabre:NadiBot", "weapon": "sabre", "gen": "v14.1", "module": "bots.sabre_v14_1", "cls": "NadiBot", "label": "Nedo Nadi", "tag": "1.88m R · Classical Italian Sciabola"},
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
