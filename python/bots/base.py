"""Clean base interface for deterministic scripted bots and neural policies.

Observation Notes (`OBS_DIM = 51`, ego-centric per fencer):
- `obs[43]`: Right-of-Way owner (`+1.0` self, `-1.0` opponent, `0.0` neutral / Épée).
- `obs[48]`: Right-of-Way reason (`0.0` None, `0.2` PointInLine, `0.4` Attack, `0.6` BeatAttack,
  `0.8` ParryRiposte, `1.0` AttackNo; `0.0` in Épée).
- `obs[49]`, `obs[50]`: self and opponent `bind_loss` (`0.0..=0.85`, wrist-control suppression).
- **Right-handed shoulder-offset asymmetry:** Both fencers are right-handed (`sword_shoulder` sits
  at `z ≈ +0.105 m` outside centerline in ego coords). `Quarte (0)` (`z ≈ -0.045 m`) and
  `Septime (2)` (`z ≈ -0.055 m`) sit near piste centerline, while `Sixte (1)` (`z ≈ +0.265 m`) and
  `Octave (3)` (`z ≈ +0.285 m`) sit far outside. Because `obs[18..42]` are relative to `my_guard`,
  switching `GuardLine` shifts `my_guard` laterally by up to `~0.34 m`.
"""

from __future__ import annotations

import json
import sys
import numpy as np


class BaseFencerBot:
    """Base class for all Python fencer bots."""

    name: str = "BaseFencerBot"

    def reset(self, side: int, weapon: str) -> None:
        """Called at the start of each bout (`side`: 0 = P1 left, 1 = P2 right)."""

    def act(self, obs: np.ndarray) -> dict[str, float | int]:
        """Return {'footwork': int, 'arm': int, 'line': int, 'wrist_pitch': float, 'wrist_yaw': float}."""
        raise NotImplementedError


def action_dict_to_vec(act: dict[str, float | int]) -> np.ndarray:
    """Packs an action dict into the 5-float vector expected by `ParallelFencingEnv`."""
    return np.array(
        [
            float(act.get("footwork", 0)),
            float(act.get("arm", 0)),
            float(act.get("line", 1)),
            float(act.get("wrist_pitch", 0.0)),
            float(act.get("wrist_yaw", 0.0)),
        ],
        dtype=np.float32,
    )


def run_stdio_ipc_bot(bot: BaseFencerBot, weapon: str = "epee") -> None:
    """Adapter allowing any `BaseFencerBot` to run inside `sim-cli ipc-match`."""
    initialized_side: int | None = None
    for raw in sys.stdin:
        raw = raw.strip()
        if not raw:
            continue
        msg = json.loads(raw)
        side = int(msg.get("side", 0))
        if initialized_side != side or int(msg.get("tick", 0)) == 0:
            bot.reset(side, weapon)
            initialized_side = side
        obs = np.asarray(msg["obs"], dtype=np.float32)
        act = bot.act(obs)
        out = {
            "footwork": int(act.get("footwork", 0)),
            "arm": int(act.get("arm", 0)),
            "line": int(act.get("line", 1)),
            "wrist_pitch": float(act.get("wrist_pitch", 0.0)),
            "wrist_yaw": float(act.get("wrist_yaw", 0.0)),
        }
        sys.stdout.write(json.dumps(out) + "\n")
        sys.stdout.flush()
