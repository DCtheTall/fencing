"""Tripo3D API v3 Asset Generator for Phase 8 (FIE Fencer + 3 Weapons).

Reads `docs/phase8_asset_spec.json` and submits:
- Base FIE Fencer: 4-view `multiview_to_model` (`[front, left, back, right]`) + optional `rig_model` (`biped`)
- 3 Weapons (Épée, Foil, Sabre): single-view `image_to_model` from 3/4 studio renders

Usage:
    # Preview exact payloads & verify all 7 input PNGs without spending credits:
    .venv/bin/python scripts/tripo_generate.py --dry-run

    # Check account balance only:
    TRIPO_API_KEY="tsk_..." .venv/bin/python scripts/tripo_generate.py --balance

    # Generate all 3D models (fencer + auto-rig + 3 weapons):
    TRIPO_API_KEY="tsk_..." .venv/bin/python scripts/tripo_generate.py --target all --rig
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from pathlib import Path
from typing import Any

try:
    import certifi

    os.environ.setdefault("SSL_CERT_FILE", certifi.where())
except ImportError:
    pass

from tripo3d import TaskStatus, TripoClient

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SPEC_PATH = REPO_ROOT / "docs" / "phase8_asset_spec.json"
MANIFEST_PATH = REPO_ROOT / "assets" / "phase8" / "3d" / "tripo_manifest.json"


def load_spec(spec_path: Path) -> dict[str, Any]:
    with spec_path.open("r", encoding="utf-8") as f:
        return json.load(f)


def load_manifest(path: Path) -> dict[str, Any]:
    if path.exists():
        with path.open("r", encoding="utf-8") as f:
            return json.load(f)
    return {"tasks": {}}


def save_manifest(path: Path, manifest: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)


def resolve_path(rel: str) -> Path:
    p = Path(rel)
    return p if p.is_absolute() else (REPO_ROOT / p)


def build_jobs(
    spec: dict[str, Any],
    target: str,
    model_version: str,
    quality: str,
    quad: bool,
    auto_size: bool,
) -> list[dict[str, Any]]:
    jobs: list[dict[str, Any]] = []
    assets = spec["assets"]

    if target in ("all", "fencer"):
        fb = assets["base_fencer"]
        mv = fb["multiview_files"]
        slot_order = spec["tripo_api_v3"]["multiview_slot_order"]
        image_paths = [resolve_path(mv[slot]) for slot in slot_order]
        jobs.append(
            {
                "id": fb["id"],
                "kind": "multiview_to_model",
                "images": image_paths,
                "output_dir": resolve_path(fb["output_dir"]),
                "rig_eligible": True,
                "params": {
                    "model_version": model_version,
                    "face_limit": fb["tripo_params"].get("face_limit", 20000),
                    "texture": True,
                    "pbr": True,
                    "texture_quality": quality,
                    "geometry_quality": quality,
                    "texture_alignment": "original_image",
                    "auto_size": auto_size,
                    "quad": quad,
                    "export_uv": True,
                },
            }
        )

    for w in assets["weapons"]:
        if target in ("all", "weapons", w["weapon"], w["id"]):
            jobs.append(
                {
                    "id": w["id"],
                    "kind": "image_to_model",
                    "image": resolve_path(w["input_file"]),
                    "output_dir": resolve_path(w["output_dir"]),
                    "rig_eligible": False,
                    "params": {
                        "model_version": model_version,
                        "face_limit": w["tripo_params"].get("face_limit", 8000),
                        "texture": True,
                        "pbr": True,
                        "texture_quality": quality,
                        "geometry_quality": quality,
                        "texture_alignment": "original_image",
                        "auto_size": auto_size,
                        "quad": quad,
                        "export_uv": True,
                    },
                }
            )

    return jobs


def verify_inputs(jobs: list[dict[str, Any]]) -> None:
    missing: list[Path] = []
    for job in jobs:
        if job["kind"] == "multiview_to_model":
            for p in job["images"]:
                if not p.exists():
                    missing.append(p)
        else:
            p = job["image"]
            if not p.exists():
                missing.append(p)
    if missing:
        for p in missing:
            print(f"[ERROR] Missing input asset: {p}", file=sys.stderr)
        raise SystemExit(1)


async def run_async(args: argparse.Namespace) -> None:
    spec = load_spec(Path(args.spec))
    jobs = build_jobs(
        spec=spec,
        target=args.target,
        model_version=args.model_version,
        quality=args.quality,
        quad=args.quad,
        auto_size=args.auto_size,
    )
    verify_inputs(jobs)

    if args.dry_run:
        print(f"=== Tripo3D API v3 Dry Run ({len(jobs)} generation jobs) ===")
        for j in jobs:
            print(f"\n[{j['id']}] -> TripoClient.{j['kind']}")
            if j["kind"] == "multiview_to_model":
                for slot, p in zip(["front", "left", "back", "right"], j["images"]):
                    print(f"  slot[{slot:5s}]: {p.relative_to(REPO_ROOT)} ({p.stat().st_size // 1024} KB)")
            else:
                p = j["image"]
                print(f"  image      : {p.relative_to(REPO_ROOT)} ({p.stat().st_size // 1024} KB)")
            print(f"  output_dir : {j['output_dir'].relative_to(REPO_ROOT)}")
            print(f"  params     : {json.dumps(j['params'])}")
            if args.rig and j["rig_eligible"]:
                print(
                    f"  post_rig   : rig_model(rig_type='biped', spec='tripo', out_format='{args.rig_format}')"
                )
        print("\nDry run OK — all input PNGs verified. No API calls were made.")
        return

    api_key = os.environ.get("TRIPO_API_KEY", "").strip()
    if not api_key:
        print(
            "[ERROR] TRIPO_API_KEY environment variable is not set. "
            "Export TRIPO_API_KEY='tsk_...' before running without --dry-run.",
            file=sys.stderr,
        )
        raise SystemExit(2)

    manifest = load_manifest(MANIFEST_PATH)

    async with TripoClient(api_key=api_key) as client:
        bal = await client.get_balance()
        print(f"[Tripo] Balance: {bal}")
        if args.balance:
            return

        for j in jobs:
            job_id = j["id"]
            out_dir: Path = j["output_dir"]
            out_dir.mkdir(parents=True, exist_ok=True)
            print(f"\n=== Submitting [{job_id}] ({j['kind']}) ===")

            if j["kind"] == "multiview_to_model":
                task_id = await client.multiview_to_model(
                    images=[str(p) for p in j["images"]],
                    **j["params"],
                )
            else:
                task_id = await client.image_to_model(
                    image=str(j["image"]),
                    **j["params"],
                )

            print(f"[{job_id}] Submitted task_id={task_id}. Waiting for completion...")
            task = await client.wait_for_task(task_id, polling_interval=3.0, verbose=True)

            if task.status != TaskStatus.SUCCESS:
                print(f"[ERROR] [{job_id}] failed with status={task.status}", file=sys.stderr)
                manifest["tasks"][job_id] = {
                    "task_id": task_id,
                    "status": str(task.status),
                    "files": {},
                }
                save_manifest(MANIFEST_PATH, manifest)
                continue

            downloaded = await client.download_task_models(task, str(out_dir))
            print(f"[{job_id}] Downloaded: {downloaded}")

            entry: dict[str, Any] = {
                "task_id": task_id,
                "status": str(task.status),
                "params": j["params"],
                "files": downloaded,
            }

            if args.rig and j["rig_eligible"]:
                rig_dir = out_dir / "rigged"
                rig_dir.mkdir(parents=True, exist_ok=True)
                print(f"[{job_id}] Submitting biped rig_model (out_format={args.rig_format})...")
                rig_task_id = await client.rig_model(
                    original_model_task_id=task_id,
                    out_format=args.rig_format,
                    rig_type="biped",
                    spec="tripo",
                )
                rig_task = await client.wait_for_task(rig_task_id, polling_interval=3.0, verbose=True)
                if rig_task.status == TaskStatus.SUCCESS:
                    rig_files = await client.download_task_models(rig_task, str(rig_dir))
                    print(f"[{job_id}] Rigged model downloaded: {rig_files}")
                    entry["rig"] = {
                        "task_id": rig_task_id,
                        "status": str(rig_task.status),
                        "files": rig_files,
                    }
                else:
                    print(
                        f"[WARN] [{job_id}] rig_model ended with status={rig_task.status}",
                        file=sys.stderr,
                    )
                    entry["rig"] = {"task_id": rig_task_id, "status": str(rig_task.status)}

            manifest["tasks"][job_id] = entry
            save_manifest(MANIFEST_PATH, manifest)

        bal_after = await client.get_balance()
        print(f"\n[Tripo] Remaining Balance: {bal_after}")
        print(f"[Tripo] Manifest saved to: {MANIFEST_PATH}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Tripo3D API v3 Phase 8 Asset Generator")
    parser.add_argument("--spec", default=str(DEFAULT_SPEC_PATH), help="Path to phase8_asset_spec.json")
    parser.add_argument(
        "--target",
        default="all",
        choices=["all", "fencer", "weapons", "epee", "foil", "sabre"],
        help="Which assets to generate",
    )
    parser.add_argument("--model-version", default="v3.1-20260211", help="Tripo v3 model version")
    parser.add_argument(
        "--quality",
        default="detailed",
        choices=["standard", "detailed"],
        help="Geometry & texture quality preset",
    )
    parser.add_argument("--quad", action="store_true", help="Enable quad-dominant remeshing (FBX output)")
    parser.add_argument("--auto-size", action="store_true", default=True, help="Enable real-world scale")
    parser.add_argument("--rig", action="store_true", help="Auto-rig fencer_base via rig_model (biped)")
    parser.add_argument("--rig-format", default="glb", choices=["glb", "fbx"], help="Rigged output format")
    parser.add_argument("--balance", action="store_true", help="Print account credit balance and exit")
    parser.add_argument("--dry-run", action="store_true", help="Verify inputs & print calls without API calls")
    args = parser.parse_args()
    asyncio.run(run_async(args))


if __name__ == "__main__":
    main()
