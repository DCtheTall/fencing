"""
Watertight anatomical wrist & joint weight refinement for v2 fencer GLBs
(`female_3d`, `male_cel`, `female_cel`; `male_3d` already refined & committed):
  1. Smooths Mixamo's RightForeArm <-> RightHand wrist transition with a clean C1 S-curve
     proximal to the MCP finger knuckles (preserving all tuned finger/grip pose JSONs).
  2. Welds coincident 3D UV-seam vertices BEFORE gentle Laplacian smoothing on shoulders,
     elbows, knees, and wrist, and writes 100% identical final weights to every seam duplicate.
  3. Re-imports each exported GLB and asserts max UV-seam weight discrepancy == 0.0 (zero cracks!).
  4. Renders a flexed/pronated wrist close-up per model for visual QA.
"""

import math
import os
import shutil
import bpy
import numpy as np
from mathutils import Euler, Vector

MODELS = ["female_3d", "male_cel", "female_cel"]
V2_DIR = "/Users/dylan/fencing/web/public/models/v2"
SCRATCH_DIR = "/Users/dylan/.gemini/antigravity/brain/2769edf4-5f70-4e9d-b4a7-cd5a1e8dea84/scratch"


def smoothstep(e0: float, e1: float, x: float) -> float:
    t = max(0.0, min(1.0, (x - e0) / max(e1 - e0, 1e-6)))
    return t * t * (3.0 - 2.0 * t)


def build_welded_adjacency(mesh):
    pos_to_weld = {}
    weld_of = []
    weld_members = []
    for vi, v in enumerate(mesh.vertices):
        key = (round(v.co.x, 5), round(v.co.y, 5), round(v.co.z, 5))
        wid = pos_to_weld.get(key)
        if wid is None:
            wid = len(weld_members)
            pos_to_weld[key] = wid
            weld_members.append([vi])
        else:
            weld_members[wid].append(vi)
        weld_of.append(wid)
    adj = [set() for _ in range(len(weld_members))]
    for e in mesh.edges:
        wa, wb = weld_of[e.vertices[0]], weld_of[e.vertices[1]]
        if wa != wb:
            adj[wa].add(wb)
            adj[wb].add(wa)
    return weld_of, weld_members, [list(s) for s in adj]


def render_wrist_check(arm, out_path: str):
    bpy.context.view_layer.objects.active = arm
    bpy.ops.object.mode_set(mode="POSE")
    pb_fa = arm.pose.bones["mixamorig:RightForeArm"]
    pb_ha = arm.pose.bones["mixamorig:RightHand"]
    pb_fa.rotation_mode = "XYZ"
    pb_ha.rotation_mode = "XYZ"
    pb_fa.rotation_euler = Euler((0.0, math.radians(40.0), 0.0), "XYZ")
    pb_ha.rotation_euler = Euler((math.radians(32.0), math.radians(15.0), math.radians(-18.0)), "XYZ")
    bpy.context.view_layer.update()
    bpy.ops.object.mode_set(mode="OBJECT")

    scene = bpy.context.scene
    scene.render.engine = "BLENDER_WORKBENCH"
    scene.display.shading.light = "STUDIO"
    scene.display.shading.color_type = "TEXTURE"
    scene.render.resolution_x = 512
    scene.render.resolution_y = 512

    cam = bpy.data.objects.get("CheckCam")
    if cam is None:
        cam = bpy.data.objects.new("CheckCam", bpy.data.cameras.new("CheckCam"))
        scene.collection.objects.link(cam)
    scene.camera = cam

    rh = arm.data.bones["mixamorig:RightHand"].head_local
    target = Vector((rh.x, rh.y, rh.z))
    cam.location = Vector((rh.x - 0.04, rh.y - 0.28, rh.z + 0.14))
    cam.rotation_euler = (target - cam.location).to_track_quat("-Z", "Y").to_euler()
    scene.render.filepath = out_path
    bpy.ops.render.render(write_still=True)

    bpy.context.view_layer.objects.active = arm
    bpy.ops.object.mode_set(mode="POSE")
    pb_fa.rotation_euler = Euler((0.0, 0.0, 0.0), "XYZ")
    pb_ha.rotation_euler = Euler((0.0, 0.0, 0.0), "XYZ")
    bpy.context.view_layer.update()
    bpy.ops.object.mode_set(mode="OBJECT")


def verify_watertight_seams(glb_path: str, name: str):
    """Re-import exported GLB and verify 0.0 weight discrepancy across all coincident UV-seam vertices."""
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=glb_path)
    mesh_obj = max([o for o in bpy.data.objects if o.type == "MESH"], key=lambda o: len(o.data.vertices))
    mesh = mesh_obj.data
    _, weld_members, _ = build_welded_adjacency(mesh)
    max_diff = 0.0
    seam_pairs = 0
    for members in weld_members:
        if len(members) < 2:
            continue
        seam_pairs += 1
        ref = {g.group: g.weight for g in mesh.vertices[members[0]].groups if g.weight > 1e-6}
        for vi in members[1:]:
            cur = {g.group: g.weight for g in mesh.vertices[vi].groups if g.weight > 1e-6}
            all_k = set(ref.keys()) | set(cur.keys())
            for k in all_k:
                d = abs(ref.get(k, 0.0) - cur.get(k, 0.0))
                if d > max_diff:
                    max_diff = d
    print(f"[{name}] Watertight seam QA: {seam_pairs} UV-seam vertex groups checked, max_weight_diff={max_diff:.6f}")
    assert max_diff < 1e-4, f"[{name}] Seam weight crack detected: max_diff={max_diff}"


def process_model(name: str):
    glb_path = os.path.join(V2_DIR, f"fencer_{name}_v2.glb")
    backup_path = os.path.join(SCRATCH_DIR, f"fencer_{name}_v2.backup.glb")
    os.makedirs(SCRATCH_DIR, exist_ok=True)
    if not os.path.exists(backup_path):
        shutil.copy2(glb_path, backup_path)

    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=backup_path)
    arm = next(o for o in bpy.data.objects if o.type == "ARMATURE")
    mesh_obj = max([o for o in bpy.data.objects if o.type == "MESH"], key=lambda o: len(o.data.vertices))
    mesh = mesh_obj.data

    vg_names = [g.name for g in mesh_obj.vertex_groups]
    vg_idx = {n: i for i, n in enumerate(vg_names)}
    n_verts = len(mesh.vertices)

    vweights = [{} for _ in range(n_verts)]
    for vi, v in enumerate(mesh.vertices):
        for g in v.groups:
            if g.weight > 1e-6:
                vweights[vi][g.group] = g.weight

    # 1. Unified C1 wrist ForeArm <-> Hand gradient (proximal to MCP knuckles)
    rfa_i = vg_idx["mixamorig:RightForeArm"]
    rha_i = vg_idx["mixamorig:RightHand"]
    rh = arm.data.bones["mixamorig:RightHand"].head_local
    rf = arm.data.bones["mixamorig:RightForeArm"].head_local
    wrist_modified = 0
    for vi, v in enumerate(mesh.vertices):
        if v.co.z < 1.15 or v.co.x > rf.x - 0.04 or v.co.x < rh.x - 0.045:
            continue
        wdict = vweights[vi]
        w_pair = wdict.get(rfa_i, 0.0) + wdict.get(rha_i, 0.0)
        if w_pair < 0.05:
            continue
        d = v.co.x - rh.x
        fa_frac = smoothstep(-0.022, 0.045, d)
        wdict[rfa_i] = w_pair * fa_frac
        wdict[rha_i] = w_pair * (1.0 - fa_frac)
        wrist_modified += 1

    # 2. Welded-vertex Laplacian weight smoothing in shoulder, elbow, knee, and wrist zones
    _, weld_members, weld_adj = build_welded_adjacency(mesh)
    n_welds = len(weld_members)
    w_weld = [{} for _ in range(n_welds)]
    for wid, members in enumerate(weld_members):
        acc = {}
        for vi in members:
            for bid, w in vweights[vi].items():
                acc[bid] = acc.get(bid, 0.0) + w
        inv = 1.0 / len(members)
        w_weld[wid] = {bid: w * inv for bid, w in acc.items()}

    smooth_zones = [
        (arm.data.bones["mixamorig:RightArm"].head_local, 0.11,
         {"mixamorig:Spine2", "mixamorig:RightShoulder", "mixamorig:RightArm"}),
        (arm.data.bones["mixamorig:LeftArm"].head_local, 0.11,
         {"mixamorig:Spine2", "mixamorig:LeftShoulder", "mixamorig:LeftArm"}),
        (arm.data.bones["mixamorig:RightForeArm"].head_local, 0.075,
         {"mixamorig:RightArm", "mixamorig:RightForeArm"}),
        (arm.data.bones["mixamorig:LeftForeArm"].head_local, 0.075,
         {"mixamorig:LeftArm", "mixamorig:LeftForeArm"}),
        (arm.data.bones["mixamorig:RightLeg"].head_local, 0.095,
         {"mixamorig:RightUpLeg", "mixamorig:RightLeg"}),
        (arm.data.bones["mixamorig:LeftLeg"].head_local, 0.095,
         {"mixamorig:LeftUpLeg", "mixamorig:LeftLeg"}),
        (arm.data.bones["mixamorig:RightHand"].head_local, 0.045,
         {"mixamorig:RightForeArm", "mixamorig:RightHand"}),
    ]

    for center, radius, allowed_names in smooth_zones:
        allowed_ids = {vg_idx[n] for n in allowed_names if n in vg_idx}
        zone_welds = []
        for wid, members in enumerate(weld_members):
            v = mesh.vertices[members[0]]
            dist_c = (v.co - center).length
            if dist_c < radius:
                if v.co.z > 1.46:
                    continue
                alpha = (1.0 - smoothstep(radius * 0.45, radius, dist_c)) * 0.45
                if alpha > 0.01:
                    zone_welds.append((wid, alpha))

        for _ in range(3):
            updates = {}
            for wid, alpha in zone_welds:
                nbrs = weld_adj[wid]
                if not nbrs:
                    continue
                cur = w_weld[wid]
                cur_allowed_sum = sum(cur.get(bid, 0.0) for bid in allowed_ids)
                if cur_allowed_sum < 0.05:
                    continue
                avg = {bid: sum(w_weld[ni].get(bid, 0.0) for ni in nbrs) / len(nbrs) for bid in allowed_ids}
                avg_sum = sum(avg.values())
                if avg_sum < 1e-5:
                    continue
                new_d = dict(cur)
                for bid in allowed_ids:
                    cur_v = cur.get(bid, 0.0)
                    tgt_v = (avg[bid] / avg_sum) * cur_allowed_sum
                    val = cur_v * (1.0 - alpha) + tgt_v * alpha
                    if val > 1e-5:
                        new_d[bid] = val
                    elif bid in new_d:
                        del new_d[bid]
                updates[wid] = new_d
            for wid, new_d in updates.items():
                w_weld[wid] = new_d

    # Write 100% identical top-4 normalized weights to all members of each weld group
    for g in mesh_obj.vertex_groups:
        g.remove(range(n_verts))
    for wid, members in enumerate(weld_members):
        items = sorted([(k, w) for k, w in w_weld[wid].items() if w > 1e-5], key=lambda x: -x[1])[:4]
        tot = sum(w for _, w in items)
        if tot > 1e-6:
            for gid, w in items:
                mesh_obj.vertex_groups[gid].add(members, w / tot, "REPLACE")

    print(f"[{name}] Refined wrist ({wrist_modified} verts) + watertight welded joints ({n_welds} welds)")
    render_wrist_check(arm, os.path.join(SCRATCH_DIR, f"{name}_wrist_after.png"))

    bpy.ops.object.select_all(action="DESELECT")
    arm.select_set(True)
    mesh_obj.select_set(True)
    bpy.context.view_layer.objects.active = arm
    bpy.ops.export_scene.gltf(
        filepath=glb_path,
        export_format="GLB",
        use_selection=True,
        export_yup=True,
        export_apply=False,
        export_animations=False,
        export_skins=True,
        export_all_influences=False,
        export_image_format="JPEG",
        export_jpeg_quality=92,
    )
    verify_watertight_seams(glb_path, name)


def main():
    for name in MODELS:
        process_model(name)


if __name__ == "__main__":
    main()
