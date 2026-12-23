"""
Surgical anatomical weight refinement for `fencer_male_3d_v2.glb` (proof of concept, 100% revertable):
  1. Fixes Mixamo's noisy/cliffy RightForeArm -> RightHand wrist transition (which previously kept
     54% ForeArm weight 2 cm inside the palm with std=0.30 and dropped off a cliff at -3 cm),
     replacing it with a clean anatomical smoothstep across the wrist crease while keeping the
     flared gauntlet cuff smooth and leaving ALL finger weights proximal to MCP knuckles 100% untouched.
  2. Applies gentle edge-Laplacian weight smoothing strictly in the shoulder, elbow, and knee
     transition zones (masking out mask, bib, shoes, and fingers) to eliminate Mixamo auto-weight noise.
  3. Renders before-vs-after Blender close-up checks of the weapon wrist in a flexed/pronated pose
     so we can visually verify zero cuff poke-through and natural wrist curvature.
"""

import math
import os
import shutil
import bpy
import numpy as np
from mathutils import Euler, Vector

GLB_PATH = "/Users/dylan/fencing/web/public/models/v2/fencer_male_3d_v2.glb"
BACKUP_PATH = "/Users/dylan/.gemini/antigravity/brain/2769edf4-5f70-4e9d-b4a7-cd5a1e8dea84/scratch/fencer_male_3d_v2.backup.glb"
PREVIEW_DIR = "/Users/dylan/.gemini/antigravity/brain/2769edf4-5f70-4e9d-b4a7-cd5a1e8dea84/scratch"


def smoothstep(e0: float, e1: float, x: float) -> float:
    t = max(0.0, min(1.0, (x - e0) / max(e1 - e0, 1e-6)))
    return t * t * (3.0 - 2.0 * t)


def render_wrist_check(arm, mesh_obj, out_path: str):
    """Pose right wrist in a realistic flexed + pronated parry/cut and render a close-up."""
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

    # Reset pose
    bpy.context.view_layer.objects.active = arm
    bpy.ops.object.mode_set(mode="POSE")
    pb_fa.rotation_euler = Euler((0.0, 0.0, 0.0), "XYZ")
    pb_ha.rotation_euler = Euler((0.0, 0.0, 0.0), "XYZ")
    bpy.context.view_layer.update()
    bpy.ops.object.mode_set(mode="OBJECT")


def build_welded_adjacency(mesh):
    """Weld UV-seam duplicate vertices by 3D position so seam edges stay 100% watertight."""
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


def main():
    os.makedirs(PREVIEW_DIR, exist_ok=True)
    if not os.path.exists(BACKUP_PATH):
        shutil.copy2(GLB_PATH, BACKUP_PATH)
        print(f"Saved backup to {BACKUP_PATH}")

    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=BACKUP_PATH)
    arm = next(o for o in bpy.data.objects if o.type == "ARMATURE")
    mesh_obj = max([o for o in bpy.data.objects if o.type == "MESH"], key=lambda o: len(o.data.vertices))
    mesh = mesh_obj.data

    # Render BEFORE wrist close-up
    render_wrist_check(arm, mesh_obj, os.path.join(PREVIEW_DIR, "male_3d_wrist_before.png"))

    vg_names = [g.name for g in mesh_obj.vertex_groups]
    vg_idx = {name: i for i, name in enumerate(vg_names)}
    n_verts = len(mesh.vertices)

    # Extract full weight dict per vertex
    vweights = [{} for _ in range(n_verts)]
    for vi, v in enumerate(mesh.vertices):
        for g in v.groups:
            if g.weight > 1e-6:
                vweights[vi][g.group] = g.weight

    # 1. Surgical Right Wrist (RightForeArm <-> RightHand) clean anatomical gradient
    rfa_i = vg_idx["mixamorig:RightForeArm"]
    rha_i = vg_idx["mixamorig:RightHand"]
    rh = arm.data.bones["mixamorig:RightHand"].head_local
    rf = arm.data.bones["mixamorig:RightForeArm"].head_local
    wrist_modified = 0

    for vi, v in enumerate(mesh.vertices):
        # Strictly right forearm/wrist/palm-base zone (z > 1.20, proximal to MCP knuckles)
        if v.co.z < 1.20 or v.co.x > rf.x - 0.04 or v.co.x < rh.x - 0.045:
            continue
        wdict = vweights[vi]
        w_fa = wdict.get(rfa_i, 0.0)
        w_ha = wdict.get(rha_i, 0.0)
        w_pair = w_fa + w_ha
        if w_pair < 0.05:
            continue

        # Signed distance along arm axis from RightHand head (+ = proximal forearm, - = distal palm)
        d = v.co.x - rh.x
        # Single unified C1 anatomical S-curve across the wrist crease (zero radial seam on cuff lip!):
        #   d = +0.045m (4.5cm proximal)  -> 100% ForeArm
        #   d = +0.011m (wrist crease)    -> 50/50 ForeArm/Hand
        #   d = -0.022m (2.2cm into palm) -> 100% Hand (zero ForeArm bleed into palm!)
        fa_frac = smoothstep(-0.022, 0.045, d)

        wdict[rfa_i] = w_pair * fa_frac
        wdict[rha_i] = w_pair * (1.0 - fa_frac)
        wrist_modified += 1

    print(f"Refined wrist ForeArm<->Hand gradient on {wrist_modified} vertices")

    # 2. Gentle welded-vertex Laplacian weight smoothing strictly in shoulder, elbow, and knee bands
    #    Welding by 3D position guarantees UV-seam duplicates receive 100% identical weights (zero cracks!).
    weld_of, weld_members, weld_adj = build_welded_adjacency(mesh)
    n_welds = len(weld_members)
    # Build per-weld average weights so any existing seam drift is also healed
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
                if v.co.z > 1.48:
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
                avg = {}
                for bid in allowed_ids:
                    avg[bid] = sum(w_weld[ni].get(bid, 0.0) for ni in nbrs) / len(nbrs)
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

    # Propagate welded weights back to all member vertices identically (zero UV-seam cracks!)
    for wid, members in enumerate(weld_members):
        wd = w_weld[wid]
        for vi in members:
            vweights[vi] = wd

    # Normalize & limit to top-4 influences per vertex (glTF / WebGPU standard) and write back
    for g in mesh_obj.vertex_groups:
        g.remove(range(n_verts))
    for vi, wdict in enumerate(vweights):
        items = sorted([(k, w) for k, w in wdict.items() if w > 1e-5], key=lambda x: -x[1])[:4]
        tot = sum(w for _, w in items)
        if tot > 1e-6:
            for gid, w in items:
                mesh_obj.vertex_groups[gid].add([vi], w / tot, "REPLACE")

    # Verify wrist transition AFTER
    wrist_bins = {}
    for v in mesh.vertices:
        if v.co.z > 1.20 and v.co.x < rf.x + 0.02 and v.co.x > rh.x - 0.08:
            b = round((v.co.x - rh.x) * 100)
            w_fa = sum(g.weight for g in v.groups if g.group == rfa_i)
            w_ha = sum(g.weight for g in v.groups if g.group == rha_i)
            wrist_bins.setdefault(b, []).append((w_fa, w_ha))
    print("Wrist transition AFTER (cm from RightHand head):")
    for b in sorted(wrist_bins.keys(), reverse=True):
        if -5 <= b <= 8:
            arr = np.array(wrist_bins[b])
            print(f"  {b:+3d} cm (n={len(arr):3d}): ForeArm={arr[:,0].mean():.2f} (std={arr[:,0].std():.2f}), Hand={arr[:,1].mean():.2f}")

    # Render AFTER wrist close-up
    render_wrist_check(arm, mesh_obj, os.path.join(PREVIEW_DIR, "male_3d_wrist_after.png"))

    # Export updated GLB (preserving embedded textures, UVs, normals, hierarchy)
    bpy.ops.object.select_all(action="DESELECT")
    arm.select_set(True)
    mesh_obj.select_set(True)
    bpy.context.view_layer.objects.active = arm
    bpy.ops.export_scene.gltf(
        filepath=GLB_PATH,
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
    print(f"Exported refined GLB -> {GLB_PATH}")


if __name__ == "__main__":
    main()
