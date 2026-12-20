"""
Converts a Tripo3D v2 rigged FBX (+ shadowless albedo texture) into a
1.80 m calibrated, Y-up, y=0 floor-aligned, single-primitive glTF 2.0 (.glb)
ready for Fencing Sim v2 WebGPU & Rigging Studio.
"""

import argparse
import os
import sys
from collections import defaultdict
import bpy
import bmesh
from mathutils import Matrix, Vector
from mathutils.bvhtree import BVHTree

DEFAULT_FBX = "/Users/dylan/fencing/assets/v2/3d/male_3d_raw/tripo_convert_0309a974-b9a6-4ab2-b39a-f27f1a41d39d.fbx"
DEFAULT_TEX = "/Users/dylan/fencing/assets/v2/3d/male_3d_raw/tripo_convert_0309a974-b9a6-4ab2-b39a-f27f1a41d39d.fbm/tripo_image_0309a974-b9a6-4ab2-b39a-f27f1a41d39d_0_0.jpg"
DEFAULT_OUT = "/Users/dylan/fencing/web/public/models/v2/fencer_male_3d_v2.glb"
TARGET_HEIGHT_M = 1.80


def parse_args():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    p = argparse.ArgumentParser()
    p.add_argument("--fbx", default=DEFAULT_FBX)
    p.add_argument("--tex", default=DEFAULT_TEX)
    p.add_argument("--out", default=DEFAULT_OUT)
    p.add_argument("--height", type=float, default=TARGET_HEIGHT_M)
    p.add_argument("--no-side-gaskets", action="store_true")
    p.add_argument("--liner-inset", type=float, default=0.0080)
    p.add_argument("--front-bib-drop", type=float, default=0.0)
    p.add_argument("--preserve-shoulder-weights", action="store_true")
    return p.parse_args(argv)


def main():
    args = parse_args()
    FBX_PATH = args.fbx
    TEX_PATH = args.tex
    OUT_GLB = args.out
    target_h = args.height
    os.makedirs(os.path.dirname(OUT_GLB), exist_ok=True)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.fbx(filepath=FBX_PATH)
    bpy.context.view_layer.update()

    arm = next(o for o in bpy.data.objects if o.type == "ARMATURE")
    mesh_obj = next(o for o in bpy.data.objects if o.type == "MESH")

    # Measure current Z-up height and min Z
    mw = mesh_obj.matrix_world
    zs = [(mw @ v.co).z for v in mesh_obj.data.vertices]
    min_z, max_z = min(zs), max(zs)
    cur_h = max(1e-4, max_z - min_z)
    scale_factor = target_h / cur_h
    print(f"Raw height: {cur_h:.4f}m (min_z={min_z:.4f}m) -> scaling by {scale_factor:.5f}x to {target_h:.2f}m")

    # Apply uniform scale & floor shift cleanly to Armature (mesh is parented to Armature)
    arm.scale = (arm.scale.x * scale_factor, arm.scale.y * scale_factor, arm.scale.z * scale_factor)
    arm.location.z -= min_z * scale_factor
    bpy.context.view_layer.update()

    # Apply transforms cleanly so IBM and rest positions are in exact 1.80 m world meters
    bpy.ops.object.select_all(action="DESELECT")
    arm.select_set(True)
    mesh_obj.select_set(True)
    bpy.context.view_layer.objects.active = arm
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)

    # Ensure shadowless albedo image is packed into the material's Principled BSDF Base Color
    packed_img = None
    if os.path.exists(TEX_PATH):
        packed_img = bpy.data.images.load(TEX_PATH, check_existing=True)
        packed_img.pack()
        for mat in mesh_obj.data.materials:
            if not mat:
                continue
            mat.use_nodes = True
            nt = mat.node_tree
            bsdf = next((n for n in nt.nodes if n.type == "BSDF_PRINCIPLED"), None)
            if bsdf:
                tex_node = next((n for n in nt.nodes if n.type == "TEX_IMAGE"), None)
                if not tex_node:
                    tex_node = nt.nodes.new("ShaderNodeTexImage")
                tex_node.image = packed_img
                nt.links.new(tex_node.outputs["Color"], bsdf.inputs["Base Color"])

    # Verify final height & floor contact
    bpy.context.view_layer.update()
    zs2 = [(mesh_obj.matrix_world @ v.co).z for v in mesh_obj.data.vertices]
    print(f"Calibrated height: {max(zs2) - min(zs2):.4f}m, min_z={min(zs2)*1000:.2f}mm")

    # Seal ALL side/chin micro-slits between the wire-mesh mask rim and the white cheek/bib padding
    # by building a BVH-conformed dark-charcoal inner mask/bib liner tucked 5 mm inside the true
    # exterior surface (computed via inward raycasting so internal Tripo geometry is ignored and
    # the liner reaches all the way out to the side mask-bib seams on both sides without ever poking out).
    # Patch tiny pinholes (e.g. stray 1-2 triangle holes on the white bib cheek) in head/bib zone
    bm_inner = bmesh.new()
    bm_inner.from_mesh(mesh_obj.data)
    bm_inner.verts.ensure_lookup_table()
    bm_inner.faces.ensure_lookup_table()
    uv_layer_bm = bm_inner.loops.layers.uv.verify()
    # Sample a verified white-bib UV texel directly from the packed albedo image
    # so the inner mask/bib liner & any bib-seam pinhole fills blend seamlessly with the white bib
    # instead of dark mask rim color warping down into the bib.
    mw_cur = mesh_obj.matrix_world
    mw_inv = mw_cur.inverted()
    bib_u, bib_v = 0.5, 0.5
    tex_img = packed_img
    if tex_img and tex_img.size[0] > 0 and tex_img.size[1] > 0:
        tw, th = tex_img.size[0], tex_img.size[1]
        px = tex_img.pixels[:]
        best_err = 999.0
        best_lum = 0.0
        for f in bm_inner.faces:
            c = mw_cur @ f.calc_center_median()
            if abs(c.x) < 0.06 and c.y < -0.04 and 1.48 <= c.z <= 1.56:
                u = sum(l[uv_layer_bm].uv.x for l in f.loops) / len(f.loops)
                v = sum(l[uv_layer_bm].uv.y for l in f.loops) / len(f.loops)
                ix = max(0, min(tw - 1, int(u * tw)))
                iy = max(0, min(th - 1, int(v * th)))
                idx = (iy * tw + ix) * 4
                r, g, b = px[idx], px[idx + 1], px[idx + 2]
                lum = 0.299 * r + 0.587 * g + 0.114 * b
                sat = max(r, g, b) - min(r, g, b)
                # Prefer clean neutral white-bib texels (lum ~ 0.85, low saturation)
                if lum > 0.72 and sat < 0.08:
                    err = abs(lum - 0.85) + sat * 2.0
                    if err < best_err:
                        best_err = err
                        best_lum = lum
                        bib_u, bib_v = u, v
        print(f"Sampled verified white bib UV ({bib_u:.4f}, {bib_v:.4f}) lum={best_lum:.4f}")

    head_boundary_edges = [
        e for e in bm_inner.edges
        if e.is_boundary and (mw_cur @ e.verts[0].co).z > 1.48
    ]
    if head_boundary_edges:
        filled = bmesh.ops.holes_fill(bm_inner, edges=head_boundary_edges, sides=8)
        for f in filled.get("faces", []):
            fc = mw_cur @ f.calc_center_median()
            if fc.z < 1.63:
                # Bib/seam zone pinhole -> map directly to verified white bib UV
                for l in f.loops:
                    l[uv_layer_bm].uv.x = bib_u
                    l[uv_layer_bm].uv.y = bib_v
            else:
                # Upper mask pinhole -> copy single adjacent loop UV (never average across UV seams)
                for l in f.loops:
                    adj = [
                        ol[uv_layer_bm].uv
                        for of in l.vert.link_faces
                        if of != f
                        for ol in of.loops
                        if ol.vert == l.vert
                    ]
                    if adj:
                        l[uv_layer_bm].uv = adj[0].copy()
        print(f"Filled {len(filled.get('faces', []))} pinhole faces in head/bib region")

    # Fix any inverted exterior faces on the front mask bib (e.g. Tripo UV-island normal flips
    # under the mask chin that create jagged cel-outline & shadow patches!)
    bvh_check = BVHTree.FromBMesh(bm_inner)
    flipped_bib = 0
    for f in bm_inner.faces:
        fc = mw_cur @ f.calc_center_median()
        if 1.43 <= fc.z <= 1.56 and abs(fc.x) < 0.095 and fc.y < -0.035:
            out_dir = Vector((fc.x, fc.y, 0.0))
            if out_dir.length < 1e-4:
                continue
            out_dir.normalize()
            fn_w = (mw_cur.to_3x3() @ f.normal).normalized()
            if fn_w.dot(out_dir) < -0.05:
                # Confirm this face is on the exterior (nothing blocking the outward ray)
                hit_loc, _, _, _ = bvh_check.ray_cast(fc + out_dir * 0.002, out_dir, 0.15)
                if hit_loc is None:
                    f.normal_flip()
                    f.smooth = True
                    flipped_bib += 1
    if flipped_bib > 0:
        print(f"Flipped {flipped_bib} inverted exterior faces on front mask bib")
    bvh_orig = BVHTree.FromBMesh(bm_inner)

    # Create a smooth unit sphere inside the mask/bib cavity and conform each vertex strictly inside
    # the true exterior mesh surface via multi-ray inward BVH casts.
    liner_center = Vector((-0.003, -0.045, 1.612))
    ret = bmesh.ops.create_uvsphere(
        bm_inner,
        u_segments=32,
        v_segments=22,
        radius=1.0,
        matrix=Matrix.Identity(4),
    )
    liner_verts = list(ret["verts"])
    liner_vert_set = set(liner_verts)
    orig_vert_count = len(mesh_obj.data.vertices)

    # For each vertex direction, measure the conservative minimum outer surface radius
    radii = {}
    max_safe_radii = {}
    for v in liner_verts:
        d = v.co.normalized()
        # Orthogonal basis around d for 5-tap conservative inward raycast
        ref = Vector((0.0, 0.0, 1.0)) if abs(d.z) < 0.9 else Vector((1.0, 0.0, 0.0))
        t1 = d.cross(ref).normalized()
        t2 = d.cross(t1).normalized()
        dirs = [
            d,
            (d + t1 * 0.035).normalized(),
            (d - t1 * 0.035).normalized(),
            (d + t2 * 0.035).normalized(),
            (d - t2 * 0.035).normalized(),
        ]
        hit_rs = []
        for rd in dirs:
            orig_pt = liner_center + rd * 0.35
            loc, _, _, _ = bvh_orig.ray_cast(orig_pt, -rd, 0.34)
            if loc is not None:
                hit_rs.append((loc - liner_center).length)
            # Also cast outward from liner_center so concave folds (neck/bib/collar)
            # clamp the liner to the INNERMOST shell wall rather than an outer collar lip.
            loc_out, _, _, _ = bvh_orig.ray_cast(liner_center, rd, 0.34)
            if loc_out is not None:
                hit_rs.append((loc_out - liner_center).length)
        r_outer = min(hit_rs) if hit_rs else 0.075
        # Keep the liner tucked inside the front/side mask & bib (never protruding out the rear collar/neck)
        cap_r = 0.135
        if d.y > 0.15:
            cap_r = min(cap_r, 0.070 / max(0.15, d.y))
        if d.z < -0.35:
            cap_r = min(cap_r, (0.068 if args.no_side_gaskets else 0.095) / max(0.35, -d.z))
        inset = args.liner_inset
        r_safe = max(0.025, min(r_outer - inset, cap_r))
        radii[v] = r_safe
        max_safe_radii[v] = max(0.025, min(r_outer - max(0.006, inset - 0.001), cap_r))

    # 2 passes of light neighbor smoothing on the radial field, then hard-clamp inside outer shell
    for _ in range(2):
        new_radii = {}
        for v in liner_verts:
            nbrs = [e.other_vert(v) for e in v.link_edges if e.other_vert(v) in liner_vert_set]
            if nbrs:
                avg_r = sum(radii[n] for n in nbrs) / len(nbrs)
                new_radii[v] = min(max_safe_radii[v], radii[v] * 0.65 + avg_r * 0.35)
            else:
                new_radii[v] = radii[v]
        radii = new_radii

    for v in liner_verts:
        d = v.co.normalized()
        wp = liner_center + d * radii[v]
        v.co = mw_inv @ wp

    # Also add left & right dark-charcoal rubber side-seam gaskets tucked strictly inside the
    # mask-to-bib groove (z in [1.545, 1.655], y ~ -0.056) so grazing side angles cannot see
    # through the concave gap between the mask rim and the white bib ear-flap.
    if not args.no_side_gaskets:
        for side_sign, x_center in ((-1.0, -0.077), (1.0, 0.068)):
            gasket_center = Vector((x_center, -0.056, 1.602))
            gasket_mat = (
                mw_inv
                @ Matrix.Translation(gasket_center)
                @ Matrix.Rotation(side_sign * 0.14, 4, "Y")
                @ Matrix.Diagonal((0.0085, 0.020, 0.056, 1.0))
            )
            gret = bmesh.ops.create_uvsphere(
                bm_inner,
                u_segments=18,
                v_segments=14,
                radius=1.0,
                matrix=gasket_mat,
            )
            liner_verts.extend(gret["verts"])
            liner_vert_set.update(gret["verts"])

    liner_faces = [f for f in bm_inner.faces if all(v in liner_vert_set for v in f.verts)]
    for f in liner_faces:
        f.smooth = True
        for l in f.loops:
            l[uv_layer_bm].uv.x = bib_u
            l[uv_layer_bm].uv.y = bib_v
    bm_inner.to_mesh(mesh_obj.data)
    bm_inner.free()
    mesh_obj.data.update()
    print(f"Added BVH-conformed inner mask/bib liner ({len(liner_verts)} verts) mapped to white bib UV ({bib_u:.3f}, {bib_v:.3f})")

    # Fix mask+bib separation AND rear-neck collar twisting:
    # - Above z >= 1.565m (entire mask, chin, hair, straps): 100% Head
    # - Front/side mask bib (y < +0.015 in Blender Z-up): ramps smoothly to 100% Head by z=1.535m
    # - Rear jacket collar (y >= +0.015): stays smoothly blended between Spine2 & Neck (no Head pull on collar!)
    #   and only transitions to Head at the nape/hairline (z in [1.545m, 1.575m]), with smooth lateral falloff.
    def smoothstep(e0, e1, x):
        d = e1 - e0
        if abs(d) < 1e-6:
            return 0.0
        t = max(0.0, min(1.0, (x - e0) / d))
        return t * t * (3.0 - 2.0 * t)

    vg_head = mesh_obj.vertex_groups.get("mixamorig:Head")
    vg_neck = mesh_obj.vertex_groups.get("mixamorig:Neck")
    vg_spine2 = mesh_obj.vertex_groups.get("mixamorig:Spine2")
    shoulder_arm_gids = {
        g.index for g in mesh_obj.vertex_groups
        if any(tok in g.name for tok in ("Shoulder", "Arm"))
    }
    if vg_head and vg_neck and vg_spine2:
        mw2 = mesh_obj.matrix_world
        fixed_head_verts = 0
        for v in mesh_obj.data.vertices:
            if v.index >= orig_vert_count:
                # Inner mask/bib liner always moves 100% rigidly with Head
                for gid in [g.group for g in v.groups]:
                    mesh_obj.vertex_groups[gid].remove([v.index])
                vg_head.add([v.index], 1.0, "REPLACE")
                fixed_head_verts += 1
                continue
            wp = mw2 @ v.co
            if wp.z < 1.410 - args.front_bib_drop:
                continue
            # The mask/head/bib is strictly within |x| <= 0.112m on all 4 v2 models,
            # while shoulder caps reach z = 1.515m at |x| >= 0.13m. Never touch shoulder/arm weights!
            shoulder_zone = 1.0 - smoothstep(1.535, 1.560, wp.z)
            if args.preserve_shoulder_weights:
                # Respect original Mixamo Shoulder/Arm AND rear-collar weights ONLY in the
                # torso/shoulder plane (wp.y > -0.045, wp.z < 1.535) so narrower shoulders and
                # the rear collar never get pulled by Head/Neck, while the protruding front mask
                # chin & front bib (wp.y <= -0.045) remain 100% rigid with Head/bib twist!
                orig_sh_w = sum(float(g.weight) for g in v.groups if g.group in shoulder_arm_gids)
                in_torso_y = smoothstep(-0.055, -0.020, wp.y)
                sh_keep = smoothstep(0.06, 0.35, orig_sh_w) * in_torso_y
                rear_keep = smoothstep(-0.005, 0.030, wp.y)
                lat_x_fade = smoothstep(0.075, 0.105, abs(wp.x)) * in_torso_y
                lat_fade = 1.0 - shoulder_zone * max(sh_keep, rear_keep, lat_x_fade)
            else:
                lat_fade = 1.0 - shoulder_zone * smoothstep(0.095, 0.125, abs(wp.x))
            if lat_fade <= 0.005:
                continue

            # Two-stage continuous twist: Spine2 (0 deg) -> Neck (45 deg) -> Head (82 deg)
            # Spreads the full en-garde head turn smoothly across collar+lower bib while keeping
            # the entire ear-flap & upper bib flat and un-pinched!
            is_front = smoothstep(-0.025, -0.065, wp.y)
            is_rear = smoothstep(0.035, 0.095, wp.y)
            fdrop = args.front_bib_drop
            # Keep front & side Z thresholds consistent (no steep Y-shear that causes bib self-intersection!)
            z_bot = (1.415 - fdrop) * (1.0 - is_rear) + 1.435 * is_rear
            z_mid = (1.460 - fdrop * 0.75) * (1.0 - is_rear) + 1.495 * is_rear
            z_top = (1.500 - fdrop * 0.50) * (1.0 - is_rear) + 1.535 * is_rear

            if wp.z >= z_top and lat_fade >= 0.995:
                for gid in [g.group for g in v.groups]:
                    mesh_obj.vertex_groups[gid].remove([v.index])
                vg_head.add([v.index], 1.0, "REPLACE")
                fixed_head_verts += 1
            else:
                if wp.z <= z_mid:
                    t_lo = smoothstep(z_bot, z_mid, wp.z)
                    w_spine_val = (1.0 - t_lo) * lat_fade
                    w_neck_val = t_lo * lat_fade
                    w_head_val = 0.0
                else:
                    t_hi = smoothstep(z_mid, z_top, wp.z)
                    w_spine_val = 0.0
                    w_neck_val = (1.0 - t_hi) * lat_fade
                    w_head_val = t_hi * lat_fade

                existing = [
                    (mesh_obj.vertex_groups[g.group], float(g.weight))
                    for g in v.groups
                    if g.group != vg_head.index and g.weight > 1e-4
                ]
                for gid in [g.group for g in v.groups]:
                    mesh_obj.vertex_groups[gid].remove([v.index])
                rem_outer = 1.0 - lat_fade
                ex_sum = sum(w for _, w in existing)
                if rem_outer > 0.005 and ex_sum > 1e-5:
                    for vg, w in existing:
                        vg.add([v.index], (w / ex_sum) * rem_outer, "ADD")
                if w_head_val > 0.005:
                    vg_head.add([v.index], w_head_val, "ADD")
                if w_neck_val > 0.005:
                    vg_neck.add([v.index], w_neck_val, "ADD")
                if w_spine_val > 0.005:
                    vg_spine2.add([v.index], w_spine_val, "ADD")
                fixed_head_verts += 1
        print(f"Unified mask+bib & smoothed rear-collar weights across {fixed_head_verts} vertices")

        if args.front_bib_drop > 0.0 or args.preserve_shoulder_weights:
            # 6-pass surface Laplacian weight smoothing across the bib/collar transition zone
            # (1.385 <= z <= 1.535, |x| <= 0.115) so adjacent bib/collar triangles never pinch or self-intersect!
            adj = defaultdict(set)
            for edge in mesh_obj.data.edges:
                v0, v1 = edge.vertices[0], edge.vertices[1]
                if v0 < orig_vert_count and v1 < orig_vert_count:
                    adj[v0].add(v1)
                    adj[v1].add(v0)
            smooth_vids = [
                v.index for v in mesh_obj.data.vertices
                if v.index < orig_vert_count
                and 1.385 <= (mw2 @ v.co).z <= 1.520
                and abs((mw2 @ v.co).x) <= 0.115
            ]
            # Snapshot weights for smooth_vids + their 1-ring neighbors
            all_vids = set(smooth_vids)
            for vi in smooth_vids:
                all_vids.update(adj[vi])
            w_map = {}
            for vi in all_vids:
                w_map[vi] = {g.group: float(g.weight) for g in mesh_obj.data.vertices[vi].groups if g.weight > 1e-4}
            for _ in range(6):
                nxt = {}
                for vi in smooth_vids:
                    nbrs = adj[vi]
                    if not nbrs:
                        continue
                    acc = defaultdict(float)
                    for gid, w in w_map[vi].items():
                        acc[gid] += w * 0.50
                    inv_n = 0.50 / len(nbrs)
                    for nb in nbrs:
                        for gid, w in w_map[nb].items():
                            acc[gid] += w * inv_n
                    tot = sum(acc.values())
                    if tot > 1e-5:
                        nxt[vi] = {gid: w / tot for gid, w in acc.items() if w / tot > 0.005}
                w_map.update(nxt)
            for vi in smooth_vids:
                v = mesh_obj.data.vertices[vi]
                for gid in [g.group for g in v.groups]:
                    mesh_obj.vertex_groups[gid].remove([vi])
                for gid, w in w_map[vi].items():
                    mesh_obj.vertex_groups[gid].add([vi], w, "REPLACE")
            print(f"Applied 6-pass Laplacian bib/collar weight smoothing across {len(smooth_vids)} vertices")

    # Calibrate Hips height (z=0.940m, matching v1/sim-core ~0.95m pelvis height) so posed stances
    # lift the shoe soles cleanly onto y=0.00m without sinking into the piste, and align Foot/Toe bones.
    bpy.context.view_layer.objects.active = arm
    bpy.ops.object.mode_set(mode="EDIT")
    eb = arm.data.edit_bones
    aw_inv = arm.matrix_world.inverted()
    hips_b = eb.get("mixamorig:Hips")
    if hips_b:
        hw = arm.matrix_world @ hips_b.head
        hips_b.head = aw_inv @ Matrix.Translation((hw.x, hw.y, 0.9400)).to_translation()
    for side in ("Right", "Left"):
        leg_b = eb.get(f"mixamorig:{side}Leg")
        foot_b = eb.get(f"mixamorig:{side}Foot")
        toe_b = eb.get(f"mixamorig:{side}ToeBase")
        end_b = eb.get(f"mixamorig:{side}Toe_End")
        if foot_b and toe_b:
            fx = (arm.matrix_world @ foot_b.head).x
            fy = (arm.matrix_world @ foot_b.head).y - 0.014
            # Slight +9mm higher rear (Left) ankle so the back shoe sits cleanly on y=0.00m without floor clipping
            ankle_z = 0.0960 if side == "Left" else 0.0869
            new_foot = aw_inv @ Matrix.Translation((fx, fy, ankle_z)).to_translation()
            new_toe = aw_inv @ Matrix.Translation((fx * 1.04, fy - 0.1390, 0.0313)).to_translation()
            new_end = aw_inv @ Matrix.Translation((fx * 1.07, fy - 0.2320, 0.0313)).to_translation()
            if leg_b:
                leg_b.tail = new_foot
            foot_b.head = new_foot
            foot_b.tail = new_toe
            toe_b.head = new_toe
            toe_b.tail = new_end
            if end_b:
                end_b.head = new_end
                end_b.tail = aw_inv @ Matrix.Translation((fx * 1.08, fy - 0.2700, 0.0313)).to_translation()
    bpy.ops.object.mode_set(mode="OBJECT")

    # Smoothly re-blend lower-shin/ankle weights around the calibrated z=0.0869m ankle joint
    mw3 = mesh_obj.matrix_world
    for side, x_sign in (("Right", -1.0), ("Left", 1.0)):
        vg_leg = mesh_obj.vertex_groups.get(f"mixamorig:{side}Leg")
        vg_foot = mesh_obj.vertex_groups.get(f"mixamorig:{side}Foot")
        vg_toe = mesh_obj.vertex_groups.get(f"mixamorig:{side}ToeBase")
        if not (vg_leg and vg_foot):
            continue
        for v in mesh_obj.data.vertices:
            wp = mw3 @ v.co
            if wp.x * x_sign < 0.0 or wp.z > 0.130:
                continue
            # z <= 0.072 -> 100% Foot (shoe stays rigid & flat on floor); z >= 0.118 -> 100% Leg
            w_leg = smoothstep(0.072, 0.118, wp.z)
            w_foot = 1.0 - w_leg
            for gid in [g.group for g in v.groups]:
                mesh_obj.vertex_groups[gid].remove([v.index])
            if w_leg > 0.005:
                vg_leg.add([v.index], w_leg, "REPLACE")
            if w_foot > 0.005:
                vg_foot.add([v.index], w_foot, "REPLACE")
    print("Aligned Right/Left Foot & ToeBase bones and ankle weights to v1 floor calibration")

    # Seal any open wrist-rim boundary on the Right Hand island (orienting ONLY newly created
    # wrist-plug faces so zero existing body/clothing normals or UVs are modified!)
    rh_bone = arm.data.bones.get("mixamorig:RightHand")
    rf_bone = arm.data.bones.get("mixamorig:RightForeArm")
    th1_bone = arm.data.bones.get("mixamorig:RightHandThumb1")
    if rh_bone and rf_bone and th1_bone:
        rh_head = arm.matrix_world @ rh_bone.head_local
        rf_head = arm.matrix_world @ rf_bone.head_local
        th1_head = arm.matrix_world @ th1_bone.head_local
        forearm_axis = (rf_head - rh_head).normalized()
        inv_mw = mesh_obj.matrix_world.inverted()

        bpy.context.view_layer.objects.active = mesh_obj
        bpy.ops.object.mode_set(mode="EDIT")
        bm_w = bmesh.from_edit_mesh(mesh_obj.data)
        bm_w.verts.ensure_lookup_table()
        bm_w.edges.ensure_lookup_table()
        bm_w.faces.ensure_lookup_table()

        pos_key = lambda co: (round(co.x * 2000), round(co.y * 2000), round(co.z * 2000))
        key_to_verts = defaultdict(list)
        for v in bm_w.verts:
            key_to_verts[pos_key(v.co)].append(v)

        seed_v = min(bm_w.verts, key=lambda v: ((mesh_obj.matrix_world @ v.co) - th1_head).length)
        hand_verts = {seed_v}
        stack = [seed_v]
        while stack:
            cur = stack.pop()
            for dup in key_to_verts[pos_key(cur.co)]:
                if dup not in hand_verts:
                    hand_verts.add(dup)
                    stack.append(dup)
            for e in cur.link_edges:
                nb = e.other_vert(cur)
                if nb not in hand_verts:
                    hand_verts.add(nb)
                    stack.append(nb)

        edge_counts = defaultdict(int)
        for e in bm_w.edges:
            k0, k1 = pos_key(e.verts[0].co), pos_key(e.verts[1].co)
            ek = (k0, k1) if k0 < k1 else (k1, k0)
            edge_counts[ek] += len(e.link_faces)

        wrist_rim_edges = [
            e for e in bm_w.edges
            if e.verts[0] in hand_verts and e.verts[1] in hand_verts and len(e.link_faces) == 1
            and edge_counts[(pos_key(e.verts[0].co), pos_key(e.verts[1].co)) if pos_key(e.verts[0].co) < pos_key(e.verts[1].co) else (pos_key(e.verts[1].co), pos_key(e.verts[0].co))] == 1
        ]
        if len(wrist_rim_edges) >= 6:
            deform_layer = bm_w.verts.layers.deform.verify()
            uv_layer_w = bm_w.loops.layers.uv.active
            vg_rh = mesh_obj.vertex_groups["mixamorig:RightHand"].index
            vg_rf = mesh_obj.vertex_groups["mixamorig:RightForeArm"].index
            rim_verts = list({v for e in wrist_rim_edges for v in e.verts})
            rim_center_w = sum((mesh_obj.matrix_world @ v.co for v in rim_verts), Vector()) / len(rim_verts)
            # Unify RightHand -> RightForeArm weights across BOTH the hand island and the overlapping
            # glove cuff shell around the wrist joint so they deform together smoothly without scissoring!
            finger_vgs = {
                g.index for g in mesh_obj.vertex_groups
                if "RightHandThumb" in g.name or "RightHandIndex" in g.name
                or "RightHandMiddle" in g.name or "RightHandRing" in g.name
                or "RightHandPinky" in g.name
            }
            for v in bm_w.verts:
                wp = mesh_obj.matrix_world @ v.co
                if (wp - rh_head).length > 0.065:
                    continue
                ax = (wp - rh_head).dot(forearm_axis)
                if -0.024 <= ax <= 0.015:
                    dv_h = v[deform_layer]
                    # Preserve any finger bone weights (e.g. thumb base) and blend the remaining wrist weight smoothly
                    f_weights = {gid: float(dv_h[gid]) for gid in list(dv_h.keys()) if gid in finger_vgs and dv_h[gid] > 1e-4}
                    f_sum = sum(f_weights.values())
                    rem = max(0.0, 1.0 - f_sum)
                    t_blend = max(0.0, min(1.0, (ax + 0.024) / 0.036))
                    t_blend = t_blend * t_blend * (3.0 - 2.0 * t_blend)
                    w_rf_v = rem * t_blend
                    w_rh_v = rem * (1.0 - t_blend)
                    dv_h.clear()
                    for gid, fw in f_weights.items():
                        dv_h[gid] = fw
                    if w_rh_v > 0.005:
                        dv_h[vg_rh] = w_rh_v
                    if w_rf_v > 0.005:
                        dv_h[vg_rf] = w_rf_v
            sample_uv = None
            for e in wrist_rim_edges:
                if e.link_faces and uv_layer_w:
                    sample_uv = e.link_faces[0].loops[0][uv_layer_w].uv.copy()
                    break
            new_faces = []
            cur_edges = wrist_rim_edges
            last_ring_verts = []
            for dist_in, rad_scale, w_rh, w_rf in [(0.010, 0.68, 0.20, 0.80), (0.022, 0.42, 0.0, 1.0)]:
                res = bmesh.ops.extrude_edge_only(bm_w, edges=cur_edges)
                new_verts = [el for el in res["geom"] if isinstance(el, bmesh.types.BMVert)]
                new_edges = [el for el in res["geom"] if isinstance(el, bmesh.types.BMEdge) and all(v in new_verts for v in el.verts)]
                new_faces.extend([el for el in res["geom"] if isinstance(el, bmesh.types.BMFace)])
                for v in new_verts:
                    wp = mesh_obj.matrix_world @ v.co
                    rel = wp - rim_center_w
                    axial = rel.dot(forearm_axis)
                    radial = rel - forearm_axis * axial
                    v.co = inv_mw @ (rim_center_w + forearm_axis * (axial + dist_in) + radial * rad_scale)
                    dv_w = v[deform_layer]
                    dv_w.clear()
                    dv_w[vg_rh] = w_rh
                    dv_w[vg_rf] = w_rf
                cur_edges = new_edges
                last_ring_verts = new_verts
            if last_ring_verts:
                cap_center_w = sum((mesh_obj.matrix_world @ v.co for v in last_ring_verts), Vector()) / len(last_ring_verts)
                cap_v = bm_w.verts.new(inv_mw @ cap_center_w)
                cap_v[deform_layer][vg_rf] = 1.0
                for e in cur_edges:
                    try:
                        f = bm_w.faces.new((e.verts[0], e.verts[1], cap_v))
                        if sample_uv is not None and uv_layer_w is not None:
                            for loop in f.loops:
                                loop[uv_layer_w].uv = sample_uv
                        new_faces.append(f)
                    except ValueError:
                        pass
            for f in new_faces:
                f.normal_update()
                fc_w = mesh_obj.matrix_world @ f.calc_center_median()
                fn_w = (mesh_obj.matrix_world.to_3x3() @ f.normal).normalized()
                rel = fc_w - rim_center_w
                outward = rel - forearm_axis * rel.dot(forearm_axis)
                if outward.length > 1e-4 and fn_w.dot(outward) < 0:
                    f.normal_flip()
            print(f"Sealed Right Hand open wrist rim ({len(wrist_rim_edges)} edges -> {len(new_faces)} new faces)")
        else:
            print(f"Right Hand island already watertight ({len(wrist_rim_edges)} open edges)")
        bmesh.update_edit_mesh(mesh_obj.data)
        bpy.ops.object.mode_set(mode="OBJECT")

    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.export_scene.gltf(
        filepath=OUT_GLB,
        export_format="GLB",
        export_yup=True,
        export_skins=True,
        export_all_influences=False,
        export_texcoords=True,
        export_normals=True,
        export_materials="EXPORT",
        export_animations=False,
    )
    print(f"Exported {OUT_GLB} ({os.path.getsize(OUT_GLB) / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
