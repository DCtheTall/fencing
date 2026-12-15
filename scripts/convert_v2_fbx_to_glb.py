"""
Converts a Tripo3D v2 rigged FBX (+ shadowless albedo texture) into a
1.80 m calibrated, Y-up, y=0 floor-aligned, single-primitive glTF 2.0 (.glb)
ready for Fencing Sim v2 WebGPU & Rigging Studio.
"""

import os
import sys
import bpy
import bmesh
from mathutils import Matrix, Vector
from mathutils.bvhtree import BVHTree

FBX_PATH = "/Users/dylan/fencing/assets/v2/3d/male_3d_raw/tripo_convert_0309a974-b9a6-4ab2-b39a-f27f1a41d39d.fbx"
TEX_PATH = "/Users/dylan/fencing/assets/v2/3d/male_3d_raw/tripo_convert_0309a974-b9a6-4ab2-b39a-f27f1a41d39d.fbm/tripo_image_0309a974-b9a6-4ab2-b39a-f27f1a41d39d_0_0.jpg"
OUT_GLB = "/Users/dylan/fencing/web/public/models/v2/fencer_male_3d_v2.glb"
TARGET_HEIGHT_M = 1.80


def main():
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
    scale_factor = TARGET_HEIGHT_M / cur_h
    print(f"Raw height: {cur_h:.4f}m (min_z={min_z:.4f}m) -> scaling by {scale_factor:.5f}x to {TARGET_HEIGHT_M:.2f}m")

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
    head_boundary_edges = [
        e for e in bm_inner.edges
        if e.is_boundary and (mesh_obj.matrix_world @ e.verts[0].co).z > 1.48
    ]
    if head_boundary_edges:
        filled = bmesh.ops.holes_fill(bm_inner, edges=head_boundary_edges, sides=8)
        for f in filled.get("faces", []):
            # Copy adjacent loop UVs so filled bib triangles blend seamlessly with surrounding white bib
            for l in f.loops:
                adj = [
                    ol[uv_layer_bm].uv
                    for of in l.vert.link_faces
                    if of != f
                    for ol in of.loops
                    if ol.vert == l.vert
                ]
                if adj:
                    l[uv_layer_bm].uv = sum(adj, adj[0] * 0.0) / len(adj)
        print(f"Filled {len(filled.get('faces', []))} pinhole faces in head/bib region")
    bvh_orig = BVHTree.FromBMesh(bm_inner)

    # Sample a guaranteed dark-charcoal UV texel directly from the packed albedo image
    # (avoiding independent U/V medians which can land on a different UV island!)
    mw_cur = mesh_obj.matrix_world
    mw_inv = mw_cur.inverted()
    du, dv = 0.5, 0.5
    tex_img = packed_img
    if tex_img and tex_img.size[0] > 0 and tex_img.size[1] > 0:
        tw, th = tex_img.size[0], tex_img.size[1]
        px = tex_img.pixels[:]
        best_lum = 999.0
        for f in bm_inner.faces:
            c = mw_cur @ f.calc_center_median()
            if abs(c.x) < 0.06 and c.y < -0.09 and 1.60 <= c.z <= 1.72:
                u = sum(l[uv_layer_bm].uv.x for l in f.loops) / len(f.loops)
                v = sum(l[uv_layer_bm].uv.y for l in f.loops) / len(f.loops)
                ix = max(0, min(tw - 1, int(u * tw)))
                iy = max(0, min(th - 1, int(v * th)))
                idx = (iy * tw + ix) * 4
                lum = 0.299 * px[idx] + 0.587 * px[idx + 1] + 0.114 * px[idx + 2]
                if lum < best_lum:
                    best_lum = lum
                    du, dv = u, v
                    if best_lum < 0.04:
                        break
        print(f"Sampled verified dark mask UV ({du:.4f}, {dv:.4f}) lum={best_lum:.4f}")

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
        r_outer = min(hit_rs) if hit_rs else 0.075
        # Keep the liner tucked inside the front/side mask & bib (never protruding out the rear collar/neck)
        cap_r = 0.135
        if d.y > 0.15:
            cap_r = min(cap_r, 0.070 / max(0.15, d.y))
        if d.z < -0.35:
            cap_r = min(cap_r, 0.095 / max(0.35, -d.z))
        r_safe = max(0.025, min(r_outer - 0.0080, cap_r))
        radii[v] = r_safe
        max_safe_radii[v] = max(0.025, min(r_outer - 0.0070, cap_r))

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
            l[uv_layer_bm].uv.x = du
            l[uv_layer_bm].uv.y = dv
    bm_inner.to_mesh(mesh_obj.data)
    bm_inner.free()
    mesh_obj.data.update()
    print(f"Added BVH-conformed inner mask/bib liner ({len(liner_verts)} verts) mapped to dark UV ({du:.3f}, {dv:.3f})")

    # Fix mask+bib separation AND rear-neck collar twisting:
    # - Above z >= 1.565m (entire mask, chin, hair, straps): 100% Head
    # - Front/side mask bib (y < +0.015 in Blender Z-up): ramps smoothly to 100% Head by z=1.535m
    # - Rear jacket collar (y >= +0.015): stays smoothly blended between Spine2 & Neck (no Head pull on collar!)
    #   and only transitions to Head at the nape/hairline (z in [1.545m, 1.575m]), with smooth lateral falloff.
    def smoothstep(e0, e1, x):
        t = max(0.0, min(1.0, (x - e0) / max(1e-6, e1 - e0)))
        return t * t * (3.0 - 2.0 * t)

    vg_head = mesh_obj.vertex_groups.get("mixamorig:Head")
    vg_neck = mesh_obj.vertex_groups.get("mixamorig:Neck")
    vg_spine2 = mesh_obj.vertex_groups.get("mixamorig:Spine2")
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
            if wp.z < 1.455:
                continue
            # Only apply lateral shoulder fade below the mask/bib rim (z < 1.545);
            # above z >= 1.545, the entire mask & white bib ear-flaps (|x| up to 0.11m) are 100% rigid Head!
            shoulder_zone = 1.0 - smoothstep(1.520, 1.545, wp.z)
            lat_fade = 1.0 - shoulder_zone * smoothstep(0.095, 0.145, abs(wp.x))
            if lat_fade <= 0.005:
                continue

            # Front/side bib (y <= 0.01) vs Rear collar (y >= 0.04)
            is_rear = smoothstep(0.005, 0.040, wp.y)
            # Front bib reaches 100% Head by z=1.535m; rear neck reaches 100% Head only above collar at z=1.575m
            z_lo = 1.495 * (1.0 - is_rear) + 1.545 * is_rear
            z_hi = 1.535 * (1.0 - is_rear) + 1.575 * is_rear
            w_head = smoothstep(z_lo, z_hi, wp.z) * lat_fade

            if w_head >= 0.995:
                for gid in [g.group for g in v.groups]:
                    mesh_obj.vertex_groups[gid].remove([v.index])
                vg_head.add([v.index], 1.0, "REPLACE")
                fixed_head_verts += 1
            elif is_rear > 0.5 and wp.z < 1.545:
                # Smooth rear-collar blend: Spine2 -> Neck only (zero Head twist, zero sharp shoulder spike!)
                w_neck_target = smoothstep(1.460, 1.530, wp.z) * 0.72 * lat_fade
                w_spine_target = (1.0 - w_neck_target) * lat_fade
                # Preserve shoulder/arm weights on outer edge when lat_fade < 1
                existing = [
                    (mesh_obj.vertex_groups[g.group], float(g.weight))
                    for g in v.groups
                    if g.group != vg_head.index and g.weight > 1e-4
                ]
                for gid in [g.group for g in v.groups]:
                    mesh_obj.vertex_groups[gid].remove([v.index])
                rem = 1.0 - lat_fade
                ex_sum = sum(w for _, w in existing)
                if rem > 0.005 and ex_sum > 1e-5:
                    for vg, w in existing:
                        vg.add([v.index], (w / ex_sum) * rem, "ADD")
                if w_neck_target > 0.005:
                    vg_neck.add([v.index], w_neck_target, "ADD")
                if w_spine_target > 0.005:
                    vg_spine2.add([v.index], w_spine_target, "ADD")
                fixed_head_verts += 1
            elif w_head > 0.01:
                existing = [
                    (mesh_obj.vertex_groups[g.group], float(g.weight))
                    for g in v.groups
                    if g.group != vg_head.index and g.weight > 1e-4
                ]
                rem = 1.0 - w_head
                ex_sum = sum(w for _, w in existing)
                for gid in [g.group for g in v.groups]:
                    mesh_obj.vertex_groups[gid].remove([v.index])
                vg_head.add([v.index], w_head, "REPLACE")
                if ex_sum > 1e-5:
                    for vg, w in existing:
                        nw = (w / ex_sum) * rem
                        if nw > 0.005:
                            vg.add([v.index], nw, "REPLACE")
                else:
                    vg_neck.add([v.index], rem, "REPLACE")
                fixed_head_verts += 1
        print(f"Unified mask+bib & smoothed rear-collar weights across {fixed_head_verts} vertices")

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
