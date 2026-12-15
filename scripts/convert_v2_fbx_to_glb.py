"""
Converts a Tripo3D v2 rigged FBX (+ shadowless albedo texture) into a
1.80 m calibrated, Y-up, y=0 floor-aligned, single-primitive glTF 2.0 (.glb)
ready for Fencing Sim v2 WebGPU & Rigging Studio.
"""

import os
import sys
import bpy
import bmesh
from mathutils import Matrix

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
    if os.path.exists(TEX_PATH):
        img = bpy.data.images.load(TEX_PATH, check_existing=True)
        img.pack()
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
                tex_node.image = img
                nt.links.new(tex_node.outputs["Color"], bsdf.inputs["Base Color"])

    # Verify final height & floor contact
    bpy.context.view_layer.update()
    zs2 = [(mesh_obj.matrix_world @ v.co).z for v in mesh_obj.data.vertices]
    print(f"Calibrated height: {max(zs2) - min(zs2):.4f}m, min_z={min(zs2)*1000:.2f}mm")

    # Seal any micro-slits between the wire-mesh mask rim and the white cheek/bib padding
    # by adding a clean, dark-charcoal inner mask/neck backing core (like real FIE mask inner padding)
    # tucked safely inside the head/chin/neck interior (never protruding through exterior surfaces).
    bm_inner = bmesh.new()
    bm_inner.from_mesh(mesh_obj.data)
    uv_layer_bm = bm_inner.loops.layers.uv.verify()

    # Sample a dark charcoal UV texel from the mask front (y < -0.08, z in [1.62, 1.72])
    mw_cur = mesh_obj.matrix_world
    dark_us, dark_vs = [], []
    for f in bm_inner.faces:
        c = mw_cur @ f.calc_center_median()
        if abs(c.x) < 0.05 and c.y < -0.075 and 1.62 <= c.z <= 1.72:
            for l in f.loops:
                dark_us.append(l[uv_layer_bm].uv.x)
                dark_vs.append(l[uv_layer_bm].uv.y)
    du = sorted(dark_us)[len(dark_us) // 2] if dark_us else 0.5
    dv = sorted(dark_vs)[len(dark_vs) // 2] if dark_vs else 0.5

    # Build a smooth, compact ellipsoid inner liner inside the chin/jaw/mask interior
    # Center: (0.003, 0.008, 1.610), radii: rx=0.062m, ry=0.068m, rz=0.092m (safely inside mask & bib!)
    liner_mat = (
        mw_cur.inverted()
        @ Matrix.Translation((0.003, 0.008, 1.610))
        @ Matrix.Diagonal((0.062, 0.068, 0.092, 1.0))
    )
    ret = bmesh.ops.create_uvsphere(bm_inner, u_segments=20, v_segments=14, radius=1.0, matrix=liner_mat)
    liner_verts = set(ret["verts"])
    liner_faces = [f for f in bm_inner.faces if all(v in liner_verts for v in f.verts)]
    for f in liner_faces:
        for l in f.loops:
            l[uv_layer_bm].uv.x = du
            l[uv_layer_bm].uv.y = dv
    bm_inner.to_mesh(mesh_obj.data)
    bm_inner.free()
    mesh_obj.data.update()
    print(f"Added solid inner mask/chin liner ({len(liner_verts)} verts) mapped to dark UV ({du:.3f}, {dv:.3f})")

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
            wp = mw2 @ v.co
            if wp.z < 1.455:
                continue
            lat_fade = 1.0 - smoothstep(0.095, 0.145, abs(wp.x))
            if lat_fade <= 0.005:
                continue

            # Front/side bib (y <= 0.01) vs Rear collar (y >= 0.04)
            is_rear = smoothstep(0.005, 0.040, wp.y)
            # Front bib reaches 100% Head by z=1.535m; rear neck reaches 100% Head only above collar at z=1.575m
            z_lo = 1.495 * (1.0 - is_rear) + 1.545 * is_rear
            z_hi = 1.535 * (1.0 - is_rear) + 1.575 * is_rear
            w_head = smoothstep(z_lo, z_hi, wp.z) * lat_fade

            if w_head >= 0.995:
                for g in list(v.groups):
                    mesh_obj.vertex_groups[g.group].remove([v.index])
                vg_head.add([v.index], 1.0, "REPLACE")
                fixed_head_verts += 1
            elif is_rear > 0.5 and wp.z < 1.545:
                # Smooth rear-collar blend: Spine2 -> Neck only (zero Head twist, zero sharp shoulder spike!)
                w_neck_target = smoothstep(1.460, 1.530, wp.z) * 0.72 * lat_fade
                w_spine_target = (1.0 - w_neck_target) * lat_fade
                # Preserve shoulder/arm weights on outer edge when lat_fade < 1
                existing = [
                    (mesh_obj.vertex_groups[g.group], g.weight)
                    for g in v.groups
                    if g.group != vg_head.index and g.weight > 1e-4
                ]
                for g in list(v.groups):
                    mesh_obj.vertex_groups[g.group].remove([v.index])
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
                    (mesh_obj.vertex_groups[g.group], g.weight)
                    for g in v.groups
                    if g.group != vg_head.index and g.weight > 1e-4
                ]
                rem = 1.0 - w_head
                ex_sum = sum(w for _, w in existing)
                for g in list(v.groups):
                    mesh_obj.vertex_groups[g.group].remove([v.index])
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
            for g in list(v.groups):
                mesh_obj.vertex_groups[g.group].remove([v.index])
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
