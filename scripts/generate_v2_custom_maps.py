"""
Generates UV-aligned 2048x2048 lossless PNG customization maps for all 4 v2 Épée models:
  - Mask Front: Flat 2D coordinate projection in R (left->right, 1..255) & G (bottom->top, 1..255), B=0.
                Used to map 2D Nano Banana flag artwork cleanly onto the curved 3D mask mesh.
  - Shoes:      Two high-contrast material zones (with B=255 so zero overlap with mask R/G):
                  * Primary shoe upper/body:     Cyan    (0, 255, 255)
                  * Secondary sole/accent/trim:  Magenta (255, 0, 255)
  - Elsewhere:  Black (0, 0, 0).

Outputs:
  web/public/models/v2/fencer_{male_3d,female_3d,male_cel,female_cel}_v2_custom_map.png
"""

import math
import os
import bpy
import numpy as np
from mathutils import Vector

MODELS = [
    ("male_3d", "/Users/dylan/fencing/web/public/models/v2/fencer_male_3d_v2.glb"),
    ("female_3d", "/Users/dylan/fencing/web/public/models/v2/fencer_female_3d_v2.glb"),
    ("male_cel", "/Users/dylan/fencing/web/public/models/v2/fencer_male_cel_v2.glb"),
    ("female_cel", "/Users/dylan/fencing/web/public/models/v2/fencer_female_cel_v2.glb"),
]

OUT_DIR = "/Users/dylan/fencing/web/public/models/v2"
PREVIEW_DIR = "/Users/dylan/.gemini/antigravity/brain/2769edf4-5f70-4e9d-b4a7-cd5a1e8dea84/scratch"


def get_base_albedo_array(mesh_obj):
    for mat in mesh_obj.data.materials:
        if mat and mat.use_nodes:
            for n in mat.node_tree.nodes:
                if n.type == "TEX_IMAGE" and n.image is not None:
                    img = n.image
                    w, h = img.size[0], img.size[1]
                    arr = np.array(img.pixels[:], dtype=np.float32).reshape((h, w, 4))
                    return arr, w, h
    raise RuntimeError("No embedded albedo image found in GLB")


def rasterize_custom_map(name: str, glb_path: str):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=glb_path)
    mesh_obj = max([o for o in bpy.data.objects if o.type == "MESH"], key=lambda o: len(o.data.vertices))
    mw = mesh_obj.matrix_world
    mw3 = mw.to_3x3()

    albedo, w, h = get_base_albedo_array(mesh_obj)
    uv_layer = mesh_obj.data.uv_layers.active.data
    verts_w = [mw @ v.co for v in mesh_obj.data.vertices]
    norms_w = [(mw3 @ v.normal).normalized() for v in mesh_obj.data.vertices]

    # 1. Identify front-of-mask triangles (dark wire-mesh facing forward, excluding white bib & rear head)
    mask_tris = []
    mask_pts = []
    shoe_tris = []
    shoe_lums = []

    for poly in mesh_obj.data.polygons:
        c = mw @ poly.center
        pn = (mw3 @ poly.normal).normalized()
        uvs = [uv_layer[li].uv for li in poly.loop_indices]
        cu = sum(uv.x for uv in uvs) / len(uvs)
        cv = sum(uv.y for uv in uvs) / len(uvs)
        ix = max(0, min(w - 1, int(cu * w)))
        iy = max(0, min(h - 1, int(cv * h)))
        rgb = albedo[iy, ix, :3]
        lum = 0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2]

        # Mask front: z > 1.49, forward-facing (y < -0.025, pn.y < -0.15), dark mask mesh (lum < 0.44)
        if c.z > 1.49 and c.y < -0.025 and pn.y < -0.15 and lum < 0.44 and abs(c.x) < 0.11:
            v_indices = list(poly.vertices)
            if len(uvs) >= 3:
                for k in range(1, len(uvs) - 1):
                    i0, i1, i2 = v_indices[0], v_indices[k], v_indices[k + 1]
                    mask_tris.append((uvs[0], uvs[k], uvs[k + 1], verts_w[i0], verts_w[i1], verts_w[i2]))
                for vi in v_indices:
                    mask_pts.append(verts_w[vi])

        # Shoes: z <= 0.135m
        if c.z <= 0.135:
            shoe_lums.append(lum)
            v_indices = list(poly.vertices)
            if len(uvs) >= 3:
                for k in range(1, len(uvs) - 1):
                    i0, i1, i2 = v_indices[0], v_indices[k], v_indices[k + 1]
                    shoe_tris.append((uvs[0], uvs[k], uvs[k + 1], verts_w[i0], verts_w[i1], verts_w[i2], norms_w[i0], norms_w[i1], norms_w[i2]))

    # Compute front-mask cylindrical-planar projection bounds (clean un-stretched 2D map!)
    xs = [p.x for p in mask_pts]
    ys = [p.y for p in mask_pts]
    zs = [p.z for p in mask_pts]
    cx = 0.5 * (min(xs) + max(xs))
    cy = max(ys) + 0.04  # slightly behind mask cheeks for gentle wrap

    def mask_proj_uv(p: Vector):
        # Blend 60% planar X + 40% cylindrical angle so curved mask cheeks don't squash flag art
        dx = p.x - cx
        dy = max(0.02, -(p.y - cy))
        ang = math.atan2(dx, dy)
        u_raw = 0.60 * dx + 0.40 * (ang * 0.11)
        return u_raw, p.z

    proj_vals = [mask_proj_uv(p) for p in mask_pts]
    u_min = min(v[0] for v in proj_vals)
    u_max = max(v[0] for v in proj_vals)
    z_min = min(v[1] for v in proj_vals)
    z_max = max(v[1] for v in proj_vals)
    u_span = max(1e-5, u_max - u_min)
    z_span = max(1e-5, z_max - z_min)

    # Output RGBA buffer (float32, 0..1), initialized to black (0, 0, 0, 1)
    out = np.zeros((h, w, 4), dtype=np.float32)
    out[:, :, 3] = 1.0
    mask_cov = np.zeros((h, w), dtype=np.float32)

    # Rasterize Mask Front R/G map (R = 1..255 left->right from viewer's perspective, G = 1..255 bottom->top, B = 0)
    for u0, u1, u2, p0, p1, p2 in mask_tris:
        x0, y0 = u0.x * w, u0.y * h
        x1, y1 = u1.x * w, u1.y * h
        x2, y2 = u2.x * w, u2.y * h
        minx = max(0, int(min(x0, x1, x2)) - 1)
        maxx = min(w - 1, int(max(x0, x1, x2)) + 1)
        miny = max(0, int(min(y0, y1, y2)) - 1)
        maxy = min(h - 1, int(max(y0, y1, y2)) + 1)
        if maxx < minx or maxy < miny:
            continue
        yy, xx = np.mgrid[miny:maxy + 1, minx:maxx + 1]
        px_x, px_y = xx + 0.5, yy + 0.5
        denom = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2)
        if abs(denom) < 1e-6:
            continue
        a = ((y1 - y2) * (px_x - x2) + (x2 - x1) * (px_y - y2)) / denom
        b = ((y2 - y0) * (px_x - x2) + (x0 - x2) * (px_y - y2)) / denom
        c_bary = 1.0 - a - b
        inside = (a >= -0.05) & (b >= -0.05) & (c_bary >= -0.05)
        if not inside.any():
            continue
        # Per-pixel projected R (left->right) & G (bottom->top)
        mu0, mz0 = mask_proj_uv(p0)
        mu1, mz1 = mask_proj_uv(p1)
        mu2, mz2 = mask_proj_uv(p2)
        mu = a * mu0 + b * mu1 + c_bary * mu2
        mz = a * mz0 + b * mz1 + c_bary * mz2
        # Standard viewer-facing 2D flag orientation: R=0 viewer-left -> R=1 viewer-right, G=0 chin -> G=1 top
        r_val = np.clip((mu - u_min) / u_span, 1.0 / 255.0, 1.0)
        g_val = np.clip((mz - z_min) / z_span, 1.0 / 255.0, 1.0)

        sub_out = out[miny:maxy + 1, minx:maxx + 1]
        sub_cov = mask_cov[miny:maxy + 1, minx:maxx + 1]
        sub_out[inside, 0] = r_val[inside]
        sub_out[inside, 1] = g_val[inside]
        sub_out[inside, 2] = 0.0
        sub_cov[inside] = 1.0

    # Dilate mask front by 3 px into black neighbors for clean mipmap / UV seam bleeding
    for _ in range(3):
        empty = mask_cov < 0.5
        for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            c_shift = np.roll(np.roll(mask_cov, dy, axis=0), dx, axis=1)
            fill = empty & (c_shift > 0.5)
            if fill.any():
                for ch in (0, 1, 2):
                    out[:, :, ch][fill] = np.roll(np.roll(out[:, :, ch], dy, axis=0), dx, axis=1)[fill]
                mask_cov[fill] = 1.0
                empty = mask_cov < 0.5

    # 2. Rasterize Shoes into 2 crisp, clean athletic-shoe material zones (zero noisy luminance speckles):
    #    - Cyan    (0, 255, 255): Primary shoe upper / vamp / toe box / side quarters
    #    - Magenta (255, 0, 255): Secondary material — outsole/midsole, heel counter, ankle collar, and tongue/laces
    # Compute left & right shoe centers in X/Y so geometric panels are symmetric across both shoes
    l_shoe_xs = [p.x for t in shoe_tris for p in t[3:6] if p.x > 0.0]
    r_shoe_xs = [p.x for t in shoe_tris for p in t[3:6] if p.x < 0.0]
    l_cx = float(np.median(l_shoe_xs)) if l_shoe_xs else 0.10
    r_cx = float(np.median(r_shoe_xs)) if r_shoe_xs else -0.10
    shoe_ys = [p.y for t in shoe_tris for p in t[3:6]]
    y_toe = float(np.percentile(shoe_ys, 3))
    y_heel = float(np.percentile(shoe_ys, 97))
    y_len = max(0.15, y_heel - y_toe)
    shoe_cov = np.zeros((h, w), dtype=np.float32)

    for u0, u1, u2, p0, p1, p2, n0, n1, n2 in shoe_tris:
        x0, y0 = u0.x * w, u0.y * h
        x1, y1 = u1.x * w, u1.y * h
        x2, y2 = u2.x * w, u2.y * h
        minx = max(0, int(min(x0, x1, x2)) - 1)
        maxx = min(w - 1, int(max(x0, x1, x2)) + 1)
        miny = max(0, int(min(y0, y1, y2)) - 1)
        maxy = min(h - 1, int(max(y0, y1, y2)) + 1)
        if maxx < minx or maxy < miny:
            continue
        yy, xx = np.mgrid[miny:maxy + 1, minx:maxx + 1]
        px_x, px_y = xx + 0.5, yy + 0.5
        denom = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2)
        if abs(denom) < 1e-6:
            continue
        a = ((y1 - y2) * (px_x - x2) + (x2 - x1) * (px_y - y2)) / denom
        b = ((y2 - y0) * (px_x - x2) + (x0 - x2) * (px_y - y2)) / denom
        c_bary = 1.0 - a - b
        inside = (a >= -0.05) & (b >= -0.05) & (c_bary >= -0.05)
        if not inside.any():
            continue

        px_3d = a * p0.x + b * p1.x + c_bary * p2.x
        py_3d = a * p0.y + b * p1.y + c_bary * p2.y
        pz_3d = a * p0.z + b * p1.z + c_bary * p2.z

        # Stop cleanly at the shoe collar (z <= 0.114m; exclude white sock/knickers above shoe!)
        in_shoe = inside & (pz_3d <= 0.114)
        if not in_shoe.any():
            continue

        # Normalized longitudinal position t_y: 0 = toe tip, 1 = back of heel
        t_y = (py_3d - y_toe) / y_len
        shoe_cx = np.where(px_3d >= 0.0, l_cx, r_cx)
        dx_local = np.abs(px_3d - shoe_cx)

        # Clean 2-material athletic fencing shoe paneling:
        #  1. Outsole & contoured midsole (z < 0.025m, rising slightly at toe bumper & heel)
        sole_h = 0.024 + 0.008 * np.clip((0.12 - t_y) / 0.12, 0.0, 1.0) + 0.006 * np.clip((t_y - 0.78) / 0.22, 0.0, 1.0)
        is_sole = pz_3d < sole_h
        #  2. Molded heel counter wrap (back 28% of shoe, curved up toward ankle)
        is_heel = (t_y > 0.72) & (pz_3d < 0.088)
        #  3. Ankle collar rim (top band of shoe opening)
        is_collar = (pz_3d > 0.094) & (t_y > 0.42)
        #  4. Central tongue / laces strip along top of instep
        is_laces = (dx_local < 0.021) & (t_y > 0.24) & (t_y < 0.68) & (pz_3d > 0.048)

        #  5. Model-specific side decal / stripes matching the sculpted shoe artwork:
        is_side_accent = np.zeros_like(is_sole)
        if name in ("male_3d", "male_cel"):
            # Angled parallelogram side mesh/decal panel on mid-quarter of male shoes
            diag = t_y + 2.35 * (pz_3d - 0.025)
            top_edge = 0.052 + 0.075 * np.clip(t_y - 0.30, 0.0, 0.45)
            is_side_accent = (
                (dx_local > 0.020)
                & (pz_3d >= sole_h)
                & (pz_3d <= top_edge)
                & (diag >= 0.44)
                & (diag <= 0.70)
            )
        elif name == "female_cel":
            # Exact dual diagonal grey stripes on the side of female_cel shoes (3x3 smoothed lum for zero speckle)
            sub_alb = albedo[miny:maxy + 1, minx:maxx + 1]
            sub_lum = 0.299 * sub_alb[:, :, 0] + 0.587 * sub_alb[:, :, 1] + 0.114 * sub_alb[:, :, 2]
            lp = np.pad(sub_lum, 1, mode="edge")
            smooth_lum = (
                lp[:-2, :-2] + lp[:-2, 1:-1] + lp[:-2, 2:]
                + lp[1:-1, :-2] + lp[1:-1, 1:-1] + lp[1:-1, 2:]
                + lp[2:, :-2] + lp[2:, 1:-1] + lp[2:, 2:]
            ) / 9.0
            top_edge = 0.056 + 0.090 * np.clip(t_y - 0.24, 0.0, 0.50)
            is_side_accent = (
                (dx_local > 0.020)
                & (t_y >= 0.26)
                & (t_y <= 0.76)
                & (pz_3d >= sole_h + 0.002)
                & (pz_3d <= top_edge)
                & (smooth_lum < 0.74)
            )

        is_mat2 = is_sole | is_heel | is_collar | is_laces | is_side_accent

        sub_out = out[miny:maxy + 1, minx:maxx + 1]
        sub_sc = shoe_cov[miny:maxy + 1, minx:maxx + 1]
        m1 = in_shoe & (~is_mat2)
        m2 = in_shoe & is_mat2
        # Cyan (0, 1, 1)
        sub_out[m1, 0] = 0.0
        sub_out[m1, 1] = 1.0
        sub_out[m1, 2] = 1.0
        # Magenta (1, 0, 1)
        sub_out[m2, 0] = 1.0
        sub_out[m2, 1] = 0.0
        sub_out[m2, 2] = 1.0
        sub_sc[in_shoe] = 1.0

    # Dilate shoe map by 3 px for clean UV seam safety
    for _ in range(3):
        empty = (shoe_cov < 0.5) & (mask_cov < 0.5)
        for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            c_shift = np.roll(np.roll(shoe_cov, dy, axis=0), dx, axis=1)
            fill = empty & (c_shift > 0.5)
            if fill.any():
                for ch in (0, 1, 2):
                    out[:, :, ch][fill] = np.roll(np.roll(out[:, :, ch], dy, axis=0), dx, axis=1)[fill]
                shoe_cov[fill] = 1.0
                empty = (shoe_cov < 0.5) & (mask_cov < 0.5)

    out_path = os.path.join(OUT_DIR, f"fencer_{name}_v2_custom_map.png")
    out_img = bpy.data.images.new("custom_map", width=w, height=h, alpha=False)
    out_img.colorspace_settings.name = "Non-Color"
    out_img.pixels[:] = out.ravel()
    out_img.filepath_raw = out_path
    out_img.file_format = "PNG"
    bpy.context.scene.render.image_settings.color_mode = "RGB"
    bpy.context.scene.render.image_settings.color_depth = "8"
    out_img.save()
    print(f"[{name}] Saved {out_path} | mask_texels={int((mask_cov > 0.5).sum())} | shoe_texels={int((shoe_cov > 0.5).sum())}")

    # Render a 3D preview (mask front + shoes) using Emission so exact flat map colors are visible!
    os.makedirs(PREVIEW_DIR, exist_ok=True)
    pimg = bpy.data.images.load(out_path)
    pimg.colorspace_settings.name = "sRGB"
    mat = bpy.data.materials.new("PreviewFlat")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    tex_node = nt.nodes.new("ShaderNodeTexImage")
    tex_node.image = pimg
    emit_node = nt.nodes.new("ShaderNodeEmission")
    out_node = nt.nodes.new("ShaderNodeOutputMaterial")
    nt.links.new(tex_node.outputs["Color"], emit_node.inputs["Color"])
    nt.links.new(emit_node.outputs["Emission"], out_node.inputs["Surface"])
    mesh_obj.data.materials.clear()
    mesh_obj.data.materials.append(mat)

    scene = bpy.context.scene
    scene.render.engine = "BLENDER_EEVEE"
    scene.render.resolution_x = 512
    scene.render.resolution_y = 512
    scene.view_settings.view_transform = "Standard"
    world = bpy.data.worlds.new("W")
    scene.world = world
    world.use_nodes = True
    bg = world.node_tree.nodes.get("Background")
    if bg:
        bg.inputs[0].default_value = (0.08, 0.09, 0.13, 1.0)
        bg.inputs[1].default_value = 1.0

    cam_data = bpy.data.cameras.new("Cam")
    cam_obj = bpy.data.objects.new("Cam", cam_data)
    scene.collection.objects.link(cam_obj)
    scene.camera = cam_obj

    # Mask front shot
    cam_data.lens = 75
    target = Vector((0.0, -0.06, 1.63))
    cam_pos = Vector((0.0, -0.58, 1.64))
    cam_obj.location = cam_pos
    cam_obj.rotation_euler = (target - cam_pos).to_track_quat("-Z", "Y").to_euler()
    scene.render.filepath = os.path.join(PREVIEW_DIR, f"custom_map_{name}_mask.png")
    bpy.ops.render.render(write_still=True)

    # Shoes 3/4 shot
    cam_data.lens = 65
    target = Vector((0.0, 0.0, 0.06))
    cam_pos = Vector((-0.38, -0.55, 0.22))
    cam_obj.location = cam_pos
    cam_obj.rotation_euler = (target - cam_pos).to_track_quat("-Z", "Y").to_euler()
    scene.render.filepath = os.path.join(PREVIEW_DIR, f"custom_map_{name}_shoes.png")
    bpy.ops.render.render(write_still=True)


for name, glb_path in MODELS:
    rasterize_custom_map(name, glb_path)
