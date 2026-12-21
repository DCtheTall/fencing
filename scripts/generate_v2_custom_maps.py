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
import bmesh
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

    # Identify shoe-only vs leg-merged components (zero sock bleed!)
    bm_topo = bmesh.new()
    bm_topo.from_mesh(mesh_obj.data)
    bmesh.ops.remove_doubles(bm_topo, verts=bm_topo.verts, dist=1e-4)
    bm_topo.verts.ensure_lookup_table()
    comp_max_z_by_pos = {}
    visited_v = set()
    for bv in bm_topo.verts:
        if bv.index in visited_v:
            continue
        st = [bv]
        comp = []
        while st:
            cur = st.pop()
            if cur.index in visited_v:
                continue
            visited_v.add(cur.index)
            comp.append(cur)
            for e in cur.link_edges:
                ov = e.other_vert(cur)
                if ov.index not in visited_v:
                    st.append(ov)
        c_max_z = max((mw @ p.co).z for p in comp)
        for p in comp:
            wp = mw @ p.co
            comp_max_z_by_pos[(round(wp.x, 4), round(wp.y, 4), round(wp.z, 4))] = c_max_z
    bm_topo.free()

    # Measure exact left & right ankle cylinder centers & radii from lower sock (z in 0.16..0.22)
    ankle_info = {}
    for side_sign in (-1.0, 1.0):
        apts = [v for v in verts_w if v.x * side_sign > 0.02 and 0.16 <= v.z <= 0.22]
        if apts:
            acx = float(np.median([p.x for p in apts]))
            acy = float(np.median([p.y for p in apts]))
            ar = float(np.percentile([math.hypot(p.x - acx, p.y - acy) for p in apts], 85))
            ankle_info[side_sign] = (acx, acy, ar)
        else:
            ankle_info[side_sign] = (side_sign * 0.14, 0.055, 0.038)

    # 1. Identify front-of-mask triangles via 3D topological flood-fill from the front-center
    #    bounded by the closed jet-black rubber perimeter seal in the Tripo white-mesh texture!
    #    This guarantees 100% flush coverage right up to the seal with ZERO gap and ZERO bleed past it.
    import glob as _glob
    tripo_matches = _glob.glob(f"/Users/dylan/fencing/assets/v2/3d/tripo_2color/{name}/**/*.jpg", recursive=True)
    tripo_img = bpy.data.images.load(tripo_matches[0])
    tripo_img.colorspace_settings.name = "Non-Color"
    tripo_arr = np.array(tripo_img.pixels[:], dtype=np.float32).reshape((h, w, 4))
    tripo_lum_map = 0.299 * tripo_arr[:, :, 0] + 0.587 * tripo_arr[:, :, 1] + 0.114 * tripo_arr[:, :, 2]
    # 3x3 smoothed tripo_lum so wire-mesh perforations stay bright (~0.55) while solid rubber seal stays dark (<0.22)
    tp3 = np.pad(tripo_lum_map, 1, mode="edge")
    tripo_lum3 = (
        tp3[:-2, :-2] + tp3[:-2, 1:-1] + tp3[:-2, 2:]
        + tp3[1:-1, :-2] + tp3[1:-1, 1:-1] + tp3[1:-1, 2:]
        + tp3[2:, :-2] + tp3[2:, 1:-1] + tp3[2:, 2:]
    ) / 9.0

    # Build welded face adjacency for the head/mask region (z > 1.48)
    bm_mask = bmesh.new()
    bm_mask.from_mesh(mesh_obj.data)
    bm_mask.faces.ensure_lookup_table()
    # Map rounded world vertex coords -> incident face indices (bridges UV-seam splits cleanly!)
    vpos_to_faces = {}
    poly_is_bright_front = {}
    seed_face = None
    best_seed_y = 999.0
    for fi, poly in enumerate(mesh_obj.data.polygons):
        c = mw @ poly.center
        if c.z < 1.48:
            continue
        uvs = [uv_layer[li].uv for li in poly.loop_indices]
        cu = sum(uv.x for uv in uvs) / len(uvs)
        cv = sum(uv.y for uv in uvs) / len(uvs)
        ix = max(0, min(w - 1, int(cu * w)))
        iy = max(0, min(h - 1, int(cv * h)))
        tl3 = float(tripo_lum3[iy, ix])
        ol = 0.299 * albedo[iy, ix, 0] + 0.587 * albedo[iy, ix, 1] + 0.114 * albedo[iy, ix, 2]
        # Eligible front wire-mesh face: originally dark wire mesh (ol < 0.44) AND painted white in Tripo (tl3 >= 0.28)
        if ol < 0.44 and tl3 >= 0.28 and c.y < -0.015:
            poly_is_bright_front[fi] = True
            for vi in poly.vertices:
                wp = verts_w[vi]
                key = (round(wp.x, 4), round(wp.y, 4), round(wp.z, 4))
                vpos_to_faces.setdefault(key, []).append(fi)
            if abs(c.x) < 0.03 and 1.58 <= c.z <= 1.68 and c.y < best_seed_y:
                best_seed_y = c.y
                seed_face = fi
    bm_mask.free()

    front_mask_faces = set()
    if seed_face is not None:
        stack = [seed_face]
        front_mask_faces.add(seed_face)
        while stack:
            fi = stack.pop()
            poly = mesh_obj.data.polygons[fi]
            for vi in poly.vertices:
                wp = verts_w[vi]
                key = (round(wp.x, 4), round(wp.y, 4), round(wp.z, 4))
                for nb in vpos_to_faces.get(key, ()):
                    if nb not in front_mask_faces:
                        front_mask_faces.add(nb)
                        stack.append(nb)
    print(f"[{name}] Flood-filled front wire-mesh faces inside rubber seal: {len(front_mask_faces)}")

    mask_tris = []
    mask_pts = []
    shoe_tris = []
    shoe_lums = []

    for fi, poly in enumerate(mesh_obj.data.polygons):
        c = mw @ poly.center
        uvs = [uv_layer[li].uv for li in poly.loop_indices]
        cu = sum(uv.x for uv in uvs) / len(uvs)
        cv = sum(uv.y for uv in uvs) / len(uvs)
        ix = max(0, min(w - 1, int(cu * w)))
        iy = max(0, min(h - 1, int(cv * h)))
        rgb = albedo[iy, ix, :3]
        lum = 0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2]

        if fi in front_mask_faces:
            v_indices = list(poly.vertices)
            if len(uvs) >= 3:
                for k in range(1, len(uvs) - 1):
                    i0, i1, i2 = v_indices[0], v_indices[k], v_indices[k + 1]
                    mask_tris.append((uvs[0], uvs[k], uvs[k + 1], verts_w[i0], verts_w[i1], verts_w[i2]))
                for vi in v_indices:
                    mask_pts.append(verts_w[vi])

        # Shoes: z <= 0.138m, strictly excluding the vertical sock ankle tube!
        if c.z <= 0.138:
            v0w = verts_w[poly.vertices[0]]
            c_max_z = comp_max_z_by_pos.get((round(v0w.x, 4), round(v0w.y, 4), round(v0w.z, 4)), 1.0)
            if c_max_z >= 0.16:
                side_sign = 1.0 if c.x >= 0.0 else -1.0
                acx, acy, ar = ankle_info[side_sign]
                r_ank = math.hypot(c.x - acx, c.y - acy)
                # Exclude vertical sock tube rising out of the collar (keep outer shoe collar, Achilles tab & front tongue)
                if c.z > 0.074 and r_ank < ar + 0.002 and c.y > acy - 0.028 and c.y < acy + 0.034:
                    continue
                if c.z > 0.128:
                    continue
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

    # 2. Rasterize Shoes into 2 crisp, model-and-texture-faithful athletic-shoe material zones:
    #    - Cyan    (0, 255, 255): Primary shoe upper / vamp / toe box / heel counter / tongue
    #    - Magenta (255, 0, 255): Secondary detail — sculpted outsole, full lace bed, and real side panel/stripes
    l_shoe_xs = [p.x for t in shoe_tris for p in t[3:6] if p.x > 0.0]
    r_shoe_xs = [p.x for t in shoe_tris for p in t[3:6] if p.x < 0.0]
    l_cx = float(np.median(l_shoe_xs)) if l_shoe_xs else 0.14
    r_cx = float(np.median(r_shoe_xs)) if r_shoe_xs else -0.14
    shoe_ys = [p.y for t in shoe_tris for p in t[3:6]]
    y_toe = float(np.percentile(shoe_ys, 2))
    y_heel = float(np.percentile(shoe_ys, 98))
    y_len = max(0.15, y_heel - y_toe)

    alb_lum = 0.299 * albedo[:, :, 0] + 0.587 * albedo[:, :, 1] + 0.114 * albedo[:, :, 2]
    # 5x5 box-smoothed luminance for clean, speckle-free texture panel detection
    lp = np.pad(alb_lum, 2, mode="edge")
    smooth_lum_full = np.zeros_like(alb_lum)
    for dy in range(5):
        for dx in range(5):
            smooth_lum_full += lp[dy:dy + h, dx:dx + w]
    smooth_lum_full /= 25.0
    # High-frequency texture weave energy (for detecting woven mesh side panels on Male 3D & Female 3D!)
    tex_detail = np.abs(alb_lum - smooth_lum_full)
    dp = np.pad(tex_detail, 3, mode="edge")
    weave_energy = np.zeros_like(alb_lum)
    for dy in range(0, 7, 2):
        for dx in range(0, 7, 2):
            weave_energy += dp[dy:dy + h, dx:dx + w]
    weave_energy /= 16.0

    shoe_cov = np.zeros((h, w), dtype=np.float32)
    shoe_sec = np.zeros((h, w), dtype=np.float32)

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
        nx_3d = a * n0.x + b * n1.x + c_bary * n2.x
        nz_3d = a * n0.z + b * n1.z + c_bary * n2.z
        in_shoe = inside & (pz_3d <= 0.136)
        if not in_shoe.any():
            continue

        t_y = (py_3d - y_toe) / y_len
        shoe_cx = np.where(px_3d >= 0.0, l_cx, r_cx)
        dx_local = np.abs(px_3d - shoe_cx)

        # 1. Sculpted outsole rim (follows the actual lower sole groove & toe bumper, NO arbitrary heel cut!)
        sole_h = 0.022 + 0.009 * np.clip((0.11 - t_y) / 0.11, 0.0, 1.0) + 0.005 * np.clip((t_y - 0.84) / 0.16, 0.0, 1.0)
        is_sole = (pz_3d < sole_h) | (nz_3d < -0.25)

        # 2. Full sculpted lace bed along the top of the instep (solid 3D lace cords, smooth tongue peak stays primary!)
        lace_y0 = 0.21 if name in ("male_3d", "female_3d", "male_cel") else 0.26
        lace_y1 = 0.62 if name in ("male_3d", "female_3d") else 0.59
        lace_hw = 0.016 + 0.010 * np.clip((t_y - lace_y0) / max(0.05, lace_y1 - lace_y0), 0.0, 1.0)
        is_laces = (dx_local < lace_hw) & (t_y >= lace_y0) & (t_y <= lace_y1) & (pz_3d > 0.044)

        # 3. Model-and-texture-driven side panel / stripes (actual sculpted mesh/texture boundaries!)
        sub_slum = smooth_lum_full[miny:maxy + 1, minx:maxx + 1]
        sub_weave = weave_energy[miny:maxy + 1, minx:maxx + 1]
        is_side_accent = np.zeros_like(is_sole)
        if name == "female_cel":
            # Exact dual diagonal stripes from her actual albedo texture on both sides
            top_edge = 0.052 + 0.072 * np.clip(t_y - 0.24, 0.0, 0.48)
            is_side_accent = (
                (np.abs(nx_3d) > 0.40)
                & (t_y >= 0.27)
                & (t_y <= 0.74)
                & (pz_3d >= sole_h + 0.001)
                & (pz_3d <= top_edge)
                & (sub_slum < 0.745)
            )
        elif name == "male_3d":
            # Exact woven-mesh midfoot trapezoid panel from his actual texture (crisp seam-to-seam)
            diag_m = t_y + 2.15 * (pz_3d - 0.022)
            top_edge = 0.052 + 0.045 * np.clip((t_y - 0.34) / 0.34, 0.0, 1.0)
            in_panel_win = (
                (np.abs(nx_3d) > 0.50)
                & (pz_3d >= sole_h + 0.001)
                & (pz_3d <= top_edge)
                & (diag_m >= 0.44)
                & (diag_m <= 0.74)
            )
            is_side_accent = in_panel_win & ((sub_slum < 0.775) | (sub_weave > 0.018))
        elif name == "male_cel":
            # Clean sculpted parallelogram side decal bounded by the actual recessed 3D groove
            diag_mc = t_y + 2.15 * (pz_3d - 0.022)
            top_edge = 0.054 + 0.055 * np.clip((t_y - 0.32) / 0.38, 0.0, 1.0)
            is_side_accent = (
                (np.abs(nx_3d) > 0.45)
                & (pz_3d >= sole_h + 0.001)
                & (pz_3d <= top_edge)
                & (diag_mc >= 0.46)
                & (diag_mc <= 0.76)
            )
        elif name == "female_3d":
            # Subtle perforated midfoot quarter panel bounded by the diagonal stitched seam
            diag_f = t_y + 1.85 * (pz_3d - 0.022)
            top_edge = 0.056 + 0.058 * np.clip((t_y - 0.30) / 0.40, 0.0, 1.0)
            in_panel_win = (
                (np.abs(nx_3d) > 0.45)
                & (pz_3d >= sole_h + 0.001)
                & (pz_3d <= top_edge)
                & (diag_f >= 0.42)
                & (diag_f <= 0.78)
            )
            is_side_accent = in_panel_win & ((sub_slum < 0.785) | (sub_weave > 0.012))

        is_mat2 = is_sole | is_laces | is_side_accent

        sub_sc = shoe_cov[miny:maxy + 1, minx:maxx + 1]
        sub_sec = shoe_sec[miny:maxy + 1, minx:maxx + 1]
        sub_sc[in_shoe] = 1.0
        sub_sec[in_shoe & is_mat2] = 1.0

    # Morphological closing (2px dilate -> 2px erode) on shoe_sec to close any micro-pinholes inside textured mesh panels
    sec_mask = shoe_sec > 0.5
    for _ in range(2):
        sec_mask = sec_mask | np.roll(sec_mask, 1, axis=0) | np.roll(sec_mask, -1, axis=0) | np.roll(sec_mask, 1, axis=1) | np.roll(sec_mask, -1, axis=1)
    for _ in range(2):
        sec_mask = sec_mask & np.roll(sec_mask, 1, axis=0) & np.roll(sec_mask, -1, axis=0) & np.roll(sec_mask, 1, axis=1) & np.roll(sec_mask, -1, axis=1)
    m_shoe = shoe_cov > 0.5
    m1_all = m_shoe & (~sec_mask)
    m2_all = m_shoe & sec_mask
    # Cyan (0, 1, 1) = Primary upper
    out[m1_all, 0] = 0.0
    out[m1_all, 1] = 1.0
    out[m1_all, 2] = 1.0
    # Magenta (1, 0, 1) = Secondary detail
    out[m2_all, 0] = 1.0
    out[m2_all, 1] = 0.0
    out[m2_all, 2] = 1.0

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
