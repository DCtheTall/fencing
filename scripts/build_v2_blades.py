"""
Build millimeter-accurate FIE v2 fencing blades in Blender and export GLBs + verification renders:
  - web/public/models/v2/blade_epee_v2.glb       (90.0 cm, triangular concave V-fluted + electric barrel tip)
  - web/public/models/v2/blade_foil_red_v2.glb   (90.0 cm, rectangular chamfered + 15.0 cm Olympic Red tape + bare tip button)
  - web/public/models/v2/blade_foil_green_v2.glb (90.0 cm, rectangular chamfered + 15.0 cm Olympic Green tape + bare tip button)
  - web/public/models/v2/blade_sabre_v2.glb      (88.0 cm, Y/T-section fluted + folded rounded safety tip)

Coordinate convention (matches web/public/models/weapon_epee.glb):
  - Blender +X = blade length (forte base at x = 0.0 -> tip at x = +0.90m / +0.88m)
  - Blender +Z = UP (glTF +Y up on export):
      * Epee: V-groove opens +Z, pointed keel faces -Z
      * Foil: wider flat face normal +-Z, narrower edges +-Y
      * Sabre: wider flat top spine at +Z, cutting edge at -Z
  - Blender +-Y = Left / Right
"""

import bpy
import bmesh
import math
import os
import sys
from mathutils import Vector, Matrix

OUT_DIR = "/Users/dylan/fencing/web/public/models/v2"
TEX_DIR = "/Users/dylan/fencing/assets/v2/3d/blade_textures"
RENDER_DIR = "/Users/dylan/.gemini/antigravity/brain/2769edf4-5f70-4e9d-b4a7-cd5a1e8dea84"
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(TEX_DIR, exist_ok=True)


def clear_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)


def make_brushed_steel_textures():
    """
    Generate high-res (2048x512) UNLIT procedural PBR textures via numpy:
      - maraging_steel_albedo.png      (flat unlit satin maraging steel with subtle longitudinal brushed grain)
      - foil_blade_red_albedo.png      (unlit steel + realistic spiral-wrapped woven cloth Olympic Red FIE m.13.1 tape)
      - foil_blade_green_albedo.png    (unlit steel + realistic spiral-wrapped woven cloth Olympic Green FIE m.13.1 tape)
      - blade_steel_spec.jpg           (grayscale specular highlight map for bare steel blades)
      - blade_foil_spec.jpg            (grayscale specular highlight map: bright grained steel + matte woven tape)
    Zero baked lighting gradients — pure surface albedo & specular micro-variation.
    """
    import numpy as np

    W, H = 2048, 512
    rng = np.random.default_rng(1337)

    # ---- 1. Subtle unlit longitudinal brushed maraging-steel grain ----
    # Generate 2D noise stretched heavily along U (blade length) for realistic directional brushed metal
    coarse_u = rng.normal(0.0, 1.0, (H, 32)).astype(np.float32)
    # Upsample horizontally via linear interpolation along U
    xs_coarse = np.linspace(0, 31, W, dtype=np.float32)
    idx0 = np.floor(xs_coarse).astype(np.int32)
    idx1 = np.minimum(idx0 + 1, 31)
    frac = (xs_coarse - idx0)[None, :]
    long_streaks = coarse_u[:, idx0] * (1.0 - frac) + coarse_u[:, idx1] * frac

    # Vertical 1D slight smoothing so streaks have realistic ~1.5-2px metal brush hairlines
    long_streaks = (
        0.22 * np.roll(long_streaks, -1, axis=0)
        + 0.56 * long_streaks
        + 0.22 * np.roll(long_streaks, 1, axis=0)
    )

    # Medium-frequency brushed grain along U
    med_u = rng.normal(0.0, 1.0, (H, 128)).astype(np.float32)
    xs_med = np.linspace(0, 127, W, dtype=np.float32)
    m0 = np.floor(xs_med).astype(np.int32)
    m1 = np.minimum(m0 + 1, 127)
    mfrac = (xs_med - m0)[None, :]
    med_streaks = med_u[:, m0] * (1.0 - mfrac) + med_u[:, m1] * mfrac

    # Fine isotropic forged-steel micro-speckle (very subtle!)
    micro = rng.normal(0.0, 1.0, (H, W)).astype(np.float32)

    # Combine into subtle zero-mean unlit steel grain (-0.045 .. +0.045)
    steel_grain = 0.022 * long_streaks + 0.011 * med_streaks + 0.006 * micro
    steel_grain = np.clip(steel_grain, -0.055, 0.055)

    # Neutral cool satin maraging steel base (NO lighting gradient!)
    steel_rgb = np.empty((H, W, 3), dtype=np.float32)
    steel_rgb[..., 0] = np.clip(0.765 + steel_grain, 0.0, 1.0)
    steel_rgb[..., 1] = np.clip(0.775 + steel_grain, 0.0, 1.0)
    steel_rgb[..., 2] = np.clip(0.792 + steel_grain * 0.95, 0.0, 1.0)

    # Specular highlight map for bare steel (bright brushed-steel reflectivity with grain shimmer)
    steel_spec = np.clip(0.84 + steel_grain * 1.65, 0.68, 0.96)

    # ---- 2. Realistic spiral-wrapped woven FIE m.13.1 Foil Tape ----
    u_grid = np.linspace(0.0, 1.0, W, dtype=np.float32)[None, :]
    v_grid = np.linspace(0.0, 1.0, H, dtype=np.float32)[:, None]

    # Tape zone: U in [0.8283 .. 0.9950] (= exact 15.0 cm of 90.0 cm blade)
    tape_mask = (u_grid >= 0.8283) & (u_grid <= 0.9950)
    # Local coordinate along the 15 cm taped section [0..1]
    u_tape = np.clip((u_grid - 0.8283) / (0.9950 - 0.8283), 0.0, 1.0)

    # Helical spiral wrap: ~18 overlapping turns across 15 cm (~8.3 mm pitch per turn!)
    turns = 18.0
    phase = (u_tape * turns + v_grid * 1.0) % 1.0
    # Crisp subtle overlap seam line at phase near 0.0 / 1.0 (where upper tape edge laps over previous turn)
    seam_edge = np.exp(-((np.minimum(phase, 1.0 - phase)) / 0.042) ** 2)
    # Subtle micro-step brightness across each tape ribbon width (unlit slight surface thickness variation)
    ribbon_profile = 0.018 * (phase - 0.5) - 0.065 * seam_edge

    # Fine woven cloth/athletic tape cross-weave aligned with spiral wrap angle
    s_coord = u_tape * 340.0 + v_grid * 18.0
    t_coord = -u_tape * 28.0 + v_grid * 145.0
    warp = np.sin(s_coord * 2.0 * math.pi)
    weft = np.sin(t_coord * 2.0 * math.pi)
    cloth_weave = 0.018 * (0.55 * warp + 0.45 * weft) + 0.010 * (warp * weft)

    # Subtle fabric fiber irregularity + starting cuff double-wrap band at u_tape < 0.045
    cuff_edge = np.exp(-((u_tape - 0.045) / 0.008) ** 2) * 0.055
    tape_noise = 0.014 * micro + cloth_weave + ribbon_profile - cuff_edge

    def build_foil_atlas(base_rgb):
        atlas = steel_rgb.copy()
        for c in range(3):
            chan = np.clip(base_rgb[c] + tape_noise * (1.0 if c == np.argmax(base_rgb) else 0.55), 0.0, 1.0)
            atlas[..., c] = np.where(tape_mask, chan, steel_rgb[..., c])
        return atlas

    # Authentic deep Olympic Crimson Red & Olympic Kelly/Forest Green cloth tape (matte, rich, non-neon)
    foil_red_rgb = build_foil_atlas((0.71, 0.105, 0.115))
    foil_green_rgb = build_foil_atlas((0.085, 0.49, 0.165))

    # Foil specular map: bright grained steel + matte woven cloth tape (0.14..0.22)
    tape_spec = np.clip(0.17 + cloth_weave * 0.8 - seam_edge * 0.04, 0.10, 0.24)
    foil_spec = np.where(tape_mask, tape_spec, steel_spec)

    def save_rgb_png(name, rgb_arr, out_dir=TEX_DIR, ext="png"):
        h, w, _ = rgb_arr.shape
        rgba = np.ones((h, w, 4), dtype=np.float32)
        rgba[..., :3] = rgb_arr
        img = bpy.data.images.new(name, width=w, height=h, alpha=False)
        img.pixels.foreach_set(rgba.ravel())
        path = os.path.join(out_dir, f"{name}.{ext}")
        img.filepath_raw = path
        img.file_format = "JPEG" if ext == "jpg" else "PNG"
        img.save()
        return path

    steel_albedo = save_rgb_png("maraging_steel_albedo", steel_rgb)
    red_foil_albedo = save_rgb_png("foil_blade_red_albedo", foil_red_rgb)
    green_foil_albedo = save_rgb_png("foil_blade_green_albedo", foil_green_rgb)

    # Save matching grayscale specular maps in web/public/models/v2/ for WebGPU specular binding!
    save_rgb_png("blade_steel_v2_spec", np.repeat(steel_spec[..., None], 3, axis=2), out_dir=OUT_DIR, ext="jpg")
    save_rgb_png("blade_foil_v2_spec", np.repeat(foil_spec[..., None], 3, axis=2), out_dir=OUT_DIR, ext="jpg")

    return steel_albedo, red_foil_albedo, green_foil_albedo


def make_pbr_material(name, tex_path, metallic=0.92, roughness=0.26):
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Metallic"].default_value = metallic
    bsdf.inputs["Roughness"].default_value = roughness
    tex = nt.nodes.new("ShaderNodeTexImage")
    img = bpy.data.images.load(tex_path)
    img.pack()
    tex.image = img
    nt.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


def loft_rings(bm, rings, uv_layer, u_vals, cap_start=True, cap_end=True, mat_indices=None):
    """Loft a list of closed 2D/3D vertex rings (all same length) into quads with UVs and end caps."""
    n_rings = len(rings)
    n_pts = len(rings[0])
    bm_rings = []
    for r_idx, ring in enumerate(rings):
        bm_rings.append([bm.verts.new(p) for p in ring])

    for i in range(n_rings - 1):
        r0 = bm_rings[i]
        r1 = bm_rings[i + 1]
        u0 = u_vals[i]
        u1 = u_vals[i + 1]
        m_idx = mat_indices[i] if mat_indices is not None else 0
        for j in range(n_pts):
            jn = (j + 1) % n_pts
            v0 = j / float(n_pts)
            v1 = (j + 1) / float(n_pts)
            try:
                f = bm.faces.new((r0[j], r1[j], r1[jn], r0[jn]))
                f.material_index = m_idx
                f.smooth = True
                f.loops[0][uv_layer].uv = (u0, v0)
                f.loops[1][uv_layer].uv = (u1, v0)
                f.loops[2][uv_layer].uv = (u1, v1)
                f.loops[3][uv_layer].uv = (u0, v1)
            except ValueError:
                pass

    if cap_start:
        try:
            f = bm.faces.new(list(reversed(bm_rings[0])))
            f.material_index = mat_indices[0] if mat_indices else 0
            f.smooth = False
            for loop in f.loops:
                co = loop.vert.co
                # Keep forte cap U near 0.02 (bare steel region) so Foil tape atlas never bleeds onto cap
                loop[uv_layer].uv = (0.02 + co.y * 0.8, 0.5 + co.z * 20.0)
        except ValueError:
            pass

    if cap_end:
        try:
            f = bm.faces.new(bm_rings[-1])
            f.material_index = mat_indices[-1] if mat_indices else 0
            f.smooth = False
            for loop in f.loops:
                co = loop.vert.co
                # Keep tip cap U near 0.998 (bare silver tip button region)
                loop[uv_layer].uv = (0.998, 0.5 + co.z * 20.0)
        except ValueError:
            pass


def finalize_blade_obj(name, bm, materials):
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    for m in materials:
        obj.data.materials.append(m)
    # Add subtle edge-split so crisp blade rims/keels stay razor-sharp while flutes & barrels stay smooth
    mod = obj.modifiers.new(name="EdgeSplit", type="EDGE_SPLIT")
    mod.split_angle = math.radians(38.0)
    bpy.context.view_layer.objects.active = obj
    obj.select_set(True)
    bpy.ops.object.modifier_apply(modifier="EdgeSplit")
    obj.select_set(False)
    return obj


# ==============================================================================
# 1. FIE EPEE BLADE (90.0 cm: concave triangular V-flute + stepped barrel tip)
# ==============================================================================
def build_epee_blade(steel_mat):
    """
    FIE Rule m.16 / m.19:
      - Total length: 0.900 m (shaft 0.000..0.878 m, barrel tip 0.878..0.900 m)
      - Triangular V-fluted cross-section: open U/V fuller groove facing +Z, keel apex at -Z
      - Forte width: 24.0 mm, forte height: 16.0 mm (tapers gracefully to 5.8 mm x 5.2 mm)
    """
    bm = bmesh.new()
    uv_layer = bm.loops.layers.uv.new("UVMap")

    # 24-point closed ring for V-fluted profile so it blends seamlessly into 24-point circular barrel tip!
    # Parameterize ring CCW around perimeter when viewed from +X (so normals point outward):
    # Points 0..7:   Concave U/V fuller trough across the top (+Z), going from -Y rim to +Y rim
    # Points 8..9:   Right top flat beveled rim (+Y, +Z)
    # Points 10..13: Right sloping outer sidewall down to bottom keel
    # Points 14..15: Rounded/beveled bottom keel apex (y=0, -Z)
    # Points 16..19: Left sloping outer sidewall up to left top rim
    # Points 20..23: Left top flat beveled rim (-Y, +Z)
    N = 24

    def epee_v_profile(w_half, z_top, z_bot, groove_depth):
        """Return N=24 (y, z) points ordered CCW in (Y, Z) plane."""
        rim_w = w_half * 0.20  # flat top rim width on each side
        inner_y = w_half - rim_w
        keel_w = w_half * 0.11  # crisp beveled keel bottom width
        pts = []
        # 1) Top concave U/V groove: 9 points from -inner_y to +inner_y (indices 0..8)
        for k in range(9):
            t = k / 8.0  # 0..1
            y = -inner_y + 2.0 * inner_y * t
            # Smooth U/V trough shape: deepest at center (t=0.5)
            u_norm = abs(2.0 * t - 1.0)  # 1 at rims, 0 at center
            depth = groove_depth * (1.0 - (u_norm ** 1.65))
            z = z_top - depth
            pts.append((y, z))
        # 2) Right top flat rim + outer chamfer (indices 9..10)
        pts.append((w_half * 0.96, z_top))
        pts.append((w_half, z_top - (z_top - z_bot) * 0.04))
        # 3) Right sloping outer sidewall (indices 11..13)
        for s in (0.30, 0.62, 0.90):
            y = w_half * (1.0 - s) + keel_w * s
            z = (z_top - (z_top - z_bot) * 0.04) * (1.0 - s) + (z_bot + (z_top - z_bot) * 0.03) * s
            pts.append((y, z))
        # 4) Bottom keel apex (indices 14..16)
        pts.append((keel_w * 0.55, z_bot))
        pts.append((0.0, z_bot - (z_top - z_bot) * 0.015))
        pts.append((-keel_w * 0.55, z_bot))
        # 5) Left sloping outer sidewall (indices 17..19)
        for s in (0.90, 0.62, 0.30):
            y = -(w_half * (1.0 - s) + keel_w * s)
            z = (z_top - (z_top - z_bot) * 0.04) * (1.0 - s) + (z_bot + (z_top - z_bot) * 0.03) * s
            pts.append((y, z))
        # 6) Left outer chamfer + top flat rim (indices 20..23 -> wait: let's match exactly N=24!)
        pts.append((-w_half, z_top - (z_top - z_bot) * 0.04))
        pts.append((-w_half * 0.96, z_top))
        pts.append((-w_half * 0.88, z_top))
        pts.append((-(inner_y + w_half * 0.88) * 0.5, z_top))
        assert len(pts) == N
        return pts

    def circle_profile(radius, z_offset=0.0):
        """Return N=24 points matching the exact same angular ordering as epee_v_profile."""
        pts = []
        # Start near top-left (~135 deg) and sweep clockwise in Y-Z to match epee_v_profile!
        # Let's match exact angular alignment by projecting epee_v_profile(1, 0.5, -0.5, 0.2) directions!
        ref = epee_v_profile(1.0, 0.5, -0.5, 0.15)
        for ry, rz in ref:
            ang = math.atan2(rz, ry)
            pts.append((radius * math.cos(ang), z_offset + radius * math.sin(ang)))
        return pts

    rings = []
    u_vals = []

    # Shaft stations from x = 0.000 to x = 0.876 m
    n_shaft = 44
    for i in range(n_shaft + 1):
        t = i / float(n_shaft)
        x = t * 0.876
        # Realistic FIE maraging-steel taper (stiff forte, graceful taper to slender foible)
        taper = (1.0 - t) ** 0.72
        w_half = 0.0029 + (0.0120 - 0.0029) * taper
        z_top = 0.0024 + (0.0065 - 0.0024) * taper
        z_bot = -(0.0028 + (0.0095 - 0.0028) * taper)
        # Concave V-groove stays deep through forte/middle, fades cleanly right before barrel collar
        groove_fade = 1.0 - max(0.0, (t - 0.92) / 0.08) ** 2
        groove_depth = (0.0014 + (0.0076 - 0.0014) * taper) * groove_fade
        prof = epee_v_profile(w_half, z_top, z_bot, groove_depth)
        rings.append([Vector((x, y, z)) for (y, z) in prof])
        u_vals.append(x / 0.900)

    # Blend into cylindrical stepped electric barrel tip (x = 0.878 .. 0.900 m)
    # Real FIE epee barrel: Ø 7.8 mm collar/barrel, slight step/groove, Ø 7.0 mm moving point button
    barrel_stations = [
        (0.8785, 0.0033, 0.0),   # transition neck
        (0.8805, 0.0039, 0.0),   # conical flare to barrel
        (0.8815, 0.0040, 0.0),   # barrel body start
        (0.8910, 0.0040, 0.0),   # barrel body end
        (0.8920, 0.0036, 0.0),   # recessed step groove
        (0.8935, 0.0036, 0.0),   # step groove end
        (0.8942, 0.00375, 0.0),  # tip button collar
        (0.8988, 0.00375, 0.0),  # tip button front edge
        (0.9000, 0.0031, 0.0),   # chamfered flat tip face
    ]
    for x, rad, zoff in barrel_stations:
        prof = circle_profile(rad, zoff)
        rings.append([Vector((x, y, z)) for (y, z) in prof])
        u_vals.append(x / 0.900)

    loft_rings(bm, rings, uv_layer, u_vals, cap_start=True, cap_end=True)
    return finalize_blade_obj("Blade_Epee_V2", bm, [steel_mat])


# ==============================================================================
# 2. FIE FOIL BLADE (90.0 cm: chamfered rectangle + 15.0 cm tape + bare button)
# ==============================================================================
def build_foil_blade(foil_mat, name="Blade_Foil_V2"):
    """
    FIE Rule m.8 / m.13.1 (single material + single UV atlas for WebGPU glbLoader.ts):
      - Total length: 0.900 m
      - Rectangular chamfered cross-section: 12.5 mm wide (Y) x 8.2 mm tall (Z) at forte,
        tapering cleanly to 4.4 mm x 3.8 mm at foible
      - FIE m.13.1 insulating tape: exact 15.0 cm (x = 0.7455 .. 0.8955 m) with +0.35 mm physical wrap thickness
      - Bare brushed-steel moving tip button: final 4.5 mm (x = 0.8955 .. 0.9000 m)
    """
    bm = bmesh.new()
    uv_layer = bm.loops.layers.uv.new("UVMap")
    N = 16

    def rect_chamfer_profile(hy, hz, ch):
        pts = [
            (-hy + ch, hz),
            (-hy * 0.35, hz),
            (hy * 0.35, hz),
            (hy - ch, hz),
            (hy, hz - ch),
            (hy, hz * 0.30),
            (hy, -hz * 0.30),
            (hy, -hz + ch),
            (hy - ch, -hz),
            (hy * 0.35, -hz),
            (-hy * 0.35, -hz),
            (-hy + ch, -hz),
            (-hy, -hz + ch),
            (-hy, -hz * 0.30),
            (-hy, hz * 0.30),
            (-hy, hz - ch),
        ]
        assert len(pts) == N
        return pts

    def circle_profile(rad):
        ref = rect_chamfer_profile(1.0, 0.7, 0.15)
        pts = []
        for ry, rz in ref:
            ang = math.atan2(rz, ry)
            pts.append((rad * math.cos(ang), rad * math.sin(ang)))
        return pts

    def foil_dims(x):
        t = min(1.0, max(0.0, x / 0.884))
        taper = (1.0 - t) ** 0.70
        hy = 0.0022 + (0.00625 - 0.0022) * taper
        hz = 0.0019 + (0.00410 - 0.0019) * taper
        ch = min(hy, hz) * 0.22
        return hy, hz, ch

    rings = []
    u_vals = []

    # Bare steel shaft: x = 0.000 .. 0.7455 m
    n_bare = 34
    for i in range(n_bare + 1):
        x = (i / float(n_bare)) * 0.7455
        hy, hz, ch = foil_dims(x)
        rings.append([Vector((x, y, z)) for (y, z) in rect_chamfer_profile(hy, hz, ch)])
        u_vals.append(min(0.8270, x / 0.900))

    # Tape step-up at x = 0.7455 -> 0.7465 m (+0.35 mm tape thickness)
    hy, hz, ch = foil_dims(0.7465)
    pad = 0.00035
    rings.append([Vector((0.7465, y, z)) for (y, z) in rect_chamfer_profile(hy + pad, hz + pad, ch + 0.00015)])
    u_vals.append(0.8300)

    # Taped rectangular foible: x = 0.7465 .. 0.8840 m
    n_taped = 10
    for i in range(1, n_taped + 1):
        x = 0.7465 + (i / float(n_taped)) * (0.8840 - 0.7465)
        hy, hz, ch = foil_dims(x)
        rings.append([Vector((x, y, z)) for (y, z) in rect_chamfer_profile(hy + pad, hz + pad, ch + 0.00015)])
        u_vals.append(x / 0.900)

    # Taped cylindrical barrel: x = 0.8855 .. 0.8955 m
    for x, rad, uv_u in [(0.8855, 0.0029, 0.9840), (0.8952, 0.0029, 0.9942), (0.8955, 0.00255, 0.9946)]:
        rings.append([Vector((x, y, z)) for (y, z) in circle_profile(rad)])
        u_vals.append(uv_u)

    # Bare brushed-silver moving tip button: x = 0.8955 .. 0.9000 m (4.5 mm bare steel!)
    for x, rad, uv_u in [(0.8958, 0.0026, 0.9960), (0.8990, 0.0026, 0.9985), (0.9000, 0.0021, 0.9995)]:
        rings.append([Vector((x, y, z)) for (y, z) in circle_profile(rad)])
        u_vals.append(uv_u)

    loft_rings(bm, rings, uv_layer, u_vals, cap_start=True, cap_end=True)
    return finalize_blade_obj(name, bm, [foil_mat])


# ==============================================================================
# 3. FIE SABRE S2000 BLADE (88.0 cm: Y/T-section fluted + folded rounded tip)
# ==============================================================================
def build_sabre_blade(steel_mat):
    """
    FIE Rule m.23:
      - Total length: 0.880 m
      - Tall slender Y/T-section: wider flat horizontal top spine at +Z, fluted/concave
        upper flanks tapering to a slim rounded blunt cutting edge at -Z.
      - Forte: 15.0 mm tall (+6.8 mm to -8.2 mm), 5.6 mm top spine width, 2.2 mm web
      - Classic smooth folded-back rounded steel safety tip (0.868 .. 0.880 m)
    """
    bm = bmesh.new()
    uv_layer = bm.loops.layers.uv.new("UVMap")
    N = 20

    def sabre_yt_profile(spine_hy, web_hy, edge_hy, z_top, z_bot, flute_strength):
        """Return N=20 CCW points in (Y, Z) for a clean Y/T-section S2000 sabre blade."""
        h = z_top - z_bot
        z_spine_bot = z_top - h * 0.16
        z_flute_mid = z_top - h * 0.32
        z_web_mid = z_top - h * 0.65
        # Interpolate web width with flute_strength (1 at forte -> 0 near foible where it becomes slim oval)
        w_sh = web_hy * (1.0 - 0.18 * flute_strength)
        pts = [
            # Top flat horizontal spine bar (going -Y -> +Y)
            (-spine_hy * 0.88, z_top),
            (0.0, z_top),
            (spine_hy * 0.88, z_top),
            # Right spine shoulder + concave flute
            (spine_hy, z_top - h * 0.04),
            (spine_hy, z_spine_bot),
            (w_sh + (spine_hy - w_sh) * 0.35, z_spine_bot - h * 0.06),
            (w_sh, z_flute_mid),
            # Right lower blade flank tapering to blunt cutting edge
            (web_hy * 0.88, z_web_mid),
            (edge_hy, z_bot + h * 0.06),
            # Bottom blunt rounded cutting edge
            (edge_hy * 0.55, z_bot),
            (0.0, z_bot - h * 0.015),
            (-edge_hy * 0.55, z_bot),
            # Left lower blade flank
            (-edge_hy, z_bot + h * 0.06),
            (-web_hy * 0.88, z_web_mid),
            # Left concave flute + spine shoulder
            (-w_sh, z_flute_mid),
            (-(w_sh + (spine_hy - w_sh) * 0.35), z_spine_bot - h * 0.06),
            (-spine_hy, z_spine_bot),
            (-spine_hy, z_top - h * 0.04),
            # Left top bevel back to start
            (-spine_hy * 0.94, z_top - h * 0.015),
            (-spine_hy * 0.91, z_top),
        ]
        assert len(pts) == N
        return pts

    def oval_profile(ry, rz, z_center=0.0):
        ref = sabre_yt_profile(0.5, 0.25, 0.15, 0.5, -0.5, 0.5)
        pts = []
        for py, pz in ref:
            ang = math.atan2(pz, py)
            pts.append((ry * math.cos(ang), z_center + rz * math.sin(ang)))
        return pts

    rings = []
    u_vals = []

    n_shaft = 44
    for i in range(n_shaft + 1):
        t = i / float(n_shaft)
        x = t * 0.868
        taper = (1.0 - t) ** 0.72
        z_top = 0.0020 + (0.0068 - 0.0020) * taper
        z_bot = -(0.0020 + (0.0082 - 0.0020) * taper)
        spine_hy = 0.00095 + (0.0028 - 0.00095) * taper
        web_hy = 0.00085 + (0.00125 - 0.00085) * taper
        edge_hy = 0.00075 + (0.00085 - 0.00075) * taper
        flute_strength = max(0.0, 1.0 - (t / 0.88) ** 1.4)
        prof = sabre_yt_profile(spine_hy, web_hy, edge_hy, z_top, z_bot, flute_strength)
        rings.append([Vector((x, y, z)) for (y, z) in prof])
        u_vals.append(x / 0.880)

    # Classic FIE S2000 folded-back rounded safety tip (x = 0.869 .. 0.880 m)
    tip_stations = [
        (0.8695, 0.0012, 0.0021, 0.0000),
        (0.8720, 0.0018, 0.0026, 0.0002),
        (0.8755, 0.0022, 0.0029, 0.0003),
        (0.8780, 0.0020, 0.0027, 0.0002),
        (0.8794, 0.0014, 0.0020, 0.0001),
        (0.8800, 0.0006, 0.0009, 0.0000),
    ]
    for x, ry, rz, zc in tip_stations:
        prof = oval_profile(ry, rz, zc)
        rings.append([Vector((x, y, z)) for (y, z) in prof])
        u_vals.append(x / 0.880)

    loft_rings(bm, rings, uv_layer, u_vals, cap_start=True, cap_end=True)
    return finalize_blade_obj("Blade_Sabre_V2", bm, [steel_mat])


def export_glb(obj, path):
    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj
    bpy.ops.export_scene.gltf(
        filepath=path,
        export_format="GLB",
        use_selection=True,
        export_yup=True,
        export_apply=True,
        export_normals=True,
        export_texcoords=True,
        export_materials="EXPORT",
    )
    print(f"Exported {path} ({os.path.getsize(path):,} bytes, verts={len(obj.data.vertices)}, polys={len(obj.data.polygons)})")


def render_verification_sheet(steel_path, red_path, green_path):
    """Render a clean verification closeup showing all 3 blade cross-sections & tips."""
    clear_scene()
    steel_mat = make_pbr_material("Steel", steel_path, metallic=0.88, roughness=0.26)
    foil_red_mat = make_pbr_material("FoilRedAtlas", red_path, metallic=0.65, roughness=0.35)
    foil_green_mat = make_pbr_material("FoilGreenAtlas", green_path, metallic=0.65, roughness=0.35)

    epee = build_epee_blade(steel_mat)
    foil_r = build_foil_blade(foil_red_mat, "Blade_Foil_Red_V2")
    foil_g = build_foil_blade(foil_green_mat, "Blade_Foil_Green_V2")
    sabre = build_sabre_blade(steel_mat)

    # Export all 4 GLBs cleanly at origin first!
    export_glb(epee, os.path.join(OUT_DIR, "blade_epee_v2.glb"))
    export_glb(foil_r, os.path.join(OUT_DIR, "blade_foil_red_v2.glb"))
    export_glb(foil_g, os.path.join(OUT_DIR, "blade_foil_green_v2.glb"))
    export_glb(sabre, os.path.join(OUT_DIR, "blade_sabre_v2.glb"))

    # Arrange side-by-side in Y for a crisp verification render (both forte cross-sections + tips!)
    epee.location = (0.0, 0.045, 0.0)
    foil_r.location = (0.0, 0.015, 0.0)
    foil_g.location = (0.0, -0.015, 0.0)
    sabre.location = (0.0, -0.045, 0.0)

    scene = bpy.context.scene
    scene.render.engine = "BLENDER_EEVEE"
    scene.render.resolution_x = 1280
    scene.render.resolution_y = 720
    scene.render.image_settings.file_format = "PNG"

    # Dark studio world
    world = bpy.data.worlds.new("Studio")
    scene.world = world
    world.use_nodes = True
    bg = world.node_tree.nodes["Background"]
    bg.inputs["Color"].default_value = (0.04, 0.05, 0.07, 1.0)
    bg.inputs["Strength"].default_value = 1.2

    # 3-point studio area lights
    for name, loc, rot, energy in [
        ("Key", (0.45, 0.55, 0.65), (math.radians(45), 0, math.radians(150)), 45.0),
        ("Fill", (0.45, -0.55, 0.40), (math.radians(60), 0, math.radians(-30)), 25.0),
        ("Rim", (-0.25, 0.0, 0.35), (math.radians(55), 0, math.radians(-90)), 30.0),
    ]:
        ldata = bpy.data.lights.new(name=name, type="AREA")
        ldata.energy = energy
        ldata.size = 0.6
        lobj = bpy.data.objects.new(name=name, object_data=ldata)
        lobj.location = loc
        lobj.rotation_euler = rot
        bpy.context.collection.objects.link(lobj)

    cam_data = bpy.data.cameras.new("Cam")
    cam = bpy.data.objects.new("Cam", cam_data)
    bpy.context.collection.objects.link(cam)
    scene.camera = cam

    def aim_and_render(cam_pos, target, lens, out_name):
        cam.location = Vector(cam_pos)
        cam_data.lens = lens
        direction = Vector(target) - cam.location
        cam.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
        out_path = os.path.join(RENDER_DIR, out_name)
        scene.render.filepath = out_path
        bpy.ops.render.render(write_still=True)
        print(f"Rendered {out_path}")

    # 1) Full-length overview (pull back so all 4 full 90 cm blades fit end-to-end)
    aim_and_render((0.45, -0.95, 0.42), (0.45, 0.0, 0.0), 34.0, "v2_blades_blender_overview.png")
    # 2) Close-up of forte cross-sections (showing full Epee V-flute, Foil rectangles, and Sabre Y/T-section!)
    aim_and_render((-0.14, -0.055, 0.048), (0.03, 0.0, 0.0), 46.0, "v2_blades_blender_fortes.png")
    # 3) Close-up of tips (epee barrel, foil red/green 15cm tape + bare button, sabre folded tip!)
    aim_and_render((1.05, -0.09, 0.062), (0.85, 0.0, 0.0), 46.0, "v2_blades_blender_tips.png")


if __name__ == "__main__":
    clear_scene()
    steel_p, red_p, green_p = make_brushed_steel_textures()
    render_verification_sheet(steel_p, red_p, green_p)
    print("DONE building all 4 FIE v2 blades!")
