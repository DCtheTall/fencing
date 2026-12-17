"""
Clean uploaded Tripo3D weapon part textures (Sabre guard interior + Epee guard apex)
and assemble all 5 complete FIE v2 weapons in Blender matching v1 weapon sizes & origins:

  - web/public/models/v2/weapon_epee_v2.glb          (+ weapon_epee_v2_spec.jpg)
  - web/public/models/v2/weapon_epee_french_v2.glb   (+ weapon_epee_french_v2_spec.jpg)
  - web/public/models/v2/weapon_foil_red_v2.glb      (+ weapon_foil_v2_spec.jpg)
  - web/public/models/v2/weapon_foil_green_v2.glb    (uses weapon_foil_v2_spec.jpg)
  - web/public/models/v2/weapon_sabre_v2.glb         (+ weapon_sabre_v2_spec.jpg)

Each assembled GLB uses ONE single material & ONE lossless 2048x2048 UV-quadrant atlas
so WebGPU glbLoader.ts renders every part at full texture sharpness.
"""

import bpy
import glob
import math
import os
import numpy as np
from mathutils import Vector, Matrix, Euler

PARTS_DIR = "/Users/dylan/fencing/assets/v2/3d/weapon_parts"
BLADE_DIR = "/Users/dylan/fencing/web/public/models/v2"
BLADE_TEX_DIR = "/Users/dylan/fencing/assets/v2/3d/blade_textures"
ATLAS_DIR = "/Users/dylan/fencing/assets/v2/3d/weapon_atlases"
OUT_DIR = "/Users/dylan/fencing/web/public/models/v2"
RENDER_DIR = "/Users/dylan/.gemini/antigravity/brain/2769edf4-5f70-4e9d-b4a7-cd5a1e8dea84"
os.makedirs(ATLAS_DIR, exist_ok=True)


def clear_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)


def load_image_np(path):
    """Load an image via Blender Image API into an (H, W, 3) float32 array in [0, 1] (bottom-to-top UV order)."""
    img = bpy.data.images.load(path, check_existing=False)
    w, h = img.size
    arr = np.empty(w * h * 4, dtype=np.float32)
    img.pixels.foreach_get(arr)
    bpy.data.images.remove(img)
    return arr.reshape((h, w, 4))[..., :3].copy()


def resize_np(arr, out_h, out_w):
    """Fast bilinear resize of (H, W, 3) float32 array using numpy."""
    in_h, in_w, c = arr.shape
    if in_h == out_h and in_w == out_w:
        return arr.copy()
    ys = np.linspace(0, in_h - 1, out_h, dtype=np.float32)
    xs = np.linspace(0, in_w - 1, out_w, dtype=np.float32)
    y0 = np.floor(ys).astype(np.int32)
    x0 = np.floor(xs).astype(np.int32)
    y1 = np.minimum(y0 + 1, in_h - 1)
    x1 = np.minimum(x0 + 1, in_w - 1)
    wy = (ys - y0)[:, None, None]
    wx = (xs - x0)[None, :, None]
    top = arr[y0[:, None], x0[None, :]] * (1.0 - wx) + arr[y0[:, None], x1[None, :]] * wx
    bot = arr[y1[:, None], x0[None, :]] * (1.0 - wx) + arr[y1[:, None], x1[None, :]] * wx
    return top * (1.0 - wy) + bot * wy


def save_np_image(arr, path, fmt="JPEG"):
    """Save (H, W, 3) float32 array (bottom-to-top UV order) via Blender Image API."""
    h, w, _ = arr.shape
    rgba = np.ones((h, w, 4), dtype=np.float32)
    rgba[..., :3] = np.clip(arr, 0.0, 1.0)
    img = bpy.data.images.new(os.path.basename(path), width=w, height=h, alpha=False)
    img.pixels.foreach_set(rgba.ravel())
    img.filepath_raw = path
    img.file_format = fmt
    img.save()
    bpy.data.images.remove(img)


def rasterize_uv_triangles(mesh, face_mask_fn, h, w):
    """Return a boolean (h, w) mask of UV texels covered by faces where face_mask_fn(center, normal) is True."""
    uv_layer = mesh.uv_layers.active.data
    mask = np.zeros((h, w), dtype=bool)
    for poly in mesh.polygons:
        if not face_mask_fn(poly.center, poly.normal):
            continue
        uvs = [uv_layer[li].uv for li in poly.loop_indices]
        us = [u.x * (w - 1) for u in uvs]
        vs = [u.y * (h - 1) for u in uvs]
        x0 = max(0, int(math.floor(min(us))) - 2)
        x1 = min(w - 1, int(math.ceil(max(us))) + 2)
        y0 = max(0, int(math.floor(min(vs))) - 2)
        y1 = min(h - 1, int(math.ceil(max(vs))) + 2)
        mask[y0 : y1 + 1, x0 : x1 + 1] = True
    return mask


def clean_sabre_guard_texture(fbx_path, tex_path):
    """
    Clean the Tripo3D sabre_guard texture in 3D UV space:
      1) Remove the dark black smear stripe on the inside of the lower curved silver knuckle-bow.
      2) Clean the smudged blue/dark-grey oval inner guard pad around the grip base so it is
         crisp royal blue (#1F4FC2) with clean brushed-silver surrounding shell.
    """
    clear_scene()
    bpy.ops.import_scene.fbx(filepath=fbx_path)
    obj = [o for o in bpy.context.scene.objects if o.type == "MESH"][0]
    bpy.context.view_layer.objects.active = obj
    obj.select_set(True)
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
    mesh = obj.data

    img = load_image_np(tex_path)
    h, w, _ = img.shape

    # Sample clean brushed-silver metal color from outer front guard shell (y < -0.22, z > 0.45)
    outer_silver_mask = rasterize_uv_triangles(
        mesh,
        lambda c, n: (c.y < -0.24 and c.z > 0.45 and abs(c.x) < 0.28),
        h,
        w,
    )
    silver_pixels = img[outer_silver_mask]
    # Keep bright neutral pixels (exclude any stray dark/blue)
    neutral = (silver_pixels.mean(axis=1) > 0.45) & ((silver_pixels[:, 2] - silver_pixels[:, 0]) < 0.08)
    clean_silver = np.median(silver_pixels[neutral], axis=0) if neutral.any() else np.array([0.58, 0.60, 0.63], dtype=np.float32)
    print(f"Sabre clean_silver RGB = {clean_silver.round(3)}")

    # 1) Lower knuckle-bow region (z < 0.36): replace dark black smear pixels (lum < 0.44) with clean brushed silver
    bow_mask = rasterize_uv_triangles(
        mesh,
        lambda c, n: (c.z < 0.37),
        h,
        w,
    )
    lum = img.mean(axis=2)
    # Add subtle brushed-silver micro-variation so replaced metal doesn't look flat plastic
    rng = np.random.default_rng(7)
    grain = rng.normal(0.0, 0.014, (h, w, 1)).astype(np.float32)
    dark_on_bow = bow_mask & (lum < 0.46)
    img[dark_on_bow] = np.clip(clean_silver[None, None, :] + grain, 0.0, 1.0)[dark_on_bow]
    print(f"Sabre cleaned {int(dark_on_bow.sum()):,} dark smear texels on lower knuckle-bow")

    # 2) Short wide pad cylinder ONLY (strictly y in [-0.435, -0.372], r in [0.105, 0.190])
    blue_excess = img[..., 2] - img[..., 0]
    pad_mask = rasterize_uv_triangles(
        mesh,
        lambda c, n: (
            -0.435 <= c.y <= -0.372
            and 0.105 <= math.hypot(c.x, c.z - 0.520) <= 0.190
        ),
        h,
        w,
    )
    royal_blue = np.array([0.11, 0.28, 0.72], dtype=np.float32)
    felt_grain = rng.normal(0.0, 0.016, (h, w, 1)).astype(np.float32)
    img[pad_mask] = np.clip(royal_blue[None, None, :] + felt_grain, 0.0, 1.0)[pad_mask]
    print(f"Sabre unified {int(pad_mask.sum()):,} texels on royal-blue short wide pad cylinder")

    # 3) Inner guard bowl outside the short wide pad cylinder (run AFTER pad_mask so rim is razor-clean!)
    inner_bowl_mask = rasterize_uv_triangles(
        mesh,
        lambda c, n: (
            c.y < -0.28
            and math.hypot(c.x, c.z - 0.520) > 0.195
        ),
        h,
        w,
    )
    blue_excess_now = img[..., 2] - img[..., 0]
    lum_now = img.mean(axis=2)
    stray_on_bowl = inner_bowl_mask & ((blue_excess_now > 0.08) | (lum_now < 0.42))
    img[stray_on_bowl] = np.clip(clean_silver[None, None, :] + grain, 0.0, 1.0)[stray_on_bowl]
    print(f"Sabre cleaned {int(stray_on_bowl.sum()):,} stray blue/dark texels on inner silver bowl")

    # 4) Keep the black grooved handle 100% black (clean any stray blue or white flecks on y in [-0.370, +0.34], r <= 0.142)
    grip_mask = rasterize_uv_triangles(
        mesh,
        lambda c, n: (
            -0.370 <= c.y <= 0.34
            and math.hypot(c.x, c.z - 0.520) <= 0.142
        ),
        h,
        w,
    )
    grip_dark = np.array([0.075, 0.078, 0.084], dtype=np.float32)
    stray_on_grip = grip_mask & ((blue_excess > 0.08) | (lum > 0.35))
    img[stray_on_grip] = np.clip(grip_dark[None, None, :] + grain * 0.5, 0.0, 1.0)[stray_on_grip]
    print(f"Sabre cleaned {int(stray_on_grip.sum()):,} stray blue/bright texels on black grip")

    out_path = os.path.join(ATLAS_DIR, "sabre_guard_cleaned.png")
    save_np_image(img, out_path, fmt="PNG")
    return out_path


def clean_epee_guard_texture(fbx_path, tex_path):
    """Remove the tiny stray blue pinprick on the outer silver dome apex of epee_guard."""
    clear_scene()
    bpy.ops.import_scene.fbx(filepath=fbx_path)
    obj = [o for o in bpy.context.scene.objects if o.type == "MESH"][0]
    bpy.context.view_layer.objects.active = obj
    obj.select_set(True)
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
    mesh = obj.data

    # Compute exact dome axis via PCA
    pts = np.array([list(v.co) for v in mesh.vertices])
    mean = pts.mean(axis=0)
    _, evecs = np.linalg.eigh(np.cov((pts - mean).T))
    axis = evecs[:, 0]  # points toward concave blue interior; -axis points toward convex silver outer dome

    img = load_image_np(tex_path)
    h, w, _ = img.shape

    outer_mask = rasterize_uv_triangles(
        mesh,
        lambda c, n: (float(np.dot(np.array(c) - mean, axis)) < -0.02 and float(np.dot(np.array(n), axis)) < -0.15),
        h,
        w,
    )
    silver_pixels = img[outer_mask]
    neutral = (silver_pixels[:, 2] - silver_pixels[:, 0]) < 0.06
    clean_silver = np.median(silver_pixels[neutral], axis=0) if neutral.any() else np.array([0.62, 0.64, 0.67], dtype=np.float32)

    blue_bleed = outer_mask & ((img[..., 2] - img[..., 0]) > 0.08)
    img[blue_bleed] = clean_silver
    print(f"Epee guard cleaned {int(blue_bleed.sum()):,} stray blue texels on outer silver dome")

    out_path = os.path.join(ATLAS_DIR, "epee_guard_cleaned.png")
    save_np_image(img, out_path, fmt="PNG")
    return out_path


def build_specular_from_albedo(rgb_arr, mode="metal_blue_black"):
    """
    Derive a clean grayscale specular map from a part's unlit albedo:
      - Bright neutral silver/steel -> high specular (0.84)
      - Matte royal blue guard pad  -> low specular (0.12)
      - Matte black rubber grip     -> low-medium specular (0.18)
      - Matte red/green foil tape   -> low specular (0.15)
    """
    r, g, b = rgb_arr[..., 0], rgb_arr[..., 1], rgb_arr[..., 2]
    lum = 0.299 * r + 0.587 * g + 0.114 * b
    sat = np.maximum(np.maximum(r, g), b) - np.minimum(np.minimum(r, g), b)
    is_blue = (b - r) > 0.10
    is_tape = ((r - np.maximum(g, b)) > 0.18) | ((g - np.maximum(r, b)) > 0.15)
    is_black_grip = (lum < 0.26) & (sat < 0.10)

    spec = np.full_like(lum, 0.84)
    # Subtle metallic micro-variation from luminance
    spec = np.clip(0.80 + (lum - 0.60) * 0.35, 0.72, 0.92)
    spec = np.where(is_black_grip, 0.18, spec)
    spec = np.where(is_blue, 0.12, spec)
    spec = np.where(is_tape, 0.15, spec)
    return np.repeat(spec[..., None], 3, axis=2)


def remap_uvs_to_quadrant(obj, qx, qy):
    """Remap an object's UVs into quadrant (qx, qy) in {0, 1}x{0, 1} with 2px safety margin."""
    uv_layer = obj.data.uv_layers.active.data
    pad = 0.002
    u0 = qx * 0.5 + pad
    v0 = qy * 0.5 + pad
    span = 0.5 - 2.0 * pad
    for loop_uv in uv_layer:
        u = max(0.0, min(1.0, loop_uv.uv.x))
        v = max(0.0, min(1.0, loop_uv.uv.y))
        loop_uv.uv.x = u0 + u * span
        loop_uv.uv.y = v0 + v * span


def import_part_fbx(folder_name):
    fbx = glob.glob(os.path.join(PARTS_DIR, folder_name, "*.fbx"))[0]
    before = set(bpy.context.scene.objects)
    bpy.ops.import_scene.fbx(filepath=fbx)
    after = [o for o in bpy.context.scene.objects if o not in before and o.type == "MESH"]
    obj = after[0]
    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
    return obj


def import_blade_glb(glb_name):
    before = set(bpy.context.scene.objects)
    bpy.ops.import_scene.gltf(filepath=os.path.join(BLADE_DIR, glb_name))
    after = [o for o in bpy.context.scene.objects if o not in before and o.type == "MESH"]
    obj = after[0]
    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
    return obj


def apply_transform(obj):
    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)


def center_and_measure(obj):
    pts = np.array([list(obj.matrix_world @ v.co) for v in obj.data.vertices])
    return pts.min(axis=0), pts.max(axis=0), pts.mean(axis=0)


def align_epee_guard(obj, target_diam=0.188, front_apex_x=0.068):
    """Align epee_guard so convex dome apex points dead-straight along +X at front_apex_x."""
    pts = np.array([list(v.co) for v in obj.data.vertices])
    mean = pts.mean(axis=0)
    _, evecs = np.linalg.eigh(np.cov((pts - mean).T))
    # axis points toward concave blue interior; -axis points toward convex silver dome!
    dome_fwd = Vector((-evecs[0, 0], -evecs[1, 0], -evecs[2, 0])).normalized()
    # Rotate dome_fwd -> +X
    rot_q = dome_fwd.rotation_difference(Vector((1.0, 0.0, 0.0)))
    obj.location = Vector((-mean[0], -mean[1], -mean[2]))
    apply_transform(obj)
    obj.rotation_mode = "QUATERNION"
    obj.rotation_quaternion = rot_q
    apply_transform(obj)

    mn, mx, _ = center_and_measure(obj)
    cur_diam = max(mx[1] - mn[1], mx[2] - mn[2])
    s = target_diam / cur_diam
    obj.scale = (s, s, s)
    apply_transform(obj)

    mn, mx, _ = center_and_measure(obj)
    obj.location = (front_apex_x - mx[0], -(mn[1] + mx[1]) * 0.5, -(mn[2] + mx[2]) * 0.5)
    apply_transform(obj)
    mn, mx, _ = center_and_measure(obj)
    print(f"  epee_guard aligned: X:[{mn[0]:+.4f},{mx[0]:+.4f}] Y:[{mn[1]:+.4f},{mx[1]:+.4f}] Z:[{mn[2]:+.4f},{mx[2]:+.4f}]")


def align_foil_guard(obj, target_diam=0.155, front_apex_x=0.058):
    """Align foil_guard (-Y dome -> +X) centered at front_apex_x."""
    obj.rotation_euler = (0.0, 0.0, math.radians(90.0))
    apply_transform(obj)
    mn, mx, _ = center_and_measure(obj)
    cur_diam = max(mx[1] - mn[1], mx[2] - mn[2])
    s = target_diam / cur_diam
    obj.scale = (s, s, s)
    apply_transform(obj)
    mn, mx, _ = center_and_measure(obj)
    obj.location = (front_apex_x - mx[0], -(mn[1] + mx[1]) * 0.5, -(mn[2] + mx[2]) * 0.5)
    apply_transform(obj)
    mn, mx, _ = center_and_measure(obj)
    print(f"  foil_guard aligned: X:[{mn[0]:+.4f},{mx[0]:+.4f}] Y:[{mn[1]:+.4f},{mx[1]:+.4f}] Z:[{mn[2]:+.4f},{mx[2]:+.4f}]")


def align_pistol_grip(obj, target_len=0.165, front_seat_x=0.025):
    """
    Align pistol_grip (-Y front neck -> +X into guard, +Z trigger prong UP).
    Seat the front neck firmly inside the guard bowl at front_seat_x so zero gap is possible.
    """
    obj.rotation_euler = (0.0, 0.0, math.radians(90.0))
    apply_transform(obj)
    mn, mx, _ = center_and_measure(obj)
    cur_len = mx[0] - mn[0]
    s = target_len / cur_len
    obj.scale = (s, s, s)
    apply_transform(obj)
    # Find neck centerline Z/Y using frontmost 10% of grip vertices
    pts = np.array([list(v.co) for v in obj.data.vertices])
    x_front = pts[:, 0].max()
    neck_pts = pts[pts[:, 0] > x_front - 0.015]
    neck_y = float(np.median(neck_pts[:, 1]))
    neck_z = float(np.median(neck_pts[:, 2]))
    obj.location = (front_seat_x - x_front, -neck_y, -neck_z)
    apply_transform(obj)
    mn, mx, _ = center_and_measure(obj)
    print(f"  pistol_grip aligned: X:[{mn[0]:+.4f},{mx[0]:+.4f}] Y:[{mn[1]:+.4f},{mx[1]:+.4f}] Z:[{mn[2]:+.4f},{mx[2]:+.4f}]")


def align_french_grip(obj, target_len=0.195, front_seat_x=0.025):
    """
    Align french_grip (+Z ferrule -> +X into guard, level parallel to ground,
    subtle ergonomic curve in horizontal XY plane toward inside of right wrist).
    """
    # Rotate +90° around Y: +Z -> +X, +X -> -Z; then rotate -90° around X so curve lies in XY plane!
    obj.rotation_euler = (0.0, math.radians(90.0), 0.0)
    apply_transform(obj)
    obj.rotation_euler = (math.radians(-90.0), 0.0, 0.0)
    apply_transform(obj)
    mn, mx, _ = center_and_measure(obj)
    cur_len = mx[0] - mn[0]
    s = target_len / cur_len
    obj.scale = (s, s, s)
    apply_transform(obj)
    # Center front ferrule at (front_seat_x, 0, 0)
    pts = np.array([list(v.co) for v in obj.data.vertices])
    x_front = pts[:, 0].max()
    ferrule_pts = pts[pts[:, 0] > x_front - 0.015]
    fy = float(np.median(ferrule_pts[:, 1]))
    fz = float(np.median(ferrule_pts[:, 2]))
    obj.location = (front_seat_x - x_front, -fy, -fz)
    apply_transform(obj)
    mn, mx, _ = center_and_measure(obj)
    print(f"  french_grip aligned: X:[{mn[0]:+.4f},{mx[0]:+.4f}] Y:[{mn[1]:+.4f},{mx[1]:+.4f}] Z:[{mn[2]:+.4f},{mx[2]:+.4f}]")


def align_sabre_hilt(obj, target_height=0.162, rear_pommel_x=-0.172):
    """Align sabre_guard (-Y front shell -> +X, +Z top UP) matching v1 weapon_sabre.glb bounds."""
    obj.rotation_euler = (0.0, 0.0, math.radians(90.0))
    apply_transform(obj)
    mn, mx, _ = center_and_measure(obj)
    cur_h = mx[2] - mn[2]
    s = target_height / cur_h
    obj.scale = (s, s, s)
    apply_transform(obj)
    # Find grip axis Z using rear half of hilt (grip shaft sits above the lower knuckle bow!)
    pts = np.array([list(v.co) for v in obj.data.vertices])
    mn, mx, _ = center_and_measure(obj)
    # Grip sits around Z = 51.5% of height; shift so grip centerline sits at Z=0, Y=0, pommel at rear_pommel_x
    grip_z = mn[2] + (mx[2] - mn[2]) * 0.515
    obj.location = (rear_pommel_x - mn[0], -(mn[1] + mx[1]) * 0.5, -grip_z)
    apply_transform(obj)
    mn, mx, _ = center_and_measure(obj)
    print(f"  sabre_hilt aligned: X:[{mn[0]:+.4f},{mx[0]:+.4f}] Y:[{mn[1]:+.4f},{mx[1]:+.4f}] Z:[{mn[2]:+.4f},{mx[2]:+.4f}]")
    return mx[0]  # front apex of sabre guard


def place_blade(blade_obj, start_x, tip_x=0.880):
    """Position & lightly scale blade X so forte seats cleanly inside guard apex and tip hits tip_x."""
    mn, mx, _ = center_and_measure(blade_obj)
    cur_len = mx[0] - mn[0]
    desired_len = tip_x - start_x
    sx = desired_len / cur_len
    blade_obj.scale = (sx, 1.0, 1.0)
    apply_transform(blade_obj)
    mn, mx, _ = center_and_measure(blade_obj)
    blade_obj.location = (start_x - mn[0], 0.0, 0.0)
    apply_transform(blade_obj)
    mn, mx, _ = center_and_measure(blade_obj)
    print(f"  blade placed: X:[{mn[0]:+.4f},{mx[0]:+.4f}] (L={mx[0]-mn[0]:.4f})")


def compose_quadrant_atlas(guard_tex, grip_tex, blade_tex, atlas_path, spec_path):
    """
    Build a 2048x2048 RGB albedo atlas and matching grayscale specular map:
      - (0, 0) bottom-left  1024x1024: guard_tex
      - (1, 1) top-right    1024x1024: grip_tex (or guard_tex if None)
      - (1, 0) bottom-right 1024x1024: blade_tex
    """
    g_arr = resize_np(load_image_np(guard_tex), 1024, 1024)
    h_arr = resize_np(load_image_np(grip_tex), 1024, 1024) if grip_tex else g_arr
    b_arr = resize_np(load_image_np(blade_tex), 1024, 1024)

    atlas = np.full((2048, 2048, 3), 0.5, dtype=np.float32)
    atlas[0:1024, 0:1024] = g_arr
    atlas[1024:2048, 1024:2048] = h_arr
    atlas[0:1024, 1024:2048] = b_arr
    save_np_image(atlas, atlas_path, fmt="JPEG")

    spec = np.full((2048, 2048, 3), 0.5, dtype=np.float32)
    spec[0:1024, 0:1024] = build_specular_from_albedo(g_arr)
    spec[1024:2048, 1024:2048] = build_specular_from_albedo(h_arr)
    spec[0:1024, 1024:2048] = build_specular_from_albedo(b_arr)
    save_np_image(spec, spec_path, fmt="JPEG")


def join_and_export(objs, atlas_path, glb_path, weapon_name):
    """Join parts into one single-material mesh with packed 2048x2048 atlas and export GLB."""
    bpy.ops.object.select_all(action="DESELECT")
    for o in objs:
        o.select_set(True)
    bpy.context.view_layer.objects.active = objs[0]
    bpy.ops.object.join()
    joined = bpy.context.view_layer.objects.active
    joined.name = weapon_name

    # Assign ONE clean Principled BSDF material with packed atlas
    joined.data.materials.clear()
    mat = bpy.data.materials.new(name=f"{weapon_name}_Mat")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Metallic"].default_value = 0.65
    bsdf.inputs["Roughness"].default_value = 0.35
    tex = nt.nodes.new("ShaderNodeTexImage")
    img = bpy.data.images.load(atlas_path)
    img.pack()
    tex.image = img
    nt.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    joined.data.materials.append(mat)

    bpy.ops.export_scene.gltf(
        filepath=glb_path,
        export_format="GLB",
        use_selection=True,
        export_yup=True,
        export_apply=True,
        export_normals=True,
        export_texcoords=True,
        export_materials="EXPORT",
    )
    mn, mx, _ = center_and_measure(joined)
    print(
        f"EXPORTED {os.path.basename(glb_path)}: {os.path.getsize(glb_path):,} bytes | "
        f"verts={len(joined.data.vertices)} polys={len(joined.data.polygons)} | "
        f"X:[{mn[0]:+.4f},{mx[0]:+.4f}] Y:[{mn[1]:+.4f},{mx[1]:+.4f}] Z:[{mn[2]:+.4f},{mx[2]:+.4f}]"
    )
    return joined


def main():
    # Find raw part textures
    pistol_tex = glob.glob(os.path.join(PARTS_DIR, "pistol_grip", "**", "*.jpg"), recursive=True)[0]
    french_tex = glob.glob(os.path.join(PARTS_DIR, "french_grip", "**", "*.jpg"), recursive=True)[0]
    epee_g_raw_tex = glob.glob(os.path.join(PARTS_DIR, "epee_guard", "**", "*.jpg"), recursive=True)[0]
    foil_g_tex = glob.glob(os.path.join(PARTS_DIR, "foil_guard", "**", "*.jpg"), recursive=True)[0]
    sabre_g_raw_tex = glob.glob(os.path.join(PARTS_DIR, "sabre_guard", "**", "*.jpg"), recursive=True)[0]

    epee_g_fbx = glob.glob(os.path.join(PARTS_DIR, "epee_guard", "*.fbx"))[0]
    sabre_g_fbx = glob.glob(os.path.join(PARTS_DIR, "sabre_guard", "*.fbx"))[0]

    steel_blade_tex = os.path.join(BLADE_TEX_DIR, "maraging_steel_albedo.png")
    foil_red_blade_tex = os.path.join(BLADE_TEX_DIR, "foil_blade_red_albedo.png")
    foil_green_blade_tex = os.path.join(BLADE_TEX_DIR, "foil_blade_green_albedo.png")

    print("=== STEP 1: Cleaning Epee guard apex (keeping Sabre texture untouched) ===")
    sabre_g_tex = sabre_g_raw_tex
    epee_g_tex = clean_epee_guard_texture(epee_g_fbx, epee_g_raw_tex)

    # ---- 1. FIE Epee (Pistol Grip) ----
    print("\n=== STEP 2A: Assembling weapon_epee_v2.glb ===")
    clear_scene()
    g = import_part_fbx("epee_guard")
    h = import_part_fbx("pistol_grip")
    b = import_blade_glb("blade_epee_v2.glb")
    align_epee_guard(g, target_diam=0.188, front_apex_x=0.068)
    align_pistol_grip(h, target_len=0.175, front_seat_x=0.032)
    place_blade(b, start_x=0.056, tip_x=0.880)
    remap_uvs_to_quadrant(g, 0, 0)
    remap_uvs_to_quadrant(h, 1, 1)
    remap_uvs_to_quadrant(b, 1, 0)
    atlas_p = os.path.join(ATLAS_DIR, "weapon_epee_v2_atlas.jpg")
    compose_quadrant_atlas(epee_g_tex, pistol_tex, steel_blade_tex, atlas_p, os.path.join(OUT_DIR, "weapon_epee_v2_spec.jpg"))
    join_and_export([g, h, b], atlas_p, os.path.join(OUT_DIR, "weapon_epee_v2.glb"), "Weapon_Epee_V2")

    # ---- 2. FIE Epee (French Grip) ----
    print("\n=== STEP 2B: Assembling weapon_epee_french_v2.glb ===")
    clear_scene()
    g = import_part_fbx("epee_guard")
    h = import_part_fbx("french_grip")
    b = import_blade_glb("blade_epee_v2.glb")
    align_epee_guard(g, target_diam=0.188, front_apex_x=0.068)
    align_french_grip(h, target_len=0.205, front_seat_x=0.032)
    place_blade(b, start_x=0.056, tip_x=0.880)
    remap_uvs_to_quadrant(g, 0, 0)
    remap_uvs_to_quadrant(h, 1, 1)
    remap_uvs_to_quadrant(b, 1, 0)
    atlas_p = os.path.join(ATLAS_DIR, "weapon_epee_french_v2_atlas.jpg")
    compose_quadrant_atlas(epee_g_tex, french_tex, steel_blade_tex, atlas_p, os.path.join(OUT_DIR, "weapon_epee_french_v2_spec.jpg"))
    join_and_export([g, h, b], atlas_p, os.path.join(OUT_DIR, "weapon_epee_french_v2.glb"), "Weapon_Epee_French_V2")

    # ---- 3. FIE Foil (Red & Green Tape) ----
    for color, blade_glb, blade_tex, out_name in [
        ("red", "blade_foil_red_v2.glb", foil_red_blade_tex, "weapon_foil_red_v2.glb"),
        ("green", "blade_foil_green_v2.glb", foil_green_blade_tex, "weapon_foil_green_v2.glb"),
    ]:
        print(f"\n=== STEP 2C: Assembling {out_name} ===")
        clear_scene()
        g = import_part_fbx("foil_guard")
        h = import_part_fbx("pistol_grip")
        b = import_blade_glb(blade_glb)
        align_foil_guard(g, target_diam=0.155, front_apex_x=0.058)
        align_pistol_grip(h, target_len=0.170, front_seat_x=0.036)
        place_blade(b, start_x=0.050, tip_x=0.880)
        remap_uvs_to_quadrant(g, 0, 0)
        remap_uvs_to_quadrant(h, 1, 1)
        remap_uvs_to_quadrant(b, 1, 0)
        atlas_p = os.path.join(ATLAS_DIR, f"weapon_foil_{color}_v2_atlas.jpg")
        compose_quadrant_atlas(foil_g_tex, pistol_tex, blade_tex, atlas_p, os.path.join(OUT_DIR, "weapon_foil_v2_spec.jpg"))
        join_and_export([g, h, b], atlas_p, os.path.join(OUT_DIR, out_name), f"Weapon_Foil_{color.capitalize()}_V2")

    # ---- 4. FIE Sabre S2000 ----
    print("\n=== STEP 2D: Assembling weapon_sabre_v2.glb ===")
    clear_scene()
    g = import_part_fbx("sabre_guard")
    b = import_blade_glb("blade_sabre_v2.glb")
    sabre_front_x = align_sabre_hilt(g, target_height=0.162, rear_pommel_x=-0.172)
    place_blade(b, start_x=sabre_front_x - 0.012, tip_x=0.880)
    remap_uvs_to_quadrant(g, 0, 0)
    remap_uvs_to_quadrant(b, 1, 0)
    atlas_p = os.path.join(ATLAS_DIR, "weapon_sabre_v2_atlas.jpg")
    compose_quadrant_atlas(sabre_g_tex, None, steel_blade_tex, atlas_p, os.path.join(OUT_DIR, "weapon_sabre_v2_spec.jpg"))
    join_and_export([g, b], atlas_p, os.path.join(OUT_DIR, "weapon_sabre_v2.glb"), "Weapon_Sabre_V2")

    # ---- 5. Verification Renders of All 5 Assembled v2 Weapons ----
    print("\n=== STEP 3: Rendering verification views ===")
    clear_scene()
    scene = bpy.context.scene
    scene.render.engine = "BLENDER_EEVEE"
    scene.render.resolution_x = 1280
    scene.render.resolution_y = 720
    world = bpy.data.worlds.new("Studio")
    scene.world = world
    world.use_nodes = True
    world.node_tree.nodes["Background"].inputs["Color"].default_value = (0.06, 0.08, 0.11, 1.0)
    world.node_tree.nodes["Background"].inputs["Strength"].default_value = 1.6

    for name, loc, rot, energy in [
        ("Key", (0.35, -0.75, 0.65), (math.radians(50), 0, math.radians(20)), 50.0),
        ("Fill", (0.25, 0.75, 0.45), (math.radians(55), 0, math.radians(160)), 35.0),
        ("Rear", (-0.65, 0.25, 0.30), (math.radians(65), 0, math.radians(-70)), 30.0),
    ]:
        ld = bpy.data.lights.new(name=name, type="AREA")
        ld.energy = energy
        ld.size = 0.8
        lo = bpy.data.objects.new(name=name, object_data=ld)
        lo.location = loc
        lo.rotation_euler = rot
        bpy.context.collection.objects.link(lo)

    y_offsets = [
        ("weapon_epee_v2.glb", 0.36),
        ("weapon_epee_french_v2.glb", 0.18),
        ("weapon_foil_red_v2.glb", 0.0),
        ("weapon_foil_green_v2.glb", -0.18),
        ("weapon_sabre_v2.glb", -0.36),
    ]
    for glb, yoff in y_offsets:
        before = set(bpy.context.scene.objects)
        bpy.ops.import_scene.gltf(filepath=os.path.join(OUT_DIR, glb))
        for o in bpy.context.scene.objects:
            if o not in before and o.type == "MESH":
                o.location.y = yoff

    cam_d = bpy.data.cameras.new("Cam")
    cam = bpy.data.objects.new("Cam", cam_d)
    bpy.context.collection.objects.link(cam)
    scene.camera = cam

    def snap(pos, target, lens, fname):
        cam.location = Vector(pos)
        cam_d.lens = lens
        cam.rotation_euler = (Vector(target) - cam.location).to_track_quat("-Z", "Y").to_euler()
        out = os.path.join(RENDER_DIR, fname)
        scene.render.filepath = out
        bpy.ops.render.render(write_still=True)
        print(f"Rendered {out}")

    # 1) Full 5-weapon lineup overview
    snap((0.35, -1.15, 0.65), (0.35, 0.0, 0.0), 34.0, "v2_weapons_assembled_overview.png")
    # 2) Close-up of all 5 hilts/guards from rear-3/4 inside-guard angle (shows blue pads & grips!)
    snap((-0.55, -0.58, 0.24), (-0.02, 0.0, 0.0), 42.0, "v2_weapons_assembled_hilts_rear.png")
    # 3) Close-up of Sabre cleaned interior specifically
    snap((-0.36, -0.54, 0.06), (-0.05, -0.36, -0.01), 65.0, "v2_weapon_sabre_interior_clean.png")


if __name__ == "__main__":
    main()
    print("\nALL 5 ASSEMBLED V2 WEAPONS COMPLETE!")
