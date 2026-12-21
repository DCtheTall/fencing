"""
Bakes pixel-exact 2-material shoe masks and white-wire-mesh mask bases directly from
the 4 Tripo-retextured 2-color reference textures into:
  - web/public/models/v2/fencer_{model}_v2_custom_map.png
      * Shoes (B=255): Cyan (0,255,255) = Primary upper, Magenta (255,0,255) = Secondary detail
        extracted directly from Tripo's UV-aligned White vs Jet-Black shoe texture!
      * Mask Front (B=0, R/G=1..255): refined to strictly exclude the jet-black rubber seal
        (keeping only texels where Tripo painted the wire mesh white).
  - web/public/models/v2/fencer_{model}_v2_albedo_whitemask.jpg
      * Clean white-mesh Épée base texture (for future Olympic flag mask compositing on Épée & Foil,
        leaving Sabre metallic grey and keeping the bib & black rubber seal untouched).
"""

import glob
import os
import bpy
import numpy as np
from mathutils import Vector

MODELS = ["male_3d", "female_3d", "male_cel", "female_cel"]
V2_DIR = "/Users/dylan/fencing/web/public/models/v2"
TRIPO_DIR = "/Users/dylan/fencing/assets/v2/3d/tripo_2color"
PREVIEW_DIR = "/Users/dylan/.gemini/antigravity/brain/2769edf4-5f70-4e9d-b4a7-cd5a1e8dea84/scratch"


def load_noncolor_rgba(path: str):
    img = bpy.data.images.load(path)
    img.colorspace_settings.name = "Non-Color"
    w, h = img.size[0], img.size[1]
    arr = np.array(img.pixels[:], dtype=np.float32).reshape((h, w, 4))
    return arr, w, h


def process_model(name: str):
    glb_path = os.path.join(V2_DIR, f"fencer_{name}_v2.glb")
    cm_path = os.path.join(V2_DIR, f"fencer_{name}_v2_custom_map.png")
    tripo_tex_matches = glob.glob(os.path.join(TRIPO_DIR, name, "**", "*.jpg"), recursive=True)
    if not tripo_tex_matches:
        tripo_tex_matches = glob.glob(os.path.join(TRIPO_DIR, name, "**", "*.png"), recursive=True)
    tripo_tex_path = tripo_tex_matches[0]

    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=glb_path)
    mesh_obj = max([o for o in bpy.data.objects if o.type == "MESH"], key=lambda o: len(o.data.vertices))

    # Original embedded Épée albedo (in Non-Color raw sRGB 0..1)
    orig_img = next(
        n.image
        for m in mesh_obj.data.materials
        if m and m.use_nodes
        for n in m.node_tree.nodes
        if n.type == "TEX_IMAGE" and n.image is not None
    )
    orig_img.colorspace_settings.name = "Non-Color"
    w, h = orig_img.size[0], orig_img.size[1]
    orig_alb = np.array(orig_img.pixels[:], dtype=np.float32).reshape((h, w, 4))

    cm, cw, ch = load_noncolor_rgba(cm_path)
    tripo, tw, th = load_noncolor_rgba(tripo_tex_path)
    assert (cw, ch) == (w, h) and (tw, th) == (w, h), f"Size mismatch: orig={(w,h)} cm={(cw,ch)} tripo={(tw,th)}"

    tripo_lum = 0.299 * tripo[:, :, 0] + 0.587 * tripo[:, :, 1] + 0.114 * tripo[:, :, 2]
    orig_lum = 0.299 * orig_alb[:, :, 0] + 0.587 * orig_alb[:, :, 1] + 0.114 * orig_alb[:, :, 2]
    # 7x7 box-smoothed tripo_lum so wire-mesh perforations (~0.58 avg) are never confused with the solid black rubber seal (~0.08 avg)
    tp = np.pad(tripo_lum, 3, mode="edge")
    tripo_lum_smooth = np.zeros_like(tripo_lum)
    for dy in range(7):
        for dx in range(7):
            tripo_lum_smooth += tp[dy:dy + h, dx:dx + w]
    tripo_lum_smooth /= 49.0

    out_cm = cm.copy()
    out_cm[:, :, 3] = 1.0

    # 1. Exact Tripo 2-color shoe mask inside the shoe coverage (B > 0.5)
    is_shoe = cm[:, :, 2] > 0.5
    # Crisp midpoint between Tripo's pure white upper (~0.82-0.96) and jet black outsole/laces/panel (~0.04-0.25)
    is_sec = is_shoe & (tripo_lum < 0.48)
    is_pri = is_shoe & (~is_sec)

    out_cm[is_pri, 0] = 0.0
    out_cm[is_pri, 1] = 1.0
    out_cm[is_pri, 2] = 1.0
    out_cm[is_sec, 0] = 1.0
    out_cm[is_sec, 1] = 0.0
    out_cm[is_sec, 2] = 1.0

    # 2. Refine front mask RG map using Tripo white wire-mesh (excludes ONLY solid black rubber seal!)
    is_mask_rg = (cm[:, :, 2] < 0.1) & ((cm[:, :, 0] > 0.002) | (cm[:, :, 1] > 0.002))
    # 3x3 smoothed luminance so we trim strictly the jet-black rubber seal without leaving a white gap next to it!
    tp3 = np.pad(tripo_lum, 1, mode="edge")
    tripo_lum_3 = (
        tp3[:-2, :-2] + tp3[:-2, 1:-1] + tp3[:-2, 2:]
        + tp3[1:-1, :-2] + tp3[1:-1, 1:-1] + tp3[1:-1, 2:]
        + tp3[2:, :-2] + tp3[2:, 1:-1] + tp3[2:, 2:]
    ) / 9.0
    rubber_seal = is_mask_rg & (tripo_lum_3 < 0.22)
    out_cm[rubber_seal, 0] = 0.0
    out_cm[rubber_seal, 1] = 0.0
    out_cm[rubber_seal, 2] = 0.0

    # Dilate valid front-mask RG coordinates by 4px into adjacent white wire-mesh pixels so flag colors go 100% flush to the black seal!
    front_valid = is_mask_rg & (~rubber_seal)
    is_wire_mesh = (~is_shoe) & (orig_lum < 0.42) & (tripo_lum_smooth > 0.38)
    for _ in range(4):
        empty_front = (~front_valid) & is_wire_mesh & (tripo_lum_3 >= 0.22)
        for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            fv_s = np.roll(np.roll(front_valid, dy, axis=0), dx, axis=1)
            fill = empty_front & fv_s
            if fill.any():
                out_cm[:, :, 0][fill] = np.roll(np.roll(out_cm[:, :, 0], dy, axis=0), dx, axis=1)[fill]
                out_cm[:, :, 1][fill] = np.roll(np.roll(out_cm[:, :, 1], dy, axis=0), dx, axis=1)[fill]
                out_cm[:, :, 2][fill] = 0.0
                front_valid[fill] = True
                empty_front = (~front_valid) & is_wire_mesh & (tripo_lum_3 >= 0.22)

    # 2b. Tag side/top wire-mesh shell (outside front RG oval, excluding shoes & black rubber seal) with B=0.25
    #     so full-shell masks (e.g. Italy Azzurri blue) can tint both front AND side white wire meshes!
    is_side_mesh = is_wire_mesh & (~front_valid)
    out_cm[is_side_mesh, 0] = 0.5
    out_cm[is_side_mesh, 1] = 0.5
    out_cm[is_side_mesh, 2] = 0.25

    # Save updated lossless custom_map.png
    out_img = bpy.data.images.new(f"cm_{name}", width=w, height=h, alpha=False)
    out_img.colorspace_settings.name = "Non-Color"
    out_img.pixels[:] = out_cm.ravel()
    out_img.filepath_raw = cm_path
    out_img.file_format = "PNG"
    bpy.context.scene.render.image_settings.color_mode = "RGB"
    bpy.context.scene.render.image_settings.color_depth = "8"
    out_img.save()

    # 3. Build clean White-Mesh Épée Base Texture (ONLY copy Tripo's painted white wire-mesh pixels
    #    where orig was dark wire mesh & Tripo turned it white; keep shoes, bib, rubber seal, jacket 100% original!)
    # Dilate by 2px softly so wire-mesh edge antialiasing blends cleanly without dark halo
    wm_f = is_wire_mesh.astype(np.float32)
    for _ in range(2):
        wm_f = np.maximum(
            wm_f,
            0.5 * np.maximum.reduce([
                np.roll(wm_f, 1, axis=0),
                np.roll(wm_f, -1, axis=0),
                np.roll(wm_f, 1, axis=1),
                np.roll(wm_f, -1, axis=1),
            ]),
        )
    wm_blend = np.clip(wm_f * 1.4, 0.0, 1.0)[:, :, None]
    white_mask_alb = orig_alb.copy()
    white_mask_alb[:, :, :3] = orig_alb[:, :, :3] * (1.0 - wm_blend) + tripo[:, :, :3] * wm_blend
    white_mask_alb[:, :, 3] = 1.0

    wm_path = os.path.join(V2_DIR, f"fencer_{name}_v2_albedo_whitemask.jpg")
    wm_img = bpy.data.images.new(f"wm_{name}", width=w, height=h, alpha=False)
    wm_img.colorspace_settings.name = "Non-Color"
    wm_img.pixels[:] = white_mask_alb.ravel()
    wm_img.filepath_raw = wm_path
    wm_img.file_format = "JPEG"
    bpy.context.scene.render.image_settings.color_mode = "RGB"
    bpy.context.scene.render.image_settings.quality = 95
    wm_img.save()

    print(
        f"[{name}] shoe_pri={int(is_pri.sum())} shoe_sec={int(is_sec.sum())} | "
        f"mask_seal_trimmed={int(rubber_seal.sum())} | wire_mesh_px={int(is_wire_mesh.sum())}"
    )

    # 4. Render 3D visual preview of BOTH: (a) White / University Red shoes, and (b) White-mesh mask!
    os.makedirs(PREVIEW_DIR, exist_ok=True)
    # Build White/University-Red preview texture matching our WGSL shader math
    prev_alb = white_mask_alb.copy()
    shade_det = np.clip(orig_lum / 0.78, 0.30, 1.14)
    # Primary white [0.93, 0.93, 0.93], Secondary University Red [0.78, 0.08, 0.16]
    prev_alb[is_pri, 0] = np.clip(0.93 * shade_det[is_pri], 0.0, 1.0)
    prev_alb[is_pri, 1] = np.clip(0.93 * shade_det[is_pri], 0.0, 1.0)
    prev_alb[is_pri, 2] = np.clip(0.93 * shade_det[is_pri], 0.0, 1.0)
    prev_alb[is_sec, 0] = np.clip(0.78 * shade_det[is_sec], 0.0, 1.0)
    prev_alb[is_sec, 1] = np.clip(0.08 * shade_det[is_sec], 0.0, 1.0)
    prev_alb[is_sec, 2] = np.clip(0.16 * shade_det[is_sec], 0.0, 1.0)

    prev_path = os.path.join(PREVIEW_DIR, f"prev_tex_{name}.jpg")
    prev_img = bpy.data.images.new(f"prev_{name}", width=w, height=h, alpha=False)
    prev_img.colorspace_settings.name = "Non-Color"
    prev_img.pixels[:] = prev_alb.ravel()
    prev_img.filepath_raw = prev_path
    prev_img.file_format = "JPEG"
    bpy.context.scene.render.image_settings.color_mode = "RGB"
    bpy.context.scene.render.image_settings.quality = 92
    prev_img.save()
    prev_loaded = bpy.data.images.load(prev_path)

    mat = mesh_obj.data.materials[0]
    for n in mat.node_tree.nodes:
        if n.type == "TEX_IMAGE":
            n.image = prev_loaded

    scene = bpy.context.scene
    scene.render.engine = "BLENDER_WORKBENCH"
    scene.display.shading.light = "STUDIO"
    scene.display.shading.color_type = "TEXTURE"
    scene.render.resolution_x = 512
    scene.render.resolution_y = 512
    cam_data = bpy.data.cameras.new("Cam")
    cam = bpy.data.objects.new("Cam", cam_data)
    scene.collection.objects.link(cam)
    scene.camera = cam

    # Shoe 3/4 preview
    target_s = Vector((-0.02, -0.02, 0.065))
    cam.location = Vector((-0.34, -0.44, 0.16))
    cam.rotation_euler = (target_s - cam.location).to_track_quat("-Z", "Y").to_euler()
    scene.render.filepath = os.path.join(PREVIEW_DIR, f"tripo_2color_{name}_shoes.png")
    bpy.ops.render.render(write_still=True)

    # Mask 3/4 preview
    target_m = Vector((0.0, -0.03, 1.60))
    cam.location = Vector((-0.34, -0.42, 1.66))
    cam.rotation_euler = (target_m - cam.location).to_track_quat("-Z", "Y").to_euler()
    scene.render.filepath = os.path.join(PREVIEW_DIR, f"tripo_2color_{name}_mask.png")
    bpy.ops.render.render(write_still=True)


def main():
    for name in MODELS:
        process_model(name)


if __name__ == "__main__":
    main()
