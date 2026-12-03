//! Headless 3D software renderer for `.replay.json` (`FNC1`) -> H.264 `.mp4` via `ffmpeg`.
//!
//! Renders exact `sim-core` 3D `BoneInstance` skeletons, torso prisms, elastic blades,
//! regulation piste markings, contact sparks, and an Olympic broadcast scoreboard with
//! zero browser or GUI dependencies.

use std::fs;
use std::io::Write;
use std::path::Path;
use std::process::{Command, Stdio};
use std::time::Instant;

use sim_core::fencer::{EN_GARDE_X, PISTE_HALF_LENGTH, PISTE_HALF_WIDTH};
use sim_core::{
    BoneInstance, BoutConfig, EventKind, InputState, MatchPhase, MatchState, PrismVertex, Vec3,
    Weapon,
};

pub const FRAME_W: usize = 1280;
pub const FRAME_H: usize = 720;

/// Options for rendering a `.replay.json` into an `.mp4` video.
pub struct RenderOptions {
    pub p1_name: String,
    pub p2_name: String,
    pub fps: u32,
}

#[derive(Clone, Copy)]
struct Spark {
    pos: Vec3,
    kind: EventKind,
    age: u32,
    max_age: u32,
}

/// Simple RGB24 framebuffer (`FRAME_W * FRAME_H * 3`).
struct Canvas {
    w: usize,
    h: usize,
    buf: Vec<u8>,
}

impl Canvas {
    fn new(w: usize, h: usize) -> Self {
        Self {
            w,
            h,
            buf: vec![0u8; w * h * 3],
        }
    }

    fn clear_stadium(&mut self) {
        let horizon = (self.h as f32) * 0.56;
        for y in 0..self.h {
            let yf = y as f32;
            let (r, g, b) = if yf < horizon {
                let t = yf / horizon;
                (
                    (10.0 + 11.0 * t) as u8,
                    (15.0 + 15.0 * t) as u8,
                    (26.0 + 20.0 * t) as u8,
                )
            } else {
                let t = (yf - horizon) / ((self.h as f32) - horizon).max(1.0);
                (
                    (18.0 - 8.0 * t) as u8,
                    (24.0 - 11.0 * t) as u8,
                    (36.0 - 16.0 * t) as u8,
                )
            };
            let row_start = y * self.w * 3;
            for x in 0..self.w {
                let idx = row_start + x * 3;
                self.buf[idx] = r;
                self.buf[idx + 1] = g;
                self.buf[idx + 2] = b;
            }
        }
    }

    #[inline]
    fn blend_pixel(&mut self, x: i32, y: i32, col: [u8; 3], alpha: f32) {
        if x < 0 || y < 0 || x >= self.w as i32 || y >= self.h as i32 {
            return;
        }
        let a = alpha.clamp(0.0, 1.0);
        let idx = ((y as usize) * self.w + (x as usize)) * 3;
        let inv = 1.0 - a;
        self.buf[idx] = (self.buf[idx] as f32 * inv + col[0] as f32 * a) as u8;
        self.buf[idx + 1] = (self.buf[idx + 1] as f32 * inv + col[1] as f32 * a) as u8;
        self.buf[idx + 2] = (self.buf[idx + 2] as f32 * inv + col[2] as f32 * a) as u8;
    }

    fn fill_rect(&mut self, x0: i32, y0: i32, w: i32, h: i32, col: [u8; 3], alpha: f32) {
        let sx = x0.max(0);
        let sy = y0.max(0);
        let ex = (x0 + w).min(self.w as i32);
        let ey = (y0 + h).min(self.h as i32);
        for y in sy..ey {
            for x in sx..ex {
                self.blend_pixel(x, y, col, alpha);
            }
        }
    }

    fn stroke_rect(&mut self, x0: i32, y0: i32, w: i32, h: i32, col: [u8; 3], alpha: f32) {
        self.fill_rect(x0, y0, w, 1, col, alpha);
        self.fill_rect(x0, y0 + h - 1, w, 1, col, alpha);
        self.fill_rect(x0, y0, 1, h, col, alpha);
        self.fill_rect(x0 + w - 1, y0, 1, h, col, alpha);
    }

    fn fill_circle(&mut self, cx: f32, cy: f32, r: f32, col: [u8; 3], alpha: f32) {
        let x0 = (cx - r - 1.0).floor() as i32;
        let x1 = (cx + r + 1.0).ceil() as i32;
        let y0 = (cy - r - 1.0).floor() as i32;
        let y1 = (cy + r + 1.0).ceil() as i32;
        for y in y0..=y1 {
            for x in x0..=x1 {
                let dx = x as f32 - cx;
                let dy = y as f32 - cy;
                let d = (dx * dx + dy * dy).sqrt();
                if d <= r + 1.0 {
                    let edge = (r + 1.0 - d).clamp(0.0, 1.0);
                    self.blend_pixel(x, y, col, alpha * edge);
                }
            }
        }
    }

    fn draw_ring(&mut self, cx: f32, cy: f32, r: f32, thickness: f32, col: [u8; 3], alpha: f32) {
        let outer = r + thickness * 0.5;
        let x0 = (cx - outer - 1.0).floor() as i32;
        let x1 = (cx + outer + 1.0).ceil() as i32;
        let y0 = (cy - outer - 1.0).floor() as i32;
        let y1 = (cy + outer + 1.0).ceil() as i32;
        for y in y0..=y1 {
            for x in x0..=x1 {
                let dx = x as f32 - cx;
                let dy = y as f32 - cy;
                let d = (dx * dx + dy * dy).sqrt();
                let dist = (d - r).abs();
                if dist <= thickness * 0.5 + 1.0 {
                    let edge = (thickness * 0.5 + 1.0 - dist).clamp(0.0, 1.0);
                    self.blend_pixel(x, y, col, alpha * edge);
                }
            }
        }
    }

    /// Draws an anti-aliased thick 2D capsule segment.
    #[allow(clippy::too_many_arguments)]
    fn draw_capsule(
        &mut self,
        x0: f32,
        y0: f32,
        x1: f32,
        y1: f32,
        radius: f32,
        col: [u8; 3],
        alpha: f32,
    ) {
        let r = radius.max(0.75);
        let min_x = (x0.min(x1) - r - 1.0).floor().max(0.0) as i32;
        let max_x = (x0.max(x1) + r + 1.0).ceil().min((self.w - 1) as f32) as i32;
        let min_y = (y0.min(y1) - r - 1.0).floor().max(0.0) as i32;
        let max_y = (y0.max(y1) + r + 1.0).ceil().min((self.h - 1) as f32) as i32;
        let dx = x1 - x0;
        let dy = y1 - y0;
        let len_sq = dx * dx + dy * dy;

        for y in min_y..=max_y {
            for x in min_x..=max_x {
                let px = x as f32 - x0;
                let py = y as f32 - y0;
                let t = if len_sq > 1e-6 {
                    ((px * dx + py * dy) / len_sq).clamp(0.0, 1.0)
                } else {
                    0.0
                };
                let cx = px - dx * t;
                let cy = py - dy * t;
                let dist = (cx * cx + cy * cy).sqrt();
                if dist <= r + 1.0 {
                    let edge = (r + 1.0 - dist).clamp(0.0, 1.0);
                    self.blend_pixel(x, y, col, alpha * edge);
                }
            }
        }
    }

    fn draw_text(&mut self, x: i32, y: i32, text: &str, scale: i32, col: [u8; 3], alpha: f32) {
        let s = scale.max(1);
        let mut cursor_x = x;
        for ch in text.chars() {
            let glyph = glyph_5x7(ch.to_ascii_uppercase());
            for (row, &bits) in glyph.iter().enumerate() {
                for col_idx in 0..5 {
                    if (bits >> (4 - col_idx)) & 1 != 0 {
                        self.fill_rect(
                            cursor_x + col_idx * s,
                            y + (row as i32) * s,
                            s,
                            s,
                            col,
                            alpha,
                        );
                    }
                }
            }
            cursor_x += 6 * s;
        }
    }

    fn draw_text_centered(
        &mut self,
        cx: i32,
        y: i32,
        text: &str,
        scale: i32,
        col: [u8; 3],
        alpha: f32,
    ) {
        let s = scale.max(1);
        let total_w = (text.chars().count() as i32) * 6 * s - s;
        self.draw_text(cx - total_w / 2, y, text, s, col, alpha);
    }
}

/// Perspective broadcast camera.
struct Camera {
    eye: Vec3,
    right: Vec3,
    up: Vec3,
    fwd: Vec3,
    focal: f32,
    cx: f32,
    cy: f32,
}

impl Camera {
    fn look_at(eye: Vec3, target: Vec3, w: usize, h: usize, fov_y_deg: f64) -> Self {
        let fwd = (target - eye).normalize_or(Vec3::new(0.0, 0.0, -1.0));
        let right = fwd.cross(Vec3::Y).normalize_or(Vec3::X);
        let up = right.cross(fwd).normalize_or(Vec3::Y);
        let half_rad = (fov_y_deg * 0.5).to_radians();
        let focal = ((h as f64) * 0.5 / half_rad.tan()) as f32;
        Self {
            eye,
            right,
            up,
            fwd,
            focal,
            cx: (w as f32) * 0.5,
            cy: (h as f32) * 0.5,
        }
    }

    /// Projects world-space point `p` into `(screen_x, screen_y, depth)`.
    fn project(&self, p: Vec3) -> Option<(f32, f32, f32)> {
        let rel = p - self.eye;
        let depth = rel.dot(self.fwd) as f32;
        if depth <= 0.15 {
            return None;
        }
        let vx = rel.dot(self.right) as f32;
        let vy = rel.dot(self.up) as f32;
        let sx = self.cx + (vx / depth) * self.focal;
        let sy = self.cy - (vy / depth) * self.focal;
        Some((sx, sy, depth))
    }

    fn draw_line_3d(
        &self,
        canvas: &mut Canvas,
        a: Vec3,
        b: Vec3,
        width: f32,
        col: [u8; 3],
        alpha: f32,
    ) {
        if let (Some((x0, y0, _)), Some((x1, y1, _))) = (self.project(a), self.project(b)) {
            canvas.draw_capsule(x0, y0, x1, y1, width, col, alpha);
        }
    }
}

fn bone_color(style: f32) -> ([u8; 3], f32) {
    let is_p2 = style >= 10.0;
    let part = (style % 10.0).round() as i32;
    match (is_p2, part) {
        // P1 (Cyan / Ice Blue)
        (false, 0) => ([56, 212, 245], 0.95),
        (false, 1) => ([122, 242, 255], 0.98),
        (false, 2) => ([232, 250, 255], 1.0),
        (false, 3) => ([77, 255, 184], 0.55),
        // P2 (Coral / Crimson)
        (true, 0) => ([255, 112, 92], 0.95),
        (true, 1) => ([255, 168, 145], 0.98),
        (true, 2) => ([255, 238, 232], 1.0),
        (true, 3) => ([255, 207, 92], 0.55),
        _ => ([200, 210, 225], 0.9),
    }
}

fn spark_color(kind: EventKind) -> [u8; 3] {
    match kind {
        EventKind::TipHit => [77, 255, 184],
        EventKind::BladeBeat => [255, 220, 96],
        EventKind::GuardBlock => [120, 210, 255],
        EventKind::BodyDeflect => [255, 145, 92],
        EventKind::CorpsACorpsHalt => [255, 96, 112],
        EventKind::BladeContact => [225, 240, 255],
    }
}

fn render_piste(cam: &Camera, canvas: &mut Canvas) {
    let l = PISTE_HALF_LENGTH;
    let w = PISTE_HALF_WIDTH;
    let rail_col = [82, 112, 148];
    let grid_col = [42, 58, 80];

    // Longitudinal rails & subtle centerline
    cam.draw_line_3d(
        canvas,
        Vec3::new(-l, 0.0, -w),
        Vec3::new(l, 0.0, -w),
        1.4,
        rail_col,
        0.85,
    );
    cam.draw_line_3d(
        canvas,
        Vec3::new(-l, 0.0, w),
        Vec3::new(l, 0.0, w),
        1.4,
        rail_col,
        0.85,
    );
    cam.draw_line_3d(
        canvas,
        Vec3::new(-l, 0.0, 0.0),
        Vec3::new(l, 0.0, 0.0),
        0.9,
        grid_col,
        0.55,
    );

    // 1-meter tick grid across the 14 m strip
    for m in -7i32..=7 {
        let x = m as f64;
        let (col, width, alpha) = if m == 0 {
            ([230, 240, 255], 1.6, 0.85)
        } else if (x.abs() - EN_GARDE_X).abs() < 0.01 {
            ([94, 231, 246], 1.5, 0.80)
        } else if m.abs() == 5 {
            ([255, 207, 92], 1.4, 0.78)
        } else if m.abs() == 7 {
            ([255, 102, 102], 1.8, 0.90)
        } else {
            (grid_col, 0.9, 0.45)
        };
        cam.draw_line_3d(
            canvas,
            Vec3::new(x, 0.0, -w),
            Vec3::new(x, 0.0, w),
            width,
            col,
            alpha,
        );
    }
}

fn render_torso_prisms(cam: &Camera, canvas: &mut Canvas, verts: &[PrismVertex]) {
    const EDGES: [(usize, usize); 12] = [
        (0, 1),
        (1, 2),
        (2, 3),
        (3, 0),
        (4, 5),
        (5, 6),
        (6, 7),
        (7, 4),
        (0, 4),
        (1, 5),
        (2, 6),
        (3, 7),
    ];
    for chunk in verts.as_chunks::<8>().0 {
        let (col, alpha) = bone_color(chunk[0].style);
        for &(i, j) in &EDGES {
            let a = Vec3::new(
                chunk[i].pos[0] as f64,
                chunk[i].pos[1] as f64,
                chunk[i].pos[2] as f64,
            );
            let b = Vec3::new(
                chunk[j].pos[0] as f64,
                chunk[j].pos[1] as f64,
                chunk[j].pos[2] as f64,
            );
            cam.draw_line_3d(canvas, a, b, 1.4, col, alpha * 0.88);
        }
    }
}

fn render_bones(cam: &Camera, canvas: &mut Canvas, bones: &[BoneInstance]) {
    struct ProjectedBone {
        depth: f32,
        x0: f32,
        y0: f32,
        x1: f32,
        y1: f32,
        r: f32,
        col: [u8; 3],
        alpha: f32,
    }
    // Painter's sort back-to-front by midpoint depth
    let mut projected: Vec<ProjectedBone> = Vec::with_capacity(bones.len());
    for b in bones {
        let a = Vec3::new(b.start[0] as f64, b.start[1] as f64, b.start[2] as f64);
        let c = Vec3::new(b.end[0] as f64, b.end[1] as f64, b.end[2] as f64);
        if let (Some((x0, y0, d0)), Some((x1, y1, d1))) = (cam.project(a), cam.project(c)) {
            let depth = 0.5 * (d0 + d1);
            let r = ((b.radius / depth) * cam.focal).clamp(1.2, 28.0);
            let (col, alpha) = bone_color(b.style);
            projected.push(ProjectedBone {
                depth,
                x0,
                y0,
                x1,
                y1,
                r,
                col,
                alpha,
            });
        }
    }
    projected.sort_by(|a, b| b.depth.total_cmp(&a.depth));
    for p in projected {
        canvas.draw_capsule(p.x0, p.y0, p.x1, p.y1, p.r, p.col, p.alpha);
    }
}

fn render_sparks(cam: &Camera, canvas: &mut Canvas, sparks: &[Spark]) {
    for s in sparks {
        if let Some((sx, sy, depth)) = cam.project(s.pos) {
            let frac = (s.age as f32) / (s.max_age as f32);
            let alpha = (1.0 - frac).clamp(0.0, 1.0);
            let r = ((0.03 + 0.14 * frac) / depth) * cam.focal;
            let col = spark_color(s.kind);
            canvas.draw_ring(sx, sy, r.clamp(3.0, 44.0), 2.4, col, alpha * 0.9);
            if matches!(s.kind, EventKind::TipHit) {
                canvas.fill_circle(sx, sy, (r * 0.35).clamp(2.0, 12.0), col, alpha * 0.75);
            }
        }
    }
}

fn render_hud(
    canvas: &mut Canvas,
    state: &MatchState,
    opts: &RenderOptions,
    tick: u32,
    total_ticks: u32,
    hash_verified: bool,
) {
    // Top-center Olympic Scoreboard
    let sb_w = 580;
    let sb_h = 84;
    let sb_x = (FRAME_W as i32 - sb_w) / 2;
    let sb_y = 18;
    canvas.fill_rect(sb_x, sb_y, sb_w, sb_h, [10, 16, 26], 0.84);
    canvas.stroke_rect(sb_x, sb_y, sb_w, sb_h, [68, 96, 132], 0.90);

    // P1 & P2 scoring lamps (Green/Red for valid target, White for Foil off-target)
    let p1_lamp_col = if state.scoring_lights[0] {
        [68, 255, 168]
    } else if state.off_target_lights[0] {
        [242, 246, 255]
    } else {
        [28, 42, 56]
    };
    let p2_lamp_col = if state.scoring_lights[1] {
        [255, 86, 86]
    } else if state.off_target_lights[1] {
        [242, 246, 255]
    } else {
        [48, 28, 34]
    };
    canvas.fill_rect(sb_x + 12, sb_y + 12, 22, 60, p1_lamp_col, 0.95);
    canvas.fill_rect(sb_x + sb_w - 34, sb_y + 12, 22, 60, p2_lamp_col, 0.95);

    // Names & scores
    let p1_label: String = opts.p1_name.chars().take(14).collect();
    let p2_label: String = opts.p2_name.chars().take(14).collect();
    canvas.draw_text(sb_x + 44, sb_y + 14, &p1_label, 2, [94, 231, 246], 0.95);
    canvas.draw_text(
        sb_x + 44,
        sb_y + 38,
        &format!("{:02}", state.scores[0]),
        4,
        [235, 248, 255],
        1.0,
    );

    let p2_name_w = (p2_label.chars().count() as i32) * 12;
    canvas.draw_text(
        sb_x + sb_w - 44 - p2_name_w,
        sb_y + 14,
        &p2_label,
        2,
        [255, 128, 108],
        0.95,
    );
    canvas.draw_text(
        sb_x + sb_w - 44 - 46,
        sb_y + 38,
        &format!("{:02}", state.scores[1]),
        4,
        [255, 240, 236],
        1.0,
    );

    // Center clock
    let total_sec = state.bout_clock_secs.max(0.0).ceil() as u32;
    let clock_str = format!("{}:{:02}", total_sec / 60, total_sec % 60);
    let clock_col = if state.priority_fencer.is_some() {
        [255, 207, 92]
    } else {
        [235, 244, 255]
    };
    canvas.draw_text_centered(FRAME_W as i32 / 2, sb_y + 14, &clock_str, 4, clock_col, 1.0);

    // Phase / Priority / Foil & Sabre RoW banner
    let has_row = matches!(state.weapon, Weapon::Foil | Weapon::Sabre);
    let phase_str = if has_row && matches!(state.phase, MatchPhase::Fence) {
        if let Some(p) = state.priority_fencer {
            format!("PRIORITY: P{}", p + 1)
        } else if let Some(idx) = state.foil_row.owner.as_idx() {
            format!(
                "ROW: P{} ({})",
                idx + 1,
                state.foil_row.reason.label().to_ascii_uppercase()
            )
        } else {
            "ROW: NEUTRAL".to_string()
        }
    } else {
        state.phase_label().to_ascii_uppercase()
    };
    let phase_col = if state.priority_fencer.is_some()
        || !matches!(state.phase, MatchPhase::Fence)
        || (has_row && state.foil_row.owner.as_idx().is_some())
    {
        [255, 207, 92]
    } else {
        [152, 184, 214]
    };
    canvas.draw_text_centered(
        FRAME_W as i32 / 2,
        sb_y + 56,
        &phase_str,
        2,
        phase_col,
        0.95,
    );

    // Bottom status bar
    let weapon_tag = match state.weapon {
        Weapon::Epee => "EPEE",
        Weapon::Foil => "FOIL",
        Weapon::Sabre => "SABRE",
    };
    let footer = format!(
        "{} {}T  |  TICK {:04}/{:04}  |  {}",
        weapon_tag,
        state.bout_config.score_limit,
        tick,
        total_ticks,
        if hash_verified {
            "HASH VERIFIED"
        } else {
            "REPLAY"
        }
    );
    let text_w = (footer.chars().count() as i32) * 12;
    let box_w = text_w + 20;
    let box_x = FRAME_W as i32 - box_w - 14;
    canvas.fill_rect(box_x, FRAME_H as i32 - 34, box_w, 24, [10, 16, 26], 0.72);
    canvas.draw_text(
        box_x + 10,
        FRAME_H as i32 - 28,
        &footer,
        2,
        if hash_verified {
            [77, 255, 184]
        } else {
            [180, 200, 220]
        },
        0.92,
    );
}

/// Renders a `.replay.json` (`FNC1`) directly to an H.264 `.mp4` via `ffmpeg`.
#[allow(clippy::too_many_arguments)]
pub fn render_replay_to_mp4(
    weapon: Weapon,
    seed: u64,
    score_limit: u8,
    bout_duration_secs: f64,
    blade_segments: usize,
    expected_hash: &str,
    frames: &[(InputState, InputState)],
    out_path: &str,
    opts: &RenderOptions,
) -> Result<(), String> {
    if let Some(parent) = Path::new(out_path).parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent).map_err(|e| format!("mkdir error: {e}"))?;
        }
    }

    // First pass: verify hash so badge is accurate throughout video
    let mut check_state = MatchState::with_blade_segments(weapon, seed, blade_segments);
    check_state.bout_config = BoutConfig {
        score_limit,
        bout_duration_secs,
        ..BoutConfig::default()
    };
    check_state.bout_clock_secs = bout_duration_secs;
    for &(i1, i2) in frames {
        check_state.step(i1, i2);
    }
    let computed_hash = format!("{:016x}", check_state.state_hash());
    let hash_verified = computed_hash == expected_hash;

    let mut ffmpeg = Command::new("ffmpeg")
        .args([
            "-y",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            &format!("{FRAME_W}x{FRAME_H}"),
            "-r",
            &opts.fps.to_string(),
            "-i",
            "-",
            "-c:v",
            "libx264",
            "-preset",
            "fast",
            "-crf",
            "20",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            out_path,
        ])
        .stdin(Stdio::piped())
        .spawn()
        .map_err(|e| format!("failed to launch ffmpeg (is ffmpeg installed?): {e}"))?;

    let mut stdin = ffmpeg
        .stdin
        .take()
        .ok_or_else(|| "failed to capture ffmpeg stdin".to_string())?;

    let t0 = Instant::now();
    let mut state = MatchState::with_blade_segments(weapon, seed, blade_segments);
    state.bout_config = BoutConfig {
        score_limit,
        bout_duration_secs,
        ..BoutConfig::default()
    };
    state.bout_clock_secs = bout_duration_secs;

    let mut canvas = Canvas::new(FRAME_W, FRAME_H);
    let mut bones: Vec<BoneInstance> = Vec::with_capacity(48);
    let mut prisms: Vec<PrismVertex> = Vec::with_capacity(16);
    let mut sparks: Vec<Spark> = Vec::new();
    let mut smooth_mid_x = 0.0_f64;
    let mut smooth_cam_z = 5.6_f64;

    let total_ticks = frames.len() as u32;
    // Render frame 0 + each simulated tick + 45 trailing hold frames on final state
    let total_video_frames = frames.len() + 45;

    for frame_idx in 0..total_video_frames {
        if frame_idx > 0 && frame_idx <= frames.len() {
            let (i1, i2) = frames[frame_idx - 1];
            state.step(i1, i2);
            if let Some(ev) = state.tick_event {
                sparks.push(Spark {
                    pos: ev.pos,
                    kind: ev.kind,
                    age: 0,
                    max_age: if matches!(ev.kind, EventKind::TipHit) {
                        28
                    } else {
                        16
                    },
                });
            }
        }

        for s in &mut sparks {
            s.age += 1;
        }
        sparks.retain(|s| s.age < s.max_age);

        let mid_x = 0.5 * (state.fencers[0].root_x + state.fencers[1].root_x);
        let dist = (state.fencers[1].root_x - state.fencers[0].root_x).abs();
        let target_z = (dist * 0.92 + 3.2).clamp(4.4, 9.6);
        smooth_mid_x += (mid_x - smooth_mid_x) * 0.14;
        smooth_cam_z += (target_z - smooth_cam_z) * 0.10;

        let cam = Camera::look_at(
            Vec3::new(smooth_mid_x, 1.68, smooth_cam_z),
            Vec3::new(smooth_mid_x, 0.96, 0.0),
            FRAME_W,
            FRAME_H,
            42.0,
        );

        canvas.clear_stadium();
        render_piste(&cam, &mut canvas);

        // Subtle floor contact shadows under fencers
        for f in &state.fencers {
            if let Some((sx, sy, depth)) = cam.project(Vec3::new(f.root_x, 0.01, 0.0)) {
                let rx = ((0.30 / depth) * cam.focal).clamp(8.0, 48.0);
                canvas.draw_capsule(
                    sx - rx * 0.6,
                    sy,
                    sx + rx * 0.6,
                    sy,
                    rx * 0.22,
                    [4, 7, 12],
                    0.55,
                );
            }
        }

        state.write_bones(&mut bones);
        state.write_torso_prisms(&mut prisms);
        render_torso_prisms(&cam, &mut canvas, &prisms);
        render_bones(&cam, &mut canvas, &bones);
        render_sparks(&cam, &mut canvas, &sparks);
        render_hud(
            &mut canvas,
            &state,
            opts,
            state.tick.min(total_ticks),
            total_ticks,
            hash_verified,
        );

        stdin
            .write_all(&canvas.buf)
            .map_err(|e| format!("ffmpeg pipe write error: {e}"))?;
    }

    drop(stdin);
    let status = ffmpeg
        .wait()
        .map_err(|e| format!("ffmpeg wait error: {e}"))?;
    if !status.success() {
        return Err(format!("ffmpeg exited with status {status}"));
    }

    let elapsed = t0.elapsed().as_secs_f64().max(1e-3);
    println!(
        "Rendered {out_path} ({total_video_frames} frames @ {} fps in {:.2}s, {:.0} render fps) | score={}-{} | hash={} ({})",
        opts.fps,
        elapsed,
        (total_video_frames as f64) / elapsed,
        state.scores[0],
        state.scores[1],
        computed_hash,
        if hash_verified { "HASH VERIFIED" } else { "MISMATCH" }
    );
    Ok(())
}

/// Minimal 5x7 uppercase bitmap font (each byte's low 5 bits = row pixels).
fn glyph_5x7(c: char) -> [u8; 7] {
    match c {
        '0' => [0x0E, 0x11, 0x13, 0x15, 0x19, 0x11, 0x0E],
        '1' => [0x04, 0x0C, 0x04, 0x04, 0x04, 0x04, 0x0E],
        '2' => [0x0E, 0x11, 0x01, 0x02, 0x04, 0x08, 0x1F],
        '3' => [0x1E, 0x01, 0x01, 0x0E, 0x01, 0x01, 0x1E],
        '4' => [0x02, 0x06, 0x0A, 0x12, 0x1F, 0x02, 0x02],
        '5' => [0x1F, 0x10, 0x1E, 0x01, 0x01, 0x11, 0x0E],
        '6' => [0x06, 0x08, 0x10, 0x1E, 0x11, 0x11, 0x0E],
        '7' => [0x1F, 0x01, 0x02, 0x04, 0x08, 0x08, 0x08],
        '8' => [0x0E, 0x11, 0x11, 0x0E, 0x11, 0x11, 0x0E],
        '9' => [0x0E, 0x11, 0x11, 0x0F, 0x01, 0x02, 0x0C],
        'A' => [0x0E, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11],
        'B' => [0x1E, 0x11, 0x11, 0x1E, 0x11, 0x11, 0x1E],
        'C' => [0x0E, 0x11, 0x10, 0x10, 0x10, 0x11, 0x0E],
        'D' => [0x1C, 0x12, 0x11, 0x11, 0x11, 0x12, 0x1C],
        'E' => [0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x1F],
        'F' => [0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x10],
        'G' => [0x0E, 0x11, 0x10, 0x17, 0x11, 0x11, 0x0F],
        'H' => [0x11, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11],
        'I' => [0x0E, 0x04, 0x04, 0x04, 0x04, 0x04, 0x0E],
        'J' => [0x07, 0x02, 0x02, 0x02, 0x12, 0x12, 0x0C],
        'K' => [0x11, 0x12, 0x14, 0x18, 0x14, 0x12, 0x11],
        'L' => [0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x1F],
        'M' => [0x11, 0x1B, 0x15, 0x15, 0x11, 0x11, 0x11],
        'N' => [0x11, 0x19, 0x15, 0x13, 0x11, 0x11, 0x11],
        'O' => [0x0E, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E],
        'P' => [0x1E, 0x11, 0x11, 0x1E, 0x10, 0x10, 0x10],
        'Q' => [0x0E, 0x11, 0x11, 0x11, 0x15, 0x12, 0x0D],
        'R' => [0x1E, 0x11, 0x11, 0x1E, 0x14, 0x12, 0x11],
        'S' => [0x0F, 0x10, 0x10, 0x0E, 0x01, 0x01, 0x1E],
        'T' => [0x1F, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04],
        'U' => [0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E],
        'V' => [0x11, 0x11, 0x11, 0x11, 0x11, 0x0A, 0x04],
        'W' => [0x11, 0x11, 0x11, 0x15, 0x15, 0x1B, 0x11],
        'X' => [0x11, 0x11, 0x0A, 0x04, 0x0A, 0x11, 0x11],
        'Y' => [0x11, 0x11, 0x0A, 0x04, 0x04, 0x04, 0x04],
        'Z' => [0x1F, 0x01, 0x02, 0x04, 0x08, 0x10, 0x1F],
        ':' => [0x00, 0x04, 0x04, 0x00, 0x04, 0x04, 0x00],
        '-' => [0x00, 0x00, 0x00, 0x1F, 0x00, 0x00, 0x00],
        '/' => [0x01, 0x02, 0x02, 0x04, 0x08, 0x08, 0x10],
        '|' => [0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04],
        '(' => [0x02, 0x04, 0x08, 0x08, 0x08, 0x04, 0x02],
        ')' => [0x08, 0x04, 0x02, 0x02, 0x02, 0x04, 0x08],
        '!' => [0x04, 0x04, 0x04, 0x04, 0x04, 0x00, 0x04],
        '.' => [0x00, 0x00, 0x00, 0x00, 0x00, 0x0C, 0x0C],
        '_' => [0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x1F],
        '*' => [0x00, 0x15, 0x0E, 0x1F, 0x0E, 0x15, 0x00],
        _ => [0x00; 7],
    }
}
