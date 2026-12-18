//! 480 Hz Continuous Collision Detection (CCD) via swept-segment capsule intersection
//! for blade-on-blade contact, forte-beats-foible impulses, and bell-guard blocks.

use crate::blade::{BladeState, GUARD_RADIUS};
use crate::fencer::{FencerState, SkeletonPose};
use crate::input::GuardLine;
use crate::math::{clamp, Fnv1a64, Vec3};

/// Bell-guard cup forward depth along the blade forte (meters), matching `BladeState::write_bones`.
pub const BELL_GUARD_DEPTH: f64 = 0.045;

/// Computes the swept 3D capsule endpoints `((prev_back, prev_front), (curr_back, curr_front))`
/// of a fencer's circular bell-guard cup extending forward by `guard_depth` from `nodes[0]`.
pub fn bell_guard_segments(
    blade: &BladeState,
    facing: f64,
    guard_depth: f64,
) -> ((Vec3, Vec3), (Vec3, Vec3)) {
    let fallback = Vec3::new(facing, 0.0, 0.0);
    let prev_a = blade.prev_nodes[0];
    let curr_a = blade.nodes[0];
    if guard_depth <= 1e-6 {
        return ((prev_a, prev_a), (curr_a, curr_a));
    }
    let prev_dir = (blade.prev_nodes[1] - blade.prev_nodes[0]).normalize_or(fallback);
    let curr_dir = (blade.nodes[1] - blade.nodes[0]).normalize_or(fallback);
    let prev_b = prev_a + prev_dir.scale(guard_depth);
    let curr_b = curr_a + curr_dir.scale(guard_depth);
    ((prev_a, prev_b), (curr_a, curr_b))
}

/// Returns `true` if `attacker_blade`'s tip segment or swept tip trajectory intersects
/// `defender_blade`'s bell-guard cup during this sub-step.
pub fn tip_blocked_by_bell_guard(
    attacker_blade: &BladeState,
    defender_blade: &BladeState,
    defender_facing: f64,
    guard_radius: f64,
) -> bool {
    let ((g_prev_a, g_prev_b), (g_curr_a, g_curr_b)) =
        bell_guard_segments(defender_blade, defender_facing, BELL_GUARD_DEPTH);
    let tip_node = attacker_blade.segments;
    let tip_seg = tip_node - 1;
    let tip_r = 0.014;
    let r_sum = guard_radius + tip_r;

    // 1. Swept tip segment against swept bell-guard cup
    if let Some(hit) = swept_segment_capsule_ccd(
        attacker_blade.prev_nodes[tip_seg],
        attacker_blade.prev_nodes[tip_node],
        attacker_blade.nodes[tip_seg],
        attacker_blade.nodes[tip_node],
        g_prev_a,
        g_prev_b,
        g_curr_a,
        g_curr_b,
        r_sum,
    ) {
        if hit.u_a >= attacker_blade.tip_button_u() * 0.75 {
            return true;
        }
    }

    // 2. Swept tip point trajectory (prev_tip -> curr_tip) against bell-guard cup
    //    (catches high-speed axial tunneling in a single sub-step)
    let (_, _, _, _, dist_sq) = closest_points_segments(
        attacker_blade.prev_nodes[tip_node],
        attacker_blade.nodes[tip_node],
        g_curr_a,
        g_curr_b,
    );
    dist_sq <= r_sum * r_sum
}

/// Sabre knuckle-bow / finger-guard capsule radius (meters).
pub const SABRE_FINGER_GUARD_RADIUS: f64 = 0.044;

/// Computes the 3D capsule endpoints `(guard_front, guard_pommel)` of a Sabre's curved
/// knuckle-bow finger guard. Unlike Foil and Épée's circular bell guard, the Sabre knuckle-bow
/// is rigidly attached to the hilt/blade (running along `-blade_dir` from the bell guard back to
/// the pommel, offset strictly orthogonal to `blade_dir` on the knuckle side of the grip) so its
/// orientation follows the blade rather than the fencer's forearm.
#[inline]
pub fn sabre_finger_guard_segment(
    facing: f64,
    wrist_pos: Vec3,
    blade_dir: Vec3,
    guard_line: GuardLine,
) -> (Vec3, Vec3) {
    sabre_finger_guard_segment_handed(facing, 1.0, wrist_pos, blade_dir, guard_line)
}

#[inline]
pub fn sabre_finger_guard_segment_handed(
    facing: f64,
    handedness: f64,
    wrist_pos: Vec3,
    blade_dir: Vec3,
    guard_line: GuardLine,
) -> (Vec3, Vec3) {
    let bdir = blade_dir.normalize_or(Vec3::new(facing, 0.0, 0.0));
    let right = Vec3::new(0.0, 0.0, facing * handedness);
    let up = Vec3::Y;
    let raw_shield = match guard_line {
        GuardLine::Sixte => right,
        GuardLine::Tierce => (right + up.scale(0.25)).normalize_or(right),
        GuardLine::Quarte => -right,
        GuardLine::Prime => (-right + up.scale(0.35)).normalize_or(-right),
        GuardLine::Octave => (right + up.scale(-0.45)).normalize_or(right),
        GuardLine::Seconde => (right + up.scale(-0.55)).normalize_or(right),
        GuardLine::Septime => (-right + up.scale(-0.45)).normalize_or(-right),
        GuardLine::Quinte => (up + right.scale(0.25)).normalize_or(up),
    };
    let orth = raw_shield - bdir.scale(raw_shield.dot(bdir));
    let fallback = bdir.cross(right).scale(handedness).normalize_or(up);
    let shield_dir = orth.normalize_or(fallback);
    let offset = shield_dir.scale(0.056);
    let guard_front = wrist_pos + bdir.scale(0.03) + offset;
    let guard_pommel = wrist_pos - bdir.scale(0.14) + offset;
    (guard_front, guard_pommel)
}

/// Torso vertical capsule radius (meters) used for corps-à-corps separation.
pub const TORSO_CAPSULE_RADIUS: f64 = 0.20;

/// Anatomical target zone for blade-body deflection and weapon target masks (Phase 4 & 7).
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TargetZone {
    Torso = 0,
    Mask = 1,
    Arm = 2,
    Leg = 3,
}

/// A single anatomical collision capsule on a fencer's body.
#[derive(Clone, Copy, Debug)]
pub struct BodyCapsule {
    pub prev_a: Vec3,
    pub prev_b: Vec3,
    pub curr_a: Vec3,
    pub curr_b: Vec3,
    pub radius: f64,
    pub zone: TargetZone,
}

/// Builds the 10 swept anatomical capsules (torso, mask, 4 arm segments, 4 leg segments) for a fencer.
/// Capsule radii scale linearly with `curr.body_scale` (and segment lengths already scale linearly),
/// producing exact $s^2$ target hitbox surface area scaling per the v6 biomechanics spec.
pub fn fencer_body_capsules(prev: &SkeletonPose, curr: &SkeletonPose) -> [BodyCapsule; 10] {
    let s = if curr.body_scale > 0.0 {
        curr.body_scale
    } else {
        1.0
    };
    [
        BodyCapsule {
            prev_a: prev.pelvis,
            prev_b: prev.chest,
            curr_a: curr.pelvis,
            curr_b: curr.chest,
            radius: 0.145 * s,
            zone: TargetZone::Torso,
        },
        BodyCapsule {
            prev_a: prev.neck,
            prev_b: prev.head_top,
            curr_a: curr.neck,
            curr_b: curr.head_top,
            radius: 0.105 * s,
            zone: TargetZone::Mask,
        },
        BodyCapsule {
            prev_a: prev.sword_shoulder,
            prev_b: prev.sword_elbow,
            curr_a: curr.sword_shoulder,
            curr_b: curr.sword_elbow,
            radius: 0.055 * s,
            zone: TargetZone::Arm,
        },
        BodyCapsule {
            prev_a: prev.sword_elbow,
            prev_b: prev.sword_wrist,
            curr_a: curr.sword_elbow,
            curr_b: curr.sword_wrist,
            radius: 0.045 * s,
            zone: TargetZone::Arm,
        },
        BodyCapsule {
            prev_a: prev.off_shoulder,
            prev_b: prev.off_elbow,
            curr_a: curr.off_shoulder,
            curr_b: curr.off_elbow,
            radius: 0.052 * s,
            zone: TargetZone::Arm,
        },
        BodyCapsule {
            prev_a: prev.off_elbow,
            prev_b: prev.off_hand,
            curr_a: curr.off_elbow,
            curr_b: curr.off_hand,
            radius: 0.042 * s,
            zone: TargetZone::Arm,
        },
        BodyCapsule {
            prev_a: prev.front_hip,
            prev_b: prev.front_knee,
            curr_a: curr.front_hip,
            curr_b: curr.front_knee,
            radius: 0.075 * s,
            zone: TargetZone::Leg,
        },
        BodyCapsule {
            prev_a: prev.front_knee,
            prev_b: prev.front_ankle,
            curr_a: curr.front_knee,
            curr_b: curr.front_ankle,
            radius: 0.058 * s,
            zone: TargetZone::Leg,
        },
        BodyCapsule {
            prev_a: prev.rear_hip,
            prev_b: prev.rear_knee,
            curr_a: curr.rear_hip,
            curr_b: curr.rear_knee,
            radius: 0.075 * s,
            zone: TargetZone::Leg,
        },
        BodyCapsule {
            prev_a: prev.rear_knee,
            prev_b: prev.rear_ankle,
            curr_a: curr.rear_knee,
            curr_b: curr.rear_ankle,
            radius: 0.058 * s,
            zone: TargetZone::Leg,
        },
    ]
}

/// Structured simulation event emitted for rulesets and Replay Theater / Sandbox markers.
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EventKind {
    BladeContact = 0,
    BladeBeat = 1,
    GuardBlock = 2,
    CorpsACorpsHalt = 3,
    BodyDeflect = 4,
    TipHit = 5,
}

/// Detected valid axial tip switch impact against an opponent body capsule.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TipHit {
    pub zone: TargetZone,
    pub pos: Vec3,
    pub intensity: f64,
    /// Opponent body capsule index (`0..10` from `fencer_body_capsules`).
    pub cap_idx: usize,
    /// Parametric coordinate `[0, 1]` along the opponent body capsule centerline.
    pub u_b: f64,
    /// Vector from the capsule centerline at `u_b` to the contact surface point.
    pub surface_offset: Vec3,
    /// Outward surface normal on the opponent's body (points FROM body toward attacker).
    pub outward_normal: Vec3,
    /// Lateral tip speed relative to the target at impact (m/s), used to scale soft-jacket strain tolerance.
    pub impact_v_lat: f64,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SimEvent {
    pub tick: u32,
    pub kind: EventKind,
    pub pos: Vec3,
    pub intensity: f64,
    /// Normalized position along P1 blade `[0.0 = forte .. 1.0 = foible]`.
    pub p1_u: f64,
    /// Normalized position along P2 blade `[0.0 = forte .. 1.0 = foible]`.
    pub p2_u: f64,
}

impl SimEvent {
    pub fn hash_into(&self, h: &mut Fnv1a64) {
        h.write_u32(self.tick);
        h.write_u8(self.kind as u8);
        h.write_vec3(self.pos);
        h.write_f64(self.intensity);
        h.write_f64(self.p1_u);
        h.write_f64(self.p2_u);
    }
}

/// Closest points between two 3D line segments `p0-p1` and `q0-q1`.
/// Returns `(s, t, c1, c2, dist_sq)` with `s, t in [0, 1]`.
pub fn closest_points_segments(
    p0: Vec3,
    p1: Vec3,
    q0: Vec3,
    q1: Vec3,
) -> (f64, f64, Vec3, Vec3, f64) {
    let d1 = p1 - p0;
    let d2 = q1 - q0;
    let r = p0 - q0;
    let a = d1.dot(d1);
    let e = d2.dot(d2);
    let f = d2.dot(r);

    let (s, t) = if a <= 1e-14 && e <= 1e-14 {
        (0.0, 0.0)
    } else if a <= 1e-14 {
        (0.0, clamp(f / e, 0.0, 1.0))
    } else {
        let c = d1.dot(r);
        if e <= 1e-14 {
            (clamp(-c / a, 0.0, 1.0), 0.0)
        } else {
            let b = d1.dot(d2);
            let denom = a * e - b * b;
            let mut s = if denom.abs() > 1e-14 {
                clamp((b * f - c * e) / denom, 0.0, 1.0)
            } else {
                0.0
            };
            let mut t = (b * s + f) / e;
            if t < 0.0 {
                t = 0.0;
                s = clamp(-c / a, 0.0, 1.0);
            } else if t > 1.0 {
                t = 1.0;
                s = clamp((b - c) / a, 0.0, 1.0);
            }
            (s, t)
        }
    };

    let c1 = p0 + d1.scale(s);
    let c2 = q0 + d2.scale(t);
    let diff = c1 - c2;
    (s, t, c1, c2, diff.length_sq())
}

/// Swept-segment capsule CCD result across one sub-step (`toi in [0, 1]`).
#[derive(Clone, Copy, Debug)]
pub struct SweptSegmentHit {
    pub toi: f64,
    pub u_a: f64,
    pub u_b: f64,
    pub point_a: Vec3,
    pub point_b: Vec3,
    pub normal: Vec3, // unit vector pointing from A toward B
    pub penetration: f64,
}

/// Checks whether two linearly swept segments `(a0_prev..a1_prev -> a0_curr..a1_curr)`
/// and `(b0_prev..b1_prev -> b0_curr..b1_curr)` come within `combined_radius` during `[0, 1]`.
#[allow(clippy::too_many_arguments)]
pub fn swept_segment_capsule_ccd(
    a0_prev: Vec3,
    a1_prev: Vec3,
    a0_curr: Vec3,
    a1_curr: Vec3,
    b0_prev: Vec3,
    b1_prev: Vec3,
    b0_curr: Vec3,
    b1_curr: Vec3,
    combined_radius: f64,
) -> Option<SweptSegmentHit> {
    // 1. Fast swept AABB broadphase
    let pad = combined_radius + 0.002;
    let a_min_x = a0_prev.x.min(a1_prev.x).min(a0_curr.x).min(a1_curr.x) - pad;
    let a_max_x = a0_prev.x.max(a1_prev.x).max(a0_curr.x).max(a1_curr.x) + pad;
    let b_min_x = b0_prev.x.min(b1_prev.x).min(b0_curr.x).min(b1_curr.x);
    let b_max_x = b0_prev.x.max(b1_prev.x).max(b0_curr.x).max(b1_curr.x);
    if a_max_x < b_min_x || b_max_x < a_min_x {
        return None;
    }

    let a_min_y = a0_prev.y.min(a1_prev.y).min(a0_curr.y).min(a1_curr.y) - pad;
    let a_max_y = a0_prev.y.max(a1_prev.y).max(a0_curr.y).max(a1_curr.y) + pad;
    let b_min_y = b0_prev.y.min(b1_prev.y).min(b0_curr.y).min(b1_curr.y);
    let b_max_y = b0_prev.y.max(b1_prev.y).max(b0_curr.y).max(b1_curr.y);
    if a_max_y < b_min_y || b_max_y < a_min_y {
        return None;
    }

    let a_min_z = a0_prev.z.min(a1_prev.z).min(a0_curr.z).min(a1_curr.z) - pad;
    let a_max_z = a0_prev.z.max(a1_prev.z).max(a0_curr.z).max(a1_curr.z) + pad;
    let b_min_z = b0_prev.z.min(b1_prev.z).min(b0_curr.z).min(b1_curr.z);
    let b_max_z = b0_prev.z.max(b1_prev.z).max(b0_curr.z).max(b1_curr.z);
    if a_max_z < b_min_z || b_max_z < a_min_z {
        return None;
    }

    // 2. Coarse temporal sampling across [0, 1] + local golden-section refinement
    let eval = |t: f64| {
        let a0 = a0_prev.lerp(a0_curr, t);
        let a1 = a1_prev.lerp(a1_curr, t);
        let b0 = b0_prev.lerp(b0_curr, t);
        let b1 = b1_prev.lerp(b1_curr, t);
        closest_points_segments(a0, a1, b0, b1)
    };

    const SAMPLES: usize = 8;
    let mut best_t = 0.0;
    let mut best = eval(0.0);
    for i in 1..=SAMPLES {
        let t = (i as f64) / (SAMPLES as f64);
        let res = eval(t);
        if res.4 < best.4 {
            best_t = t;
            best = res;
        }
    }

    // Refine minimum distance in [best_t - dt, best_t + dt]
    let step = 1.0 / (SAMPLES as f64);
    let mut lo = (best_t - step).max(0.0);
    let mut hi = (best_t + step).min(1.0);
    for _ in 0..6 {
        let m1 = lo + (hi - lo) * 0.381_966;
        let m2 = hi - (hi - lo) * 0.381_966;
        let r1 = eval(m1);
        let r2 = eval(m2);
        if r1.4 < r2.4 {
            hi = m2;
            if r1.4 < best.4 {
                best_t = m1;
                best = r1;
            }
        } else {
            lo = m1;
            if r2.4 < best.4 {
                best_t = m2;
                best = r2;
            }
        }
    }

    let dist = best.4.sqrt();
    if dist > combined_radius {
        return None;
    }

    let delta = best.3 - best.2;
    let normal = if delta.length_sq() > 1e-14 {
        delta.scale(1.0 / delta.length())
    } else {
        // Fallback normal from relative motion when centers coincide exactly
        let va = (a0_curr.lerp(a1_curr, best.0)) - (a0_prev.lerp(a1_prev, best.0));
        let vb = (b0_curr.lerp(b1_curr, best.1)) - (b0_prev.lerp(b1_prev, best.1));
        (vb - va).normalize_or(Vec3::Y)
    };

    Some(SweptSegmentHit {
        toi: best_t,
        u_a: best.0,
        u_b: best.1,
        point_a: best.2,
        point_b: best.3,
        normal,
        penetration: (combined_radius - dist).max(0.0),
    })
}

/// Resolves blade-on-blade and blade-on-bell-guard CCD for one `480 Hz` sub-step.
/// `balance_a` / `balance_b` are each fencer's `parry_mult` (`0.35..=1.0`, higher = better balanced),
/// which combines with forte leverage (`1 - u`) to determine who wins control in a competing bind.
/// Returns the strongest collision event (if any) for this sub-step.
#[allow(clippy::too_many_arguments)]
pub fn resolve_blade_collisions(
    tick: u32,
    dt: f64,
    facing_a: f64,
    wrist_a: Vec3,
    balance_a: f64,
    blade_a: &mut BladeState,
    facing_b: f64,
    wrist_b: Vec3,
    balance_b: f64,
    blade_b: &mut BladeState,
) -> Option<SimEvent> {
    resolve_blade_collisions_with_guard(
        tick,
        dt,
        facing_a,
        wrist_a,
        balance_a,
        blade_a,
        facing_b,
        wrist_b,
        balance_b,
        blade_b,
        GUARD_RADIUS,
        BELL_GUARD_DEPTH,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn resolve_blade_collisions_with_guard_radius(
    tick: u32,
    dt: f64,
    facing_a: f64,
    wrist_a: Vec3,
    balance_a: f64,
    blade_a: &mut BladeState,
    facing_b: f64,
    wrist_b: Vec3,
    balance_b: f64,
    blade_b: &mut BladeState,
    guard_radius: f64,
) -> Option<SimEvent> {
    resolve_blade_collisions_with_guard(
        tick,
        dt,
        facing_a,
        wrist_a,
        balance_a,
        blade_a,
        facing_b,
        wrist_b,
        balance_b,
        blade_b,
        guard_radius,
        BELL_GUARD_DEPTH,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn resolve_blade_collisions_with_guard(
    tick: u32,
    dt: f64,
    facing_a: f64,
    wrist_a: Vec3,
    balance_a: f64,
    blade_a: &mut BladeState,
    facing_b: f64,
    wrist_b: Vec3,
    balance_b: f64,
    blade_b: &mut BladeState,
    guard_radius: f64,
    guard_depth: f64,
) -> Option<SimEvent> {
    let mut strongest_event: Option<SimEvent> = None;

    // 1. Blade-on-Blade swept-capsule CCD across all N_a x N_b segment pairs.
    // Pick the single primary (deepest) contact point per substep so multi-segment blades
    // (N > 4) don't accumulate 2x-6x redundant impulses across adjacent segments and chatter.
    let n_a = blade_a.segments;
    let n_b = blade_b.segments;
    let mut primary_blade_hit: Option<(usize, usize, SweptSegmentHit)> = None;
    for sa in 0..n_a {
        let rad_a = blade_a.seg_radius(sa);
        for sb in 0..n_b {
            let rad_b = blade_b.seg_radius(sb);
            // Slight visual+physics radius margin so thin steel blades never slip past each other
            let radius_sum = rad_a + rad_b + 0.008;
            if let Some(hit) = swept_segment_capsule_ccd(
                blade_a.prev_nodes[sa],
                blade_a.prev_nodes[sa + 1],
                blade_a.nodes[sa],
                blade_a.nodes[sa + 1],
                blade_b.prev_nodes[sb],
                blade_b.prev_nodes[sb + 1],
                blade_b.nodes[sb],
                blade_b.nodes[sb + 1],
                radius_sum,
            ) {
                let is_better = primary_blade_hit
                    .map(|(_, _, prev)| {
                        hit.penetration > prev.penetration + 1e-6
                            || ((hit.penetration - prev.penetration).abs() <= 1e-6
                                && hit.toi < prev.toi)
                    })
                    .unwrap_or(true);
                if is_better {
                    primary_blade_hit = Some((sa, sb, hit));
                }
            }
        }
    }

    if let Some((sa, sb, hit)) = primary_blade_hit {
        let vel_a = (blade_a.nodes[sa].lerp(blade_a.nodes[sa + 1], hit.u_a)
            - blade_a.prev_nodes[sa].lerp(blade_a.prev_nodes[sa + 1], hit.u_a))
        .scale(1.0 / dt);
        let vel_b = (blade_b.nodes[sb].lerp(blade_b.nodes[sb + 1], hit.u_b)
            - blade_b.prev_nodes[sb].lerp(blade_b.prev_nodes[sb + 1], hit.u_b))
        .scale(1.0 / dt);

        // Relative velocity of B relative to A along normal (A -> B); negative means closing
        let v_rel_n = (vel_b - vel_a).dot(hit.normal);

        // Linear arm-drive contribution: arm motion is slower & purely linear, but backed by
        // shoulder/arm mass so driving the arm into a bind/parry carries superior mechanical force.
        let arm_drive_a = blade_a.prev_wrist_vel.dot(hit.normal).max(0.0);
        let arm_drive_b = (-blade_b.prev_wrist_vel.dot(hit.normal)).max(0.0);

        // Driving with the arm braces the forte/mid-blade (reducing effective inv_mass)
        let brace_a = 1.0 / (1.0 + arm_drive_a * 2.5);
        let brace_b = 1.0 / (1.0 + arm_drive_b * 2.5);
        let inv_m_a = blade_a.effective_inv_mass(sa, hit.u_a) * brace_a;
        let inv_m_b = blade_b.effective_inv_mass(sb, hit.u_b) * brace_b;

        // Velocity-thresholded restitution + penetration slop so resting/sliding binds glide
        // smoothly on steel without bouncing, while high-speed beats still ring crisply.
        let closing = (-v_rel_n).max(0.0);
        let restitution = if closing > 2.2 {
            0.18
        } else if closing > 1.0 {
            0.05
        } else {
            0.0
        };
        let slop = 0.0025;
        let pen_eff = (hit.penetration - slop).max(0.0);
        let bias = (pen_eff / dt) * 0.12;
        let j_mag = if v_rel_n < 0.0 || pen_eff > 0.0 {
            ((1.0 + restitution) * closing + bias) / (inv_m_a + inv_m_b)
        } else {
            0.0
        };
        let j_clamped = clamp(j_mag, 0.0, 2.5);

        // Smooth dt-integrated linear mechanical force from arm movement (stronger than wrist torque,
        // carries opponent blade cleanly in a bind without 480 Hz impulse bouncing).
        let p1_u = ((sa as f64) + hit.u_a) / (n_a as f64);
        let p2_u = ((sb as f64) + hit.u_b) / (n_b as f64);

        // Bind-control authority: closer to forte (smaller u) × fencer balance (parry_mult) ×
        // active torque/arm effort determines who wins control in a competing blade bind.
        let forte_a = (1.15 - 0.85 * p1_u).powi(2);
        let forte_b = (1.15 - 0.85 * p2_u).powi(2);
        let bal_a = clamp(balance_a, 0.35, 1.0);
        let bal_b = clamp(balance_b, 0.35, 1.0);
        let effort_a = 0.55 + 0.45 * blade_a.torque_saturation + 0.35 * arm_drive_a;
        let effort_b = 0.55 + 0.45 * blade_b.torque_saturation + 0.35 * arm_drive_b;
        let ctrl_a = forte_a * bal_a * effort_a;
        let ctrl_b = forte_b * bal_b * effort_b;
        let bind_adv = (ctrl_a - ctrl_b) / (ctrl_a + ctrl_b + 1e-6);

        let mut bind_push_a = 0.0;
        let mut bind_push_b = 0.0;
        if bind_adv > 0.08 {
            blade_b.bind_loss = clamp(blade_b.bind_loss + bind_adv * 28.0 * dt, 0.0, 0.85);
            blade_a.bind_loss = (blade_a.bind_loss - 10.0 * dt).max(0.0);
            bind_push_a = clamp(
                bind_adv * (0.50 + blade_a.torque_saturation) * 9.0 * dt,
                0.0,
                0.11,
            );
        } else if bind_adv < -0.08 {
            let adv_b = -bind_adv;
            blade_a.bind_loss = clamp(blade_a.bind_loss + adv_b * 28.0 * dt, 0.0, 0.85);
            blade_b.bind_loss = (blade_b.bind_loss - 10.0 * dt).max(0.0);
            bind_push_b = clamp(
                adv_b * (0.50 + blade_b.torque_saturation) * 9.0 * dt,
                0.0,
                0.11,
            );
        }

        let arm_push_a = clamp(arm_drive_a * 16.0 * dt * bal_a, 0.0, 0.14) + bind_push_a;
        let arm_push_b = clamp(arm_drive_b * 16.0 * dt * bal_b, 0.0, 0.14) + bind_push_b;

        // Damp high-frequency contact chatter during resting/sliding engagements
        if closing <= 1.5 {
            blade_a.damp_on_jacket_contact(sa, 0.82);
            blade_b.damp_on_jacket_contact(sb, 0.82);
        }

        if j_clamped > 1e-5 || arm_push_a > 1e-5 || arm_push_b > 1e-5 {
            let net_impulse_on_b = hit.normal.scale(j_clamped + arm_push_a - arm_push_b);
            let net_impulse_on_a = hit.normal.scale(-j_clamped - arm_push_a + arm_push_b);

            blade_a.apply_contact_impulse(facing_a, sa, hit.u_a, net_impulse_on_a);
            blade_b.apply_contact_impulse(facing_b, sb, hit.u_b, net_impulse_on_b);

            // Strong arm-drive and bind-dominance forces transfer smooth linear push into the
            // opposing arm/wrist spring, forcing the losing blade out of its handler's control.
            if arm_push_a > 0.002 {
                blade_b.apply_arm_linear_impulse(hit.normal.scale(arm_push_a * 2.5));
            }
            if arm_push_b > 0.002 {
                blade_a.apply_arm_linear_impulse(-hit.normal.scale(arm_push_b * 2.5));
            }

            let kind = if closing > 1.8 {
                EventKind::BladeBeat
            } else {
                EventKind::BladeContact
            };
            let ev = SimEvent {
                tick,
                kind,
                pos: hit.point_a.lerp(hit.point_b, 0.5),
                intensity: closing + (j_clamped + arm_push_a + arm_push_b) * 2.0,
                p1_u,
                p2_u,
            };
            if strongest_event
                .map(|prev| ev.intensity > prev.intensity)
                .unwrap_or(true)
            {
                strongest_event = Some(ev);
            }
        }
    }

    // 2. Blade-on-Bell-Guard blocking (prevent blade & axial thrusts from clipping through opponent's bell guard)
    let (guard_a_prev, guard_a_curr) = bell_guard_segments(blade_a, facing_a, guard_depth);
    let (guard_b_prev, guard_b_curr) = bell_guard_segments(blade_b, facing_b, guard_depth);

    let mut check_guard = |blade: &mut BladeState,
                           blade_facing: f64,
                           blade_wrist: Vec3,
                           opp_guard_prev: (Vec3, Vec3),
                           opp_guard_curr: (Vec3, Vec3),
                           is_p1_blade: bool| {
        let n = blade.segments;
        let mut primary_guard_hit: Option<(usize, SweptSegmentHit)> = None;
        for s in 0..n {
            let r_sum = blade.seg_radius(s) + guard_radius;
            if let Some(hit) = swept_segment_capsule_ccd(
                blade.prev_nodes[s],
                blade.prev_nodes[s + 1],
                blade.nodes[s],
                blade.nodes[s + 1],
                opp_guard_prev.0,
                opp_guard_prev.1,
                opp_guard_curr.0,
                opp_guard_curr.1,
                r_sum,
            ) {
                let is_better = primary_guard_hit
                    .map(|(_, prev)| hit.penetration > prev.penetration)
                    .unwrap_or(true);
                if is_better {
                    primary_guard_hit = Some((s, hit));
                }
            }
        }

        if let Some((s, hit)) = primary_guard_hit {
            let vel = (blade.nodes[s].lerp(blade.nodes[s + 1], hit.u_a)
                - blade.prev_nodes[s].lerp(blade.prev_nodes[s + 1], hit.u_a))
            .scale(1.0 / dt);
            let closing = vel.dot(hit.normal).max(0.0);
            let inv_m = blade.effective_inv_mass(s, hit.u_a);
            let restitution = if closing > 1.5 { 0.15 } else { 0.0 };
            let slop = 0.002;
            let pen_eff = (hit.penetration - slop).max(0.0);
            let bias = (pen_eff / dt) * 0.24;
            let j_mag = clamp(((1.0 + restitution) * closing + bias) / inv_m, 0.0, 5.0);
            if closing <= 1.2 {
                blade.damp_on_jacket_contact(s, 0.84);
            }

            // Apply angular deflection impulse for glancing contacts...
            if j_mag > 1e-5 {
                blade.apply_contact_impulse(blade_facing, s, hit.u_a, -hit.normal.scale(j_mag));
            }

            // ...AND axial linear pushback + direct positional clamp when the tip thrusts into
            // the bell guard (axial normals produce zero angular bend torque, while lateral forte
            // binds with low u_a must still slide cleanly).
            let seg_dir = (blade.nodes[s + 1] - blade.nodes[s])
                .normalize_or(Vec3::new(blade_facing, 0.0, 0.0));
            let axial_align = hit.normal.dot(seg_dir).abs();
            let is_tip_hit_on_guard = guard_depth > 1e-6
                && s + 1 == n
                && hit.u_a >= blade.tip_button_u() * 0.75
                && axial_align > 0.20;
            if axial_align > 0.45 || is_tip_hit_on_guard {
                let push_dir = if hit.normal.dot(seg_dir) >= 0.0 {
                    -hit.normal
                } else {
                    -seg_dir
                };
                let axial_j = clamp(
                    (closing * 1.4 + (pen_eff / dt) * 0.35) * (0.45 + 0.55 * axial_align),
                    0.0,
                    6.0,
                );
                if axial_j > 1e-5 {
                    blade.apply_arm_linear_impulse(push_dir.scale(axial_j));
                }
                if pen_eff > 0.0 {
                    blade.arm_deflection = blade.arm_deflection + push_dir.scale(pen_eff * 1.15);
                    let defl_len = blade.arm_deflection.length();
                    if defl_len > 0.36 {
                        blade.arm_deflection = blade.arm_deflection.scale(0.36 / defl_len);
                    }
                    blade.rebuild_nodes(blade_facing, blade_wrist + blade.arm_deflection);
                }
            }

            let u_norm = ((s as f64) + hit.u_a) / (n as f64);
            let ev = SimEvent {
                tick,
                kind: EventKind::GuardBlock,
                pos: hit.point_a,
                intensity: closing + j_mag * 2.0 + pen_eff * 30.0,
                p1_u: if is_p1_blade { u_norm.max(0.05) } else { 0.0 },
                p2_u: if is_p1_blade { 0.0 } else { u_norm.max(0.05) },
            };
            if strongest_event
                .map(|prev| ev.intensity > prev.intensity)
                .unwrap_or(true)
            {
                strongest_event = Some(ev);
            }
        }
    };

    check_guard(blade_a, facing_a, wrist_a, guard_b_prev, guard_b_curr, true);
    check_guard(blade_b, facing_b, wrist_b, guard_a_prev, guard_a_curr, false);

    // Rebuild world nodes immediately if any contact impulse modified angular or arm-deflection state
    if strongest_event.is_some() {
        blade_a.rebuild_nodes(facing_a, wrist_a + blade_a.arm_deflection);
        blade_b.rebuild_nodes(facing_b, wrist_b + blade_b.arm_deflection);
    }

    strongest_event
}

/// Swept CCD against each Sabre fencer's directional knuckle-bow / finger-guard capsule.
///
/// Stops and deflects cuts to the hand/wrist when the defender's finger guard is oriented toward
/// the incoming blade, emitting `EventKind::GuardBlock` so FIE Right-of-Way awards `ParryRiposte`.
pub fn resolve_sabre_finger_guard_collisions(
    tick: u32,
    dt: f64,
    f0: &mut FencerState,
    f1: &mut FencerState,
) -> Option<SimEvent> {
    let mut strongest: Option<SimEvent> = None;

    let mut check_finger_guard = |atk: &mut FencerState, def: &FencerState, is_p1_atk: bool| {
        let prev_bdir = (def.blade.prev_nodes[1] - def.blade.prev_nodes[0])
            .normalize_or(Vec3::new(def.facing, 0.0, 0.0));
        let curr_bdir = (def.blade.nodes[1] - def.blade.nodes[0])
            .normalize_or(Vec3::new(def.facing, 0.0, 0.0));
        let (prev_a, prev_b) = sabre_finger_guard_segment_handed(
            def.facing,
            def.handedness,
            def.prev_pose.sword_wrist,
            prev_bdir,
            def.guard_line,
        );
        let (curr_a, curr_b) = sabre_finger_guard_segment_handed(
            def.facing,
            def.handedness,
            def.pose.sword_wrist,
            curr_bdir,
            def.guard_line,
        );

        let n = atk.blade.segments;
        let mut primary: Option<(usize, SweptSegmentHit)> = None;
        for s in 0..n {
            let r_sum = atk.blade.seg_radius(s) + SABRE_FINGER_GUARD_RADIUS;
            if let Some(hit) = swept_segment_capsule_ccd(
                atk.blade.prev_nodes[s],
                atk.blade.prev_nodes[s + 1],
                atk.blade.nodes[s],
                atk.blade.nodes[s + 1],
                prev_a,
                prev_b,
                curr_a,
                curr_b,
                r_sum,
            ) {
                let is_better = primary
                    .map(|(_, prev)| hit.penetration > prev.penetration)
                    .unwrap_or(true);
                if is_better {
                    primary = Some((s, hit));
                }
            }
        }

        if let Some((s, hit)) = primary {
            let vel = (atk.blade.nodes[s].lerp(atk.blade.nodes[s + 1], hit.u_a)
                - atk.blade.prev_nodes[s].lerp(atk.blade.prev_nodes[s + 1], hit.u_a))
            .scale(1.0 / dt);
            let closing = vel.dot(hit.normal).max(0.0);
            let inv_m = atk.blade.effective_inv_mass(s, hit.u_a);
            let restitution = if closing > 1.5 { 0.18 } else { 0.02 };
            let slop = 0.002;
            let pen_eff = (hit.penetration - slop).max(0.0);
            let bias = (pen_eff / dt) * 0.22;
            let j_mag = clamp(((1.0 + restitution) * closing + bias) / inv_m, 0.0, 4.5);
            atk.blade.damp_on_jacket_contact(s, 0.80);
            if j_mag > 1e-5 {
                atk.blade
                    .apply_contact_impulse(atk.facing, s, hit.u_a, -hit.normal.scale(j_mag));
                atk.blade.rebuild_nodes(
                    atk.facing,
                    atk.pose.sword_wrist + atk.blade.arm_deflection,
                );
                atk.pose.blade_tip = atk.blade.tip();
                let u_norm = ((s as f64) + hit.u_a) / (n as f64);
                let ev = SimEvent {
                    tick,
                    kind: EventKind::GuardBlock,
                    pos: hit.point_a,
                    intensity: closing + j_mag * 2.0,
                    p1_u: if is_p1_atk { u_norm } else { 0.02 },
                    p2_u: if is_p1_atk { 0.02 } else { u_norm },
                };
                if strongest
                    .map(|prev| ev.intensity > prev.intensity)
                    .unwrap_or(true)
                {
                    strongest = Some(ev);
                }
            }
        }
    };

    check_finger_guard(f0, f1, true);
    check_finger_guard(f1, f0, false);
    strongest
}

/// Checks vertical torso/hip capsules for corps-à-corps overlap and applies a soft
/// separation impulse so fencers cannot clip through each other or bull-rush hitboxes.
/// Returns `true` if the fencers are in corps-à-corps contact on this sub-step.
pub fn resolve_body_collision(f0: &mut FencerState, f1: &mut FencerState) -> bool {
    let (_, _, c0, c1, dist_sq) =
        closest_points_segments(f0.pose.pelvis, f0.pose.chest, f1.pose.pelvis, f1.pose.chest);
    let min_sep = TORSO_CAPSULE_RADIUS * (f0.height_scale() + f1.height_scale());
    let dist = dist_sq.sqrt();

    if dist < min_sep {
        let overlap = min_sep - dist;
        // Soft separation pushes P1 toward -X and P2 toward +X (or along current X ordering)
        let dir = if c1.x >= c0.x { 1.0 } else { -1.0 };
        // Apply 65% of overlap per sub-step for smooth soft separation (converges tightly over 8 sub-steps)
        let push = overlap * 0.35 * dir;
        f0.apply_separation_shift(-push);
        f1.apply_separation_shift(push);
        return true;
    }
    false
}

/// Resolves swept collision between a fencer's blade segments and the opponent's 10 body capsules
/// (torso, mask, arms, legs) so the side of the blade deflects cleanly around limbs and torso
/// instead of phasing through them.
#[allow(clippy::too_many_arguments)]
pub fn resolve_blade_body_collisions(
    tick: u32,
    dt: f64,
    attacker_facing: f64,
    attacker_wrist: Vec3,
    attacker_blade: &mut BladeState,
    defender_prev_pose: &SkeletonPose,
    defender_curr_pose: &SkeletonPose,
    is_p1_attacker: bool,
) -> Option<SimEvent> {
    resolve_blade_body_collisions_ex(
        tick,
        dt,
        attacker_facing,
        attacker_wrist,
        attacker_blade,
        defender_prev_pose,
        defender_curr_pose,
        is_p1_attacker,
        false,
    )
}

/// Extended blade-vs-body collision resolver supporting close-quarters sword-arm binds when
/// `infighting_enabled == true`.
///
/// When enabled, sweeping the defender's **sword arm** (capsules 2 & 3: upper sword arm and
/// forearm) against the *side/edge* of the opponent's blade (`axial_align < 0.55`) delivers
/// firmer push-out, full-blade linear carry, and `bind_loss` wrist torque suppression (capped at
/// `0.72`) without interfering with point-on axial tip thrusts or granting Foil Parry-Riposte.
#[allow(clippy::too_many_arguments)]
pub fn resolve_blade_body_collisions_ex(
    tick: u32,
    dt: f64,
    attacker_facing: f64,
    attacker_wrist: Vec3,
    attacker_blade: &mut BladeState,
    defender_prev_pose: &SkeletonPose,
    defender_curr_pose: &SkeletonPose,
    is_p1_attacker: bool,
    infighting_enabled: bool,
) -> Option<SimEvent> {
    let capsules = fencer_body_capsules(defender_prev_pose, defender_curr_pose);
    let mut strongest: Option<SimEvent> = None;
    let mut collided = false;

    let n = attacker_blade.segments;
    for s in 0..n {
        let blade_r = attacker_blade.seg_radius(s);
        for (cap_idx, cap) in capsules.iter().enumerate() {
            let r_sum = blade_r + cap.radius;
            if let Some(hit) = swept_segment_capsule_ccd(
                attacker_blade.prev_nodes[s],
                attacker_blade.prev_nodes[s + 1],
                attacker_blade.nodes[s],
                attacker_blade.nodes[s + 1],
                cap.prev_a,
                cap.prev_b,
                cap.curr_a,
                cap.curr_b,
                r_sum,
            ) {
                let blade_vel = (attacker_blade.nodes[s]
                    .lerp(attacker_blade.nodes[s + 1], hit.u_a)
                    - attacker_blade.prev_nodes[s].lerp(attacker_blade.prev_nodes[s + 1], hit.u_a))
                .scale(1.0 / dt);
                let body_vel = (cap.curr_a.lerp(cap.curr_b, hit.u_b)
                    - cap.prev_a.lerp(cap.prev_b, hit.u_b))
                .scale(1.0 / dt);

                // `hit.normal` points from blade (A) toward body (B); positive closing means blade moving into body
                let closing = (blade_vel - body_vel).dot(hit.normal).max(0.0);
                let inv_m = attacker_blade.effective_inv_mass(s, hit.u_a);
                let seg_axis = (attacker_blade.nodes[s + 1] - attacker_blade.nodes[s])
                    .normalize_or(Vec3::new(attacker_facing, 0.0, 0.0));
                let axial_align = hit.normal.dot(seg_axis).max(0.0);

                // Capsules 2 & 3 are the defender's sword upper-arm and sword forearm
                let is_sword_arm_bind =
                    infighting_enabled && (cap_idx == 2 || cap_idx == 3) && axial_align < 0.55;

                // Padded fencing jacket: zero bounce (restitution = 0.0), gentle compliant push-out,
                // and strong jacket velocity damping to prevent high-frequency contact chatter/flicker.
                // Sword-arm side binds use firmer push-out & active bind_loss suppression.
                let is_torso = cap.zone == TargetZone::Torso;
                let bias_gain = if is_sword_arm_bind {
                    0.24
                } else if is_torso {
                    0.10
                } else {
                    0.14
                };
                let max_j = if is_sword_arm_bind { 2.20 } else { 1.35 };
                let bias = (hit.penetration / dt) * bias_gain;
                let j_mag = clamp((0.65 * closing + bias) / inv_m, 0.0, max_j);

                // Padded jacket absorbs blade oscillation energy on contact
                let retain = if is_torso { 0.68 } else { 0.76 };
                attacker_blade.damp_on_jacket_contact(s, retain);

                if j_mag > 1e-5 {
                    let push_out = -hit.normal.scale(j_mag);
                    attacker_blade.apply_contact_impulse(attacker_facing, s, hit.u_a, push_out);
                    // Coaxial body compression buckles the elastic blade into a realistic bow
                    if axial_align > 0.30 {
                        attacker_blade.apply_coaxial_buckle(
                            attacker_facing,
                            s,
                            j_mag * axial_align * 1.15,
                            -hit.normal,
                        );
                    }
                    // Linear arm pushback: sword-arm binds carry the opponent's blade out of line across
                    // the whole blade and suppress their wrist PD torque via `bind_loss`.
                    if is_sword_arm_bind {
                        let lin_scale = if 2 * s < n { 0.28 } else { 0.14 };
                        attacker_blade.apply_arm_linear_impulse(push_out.scale(lin_scale));
                        if closing > 0.12 || hit.penetration > 0.006 {
                            let bind_rate = 16.0 + 10.0 * clamp(closing, 0.0, 2.0);
                            attacker_blade.bind_loss =
                                clamp(attacker_blade.bind_loss + bind_rate * dt, 0.0, 0.72);
                        }
                    } else if 2 * s < n {
                        attacker_blade.apply_arm_linear_impulse(push_out.scale(0.16));
                    }
                    collided = true;

                    let u_norm = ((s as f64) + hit.u_a) / (n as f64);
                    let ev = SimEvent {
                        tick,
                        kind: EventKind::BodyDeflect,
                        pos: hit.point_a,
                        intensity: closing + j_mag * 1.5,
                        p1_u: if is_p1_attacker { u_norm } else { 0.0 },
                        p2_u: if is_p1_attacker { 0.0 } else { u_norm },
                    };
                    if strongest
                        .map(|prev| ev.intensity > prev.intensity)
                        .unwrap_or(true)
                    {
                        strongest = Some(ev);
                    }
                }
            }
        }
    }

    if collided {
        attacker_blade.rebuild_nodes(
            attacker_facing,
            attacker_wrist + attacker_blade.arm_deflection,
        );
    }
    strongest
}

/// Prevents a fencer's own blade from phasing through their own sword forearm during deep
/// infighting retractions (Prime 1, Quinte 5, Duck Septime 7).
///
/// Trims the forearm capsule to `[elbow .. 72% toward wrist]` so the bell-guard attachment at
/// the wrist never self-collides, and resolves outward blade deflection without emitting combat
/// events or `bind_loss`.
pub fn resolve_self_forearm_collision(
    dt: f64,
    facing: f64,
    wrist: Vec3,
    blade: &mut BladeState,
    prev_pose: &SkeletonPose,
    curr_pose: &SkeletonPose,
) {
    let s_scale = if curr_pose.body_scale > 0.0 {
        curr_pose.body_scale
    } else {
        1.0
    };
    let prev_a = prev_pose.sword_elbow;
    let prev_b = prev_pose.sword_elbow.lerp(prev_pose.sword_wrist, 0.72);
    let curr_a = curr_pose.sword_elbow;
    let curr_b = curr_pose.sword_elbow.lerp(curr_pose.sword_wrist, 0.72);
    let arm_r = 0.044 * s_scale;

    let n = blade.segments;
    let mut collided = false;
    for seg in 0..n {
        let r_sum = blade.seg_radius(seg) + arm_r;
        if let Some(hit) = swept_segment_capsule_ccd(
            blade.prev_nodes[seg],
            blade.prev_nodes[seg + 1],
            blade.nodes[seg],
            blade.nodes[seg + 1],
            prev_a,
            prev_b,
            curr_a,
            curr_b,
            r_sum,
        ) {
            if seg == 0 && hit.u_a < 0.25 {
                continue;
            }
            let blade_vel = (blade.nodes[seg].lerp(blade.nodes[seg + 1], hit.u_a)
                - blade.prev_nodes[seg].lerp(blade.prev_nodes[seg + 1], hit.u_a))
            .scale(1.0 / dt);
            let arm_vel =
                (curr_a.lerp(curr_b, hit.u_b) - prev_a.lerp(prev_b, hit.u_b)).scale(1.0 / dt);
            let closing = (blade_vel - arm_vel).dot(hit.normal).max(0.0);
            let inv_m = blade.effective_inv_mass(seg, hit.u_a);
            let bias = (hit.penetration / dt) * 0.28;
            let j_mag = clamp((0.75 * closing + bias) / inv_m, 0.0, 2.40);
            blade.damp_on_jacket_contact(seg, 0.78);
            if j_mag > 1e-5 {
                let push_out = -hit.normal.scale(j_mag);
                blade.apply_contact_impulse(facing, seg, hit.u_a, push_out);
                collided = true;
            }
        }
    }

    if collided {
        blade.rebuild_nodes(facing, wrist + blade.arm_deflection);
    }
}

/// FIE minimum coaxial tip-button depression force for Foil (`500 g`, Article m.11).
pub const FIE_FOIL_MIN_TIP_FORCE_N: f64 = 4.905;
/// FIE minimum coaxial tip-button depression force for Épée (`750 g`, Article m.19).
pub const FIE_EPEE_MIN_TIP_FORCE_N: f64 = 7.358;

/// Swept axial tip-switch detection against all 10 opponent body capsules.
///
/// Registers a valid tip depression ONLY when the actual tip button (last `~3.1 cm`; `u_a >= 0.86` on
/// the 4-segment blade) contacts an opponent capsule point-on (`axial_dot >= 0.52`) with genuine
/// forward axial force meeting `min_coaxial_force_n` (FIE `4.905 N` / 500 g for Foil,
/// `7.358 N` / 750 g for Épée; `0.0 N` for Sabre electrical contact).
pub fn detect_tip_hit_with_force(
    dt: f64,
    attacker_blade: &BladeState,
    defender_prev_pose: &SkeletonPose,
    defender_curr_pose: &SkeletonPose,
    min_coaxial_force_n: f64,
) -> Option<TipHit> {
    let capsules = fencer_body_capsules(defender_prev_pose, defender_curr_pose);
    let tip_node = attacker_blade.segments;
    let tip_seg = tip_node - 1;
    let tip_button_u = attacker_blade.tip_button_u();
    let tip_axis =
        (attacker_blade.nodes[tip_node] - attacker_blade.nodes[tip_seg]).normalize_or(Vec3::X);
    let tip_vel =
        (attacker_blade.nodes[tip_node] - attacker_blade.prev_nodes[tip_node]).scale(1.0 / dt);

    let tip_r = 0.014;
    let mut best_hit: Option<TipHit> = None;

    for (cap_idx, cap) in capsules.iter().enumerate() {
        let r_sum = tip_r + cap.radius;
        if let Some(hit) = swept_segment_capsule_ccd(
            attacker_blade.prev_nodes[tip_seg],
            attacker_blade.prev_nodes[tip_node],
            attacker_blade.nodes[tip_seg],
            attacker_blade.nodes[tip_node],
            cap.prev_a,
            cap.prev_b,
            cap.curr_a,
            cap.curr_b,
            r_sum,
        ) {
            // Must strike with the actual tip button, not the side of the foible.
            if hit.u_a < tip_button_u {
                continue;
            }
            let axial_dot = tip_axis.dot(hit.normal);
            if axial_dot < 0.52 {
                continue;
            }

            let body_vel = (cap.curr_a.lerp(cap.curr_b, hit.u_b)
                - cap.prev_a.lerp(cap.prev_b, hit.u_b))
            .scale(1.0 / dt);
            let rel_vel = tip_vel - body_vel;
            let v_axial = rel_vel.dot(tip_axis);
            let v_normal = rel_vel.dot(hit.normal);
            let v_lateral = (rel_vel - tip_axis.scale(v_axial)).length();
            let wrist_axial = (attacker_blade.prev_wrist_vel - body_vel).dot(tip_axis);

            // Side-swipes with no forward axial drive behind the tip must never depress the switch.
            let dynamic_axial_thrust = v_axial >= 0.60
                && v_normal >= 0.45
                && (v_axial >= 0.40 * v_lateral || wrist_axial >= 0.45);
            let firm_axial_press = hit.penetration >= 0.010
                && axial_dot >= 0.70
                && (v_axial >= 0.25 || wrist_axial >= 0.25)
                && v_normal >= 0.15
                && v_lateral <= 0.65;

            if dynamic_axial_thrust || firm_axial_press {
                // Physical coaxial tip-button force (Newtons):
                // - Dynamic impact stopping ~0.36 kg effective blade+hand coaxial inertia over 35 ms jacket contact
                // - Static/pressing tip-spring + jacket compression (~480 N/m)
                let v_drive = v_axial.max(wrist_axial).max(0.0);
                let f_impact = (0.36 * v_drive / 0.035) * axial_dot;
                let f_press = 480.0 * hit.penetration.max(0.0) * axial_dot;
                let coaxial_force_n = f_impact + f_press;
                if coaxial_force_n < min_coaxial_force_n {
                    continue;
                }

                let intensity = v_axial.max(0.5) + hit.penetration * 40.0;
                let cap_center = cap.curr_a.lerp(cap.curr_b, hit.u_b);
                let outward_normal = (-hit.normal).normalize_or(Vec3::X);
                let candidate = TipHit {
                    zone: cap.zone,
                    pos: hit.point_a,
                    intensity,
                    cap_idx,
                    u_b: hit.u_b,
                    surface_offset: hit.point_a - cap_center,
                    outward_normal,
                    impact_v_lat: v_lateral,
                };
                if best_hit
                    .map(|prev| candidate.intensity > prev.intensity)
                    .unwrap_or(true)
                {
                    best_hit = Some(candidate);
                }
            }
        }
    }

    best_hit
}

/// Backward-compatible wrapper using Foil's FIE minimum tip force (`4.905 N`).
pub fn detect_tip_hit(
    dt: f64,
    attacker_blade: &BladeState,
    defender_prev_pose: &SkeletonPose,
    defender_curr_pose: &SkeletonPose,
) -> Option<TipHit> {
    detect_tip_hit_with_force(
        dt,
        attacker_blade,
        defender_prev_pose,
        defender_curr_pose,
        FIE_FOIL_MIN_TIP_FORCE_N,
    )
}

/// Swept Sabre edge-cut detection against valid above-waist opponent body capsules (`Mask`/`Torso`/`Arm`).
///
/// Checks the cutting portion of the blade (`u >= 0.35`, middle-to-tip edge) for genuine cutting
/// impact velocity into an above-waist target capsule (`v_normal >= 0.65 m/s` or firm edge contact).
/// Legs (`TargetZone::Leg`) are ignored without halting the bout per FIE Sabre t.105.
pub fn detect_sabre_cut(
    dt: f64,
    attacker_blade: &BladeState,
    defender_prev_pose: &SkeletonPose,
    defender_curr_pose: &SkeletonPose,
) -> Option<TipHit> {
    let capsules = fencer_body_capsules(defender_prev_pose, defender_curr_pose);
    let n = attacker_blade.segments;
    let inv_n = 1.0 / (n as f64);
    let blade_r = 0.012;
    let mut best_hit: Option<TipHit> = None;

    for cap in &capsules {
        if !matches!(
            cap.zone,
            TargetZone::Mask | TargetZone::Torso | TargetZone::Arm
        ) {
            continue;
        }
        let r_sum = blade_r + cap.radius;
        for seg in 0..n {
            let u_hi = (seg + 1) as f64 * inv_n;
            if u_hi < 0.35 {
                continue; // Forte near guard does not register as a cutting edge
            }
            if let Some(hit) = swept_segment_capsule_ccd(
                attacker_blade.prev_nodes[seg],
                attacker_blade.prev_nodes[seg + 1],
                attacker_blade.nodes[seg],
                attacker_blade.nodes[seg + 1],
                cap.prev_a,
                cap.prev_b,
                cap.curr_a,
                cap.curr_b,
                r_sum,
            ) {
                let u_blade = (seg as f64 + hit.u_a) * inv_n;
                if u_blade < 0.35 {
                    continue;
                }
                let prev_pt = attacker_blade.prev_nodes[seg]
                    .lerp(attacker_blade.prev_nodes[seg + 1], hit.u_a);
                let curr_pt =
                    attacker_blade.nodes[seg].lerp(attacker_blade.nodes[seg + 1], hit.u_a);
                let edge_vel = (curr_pt - prev_pt).scale(1.0 / dt);
                let body_vel = (cap.curr_a.lerp(cap.curr_b, hit.u_b)
                    - cap.prev_a.lerp(cap.prev_b, hit.u_b))
                .scale(1.0 / dt);
                let rel_vel = edge_vel - body_vel;
                let v_normal = rel_vel.dot(hit.normal);

                let dynamic_cut = v_normal >= 0.95;
                let firm_cut = hit.penetration >= 0.012 && v_normal >= 0.45;
                if dynamic_cut || firm_cut {
                    let intensity = v_normal.max(0.6) + hit.penetration * 35.0;
                    let outward_normal = (-hit.normal).normalize_or(Vec3::X);
                    let candidate = TipHit {
                        zone: cap.zone,
                        pos: hit.point_a,
                        intensity,
                        cap_idx: 0,
                        u_b: hit.u_b,
                        surface_offset: outward_normal.scale(cap.radius),
                        outward_normal,
                        impact_v_lat: 0.0,
                    };
                    if best_hit
                        .map(|prev| candidate.intensity > prev.intensity)
                        .unwrap_or(true)
                    {
                        best_hit = Some(candidate);
                    }
                }
            }
        }
    }

    best_hit
}
