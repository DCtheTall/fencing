//! 480 Hz Continuous Collision Detection (CCD) via swept-segment capsule intersection
//! for blade-on-blade contact, forte-beats-foible impulses, and bell-guard blocks.

use crate::blade::{BladeState, BLADE_SEGMENTS, BLADE_SEG_RADII, GUARD_RADIUS};
use crate::fencer::{FencerState, SkeletonPose};
use crate::math::{clamp, Fnv1a64, Vec3};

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
pub fn fencer_body_capsules(prev: &SkeletonPose, curr: &SkeletonPose) -> [BodyCapsule; 10] {
    [
        BodyCapsule {
            prev_a: prev.pelvis,
            prev_b: prev.chest,
            curr_a: curr.pelvis,
            curr_b: curr.chest,
            radius: 0.145,
            zone: TargetZone::Torso,
        },
        BodyCapsule {
            prev_a: prev.neck,
            prev_b: prev.head_top,
            curr_a: curr.neck,
            curr_b: curr.head_top,
            radius: 0.105,
            zone: TargetZone::Mask,
        },
        BodyCapsule {
            prev_a: prev.sword_shoulder,
            prev_b: prev.sword_elbow,
            curr_a: curr.sword_shoulder,
            curr_b: curr.sword_elbow,
            radius: 0.055,
            zone: TargetZone::Arm,
        },
        BodyCapsule {
            prev_a: prev.sword_elbow,
            prev_b: prev.sword_wrist,
            curr_a: curr.sword_elbow,
            curr_b: curr.sword_wrist,
            radius: 0.045,
            zone: TargetZone::Arm,
        },
        BodyCapsule {
            prev_a: prev.off_shoulder,
            prev_b: prev.off_elbow,
            curr_a: curr.off_shoulder,
            curr_b: curr.off_elbow,
            radius: 0.052,
            zone: TargetZone::Arm,
        },
        BodyCapsule {
            prev_a: prev.off_elbow,
            prev_b: prev.off_hand,
            curr_a: curr.off_elbow,
            curr_b: curr.off_hand,
            radius: 0.042,
            zone: TargetZone::Arm,
        },
        BodyCapsule {
            prev_a: prev.front_hip,
            prev_b: prev.front_knee,
            curr_a: curr.front_hip,
            curr_b: curr.front_knee,
            radius: 0.075,
            zone: TargetZone::Leg,
        },
        BodyCapsule {
            prev_a: prev.front_knee,
            prev_b: prev.front_ankle,
            curr_a: curr.front_knee,
            curr_b: curr.front_ankle,
            radius: 0.058,
            zone: TargetZone::Leg,
        },
        BodyCapsule {
            prev_a: prev.rear_hip,
            prev_b: prev.rear_knee,
            curr_a: curr.rear_hip,
            curr_b: curr.rear_knee,
            radius: 0.075,
            zone: TargetZone::Leg,
        },
        BodyCapsule {
            prev_a: prev.rear_knee,
            prev_b: prev.rear_ankle,
            curr_a: curr.rear_knee,
            curr_b: curr.rear_ankle,
            radius: 0.058,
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
/// Returns the strongest collision event (if any) for this sub-step.
#[allow(clippy::too_many_arguments)]
pub fn resolve_blade_collisions(
    tick: u32,
    dt: f64,
    facing_a: f64,
    wrist_a: Vec3,
    blade_a: &mut BladeState,
    facing_b: f64,
    wrist_b: Vec3,
    blade_b: &mut BladeState,
) -> Option<SimEvent> {
    let mut strongest_event: Option<SimEvent> = None;

    // 1. Blade-on-Blade swept-capsule CCD across all 4x4 segment pairs
    for (sa, &rad_a) in BLADE_SEG_RADII.iter().enumerate() {
        for (sb, &rad_b) in BLADE_SEG_RADII.iter().enumerate() {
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
                let brace_a = 1.0 / (1.0 + arm_drive_a * 1.4);
                let brace_b = 1.0 / (1.0 + arm_drive_b * 1.4);
                let inv_m_a = blade_a.effective_inv_mass(sa, hit.u_a) * brace_a;
                let inv_m_b = blade_b.effective_inv_mass(sb, hit.u_b) * brace_b;

                // Baumgarte penetration bias + steel-on-steel restitution (0.28)
                let restitution = 0.28;
                let bias = (hit.penetration / dt) * 0.35;
                let closing = (-v_rel_n).max(0.0);
                let j_mag = ((1.0 + restitution) * closing + bias) / (inv_m_a + inv_m_b);
                let j_clamped = clamp(j_mag, 0.0, 5.5);

                // Pure linear mechanical force from arm movement (stronger than wrist torque, no angular precision)
                let arm_push_a = clamp(arm_drive_a * 0.85, 0.0, 2.2);
                let arm_push_b = clamp(arm_drive_b * 0.85, 0.0, 2.2);

                if j_clamped > 1e-5 || arm_push_a > 1e-5 || arm_push_b > 1e-5 {
                    let net_impulse_on_b = hit.normal.scale(j_clamped + arm_push_a - arm_push_b);
                    let net_impulse_on_a = hit.normal.scale(-j_clamped - arm_push_a + arm_push_b);

                    blade_a.apply_contact_impulse(facing_a, sa, hit.u_a, net_impulse_on_a);
                    blade_b.apply_contact_impulse(facing_b, sb, hit.u_b, net_impulse_on_b);

                    // Strong arm-drive forces also transfer linear push into the opposing arm/wrist spring
                    if arm_push_a > 0.05 {
                        blade_b.apply_arm_linear_impulse(hit.normal.scale(arm_push_a * 0.45));
                    }
                    if arm_push_b > 0.05 {
                        blade_a.apply_arm_linear_impulse(-hit.normal.scale(arm_push_b * 0.45));
                    }

                    let p1_u = ((sa as f64) + hit.u_a) / (BLADE_SEGMENTS as f64);
                    let p2_u = ((sb as f64) + hit.u_b) / (BLADE_SEGMENTS as f64);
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
        }
    }

    // 2. Blade-on-Bell-Guard blocking (prevent blade from clipping through opponent's bell guard)
    let mut check_guard = |blade: &mut BladeState,
                           blade_facing: f64,
                           opp_guard_prev: Vec3,
                           opp_guard_curr: Vec3,
                           is_p1_blade: bool| {
        for (s, &rad_s) in BLADE_SEG_RADII.iter().enumerate() {
            let r_sum = rad_s + GUARD_RADIUS;
            if let Some(hit) = swept_segment_capsule_ccd(
                blade.prev_nodes[s],
                blade.prev_nodes[s + 1],
                blade.nodes[s],
                blade.nodes[s + 1],
                opp_guard_prev,
                opp_guard_prev,
                opp_guard_curr,
                opp_guard_curr,
                r_sum,
            ) {
                let vel = (blade.nodes[s].lerp(blade.nodes[s + 1], hit.u_a)
                    - blade.prev_nodes[s].lerp(blade.prev_nodes[s + 1], hit.u_a))
                .scale(1.0 / dt);
                let closing = vel.dot(hit.normal).max(0.0);
                let inv_m = blade.effective_inv_mass(s, hit.u_a);
                let bias = (hit.penetration / dt) * 0.45;
                let j_mag = clamp((1.2 * closing + bias) / inv_m, 0.0, 5.0);
                if j_mag > 1e-5 {
                    blade.apply_contact_impulse(blade_facing, s, hit.u_a, -hit.normal.scale(j_mag));
                    let u_norm = ((s as f64) + hit.u_a) / (BLADE_SEGMENTS as f64);
                    let ev = SimEvent {
                        tick,
                        kind: EventKind::GuardBlock,
                        pos: hit.point_a,
                        intensity: closing + j_mag * 2.0,
                        p1_u: if is_p1_blade { u_norm } else { 0.0 },
                        p2_u: if is_p1_blade { 0.0 } else { u_norm },
                    };
                    if strongest_event
                        .map(|prev| ev.intensity > prev.intensity)
                        .unwrap_or(true)
                    {
                        strongest_event = Some(ev);
                    }
                }
            }
        }
    };

    check_guard(
        blade_a,
        facing_a,
        blade_b.prev_nodes[0],
        blade_b.nodes[0],
        true,
    );
    check_guard(
        blade_b,
        facing_b,
        blade_a.prev_nodes[0],
        blade_a.nodes[0],
        false,
    );

    // Rebuild world nodes immediately if any contact impulse modified angular or arm-deflection state
    if strongest_event.is_some() {
        blade_a.rebuild_nodes(facing_a, wrist_a + blade_a.arm_deflection);
        blade_b.rebuild_nodes(facing_b, wrist_b + blade_b.arm_deflection);
    }

    strongest_event
}

/// Checks vertical torso/hip capsules for corps-à-corps overlap and applies a soft
/// separation impulse so fencers cannot clip through each other or bull-rush hitboxes.
/// Returns `true` if the fencers are in corps-à-corps contact on this sub-step.
pub fn resolve_body_collision(f0: &mut FencerState, f1: &mut FencerState) -> bool {
    let (_, _, c0, c1, dist_sq) =
        closest_points_segments(f0.pose.pelvis, f0.pose.chest, f1.pose.pelvis, f1.pose.chest);
    let min_sep = TORSO_CAPSULE_RADIUS * 2.0;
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
    let capsules = fencer_body_capsules(defender_prev_pose, defender_curr_pose);
    let mut strongest: Option<SimEvent> = None;
    let mut collided = false;

    for (s, &blade_r) in BLADE_SEG_RADII.iter().enumerate() {
        for cap in &capsules {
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
                // Padded fencing jacket: zero bounce (restitution = 0.0), gentle compliant push-out,
                // and strong jacket velocity damping to prevent high-frequency contact chatter/flicker.
                let is_torso = cap.zone == TargetZone::Torso;
                let bias_gain = if is_torso { 0.10 } else { 0.14 };
                let bias = (hit.penetration / dt) * bias_gain;
                let j_mag = clamp((0.65 * closing + bias) / inv_m, 0.0, 1.35);

                // Padded jacket absorbs blade oscillation energy on contact
                let retain = if is_torso { 0.68 } else { 0.76 };
                attacker_blade.damp_on_jacket_contact(s, retain);

                if j_mag > 1e-5 {
                    let push_out = -hit.normal.scale(j_mag);
                    attacker_blade.apply_contact_impulse(attacker_facing, s, hit.u_a, push_out);
                    // Gentle linear arm pushback when forte/mid-blade presses into torso/arms
                    if s <= 1 {
                        attacker_blade.apply_arm_linear_impulse(push_out.scale(0.16));
                    }
                    collided = true;

                    let u_norm = ((s as f64) + hit.u_a) / (BLADE_SEGMENTS as f64);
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

/// Swept axial tip-switch detection against all 10 opponent body capsules.
///
/// Registers a valid tip depression ONLY when the actual tip button (`u_a >= 0.86`) contacts
/// an opponent capsule point-on (`axial_dot >= 0.52`) with genuine forward axial force pushing
/// the spring tip down (`v_axial` + `v_normal` into the target, not a lateral side-swipe).
pub fn detect_tip_hit(
    dt: f64,
    attacker_blade: &BladeState,
    defender_prev_pose: &SkeletonPose,
    defender_curr_pose: &SkeletonPose,
) -> Option<TipHit> {
    let capsules = fencer_body_capsules(defender_prev_pose, defender_curr_pose);
    let tip_seg = BLADE_SEGMENTS - 1;
    let tip_axis = (attacker_blade.nodes[BLADE_SEGMENTS] - attacker_blade.nodes[tip_seg])
        .normalize_or(Vec3::X);
    let tip_vel = (attacker_blade.nodes[BLADE_SEGMENTS]
        - attacker_blade.prev_nodes[BLADE_SEGMENTS])
        .scale(1.0 / dt);

    let tip_r = 0.014;
    let mut best_hit: Option<TipHit> = None;

    for cap in &capsules {
        let r_sum = tip_r + cap.radius;
        if let Some(hit) = swept_segment_capsule_ccd(
            attacker_blade.prev_nodes[tip_seg],
            attacker_blade.prev_nodes[BLADE_SEGMENTS],
            attacker_blade.nodes[tip_seg],
            attacker_blade.nodes[BLADE_SEGMENTS],
            cap.prev_a,
            cap.prev_b,
            cap.curr_a,
            cap.curr_b,
            r_sum,
        ) {
            // Must strike with the actual tip button, not the side of the foible.
            if hit.u_a < 0.86 {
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
                let intensity = v_axial.max(0.5) + hit.penetration * 40.0;
                let candidate = TipHit {
                    zone: cap.zone,
                    pos: hit.point_a,
                    intensity,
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
