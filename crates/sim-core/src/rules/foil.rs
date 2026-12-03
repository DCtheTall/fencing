//! FIE Foil ruleset: torso-only valid target (lamé), off-target white lights,
//! 300 ms lockout window, and FIE Right-of-Way (Priority) state machine
//! covering attack initiation, Point-in-Line, beat-attack, parry-riposte,
//! simultaneous actions, and attack-no transitions.

use crate::collision::{EventKind, SimEvent, TargetZone};
use crate::fencer::{FencerState, FootworkState};
use crate::math::Fnv1a64;
use crate::rules::BoutConfig;

/// Window (seconds) within which two opposing attack initiations are judged simultaneous (FIE t.89).
pub const SIMULTANEOUS_WINDOW_SECS: f64 = 0.080;
/// Minimum continuous hold (seconds) with extended threatening arm to establish Point-in-Line (FIE t.84).
pub const POINT_IN_LINE_HOLD_SECS: f64 = 0.150;
/// Minimum root-to-root separation (meters) considered out-of-measure, where a defender may
/// establish Point-in-Line even if the opponent has already started a distant marching advance.
pub const POINT_IN_LINE_OUT_OF_MEASURE_DIST: f64 = 2.80;
/// Time (seconds) a marching attacker may hesitate/stall before losing priority (preparation / attack-no).
pub const HESITATION_TIMEOUT_SECS: f64 = 0.220;
/// Grace window (seconds) for an attacker finishing a lunge (`LungeHold`/`Recovering`) before Attack-No.
pub const ATTACK_END_GRACE_SECS: f64 = 0.080;
/// Time (seconds) a parrying fencer holds priority to launch their riposte before it expires.
pub const RIPOSTE_WINDOW_SECS: f64 = 0.650;
/// Short debounce (seconds) preventing 480 Hz single-bind micro-chatter from double-flipping RoW.
pub const BLADE_CONTACT_DEBOUNCE_SECS: f64 = 0.045;

/// Right-of-Way (priority) holder in Foil (and future Sabre).
#[repr(u8)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum RowOwner {
    #[default]
    None = 0,
    P1 = 1,
    P2 = 2,
}

impl RowOwner {
    #[inline]
    pub const fn from_idx(idx: usize) -> Self {
        match idx {
            0 => Self::P1,
            1 => Self::P2,
            _ => Self::None,
        }
    }

    #[inline]
    pub const fn as_idx(self) -> Option<usize> {
        match self {
            Self::None => None,
            Self::P1 => Some(0),
            Self::P2 => Some(1),
        }
    }

    #[inline]
    pub const fn opponent(self) -> Self {
        match self {
            Self::None => Self::None,
            Self::P1 => Self::P2,
            Self::P2 => Self::P1,
        }
    }

    /// Ego-centric RoW observation value for fencer `idx` (`+1.0` mine, `-1.0` opponent, `0.0` neutral).
    #[inline]
    pub const fn ego_sign(self, idx: usize) -> f64 {
        match (self, idx) {
            (Self::P1, 0) | (Self::P2, 1) => 1.0,
            (Self::P1, 1) | (Self::P2, 0) => -1.0,
            _ => 0.0,
        }
    }

    pub const fn label(self) -> &'static str {
        match self {
            Self::None => "None",
            Self::P1 => "P1",
            Self::P2 => "P2",
        }
    }
}

/// FIE tactical reason for the current Right-of-Way assignment.
#[repr(u8)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum RowReason {
    #[default]
    None = 0,
    /// FIE t.84: extended arm continuously threatening target before opponent's attack.
    PointInLine = 1,
    /// FIE t.83: initial offensive forward action with threatening arm/point.
    Attack = 2,
    /// FIE t.85: attacker beats opponent's blade (forte/middle on foible/middle) to take/keep priority.
    BeatAttack = 3,
    /// FIE t.86: defender parries (guard block or forte-on-foible deflection) and gains riposte priority.
    ParryRiposte = 4,
    /// FIE t.83/t.89: prior attack fell short, retreated, or hesitated without landing.
    AttackNo = 5,
}

impl RowReason {
    pub const fn label(self) -> &'static str {
        match self {
            Self::None => "Neutral",
            Self::PointInLine => "Point-in-Line",
            Self::Attack => "Attack",
            Self::BeatAttack => "Beat-Attack",
            Self::ParryRiposte => "Parry-Riposte",
            Self::AttackNo => "Attack-No",
        }
    }
}

/// Outcome of resolving a Foil `300 ms` lockout window under FIE Right-of-Way rules.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FoilLockoutOutcome {
    pub p1_scored: bool,
    pub p2_scored: bool,
    pub p1_off_target: bool,
    pub p2_off_target: bool,
    pub simultaneous_no_touch: bool,
}

/// In FIE Foil, only the torso (lamé) is valid target; mask, arms, and legs are off-target.
#[inline]
pub const fn is_valid_foil_target(zone: TargetZone) -> bool {
    matches!(zone, TargetZone::Torso)
}

/// Evaluates whether the Foil `300 ms` lockout window is ready to resolve under FIE Right-of-Way.
///
/// Rules implemented (FIE t.81–t.90):
/// - Single hit: valid target (`Torso`) scores 1; off-target (`Mask`/`Arm`/`Leg`) halts with white lamp and no score.
/// - Both fencers hit within `foil_lockout_secs` (`300 ms`):
///   - If `row_owner` hit valid target, `row_owner` scores (even if opponent also hit valid or off-target).
///   - If `row_owner` hit off-target, no touch is awarded (white lamp halts phrase; opponent's counter-attack does not score).
///   - If `row_owner == RowOwner::None` (simultaneous action), no touch is awarded.
#[inline]
pub fn evaluate_foil_lockout(
    timer: f64,
    p1_hit: Option<TargetZone>,
    p2_hit: Option<TargetZone>,
    row_owner: RowOwner,
    config: &BoutConfig,
) -> Option<FoilLockoutOutcome> {
    let both_hit = p1_hit.is_some() && p2_hit.is_some();
    let expired = timer >= config.foil_lockout_secs;
    if !both_hit && !expired {
        return None;
    }

    let p1_valid = p1_hit.map(is_valid_foil_target).unwrap_or(false);
    let p2_valid = p2_hit.map(is_valid_foil_target).unwrap_or(false);
    let p1_off = p1_hit.is_some() && !p1_valid;
    let p2_off = p2_hit.is_some() && !p2_valid;

    if both_hit {
        match row_owner {
            RowOwner::P1 => Some(FoilLockoutOutcome {
                p1_scored: p1_valid,
                p2_scored: false,
                p1_off_target: p1_off,
                p2_off_target: p2_off,
                simultaneous_no_touch: false,
            }),
            RowOwner::P2 => Some(FoilLockoutOutcome {
                p1_scored: false,
                p2_scored: p2_valid,
                p1_off_target: p1_off,
                p2_off_target: p2_off,
                simultaneous_no_touch: false,
            }),
            RowOwner::None => Some(FoilLockoutOutcome {
                p1_scored: false,
                p2_scored: false,
                p1_off_target: p1_off,
                p2_off_target: p2_off,
                simultaneous_no_touch: p1_valid && p2_valid,
            }),
        }
    } else {
        Some(FoilLockoutOutcome {
            p1_scored: p1_valid,
            p2_scored: p2_valid,
            p1_off_target: p1_off,
            p2_off_target: p2_off,
            simultaneous_no_touch: false,
        })
    }
}

/// Deterministic FIE Foil Right-of-Way state machine updated at `480 Hz`.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct FoilRowState {
    pub owner: RowOwner,
    pub reason: RowReason,
    /// Elapsed time in the current RoW state (seconds).
    pub phase_timer: f64,
    /// Continuous hesitation / stalling / post-lunge recovery timer for current RoW owner.
    pub hesitation_timer: f64,
    /// Continuous Point-in-Line hold duration for `[P1, P2]` (seconds).
    pub pil_hold: [f64; 2],
    /// True when both fencers initiated attacks simultaneously (`owner == None` until contact or break).
    pub simultaneous_active: bool,
    /// Remaining debounce timer after a blade-contact RoW transition (seconds).
    pub blade_contact_cooldown: f64,
    /// Previous substep arm extension `[P1, P2]` for detecting active threatening extension.
    pub prev_arm_ext: [f64; 2],
}

impl FoilRowState {
    pub fn reset(&mut self) {
        *self = Self::default();
    }

    pub fn hash_into(&self, h: &mut Fnv1a64) {
        h.write_u8(self.owner as u8);
        h.write_u8(self.reason as u8);
        h.write_f64(self.phase_timer);
        h.write_f64(self.hesitation_timer);
        h.write_f64(self.pil_hold[0]);
        h.write_f64(self.pil_hold[1]);
        h.write_u8(u8::from(self.simultaneous_active));
        h.write_f64(self.blade_contact_cooldown);
        h.write_f64(self.prev_arm_ext[0]);
        h.write_f64(self.prev_arm_ext[1]);
    }

    /// True if fencer is currently holding a clean, threatening Point-in-Line posture (FIE t.84).
    #[inline]
    fn is_point_in_line_posture(f: &FencerState) -> bool {
        let on_line = f.blade.root_pitch.abs() <= 0.48 && f.blade.root_yaw.abs() <= 0.48;
        let not_lunging = !matches!(
            f.footwork,
            FootworkState::LungeDrive { .. } | FootworkState::Fleche { .. }
        );
        f.arm_extension >= 0.85 && on_line && not_lunging
    }

    /// True if fencer is actively executing or initiating an FIE offensive attack (FIE t.83).
    #[inline]
    fn is_attacking(f: &FencerState, prev_arm: f64) -> bool {
        let fwd_vx = f.root_vx * f.facing;
        let on_target_cone = f.blade.root_pitch.abs() <= 0.60 && f.blade.root_yaw.abs() <= 0.60;
        let actively_extending = f.arm_extension > prev_arm + 0.0004 && f.arm_extension >= 0.30;
        let threatening_arm = on_target_cone && (f.arm_extension >= 0.52 || actively_extending);

        match f.footwork {
            FootworkState::LungeDrive { .. } | FootworkState::Fleche { .. } => {
                f.arm_extension >= 0.30 && on_target_cone
            }
            FootworkState::StepReach { dir, .. } | FootworkState::StepClose { dir, .. } => {
                dir > 0.0 && threatening_arm
            }
            _ => fwd_vx >= 0.35 && threatening_arm,
        }
    }

    /// True if fencer is actively retreating or recovering off an ended attack.
    #[inline]
    fn is_retreating_or_finished(f: &FencerState) -> bool {
        let fwd_vx = f.root_vx * f.facing;
        matches!(
            f.footwork,
            FootworkState::LungeHold { .. } | FootworkState::Recovering { .. }
        ) || fwd_vx < -0.25
    }

    /// True if fencer is actively executing or initiating an FIE Sabre offensive attack (FIE t.101).
    ///
    /// Unlike Foil, Sabre bans offensive flèche (`FootworkState::Fleche` returns `false`), and
    /// accepts cutting blade motions/sweeps as threatening offensive actions.
    #[inline]
    fn is_attacking_sabre(f: &FencerState, prev_arm: f64) -> bool {
        if matches!(f.footwork, FootworkState::Fleche { .. }) {
            return false;
        }
        let fwd_vx = f.root_vx * f.facing;
        let active_cut_swing =
            f.blade.root_omega_pitch.hypot(f.blade.root_omega_yaw) >= 2.2 || f.blade.tip_speed >= 2.2;
        let on_target_cone = f.blade.root_pitch.abs() <= 0.85 && f.blade.root_yaw.abs() <= 0.85;
        let actively_extending = f.arm_extension > prev_arm + 0.0004 && f.arm_extension >= 0.25;
        let threatening =
            on_target_cone && (f.arm_extension >= 0.45 || actively_extending || active_cut_swing);

        match f.footwork {
            FootworkState::LungeDrive { .. } => {
                (f.arm_extension >= 0.25 || active_cut_swing) && on_target_cone
            }
            FootworkState::StepReach { dir, .. } | FootworkState::StepClose { dir, .. } => {
                dir > 0.0 && threatening
            }
            _ => fwd_vx >= 0.35 && threatening,
        }
    }

    /// Updates Right-of-Way for FIE Foil at `480 Hz`.
    pub fn update(&mut self, dt: f64, fencers: &[FencerState; 2]) {
        self.update_with_timing(
            dt,
            fencers,
            false,
            SIMULTANEOUS_WINDOW_SECS,
            HESITATION_TIMEOUT_SECS,
        );
    }

    /// Updates Right-of-Way for FIE Sabre at `480 Hz` (tighter simultaneous & hesitation windows,
    /// cut-aware attack detection, and banned offensive flèche).
    pub fn update_sabre(&mut self, dt: f64, fencers: &[FencerState; 2]) {
        self.update_with_timing(
            dt,
            fencers,
            true,
            crate::rules::sabre::SABRE_SIMULTANEOUS_WINDOW_SECS,
            crate::rules::sabre::SABRE_HESITATION_TIMEOUT_SECS,
        );
    }

    fn update_with_timing(
        &mut self,
        dt: f64,
        fencers: &[FencerState; 2],
        is_sabre: bool,
        simultaneous_window: f64,
        hesitation_timeout: f64,
    ) {
        self.phase_timer += dt;
        self.blade_contact_cooldown = (self.blade_contact_cooldown - dt).max(0.0);

        let attacking = if is_sabre {
            [
                Self::is_attacking_sabre(&fencers[0], self.prev_arm_ext[0]),
                Self::is_attacking_sabre(&fencers[1], self.prev_arm_ext[1]),
            ]
        } else {
            [
                Self::is_attacking(&fencers[0], self.prev_arm_ext[0]),
                Self::is_attacking(&fencers[1], self.prev_arm_ext[1]),
            ]
        };
        let pil_posture = [
            Self::is_point_in_line_posture(&fencers[0]),
            Self::is_point_in_line_posture(&fencers[1]),
        ];

        // Update continuous Point-in-Line hold timers.
        for (hold, &is_pil) in self.pil_hold.iter_mut().zip(pil_posture.iter()) {
            if is_pil {
                *hold = (*hold + dt).min(2.0);
            } else {
                *hold = 0.0;
            }
        }

        let sep = (fencers[1].root_x - fencers[0].root_x).abs();
        let out_of_measure = sep >= POINT_IN_LINE_OUT_OF_MEASURE_DIST;

        match self.owner {
            RowOwner::None => {
                // If locked in simultaneous attacks, stay neutral until at least one fencer stops attacking.
                if self.simultaneous_active {
                    if attacking[0] && !attacking[1] {
                        self.simultaneous_active = false;
                        self.set_owner(RowOwner::P1, RowReason::Attack);
                    } else if attacking[1] && !attacking[0] {
                        self.simultaneous_active = false;
                        self.set_owner(RowOwner::P2, RowReason::Attack);
                    } else if !attacking[0] && !attacking[1] {
                        self.simultaneous_active = false;
                        self.reason = RowReason::None;
                        self.phase_timer = 0.0;
                    }
                } else {
                    // Check Point-in-Line establishment first (FIE t.84).
                    // Out of measure (>= 2.80 m), a clean Point-in-Line establishes even against a
                    // distant marching advance, forcing the marcher to beat the line.
                    let p1_pil = self.pil_hold[0] >= POINT_IN_LINE_HOLD_SECS;
                    let p2_pil = self.pil_hold[1] >= POINT_IN_LINE_HOLD_SECS;
                    if p1_pil && !p2_pil && (!attacking[1] || out_of_measure) {
                        self.set_owner(RowOwner::P1, RowReason::PointInLine);
                    } else if p2_pil && !p1_pil && (!attacking[0] || out_of_measure) {
                        self.set_owner(RowOwner::P2, RowReason::PointInLine);
                    } else if attacking[0] && attacking[1] {
                        // Both initiated attacks on the exact same substep -> Simultaneous.
                        self.simultaneous_active = true;
                        self.reason = RowReason::None;
                        self.phase_timer = 0.0;
                    } else if attacking[0] {
                        self.set_owner(RowOwner::P1, RowReason::Attack);
                    } else if attacking[1] {
                        self.set_owner(RowOwner::P2, RowReason::Attack);
                    }
                }
            }
            RowOwner::P1 | RowOwner::P2 => {
                let idx = self.owner.as_idx().unwrap();
                let opp_idx = 1 - idx;
                let me = &fencers[idx];

                match self.reason {
                    RowReason::PointInLine => {
                        // Point-in-Line holds until arm is bent/withdrawn, point goes off-line,
                        // or holder transitions into their own lunge/attack (or blade is beaten).
                        if matches!(
                            me.footwork,
                            FootworkState::LungeDrive { .. } | FootworkState::Fleche { .. }
                        ) {
                            self.set_owner(self.owner, RowReason::Attack);
                        } else if me.arm_extension < 0.72
                            || me.blade.root_pitch.abs() > 0.55
                            || me.blade.root_yaw.abs() > 0.55
                        {
                            self.pil_hold[idx] = 0.0;
                            self.clear_owner(RowReason::None);
                            if attacking[opp_idx] {
                                self.set_owner(RowOwner::from_idx(opp_idx), RowReason::Attack);
                            }
                        }
                    }
                    RowReason::Attack | RowReason::BeatAttack => {
                        // FIE t.84: If the attacker is only marching out of measure (not lunging/flèching
                        // and has not beaten the blade), a defender who cleanly holds Point-in-Line
                        // establishes priority and forces the attacker to beat the line.
                        let attacker_committing = matches!(
                            me.footwork,
                            FootworkState::LungeDrive { .. } | FootworkState::Fleche { .. }
                        );
                        if self.reason == RowReason::Attack
                            && out_of_measure
                            && !attacker_committing
                            && self.pil_hold[opp_idx] >= POINT_IN_LINE_HOLD_SECS
                        {
                            self.set_owner(RowOwner::from_idx(opp_idx), RowReason::PointInLine);
                        } else if self.reason == RowReason::Attack
                            && self.phase_timer <= simultaneous_window
                            && attacking[opp_idx]
                        {
                            self.owner = RowOwner::None;
                            self.reason = RowReason::None;
                            self.simultaneous_active = true;
                            self.phase_timer = 0.0;
                            self.hesitation_timer = 0.0;
                        } else if Self::is_retreating_or_finished(me) {
                            // Attack ended (fell short / LungeHold / Recovering / retreating).
                            self.hesitation_timer += dt;
                            if self.hesitation_timer >= ATTACK_END_GRACE_SECS {
                                self.clear_owner(RowReason::AttackNo);
                                if attacking[opp_idx] {
                                    self.set_owner(RowOwner::from_idx(opp_idx), RowReason::Attack);
                                }
                            }
                        } else if attacking[idx] {
                            // Still cleanly pressing the attack.
                            self.hesitation_timer = 0.0;
                        } else {
                            // Marching hesitation / arm withdrawal (preparation).
                            self.hesitation_timer += dt;
                            if self.hesitation_timer >= hesitation_timeout {
                                self.clear_owner(RowReason::AttackNo);
                                if attacking[opp_idx] {
                                    self.set_owner(RowOwner::from_idx(opp_idx), RowReason::Attack);
                                }
                            }
                        }
                    }
                    RowReason::ParryRiposte => {
                        // Parrier holds priority for their riposte window (extended while actively riposting).
                        let riposting = attacking[idx]
                            || (me.arm_extension >= 0.55
                                && me.blade.root_pitch.abs() <= 0.60
                                && me.blade.root_yaw.abs() <= 0.60
                                && !Self::is_retreating_or_finished(me));
                        if Self::is_retreating_or_finished(me) {
                            self.hesitation_timer += dt;
                            if self.hesitation_timer >= ATTACK_END_GRACE_SECS {
                                self.clear_owner(RowReason::AttackNo);
                                if attacking[opp_idx] {
                                    self.set_owner(RowOwner::from_idx(opp_idx), RowReason::Attack);
                                }
                            }
                        } else if riposting {
                            self.hesitation_timer = 0.0;
                        } else {
                            self.hesitation_timer += dt;
                            if self.phase_timer >= RIPOSTE_WINDOW_SECS
                                || self.hesitation_timer >= hesitation_timeout
                            {
                                self.clear_owner(RowReason::AttackNo);
                                if attacking[opp_idx] {
                                    self.set_owner(RowOwner::from_idx(opp_idx), RowReason::Attack);
                                }
                            }
                        }
                    }
                    RowReason::None | RowReason::AttackNo => {
                        self.clear_owner(RowReason::None);
                    }
                }
            }
        }

        self.prev_arm_ext = [fencers[0].arm_extension, fencers[1].arm_extension];
    }

    /// Updates Right-of-Way on a 480 Hz blade-on-blade or bell-guard collision (FIE t.85–t.87).
    ///
    /// - `GuardBlock`: defender whose bell guard blocked the incoming blade gains `ParryRiposte`.
    /// - `PointInLine` beaten: opponent who beats/deflects the blade breaks Point-in-Line and gains `BeatAttack`.
    /// - Active attacker parried: defender with forte-on-foible leverage (`d_u + 0.02 < a_u`) or
    ///   who displaced the attacker's blade more (`opp_blade_moved[d] > opp_blade_moved[a]`) gains `ParryRiposte`.
    /// - Ambiguous / neutral / simultaneous blade contact: decided by (1) whoever made contact
    ///   closer to the forte (`smaller u`), then (2) whoever moved the opponent's blade more
    ///   (`opp_blade_moved[i]` = meters of displacement imparted to opponent's blade during collision).
    pub fn on_blade_contact(
        &mut self,
        ev: SimEvent,
        fencers: &[FencerState; 2],
        opp_blade_moved: [f64; 2],
    ) {
        if !matches!(
            ev.kind,
            EventKind::BladeContact | EventKind::BladeBeat | EventKind::GuardBlock
        ) {
            return;
        }

        // 1. Bell-guard block is an unambiguous defensive parry.
        if ev.kind == EventKind::GuardBlock {
            if ev.p1_u < 0.15 && ev.p2_u > 0.30 {
                self.pil_hold[1] = 0.0;
                self.set_owner(RowOwner::P1, RowReason::ParryRiposte);
                self.blade_contact_cooldown = BLADE_CONTACT_DEBOUNCE_SECS;
            } else if ev.p2_u < 0.15 && ev.p1_u > 0.30 {
                self.pil_hold[0] = 0.0;
                self.set_owner(RowOwner::P2, RowReason::ParryRiposte);
                self.blade_contact_cooldown = BLADE_CONTACT_DEBOUNCE_SECS;
            }
            return;
        }

        // Ignore ultra-light grazing contacts unless it's an explicit BladeBeat.
        if ev.kind != EventKind::BladeBeat && ev.intensity < 0.35 {
            return;
        }

        if self.blade_contact_cooldown > 0.0 && self.owner != RowOwner::None {
            return;
        }

        let u = [ev.p1_u, ev.p2_u];
        let speed = [
            fencers[0]
                .blade
                .root_omega_pitch
                .hypot(fencers[0].blade.root_omega_yaw)
                + fencers[0].blade.tip_speed * 0.5,
            fencers[1]
                .blade
                .root_omega_pitch
                .hypot(fencers[1].blade.root_omega_yaw)
                + fencers[1].blade.tip_speed * 0.5,
        ];

        // Referee tie-breaker for ambiguous blade contact:
        // (1) Closer to forte (smaller u by > 0.02),
        // (2) Moved the opponent's blade more (larger opp_blade_moved by > 1e-4 m),
        // (3) Fallback to active blade speed if numerically identical.
        let ambiguous_winner = || -> Option<usize> {
            let u_diff = u[1] - u[0]; // > 0 => P1 closer to forte
            if u_diff > 0.02 {
                Some(0)
            } else if u_diff < -0.02 {
                Some(1)
            } else {
                let disp_diff = opp_blade_moved[0] - opp_blade_moved[1];
                if disp_diff > 1e-4 {
                    Some(0)
                } else if disp_diff < -1e-4 {
                    Some(1)
                } else if speed[0] > speed[1] * 1.05 {
                    Some(0)
                } else if speed[1] > speed[0] * 1.05 {
                    Some(1)
                } else {
                    None
                }
            }
        };

        match self.owner {
            RowOwner::P1 | RowOwner::P2 => {
                let owner_idx = self.owner.as_idx().unwrap();
                let opp_idx = 1 - owner_idx;
                let a_u = u[owner_idx];
                let d_u = u[opp_idx];

                // Case A: Point-in-Line beaten by opponent (FIE t.84 / t.85).
                if self.reason == RowReason::PointInLine {
                    let opp_beats_pil = ev.kind == EventKind::BladeBeat
                        || d_u <= a_u + 0.12
                        || opp_blade_moved[opp_idx] > opp_blade_moved[owner_idx];
                    if opp_beats_pil {
                        self.pil_hold[owner_idx] = 0.0;
                        self.set_owner(RowOwner::from_idx(opp_idx), RowReason::BeatAttack);
                        self.blade_contact_cooldown = BLADE_CONTACT_DEBOUNCE_SECS;
                    }
                    return;
                }

                // Case B: Active Attack / BeatAttack / ParryRiposte -> Parry vs Attacker Beat.
                let attacker_committing = matches!(
                    fencers[owner_idx].footwork,
                    FootworkState::LungeDrive { .. } | FootworkState::Fleche { .. }
                );
                let attacker_marching = matches!(
                    fencers[owner_idx].footwork,
                    FootworkState::StepReach { dir, .. } | FootworkState::StepClose { dir, .. }
                        if dir > 0.0
                ) || (fencers[owner_idx].root_vx * fencers[owner_idx].facing >= 0.35);
                let defender_forte_parry = d_u <= 0.68 && (d_u + 0.02 < a_u);
                let defender_displaced_more =
                    opp_blade_moved[opp_idx] > opp_blade_moved[owner_idx] + 1e-4 && d_u <= 0.72;
                let defender_active_sweep =
                    speed[opp_idx] > speed[owner_idx] * 1.15 && ev.intensity >= 0.45;
                let defender_stops_attack = (attacker_committing || attacker_marching)
                    && d_u <= 0.68
                    && d_u <= a_u + 0.06
                    && (ev.intensity >= 0.80 || defender_displaced_more || defender_active_sweep);
                let ambiguous_to_defender =
                    (d_u - a_u).abs() <= 0.02 && ambiguous_winner() == Some(opp_idx);

                if defender_forte_parry
                    || defender_stops_attack
                    || defender_displaced_more
                    || ambiguous_to_defender
                {
                    self.pil_hold[owner_idx] = 0.0;
                    self.set_owner(RowOwner::from_idx(opp_idx), RowReason::ParryRiposte);
                    self.blade_contact_cooldown = BLADE_CONTACT_DEBOUNCE_SECS;
                } else if (a_u + 0.02 < d_u)
                    || opp_blade_moved[owner_idx] > opp_blade_moved[opp_idx] + 1e-4
                    || (ev.kind == EventKind::BladeBeat && a_u <= d_u + 0.02)
                {
                    // Attacker cleanly beat defender's blade -> Beat-Attack keeps/refreshes priority.
                    self.pil_hold[opp_idx] = 0.0;
                    self.set_owner(self.owner, RowReason::BeatAttack);
                    self.blade_contact_cooldown = BLADE_CONTACT_DEBOUNCE_SECS;
                }
            }
            RowOwner::None => {
                // Neutral / Simultaneous blade contact -> closer to forte, else moved opponent's blade more.
                if let Some(winner_idx) = ambiguous_winner() {
                    self.pil_hold[1 - winner_idx] = 0.0;
                    self.set_owner(RowOwner::from_idx(winner_idx), RowReason::BeatAttack);
                    self.blade_contact_cooldown = BLADE_CONTACT_DEBOUNCE_SECS;
                }
            }
        }
    }

    #[inline]
    fn set_owner(&mut self, owner: RowOwner, reason: RowReason) {
        self.owner = owner;
        self.reason = reason;
        self.phase_timer = 0.0;
        self.hesitation_timer = 0.0;
        self.simultaneous_active = false;
    }

    #[inline]
    fn clear_owner(&mut self, reason: RowReason) {
        self.owner = RowOwner::None;
        self.reason = reason;
        self.phase_timer = 0.0;
        self.hesitation_timer = 0.0;
        self.simultaneous_active = false;
    }
}
