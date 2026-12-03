//! FIE Sabre ruleset: above-waist valid target (Mask, Torso, Arm; legs ignored without halt),
//! edge-cut & point-thrust scoring, 170 ms lockout window, banned offensive flèche (FIE t.101),
//! and FIE Sabre Right-of-Way convention.

use crate::collision::TargetZone;
use crate::rules::foil::RowOwner;
use crate::rules::BoutConfig;

/// Tighter Sabre simultaneous attack initiation window (seconds, FIE t.101 / t.106).
pub const SABRE_SIMULTANEOUS_WINDOW_SECS: f64 = 0.060;
/// Faster Sabre hesitation / preparation timeout before Attack-No (seconds).
pub const SABRE_HESITATION_TIMEOUT_SECS: f64 = 0.160;

/// Outcome of resolving a Sabre `170 ms` lockout window under FIE Right-of-Way rules.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SabreLockoutOutcome {
    pub p1_scored: bool,
    pub p2_scored: bool,
    pub simultaneous_no_touch: bool,
}

/// In FIE Sabre (t.105), everything above the waist is valid target: Mask, Torso, and Arms.
/// Legs are off-target and do NOT halt the bout or trigger white lamps.
#[inline]
pub const fn is_valid_sabre_target(zone: TargetZone) -> bool {
    matches!(
        zone,
        TargetZone::Mask | TargetZone::Torso | TargetZone::Arm
    )
}

/// Evaluates whether the Sabre `170 ms` lockout window is ready to resolve under FIE Right-of-Way.
///
/// Rules implemented (FIE t.101–t.109):
/// - Only valid above-waist hits (`Mask` / `Torso` / `Arm`) enter lockout; leg contacts are ignored.
/// - Single valid hit after `sabre_lockout_secs` (`170 ms`): scores 1.
/// - Both fencers hit valid target within `170 ms`:
///   - `RowOwner::P1` -> P1 scores.
///   - `RowOwner::P2` -> P2 scores.
///   - `RowOwner::None` (simultaneous) -> no touch awarded (`simultaneous_no_touch = true`).
#[inline]
pub fn evaluate_sabre_lockout(
    timer: f64,
    p1_hit: Option<TargetZone>,
    p2_hit: Option<TargetZone>,
    row_owner: RowOwner,
    config: &BoutConfig,
) -> Option<SabreLockoutOutcome> {
    let p1_valid = p1_hit.map(is_valid_sabre_target).unwrap_or(false);
    let p2_valid = p2_hit.map(is_valid_sabre_target).unwrap_or(false);
    let both_hit = p1_valid && p2_valid;
    let expired = timer >= config.sabre_lockout_secs;
    if !both_hit && !expired {
        return None;
    }

    if both_hit {
        match row_owner {
            RowOwner::P1 => Some(SabreLockoutOutcome {
                p1_scored: true,
                p2_scored: false,
                simultaneous_no_touch: false,
            }),
            RowOwner::P2 => Some(SabreLockoutOutcome {
                p1_scored: false,
                p2_scored: true,
                simultaneous_no_touch: false,
            }),
            RowOwner::None => Some(SabreLockoutOutcome {
                p1_scored: false,
                p2_scored: false,
                simultaneous_no_touch: true,
            }),
        }
    } else {
        Some(SabreLockoutOutcome {
            p1_scored: p1_valid,
            p2_scored: p2_valid,
            simultaneous_no_touch: false,
        })
    }
}
