//! Épée ruleset: full-body valid target, axial tip switch, 40 ms double-touch lockout,
//! and rear piste boundary penalty.

use crate::collision::TargetZone;
use crate::rules::BoutConfig;

/// Outcome of resolving an Épée lockout window once `timer >= epee_lockout_secs`
/// (or both fencers have registered a valid tip hit).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EpeeLockoutOutcome {
    pub p1_scored: bool,
    pub p2_scored: bool,
}

/// In Épée, all body zones (torso, mask, arms, legs) are valid targets.
#[inline]
pub const fn is_valid_epee_target(_zone: TargetZone) -> bool {
    true
}

/// Evaluates whether the Épée lockout window is ready to resolve and award points.
#[inline]
pub fn evaluate_epee_lockout(
    timer: f64,
    p1_hit: Option<TargetZone>,
    p2_hit: Option<TargetZone>,
    config: &BoutConfig,
) -> Option<EpeeLockoutOutcome> {
    let both_hit = p1_hit.is_some() && p2_hit.is_some();
    let expired = timer >= config.epee_lockout_secs;
    if both_hit || expired {
        Some(EpeeLockoutOutcome {
            p1_scored: p1_hit.is_some(),
            p2_scored: p2_hit.is_some(),
        })
    } else {
        None
    }
}
