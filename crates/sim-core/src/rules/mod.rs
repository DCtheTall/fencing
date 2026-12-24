//! Weapon rulesets and bout scoring configuration.

pub mod epee;
pub mod foil;
pub mod sabre;

use crate::math::Fnv1a64;

/// Configurable bout ruleset parameters.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BoutConfig {
    /// Touch limit to win the bout (e.g. 5 for pools, 15 for DE).
    pub score_limit: u8,
    /// Bout clock duration in seconds (default 180.0 s = 3:00).
    pub bout_duration_secs: f64,
    /// Épée simultaneous double-touch lockout window (seconds, regulation 0.040 s = 40 ms).
    pub epee_lockout_secs: f64,
    /// Foil simultaneous lockout window (seconds, regulation 0.300 s = 300 ms).
    pub foil_lockout_secs: f64,
    /// Sabre simultaneous lockout window (seconds, FIE 2016+ regulation 0.170 s = 170 ms).
    pub sabre_lockout_secs: f64,
    /// FIE sudden-death priority tie-breaker duration in seconds (default 60.0 s = 1:00; 0.0 disables).
    pub priority_duration_secs: f64,
    /// Higher flèche stamina cost (0.090) & slightly lower leap cost (0.025) under persistent stamina.
    /// Defaults to `true` for new bouts; `false` preserves v12 costs (0.048 flèche, 0.030 leap).
    pub high_fleche_cost: bool,
    /// Toggle for allowing `FootworkCmd::Fleche` in Épée & Foil (Sabre always bans flèche per FIE t.101).
    /// Defaults to `true`; set `false` to completely disable flèching (e.g. for flèche-free RL training).
    pub fleche_enabled: bool,
}

impl Default for BoutConfig {
    fn default() -> Self {
        Self {
            score_limit: 15,
            bout_duration_secs: 180.0,
            epee_lockout_secs: 0.040,
            foil_lockout_secs: 0.300,
            sabre_lockout_secs: 0.170,
            priority_duration_secs: 60.0,
            high_fleche_cost: true,
            fleche_enabled: true,
        }
    }
}

impl BoutConfig {
    pub fn hash_into(&self, h: &mut Fnv1a64) {
        h.write_u8(self.score_limit);
        h.write_f64(self.bout_duration_secs);
        h.write_f64(self.epee_lockout_secs);
        h.write_f64(self.foil_lockout_secs);
        h.write_f64(self.sabre_lockout_secs);
        h.write_f64(self.priority_duration_secs);
    }
}
