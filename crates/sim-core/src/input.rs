//! Compact, bit-exact per-tick fencer input representation.

use crate::math::{clamp, Fnv1a64};

/// Footwork intent for a single 60 Hz simulation tick.
#[repr(u8)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum FootworkCmd {
    #[default]
    Idle = 0,
    Advance = 1,
    Retreat = 2,
    Lunge = 3,
    Recover = 4,
    Fleche = 5,
    Leap = 6,
}

impl FootworkCmd {
    #[inline]
    pub const fn from_u8(v: u8) -> Self {
        match v {
            1 => Self::Advance,
            2 => Self::Retreat,
            3 => Self::Lunge,
            4 => Self::Recover,
            5 => Self::Fleche,
            6 => Self::Leap,
            _ => Self::Idle,
        }
    }
}

/// Sword-arm extension intent.
#[repr(u8)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ArmCmd {
    #[default]
    Neutral = 0,
    Extend = 1,
    Retract = 2,
}

impl ArmCmd {
    #[inline]
    pub const fn from_u8(v: u8) -> Self {
        match v {
            1 => Self::Extend,
            2 => Self::Retract,
            _ => Self::Neutral,
        }
    }
}

/// Eight canonical classical FIE fencing guard/parry lines (1–8).
///
/// Discriminants 0–4 are preserved for backward compatibility with existing replays and bots:
/// `0=Quarte(4), 1=Sixte(6), 2=Septime(7), 3=Octave(8), 4=Quinte(5), 5=Prime(1), 6=Seconde(2), 7=Tierce(3)`.
#[repr(u8)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum GuardLine {
    Quarte = 0,
    #[default]
    Sixte = 1,
    Septime = 2,
    Octave = 3,
    /// High overhead horizontal parry protecting the head/mask (Sabre 5-line).
    Quinte = 4,
    /// Pronated high-inside hand with downward sweeping blade (Line 1).
    Prime = 5,
    /// Pronated low-outside flank/belly parry (Line 2).
    Seconde = 6,
    /// Pronated high-outside guard/parry (Line 3, classical Sabre en-garde).
    Tierce = 7,
}

impl GuardLine {
    #[inline]
    pub const fn from_u8(v: u8) -> Self {
        match v {
            0 => Self::Quarte,
            1 => Self::Sixte,
            2 => Self::Septime,
            3 => Self::Octave,
            4 => Self::Quinte,
            5 => Self::Prime,
            6 => Self::Seconde,
            7 => Self::Tierce,
            _ => Self::Sixte,
        }
    }

    #[inline]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Prime => "Prime (1)",
            Self::Seconde => "Seconde (2)",
            Self::Tierce => "Tierce (3)",
            Self::Quarte => "Quarte (4)",
            Self::Quinte => "Quinte (5)",
            Self::Sixte => "Sixte (6)",
            Self::Septime => "Septime (7)",
            Self::Octave => "Octave (8)",
        }
    }
}

/// Discrete fencer stance depth (4 levels; max 1 stance change per second, only when not mid-step).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(u8)]
pub enum StanceDepth {
    /// Balanced standard en-garde squat (`hip_y = 0.84 m`).
    #[default]
    Standard = 0,
    /// Deep athletic squat (`hip_y = 0.72 m`): quicker footwork/reversals & stronger balance,
    /// faster stamina drain while moving & slower recovery.
    Deep = 1,
    /// Upright/straightened stance (`hip_y = 0.92 m`): slower footwork & less balance,
    /// lowest stamina drain & fastest recovery while standing still.
    High = 2,
    /// Deep parry-riposte duck (`hip_y = 0.64 m`, ducked torso lean): shrinks target space
    /// and provides exceptional balance and blade control, with slower footwork than `Deep`
    /// and the highest leg stamina burn. Intended less for sustained movement and more as a
    /// quick duck for a parry-riposte.
    Duck = 3,
}

impl StanceDepth {
    #[inline]
    pub fn from_u8(v: u8) -> Self {
        match v {
            1 => Self::Deep,
            2 => Self::High,
            3 => Self::Duck,
            _ => Self::Standard,
        }
    }

    #[inline]
    pub fn label(self) -> &'static str {
        match self {
            Self::Standard => "Standard",
            Self::Deep => "Deep",
            Self::High => "High",
            Self::Duck => "Duck",
        }
    }

    /// Monotonic observation encoding (`-1.0` High, `0.0` Standard, `+0.5` Deep, `+1.0` Duck).
    #[inline]
    pub fn obs_value(self) -> f64 {
        match self {
            Self::High => -1.0,
            Self::Standard => 0.0,
            Self::Deep => 0.5,
            Self::Duck => 1.0,
        }
    }

    /// Vertical tier index (`0 = Duck` lowest .. `3 = High` highest) for continuous directional transitions.
    #[inline]
    pub const fn tier(self) -> i8 {
        match self {
            Self::Duck => 0,
            Self::Deep => 1,
            Self::Standard => 2,
            Self::High => 3,
        }
    }
}

/// Quantized per-tick input for one fencer.
///
/// `wrist_pitch` and `wrist_yaw` are fixed-point `i16` values mapping
/// `[-32767, 32767]` to `[-1.0, 1.0]` for bit-exact serialization across
/// Rust, WASM/JS, and Python.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct InputState {
    pub footwork: FootworkCmd,
    pub arm: ArmCmd,
    pub line: GuardLine,
    pub wrist_pitch: i16,
    pub wrist_yaw: i16,
    pub stance: StanceDepth,
}

impl InputState {
    pub const MAX_QUANT: f64 = 32767.0;

    #[inline]
    pub fn new(
        footwork: FootworkCmd,
        arm: ArmCmd,
        line: GuardLine,
        wrist_pitch_norm: f64,
        wrist_yaw_norm: f64,
    ) -> Self {
        Self {
            footwork,
            arm,
            line,
            wrist_pitch: Self::quantize(wrist_pitch_norm),
            wrist_yaw: Self::quantize(wrist_yaw_norm),
            stance: StanceDepth::Standard,
        }
    }

    #[inline]
    pub fn with_stance(mut self, stance: StanceDepth) -> Self {
        self.stance = stance;
        self
    }

    #[inline]
    pub fn quantize(v: f64) -> i16 {
        let clamped = clamp(v, -1.0, 1.0);
        (clamped * Self::MAX_QUANT).round() as i16
    }

    #[inline]
    pub fn wrist_pitch_f64(self) -> f64 {
        (self.wrist_pitch as f64) / Self::MAX_QUANT
    }

    #[inline]
    pub fn wrist_yaw_f64(self) -> f64 {
        (self.wrist_yaw as f64) / Self::MAX_QUANT
    }

    #[inline]
    pub fn hash_into(self, hasher: &mut Fnv1a64) {
        hasher.write_u8(self.footwork as u8);
        hasher.write_u8(self.arm as u8);
        hasher.write_u8(self.line as u8);
        hasher.write_i16(self.wrist_pitch);
        hasher.write_i16(self.wrist_yaw);
        if self.stance != StanceDepth::Standard {
            hasher.write_u8(self.stance as u8);
        }
    }
}
