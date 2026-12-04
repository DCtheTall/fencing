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
        }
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
    }
}
