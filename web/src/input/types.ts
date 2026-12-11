export const FOOTWORK = {
  IDLE: 0,
  ADVANCE: 1,
  RETREAT: 2,
  LUNGE: 3,
  RECOVER: 4,
  FLECHE: 5,
  LEAP: 6,
} as const;

export const ARM = {
  NEUTRAL: 0,
  EXTEND: 1,
  RETRACT: 2,
} as const;

export const GUARD_LINE = {
  QUARTE: 0,
  SIXTE: 1,
  SEPTIME: 2,
  OCTAVE: 3,
  QUINTE: 4,
  PRIME: 5,
  SECONDE: 6,
  TIERCE: 7,
} as const;

export const STANCE_DEPTH = {
  STANDARD: 0,
  DEEP: 1,
  HIGH: 2,
  /** Quick parry-riposte crouch: shrinks target space & boosts blade control, slower footwork & highest stamina burn. */
  DUCK: 3,
} as const;

export const STANCE = STANCE_DEPTH;

export interface FencerInput {
  footwork: number;
  arm: number;
  line: number;
  /** Normalized wrist target pitch in [-1, 1] (+up, -down). */
  wristPitch: number;
  /** Normalized wrist target yaw in [-1, 1] (+right, -left). */
  wristYaw: number;
  /** Discrete stance depth: 0 = Standard, 1 = Deep, 2 = High, 3 = Duck. */
  stance: number;
}
