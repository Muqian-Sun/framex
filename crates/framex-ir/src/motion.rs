//! Deterministic frame-driven motion math: interpolation, cubic-bezier easing, and analytical closed-form damped spring.

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use thiserror::Error;

#[derive(Debug, Error)]
pub enum MotionError {
    #[error("interpolate: input_range({0}) and output_range({1}) must have equal length >= 2")]
    MismatchedRanges(usize, usize),
    #[error("interpolate: input_range must be strictly increasing")]
    NonIncreasingRange,
    #[error("spring: fps must be > 0, got {0}")]
    InvalidFps(f64),
    #[error("spring: invalid physics params mass={mass} stiffness={stiffness} damping={damping}")]
    InvalidSpringParams {
        mass: f64,
        stiffness: f64,
        damping: f64,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum Extrapolation {
    #[default]
    Clamp,
    Extend,
    Identity,
}

#[derive(Debug, Clone, Copy, PartialEq, Default, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum Easing {
    #[default]
    Linear,
    QuadIn,
    QuadOut,
    QuadInOut,
    CubicIn,
    CubicOut,
    CubicInOut,
    ExpoOut,
    BackOut,
    CubicBezier { x1: f64, y1: f64, x2: f64, y2: f64 },
}

impl Easing {
    pub fn apply(self, t: f64) -> f64 {
        match self {
            Easing::Linear => t,
            Easing::QuadIn => t * t,
            Easing::QuadOut => 1.0 - (1.0 - t) * (1.0 - t),
            Easing::QuadInOut => {
                if t < 0.5 {
                    2.0 * t * t
                } else {
                    1.0 - (-2.0 * t + 2.0).powi(2) / 2.0
                }
            }
            Easing::CubicIn => t * t * t,
            Easing::CubicOut => 1.0 - (1.0 - t).powi(3),
            Easing::CubicInOut => {
                if t < 0.5 {
                    4.0 * t * t * t
                } else {
                    1.0 - (-2.0 * t + 2.0).powi(3) / 2.0
                }
            }
            Easing::ExpoOut => {
                if t >= 1.0 {
                    1.0
                } else {
                    1.0 - 2.0_f64.powf(-10.0 * t)
                }
            }
            Easing::BackOut => {
                let c1 = 1.70158;
                let c3 = c1 + 1.0;
                1.0 + c3 * (t - 1.0).powi(3) + c1 * (t - 1.0).powi(2)
            }
            Easing::CubicBezier { x1, y1, x2, y2 } => eval_cubic_bezier(t, x1, y1, x2, y2),
        }
    }
}

/// Solves x(u) = t for u in [0, 1] via Newton-Raphson with bisection fallback, then evaluates y(u).
fn eval_cubic_bezier(t: f64, x1: f64, y1: f64, x2: f64, y2: f64) -> f64 {
    if t <= 0.0 {
        return 0.0;
    }
    if t >= 1.0 {
        return 1.0;
    }
    let sample_x = |u: f64| ((3.0 * (1.0 - u) * (1.0 - u) * x1) + (3.0 * (1.0 - u) * u * x2) + u * u) * u;
    let sample_dx = |u: f64| {
        3.0 * (1.0 - u) * (1.0 - u) * x1 + 6.0 * (1.0 - u) * u * (x2 - x1) + 3.0 * u * u * (1.0 - x2)
    };
    let sample_y = |u: f64| ((3.0 * (1.0 - u) * (1.0 - u) * y1) + (3.0 * (1.0 - u) * u * y2) + u * u) * u;

    let mut u = t;
    for _ in 0..8 {
        let err = sample_x(u) - t;
        if err.abs() < 1e-7 {
            return sample_y(u);
        }
        let dx = sample_dx(u);
        if dx.abs() < 1e-6 {
            break;
        }
        u = (u - err / dx).clamp(0.0, 1.0);
    }

    let mut lo = 0.0;
    let mut hi = 1.0;
    u = t;
    for _ in 0..24 {
        let x = sample_x(u);
        if (x - t).abs() < 1e-7 {
            break;
        }
        if x < t {
            lo = u;
        } else {
            hi = u;
        }
        u = 0.5 * (lo + hi);
    }
    sample_y(u)
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct SpringConfig {
    #[serde(default = "default_damping")]
    pub damping: f64,
    #[serde(default = "default_stiffness")]
    pub stiffness: f64,
    #[serde(default = "default_mass")]
    pub mass: f64,
    #[serde(default)]
    pub overshoot_clamping: bool,
}

fn default_damping() -> f64 {
    10.0
}
fn default_stiffness() -> f64 {
    100.0
}
fn default_mass() -> f64 {
    1.0
}

impl Default for SpringConfig {
    fn default() -> Self {
        Self {
            damping: default_damping(),
            stiffness: default_stiffness(),
            mass: default_mass(),
            overshoot_clamping: false,
        }
    }
}

pub fn interpolate(
    input: f64,
    input_range: &[f64],
    output_range: &[f64],
    easing: Easing,
    left: Extrapolation,
    right: Extrapolation,
) -> Result<f64, MotionError> {
    if input_range.len() < 2 || input_range.len() != output_range.len() {
        return Err(MotionError::MismatchedRanges(
            input_range.len(),
            output_range.len(),
        ));
    }
    for i in 1..input_range.len() {
        if input_range[i] <= input_range[i - 1] {
            return Err(MotionError::NonIncreasingRange);
        }
    }

    let last = input_range.len() - 1;
    let seg = if input <= input_range[0] {
        match left {
            Extrapolation::Identity => return Ok(input),
            Extrapolation::Clamp => return Ok(output_range[0]),
            Extrapolation::Extend => 0,
        }
    } else if input >= input_range[last] {
        match right {
            Extrapolation::Identity => return Ok(input),
            Extrapolation::Clamp => return Ok(output_range[last]),
            Extrapolation::Extend => last - 1,
        }
    } else {
        let mut found = 0;
        for i in 0..last {
            if input >= input_range[i] && input <= input_range[i + 1] {
                found = i;
                break;
            }
        }
        found
    };

    let in_min = input_range[seg];
    let in_max = input_range[seg + 1];
    let out_min = output_range[seg];
    let out_max = output_range[seg + 1];
    let mut progress = (input - in_min) / (in_max - in_min);
    if input >= in_min && input <= in_max {
        progress = easing.apply(progress);
    }
    Ok(out_min + progress * (out_max - out_min))
}

/// Analytical closed-form damped harmonic oscillator spring (zero frame-to-frame drift).
pub fn spring(
    frame: f64,
    fps: f64,
    from: f64,
    to: f64,
    delay: f64,
    config: SpringConfig,
) -> Result<f64, MotionError> {
    if fps <= 0.0 {
        return Err(MotionError::InvalidFps(fps));
    }
    if config.mass <= 0.0 || config.stiffness <= 0.0 || config.damping < 0.0 {
        return Err(MotionError::InvalidSpringParams {
            mass: config.mass,
            stiffness: config.stiffness,
            damping: config.damping,
        });
    }
    let t = (frame - delay) / fps;
    if t <= 0.0 {
        return Ok(from);
    }

    let omega0 = (config.stiffness / config.mass).sqrt();
    let zeta = config.damping / (2.0 * (config.stiffness * config.mass).sqrt());

    let mut value = if zeta < 1.0 - 1e-6 {
        let omega_d = omega0 * (1.0 - zeta * zeta).sqrt();
        let env = (-zeta * omega0 * t).exp();
        1.0 - env * ((omega_d * t).cos() + ((zeta * omega0) / omega_d) * (omega_d * t).sin())
    } else if (zeta - 1.0).abs() <= 1e-6 {
        let env = (-omega0 * t).exp();
        1.0 - env * (1.0 + omega0 * t)
    } else {
        let s = (zeta * zeta - 1.0).sqrt();
        let r1 = -omega0 * (zeta - s);
        let r2 = -omega0 * (zeta + s);
        let c1 = r2 / (r2 - r1);
        let c2 = -r1 / (r2 - r1);
        1.0 - (c1 * (r1 * t).exp() + c2 * (r2 * t).exp())
    };

    if config.overshoot_clamping {
        value = value.clamp(0.0, 1.0);
    }
    Ok(from + value * (to - from))
}
