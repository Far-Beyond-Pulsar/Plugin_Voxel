//! Sines, powers and logarithms that are the same on every machine.
//!
//! The ones of `std` are the operating system's, whose last digits differ
//! from one to another. What makes ground, places what grows on it or finds
//! the cell of a brush takes these: the players of one world, on machines of
//! several kinds, have the same ground (`tests/golden_ground.rs`).

pub(crate) use libm::{asin, atan2, cos, log2, pow, sin, tan};
