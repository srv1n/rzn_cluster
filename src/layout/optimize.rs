//! The layout optimiser, one epoch at a time.
//!
//! Each epoch, in parallel over points: a point reads every position from the previous epoch's snapshot,
//! sums the pull of its edges sampled this epoch and the push of their negative samples, and writes only
//! its own position. Random numbers come from the stream for (seed, stage, point key, epoch), so the
//! result does not depend on the thread count. This is the scheme `uwot` documents as `batch = TRUE`.
//!
//! Edge sampling follows `umap-learn`: an edge of weight `w` is sampled once every `max_weight / w`
//! epochs (so edges under `max_weight / epochs` never are), and each sample draws `negative_rate`
//! negative samples uniformly from the reference points. Here the schedule is a pure function of the
//! epoch, not a stored counter: an edge with `r = w / max_weight` is sampled in epoch `n` when
//! `floor((n + 1) r)` exceeds `floor(n r)`.

use super::Optimizer;
use super::curve::Curve;
use super::fuzzy::FuzzyGraph;
use crate::control::{Control, Stage};
use crate::error::{Error, Result, try_vec};
use crate::rng::{Rng, mix};
use rayon::prelude::*;

/// Points per parallel task.
const CHUNK: usize = 1024;
/// `umap-learn`'s gradient clip for plain steps.
const CLIP: f32 = 4.0;
/// Adam constants of `umap-learn` 0.6.
const BETA1: f32 = 0.9;
const BETA2: f32 = 0.99;
const ADAM_EPS: f32 = 1e-4;

/// Epochs and step sizes.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Schedule {
    pub epochs: usize,
    pub learning_rate: f32,
    pub repulsion: f32,
    pub negative_rate: usize,
    pub optimizer: Optimizer,
}

impl Schedule {
    /// Step size of epoch `n`.
    fn alpha(&self, n: usize) -> f32 {
        let (lr, total) = (self.learning_rate as f64, self.epochs as f64);
        let x = n as f64;
        let a = match self.optimizer {
            // Linear decay, as `umap-learn`'s plain optimiser.
            Optimizer::Sgd => lr * (1.0 - x / total),
            // `umap-learn` 0.6's Adam schedule (without a "good" start): a warm-up from 2 lr down to 0.1,
            // then a linear decay from 0.2 to 0.05.
            Optimizer::Adam => {
                let warm = (total / 2.0).min(100.0).floor();
                if x < warm {
                    (2.0 * lr - 0.1) * (1.0 - x / warm).powi(2) + 0.1
                } else {
                    0.15 * (1.0 - (x - warm) / (total - warm)) + 0.05
                }
            }
        };
        a as f32
    }
}

#[inline]
fn clip(x: f32) -> f32 {
    x.clamp(-CLIP, CLIP)
}

/// The points that move and what they are pulled toward.
pub(crate) struct Problem<'a> {
    /// Positions of the moving points, row-major, `dim` per point: the start in, the result out.
    pub head: &'a mut [f32],
    /// Fixed reference points that edges and negative samples refer to; `None` when they are the moving
    /// points themselves (a fit).
    pub tail: Option<&'a [f32]>,
    /// One row per moving point; columns index the reference points.
    pub graph: &'a FuzzyGraph,
    /// The weight sampled every epoch (the largest weight of the fit).
    pub max_weight: f32,
    /// Random-stream key of each moving point; `None` uses the point's index.
    pub keys: Option<&'a [u64]>,
    pub dim: usize,
}

/// Runs `s.epochs` epochs on `p`. Progress and cancel checks once per epoch under `stage`.
pub(crate) fn run(p: Problem, curve: Curve, s: &Schedule, seed: u64, stage: Stage, c: &Control) -> Result<()> {
    let dim = p.dim;
    let m = p.head.len() / dim.max(1);
    if dim == 0 || p.head.len() != m * dim || p.graph.len() != m {
        return Err(Error::LengthMismatch { expected: m, got: p.graph.len() });
    }
    if p.keys.is_some_and(|k| k.len() != m) {
        return Err(Error::LengthMismatch { expected: m, got: p.keys.map_or(0, |k| k.len()) });
    }
    let n_ref = p.tail.map_or(m, |t| t.len() / dim);
    let tracker = c.tracker(stage, s.epochs as u64);
    c.check()?;
    if s.epochs == 0 || p.max_weight <= 0.0 || n_ref == 0 {
        tracker.finish();
        return Ok(());
    }
    let adam = s.optimizer == Optimizer::Adam;
    let mut cur = try_vec(m * dim, 0f32)?;
    cur.copy_from_slice(p.head);
    let mut next = try_vec(m * dim, 0f32)?;
    let state_len = if adam { m * dim } else { 0 };
    let mut am = try_vec(state_len, 0f32)?;
    let mut av = try_vec(state_len, 0f32)?;
    // An edge of weight w is sampled (w / max_weight) times per epoch on average, at most once.
    let inv_max = 1.0 / p.max_weight as f64;
    let (a, b) = (curve.a, curve.b);
    let gamma = s.repulsion;
    let fit = p.tail.is_none();

    for epoch in 0..s.epochs {
        let alpha = s.alpha(epoch);
        let snap: &[f32] = &cur;
        let reference: &[f32] = p.tail.unwrap_or(snap);
        let (e0, e1) = (epoch as f64, epoch as f64 + 1.0);
        let bias1 = 1.0 - BETA1.powi(epoch as i32 + 1);
        let bias2 = 1.0 - BETA2.powi(epoch as i32 + 1);
        let work = |chunk: usize, out: &mut [f32], ms: &mut [f32], vs: &mut [f32]| {
            let mut grad = vec![0f32; dim];
            for (r, orow) in out.chunks_exact_mut(dim).enumerate() {
                let i = chunk * CHUNK + r;
                let me = &snap[i * dim..(i + 1) * dim];
                grad.iter_mut().for_each(|g| *g = 0.0);
                let mut rng: Option<Rng> = None;
                let (start, end) = (p.graph.offsets[i], p.graph.offsets[i + 1]);
                for e in start..end {
                    let rate = p.graph.weights[e] as f64 * inv_max;
                    if (e1 * rate).floor() <= (e0 * rate).floor() {
                        continue;
                    }
                    let j = p.graph.cols[e] as usize;
                    let other = &reference[j * dim..(j + 1) * dim];
                    let d2: f32 = me.iter().zip(other).map(|(x, y)| (x - y) * (x - y)).sum();
                    if d2 > 0.0 {
                        let pb = d2.powf(b);
                        let coef = -2.0 * a * b * (pb / d2) / (a * pb + 1.0);
                        for t in 0..dim {
                            let gd = coef * (me[t] - other[t]);
                            grad[t] += if adam { gd } else { clip(gd) };
                        }
                    }
                    if gamma <= 0.0 {
                        continue;
                    }
                    let rng = rng.get_or_insert_with(|| {
                        let key = p.keys.map_or(i as u64, |k| k[i]);
                        Rng::stream(
                            seed,
                            stage.id(),
                            mix(key).wrapping_add((epoch as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15)),
                        )
                    });
                    for _ in 0..s.negative_rate {
                        let k = rng.below(n_ref as u64) as usize;
                        if fit && k == i {
                            continue;
                        }
                        let other = &reference[k * dim..(k + 1) * dim];
                        let d2: f32 = me.iter().zip(other).map(|(x, y)| (x - y) * (x - y)).sum();
                        if d2 <= 0.0 {
                            continue;
                        }
                        let coef = 2.0 * gamma * b / ((0.001 + d2) * (a * d2.powf(b) + 1.0));
                        if adam {
                            let gn = (coef * coef * d2).sqrt();
                            let scale = gamma.min(16.0) * (gn / gamma).tanh() / gn;
                            for t in 0..dim {
                                grad[t] += coef * (me[t] - other[t]) * scale;
                            }
                        } else {
                            for t in 0..dim {
                                grad[t] += clip(coef * (me[t] - other[t]));
                            }
                        }
                    }
                }
                if adam {
                    let (mrow, vrow) = (&mut ms[r * dim..(r + 1) * dim], &mut vs[r * dim..(r + 1) * dim]);
                    for t in 0..dim {
                        let g = grad[t];
                        orow[t] = me[t];
                        if g != 0.0 {
                            mrow[t] = BETA1 * mrow[t] + (1.0 - BETA1) * g;
                            vrow[t] = BETA2 * vrow[t] + (1.0 - BETA2) * g * g;
                            let (mh, vh) = (mrow[t] / bias1, vrow[t] / bias2);
                            orow[t] += alpha * mh / (vh.sqrt() + ADAM_EPS);
                        }
                    }
                } else {
                    for t in 0..dim {
                        orow[t] = me[t] + alpha * grad[t];
                    }
                }
            }
        };
        if adam {
            next.par_chunks_mut(CHUNK * dim)
                .zip(am.par_chunks_mut(CHUNK * dim))
                .zip(av.par_chunks_mut(CHUNK * dim))
                .enumerate()
                .for_each(|(ch, ((o, ms), vs))| work(ch, o, ms, vs));
        } else {
            next.par_chunks_mut(CHUNK * dim).enumerate().for_each(|(ch, o)| work(ch, o, &mut [], &mut []));
        }
        std::mem::swap(&mut cur, &mut next);
        tracing::debug!(epoch, alpha, "layout epoch");
        tracker.step(1)?;
    }
    tracker.finish();
    p.head.copy_from_slice(&cur);
    Ok(())
}
