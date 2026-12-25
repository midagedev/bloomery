//! One Hy4 attention launch as a prompt ran it, its key rows by token, and its exact outputs: the
//! reference the gates' lab modes set the card's kernels beside on a real file's rows.

use gguf::quant::half_to_f32;
use std::sync::atomic::{AtomicUsize, Ordering};

/// The rope lanes in front of the latent, the latent (a key's tail and its value), a key row.
pub const ROPE: usize = 64;
pub const LATENT: usize = 512;
pub const ROW: usize = ROPE + LATENT;

/// A key this far under its row's largest logit is not read: 2,048 of them weigh under 2e-6 of the
/// largest.
const LOGIT_FLOOR: f64 = -21.0;

/// The f16 key rows a launch read, [`ROW`] values each.
pub enum Keys<'a> {
    /// A window layer's: the ring before the chunk, the chunk's own rows and its first position.
    Window {
        ring: &'a [u16],
        stage: &'a [u16],
        base: usize,
    },
    /// A sparse layer's: the cache by position, and each token's list and its live count.
    Listed {
        cache: &'a [u16],
        list: &'a [u32],
        counts: &'a [u32],
    },
}

impl Keys<'_> {
    /// Every row the launch may read, in f32, in the order [`Keys::of`] names them.
    #[must_use]
    pub fn rows(&self) -> Vec<f32> {
        let wide = |v: &[u16]| v.iter().map(|&h| half_to_f32(h)).collect::<Vec<f32>>();
        match self {
            Keys::Window { ring, stage, .. } => [wide(ring), wide(stage)].concat(),
            Keys::Listed { cache, .. } => wide(cache),
        }
    }

    /// The rows token `t` of the launch attends.
    #[must_use]
    pub fn of(&self, t: usize) -> Vec<usize> {
        match self {
            Keys::Window { ring, base, .. } => {
                // A position before the chunk lies in its slot of the ring, the chunk's in the stage.
                let n = ring.len() / ROW;
                let p = base + t;
                (p.saturating_sub(n - 1)..=p)
                    .map(|j| if j < *base { j % n } else { n + j - base })
                    .collect()
            }
            Keys::Listed { list, counts, .. } => {
                let stride = list.len() / counts.len();
                list[t * stride..][..counts[t] as usize]
                    .iter()
                    .map(|&r| r as usize)
                    .collect()
            }
        }
    }
}

/// A launch's queries: `heads` a token, each the [`ROPE`] values before the rotation by its token's
/// `cs` and the [`LATENT`] ones, a sink a head.
pub struct Queries<'a> {
    pub heads: usize,
    pub scale: f32,
    pub rope: &'a [f32],
    pub cs: &'a [f32],
    pub latent: &'a [f32],
    pub sinks: &'a [f32],
}

impl Queries<'_> {
    #[must_use]
    pub fn tokens(&self) -> usize {
        self.latent.len() / (LATENT * self.heads)
    }

    /// Query row `i`, turned in f64 and rounded to f32 once.
    #[must_use]
    pub fn turned(&self, i: usize) -> Vec<f32> {
        let cs = &self.cs[i / self.heads * ROPE..][..ROPE];
        let r = &self.rope[i * ROPE..][..ROPE];
        let mut q: Vec<f32> = (0..ROPE / 2)
            .flat_map(|p| {
                let [a, b, c, s] =
                    [r[2 * p], r[2 * p + 1], cs[2 * p], cs[2 * p + 1]].map(f64::from);
                [(a * c - b * s) as f32, (a * s + b * c) as f32]
            })
            .collect();
        q.extend_from_slice(&self.latent[i * LATENT..][..LATENT]);
        q
    }
}

/// Queries and keys one [`dots`] takes, and the lanes of each of its sums: sixteen sums of four lanes stay
/// in a core's vector registers.
const BLOCK: usize = 4;

/// `a · b + c`, fused where the machine has the instruction.
fn fma(a: f32, b: f32, c: f32) -> f32 {
    if cfg!(any(target_arch = "aarch64", target_feature = "fma")) {
        a.mul_add(b, c)
    } else {
        a * b + c
    }
}

/// The products of [`BLOCK`] queries with [`BLOCK`] keys, in f32.
fn dots(q: [&[f32]; BLOCK], k: [&[f32]; BLOCK]) -> [[f32; BLOCK]; BLOCK] {
    let mut acc = [[[0.0f32; BLOCK]; BLOCK]; BLOCK];
    let q = q.map(|r| r.as_chunks::<BLOCK>().0);
    let k = k.map(|r| r.as_chunks::<BLOCK>().0);
    for d in 0..ROW / BLOCK {
        let (q, k) = (q.map(|r| r[d]), k.map(|r| r[d]));
        for (acc, q) in acc.iter_mut().zip(&q) {
            for (acc, k) in acc.iter_mut().zip(&k) {
                for ((acc, q), k) in acc.iter_mut().zip(q).zip(k) {
                    *acc = fma(*q, *k, *acc);
                }
            }
        }
    }
    acc.map(|q| q.map(|s| (s[0] + s[1]) + (s[2] + s[3])))
}

/// Keys a tile takes: their weighted values are summed in f32 before they join the row's f64 sums, and
/// every head of a token reads a tile before the next one, so its rows stay in a core's cache.
const TILE: usize = 32;

/// One token's outputs, a head after another, over the key rows `keys`, [`ROW`] values each (the maths
/// of [`exact`]).
fn token(q: &Queries<'_>, t: usize, keys: &[f32]) -> Vec<f32> {
    let n = keys.len() / ROW;
    let turned: Vec<Vec<f32>> = (0..q.heads).map(|h| q.turned(t * q.heads + h)).collect();
    // Whole blocks: a missing key is a row of zeros, its product not kept.
    let zeros = [0.0f32; ROW];
    let mut logits = vec![0.0f32; q.heads * n];
    for (tile, rows) in keys.chunks(TILE * ROW).enumerate() {
        for h in (0..q.heads).step_by(BLOCK) {
            let queries = std::array::from_fn(|i| turned.get(h + i).map_or(&zeros[..], |r| r));
            for (b, rows) in rows.chunks(BLOCK * ROW).enumerate() {
                let held = rows.len() / ROW;
                let of = |j: usize| {
                    if j < held {
                        &rows[j * ROW..][..ROW]
                    } else {
                        &zeros
                    }
                };
                let s = dots(queries, std::array::from_fn(of));
                for (i, s) in s.iter().enumerate().take(q.heads - h) {
                    let at = (h + i) * n + tile * TILE + b * BLOCK;
                    for (l, s) in logits[at..].iter_mut().zip(&s[..held]) {
                        *l = q.scale * s;
                    }
                }
            }
        }
    }
    let mut weights = vec![0.0f32; q.heads * n];
    let mut den = vec![0.0f64; q.heads];
    for h in 0..q.heads {
        let logits = &logits[h * n..][..n];
        let most = f64::from(logits.iter().copied().fold(q.sinks[h], f32::max));
        den[h] = (f64::from(q.sinks[h]) - most).exp();
        for (w, &l) in weights[h * n..].iter_mut().zip(logits) {
            let l = f64::from(l) - most;
            if l > LOGIT_FLOOR {
                let exact = l.exp();
                den[h] += exact;
                *w = exact as f32;
            }
        }
    }
    let mut sums = vec![0.0f64; q.heads * LATENT];
    for (tile, rows) in keys.chunks(TILE * ROW).enumerate() {
        for (h, sums) in sums.chunks_mut(LATENT).enumerate() {
            let weights = &weights[h * n + tile * TILE..][..rows.len() / ROW];
            let mut part = [0.0f32; LATENT];
            for (w, rows) in weights.chunks(BLOCK).zip(rows.chunks(BLOCK * ROW)) {
                if w.iter().all(|&w| w == 0.0) {
                    continue;
                }
                let w: [f32; BLOCK] = std::array::from_fn(|j| w.get(j).copied().unwrap_or(0.0));
                let v: [&[f32; LATENT]; BLOCK] = std::array::from_fn(|j| {
                    let row = rows
                        .get(j * ROW..)
                        .filter(|r| !r.is_empty())
                        .unwrap_or(&zeros);
                    row[ROPE..].first_chunk().expect("a key row")
                });
                for d in 0..LATENT {
                    let two = fma(w[1], v[1][d], fma(w[0], v[0][d], part[d]));
                    part[d] = fma(w[3], v[3][d], fma(w[2], v[2][d], two));
                }
            }
            for (y, part) in sums.iter_mut().zip(&part) {
                *y += f64::from(*part);
            }
        }
    }
    let by_head = sums.chunks(LATENT).zip(&den);
    by_head
        .flat_map(|(y, den)| y.iter().map(move |y| (y / den) as f32))
        .collect()
}

/// The launch's outputs ([`LATENT`] a query row): the sink softmax over the keys `keys(t)` names of
/// `rows`. Its products are f32, over the f16 keys as they are and the f32 queries turned in f64; its
/// weights and its sums past [`TILE`] keys are f64. Nothing in it is the card's: an error it has is an f32
/// product's.
#[must_use]
pub fn exact(
    q: &Queries<'_>,
    rows: &[f32],
    keys: &(dyn Fn(usize) -> Vec<usize> + Sync),
) -> Vec<f32> {
    // A token's heads are one unit; the workers take the next one as they finish, since a machine's cores
    // may not be of one speed.
    let (next, tokens) = (AtomicUsize::new(0), q.tokens());
    let workers = std::thread::available_parallelism().map_or(8, |n| n.get());
    let mut out = vec![0.0f32; tokens * q.heads * LATENT];
    let done = std::thread::scope(|s| {
        let work = || {
            let mut mine = Vec::new();
            loop {
                let t = next.fetch_add(1, Ordering::Relaxed);
                if t >= tokens {
                    return mine;
                }
                let keys: Vec<f32> = keys(t)
                    .iter()
                    .flat_map(|&r| &rows[r * ROW..][..ROW])
                    .copied()
                    .collect();
                mine.push((t, token(q, t, &keys)));
            }
        };
        let threads: Vec<_> = (0..workers).map(|_| s.spawn(work)).collect();
        threads
            .into_iter()
            .flat_map(|h| h.join().unwrap_or_else(|e| std::panic::resume_unwind(e)))
            .collect::<Vec<_>>()
    });
    for (t, rows) in done {
        out[t * q.heads * LATENT..][..q.heads * LATENT].copy_from_slice(&rows);
    }
    out
}
