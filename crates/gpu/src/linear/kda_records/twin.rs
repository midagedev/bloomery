//! The host's transcription of the record launches: one value column at a time, in the card's order of
//! operations.

use super::HEAD;

/// A store with its records, as the card holds them for one lane of `n_v` value heads.
#[derive(Clone, Debug, PartialEq)]
pub struct Twin {
    pub n_v: usize,
    pub rows: usize,
    pub state: Vec<f32>,
    pub stamp: u32,
    pub record: Vec<f32>,
    pub marks: Vec<u32>,
}

/// One row's inputs of the rule: `k` and `q` a head's keys and query, `v` and `decay` `[n_v][HEAD]`, `beta`
/// `[n_v]`. Every value head has a key head of its own.
#[derive(Clone, Debug)]
pub struct Row {
    pub q: Vec<f32>,
    pub k: Vec<f32>,
    pub v: Vec<f32>,
    pub beta: Vec<f32>,
    pub decay: Vec<f32>,
}

/// A launch the card raises its fault word for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Faulted;

impl Twin {
    #[must_use]
    pub fn new(n_v: usize, rows: usize) -> Twin {
        Twin {
            n_v,
            rows,
            state: vec![0.0; n_v * HEAD * HEAD],
            stamp: 0,
            record: vec![0.0; rows * n_v * 3 * HEAD],
            marks: vec![u32::MAX; rows],
        }
    }

    /// The step in place: `kda_delta_lanes` over one lane.
    pub fn step(&mut self, row: &Row, dot: fn(&[f32], &[f32]) -> f32) -> Vec<f32> {
        let mut o = vec![0.0; self.n_v * HEAD];
        for h in 0..self.n_v {
            let at = h * HEAD..(h + 1) * HEAD;
            let (k, q, d) = (&row.k[at.clone()], &row.q[at.clone()], &row.decay[at]);
            for col in 0..HEAD {
                let s = &mut self.state[(h * HEAD + col) * HEAD..][..HEAD];
                advance(s, k, d, |s| {
                    (row.v[h * HEAD + col] - dot(s, k)) * row.beta[h]
                });
                o[h * HEAD + col] = dot(s, q);
            }
        }
        self.stamp += 1;
        o
    }

    /// `kda_delta_records`: the records of `from .. pos` folded, written back when `commit`, then `rows`
    /// from `pos` recorded, the state left at `pos`.
    pub fn records(
        &mut self,
        (from, pos): (u32, u32),
        rows: &[Row],
        commit: bool,
        dot: fn(&[f32], &[f32]) -> f32,
    ) -> Result<Vec<Vec<f32>>, Faulted> {
        let pending = pos.wrapping_sub(from) as usize;
        let held = |p: u32| self.marks[p as usize % self.rows] == p;
        if pending + rows.len() > self.rows || self.stamp != from || !(from..pos).all(held) {
            return Err(Faulted);
        }
        let mut out = vec![vec![0.0; self.n_v * HEAD]; rows.len()];
        for h in 0..self.n_v {
            for col in 0..HEAD {
                let at = (h * HEAD + col) * HEAD;
                let mut s = self.state[at..at + HEAD].to_vec();
                for p in from..pos {
                    let r = &self.record[((p as usize % self.rows) * self.n_v + h) * 3 * HEAD..];
                    let (k, u, d) = (&r[..HEAD], r[HEAD + col], &r[2 * HEAD..3 * HEAD]);
                    advance(&mut s, k, d, |_| u);
                }
                if commit {
                    self.state[at..at + HEAD].copy_from_slice(&s);
                }
                for (t, row) in rows.iter().enumerate() {
                    let heads = h * HEAD..(h + 1) * HEAD;
                    let (k, q) = (&row.k[heads.clone()], &row.q[heads.clone()]);
                    let d = &row.decay[heads];
                    let u = advance(&mut s, k, d, |s| {
                        (row.v[h * HEAD + col] - dot(s, k)) * row.beta[h]
                    });
                    out[t][h * HEAD + col] = dot(&s, q);
                    let slot = (pos as usize + t) % self.rows;
                    let r = &mut self.record[(slot * self.n_v + h) * 3 * HEAD..][..3 * HEAD];
                    r[..HEAD].copy_from_slice(k);
                    r[HEAD + col] = u;
                    r[2 * HEAD..].copy_from_slice(d);
                }
            }
        }
        if commit {
            self.stamp = pos;
        }
        for t in 0..rows.len() {
            let p = pos + t as u32;
            self.marks[p as usize % self.rows] = p;
        }
        Ok(out)
    }
}

/// One row over a column's keys: decayed, then moved by its update `u`, which `of` reads off the decayed
/// keys. Returns `u`.
fn advance(s: &mut [f32], k: &[f32], decay: &[f32], of: impl FnOnce(&[f32]) -> f32) -> f32 {
    for (s, d) in s.iter_mut().zip(decay) {
        *s *= d;
    }
    let u = of(s);
    for (s, k) in s.iter_mut().zip(k) {
        *s = k.mul_add(u, *s);
    }
    u
}
