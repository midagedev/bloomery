//! What a load moves in a Ling 3.3 file's tensors before the kernels read them. The file is
//! llama.cpp's form, whose rope turns a head's halves and whose indexer ropes a head's first values;
//! the kernels turn neighbouring pairs of a head's last ones. Three facts:
//!
//! - **The attention's roped rows** ([`Move::HalvesToPairs`]). `conversion/bailingmoe3.py` writes the
//!   64 roped rows of every query head of `attn_q_b`, and those of `attn_kv_a_mqa`, as the pairs' first
//!   values and then their second ones. The kernels turn rows `2i` and `2i + 1` together.
//! - **The indexer's roped rows** ([`Move::HeadToTail`]). The indexer keeps the checkpoint's pairs, in
//!   the first 64 of a head's 128 values. The kernels turn a head's last ones, so every tensor that
//!   holds index channels moves its first half behind its second: the projections by rows, the key
//!   norm's gain and bias and the position table by values. The gate's softmax and the products run
//!   channel by channel and the LayerNorm is the same under a reordering, so the scores are the file's.
//! - **The decay's rate** is `+exp(A_log)` where the kernels read `−exp(A_log)`: a load takes it through
//!   [`RATE`], not through a move.
//!
//! [`move_of`] is the one table: a load asks it for every tensor of a layer and applies what it says.

use super::hparams::Hparams;
use crate::arch::kda::RateSign;

/// The form of the file's `ssm_a`.
pub const RATE: RateSign = RateSign::Positive;

/// What the rows or the values of a tensor are to the rope.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Move {
    /// Of each `head` units the last `rope` hold the pairs' first values, then their second ones:
    /// put each pair together.
    HalvesToPairs { head: usize, rope: usize },
    /// Of each `head` units the first `rope` are the roped ones: move them behind the others.
    HeadToTail { head: usize, rope: usize },
}

/// What a [`Move`] counts in.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Unit {
    /// A row of the tensor (its last dimension's index).
    Row,
    /// One value of every row (its first dimension's index).
    Value,
}

/// What a load does to the tensor of `stem` (the name past `blk.N.`) before a kernel reads it; `None`
/// for a tensor read as it stands.
#[must_use]
pub fn move_of(hp: &Hparams, stem: &str) -> Option<(Unit, Move)> {
    let rope = hp.mla.pe;
    let index = Move::HeadToTail {
        head: hp.indexer.d,
        rope,
    };
    match stem {
        "attn_q_b.weight" => Some((
            Unit::Row,
            Move::HalvesToPairs {
                head: hp.mla.head_k,
                rope,
            },
        )),
        // One head of the latent and the roped key values.
        "attn_kv_a_mqa.weight" => Some((
            Unit::Row,
            Move::HalvesToPairs {
                head: hp.mla.row(),
                rope,
            },
        )),
        "indexer.attn_q_b.weight" | "indexer.attn_k.weight" | "indexer_compressor_gate.weight" => {
            Some((Unit::Row, index))
        }
        "indexer.k_norm.weight" | "indexer.k_norm.bias" | "indexer_compressor_ape.weight" => {
            Some((Unit::Value, index))
        }
        _ => None,
    }
}

impl Move {
    /// The head and the roped units.
    const fn shape(self) -> (usize, usize) {
        match self {
            Move::HalvesToPairs { head, rope } | Move::HeadToTail { head, rope } => (head, rope),
        }
    }

    /// The unit of a head the kernels' unit `at` is read from.
    #[must_use]
    pub const fn source(self, at: usize) -> usize {
        match self {
            Move::HalvesToPairs { head, rope } => {
                let fixed = head - rope;
                if at < fixed {
                    return at;
                }
                let r = at - fixed;
                fixed + r / 2 + (r % 2) * (rope / 2)
            }
            Move::HeadToTail { head, rope } => (at + rope) % head,
        }
    }

    /// `data`, whole heads of units of `unit` values (or bytes) each, in the kernels' order. A length
    /// that is not whole heads and a roped part that is odd or not below the head are a caller's
    /// mistake, a panic by name.
    #[must_use]
    pub fn apply<T: Copy>(self, data: &[T], unit: usize) -> Vec<T> {
        self.check(data, unit);
        let (head, _) = self.shape();
        data.chunks_exact(head * unit)
            .flat_map(|h| {
                (0..head).flat_map(move |at| {
                    let from = self.source(at) * unit;
                    h[from..from + unit].iter().copied()
                })
            })
            .collect()
    }

    /// [`Move::apply`] undone: `data` in the kernels' order, which is the checkpoint's for the
    /// attention's rows, in the file's. A writer of the file calls it, so both sides read one order.
    #[must_use]
    pub fn undo<T: Copy>(self, data: &[T], unit: usize) -> Vec<T> {
        self.check(data, unit);
        let (head, _) = self.shape();
        let mut out = data.to_vec();
        for (to, from) in out
            .chunks_exact_mut(head * unit)
            .zip(data.chunks_exact(head * unit))
        {
            for (at, u) in from.chunks_exact(unit).enumerate() {
                let to_unit = self.source(at) * unit;
                to[to_unit..to_unit + unit].copy_from_slice(u);
            }
        }
        out
    }

    /// Holds a move's caller to its shape: whole heads, and whole roped pairs with others beside them.
    fn check<T>(self, data: &[T], unit: usize) {
        let (head, rope) = self.shape();
        assert!(
            rope.is_multiple_of(2) && rope < head,
            "a head of {head} units with {rope} roped ones"
        );
        assert!(
            unit > 0 && data.len().is_multiple_of(head * unit),
            "{} values are not whole heads of {head} units of {unit}",
            data.len()
        );
    }
}

#[cfg(test)]
mod tests {
    use super::super::fixture::header::released;
    use super::*;

    /// The publisher's rope of one row (M `apply_rotary_pos_emb_interleave`): of `x`, the values `2i`
    /// and `2i + 1` turn together by `pos / base^(2i / dims)`.
    fn rope_pairs(x: &mut [f64], pos: f64, base: f64) {
        let dims = x.len() as f64;
        for (i, p) in x.as_chunks_mut::<2>().0.iter_mut().enumerate() {
            let (s, c) = (pos / base.powf(2.0 * i as f64 / dims)).sin_cos();
            (p[0], p[1]) = (p[0] * c - p[1] * s, p[1] * c + p[0] * s);
        }
    }

    /// llama.cpp's writer (F `conversion/bailingmoe3.py`, `_permute_rope_rows`): the roped rows reshaped
    /// to pairs, the pairs' axis first.
    fn as_llama_cpp_writes(head: &[f64], rope: usize) -> Vec<f64> {
        let (fixed, roped) = head.split_at(head.len() - rope);
        let half = |k: usize| roped.iter().skip(k).step_by(2).copied();
        fixed
            .iter()
            .copied()
            .chain(half(0))
            .chain(half(1))
            .collect()
    }

    fn dot(a: &[f64], b: &[f64]) -> f64 {
        a.iter().zip(b).map(|(a, b)| a * b).sum()
    }

    fn seeded(n: usize, mut s: u32) -> Vec<f64> {
        (0..n)
            .map(|_| {
                s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                f64::from(s >> 8) / f64::from(1u32 << 24) - 0.5
            })
            .collect()
    }

    /// The rope-order trap: a query and a key of the file, moved as [`move_of`] says and turned by the
    /// kernels' rule (the last 64 values, neighbouring pairs), score what the publisher's do; the same
    /// file read with the step left out does not, and nothing else would say so.
    #[test]
    fn the_attentions_roped_rows_are_paired_at_load() {
        let hp = released();
        let (_, mv) = move_of(&hp, "attn_q_b.weight").expect("the query heads move");
        let (head, rope) = mv.shape();
        assert_eq!((head, rope), (192, 64));
        let (q, k) = (seeded(head, 3), seeded(head, 11));
        let turned = |x: &[f64], pos: f64| {
            let mut x = x.to_vec();
            rope_pairs(&mut x[head - rope..], pos, 2e7);
            x
        };
        let want = dot(&turned(&q, 900.0), &turned(&k, 13.0));
        let file = |x: &[f64]| as_llama_cpp_writes(x, rope);
        let loaded = |x: &[f64]| mv.apply(&file(x), 1);
        assert_eq!(loaded(&q), q, "the load undoes the writer's order");
        assert_eq!(mv.undo(&q, 1), file(&q), "the writer's side is llama.cpp's");
        let got = dot(&turned(&loaded(&q), 900.0), &turned(&loaded(&k), 13.0));
        assert!((got - want).abs() < 1e-12, "{got} {want}");
        let unmoved = dot(&turned(&file(&q), 900.0), &turned(&file(&k), 13.0));
        assert!((unmoved - want).abs() > 1e-2, "{unmoved} {want}");
    }

    /// The key and value latent's row is one head of 576 rows, its last 64 the roped key's.
    #[test]
    fn the_latent_moves_its_last_rows_alone() {
        let hp = released();
        let (unit, mv) = move_of(&hp, "attn_kv_a_mqa.weight").expect("the keys move");
        assert_eq!((unit, mv.shape()), (Unit::Row, (576, 64)));
        let rows: Vec<usize> = (0..576).collect();
        let got = mv.apply(&rows, 1);
        assert_eq!(got[..512], rows[..512]);
        assert_eq!(got[512..516], [512, 544, 513, 545]);
        assert_eq!(got[574..], [543, 575]);
    }

    /// The indexer keeps the checkpoint's pairs in a head's first half: moved behind the other, the
    /// kernels' rope of the last 64 scores what the publisher's rope of the first 64 does. Moved as the
    /// attention's rows are, or not at all, it does not.
    #[test]
    fn the_indexers_roped_channels_move_behind_the_others() {
        let hp = released();
        let (_, mv) = move_of(&hp, "indexer.attn_q_b.weight").expect("the index heads move");
        let (head, rope) = mv.shape();
        assert_eq!((head, rope), (128, 64));
        let (q, k) = (seeded(head, 5), seeded(head, 17));
        let first = |x: &[f64], pos: f64| {
            let mut x = x.to_vec();
            rope_pairs(&mut x[..rope], pos, 2e7);
            x
        };
        let last = |x: &[f64], pos: f64| {
            let mut x = x.to_vec();
            rope_pairs(&mut x[head - rope..], pos, 2e7);
            x
        };
        let want = dot(&first(&q, 900.0), &first(&k, 12.0));
        let score = |f: &dyn Fn(&[f64]) -> Vec<f64>| dot(&last(&f(&q), 900.0), &last(&f(&k), 12.0));
        assert!((score(&|x| mv.apply(x, 1)) - want).abs() < 1e-12);
        assert!((score(&<[f64]>::to_vec) - want).abs() > 1e-2);
        let as_attention = Move::HalvesToPairs { head, rope };
        assert!((score(&|x| as_attention.apply(x, 1)) - want).abs() > 1e-2);
    }

    /// Every tensor that holds index channels moves by the same rule, the projections by rows and the
    /// rest by values, and no other tensor of the two kinds of layer moves.
    #[test]
    fn the_table_names_every_tensor_that_moves() {
        let hp = released();
        let moved = |l: usize| {
            hp.layer_dims(l)
                .into_iter()
                .filter_map(|(stem, _)| move_of(&hp, stem).map(|(unit, _)| (stem, unit)))
                .collect::<Vec<_>>()
        };
        assert_eq!(moved(0), []);
        assert_eq!(
            moved(7),
            [
                ("attn_q_b.weight", Unit::Row),
                ("attn_kv_a_mqa.weight", Unit::Row),
                ("indexer.attn_q_b.weight", Unit::Row),
                ("indexer.attn_k.weight", Unit::Row),
                ("indexer.k_norm.weight", Unit::Value),
                ("indexer.k_norm.bias", Unit::Value),
                ("indexer_compressor_gate.weight", Unit::Row),
                ("indexer_compressor_ape.weight", Unit::Value),
            ]
        );
        for (stem, dims) in hp.layer_dims(7) {
            let Some((unit, mv)) = move_of(&hp, stem) else {
                continue;
            };
            let count = match unit {
                Unit::Row => dims[dims.len() - 1],
                Unit::Value => dims[0],
            };
            assert!((count as usize).is_multiple_of(mv.shape().0), "{stem}");
        }
    }

    /// Rows move whole, head by head, whatever a row's bytes are.
    #[test]
    fn a_unit_moves_whole() {
        let mv = Move::HeadToTail { head: 4, rope: 2 };
        assert_eq!(
            mv.apply(&[0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7], 2),
            [2, 2, 3, 3, 0, 0, 1, 1, 6, 6, 7, 7, 4, 4, 5, 5]
        );
        let mv = Move::HalvesToPairs { head: 6, rope: 4 };
        assert_eq!(mv.apply(&[0, 1, 2, 3, 4, 5], 1), [0, 1, 2, 4, 3, 5]);
        let units: Vec<u16> = (0..24).collect();
        for mv in [mv, Move::HeadToTail { head: 6, rope: 4 }] {
            assert_eq!(mv.apply(&mv.undo(&units, 2), 2), units, "{mv:?}");
            assert_ne!(mv.undo(&units, 2), units, "{mv:?}");
        }
    }

    #[test]
    #[should_panic(expected = "are not whole heads of 4 units of 2")]
    fn a_part_of_a_head_is_named() {
        let _ = Move::HeadToTail { head: 4, rope: 2 }.apply(&[0u8; 12], 2);
    }

    /// The sign trap is [`RATE`]'s: `+exp(A_log)` is taken negated, and a file of the kernels' own sign
    /// is refused by name (`kda`'s tests hold the decay to the publisher's).
    #[test]
    fn the_rate_is_the_files_positive_one() {
        assert_eq!(RATE.rates("blk.0.ssm_a", &[1.5]).expect("positive"), [-1.5]);
        let e = RATE.rates("blk.0.ssm_a", &[-1.5]).unwrap_err().to_string();
        assert!(e.contains("blk.0.ssm_a"), "{e}");
    }
}
