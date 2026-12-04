//! The tensors an `inkling2v` file must hold: every name of [`super::names`] once, at the shape
//! the hyperparameters give it and the type this crate reads, and nothing else.
//!
//! The file is a bf16 export of llama.cpp's converter: the block matrices and the projector's two
//! layers are bf16; every vector (norm gains and biases, the residual scales, the linear biases),
//! the class row and its position, the patch kernel and the position table are f32 (values that
//! are exact in bf16, so the card may hold them narrower). A file of another export is refused by
//! the first tensor whose type differs.

use gguf::GgmlType;

use super::{Hparams, POS_SIDE, names};
use crate::VisionError;
use crate::arch::table;

/// One tensor the file must hold, dims in ggml `ne[]` order (the contiguous axis first). The
/// file's tensors all load the same way, so a row carries no note on where it lives.
pub type Expected = table::Expected<()>;

/// Every tensor of a file with these hyperparameters, in the table's order.
#[must_use]
pub fn expected(hp: &Hparams) -> Vec<Expected> {
    let d = |n: usize| n as u64;
    let (dim, ff, p, out) = (d(hp.dim), d(hp.ff), d(hp.patch), d(hp.out_dim));
    let merged = d(hp.merged());
    let mat = |name: String, dims: &[u64]| Expected::row(name, dims, GgmlType::BF16, ());
    let vec = |name: String, n: u64| Expected::row(name, &[n], GgmlType::F32, ());
    let f32s = |name: String, dims: &[u64]| Expected::row(name, dims, GgmlType::F32, ());
    let mut all = vec![
        vec(names::class_embd(), dim),
        vec(names::class_position_embd(), dim),
        f32s(names::patch_embd_weight(), &[p, p, 3, dim]),
        f32s(names::position_embd(), &[dim, d(POS_SIDE * POS_SIDE)]),
        vec(names::pre_ln_weight(), dim),
        vec(names::pre_ln_bias(), dim),
    ];
    for b in 0..hp.n_layer {
        all.extend([
            vec(names::ln1_weight(b), dim),
            vec(names::ln1_bias(b), dim),
            vec(names::ls1_weight(b), dim),
            mat(names::attn_q_weight(b), &[dim, dim]),
            vec(names::attn_q_bias(b), dim),
            mat(names::attn_k_weight(b), &[dim, dim]),
            vec(names::attn_k_bias(b), dim),
            mat(names::attn_v_weight(b), &[dim, dim]),
            vec(names::attn_v_bias(b), dim),
            mat(names::attn_out_weight(b), &[dim, dim]),
            vec(names::attn_out_bias(b), dim),
            vec(names::ln2_weight(b), dim),
            vec(names::ln2_bias(b), dim),
            vec(names::ls2_weight(b), dim),
            mat(names::ffn_up_weight(b), &[dim, ff]),
            vec(names::ffn_up_bias(b), ff),
            mat(names::ffn_down_weight(b), &[ff, dim]),
            vec(names::ffn_down_bias(b), dim),
        ]);
    }
    all.extend([
        mat(names::mm1_weight(), &[merged, merged]),
        mat(names::mm2_weight(), &[merged, out]),
    ]);
    all
}

/// Check a file's tensors (name, ggml dims, type) against [`expected`]: every one known, none
/// twice, each at its shape and type, and none of the table missing. Returns how many were named.
pub fn check<'a>(
    hp: &Hparams,
    tensors: impl IntoIterator<Item = (&'a str, &'a [u64], GgmlType)>,
) -> Result<usize, VisionError> {
    table::check(super::PROJECTOR_TYPE, &expected(hp), tensors)
}

#[cfg(test)]
pub(crate) mod tests {
    use std::collections::HashSet;

    use gguf::GgmlType;

    use super::{check, expected};
    use crate::arch::inkling2v::{Hparams, PROJECTOR_TYPE, names};
    use crate::arch::table::testing::{changes_are_refused_by_name, list, text, triples};
    use crate::preprocess::ChannelStats;

    /// The Mini's file.
    pub(crate) fn hp() -> Hparams {
        Hparams {
            n_layer: 23,
            dim: 1024,
            n_head: 16,
            ff: 4096,
            patch: 20,
            merge: 2,
            out_dim: 2304,
            eps: 1e-5,
            stats: ChannelStats::HALF,
        }
    }

    /// 6 tensors ahead of the blocks, 18 a block and 2 of the projector: the 422 tensors of the
    /// file, whose table of contents sums to the bytes of the data the file holds (the last
    /// tensor, `mm.2.weight`, ends at 641,781,760 in the header dump `mmproj_dump.txt`).
    #[test]
    fn inkling2v_the_table_is_the_minis_file() {
        let all = expected(&hp());
        assert_eq!(all.len(), 6 + 23 * 18 + 2);
        assert_eq!(all.len(), 422);
        let names: HashSet<&str> = all.iter().map(|e| e.name.as_str()).collect();
        assert_eq!(names.len(), 422, "a name twice");
        let bytes: u64 = all.iter().map(|e| e.bytes()).sum();
        assert_eq!(bytes, 641_781_760);
    }

    #[test]
    fn inkling2v_the_file_checks_against_the_table() {
        let all = expected(&hp());
        let l = list(&all);
        assert_eq!(check(&hp(), triples(&l)).expect("table checks"), 422);
    }

    /// Every kind of change is refused by the tensor's name.
    #[test]
    fn inkling2v_changes_are_refused_by_name_of_the_tensor() {
        let all = expected(&hp());
        changes_are_refused_by_name(PROJECTOR_TYPE, &all, 422, &names::mm2_weight(), |l| {
            text(check(&hp(), triples(l)))
        });
    }

    /// The file's block matrices are bf16: an f16 export is refused by the first matrix's name
    /// and type.
    #[test]
    fn inkling2v_an_f16_export_is_refused_by_name() {
        let all = expected(&hp());
        let mut l = list(&all);
        let q = names::attn_q_weight(0);
        let at = l.iter().position(|r| r.0 == q).expect("row");
        l[at].2 = GgmlType::F16;
        assert_eq!(
            text(check(&hp(), triples(&l))).unwrap_err(),
            format!("tensor {q}: is f16; this crate reads it as bf16")
        );
    }

    /// The residual scales and the class row are in the table and the projector has no biases: a
    /// file with a bias on `mm.2` or without `ls1` is refused by that tensor's name.
    #[test]
    fn inkling2v_the_scales_are_in_and_the_projector_has_no_bias() {
        let all = expected(&hp());
        let mut l = list(&all);
        l.push(("mm.2.bias".into(), vec![2304], GgmlType::F32));
        assert_eq!(
            text(check(&hp(), triples(&l))).unwrap_err(),
            "tensor mm.2.bias: is not a inkling2v tensor name"
        );
        let mut l = list(&all);
        let at = l
            .iter()
            .position(|r| r.0 == names::ls1_weight(5))
            .expect("row");
        l.remove(at);
        assert_eq!(
            text(check(&hp(), triples(&l))).unwrap_err(),
            "tensor v.blk.5.ls1.weight: is missing from the file"
        );
    }

    /// Every name maps to a distinct MLX name: the 422 of the file are the 422 of the folder's
    /// vision tower.
    #[test]
    fn inkling2v_every_name_has_its_mlx_name() {
        let all = expected(&hp());
        let mlx: HashSet<String> = all
            .iter()
            .map(|e| names::mlx_name(&e.name).unwrap_or_else(|| panic!("{} has none", e.name)))
            .collect();
        assert_eq!(mlx.len(), 422);
        assert!(mlx.iter().all(|n| n.starts_with("model.vision_tower.")));
    }
}
