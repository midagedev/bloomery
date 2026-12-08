//! The tensors an `inkling2v` file must hold: every name of [`super::names`] once, at the shape
//! the hyperparameters give it and the type this crate reads, and nothing else.
//!
//! The file is a bf16 export of llama.cpp's converter: the block matrices and the projector's two
//! layers are bf16; every vector (norm gains and biases, the residual scales, the linear biases),
//! the class row and its position, the patch kernel and the position table are f32 (values that
//! are exact in bf16, so the card may hold them narrower). A file of another export is refused by
//! the first tensor whose type differs.

use std::collections::{HashMap, HashSet};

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

/// Check an MLX folder's vision tensors (name, row-major shape, whether the tensor is bf16)
/// against [`expected`] under [`names::mlx_name`]: every tensor of the table present once, bf16
/// (the folder stores the file's f32 vectors, patch kernel and position table as the bf16 values
/// they are exact in), holding the table's count of values (the patch kernel's layout differs,
/// [`names::mlx_name`]), and none of the folder's [`names::MLX`] tensors outside the table. A
/// tensor outside that prefix is not the tower's and is passed over. Returns how many were named.
pub fn check_folder<'a>(
    hp: &Hparams,
    tensors: impl IntoIterator<Item = (&'a str, &'a [usize], bool)>,
) -> Result<usize, VisionError> {
    let err = |name: &str, detail: String| VisionError::Tensor {
        name: name.to_string(),
        detail,
    };
    let table = expected(hp);
    let mut want: HashMap<String, (&str, u64)> = HashMap::with_capacity(table.len());
    for e in &table {
        let mlx = names::mlx_name(&e.name)
            .ok_or_else(|| err(&e.name, "has no name in an MLX folder".into()))?;
        want.insert(mlx, (e.name.as_str(), e.dims.iter().product()));
    }
    let prefix = format!("{}.", names::MLX);
    let mut seen: HashSet<&str> = HashSet::with_capacity(table.len());
    for (name, shape, bf16) in tensors {
        if !name.starts_with(&prefix) {
            continue;
        }
        let Some((file_name, count)) = want.get(name) else {
            return Err(err(
                name,
                format!("is not an {} tensor of the folder", super::PROJECTOR_TYPE),
            ));
        };
        if !seen.insert(file_name) {
            return Err(err(name, "appears twice".into()));
        }
        if !bf16 {
            return Err(err(
                name,
                format!("({file_name}) is not bf16; the folder's tower is read as bf16"),
            ));
        }
        let got: u64 = shape.iter().map(|&n| n as u64).product();
        if got != *count {
            return Err(err(
                name,
                format!("({file_name}) has shape {shape:?}, {got} values; the table gives {count}"),
            ));
        }
    }
    if let Some(e) = table.iter().find(|e| !seen.contains(e.name.as_str())) {
        let mlx = names::mlx_name(&e.name).unwrap_or_default();
        return Err(err(
            &mlx,
            format!("({}) is missing from the folder", e.name),
        ));
    }
    Ok(seen.len())
}

/// The folder's patch kernel in the file's layout: the folder holds row `o` of the linear weight
/// `[dim, p·p·3]` in (pixel row, pixel column, channel) order, the file the convolution kernel
/// `[dim, 3, p, p]` in (channel, pixel row, pixel column) order; value `(y·p + x)·3 + c` of a
/// folder row is value `(c·p + y)·p + x` of the file's. A length that is not `dim` rows of
/// `3·p²` is refused by its count.
pub fn patch_kernel_of_folder<T: Copy>(
    folder: &[T],
    dim: usize,
    patch: usize,
) -> Result<Vec<T>, VisionError> {
    let k = 3 * patch * patch;
    if folder.len() != dim * k {
        return Err(VisionError::Tensor {
            name: names::mlx_name(&names::patch_embd_weight()).unwrap_or_default(),
            detail: format!(
                "holds {} values; {dim} rows of 3x{patch}x{patch} are {}",
                folder.len(),
                dim * k
            ),
        });
    }
    let mut out = Vec::with_capacity(folder.len());
    for row in folder.chunks_exact(k) {
        for c in 0..3 {
            for y in 0..patch {
                for x in 0..patch {
                    out.push(row[(y * patch + x) * 3 + c]);
                }
            }
        }
    }
    Ok(out)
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

    /// The folder of the Mini's tower: every tensor of the table under its MLX name, bf16, at the
    /// folder's row-major shape (the ggml dims reversed; the patch kernel `[dim, 3·p²]`).
    fn folder() -> Vec<(String, Vec<usize>, bool)> {
        expected(&hp())
            .iter()
            .map(|e| {
                let mut shape: Vec<usize> = e.dims.iter().rev().map(|&n| n as usize).collect();
                if e.name == names::patch_embd_weight() {
                    shape = vec![1024, 1200];
                }
                (names::mlx_name(&e.name).expect("named"), shape, true)
            })
            .collect()
    }

    fn check_of(f: &[(String, Vec<usize>, bool)]) -> Result<usize, String> {
        super::check_folder(
            &hp(),
            f.iter().map(|(n, s, b)| (n.as_str(), s.as_slice(), *b)),
        )
        .map_err(|e| e.to_string())
    }

    /// The Mini's folder checks (its text model's tensors passed over); a tensor missing, one
    /// twice, one of another type or count, and a vision tensor the table does not hold are each
    /// refused by the folder's name with the file's beside it.
    #[test]
    fn inkling2v_the_folder_checks_against_the_table() {
        let mut f = folder();
        f.push((
            "model.language_model.embed_tokens.weight".into(),
            vec![8, 4],
            false,
        ));
        assert_eq!(check_of(&f), Ok(422));
        let missing: Vec<_> = folder()
            .into_iter()
            .filter(|t| !t.0.ends_with("layers.5.lambda_1"))
            .collect();
        let e = check_of(&missing).unwrap_err();
        assert!(
            e.contains("model.vision_tower.layers.5.lambda_1")
                && e.contains("(v.blk.5.ls1.weight) is missing"),
            "{e}"
        );
        let mut twice = folder();
        twice.push(twice[3].clone());
        assert!(check_of(&twice).unwrap_err().contains("appears twice"));
        let mut f32s = folder();
        f32s[0].2 = false;
        assert!(check_of(&f32s).unwrap_err().contains("is not bf16"));
        let mut short = folder();
        short[1].1 = vec![1000];
        let e = check_of(&short).unwrap_err();
        assert!(e.contains("1000 values; the table gives 1024"), "{e}");
        let mut extra = folder();
        extra.push((
            "model.vision_tower.post_layernorm.weight".into(),
            vec![1024],
            true,
        ));
        let e = check_of(&extra).unwrap_err();
        assert!(
            e.contains("post_layernorm") && e.contains("is not an inkling2v tensor"),
            "{e}"
        );
    }

    /// A folder row in (row, column, channel) order comes out in (channel, row, column) order:
    /// on a 2x2 patch of two rows, value `(c, y, x)` of the file's row `o` is the folder's
    /// `(y, x, c)`; a short kernel is refused by its count.
    #[test]
    fn inkling2v_the_folders_patch_kernel_is_the_files() {
        let (dim, p) = (2usize, 2usize);
        // The folder's value at (o, y, x, c) names its place in the file's layout: o, c, y, x.
        let folder: Vec<u32> = (0..dim)
            .flat_map(|o| {
                (0..p).flat_map(move |y| {
                    (0..p).flat_map(move |x| {
                        (0..3).map(move |c| (o * 1000 + c * 100 + y * 10 + x) as u32)
                    })
                })
            })
            .collect();
        let file = super::patch_kernel_of_folder(&folder, dim, p).expect("whole");
        let want: Vec<u32> = (0..dim)
            .flat_map(|o| {
                (0..3).flat_map(move |c| {
                    (0..p).flat_map(move |y| {
                        (0..p).map(move |x| (o * 1000 + c * 100 + y * 10 + x) as u32)
                    })
                })
            })
            .collect();
        assert_eq!(file, want);
        let e = super::patch_kernel_of_folder(&folder[1..], dim, p)
            .unwrap_err()
            .to_string();
        assert!(e.contains("holds 23 values; 2 rows of 3x2x2 are 24"), "{e}");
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
