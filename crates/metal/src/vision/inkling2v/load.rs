//! The weights of the Inkling 2 tower on the device: every matrix narrowed to binary16 (the
//! block matrices and the projector's from bf16, the patch kernel from f32, through
//! `vision::narrow`, the loss accounted and held to its budget), a block's query, key and value
//! as one `[3·dim, dim]` matrix whose query and key rows (and biases) are each head's in the
//! device's RoPE order (`vision::arch::inkling2v::rope::permute_heads`), the patch kernel's
//! columns zero-padded to [`k_padded`], and the position table, the class row and every vector
//! as f32. The matrices are read in parallel, one thread a slice of them; the load refuses a file
//! whose uploads differ from [`weight_bytes_of`]'s figure.
//!
//! The weights come from an encoder file or from an Inkling 2 MLX folder ([`Source`]): the
//! folder's `model.vision_tower.*` tensors are the file's values (bf16 where the file holds f32
//! exactly, `vision::arch::inkling2v::names::mlx_name`), its patch kernel in another column order
//! (`tensors::patch_kernel_of_folder`); both narrow through the same rule, so both sources load
//! the same device bits.

use std::thread;

use bloomery_device::Buffer;
use gguf::Gguf;
use safetensors::{Dtype, Folder, Raw};
use vision::arch::inkling2v::{Hparams, POS_SIDE, names, rope, tensors};
use vision::narrow::{self, Loss};

use crate::buffer::MetalBuffer;
use crate::device::MetalDevice;
use crate::vision::load::{matrix_bits_of, upload, vector_of};

use super::{TowerError, WHAT};

/// The GEMM's K step (`DenseGemm`): the patch kernel's columns are padded to a whole count.
const K_STEP: usize = 32;

/// The threads the matrices are read on, at most.
const READ_THREADS: usize = 16;

/// The patch kernel's columns after its zero padding: `3·p²` to a whole count of the GEMM's K
/// step (1,200 to 1,216).
pub(crate) fn k_padded(hp: &Hparams) -> usize {
    (3 * hp.patch * hp.patch).next_multiple_of(K_STEP)
}

/// Bytes of weights the device holds for a file with these hyperparameters: binary16 matrices
/// (the patch kernel padded), the f32 position table, class row and vectors.
pub(crate) fn weight_bytes_of(hp: &Hparams) -> u64 {
    let n = |v: usize| v as u64;
    let (dim, ff, out, merged) = (n(hp.dim), n(hp.ff), n(hp.out_dim), n(hp.merged()));
    let block_mats = 3 * dim * dim + dim * dim + 2 * ff * dim;
    // ln1 and ln2 (gain, bias), the q/k/v bias, the output bias, ls1, ls2, the up and down biases.
    let block_vecs = 4 * dim + 3 * dim + dim + 2 * dim + ff + dim;
    2 * (n(hp.n_layer) * block_mats + dim * n(k_padded(hp)) + merged * merged + merged * out)
        + 4 * (n(hp.n_layer) * block_vecs + n(POS_SIDE * POS_SIDE) * dim + dim + 2 * dim)
}

/// Where the tower's weights are read: an `inkling2v` encoder file, or the MLX folder of an
/// Inkling 2 model, whose vision tower holds the same values.
#[derive(Clone, Copy)]
pub enum Source<'a> {
    File(&'a Gguf),
    Folder(&'a Folder),
}

impl Source<'_> {
    /// The folder's tensor of the file's name `name`, bf16, refused by both names otherwise.
    fn folder_bits(folder: &Folder, name: &str) -> Result<Vec<u16>, TowerError> {
        let mlx = names::mlx_name(name).ok_or_else(|| {
            TowerError::shape(WHAT, format!("tensor {name} has no name in an MLX folder"))
        })?;
        let raw: Raw<'_> = folder
            .raw(&mlx)
            .map_err(|e| TowerError::shape(WHAT, format!("tensor {mlx} ({name}): {e}")))?;
        if raw.dtype != Dtype::Bf16 {
            return Err(TowerError::shape(
                WHAT,
                format!(
                    "tensor {mlx} ({name}) is {}; the folder's tower is read as bf16",
                    raw.dtype.name()
                ),
            ));
        }
        Ok(raw
            .bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| u16::from_le_bytes(*c))
            .collect())
    }

    /// A matrix as binary16 bits with its loss, in the file's layout: the file's through
    /// `matrix_bits_of`, the folder's bf16 through the same narrowing (`vision::narrow`) after
    /// its patch kernel is put in the file's column order.
    fn matrix(&self, name: &str, hp: &Hparams) -> Result<(Vec<u16>, Loss), TowerError> {
        match self {
            Source::File(file) => matrix_bits_of(file, name, WHAT),
            Source::Folder(folder) => {
                let mut bits = Self::folder_bits(folder, name)?;
                if name == names::patch_embd_weight() {
                    bits = tensors::patch_kernel_of_folder(&bits, hp.dim, hp.patch)
                        .map_err(TowerError::Refused)?;
                }
                let (bits, loss) = narrow::bf16_matrix(name, &bits)?;
                narrow::within_budget(name, &loss)?;
                Ok((bits, loss))
            }
        }
    }

    /// An f32 vector: the file's as it stores it, the folder's bf16 widened (exact).
    fn vector(&self, name: &str) -> Result<Vec<f32>, TowerError> {
        match self {
            Source::File(file) => vector_of(file, name, WHAT),
            Source::Folder(folder) => Ok(Self::folder_bits(folder, name)?
                .into_iter()
                .map(|b| f32::from_bits(u32::from(b) << 16))
                .collect()),
        }
    }
}

/// The weights of two sources read on the host as [`Weights::load`] reads them (matrices narrowed
/// to binary16 in the file's layout, vectors as f32), every tensor of the table compared bit for
/// bit: the tensors and values compared, or the first that differs, named.
pub(crate) fn same_weights(
    a: Source<'_>,
    b: Source<'_>,
    hp: &Hparams,
) -> Result<(usize, u64), TowerError> {
    let differ = |name: &str, i: usize, x: u32, y: u32| {
        TowerError::shape(
            WHAT,
            format!("tensor {name}: value {i} is {x:#x} in one source and {y:#x} in the other"),
        )
    };
    let (mut count, mut values) = (0usize, 0u64);
    for e in tensors::expected(hp) {
        let name = e.name.as_str();
        let matrix = name == names::patch_embd_weight() || e.ty == gguf::GgmlType::BF16;
        let (x, y): (Vec<u32>, Vec<u32>) = if matrix {
            let widen = |v: Vec<u16>| v.into_iter().map(u32::from).collect();
            (widen(a.matrix(name, hp)?.0), widen(b.matrix(name, hp)?.0))
        } else {
            let bits = |v: Vec<f32>| v.into_iter().map(f32::to_bits).collect();
            (bits(a.vector(name)?), bits(b.vector(name)?))
        };
        if x.len() != y.len() {
            return Err(TowerError::shape(
                WHAT,
                format!(
                    "tensor {name}: {} values in one source, {} in the other",
                    x.len(),
                    y.len()
                ),
            ));
        }
        if let Some(i) = x.iter().zip(&y).position(|(p, q)| p != q) {
            return Err(differ(name, i, x[i], y[i]));
        }
        count += 1;
        values += x.len() as u64;
    }
    Ok((count, values))
}

/// One block's weights on the device.
pub(crate) struct BlockWeights {
    pub ln1: [MetalBuffer<f32>; 2],
    /// `[3·dim, dim]`: the query's rows and the key's, each head's in the device's RoPE order,
    /// then the value's as the file holds them.
    pub qkv_w: MetalBuffer<u16>,
    /// The three biases, ordered as the rows.
    pub qkv_b: MetalBuffer<f32>,
    pub o_w: MetalBuffer<u16>,
    pub o_b: MetalBuffer<f32>,
    pub ls1: MetalBuffer<f32>,
    pub ln2: [MetalBuffer<f32>; 2],
    pub up_w: MetalBuffer<u16>,
    pub up_b: MetalBuffer<f32>,
    pub down_w: MetalBuffer<u16>,
    pub down_b: MetalBuffer<f32>,
    pub ls2: MetalBuffer<f32>,
}

/// Every weight of the tower on the device.
pub(crate) struct Weights {
    /// `[dim, k_padded]`: row `o` the file's kernel row `o` (channel, pixel row, pixel column),
    /// then zeros.
    pub patch_w: MetalBuffer<u16>,
    /// The learned position table: `POS_SIDE²` f32 rows of `dim`.
    pub pos: MetalBuffer<f32>,
    /// The class row as the stream's row 0 takes it: `cls + cls_pos`, one f32 add a value.
    pub cls: Vec<f32>,
    /// The same row on the device, counted in the uploads.
    pub cls_dev: MetalBuffer<f32>,
    pub pre_ln: [MetalBuffer<f32>; 2],
    pub blocks: Vec<BlockWeights>,
    pub mm1_w: MetalBuffer<u16>,
    pub mm2_w: MetalBuffer<u16>,
}

/// A matrix of the device as the reader builds it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Mat {
    /// Block `n`'s query, key and value, joined, the query's and key's rows permuted.
    Qkv(usize),
    /// Block `n`'s attention output weight.
    Out(usize),
    /// Block `n`'s up projection.
    Up(usize),
    /// Block `n`'s down projection.
    Down(usize),
    /// The projector's first weight.
    Mm1,
    /// The projector's second weight.
    Mm2,
    /// The patch kernel, its columns padded.
    Patch,
}

/// A matrix's bits with the count the header gives it checked.
fn counted(
    src: Source<'_>,
    hp: &Hparams,
    name: &str,
    want: usize,
) -> Result<(Vec<u16>, Loss), TowerError> {
    let (bits, loss) = src.matrix(name, hp)?;
    if bits.len() != want {
        return Err(TowerError::shape(
            WHAT,
            format!(
                "tensor {name} holds {} values; the header's counts give it {want}",
                bits.len()
            ),
        ));
    }
    Ok((bits, loss))
}

/// One matrix read, laid out as the device holds it, and uploaded.
fn read_matrix(
    device: &MetalDevice,
    src: Source<'_>,
    hp: &Hparams,
    mat: Mat,
) -> Result<(MetalBuffer<u16>, Loss), TowerError> {
    let (dim, ff, merged, heads) = (hp.dim, hp.ff, hp.merged(), hp.n_head);
    let (bits, loss) = match mat {
        Mat::Qkv(b) => {
            let (q, mut loss) = counted(src, hp, &names::attn_q_weight(b), dim * dim)?;
            let (k, k_loss) = counted(src, hp, &names::attn_k_weight(b), dim * dim)?;
            let (v, v_loss) = counted(src, hp, &names::attn_v_weight(b), dim * dim)?;
            loss.add(&k_loss);
            loss.add(&v_loss);
            let mut joined = rope::permute_heads(&q, heads, dim);
            joined.extend(rope::permute_heads(&k, heads, dim));
            joined.extend(v);
            (joined, loss)
        }
        Mat::Out(b) => counted(src, hp, &names::attn_out_weight(b), dim * dim)?,
        Mat::Up(b) => counted(src, hp, &names::ffn_up_weight(b), ff * dim)?,
        Mat::Down(b) => counted(src, hp, &names::ffn_down_weight(b), dim * ff)?,
        Mat::Mm1 => counted(src, hp, &names::mm1_weight(), merged * merged)?,
        Mat::Mm2 => counted(src, hp, &names::mm2_weight(), hp.out_dim * merged)?,
        Mat::Patch => {
            let k = 3 * hp.patch * hp.patch;
            let (bits, loss) = counted(src, hp, &names::patch_embd_weight(), dim * k)?;
            // Zero columns at the end of every row: input columns the patches hold at zero.
            let kp = k_padded(hp);
            let mut padded = Vec::with_capacity(dim * kp);
            for row in bits.chunks_exact(k) {
                padded.extend_from_slice(row);
                padded.resize(padded.len() + kp - k, 0);
            }
            (padded, loss)
        }
    };
    Ok((upload(device, &bits)?, loss))
}

/// A matrix's place in the parallel read: empty until its thread has read it.
type Slot = Option<Result<(MetalBuffer<u16>, Loss), TowerError>>;

/// The matrices in parallel: each thread reads the slice of `mats` its slots cover. A refusal
/// is the first of the list's order, whatever thread found it.
fn read_matrices(
    device: &MetalDevice,
    src: Source<'_>,
    hp: &Hparams,
    mats: &[Mat],
) -> Result<Vec<(MetalBuffer<u16>, Loss)>, TowerError> {
    let threads = thread::available_parallelism()
        .map_or(1, usize::from)
        .min(READ_THREADS);
    let per = mats.len().div_ceil(threads).max(1);
    let mut slots: Vec<Slot> = mats.iter().map(|_| None).collect();
    thread::scope(|scope| {
        for (first, chunk) in slots.chunks_mut(per).enumerate() {
            let (device, hp) = (&*device, hp);
            scope.spawn(move || {
                for (i, slot) in chunk.iter_mut().enumerate() {
                    *slot = Some(read_matrix(device, src, hp, mats[first * per + i]));
                }
            });
        }
    });
    slots
        .into_iter()
        .map(|slot| slot.expect("every slot is filled: the threads cover the whole list"))
        .collect()
}

/// An f32 vector of the source of `want` values.
fn vector(src: Source<'_>, name: &str, want: usize) -> Result<Vec<f32>, TowerError> {
    let v = src.vector(name)?;
    if v.len() != want {
        return Err(TowerError::shape(
            WHAT,
            format!(
                "tensor {name} holds {} values; the header's counts give it {want}",
                v.len()
            ),
        ));
    }
    Ok(v)
}

/// An f32 vector of the file, uploaded.
fn vec_up(
    device: &MetalDevice,
    src: Source<'_>,
    name: &str,
    want: usize,
) -> Result<MetalBuffer<f32>, TowerError> {
    upload(device, &vector(src, name, want)?)
}

/// A norm's gain and bias, uploaded.
fn pair(
    device: &MetalDevice,
    src: Source<'_>,
    gain: &str,
    bias: &str,
    dim: usize,
) -> Result<[MetalBuffer<f32>; 2], TowerError> {
    Ok([
        vec_up(device, src, gain, dim)?,
        vec_up(device, src, bias, dim)?,
    ])
}

impl Weights {
    /// Read, narrow and upload every weight of the source.
    pub(crate) fn load(
        device: &MetalDevice,
        src: Source<'_>,
        hp: &Hparams,
    ) -> Result<(Weights, Loss), TowerError> {
        let (dim, ff, heads) = (hp.dim, hp.ff, hp.n_head);
        let mut mats = vec![Mat::Patch, Mat::Mm1, Mat::Mm2];
        for b in 0..hp.n_layer {
            mats.extend([Mat::Qkv(b), Mat::Out(b), Mat::Up(b), Mat::Down(b)]);
        }
        let read = read_matrices(device, src, hp, &mats)?;
        let mut loss = Loss::default();
        for (_, l) in &read {
            loss.add(l);
        }
        let mut it = read.into_iter().map(|(buffer, _)| buffer);
        // The patch kernel and the projector's two weights, then four a block: the list's order.
        let mut next = || {
            it.next()
                .expect("the list holds three matrices and four a block")
        };
        let (patch_w, mm1_w, mm2_w) = (next(), next(), next());
        let mut blocks = Vec::with_capacity(hp.n_layer);
        for b in 0..hp.n_layer {
            let (qkv_w, o_w, up_w, down_w) = (next(), next(), next(), next());
            let mut qkv_b =
                rope::permute_heads(&vector(src, &names::attn_q_bias(b), dim)?, heads, 1);
            qkv_b.extend(rope::permute_heads(
                &vector(src, &names::attn_k_bias(b), dim)?,
                heads,
                1,
            ));
            qkv_b.extend(vector(src, &names::attn_v_bias(b), dim)?);
            blocks.push(BlockWeights {
                ln1: pair(device, src, &names::ln1_weight(b), &names::ln1_bias(b), dim)?,
                qkv_w,
                qkv_b: upload(device, &qkv_b)?,
                o_w,
                o_b: vec_up(device, src, &names::attn_out_bias(b), dim)?,
                ls1: vec_up(device, src, &names::ls1_weight(b), dim)?,
                ln2: pair(device, src, &names::ln2_weight(b), &names::ln2_bias(b), dim)?,
                up_w,
                up_b: vec_up(device, src, &names::ffn_up_bias(b), ff)?,
                down_w,
                down_b: vec_up(device, src, &names::ffn_down_bias(b), dim)?,
                ls2: vec_up(device, src, &names::ls2_weight(b), dim)?,
            });
        }
        let cls: Vec<f32> = vector(src, &names::class_embd(), dim)?
            .iter()
            .zip(vector(src, &names::class_position_embd(), dim)?)
            .map(|(c, p)| c + p)
            .collect();
        let w = Weights {
            patch_w,
            pos: vec_up(
                device,
                src,
                &names::position_embd(),
                POS_SIDE * POS_SIDE * dim,
            )?,
            cls_dev: upload(device, &cls)?,
            cls,
            pre_ln: pair(
                device,
                src,
                &names::pre_ln_weight(),
                &names::pre_ln_bias(),
                dim,
            )?,
            blocks,
            mm1_w,
            mm2_w,
        };
        Ok((w, loss))
    }

    /// Bytes uploaded: two per binary16 value, four per f32.
    pub(crate) fn bytes(&self) -> u64 {
        let half = |b: &MetalBuffer<u16>| 2 * b.len().get() as u64;
        let float = |b: &MetalBuffer<f32>| 4 * b.len().get() as u64;
        let both = |p: &[MetalBuffer<f32>; 2]| float(&p[0]) + float(&p[1]);
        let blocks: u64 = self
            .blocks
            .iter()
            .map(|b| {
                half(&b.qkv_w)
                    + half(&b.o_w)
                    + half(&b.up_w)
                    + half(&b.down_w)
                    + both(&b.ln1)
                    + both(&b.ln2)
                    + float(&b.qkv_b)
                    + float(&b.o_b)
                    + float(&b.ls1)
                    + float(&b.up_b)
                    + float(&b.down_b)
                    + float(&b.ls2)
            })
            .sum();
        blocks
            + half(&self.patch_w)
            + half(&self.mm1_w)
            + half(&self.mm2_w)
            + float(&self.pos)
            + float(&self.cls_dev)
            + both(&self.pre_ln)
    }
}

#[cfg(test)]
mod tests {
    use vision::arch::inkling2v::Hparams;
    use vision::preprocess::ChannelStats;

    use super::{k_padded, weight_bytes_of};

    /// The Mini's file: 23 blocks, dim 1,024, ff 4,096, patch 20, out 2,304.
    fn hp() -> Hparams {
        Hparams {
            n_layer: 23,
            dim: 1024,
            n_head: 16,
            ff: 4096,
            patch: 20,
            merge: 2,
            out_dim: 2304,
            eps: 1e-5,
            stats: ChannelStats {
                mean: [0.5; 3],
                std: [0.5; 3],
            },
        }
    }

    /// The patch kernel's 1,200 columns pad to 1,216, 38 K steps of 32.
    #[test]
    fn the_patch_kernel_pads_to_whole_k_steps() {
        assert_eq!(k_padded(&hp()), 1216);
    }

    /// The figure of the Mini's file, from its counts: 316,866,560 binary16 words and 1,404,928
    /// f32 values, 639,352,832 B. Against the CUDA tower's `card::weights` (639,324,160 B: the patch kernel's
    /// 1,200 columns bf16, the class row's two vectors f32) it differs by the patch padding's
    /// 1,024·16 words and one f32 row fewer.
    #[test]
    fn the_weight_figure() {
        let words = 23 * (3 * 1024usize * 1024 + 1024 * 1024 + 2 * 4096 * 1024)
            + 1024 * 1216
            + 4096 * 4096
            + 4096 * 2304;
        let floats = 23 * (11 * 1024 + 4096) + 32 * 32 * 1024 + 1024 + 2 * 1024;
        assert_eq!(words, 316_866_560);
        assert_eq!(floats, 1_404_928);
        assert_eq!(weight_bytes_of(&hp()), 639_352_832);
        assert_eq!(weight_bytes_of(&hp()), 2 * words as u64 + 4 * floats as u64);
        let cuda = 639_324_160u64;
        assert_eq!(
            weight_bytes_of(&hp()) + 4 * 1024 - 2 * 1024 * 16,
            cuda,
            "the CUDA figure less the padding, plus the second class vector"
        );
    }
}
