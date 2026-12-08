//! The weights of the Qwen3-VL tower on the device: every matrix of the encoder file narrowed to
//! binary16 (an f16 tensor as it is, its finiteness checked; a bf16 one, and the f32 patch
//! kernels of a bf16 export, through `vision::narrow`, the loss accounted and held to its
//! budget), `ffn_up`'s rows and its bias padded with zeros to a whole tile count and each
//! `ffn_down` row padded the same way (a padded column is `gelu(0) = 0` and adds nothing to the
//! down projection), the two temporal patch kernels as the halves of one `[dim, 2·3·p²]` matrix
//! (row `o` the first kernel's row `o`, then the second's: a patch repeated over both frames
//! makes the GEMM the sum of the two convolutions), and the position table and every vector as
//! f32. The matrices are read in parallel, one thread a slice of them; the load refuses a file
//! whose uploads differ from [`weight_bytes_of`]'s figure.

use std::thread;

use bloomery_device::{Buffer, Device};
use gguf::{GgmlType, Gguf};
use vision::arch::qwen3vl::tables::POS_SIDE;
use vision::arch::qwen3vl::{Hparams, TEMPORAL_FRAMES, names};
use vision::narrow::{self, Loss};

use crate::buffer::MetalBuffer;
use crate::device::MetalDevice;

use super::{TowerError, WHAT};

/// The weight-row tile of the dense GEMM (`kernels`' `GEMM_ROWS`): the up projection's rows are
/// padded to a whole count of it, so no launch of the tower runs an edge tile.
const TILE_ROWS: usize = 64;

/// The threads the matrices are read on, at most.
const READ_THREADS: usize = 16;

/// The columns `ffn_up` has after its zero padding.
pub(crate) fn ff_padded(hp: &Hparams) -> usize {
    hp.ff.next_multiple_of(TILE_ROWS)
}

/// Bytes of weights the device holds for a file with these hyperparameters: binary16 matrices
/// (the ffn padded), the f32 position table and the f32 vectors.
pub(crate) fn weight_bytes_of(hp: &Hparams) -> u64 {
    let n = |v: usize| v as u64;
    let (dim, ff, out) = (n(hp.dim), n(ff_padded(hp)), n(hp.out_dim));
    let merged = dim * n(hp.merge * hp.merge);
    let k_patch = n(TEMPORAL_FRAMES * 3 * hp.patch * hp.patch);
    let block_mats = 3 * dim * dim + dim * dim + 2 * ff * dim;
    let block_vecs = 4 * dim + 3 * dim + dim + ff + dim;
    2 * (n(hp.n_layer) * block_mats + dim * k_patch + merged * merged + merged * out)
        + 4 * (n(hp.n_layer) * block_vecs
            + dim
            + n(POS_SIDE * POS_SIDE) * dim
            + 2 * dim
            + merged
            + out)
}

/// One block's weights on the device.
pub(crate) struct BlockWeights {
    pub ln1: [MetalBuffer<f32>; 2],
    pub qkv_w: MetalBuffer<u16>,
    pub qkv_b: MetalBuffer<f32>,
    pub o_w: MetalBuffer<u16>,
    pub o_b: MetalBuffer<f32>,
    pub ln2: [MetalBuffer<f32>; 2],
    /// `ffn_up`'s rows, zero-padded to [`ff_padded`].
    pub up_w: MetalBuffer<u16>,
    /// `ffn_up`'s bias, zero-padded the same way.
    pub up_b: MetalBuffer<f32>,
    /// `ffn_down`'s rows, each zero-padded to [`ff_padded`] columns.
    pub down_w: MetalBuffer<u16>,
    pub down_b: MetalBuffer<f32>,
}

/// Every weight of the tower on the device.
pub(crate) struct Weights {
    /// `[dim, 2·3·p²]`: row `o` is the first temporal kernel's row `o`, then the second's.
    pub patch_w: MetalBuffer<u16>,
    pub patch_b: MetalBuffer<f32>,
    /// The learned position table: `POS_SIDE²` f32 rows of `dim`.
    pub pos: MetalBuffer<f32>,
    pub blocks: Vec<BlockWeights>,
    pub post_ln: [MetalBuffer<f32>; 2],
    pub mm0_w: MetalBuffer<u16>,
    pub mm0_b: MetalBuffer<f32>,
    pub mm2_w: MetalBuffer<u16>,
    pub mm2_b: MetalBuffer<f32>,
}

/// A matrix of the file as the tower reads it: its placement, and what the reader does to it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Mat {
    /// Block `n`'s fused query/key/value weight.
    Qkv(usize),
    /// Block `n`'s attention output weight.
    Out(usize),
    /// Block `n`'s up projection, its rows padded.
    Up(usize),
    /// Block `n`'s down projection, its rows' columns padded.
    Down(usize),
    /// The merger's first weight.
    Mm0,
    /// The merger's second weight.
    Mm2,
}

impl Mat {
    fn name(self) -> String {
        match self {
            Self::Qkv(b) => names::attn_qkv_weight(b),
            Self::Out(b) => names::attn_out_weight(b),
            Self::Up(b) => names::ffn_up_weight(b),
            Self::Down(b) => names::ffn_down_weight(b),
            Self::Mm0 => names::mm0_weight(),
            Self::Mm2 => names::mm2_weight(),
        }
    }
}

/// The bytes of a tensor of the file; `what` is the tower a refusal names.
fn tensor_bytes<'a>(
    file: &'a Gguf,
    name: &str,
    what: &'static str,
) -> Result<(&'a [u8], GgmlType), TowerError> {
    let t = file
        .find(name)
        .ok_or_else(|| TowerError::shape(what, format!("tensor {name} is not in the file")))?;
    let data = file.data(t).map_err(TowerError::Open)?;
    Ok((data, t.ty))
}

/// A matrix of the file as binary16 bits with its loss: a bf16 tensor and an f32 one narrowed
/// (`vision::narrow`, the first value past the range refused by name and index, the loss held to
/// the budget), an f16 tensor as it is (its first non-finite value refused the same way).
pub(crate) fn matrix_bits(file: &Gguf, name: &str) -> Result<(Vec<u16>, Loss), TowerError> {
    matrix_bits_of(file, name, WHAT)
}

/// [`matrix_bits`] for the tower `what` names.
pub(crate) fn matrix_bits_of(
    file: &Gguf,
    name: &str,
    what: &'static str,
) -> Result<(Vec<u16>, Loss), TowerError> {
    let (data, ty) = tensor_bytes(file, name, what)?;
    let (bits, loss) = match ty {
        GgmlType::BF16 => {
            let bits: Vec<u16> = data
                .as_chunks::<2>()
                .0
                .iter()
                .map(|c| u16::from_le_bytes(*c))
                .collect();
            narrow::bf16_matrix(name, &bits)?
        }
        GgmlType::F16 => {
            let bits: Vec<u16> = data
                .as_chunks::<2>()
                .0
                .iter()
                .map(|c| u16::from_le_bytes(*c))
                .collect();
            let loss = narrow::check_f16(name, &bits)?;
            (bits, loss)
        }
        GgmlType::F32 => {
            let values: Vec<f32> = data
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| f32::from_le_bytes(*c))
                .collect();
            narrow::f32_matrix(name, &values)?
        }
        other => {
            return Err(TowerError::shape(
                what,
                format!("tensor {name} is {other}; a tower's matrix is bf16, f16 or f32"),
            ));
        }
    };
    narrow::within_budget(name, &loss)?;
    Ok((bits, loss))
}

/// An f32 vector of the file (a bias, a norm's gain or bias, the position table).
fn vector(file: &Gguf, name: &str) -> Result<Vec<f32>, TowerError> {
    vector_of(file, name, WHAT)
}

/// [`vector`] for the tower `what` names.
pub(crate) fn vector_of(
    file: &Gguf,
    name: &str,
    what: &'static str,
) -> Result<Vec<f32>, TowerError> {
    let (data, ty) = tensor_bytes(file, name, what)?;
    if ty != GgmlType::F32 {
        return Err(TowerError::shape(
            what,
            format!(
                "tensor {name} is {ty}; a bias, a norm's gain or bias and the position table are f32"
            ),
        ));
    }
    Ok(data
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect())
}

/// A host buffer on the device.
pub(crate) fn upload<T: bloomery_device::Elem>(
    device: &MetalDevice,
    host: &[T],
) -> Result<MetalBuffer<T>, TowerError> {
    Ok(device.upload(device.stream(), host)?)
}

/// One matrix read, padded where its shape says, and uploaded.
fn read_matrix(
    device: &MetalDevice,
    file: &Gguf,
    hp: &Hparams,
    mat: Mat,
) -> Result<(MetalBuffer<u16>, Loss), TowerError> {
    let name = mat.name();
    let (bits, loss) = matrix_bits(file, &name)?;
    let count = |want: usize| {
        if bits.len() == want {
            Ok(())
        } else {
            Err(TowerError::shape(
                WHAT,
                format!(
                    "tensor {name} holds {} values; the header's counts give it {want}",
                    bits.len()
                ),
            ))
        }
    };
    let bits = match mat {
        // Extra rows at the end of a row-major `[rows, dim]` matrix: extra output columns.
        Mat::Up(_) => {
            count(hp.ff * hp.dim)?;
            let mut padded = bits;
            padded.resize(ff_padded(hp) * hp.dim, 0);
            padded
        }
        // A zero column inside every row of a `[dim, ff]` matrix: an input column the padded
        // up projection leaves at zero.
        Mat::Down(_) => {
            count(hp.dim * hp.ff)?;
            let (ff, padded_ff) = (hp.ff, ff_padded(hp));
            let mut padded = Vec::with_capacity(hp.dim * padded_ff);
            for row in bits.chunks_exact(ff) {
                padded.extend_from_slice(row);
                padded.resize(padded.len() + padded_ff - ff, 0);
            }
            padded
        }
        _ => bits,
    };
    Ok((upload(device, &bits)?, loss))
}

/// A matrix's place in the parallel read: empty until its thread has read it.
type Slot = Option<Result<(MetalBuffer<u16>, Loss), TowerError>>;

/// The matrices in parallel: each thread reads the slice of `mats` its slots cover. A refusal
/// is the first of the list's order, whatever thread found it.
fn read_matrices(
    device: &MetalDevice,
    file: &Gguf,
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
            let (device, file, hp) = (&*device, file, hp);
            scope.spawn(move || {
                for (i, slot) in chunk.iter_mut().enumerate() {
                    let at = first * per + i;
                    *slot = Some(read_matrix(device, file, hp, mats[at]));
                }
            });
        }
    });
    slots
        .into_iter()
        .map(|slot| slot.expect("every slot is filled: the threads cover the whole list"))
        .collect()
}

impl Weights {
    /// Read, narrow and upload every weight of the file.
    pub(crate) fn load(
        device: &MetalDevice,
        file: &Gguf,
        hp: &Hparams,
    ) -> Result<(Weights, Loss), TowerError> {
        let mut mats = vec![Mat::Mm0, Mat::Mm2];
        for b in 0..hp.n_layer {
            mats.extend([Mat::Qkv(b), Mat::Out(b), Mat::Up(b), Mat::Down(b)]);
        }
        let read = read_matrices(device, file, hp, &mats)?;
        let mut loss = Loss::default();
        for (_, l) in &read {
            loss.add(l);
        }
        // The two temporal kernels as one matrix, joined on the host: row `o` of the join is
        // the first kernel's row `o`, then the second's.
        let k_half = 3 * hp.patch * hp.patch;
        let (first, first_loss) = matrix_bits(file, &names::patch_embd_weight())?;
        let (second, second_loss) = matrix_bits(file, &names::patch_embd_weight_second_frame())?;
        loss.add(&first_loss);
        loss.add(&second_loss);
        let want = hp.dim * k_half;
        if first.len() != want || second.len() != want {
            return Err(TowerError::shape(
                WHAT,
                format!(
                    "the patch kernels hold {} and {} values; the header's counts give each {want}",
                    first.len(),
                    second.len()
                ),
            ));
        }
        let patch_w: Vec<u16> = first
            .chunks_exact(k_half)
            .zip(second.chunks_exact(k_half))
            .flat_map(|(a, b)| a.iter().chain(b).copied())
            .collect();
        let mut it = read.into_iter().map(|(buffer, _)| buffer);
        // The merger's two weights, then four a block: the list's order.
        let mut next = || {
            it.next()
                .expect("the list holds the merger's two matrices and four a block")
        };
        let (mm0_w, mm2_w) = (next(), next());
        let mut blocks = Vec::with_capacity(hp.n_layer);
        for b in 0..hp.n_layer {
            let (qkv_w, o_w, up_w, down_w) = (next(), next(), next(), next());
            let mut up_b = vector(file, &names::ffn_up_bias(b))?;
            up_b.resize(ff_padded(hp), 0.0);
            blocks.push(BlockWeights {
                ln1: pair(file, &names::ln1_weight(b), &names::ln1_bias(b), device)?,
                qkv_w,
                qkv_b: upload(device, &vector(file, &names::attn_qkv_bias(b))?)?,
                o_w,
                o_b: upload(device, &vector(file, &names::attn_out_bias(b))?)?,
                ln2: pair(file, &names::ln2_weight(b), &names::ln2_bias(b), device)?,
                up_w,
                up_b: upload(device, &up_b)?,
                down_w,
                down_b: upload(device, &vector(file, &names::ffn_down_bias(b))?)?,
            });
        }
        let w = Weights {
            patch_w: upload(device, &patch_w)?,
            patch_b: upload(device, &vector(file, &names::patch_embd_bias())?)?,
            pos: upload(device, &vector(file, &names::position_embd())?)?,
            blocks,
            post_ln: pair(
                file,
                &names::post_ln_weight(),
                &names::post_ln_bias(),
                device,
            )?,
            mm0_w,
            mm0_b: upload(device, &vector(file, &names::mm0_bias())?)?,
            mm2_w,
            mm2_b: upload(device, &vector(file, &names::mm2_bias())?)?,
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
                    + float(&b.up_b)
                    + float(&b.down_b)
            })
            .sum();
        blocks
            + half(&self.patch_w)
            + half(&self.mm0_w)
            + half(&self.mm2_w)
            + float(&self.patch_b)
            + float(&self.pos)
            + both(&self.post_ln)
            + float(&self.mm0_b)
            + float(&self.mm2_b)
    }
}

/// A norm's gain and bias, uploaded.
fn pair(
    file: &Gguf,
    gain: &str,
    bias: &str,
    device: &MetalDevice,
) -> Result<[MetalBuffer<f32>; 2], TowerError> {
    Ok([
        upload(device, &vector(file, gain)?)?,
        upload(device, &vector(file, bias)?)?,
    ])
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use gguf::write::{Layout, TensorDecl, Writer};
    use gguf::{GENERAL_ARCHITECTURE, GgmlType, Gguf, Value};
    use vision::arch::qwen3vl::Hparams;

    use super::{ff_padded, matrix_bits, weight_bytes_of};

    /// A file written for a test, removed with the value.
    struct TempFile(PathBuf);

    impl Drop for TempFile {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.0);
        }
    }

    /// A GGUF of one tensor `w` of type `ty` holding `bytes`, and the file open on it. The
    /// handle comes first so the mapping drops before the file is removed.
    fn one_tensor(tag: &str, ty: GgmlType, values: u64, bytes: &[u8]) -> (Gguf, TempFile) {
        let path = std::env::temp_dir().join(format!(
            "bloomery-metal-load-{}-{tag}.gguf",
            std::process::id()
        ));
        let temp = TempFile(path.clone());
        let decl = TensorDecl {
            name: "w".to_string(),
            dims: vec![values],
            type_id: ty.file_id(),
            nbytes: bytes.len() as u64,
        };
        let kvs = [(
            GENERAL_ARCHITECTURE.to_string(),
            Value::String("test".to_string()),
        )];
        let layout = Layout::new(&kvs, vec![decl]).unwrap();
        let file = std::fs::File::create(&path).unwrap();
        let mut w = Writer::new(std::io::BufWriter::new(file), layout).unwrap();
        w.tensor("w", bytes).unwrap();
        w.finish().unwrap();
        (Gguf::open(&path).unwrap(), temp)
    }

    fn le(bits: &[u16]) -> Vec<u8> {
        bits.iter().flat_map(|b| b.to_le_bytes()).collect()
    }

    /// An f16 encoder file's matrices (`mmproj-F16.gguf`, which `tensors::check` accepts) load as
    /// they are: bits unchanged, every value counted, no loss, the budget passed — an f16 matrix
    /// of ordinary values, a subnormal one and one of zeros alike.
    #[test]
    fn an_f16_matrix_loads_as_it_is() {
        // 1.0, -2.5, 6.0e-5 (a normal), 2^-24 (the smallest subnormal), 65504 (the largest), 0, -0.
        let ordinary = [0x3c00u16, 0xc100, 0x03ff, 0x0001, 0x7bff, 0x0000, 0x8000];
        let (file, _temp) = one_tensor("f16", GgmlType::F16, 7, &le(&ordinary));
        let (bits, loss) = matrix_bits(&file, "w").unwrap();
        assert_eq!(bits, ordinary);
        assert_eq!((loss.values, loss.inexact), (7, 0));
        assert_eq!((loss.ratio(), loss.ratio_if_flushed()), (0.0, 0.0));
        let (file, _temp) = one_tensor("f16-zeros", GgmlType::F16, 4, &le(&[0; 4]));
        let (bits, loss) = matrix_bits(&file, "w").unwrap();
        assert_eq!(bits, [0; 4]);
        assert_eq!((loss.values, loss.ratio()), (4, 0.0));
    }

    /// An f16 matrix with an infinity or a NaN is refused by tensor name and index, as a bf16 or
    /// f32 one is: a non-finite value is not a weight.
    #[test]
    fn an_f16_matrix_with_a_non_finite_value_is_refused_by_name() {
        for (what, word, shown) in [
            ("inf", 0x7c00u16, "inf"),
            ("-inf", 0xfc00, "-inf"),
            ("nan", 0x7e00, "NaN"),
        ] {
            let (file, _temp) =
                one_tensor(what, GgmlType::F16, 4, &le(&[0x3c00, 0x3c00, 0x3c00, word]));
            let err = matrix_bits(&file, "w").unwrap_err().to_string();
            assert!(
                err.starts_with(&format!("w: value 3 is {shown};")),
                "{what}: {err}"
            );
        }
    }

    /// The bf16 and f32 arms take a matrix of zeros too.
    #[test]
    fn a_matrix_of_zeros_loads_in_every_type() {
        let (file, _temp) = one_tensor("bf16-zeros", GgmlType::BF16, 4, &le(&[0; 4]));
        assert_eq!(matrix_bits(&file, "w").unwrap().0, [0; 4]);
        let (file, _temp) = one_tensor("f32-zeros", GgmlType::F32, 4, &[0; 16]);
        assert_eq!(matrix_bits(&file, "w").unwrap().0, [0; 4]);
    }

    /// The Qwen3.6 file: 27 blocks, dim 1152, ff 4304, out 2048.
    fn hp(out_dim: usize) -> Hparams {
        Hparams {
            n_layer: 27,
            dim: 1152,
            n_head: 16,
            ff: 4304,
            patch: 16,
            merge: 2,
            out_dim,
            eps: 1e-6,
        }
    }

    /// The ffn pads to the tile: 4304 rows is 67 tiles and a quarter, 4352 is 68.
    #[test]
    fn the_ffn_pads_to_whole_tiles() {
        assert_eq!(ff_padded(&hp(2048)), 4352);
        let whole = Hparams {
            ff: 4288,
            ..hp(2048)
        };
        assert_eq!(ff_padded(&whole), 4288, "67 whole tiles pad nothing");
    }

    /// The figure of the Qwen3.6 file, from its counts: 446,496,768 binary16 words and 3,061,760
    /// f32 values; Clef's file (out 4096) differs by its merger's second weight and bias only.
    #[test]
    fn the_weight_figure() {
        let blocks =
            27 * (3 * 1152usize * 1152 + 1152 * 1152 + 2 * 4352 * 1152) + 1152 * 1536 + 4608 * 4608;
        let words = blocks + 4608 * 2048;
        let vectors = 27 * (4 * 1152 + 3 * 1152 + 1152 + 4352 + 1152)
            + 1152
            + 48 * 48 * 1152
            + 2 * 1152
            + 4608;
        assert_eq!(words, 446_496_768);
        assert_eq!(vectors + 2048, 3_061_760);
        assert_eq!(
            weight_bytes_of(&hp(2048)),
            2 * words as u64 + 4 * (vectors + 2048) as u64
        );
        assert_eq!(weight_bytes_of(&hp(2048)), 905_240_576);
        // The merger's second layer: 4608 × out words and out f32.
        let clef = weight_bytes_of(&hp(4096)) - weight_bytes_of(&hp(2048));
        assert_eq!(clef, 2 * 4608 * 2048 + 4 * 2048);
    }
}
