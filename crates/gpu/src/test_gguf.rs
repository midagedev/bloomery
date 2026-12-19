//! Synthetic GGUF files and NVFP4 rows for this crate's hardware tests: the file a test writes
//! to a temp directory, the random rows it holds and the host decode they are held to.

use gguf::quant::{GgmlType, dequant_row};
use gguf::write::{Layout, TensorDecl, Writer};
use std::path::PathBuf;

/// File bytes of one NVFP4 block: four UE4M3 scale bytes and 32 code bytes, 64 values.
pub(crate) const NV_BLOCK_BYTES: usize = 36;
/// Values of one NVFP4 block.
pub(crate) const NV_BLOCK_VALUES: usize = 64;

/// A xorshift64 stream: the same bytes on every run.
pub(crate) struct Rng(pub u64);

impl Rng {
    pub(crate) fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    /// A draw below `n` (`n > 0`).
    pub(crate) fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }

    /// A draw in `[lo, hi)`.
    pub(crate) fn uni(&mut self, lo: f32, hi: f32) -> f32 {
        lo + (hi - lo) * ((self.next() >> 40) as f32 / (1u64 << 24) as f32)
    }
}

/// `rows` NVFP4 rows of `k` values: each block's four scale bytes uniform over the 127 defined
/// UE4M3 bytes, its 32 code bytes uniform over all 256.
pub(crate) fn nvfp4_random(rows: usize, k: usize, rng: &mut Rng) -> Vec<u8> {
    nvfp4_random_scales(rows, k, rng, 0..0x7F)
}

/// [`nvfp4_random`] with the scale bytes drawn from `scales` (inside `0..0x7F`): a narrow range
/// keeps a dot's terms within an octave or two of each other.
pub(crate) fn nvfp4_random_scales(
    rows: usize,
    k: usize,
    rng: &mut Rng,
    scales: std::ops::Range<u8>,
) -> Vec<u8> {
    assert!(
        scales.start < scales.end && scales.end <= 0x7F,
        "{scales:?}"
    );
    let span = usize::from(scales.end - scales.start);
    let blocks = rows * k / NV_BLOCK_VALUES;
    let mut out = Vec::with_capacity(blocks * NV_BLOCK_BYTES);
    for _ in 0..blocks {
        out.extend((0..4).map(|_| scales.start + rng.below(span) as u8));
        out.extend((0..32).map(|_| rng.below(256) as u8));
    }
    out
}

/// `rows` rows of `k` values of the NVFP4 `bytes`, each value `scale · dequant_row`'s: the host's
/// rows, as the card's planes hold them.
pub(crate) fn nvfp4_host_rows(bytes: &[u8], rows: usize, k: usize, scale: f32) -> Vec<f32> {
    let row_bytes = k / NV_BLOCK_VALUES * NV_BLOCK_BYTES;
    let mut out = vec![0.0f32; rows * k];
    for (r, row) in out.chunks_mut(k).enumerate() {
        dequant_row(GgmlType::NVFP4, &bytes[r * row_bytes..][..row_bytes], row)
            .unwrap_or_else(|e| panic!("NVFP4 row {r}: {e}"));
        for v in row {
            *v *= scale;
        }
    }
    out
}

/// An NVFP4 weight `stem.weight` of `rows` rows of `k` values and its `stem.scale`, as the two
/// tensors of a file (name, dims, type, bytes).
pub(crate) fn nvfp4_tensors(
    stem: &str,
    (rows, k): (usize, usize),
    bytes: Vec<u8>,
    scale: f32,
) -> [(String, Vec<u64>, GgmlType, Vec<u8>); 2] {
    [
        (
            format!("{stem}.weight"),
            vec![k as u64, rows as u64],
            GgmlType::NVFP4,
            bytes,
        ),
        (
            format!("{stem}.scale"),
            vec![1],
            GgmlType::F32,
            scale.to_le_bytes().to_vec(),
        ),
    ]
}

/// An F32 vector tensor of `values`.
pub(crate) fn f32_tensor(name: &str, values: &[f32]) -> (String, Vec<u64>, GgmlType, Vec<u8>) {
    (
        name.to_string(),
        vec![values.len() as u64],
        GgmlType::F32,
        values.iter().flat_map(|v| v.to_le_bytes()).collect(),
    )
}

/// A GGUF file of `tensors` (name, dims, type, bytes) in a fresh temp directory named by `tag`:
/// the file's path, whose parent the caller removes. One `tag` a test, for tests share a process.
pub(crate) fn write_file(tag: &str, tensors: &[(String, Vec<u64>, GgmlType, Vec<u8>)]) -> PathBuf {
    let decls: Vec<TensorDecl> = tensors
        .iter()
        .map(|(name, dims, ty, bytes)| TensorDecl {
            name: name.clone(),
            dims: dims.clone(),
            type_id: ty.as_u32(),
            nbytes: bytes.len() as u64,
        })
        .collect();
    let dir = std::env::temp_dir().join(format!("bloomery-{tag}-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("a temp dir");
    let path = dir.join("test.gguf");
    let layout = Layout::new(&[], decls).expect("a layout");
    let file = std::io::BufWriter::new(std::fs::File::create(&path).expect("the file"));
    let mut writer = Writer::new(file, layout).expect("a writer");
    for (name, _, _, bytes) in tensors {
        writer.tensor(name, bytes).expect("a tensor");
    }
    writer.finish().expect("a finished file");
    path
}
