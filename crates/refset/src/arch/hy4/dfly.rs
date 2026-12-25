//! The sets of Hy4.1-flash's DFly2.1 draft: one block's stages from given cache rows, lists and hidden
//! row (`tools/ref/hy4/dfly_ref.py`), each set's `# build` the writer by the first 12 hex digits of its
//! sha256.
//!
//! [`SEEDED`] is a seeded cut of the released draft file with a cut target beside it (`just
//! dump-ref-hy4-dfly`): no model file, so the set states [`MODEL`]. [`RELEASED`] is the released draft
//! folder's stages on a seeded target (`just dump-ref-hy4-dfly-real`): `cases.safetensors` alone, with
//! the block on the file's weights rounded as the card holds them ([`RELEASED_CARD_CASE`]) and on
//! the file's own ([`RELEASED_CASE`]); the target's rows are [`seeded_row`]'s.
//!
//! The seeded cut's files: `config.json` and `model.safetensors`, a draft folder in the released form;
//! `target.safetensors`, the target's embedding rows, output matrix and output norm;
//! `cases.safetensors`, for each of [`CASES`] the inputs (`<case>.seat|store|lists|counts|hidden`), the
//! stages (`<case>.fused|attn|layers|normed|base|low|logits|conf|ids`), the correction's in the card's
//! passes, and the ids a loop of row after row takes (`<case>.loop_ids`).

use super::ARCH;
use crate::RefError;
use crate::arch::draft::BesideFolder;
use crate::family::{Build, Family, Identity};

/// The set.
pub const SET: &str = "fx_ref_hy4_dfly_nvfp4";

/// The set's cases: a history shorter than a list, and one through a full list.
pub const CASES: [&str; 2] = ["short", "long"];

/// What the set states as its model.
pub const MODEL: &str = "(seeded cut of Hy4.1-flash-DFly2.1)";

/// The released draft's set, the folder it states by name, and its cases.
pub const RELEASED_SET: &str = "ref_hy4_dfly_nvfp4";
pub const RELEASED_MODEL: &str = "Hy4.1-flash-DFly2.1";
pub const RELEASED_CASE: &str = "released";
pub const RELEASED_CARD_CASE: &str = "released_card";

/// Where the released draft lies on a disk: a folder of its own (the released checkpoint's last file
/// and its `config.json`), or the released checkpoint's folder.
pub const BESIDE: BesideFolder = BesideFolder {
    end: "-DFly2.1",
    file: "model-00132-of-00132.safetensors",
};

/// The writer: `the_writer_pin_is_the_source_in_the_tree` holds it to the tree.
pub const WRITER: &str = "dfly_ref-474393b03ad6";

fn runs() -> Result<String, RefError> {
    Ok(MODEL.to_string())
}

/// The seeded cut.
pub static SEEDED: Family = Family {
    name: "seeded-hy4-dfly",
    sets: &[SET],
    resolve: None,
    recipe: "just dump-ref-hy4-dfly",
    identity: Identity::Taps,
    arch: Some(ARCH),
    build: Some(Build::Is(WRITER)),
    runs: Some(runs),
    draft_runs: None,
    consumers: &["gate-gpu-hy4-dfly"],
};

fn released() -> Result<String, RefError> {
    Ok(RELEASED_MODEL.to_string())
}

/// The released draft on a seeded target.
pub static RELEASED: Family = Family {
    name: "hy4-dfly",
    sets: &[RELEASED_SET],
    resolve: None,
    recipe: "just dump-ref-hy4-dfly-real",
    identity: Identity::Taps,
    arch: Some(ARCH),
    build: Some(Build::Is(WRITER)),
    runs: Some(released),
    draft_runs: None,
    consumers: &[],
};

/// The seeded target's two matrices.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Seeded {
    Embed,
    Output,
}

/// Row `id` of the seeded target's matrix `m` (the writer's `seeded_rows`): value `k` is the top byte of
/// splitmix64's output for the state `salt + id · hidden + k`, as a signed byte over 32, and over 64
/// more in the output matrix. BF16 holds every value.
pub fn seeded_row(m: Seeded, id: u64, out: &mut [f32]) {
    let (salt, unit) = match m {
        Seeded::Embed => (0x0045_6d62_6564_u64, 32.0),
        Seeded::Output => (0x4f75_7470_7574, 2048.0),
    };
    let at = salt.wrapping_add(id * out.len() as u64);
    for (k, o) in (0u64..).zip(out) {
        let mut z = (at + k).wrapping_add(0x9e37_79b9_7f4a_7c15);
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^= z >> 31;
        *o = f32::from((z >> 56) as u8 as i8) / unit;
    }
}
