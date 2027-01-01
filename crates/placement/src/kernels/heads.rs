//! How a latent attention's per-head matrices are read, by the file's type: `attn_k_b`, which
//! absorbs each head's query into the latent, and `attn_v_b`, which up-projects each head's latent
//! output to its values. Either is `heads` small matrices stacked head after head.

use gguf::GgmlType;

use super::{DownAct, DownEntry, down};

/// How `attn_v_b` up-projects the heads' latent outputs, by the file's type.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UpProj {
    /// Q8_0 planes through the per-head q8_0 gemv, the heads' rows of one weight.
    Planes,
    /// The heads as the experts of one stack, ids `0..heads`, through the down `_sel` entry the
    /// table names for the type, over one q8_1 column of the latent a head.
    Sel(SelUp),
}

/// The down `_sel` launch family a v_b stack runs, the table's [`DownEntry`] grouped by the
/// launcher that runs it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SelUp {
    /// `Q4kSelKernels::enqueue_gemv_q4k_sel`.
    Q4k,
    /// `QuantSelKernels::enqueue_gemv_q5k_sel`.
    Q5k,
    /// `Q6kSelKernels::enqueue_gemv_q6k_sel`.
    Q6k,
    /// `QuantSelKernels::enqueue_gemv_sel`, which takes the file type: an i-quant's, Q2_K or Q1_0.
    IQuant,
}

/// The launch family of down entry `entry`, `None` for an entry no per-head launch runs: the
/// 32-value-form entries (Q5_0, Q5_1, Q8_0 in the file's blocks, IQ4_NL, NVFP4), MXFP4's and
/// Q3_K's.
const fn sel_up(entry: DownEntry) -> Option<SelUp> {
    match entry {
        DownEntry::Q4k => Some(SelUp::Q4k),
        DownEntry::Q5k => Some(SelUp::Q5k),
        DownEntry::Q6k => Some(SelUp::Q6k),
        DownEntry::Iq2xxs
        | DownEntry::Iq2xs
        | DownEntry::Iq2s
        | DownEntry::Iq1s
        | DownEntry::Iq1m
        | DownEntry::Q1_0
        | DownEntry::Iq3xxs
        | DownEntry::Iq3s
        | DownEntry::Iq4xs
        | DownEntry::Q2k => Some(SelUp::IQuant),
        DownEntry::Q3k
        | DownEntry::Q5_0
        | DownEntry::Q5_1
        | DownEntry::Q8_0
        | DownEntry::Iq4nl
        | DownEntry::Q2_0
        | DownEntry::Mxfp4
        | DownEntry::Nvfp4
        | DownEntry::Mxfp8 => None,
    }
}

/// How `attn_k_b` of file type `ty` is read: the per-head gemv over Q8_0 planes and nothing else,
/// for a head's K is 64 or 128 values, which no 256-value block type divides, and no per-head
/// launch reads a 32-value one. `name` is the tensor, named by the refusal.
pub fn k_b(name: &str, ty: GgmlType) -> Result<(), String> {
    if ty == GgmlType::Q8_0 {
        return Ok(());
    }
    Err(format!(
        "{name} is {ty}: the per-head k_b gemv reads Q8_0 planes only (a head's K is 64 or 128 \
         values, which no 256-value block type divides)"
    ))
}

/// How `attn_v_b` of file type `ty` is read: Q8_0 planes through the per-head gemv, or any type
/// whose table entry is a down `_sel` over q8_1 columns of 128 values (a head's K is the latent,
/// two whole super-blocks) that a per-head launch runs ([`SelUp`]), the heads as its experts.
/// Another type is refused by name.
pub fn v_b(name: &str, ty: GgmlType) -> Result<UpProj, String> {
    if ty == GgmlType::Q8_0 {
        return Ok(UpProj::Planes);
    }
    match down(ty) {
        Some((entry, DownAct::Q8Act)) => sel_up(entry).map(UpProj::Sel).ok_or_else(|| {
            format!("{name} is {ty}: no per-head launch runs its down entry {entry:?}")
        }),
        Some((entry, DownAct::Q8Blocks32)) => Err(format!(
            "{name} is {ty}: its down entry {entry:?} reads q8_1 columns of 32 values, which no \
             per-head launch runs"
        )),
        None => Err(format!(
            "{name} is {ty}: the per-head v_b reads Q8_0 planes or a down `_sel` entry, and the \
             table names none for {ty}"
        )),
    }
}
