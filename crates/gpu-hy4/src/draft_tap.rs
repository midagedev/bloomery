//! What a draft that attends over the target reads of it (DFly's block draft: its layers read the
//! key/value stores of five of the target's sparse layers): those stores as the target's attention
//! reads them, the last pass's selected index lists, the trunk's last hidden rows, the embedding
//! and the head. Nothing of it exists, and no launch is added, until [`arm_draft`].
//!
//! The lists and the hidden rows are copies in buffers of the tap's own, at one address for the
//! load, so a draft's captured graph may read them in place. Row `r` is the last pass's row `r`: a
//! step has one, a verify its rows, a prompt call its last row alone. The step, the verify and the
//! prompt pass copy them as launches of their own chains.

use bloomery_gpu::dspark::{InPlace, TargetHead};
use bloomery_gpu::weights::{DevWeight, Weights};
use bloomery_gpu::{Gpu, GpuError, GpuModel, RoomTensor, Window, WindowMut, copy_row};
use cuda_core::DeviceBuffer;
use gguf::quant::GgmlType;
use model::arch::hy4::hparams::Hparams;
use model::arch::hy4::names;

use crate::batch::rows::MAX_ROWS;
use crate::body::{Body, ROW, Store};

/// What this file's refusals name.
const WHAT: &str = "hy4 draft tap";

/// The last pass whose rows the tap holds: `rows` rows from position `first`, `kept` of them
/// positions of the sequence (every row until a verify's commit says fewer).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LastPass {
    pub first: u32,
    pub rows: usize,
    pub kept: usize,
}

impl LastPass {
    /// The row of the last kept position.
    #[must_use]
    pub fn anchor(&self) -> usize {
        self.kept - 1
    }
}

/// A tapped layer's key/value store as the target's attention reads it.
pub struct DraftKv<'a> {
    /// f16 bits, row `p` position `p`: linear, its address fixed for the sequence.
    pub cache: &'a RoomTensor<u16>,
    /// The values of a row: the rotated key's 64, then the latent's 512.
    pub stride: usize,
    /// The first valid row.
    pub first: u32,
    /// One past the last valid row: the position the stores stand at.
    pub end: u32,
    /// The rows the store has: the context.
    pub rows: usize,
}

/// A tapped layer's selected index lists of the last pass.
pub struct Selected<'a> {
    /// `[8][stride]` rows of the cache, row-major.
    pub list: &'a DeviceBuffer<u32>,
    /// `[8]`: the live length of each row's list.
    pub counts: &'a DeviceBuffer<u32>,
    pub stride: usize,
    /// The rows the last pass laid.
    pub rows: usize,
}

/// The tap's buffers.
pub(crate) struct DraftTap {
    layers: Vec<usize>,
    lists: Vec<(DeviceBuffer<u32>, DeviceBuffer<u32>)>,
    hidden: DeviceBuffer<f32>,
    /// The list's and the hidden row's values.
    widths: (usize, usize),
    last: Option<LastPass>,
}

/// The tap's device bytes for `layers` layers, which a plan reserves.
#[must_use]
pub fn draft_tap_bytes(hp: &Hparams, layers: usize) -> u64 {
    let words = layers * MAX_ROWS * (hp.indexer.top_k + 1) + MAX_ROWS * hp.n_embd;
    (words * size_of::<u32>()) as u64
}

/// Make the tap over `layers`, rising, each a sparse layer: every later step, verify and prompt
/// call copies its rows there. Armed before the first capture: a graph captured without the tap
/// would replay without its copies, so a model that holds one is refused by name.
pub fn arm_draft(model: &mut GpuModel<Body>, layers: &[usize]) -> Result<(), GpuError> {
    if model.holds_capture() {
        return Err(GpuError::shape(
            WHAT,
            "a model that holds a captured chain: the tap is armed before the first capture",
        ));
    }
    let (gpu, _, body) = model.body_parts(WHAT)?;
    let sparse = |&l: &usize| matches!(body.stores.get(l), Some(Store::Dsa(_)));
    if layers.is_empty() || !layers.is_sorted_by(|a, b| a < b) || !layers.iter().all(sparse) {
        return Err(GpuError::shape(
            WHAT,
            format!("layers {layers:?}: rising sparse layers of the target's"),
        ));
    }
    let stream = gpu.stream();
    let (top_k, hidden) = (body.sh.top_k, body.sh.hidden);
    body.tap = Some(DraftTap {
        layers: layers.to_vec(),
        lists: layers
            .iter()
            .map(|_| {
                Ok((
                    DeviceBuffer::zeroed(stream, MAX_ROWS * top_k)?,
                    DeviceBuffer::zeroed(stream, MAX_ROWS)?,
                ))
            })
            .collect::<Result<_, GpuError>>()?,
        hidden: DeviceBuffer::zeroed(stream, MAX_ROWS * hidden)?,
        widths: (top_k, hidden),
        last: None,
    });
    Ok(())
}

/// `n` words of `src` into `dst`, bits unchanged.
fn words(
    gpu: &Gpu,
    src: &DeviceBuffer<u32>,
    dst: &mut DeviceBuffer<u32>,
    n: usize,
) -> Result<(), GpuError> {
    let from = Window::<f32>::of(src, 0, n)?;
    let mut to = WindowMut::<f32>::of_mut(dst, 0, n)?;
    copy_row(gpu.stream(), &from, &mut to, n)
}

impl DraftTap {
    /// Layer `l`'s lists and counts of the pass's `m` rows; nothing on a layer not tapped.
    pub(crate) fn keep_list(
        &mut self,
        gpu: &Gpu,
        l: usize,
        (list, n_sel): (&DeviceBuffer<u32>, &DeviceBuffer<u32>),
        m: usize,
    ) -> Result<(), GpuError> {
        let Some(i) = self.layers.iter().position(|&t| t == l) else {
            return Ok(());
        };
        let (to, counts) = &mut self.lists[i];
        words(gpu, list, to, m * self.widths.0)?;
        words(gpu, n_sel, counts, m)
    }

    /// The pass's `m` rows of the head's input.
    pub(crate) fn keep_hidden(
        &mut self,
        gpu: &Gpu,
        rows: &DeviceBuffer<f32>,
        m: usize,
    ) -> Result<(), GpuError> {
        copy_row(gpu.stream(), rows, &mut self.hidden, m * self.widths.1)
    }

    /// The pass the next copies are of: `rows` rows from position `first`, all kept.
    pub(crate) fn stand(&mut self, first: u32, rows: usize) {
        self.last = Some(LastPass {
            first,
            rows,
            kept: rows,
        });
    }

    /// The first `kept` rows of the last pass are the sequence's; with none it holds no pass.
    pub(crate) fn keep(&mut self, kept: usize) {
        self.last = self
            .last
            .filter(|_| kept > 0)
            .map(|p| LastPass { kept, ..p });
    }

    /// The last pass is of no position of the live sequence.
    pub(crate) fn clear(&mut self) {
        self.last = None;
    }

    pub(crate) fn bytes(&self) -> usize {
        let lists = self.lists.iter();
        lists
            .map(|(l, c)| l.num_bytes() + c.num_bytes())
            .sum::<usize>()
            + self.hidden.num_bytes()
    }
}

impl Body {
    fn tapped(&self) -> Result<&DraftTap, GpuError> {
        self.tap.as_ref().ok_or(GpuError::State {
            what: WHAT,
            missing: "an armed tap (arm_draft)",
        })
    }

    /// The sequence position: the next row's.
    #[must_use]
    pub fn held(&self) -> u32 {
        self.held
    }

    /// The pass whose rows the tap holds. Refused by name: no tap, and no pass since the tap was
    /// armed, a reset, a cut or a change of slot.
    pub fn draft_last(&self) -> Result<LastPass, GpuError> {
        self.tapped()?.last.ok_or(GpuError::State {
            what: WHAT,
            missing: "a pass of the live sequence",
        })
    }

    /// Sparse layer `l`'s key/value store, or a named refusal.
    pub fn draft_kv(&self, l: usize) -> Result<DraftKv<'_>, GpuError> {
        match self.stores.get(l) {
            Some(Store::Dsa(d)) => Ok(DraftKv {
                cache: &d.cache,
                stride: ROW,
                first: 0,
                end: self.held,
                rows: self.sh.ctx,
            }),
            _ => Err(no_sparse(l)),
        }
    }

    /// Sparse layer `l`'s key/value store for writing: a draft may lay its block's own rows from
    /// [`Body::held`] on, once [`Body::draft_fit`] backed them. They are positions of nothing: the
    /// next step or verify writes its rows there before any of its launches reads them.
    pub fn draft_kv_mut(&mut self, l: usize) -> Result<&mut RoomTensor<u16>, GpuError> {
        match self.stores.get_mut(l) {
            Some(Store::Dsa(d)) => Ok(&mut d.cache),
            _ => Err(no_sparse(l)),
        }
    }

    /// Back the stores' pages through `rows` rows past the position. Never inside a capture.
    /// Refused by name past the context's end, and on a body a failed call left at no position.
    pub fn draft_fit(&mut self, rows: usize) -> Result<(), GpuError> {
        let (held, ctx) = (self.held as usize, self.sh.ctx);
        if held.checked_add(rows).is_none_or(|end| end > ctx) {
            return Err(GpuError::shape(
                WHAT,
                format!("a block of {rows} rows from position {held} of a context of {ctx}"),
            ));
        }
        self.fit(held, rows)
    }

    /// Tapped layer `l`'s selected index lists of the last pass, a list a row.
    pub fn draft_selected(&self, l: usize) -> Result<Selected<'_>, GpuError> {
        let t = self.tapped()?;
        let rows = self.draft_last()?.rows;
        let i = t.layers.iter().position(|&t| t == l).ok_or_else(|| {
            GpuError::shape(WHAT, format!("layer {l}: the tap holds {:?}", t.layers))
        })?;
        let (list, counts) = &t.lists[i];
        Ok(Selected {
            list,
            counts,
            stride: t.widths.0,
            rows,
        })
    }

    /// The trunk's last hidden rows of the last pass, `[8][hidden]`: the head's input, after the
    /// fold of the four hyper-connection streams and before the head's norm.
    pub fn draft_hidden(&self) -> Result<&DeviceBuffer<f32>, GpuError> {
        self.draft_last()?;
        Ok(&self.tapped()?.hidden)
    }

    /// Token `token`'s embedding as the step lays it into each stream: `hidden` values of the
    /// file's row, dequantized on the host.
    pub fn embed_into(&self, token: u32, out: &mut [f32]) -> Result<(), GpuError> {
        self.host.embed_into(token, out)
    }

    /// Clear the tap's pass: the live sequence is another, or stands elsewhere.
    pub(crate) fn untap(&mut self) {
        if let Some(t) = self.tap.as_mut() {
            t.clear();
        }
    }
}

fn no_sparse(l: usize) -> GpuError {
    GpuError::shape(
        WHAT,
        format!("layer {l}: a draft reads the stores of sparse layers"),
    )
}

/// Whether a draft's head reads the target's output matrix of file type `ty` in place
/// ([`target_head`]): Q8_0, or BF16, which a load holds as the file's words or as MXFP8 planes.
#[must_use]
pub fn reads_head(ty: GgmlType) -> bool {
    matches!(ty, GgmlType::BF16 | GgmlType::Q8_0)
}

/// The target's resident output matrix as a draft's head borrows it, in place. The head applies
/// `output_norm` before it; a draft with a norm of its own projects its rows as they are. A form a
/// draft's head has no row kernel for is refused by name ([`reads_head`] says it of a file).
///
/// # Safety
///
/// As [`InPlace::new`]: `w` must hold its output matrix on `gpu`'s card, allocated and in place,
/// for as long as the returned head launches.
pub unsafe fn target_head(gpu: &Gpu, w: &Weights) -> Result<TargetHead, GpuError> {
    let ctx = gpu.context();
    match w.get(&names::output()) {
        Some(DevWeight::Bf16 { w, .. }) => {
            // SAFETY: the caller's contract is `InPlace::new`'s, for the matrix's one plane.
            let rows = unsafe { InPlace::new(w, ctx) };
            Ok(TargetHead::Bf16InPlace(rows))
        }
        Some(DevWeight::Q8_0 { qs, d, .. }) => {
            // SAFETY: the caller's contract is `InPlace::new`'s, for the codes and the scales.
            let (qs, d) = unsafe { (InPlace::new(qs, ctx), InPlace::new(d, ctx)) };
            Ok(TargetHead::Q8_0InPlace { qs, d })
        }
        Some(DevWeight::Mxfp8 { qs, e, .. }) => {
            // SAFETY: the caller's contract is `InPlace::new`'s, for the codes and the scales.
            let (qs, e) = unsafe { (InPlace::new(qs, ctx), InPlace::new(e, ctx)) };
            Ok(TargetHead::Mxfp8InPlace { qs, e })
        }
        Some(DevWeight::KQuant {
            ty: GgmlType::Q6_K,
            w,
            ..
        }) => {
            // SAFETY: the caller's contract is `InPlace::new`'s, for the matrix's one plane.
            let rows = unsafe { InPlace::new(w, ctx) };
            Ok(TargetHead::Q6KInPlace(rows))
        }
        Some(_) => Err(GpuError::shape(
            WHAT,
            "the target's output.weight is resident as none of BF16, MXFP8, Q8_0 and Q6_K, \
             the forms a draft's head reads in place here",
        )),
        None => Err(GpuError::shape(
            WHAT,
            "the target holds no resident output.weight",
        )),
    }
}
