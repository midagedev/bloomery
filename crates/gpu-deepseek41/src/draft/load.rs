//! The draft's weights on its card, each tensor in the format its kernel
//! reads ([`dspark::card_format`]):
//!
//! - Q8_0, F32 and the router's bf16 gate (widened to f32) through the GPU
//!   loader ([`Weights::load_where_as`]), which refuses and checks every upload
//!   by `CardFormat`'s arithmetic and requantizes a bf16 matrix the kernels
//!   read as Q8_0 ([`dspark::file_card_format`]);
//! - the routed MXFP4 stacks through [`MxStack::upload`], in
//!   `bloomery_gpu::mxfp4`'s two-plane layout;
//! - the Markov weights as the file's bf16 words ([`CardFormat::Bf16Raw`]),
//!   which `ds41_markov` widens on the card;
//! - from the target's file, one embedding row, the mask token's
//!   ([`Borrow::RowSource`]: the block's other rows are read per pass), as
//!   the file stores it ([`EmbdRows`]), and, on a card that does not hold the
//!   target's head ([`HeadAt::Own`]), a copy of its projection
//!   (`output.weight`, [`Borrow::Copied`]) in the format its own head reads.
//!   Beside the target's head the draft reads that one in place
//!   ([`Borrow::InPlace`]) and loads none of it.
//!
//! The file is checked against [`dspark::inventory`] before anything is
//! uploaded: an absent, misshapen or unread tensor is refused by name.

use bloomery_gpu::dspark::head::{HeadTail, HeadWeights, MarkovTail};
use bloomery_gpu::dspark::{EmbedSource, FcWeights, HeadSource, Q8Rows, TargetHead};
use bloomery_gpu::mxfp4_sel::MxStack;
use bloomery_gpu::weights::{DevWeight, Weights};
use bloomery_gpu::{DeviceTensor, Gpu, GpuError};
use cuda_core::{CudaStream, DeviceBuffer};
use gguf::Split;
use gguf::quant::GgmlType;
use model::arch::deepseek41::names as target_names;
use model::arch::dspark::{self, Borrow, DraftHparams, DraftTensor, Group, HeadAt, names};
use model::arch::models::shape::{MoeShape, rules, select_router};
use model::embed::RowLayout;
use model::placement::CardFormat;

use crate::chain::glue::EmbdRows;
use crate::experts_mxfp4::ROUTER_ROW;
use crate::markov::MARKOV_ROW_WORDS;

const WHAT: &str = "draft::load";

/// The load-table label of a mask row in `embd`'s format: the file's row as words.
fn mask_label(embd: EmbdRows) -> &'static str {
    match embd {
        EmbdRows::Bf16 => "bf16_raw (mask row)",
        EmbdRows::Q3K => "q3k_row (mask row)",
        EmbdRows::Q5K => "q5k_row (mask row)",
        EmbdRows::Q8_0 => "q8_0_row (mask row)",
    }
}

/// One draft layer's routed experts.
pub struct LayerExperts {
    pub gate: MxStack,
    pub up: MxStack,
    pub down: MxStack,
}

/// How one tensor sits on the card, for the load table.
#[derive(Clone, Debug)]
pub struct Loaded {
    pub name: String,
    /// The draft group; `None` for a tensor borrowed from the target.
    pub group: Option<Group>,
    /// The layout: a `CardFormat` label, or `mxfp4_planes`.
    pub format: &'static str,
    /// The device buffers in bytes, in allocation order, read from the
    /// buffers themselves.
    pub buffers: Vec<u64>,
}

/// The draft's weights on its card. See the module comment.
///
/// [`owner_inputs`] moves the tensors the common owner holds out of it: fc
/// and the norms and the Markov tables. What stays is the layers' own, and
/// the head's copy where the draft holds one.
pub struct DraftWeights {
    hp: DraftHparams,
    /// Every draft tensor the GPU loader formats, by name.
    dense: Weights,
    /// The draft's copy of the target's `output.weight` ([`HeadAt::Own`]), which the owner's head
    /// reads where it stands; `None` where the head reads the target's own ([`HeadAt::Target`]).
    head: Option<Weights>,
    /// `markov_w1` and `markov_w2`; `None` once the owner holds them.
    markov: Option<(DeviceTensor<u32>, DeviceTensor<u32>)>,
    /// The mask token's embedding row, the file's bytes as words
    /// ([`EmbdRows`]).
    mask_row: DeviceTensor<u32>,
    embd: EmbdRows,
    experts: Vec<LayerExperts>,
    table: Vec<Loaded>,
    /// Every weight buffer in the order the load allocated them
    /// ([`allocation_order`]).
    buffers: Vec<u64>,
}

/// The file bytes of tensor `name` of `split` (any shard).
fn file_bytes<'a>(split: &'a Split, name: &str) -> Result<&'a [u8], GpuError> {
    let (s, t) = split.find(name).ok_or_else(|| GpuError::Tensor {
        what: WHAT,
        name: name.to_string(),
        need: "in the file",
    })?;
    let g = split.shard(s).ok_or(GpuError::State {
        what: WHAT,
        missing: "a shard the split names",
    })?;
    Ok(g.data(t)?)
}

/// Little-endian bytes as u32 words; `b.len()` a multiple of 4.
fn words(b: &[u8]) -> Vec<u32> {
    b.as_chunks::<4>()
        .0
        .iter()
        .map(|c| u32::from_le_bytes(*c))
        .collect()
}

/// Little-endian bytes as u32 words into `out`, the last word zero-padded
/// when `b.len()` is not a multiple of 4; `out.len() == b.len().div_ceil(4)`.
pub(super) fn pack_words(b: &[u8], out: &mut [u32]) {
    for (d, c) in out.iter_mut().zip(b.chunks(4)) {
        let mut w = [0u8; 4];
        w[..c.len()].copy_from_slice(c);
        *d = u32::from_le_bytes(w);
    }
}

/// The mask token's row `bytes` (one row of `n_embd` values in `embd`'s
/// format), uploaded as words and checked against `size`, the bytes the
/// inventory counts for it ([`dspark::Borrowed::card_buffers`]).
fn upload_mask_row(
    stream: &CudaStream,
    name: &str,
    (bytes, size): (&[u8], u64),
    embd: EmbdRows,
    n_embd: usize,
) -> Result<DeviceTensor<u32>, GpuError> {
    let shape = |detail: String| GpuError::Shape { what: WHAT, detail };
    let words = embd.row_words(n_embd);
    if bytes.len() != embd.row_bytes(n_embd) || size != 4 * words as u64 {
        return Err(shape(format!(
            "{name}: a row of {} bytes in {size} card bytes; {embd:?} rows of {n_embd} are {} \
             bytes in {} words",
            bytes.len(),
            embd.row_bytes(n_embd),
            words
        )));
    }
    let mut w = vec![0u32; words];
    pack_words(bytes, &mut w);
    let t = DeviceTensor::upload(stream, &w, 1, words)?;
    if t.buf().num_bytes() as u64 != size {
        return Err(shape(format!(
            "{name}: uploaded {} bytes, the row has {size}",
            t.buf().num_bytes()
        )));
    }
    Ok(t)
}

/// `rows` rows of `k` bf16 values in [`CardFormat::Bf16Raw`], uploaded and
/// checked against the format's arithmetic.
fn upload_bf16_raw(
    stream: &CudaStream,
    name: &str,
    bytes: &[u8],
    k: u64,
    rows: u64,
) -> Result<DeviceTensor<u32>, GpuError> {
    let shape = |detail: String| GpuError::Shape { what: WHAT, detail };
    let size = CardFormat::Bf16Raw
        .resident_bytes(GgmlType::BF16, k, rows)
        .ok_or_else(|| shape(format!("{name}: {rows} rows of {k} have no Bf16Raw layout")))?;
    let bytes = usize::try_from(size)
        .ok()
        .and_then(|n| bytes.get(..n))
        .ok_or_else(|| shape(format!("{name}: fewer than {size} bytes")))?;
    let (rows, cols) = (
        usize::try_from(rows).map_err(|_| shape(format!("{name}: {rows} rows")))?,
        usize::try_from(k / 2).map_err(|_| shape(format!("{name}: {k} values")))?,
    );
    let t = DeviceTensor::upload(stream, &words(bytes), rows, cols)?;
    if t.buf().num_bytes() as u64 != size {
        return Err(shape(format!(
            "{name}: uploaded {} bytes, Bf16Raw has {size}",
            t.buf().num_bytes()
        )));
    }
    Ok(t)
}

/// An MXFP4 stack `[k, rows_per_expert, n_experts]` of the draft file.
fn upload_stack(stream: &CudaStream, split: &Split, t: &DraftTensor) -> Result<MxStack, GpuError> {
    let d = |i: usize| {
        usize::try_from(t.dims[i]).map_err(|_| GpuError::Shape {
            what: WHAT,
            detail: format!("{}: dim {i} = {}", t.name, t.dims[i]),
        })
    };
    MxStack::upload(stream, file_bytes(split, &t.name)?, d(2)?, d(1)?, d(0)?)
}

/// An MXFP4 stack's two planes in bytes, as allocated.
fn stack_buffers(s: &MxStack) -> Vec<u64> {
    s.buffer_bytes().into_iter().map(|b| b as u64).collect()
}

/// A tensor the load expected and does not hold.
fn missing(name: String, need: &'static str) -> GpuError {
    GpuError::Tensor {
        what: WHAT,
        name,
        need,
    }
}

/// The draft's shape against what its kernels take: the router's instance,
/// selected from the file's shape, and the Markov rank.
fn check_kernels(hp: &DraftHparams) -> Result<(), GpuError> {
    let e = &hp.experts;
    let count = |n: usize| u32::try_from(n).unwrap_or(u32::MAX);
    let mut rule = rules::BIASED_SQRT_SOFTPLUS;
    rule.norm = models::RouterNorm::from_legacy_bool(e.weights_norm);
    let shape = MoeShape {
        rule,
        experts: count(e.n_expert),
        top_k: count(e.n_used),
    };
    let row = select_router(shape).map_err(|r| GpuError::Shape {
        what: WHAT,
        detail: r.to_string(),
    })?;
    if row != ROUTER_ROW {
        return Err(GpuError::Shape {
            what: WHAT,
            detail: format!(
                "the router is {}/{}, {}'s instance; the draft runs {}",
                e.n_expert, e.n_used, row.at, ROUTER_ROW.at
            ),
        });
    }
    if hp.markov_rank != 2 * MARKOV_ROW_WORDS {
        return Err(GpuError::Shape {
            what: WHAT,
            detail: format!(
                "the Markov rank is {}; ds41_markov takes {}",
                hp.markov_rank,
                2 * MARKOV_ROW_WORDS
            ),
        });
    }
    Ok(())
}

/// What the load gathers besides the two `Weights`, tensor by tensor.
struct Uploads {
    table: Vec<Loaded>,
    w1: Option<DeviceTensor<u32>>,
    w2: Option<DeviceTensor<u32>>,
    /// Per layer: gate, up, down.
    stacks: Vec<[Option<MxStack>; 3]>,
    mask_row: Option<(DeviceTensor<u32>, EmbdRows)>,
}

impl Uploads {
    /// Draft tensor `t`: uploaded here unless the GPU loader already holds
    /// it in `dense`; its row of the table either way.
    fn draft_tensor(
        &mut self,
        stream: &CudaStream,
        draft: &Split,
        dense: &Weights,
        t: &DraftTensor,
    ) -> Result<(), GpuError> {
        let (format, buffers) = match dspark::card_format(t) {
            Some(CardFormat::Bf16Raw) => {
                let bytes = file_bytes(draft, &t.name)?;
                let w = upload_bf16_raw(stream, &t.name, bytes, t.dims[0], t.dims[1])?;
                let b = vec![w.buf().num_bytes() as u64];
                if t.name == names::markov_w1() {
                    self.w1 = Some(w);
                } else if t.name == names::markov_w2() {
                    self.w2 = Some(w);
                } else {
                    return Err(missing(t.name.clone(), "a Bf16Raw reader"));
                }
                ("bf16_raw", b)
            }
            Some(f) => {
                let dw = dense
                    .get(&t.name)
                    .ok_or_else(|| missing(t.name.clone(), "resident"))?;
                let b = dw.buffer_bytes().into_iter().map(|b| b as u64).collect();
                (f.label(), b)
            }
            None if t.ty == GgmlType::MXFP4 => {
                let l = t.block.ok_or_else(|| missing(t.name.clone(), "a block"))?;
                let slot = [names::ffn_gate_exps(l), names::ffn_up_exps(l)]
                    .iter()
                    .position(|n| *n == t.name)
                    .unwrap_or(2);
                let s = upload_stack(stream, draft, t)?;
                let b = stack_buffers(&s);
                self.stacks[l][slot] = Some(s);
                ("mxfp4_planes", b)
            }
            None => return Err(missing(t.name.clone(), "a card format")),
        };
        self.table.push(Loaded {
            name: t.name.clone(),
            group: Some(t.group),
            format,
            buffers,
        });
        Ok(())
    }

    /// Borrowed tensor `b`: the head's copy already in `head`, the head read
    /// in place, which takes no buffer and no row of the table, or the mask
    /// token's embedding row, uploaded here.
    fn borrowed(
        &mut self,
        stream: &CudaStream,
        target: &Split,
        head: Option<&Weights>,
        b: &dspark::Borrowed,
        mask_token: u32,
    ) -> Result<(), GpuError> {
        let (format, buffers) = match b.borrow {
            Borrow::InPlace => return Ok(()),
            Borrow::Copied => {
                let dw = head
                    .and_then(|w| w.get(&b.name))
                    .ok_or_else(|| missing(b.name.clone(), "resident"))?;
                let f = CardFormat::of(b.ty)
                    .ok_or_else(|| missing(b.name.clone(), "a card format for its use"))?;
                let v = dw.buffer_bytes().into_iter().map(|b| b as u64).collect();
                (f.label(), v)
            }
            Borrow::RowSource => {
                let n_embd = usize::try_from(b.dims[0]).map_err(|_| GpuError::Shape {
                    what: WHAT,
                    detail: format!("{}: rows of {}", b.name, b.dims[0]),
                })?;
                let (row, embd) = embedding_row(target, &b.name, n_embd, mask_token)?;
                let size = b.card_buffers().map_err(|e| GpuError::plan(WHAT, e))?;
                let t = upload_mask_row(stream, &b.name, (row, size.iter().sum()), embd, n_embd)?;
                let v = vec![t.buf().num_bytes() as u64];
                self.mask_row = Some((t, embd));
                (mask_label(embd), v)
            }
        };
        self.table.push(Loaded {
            name: b.name.clone(),
            group: None,
            format,
            buffers,
        });
        Ok(())
    }
}

/// The weight buffers of `table` in the order the load allocated them: the
/// GPU loader's tensors in file order, the head's copy, then the Markov weights and
/// the MXFP4 stacks in [`dspark::tensors`]' order, and the mask row last. A
/// tensor with no row in the table is refused by name.
fn allocation_order(
    table: &[Loaded],
    draft: &Split,
    want: &[DraftTensor],
    borrowed: &[dspark::Borrowed],
) -> Result<Vec<u64>, GpuError> {
    let row = |name: &str| {
        table
            .iter()
            .find(|r| r.name == name)
            .map(|r| r.buffers.as_slice())
            .ok_or_else(|| missing(name.to_string(), "in the load table"))
    };
    let mut out = Vec::new();
    for (_, f) in draft.iter_tensors() {
        if want
            .iter()
            .any(|t| t.name == f.name && dspark::by_loader(t))
        {
            out.extend_from_slice(row(&f.name)?);
        }
    }
    for b in borrowed.iter().filter(|b| b.borrow == Borrow::Copied) {
        out.extend_from_slice(row(&b.name)?);
    }
    for t in want.iter().filter(|t| !dspark::by_loader(t)) {
        out.extend_from_slice(row(&t.name)?);
    }
    for b in borrowed.iter().filter(|b| b.borrow == Borrow::RowSource) {
        out.extend_from_slice(row(&b.name)?);
    }
    Ok(out)
}

impl DraftWeights {
    /// Check `draft` against the inventory with `target`'s borrowed tensors,
    /// then upload every tensor the draft reads on `stream`'s card, the
    /// target's projection among them where `head` is [`HeadAt::Own`].
    /// Refuses, before any upload, a file the inventory refuses and a draft
    /// whose router or Markov rank is not the kernels'. Load-time only.
    pub fn load(
        stream: &CudaStream,
        draft: &Split,
        target: &Split,
        head: HeadAt,
    ) -> Result<DraftWeights, GpuError> {
        let hp = DraftHparams::read(draft).map_err(|e| GpuError::plan(WHAT, e))?;
        let inv =
            dspark::inventory(draft, &hp, target, head).map_err(|e| GpuError::plan(WHAT, e))?;
        inv.check().map_err(|e| GpuError::plan(WHAT, e))?;
        check_kernels(&hp)?;
        stream.context().bind_to_thread()?;
        let want = dspark::tensors(&hp);
        let by_loader: Vec<&DraftTensor> = want.iter().filter(|t| dspark::by_loader(t)).collect();
        let stated = |n: &str| by_loader.iter().find(|t| t.name == n);
        let dense = Weights::load_where_as(stream, draft, |n| stated(n).is_some(), &|info| {
            stated(&info.name).and_then(|t| dspark::file_card_format(t, info.ty))
        })?;
        let head = match head {
            HeadAt::Target => None,
            HeadAt::Own => Some(Weights::load_where(stream, target, |n| {
                n == target_names::output()
            })?),
        };
        let mut up = Uploads {
            table: Vec::with_capacity(want.len() + inv.borrowed.len()),
            w1: None,
            w2: None,
            stacks: (0..hp.n_layer).map(|_| [None, None, None]).collect(),
            mask_row: None,
        };
        for t in &want {
            up.draft_tensor(stream, draft, &dense, t)?;
        }
        for b in &inv.borrowed {
            up.borrowed(stream, target, head.as_ref(), b, hp.mask_token)?;
        }
        let experts = std::mem::take(&mut up.stacks)
            .into_iter()
            .enumerate()
            .map(|(l, [g, u, d])| match (g, u, d) {
                (Some(gate), Some(up), Some(down)) => Ok(LayerExperts { gate, up, down }),
                _ => Err(missing(names::ffn_gate_exps(l), "all three stacks")),
            })
            .collect::<Result<Vec<_>, _>>()?;
        let (mask_row, embd) = up
            .mask_row
            .ok_or_else(|| missing(target_names::token_embd(), "loaded"))?;
        let buffers = allocation_order(&up.table, draft, &want, &inv.borrowed)?;
        let markov = (
            up.w1.ok_or_else(|| missing(names::markov_w1(), "loaded"))?,
            up.w2.ok_or_else(|| missing(names::markov_w2(), "loaded"))?,
        );
        Ok(DraftWeights {
            markov: Some(markov),
            mask_row,
            embd,
            hp,
            dense,
            head,
            experts,
            table: up.table,
            buffers,
        })
    }

    /// The draft file's hyperparameters.
    #[must_use]
    pub fn hp(&self) -> &DraftHparams {
        &self.hp
    }

    /// Every tensor on the card, draft tensors in `dspark::tensors` order and
    /// then the borrowed ones.
    #[must_use]
    pub fn table(&self) -> &[Loaded] {
        &self.table
    }

    /// Every weight buffer in bytes, in allocation order, read from the
    /// buffers themselves; the sum of the table's rows.
    #[must_use]
    pub fn buffers(&self) -> &[u64] {
        &self.buffers
    }

    /// Card bytes of the tensors the layers keep: every tensor of
    /// [`DraftWeights::table`] but the ones the common owner holds
    /// ([`owner_held`]).
    #[must_use]
    pub fn layer_bytes(&self) -> u64 {
        self.table_bytes(false)
    }

    /// Card bytes of the tensors [`owner_inputs`] hands the common owner, as
    /// the load recorded them: what [`DraftWeights::layer_bytes`] leaves of
    /// [`DraftWeights::buffers`]' sum.
    #[must_use]
    pub fn owner_bytes(&self) -> u64 {
        self.table_bytes(true)
    }

    /// The bytes of the table's rows the owner holds (`owned`) or the layers
    /// keep (`!owned`).
    fn table_bytes(&self, owned: bool) -> u64 {
        let held = owner_held();
        self.table
            .iter()
            .filter(|t| held.contains(&t.name) == owned)
            .flat_map(|t| t.buffers.iter())
            .sum()
    }

    /// Layer `l`'s routed experts.
    #[must_use]
    pub fn experts(&self, l: usize) -> Option<&LayerExperts> {
        self.experts.get(l)
    }

    /// `markov_w1` and `markov_w2`: `n_vocab` rows of `MARKOV_ROW_WORDS` words each.
    ///
    /// # Panics
    ///
    /// After [`owner_inputs`] moved the tables to the owner: nothing reads
    /// them from here once the owner holds them.
    #[must_use]
    pub fn markov(&self) -> (&DeviceTensor<u32>, &DeviceTensor<u32>) {
        match &self.markov {
            Some((w1, w2)) => (w1, w2),
            None => panic!("DraftWeights::markov: the Markov tables moved to the DSpark owner"),
        }
    }

    /// The mask token's embedding row, [`EmbdRows::row_words`] words.
    #[must_use]
    pub fn mask_row(&self) -> &DeviceTensor<u32> {
        &self.mask_row
    }

    /// How the target's embedding rows sit in its file: the mask row's
    /// format, and every block's `id_last` row's.
    #[must_use]
    pub fn embd_rows(&self) -> EmbdRows {
        self.embd
    }

    /// Draft tensor `name` as the GPU loader holds it; `None` for a tensor
    /// the loader does not hold (the MXFP4 stacks, the Markov words).
    #[must_use]
    pub(crate) fn dense(&self, name: &str) -> Option<&DevWeight> {
        self.dense.get(name)
    }

    /// The Q8_0 planes of draft tensor `name`, `rows` rows of `k` values.
    pub fn q8(
        &self,
        name: &str,
        k: usize,
        rows: usize,
    ) -> Result<(&DeviceTensor<u32>, &DeviceTensor<u16>), GpuError> {
        match self.dense.get(name) {
            Some(DevWeight::Q8_0 { qs, d, k: wk }) if *wk == k && d.rows() == rows => Ok((qs, d)),
            Some(DevWeight::Q8_0 { d, k: wk, .. }) => Err(GpuError::Shape {
                what: WHAT,
                detail: format!(
                    "{name} is {} rows of {wk}, the draft reads {rows} of {k}",
                    d.rows()
                ),
            }),
            _ => Err(GpuError::Tensor {
                what: WHAT,
                name: name.to_string(),
                need: "Q8_0 planes",
            }),
        }
    }

    /// The f32 plane of draft tensor `name` (a gain, a bias, a widened bf16
    /// matrix), `len` values in all.
    pub fn f32(&self, name: &str, len: usize) -> Result<&DeviceTensor<f32>, GpuError> {
        match self.dense.get(name) {
            Some(DevWeight::F32 { w, .. }) if w.buf().len() == len => Ok(w),
            Some(DevWeight::F32 { w, .. }) => Err(GpuError::Shape {
                what: WHAT,
                detail: format!("{name} holds {} f32, the draft reads {len}", w.buf().len()),
            }),
            _ => Err(GpuError::Tensor {
                what: WHAT,
                name: name.to_string(),
                need: "an f32 plane",
            }),
        }
    }

    /// [`DraftWeights::f32`]'s buffer.
    pub fn gain(&self, name: &str, len: usize) -> Result<&DeviceBuffer<f32>, GpuError> {
        Ok(self.f32(name, len)?.buf())
    }

    /// [`DraftWeights::q8`]'s planes, moved out: the layers no longer find
    /// them.
    fn take_q8(&mut self, name: String, k: usize, rows: usize) -> Result<Q8Rows, GpuError> {
        self.q8(&name, k, rows)?;
        match self.dense.take(&name) {
            Some(DevWeight::Q8_0 { qs, d, .. }) => Ok(Q8Rows { qs, d }),
            _ => Err(missing(name, "Q8_0 planes")),
        }
    }

    /// [`DraftWeights::f32`]'s plane, moved out. The shape check is `f32`'s.
    fn take_f32(&mut self, name: String, len: usize) -> Result<DeviceTensor<f32>, GpuError> {
        self.f32(&name, len)?;
        match self.dense.take(&name) {
            Some(DevWeight::F32 { w, .. }) => Ok(w),
            _ => Err(missing(name, "an f32 plane")),
        }
    }

    /// The Markov tables, moved out.
    fn take_markov(&mut self) -> Result<(DeviceTensor<u32>, DeviceTensor<u32>), GpuError> {
        self.markov
            .take()
            .ok_or_else(|| missing(names::markov_w1(), "resident, not yet moved to the owner"))
    }
}

/// The tensors of the draft the common DSpark owner holds: fc and the hidden
/// norm, the head's norm and Markov tables. Its projection it reads where the
/// target or [`DraftWeights`] holds it.
fn owner_held() -> [String; 5] {
    [
        names::fc(),
        names::enc_output_norm(),
        names::output_norm(),
        names::markov_w1(),
        names::markov_w2(),
    ]
}

/// `w`'s share of the common owner's inputs, moved out of it: fc and the
/// hidden norm; the head's norm and the Markov tables; the target as the
/// block's embedding source. The tensors stay on the card once, where the
/// loader put them. The head's projection is a window on `output.weight`
/// where it stands ([`TargetHead::in_place`]): in `w`'s own copy, or in
/// `target`, the target's weights, where `w` holds none. A second call finds
/// the moved tensors gone and refuses by name. Load-time only.
///
/// # Safety
///
/// `target`'s weights stand in `gpu`'s context, and neither they nor `w`'s are moved off the card,
/// replaced or freed while the returned head runs.
pub unsafe fn owner_inputs(
    gpu: &Gpu,
    w: &mut DraftWeights,
    target: Option<&Weights>,
) -> Result<(FcWeights, HeadWeights, EmbedSource), GpuError> {
    let (n_embd, eps) = (w.hp.n_embd, w.hp.rms_eps);
    let from = match (&w.head, target) {
        (Some(own), _) => own,
        (None, Some(target)) => target,
        (None, None) => {
            return Err(missing(
                target_names::output(),
                "held by the draft's load or by the target the caller hands over",
            ));
        }
    };
    let shape = dspark::shape(&w.hp);
    let head_rows = shape.first_row() + shape.ids_per_block();
    // SAFETY: this fn's contract, for the target's weights and for `w`'s, whose buffers the load made
    // in `gpu`'s context.
    let projection = unsafe {
        TargetHead::in_place(
            from,
            (&target_names::output(), n_embd),
            head_rows,
            gpu.context(),
        )
    }?;
    let feat = w.hp.target_layers.len() * n_embd;
    let fc = FcWeights {
        fc: w.take_q8(names::fc(), feat, n_embd)?,
        norm: w.take_f32(names::enc_output_norm(), n_embd)?,
        eps,
    };
    let (markov_w1, markov_w2) = w.take_markov()?;
    let head = HeadWeights {
        norm: w.take_f32(names::output_norm(), n_embd)?,
        eps,
        source: HeadSource::Target(projection),
        tail: HeadTail::Markov(MarkovTail {
            markov_w1,
            markov_w2,
            to_target: None,
            conf: None,
        }),
    };
    Ok((fc, head, EmbedSource::Target))
}

/// Row `id` of the embedding `name` of `split`, `k` values: its file bytes
/// and their format. The row walk is [`RowLayout`]'s; a type the target's
/// embedding launch does not take ([`EmbdRows`]) is refused by name.
pub(super) fn embedding_row<'a>(
    split: &'a Split,
    name: &str,
    k: usize,
    id: u32,
) -> Result<(&'a [u8], EmbdRows), GpuError> {
    let layout = RowLayout::open(split, name, k)?;
    let embd = EmbdRows::of(layout.ty(), k).ok_or_else(|| GpuError::Shape {
        what: WHAT,
        detail: format!(
            "{name} is {}; the draft reads bf16, Q3_K, Q5_K or Q8_0 rows of {k}",
            layout.ty()
        ),
    })?;
    Ok((layout.row(split, id)?, embd))
}
