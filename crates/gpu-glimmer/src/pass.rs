//! The prompt pass: a prompt's ids as units of up to [`PASS_ROWS`] rows, each unit through every
//! layer at once over the step's own launches ([`crate::step`]), the head on the last unit's last
//! row. A unit's rows go to the attention as one append-then-attend chunk, so a unit is at most
//! the least chunk a layer's ring keeps ([`Binding::chunk_rows`]); one made wider ([`PassShape`]) is appended and attended in
//! such chunks, its GEMMs over all its rows. A unit of more than one row takes the dense block's wide
//! arm where it is the faster ([`crate::body::rows_wide`]), which reads a weight once for all its rows; held to the step's arms
//! ([`crate::body::set_rows_exact`]) the dense block's sites run [`BY_NAME_COLS`] columns a launch, each column the step's
//! one-column launch bit for bit. A unit of up to [`A16_COLS`] rows (a verify, a prompt's tail) reads each weight once on the
//! BF16 arm in both sub-layers where the file's types have the entry; held to the step's arms the attention projections take
//! the by-name gemv up to as many rows, and past them they take their wide arm, under their own switch.
//!
//! The pass's buffers are made once ([`attach_shaped`]) and counted before the plan by [`pass_bytes_of`],
//! the plan's prompt reserve; a load refuses a pass the reserve does not hold, by that count
//! before the first buffer is made and again by the buffers made. A call refuses every id past
//! the vocabulary before its first unit runs, so a refused call leaves the stores as it found
//! them.

use std::mem::size_of;

use bloomery_gpu::DeviceBufferRaw;
use bloomery_gpu::attention_h128::Binding;
use bloomery_gpu::draft_taps::{CardTapsSink, TapRowsSink};
use bloomery_gpu::flash_gqa::window_segments;
use bloomery_gpu::gemm::{
    BlockOrder, Gemm32Kernels, Nvfp4Twin, TWIN_ROWS, finer_than_twin, twin_slot_bytes,
};
use bloomery_gpu::model::{SlotRange, refuse_reserve_past};
use bloomery_gpu::pass_call::{PassCall, Unit};
use bloomery_gpu::raw_a16::A16_COLS;
use bloomery_gpu::site::{BY_NAME_COLS, ByName, SiteTy};
use bloomery_gpu::{Gpu, GpuError, Window, WindowMut};
use bloomery_levers::PassWeights;
use cuda_core::CudaStream;
use gguf::GgmlType;
use model::arch::glimmer::names;
use model::arch::glimmer::place::PlanInputs;
use model::placement::kernels::attention::{Forms, Head128Scratch};
use model::placement::kernels::ffn::dense_route_bytes;
use model::placement::kernels::gate_up_fp4_col_bytes;
use model::placement::{CardFormat, Role};
use models::{Ffn, Mixer};

use crate::body::{Bufs, GlimmerBody, GlimmerModel, HEAD, Seq, shape};
use crate::host::HostRows;
use crate::prefill::refuse_past_vocab;
use crate::slots::{SlotWords, no_slot_words, seq_caches};
use crate::step::{Fixed, Stores, Walk};
use crate::wide::{DenseArm, FfnWide};

/// What the pass's refusals name.
const CALL: &str = "glimmer::pass::prompt";

/// The most rows a unit of the pass holds: the common prompt batch, which a window layer's ring
/// keeps room for beside its window (`runtime::stores::ring_rows`).
pub const PASS_ROWS: usize = runtime::stores::PROMPT_BATCH as usize;

/// The most rows a unit wider than [`PASS_ROWS`] holds ([`PassShape::rows`]): the attention appends and attends such a unit
/// in chunks of the rows a ring keeps, and every GEMM runs over all its rows. At 512 rows a down product is 416 blocks and
/// a key projection 16 on a card that runs 340 at a time; at 2,048 they are 1,664 and 64.
pub const PASS_ROWS_MAX: usize = 4 * PASS_ROWS;

/// The rows a wider unit's partial attention segments hold ([`bloomery_gpu::attention_h128::Scratch::new_prompt`]): past the
/// tensor-core walk's least rows, so only a tail or a load on `BLOOMERY_PASS_ATTN=rows` writes them.
const PART_ROWS: usize = 64;

/// How a load's prompt pass is made: the rows a unit holds and the arm of its dense block, which says what a unit wider than
/// [`PASS_ROWS`] holds of the gate, up and SwiGLU rows. These are the counts asked for, the plan's; a load cuts the unit to
/// its context ([`PassShape::held`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PassShape {
    /// The rows a unit holds: 1 to [`PASS_ROWS_MAX`].
    pub rows: usize,
    /// The dense block's arm at the load.
    pub dense: DenseArm,
    /// What the products of a unit of [`TWIN_ROWS`] rows or more read of a low-bit matrix. Under
    /// [`PassWeights::Fp4`] the dense block runs a fused arm, under the two words that round one side alone the split
    /// launches.
    pub weights: PassWeights,
}

impl PassShape {
    /// [`PASS_ROWS`] rows a unit on the split launches over the file's values: the shape every load can run.
    pub const SPLIT: PassShape = PassShape {
        rows: PASS_ROWS,
        dense: DenseArm::Split,
        weights: PassWeights::File,
    };

    /// The shape a load of `inputs` serves with `BLOOMERY_PASS_WEIGHTS` unset and nothing of the load against NVFP4
    /// ([`PassShape::settled`]), a named `rows` or `dense` as given.
    pub fn served(
        inputs: &PlanInputs,
        rows: Option<usize>,
        dense: Option<DenseArm>,
    ) -> Result<PassShape, GpuError> {
        PassShape::served_over(inputs, None, rows, dense)
    }

    /// [`PassShape::served`] over the weights a load named.
    pub fn served_over(
        inputs: &PlanInputs,
        weights: Option<PassWeights>,
        rows: Option<usize>,
        dense: Option<DenseArm>,
    ) -> Result<PassShape, GpuError> {
        Ok(PassShape::settled(inputs, weights, (rows, dense), None)?.0)
    }

    /// The shape a load of `inputs` serves under `BLOOMERY_PASS_WEIGHTS`, `BLOOMERY_PASS_ROWS` and `BLOOMERY_PASS_MLP`
    /// (`weights`, `rows`, `dense`; `None` unset), and why unset weights are the file's, one word. `held` is what the load
    /// itself, past its description, has against NVFP4: host layers, no room.
    ///
    /// Unset weights are [`PassWeights::Fp4`] where the load can run it ([`twin_missing`]) and no site it would round is of a
    /// type finer than a prompt was scored at ([`finer_site`]), on a card with memory of its own ([`fused_unset`]), unless a named
    /// `dense` is [`DenseArm::Split`] or `held` says otherwise ([`PassWeights::settle`]).
    /// Unset `dense` is the fused launch over [`PassWeights::Fp4`] and, over the file's values, where the build and every
    /// dense block take it ([`fused_why_not`]) on such a card; else the split launches. Unset `rows` is [`PASS_ROWS_MAX`]
    /// beside a fused arm, which holds no gate and up rows of them, else [`PASS_ROWS`], as on an integrated card.
    ///
    /// Refused by name: a named word other than the file's the load cannot run ([`twin_missing`], one condition for the
    /// three, so that they compare on one load), and one beside the other arm.
    pub fn settled(
        inputs: &PlanInputs,
        weights: Option<PassWeights>,
        (rows, dense): (Option<usize>, Option<DenseArm>),
        held: Option<&'static str>,
    ) -> Result<(PassShape, Option<&'static str>), GpuError> {
        let on = LoadKind {
            fused: fused_why_not(inputs)?.is_none(),
            twin: twin_missing(inputs)?,
            finer: (inputs.model.tensors.iter()).any(|t| finer_site(t.role, &t.name, t.ty)),
            integrated: device_integrated()?,
        };
        PassShape::settled_on(on, weights, (rows, dense), held)
    }

    /// [`PassShape::settled`]'s rule on a load of kind `on`.
    fn settled_on(
        on: LoadKind,
        weights: Option<PassWeights>,
        (rows, dense): (Option<usize>, Option<DenseArm>),
        held: Option<&'static str>,
    ) -> Result<(PassShape, Option<&'static str>), GpuError> {
        let held = (on.twin.map(|(word, _)| word))
            .or(on.finer.then_some("fine-type"))
            .or((!fused_unset(on.integrated)).then_some("integrated-card"))
            .or((dense == Some(DenseArm::Split)).then_some("pass-mlp-split"))
            .or(held);
        let (weights, why) = PassWeights::settle(weights, held);
        if matches!(
            weights,
            PassWeights::Fp8 | PassWeights::Fp8Shared | PassWeights::Int8
        ) {
            return Err(shape(format!(
                "BLOOMERY_PASS_WEIGHTS={}: no prompt of this model leaves a low-bit matrix at the file's values for MXFP8 to \
                 stand in for; fp4 reads them all, file none",
                weights.as_str()
            )));
        }
        if weights == PassWeights::File {
            let shape_of = PassShape::served_on(on.fused, on.integrated, rows, dense);
            return Ok((shape_of, why));
        }
        if let Some((_, why)) = on.twin {
            return Err(shape(format!(
                "the prompt pass's low-bit weights as NVFP4 (BLOOMERY_PASS_WEIGHTS={}): {why}; file runs here",
                weights.as_str()
            )));
        }
        let own = if weights == PassWeights::Fp4 {
            DenseArm::Fused(BlockOrder::Rows)
        } else {
            DenseArm::Split
        };
        let dense = dense.unwrap_or(own);
        if (dense == DenseArm::Split) != (own == DenseArm::Split) {
            return Err(shape(format!(
                "BLOOMERY_PASS_WEIGHTS={} beside BLOOMERY_PASS_MLP={}: a dense block over NVFP4 weights and rows runs the \
                 fused launch, over either alone the split ones",
                weights.as_str(),
                dense.word()
            )));
        }
        let shape_of = PassShape {
            weights,
            ..PassShape::served_on(true, on.integrated, rows, Some(dense))
        };
        Ok((shape_of, why))
    }

    /// [`PassShape::settled`]'s rows and arm over the file's values, for a load whose dense blocks all take the fused launch
    /// or not (`fits`) on a card that is integrated or not.
    fn served_on(
        fits: bool,
        integrated: bool,
        rows: Option<usize>,
        dense: Option<DenseArm>,
    ) -> PassShape {
        let dense = dense.unwrap_or(if fits && fused_unset(integrated) {
            DenseArm::Fused(BlockOrder::Rows)
        } else {
            DenseArm::Split
        });
        let rows = rows.unwrap_or(match dense {
            DenseArm::Fused(_) if fused_unset(integrated) => PASS_ROWS_MAX,
            _ => PASS_ROWS,
        });
        PassShape {
            rows,
            dense,
            weights: PassWeights::File,
        }
    }

    /// What a pass of this shape holds with its unit cut to `most` rows: the asked shape's gate and up rows and partial
    /// rows, each capped at the unit's. The cut unit's counts are never above the asked shape's, so no context needs more
    /// than the reserve the plan counts for the asked shape.
    fn held(self, most: usize) -> Held {
        let rows = self.rows.min(most);
        Held {
            rows,
            ff_rows: self.ff_rows().min(rows),
            part_rows: self.part_rows().min(rows),
            weights: self.weights,
        }
    }

    /// The gate, up and SwiGLU rows held: the unit's, or the by-name and BF16 arms' alone where a wider unit's dense blocks
    /// run the fused launch, which writes none of them. They are the pass's widest rows. Over NVFP4 made on the card, a unit
    /// of fewer than [`TWIN_ROWS`] rows, which reads the file's values on those arms or the split launches, writes them.
    fn ff_rows(self) -> usize {
        // The units under a twin's rows are the by-name and BF16 arms' too.
        const { assert!(BY_NAME_COLS <= A16_COLS && A16_COLS <= TWIN_ROWS) };
        if self.weights == PassWeights::Fp4 {
            TWIN_ROWS
        } else if self.rows > PASS_ROWS && self.dense != DenseArm::Split {
            A16_COLS
        } else {
            self.rows
        }
    }

    /// The rows the attention's partial segments hold.
    fn part_rows(self) -> usize {
        if self.rows > PASS_ROWS {
            PART_ROWS
        } else {
            self.rows
        }
    }
}

/// What [`PassShape::settled`] reads of a load besides its levers.
#[derive(Clone, Copy, Debug)]
struct LoadKind {
    /// Whether its dense blocks run the fused launch over the file's values ([`fused_why_not`]).
    fused: bool,
    /// What it lacks for NVFP4 twins ([`twin_missing`]).
    twin: Option<(&'static str, &'static str)>,
    /// Whether a site NVFP4 would stand in for is of a finer type ([`finer_site`]).
    finer: bool,
    /// Whether its card is an integrated one.
    integrated: bool,
}

/// The rows a pass's buffers hold: its unit's, and of those the gate and up rows and the attention's partial rows
/// ([`PassShape::held`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Held {
    rows: usize,
    ff_rows: usize,
    part_rows: usize,
    /// What its long units read of a low-bit site ([`PassShape::weights`]): the twins held, and their rows.
    weights: PassWeights,
}

/// The rows and the SwiGLU rows the dense block's arm over the file's values holds of a pass of `(rows, ff_rows)`: beside
/// an NVFP4 twin those of the units under the twin's alone.
fn wide_held(weights: PassWeights, (rows, ff_rows): (usize, usize)) -> (usize, usize) {
    if weights.encodes() {
        (rows.min(TWIN_ROWS), ff_rows.min(TWIN_ROWS))
    } else {
        (rows, ff_rows)
    }
}

/// Whether an unset prompt-pass lever takes its fused arm on a card of this kind: one with its own memory does. An
/// integrated one (`CU_DEVICE_ATTRIBUTE_INTEGRATED`, GB10's unified memory) keeps the split launches, [`PASS_ROWS`] rows a
/// unit, the file's weights and split joins, no fused arm having been run on one. The one rule of the four words:
/// `BLOOMERY_PASS_WEIGHTS`, `BLOOMERY_PASS_MLP` and `BLOOMERY_PASS_ROWS` ([`PassShape::settled`]) and
/// `BLOOMERY_PASS_JOIN` ([`crate::body::set_prompt_arms`]).
pub(crate) const fn fused_unset(integrated: bool) -> bool {
    !integrated
}

/// Whether device 0 is an integrated card. A machine with one has no other device (GB10, Jetson), so it says the same of
/// whichever card a load picks.
fn device_integrated() -> Result<bool, GpuError> {
    bloomery_gpu::device_integrated(0)
}

/// Why the dense blocks of `inputs` cannot run their gate and up in one launch ([`DenseArm::Fused`]) on this build, one word:
/// no native FP4 product, a dense site that is not NVFP4, or a width the launch does not take. `None` where they can.
/// [`FfnWide`] reads the same off the loaded sites.
fn fused_why_not(inputs: &PlanInputs) -> Result<Option<&'static str>, GpuError> {
    let g = Geometry::of(inputs)?;
    Ok(if !bloomery_gpu::NATIVE_FP4 {
        Some("no-fp4-product")
    } else if !g.nvfp4_dense {
        Some("dense-not-nvfp4")
    } else if !Gemm32Kernels::gate_up_fused_takes(g.ff, BlockOrder::Rows) {
        Some("ff-width")
    } else {
        None
    })
}

/// What a load of `inputs` lacks for its long units to read its low-bit matrices as NVFP4 ([`PassWeights::Fp4`]), as one word
/// and in words: a native FP4 product, such a matrix, a type with a twin at every dense site that is not NVFP4
/// ([`Nvfp4Twin::takes`]), or a width the fused launch takes. `None` where it can.
fn twin_missing(inputs: &PlanInputs) -> Result<Option<(&'static str, &'static str)>, GpuError> {
    let g = Geometry::of(inputs)?;
    Ok(if !bloomery_gpu::NATIVE_FP4 {
        Some(("no-fp4-product", "this build has no native FP4 product"))
    } else if g.nvfp4_dense {
        Some(("dense-nvfp4", "the dense blocks are NVFP4 as they are"))
    } else if !g.twin_dense {
        Some((
            "dense-type",
            "a dense matrix is of a type with no NVFP4 twin",
        ))
    } else if !Gemm32Kernels::gate_up_fused_takes(g.ff, BlockOrder::Rows) {
        Some((
            "ff-width",
            "the fused gate and up does not take the dense blocks' width",
        ))
    } else {
        None
    })
}

/// Whether tensor `name` of `role` and type `ty` keeps an unset `BLOOMERY_PASS_WEIGHTS` on the file's values: a dense block's
/// matrix or an attention projection of a type [`finer_than_twin`] holds. A k or v projection of
/// Q8_0 does not: it has no twin, and a file of coarser matrices holds the two so.
fn finer_site(role: Role, name: &str, ty: GgmlType) -> bool {
    let is = |stems: &[&str]| stems.iter().any(|stem| name.ends_with(stem));
    let read = match role {
        Role::DenseFfn => true,
        Role::Attention if is(&[names::ATTN_K, names::ATTN_V]) => ty != GgmlType::Q8_0,
        Role::Attention => is(&[names::ATTN_Q, names::ATTN_GATE, names::ATTN_OUTPUT]),
        _ => false,
    };
    read && finer_than_twin(ty)
}

/// Why an unset `BLOOMERY_PASS_MLP` of a load of `inputs` runs `split`, one word; `None` where it runs `fused`: the device
/// kind ([`fused_unset`]) or what the dense blocks lack ([`fused_why_not`]).
pub fn dense_fallback(inputs: &PlanInputs) -> Result<Option<&'static str>, GpuError> {
    Ok(match fused_why_not(inputs)? {
        None if !fused_unset(device_integrated()?) => Some("integrated-card"),
        why => why,
    })
}

/// The widths the pass's buffers are made of, read off the description.
struct Geometry {
    hidden: usize,
    ff: usize,
    heads: usize,
    kv: usize,
    segments: usize,
    /// Whether every dense site is NVFP4: the fused launch's output columns are held only then.
    nvfp4_dense: bool,
    /// Whether every dense site is NVFP4 or of a type with an NVFP4 twin.
    twin_dense: bool,
    layers: usize,
}

impl Geometry {
    /// The widths of `inputs`' description. Refused by name: a layer that is not GQA or whose block
    /// is not dense, and attention layers of differing heads or dense blocks of differing widths.
    fn of(inputs: &PlanInputs) -> Result<Geometry, GpuError> {
        let spec = &inputs.spec;
        let (mut ff, mut heads, mut segments) = (None, None, 1);
        for (l, s) in spec.layers.iter().enumerate() {
            let Ffn::Dense { ff: f, .. } = &s.ffn else {
                return Err(shape(format!("layer {l}: {:?}, not a dense block", s.ffn)));
            };
            if *ff.get_or_insert(*f as usize) != *f as usize {
                return Err(shape(format!(
                    "layer {l}: a block of {f} values beside {ff:?}; the pass's rows hold one width"
                )));
            }
            let Mixer::Gqa(g) = &s.mixer else {
                return Err(shape(format!("layer {l}: {:?}, not GQA", s.mixer)));
            };
            let hk = (g.heads as usize, g.kv_heads as usize);
            if *heads.get_or_insert(hk) != hk {
                return Err(shape(format!(
                    "layer {l}: {hk:?} heads beside {heads:?}; the pass's attention holds one"
                )));
            }
            segments = segments.max(window_segments(g.window.unwrap_or(0) as usize));
        }
        let (heads, kv) = heads.ok_or_else(|| shape("a description of no layer"))?;
        let dense = || {
            (inputs.model.tensors.iter())
                .filter(|t| t.role == Role::DenseFfn)
                .map(|t| (t.ty, inputs.model.card_format(t)))
        };
        let nvfp4 = |format| format == Some(CardFormat::Nvfp4Planes);
        let twin = |ty, format| {
            format == Some(CardFormat::KQuant) && SiteTy::of_ggml(ty).is_some_and(Nvfp4Twin::takes)
        };
        Ok(Geometry {
            hidden: spec.hidden as usize,
            ff: ff.ok_or_else(|| shape("a description of no layer"))?,
            heads,
            kv,
            segments,
            nvfp4_dense: dense().all(|(_, format)| nvfp4(format)),
            twin_dense: dense().all(|(ty, format)| nvfp4(format) || twin(ty, format)),
            layers: spec.layers.len(),
        })
    }

    /// The device bytes the NVFP4 twins of a pass of `rows` rows a unit add, at most: the dense block's arm over its twin (a
    /// one-expert table, the gate and up's columns, the fused launch's or `ff_rows` 8-bit SwiGLU rows), two dense matrices'
    /// slots, three on the split launches, a slot for each of the q, output gate, k and v projections, and a frame and a peak
    /// for every site. 0 for a pass with no twin.
    fn twin_bytes(&self, held: Held) -> Result<u64, GpuError> {
        const SITES: usize = 8;
        if !held.weights.encodes() {
            return Ok(0);
        }
        let split = held.weights != PassWeights::Fp4;
        let (h, f, r) = (self.hidden, self.ff, held.rows as u64);
        let form = Forms {
            q128: false,
            q32: true,
            fp4: !split,
        };
        let out = if split {
            form.bytes(held.ff_rows as u64, f as u64)
        } else {
            r.checked_mul(gate_up_fp4_col_bytes(f as u64))
        };
        let slots = (2 + usize::from(split)) * twin_slot_bytes(h * f)
            + 2 * twin_slot_bytes(h * self.heads * HEAD)
            + 2 * twin_slot_bytes(h * self.kv * HEAD)
            + SITES * self.layers * 2 * size_of::<f32>();
        dense_route_bytes(r)
            .and_then(|n| n.checked_add(form.bytes(r, h as u64)?))
            .and_then(|n| n.checked_add(out?))
            .and_then(|n| n.checked_add(slots as u64))
            .ok_or_else(|| shape("the NVFP4 twins' bytes overflow"))
    }

    /// The device bytes the pass makes for what `held` holds, at most: the unit's rows and the
    /// dense block's, the attention's scratch with every activation form a site may read (the
    /// scratch holds those its sites read) and its gemv arm for walks of up to `rows` or
    /// `BY_NAME_COLS` rows, the by-name forms of the two input widths at four bytes a value for
    /// each column count `1 ..= BY_NAME_COLS` with the staging of the widest output, and the dense
    /// block's wide arm: its one-expert table and every form a site may read of the two input widths.
    fn bytes(&self, held: Held) -> Result<u64, GpuError> {
        let Held {
            rows,
            ff_rows,
            part_rows,
            weights,
        } = held;
        let every = Forms {
            q128: true,
            q32: true,
            fp4: bloomery_gpu::NATIVE_FP4,
        };
        let head128 = Head128Scratch {
            hidden: self.hidden as u64,
            query: (self.heads * HEAD) as u64,
            key_value: (self.kv * HEAD) as u64,
            heads: self.heads as u64,
            segments: self.segments as u64,
            input: every,
            output: every,
            gate: true,
        };
        let attention = head128
            .bytes_parts(rows as u64, part_rows as u64)
            .and_then(|n| n.checked_add(head128.narrow_bytes(rows.min(BY_NAME_COLS) as u64)?))
            .ok_or_else(|| shape("the attention scratch's bytes overflow"))?;
        let (h, f) = (self.hidden, self.ff);
        let words = 3 * rows * h + 3 * ff_rows * f + rows * h + 3 * rows + 1;
        let cols: usize = (1..=BY_NAME_COLS).sum();
        let by = (cols * (h + f) + 2 * f.max(h) * BY_NAME_COLS) * size_of::<f32>();
        // Beside an NVFP4 twin the wide arm on the file's values takes the units under the twin's.
        let (wide_rows, wide_ff) = wide_held(weights, (rows, ff_rows));
        let r = wide_rows as u64;
        // The wide arm's W4A16 BF16 stage (`FfnWide::stage_words`).
        let stage = FfnWide::stage_words(rows, (h, f)) * size_of::<f32>();
        // The fused gate and up launch's columns beside the split arm's forms, held where [`FfnWide::new`] makes them.
        let fused = if self.nvfp4_dense && Gemm32Kernels::gate_up_fused_takes(f, BlockOrder::Tiles)
        {
            r * gate_up_fp4_col_bytes(f as u64)
        } else {
            0
        };
        let wide = dense_route_bytes(r)
            .and_then(|n| n.checked_add(every.bytes(r, h as u64)?))
            .and_then(|n| n.checked_add(every.bytes(wide_ff as u64, f as u64)?))
            .and_then(|n| n.checked_add(stage as u64))
            .and_then(|n| n.checked_add(fused))
            .ok_or_else(|| shape("the wide dense block's bytes overflow"))?;
        let twin = self.twin_bytes(held)?;
        Ok(attention + wide + twin + (words * size_of::<f32>() + by) as u64)
    }
}

/// The device bytes of a pass made as `shape_of` says ([`attach_shaped`]), its rows uncut: the plan's prompt reserve
/// (`PlanInputs::with_prompt_reserve`), of 1 to [`PASS_ROWS_MAX`] rows a unit.
pub fn pass_bytes_of(inputs: &PlanInputs, shape_of: PassShape) -> Result<u64, GpuError> {
    if !(1..=PASS_ROWS_MAX).contains(&shape_of.rows) {
        return Err(shape(format!(
            "a pass of {} rows a unit; a unit holds 1 to {PASS_ROWS_MAX}",
            shape_of.rows
        )));
    }
    Geometry::of(inputs)?.bytes(shape_of.held(shape_of.rows))
}

/// The rows a unit of the pass of a load of `inputs` at `ctx` positions holds, made of at most `most` ([`PassShape::rows`]):
/// past [`PASS_ROWS`] `most` or the context, else `most`, or fewer where a layer's store keeps a shorter chunk (a window
/// layer's ring, the reach it takes back below its written end; a ring as long as its context, a plane) or the context is
/// shorter. [`attach_shaped`] reads this rule off the load's bindings (`Binding::chunk_rows`); this is
/// it before any load, for the record a serving run prints of the pass its load will make.
#[must_use]
pub fn unit_rows(inputs: &PlanInputs, most: usize, ctx: usize) -> usize {
    if most > PASS_ROWS {
        return most.min(ctx);
    }
    let positions = u64::try_from(ctx).unwrap_or(u64::MAX);
    let chunk = |window: Option<u32>| {
        let capacity = runtime::stores::Rows::Ring.count(window.map(u64::from), positions);
        match window.map(u64::from).filter(|_| capacity != positions) {
            Some(window) => runtime::stores::ring_cut_reach(capacity, window),
            None => positions,
        }
    };
    let least = inputs
        .spec
        .layers
        .iter()
        .map(|s| match &s.mixer {
            Mixer::Gqa(g) => chunk(g.window),
            _ => u64::MAX,
        })
        .min()
        .unwrap_or(u64::MAX);
    most.min(least.min(positions) as usize)
}

/// The pass's buffers: a unit's rows, the dense block's sites by name at [`BY_NAME_COLS`]
/// columns, and the ids' host stage.
pub struct Pass {
    pub(crate) rows: usize,
    /// The gate, up and SwiGLU rows the buffers hold ([`Held::ff_rows`]).
    pub(crate) ff_rows: usize,
    pub(crate) b: Bufs,
    pub(crate) by: ByName,
    pub(crate) wide: FfnWide,
    /// The dense block's arm for units of [`TWIN_ROWS`] rows or more over the NVFP4 twin of its low-bit sites
    /// ([`PassShape::weights`]); `wide` then holds the rows of the shorter ones alone.
    pub(crate) twin: Option<FfnWide>,
    pub(crate) ids_h: Vec<u32>,
    /// The words of a pass of several slots' rows, where the plan reserved such passes
    /// ([`crate::slots::price_slots`]).
    pub(crate) slots: Option<SlotWords>,
    shape: PassShape,
    planned: u64,
}

impl Pass {
    /// The rows a unit holds.
    #[must_use]
    pub fn rows(&self) -> usize {
        self.rows
    }
    /// How the pass was asked for, its rows cut to the load's.
    #[must_use]
    pub fn shape(&self) -> PassShape {
        self.shape
    }
    /// The device bytes the pass holds, of the plan's prompt reserve.
    #[must_use]
    pub fn bytes(&self) -> usize {
        self.b.bytes()
            + self.b.attention.twin_bytes()
            + self.by.bytes()
            + self.arms().map(FfnWide::bytes).sum::<usize>()
    }
    fn arms(&self) -> impl Iterator<Item = &FfnWide> {
        [Some(&self.wide), self.twin.as_ref()].into_iter().flatten()
    }
    /// The dense block's wide arms: the file's values', then the NVFP4 twin's where the pass holds one.
    pub(crate) fn arms_mut(&mut self) -> impl Iterator<Item = &mut FfnWide> {
        [Some(&mut self.wide), self.twin.as_mut()]
            .into_iter()
            .flatten()
    }
    /// The dense block's wide arm the pass's longest units take.
    pub(crate) fn long(&self) -> &FfnWide {
        self.twin.as_ref().unwrap_or(&self.wide)
    }
    /// The device bytes of the words of several slots' rows, of the plan's slot reserve; 0 on a load
    /// that runs no such pass.
    #[must_use]
    pub fn slot_words_bytes(&self) -> usize {
        self.slots.as_ref().map_or(0, SlotWords::bytes)
    }
    /// The bytes counted for what the pass holds, before the first buffer.
    #[must_use]
    pub fn planned(&self) -> u64 {
        self.planned
    }
}

/// Make the load's prompt pass over `inputs`' description as `shape_of` says, its dense block starting at the shape's arm,
/// the buffers counted against the plan's reserve (`PlanInputs::prompt_reserve`) before the first is made and after. The
/// unit is cut to the load's context, and to the least chunk a layer's ring keeps where it is no wider than [`PASS_ROWS`].
/// Refused by name: a second pass on one load, a description whose widths the load's do not match, a reserve the pass does
/// not fit, rows outside 1 to [`PASS_ROWS_MAX`], a unit wider than [`PASS_ROWS`] on a load with host layers (their page holds
/// [`PASS_ROWS`]), and an arm the load cannot run.
pub fn attach_shaped(
    m: &mut GlimmerModel,
    inputs: &PlanInputs,
    shape_of: PassShape,
) -> Result<(), GpuError> {
    const WHAT_A: &str = "glimmer::pass::attach_shaped";
    const PARTS: &str = "a unit's rows, the dense block's rows, the attention scratch, the by-name forms, the \
         dense block's wide arm and the NVFP4 twins";
    let (gpu, w, body) = m.body_parts(WHAT_A)?;
    if body.pass.is_some() {
        return Err(shape("a second prompt pass on one load"));
    }
    let g = Geometry::of(inputs)?;
    if g.hidden != body.hidden || g.ff != body.ff {
        return Err(shape(format!(
            "a pass of width {}/{} on a load of {}/{}",
            g.hidden, g.ff, body.hidden, body.ff
        )));
    }
    if !(1..=PASS_ROWS_MAX).contains(&shape_of.rows) {
        return Err(shape(format!(
            "a pass of {} rows a unit; a unit holds 1 to {PASS_ROWS_MAX}",
            shape_of.rows
        )));
    }
    if shape_of.rows > PASS_ROWS && body.host.is_some() {
        return Err(shape(format!(
            "units of {} rows (BLOOMERY_PASS_ROWS) beside host layers, whose page holds {PASS_ROWS}",
            shape_of.rows
        )));
    }
    let weights = shape_of.weights;
    let twins = weights.encodes();
    if weights != PassWeights::File && body.host.is_some() {
        return Err(shape(format!(
            "BLOOMERY_PASS_WEIGHTS={} beside host layers: a streamed layer's matrices have no NVFP4 twin",
            weights.as_str()
        )));
    }
    let chunk = body
        .bindings
        .iter()
        .map(Binding::chunk_rows)
        .min()
        .unwrap_or(PASS_ROWS);
    // A unit wider than the common batch is attended in chunks; any other is one chunk of every layer.
    let most = if shape_of.rows > PASS_ROWS {
        shape_of.rows
    } else {
        shape_of.rows.min(chunk)
    };
    let held = shape_of.held(most.min(body.ctx));
    let shape_of = PassShape {
        rows: held.rows,
        ..shape_of
    };
    let rows = held.rows;
    let planned = g.bytes(held)?;
    // The plan's reserve against the count, before the first buffer is made: on a card with no
    // room the driver's own refusal would come first otherwise, and name no reserve. The check
    // after the buffers are made is the measured one.
    refuse_reserve_past(
        WHAT_A,
        "prompt pass buffers",
        inputs.prompt_reserve,
        planned,
        &format!("{PARTS}, as pass_bytes_of counts them before the first is made"),
    )?;
    let sites = body
        .layers
        .iter()
        .flat_map(|l| l.sites.iter())
        .map(String::as_str);
    let ff_rows = held.ff_rows;
    let mut pass = Pass {
        rows,
        ff_rows,
        b: Bufs::shaped(
            gpu,
            &body.bindings,
            (rows, ff_rows, held.part_rows),
            (body.hidden, body.ff),
            twins.then_some(w),
        )?,
        by: ByName::for_sites(gpu, w, sites, BY_NAME_COLS)?,
        wide: FfnWide::new(
            gpu,
            w,
            &body.layers,
            wide_held(weights, (rows, ff_rows)),
            (body.hidden, body.ff),
        )?,
        twin: twins
            .then(|| {
                let ff_rows = if weights == PassWeights::Fp4 {
                    0
                } else {
                    ff_rows
                };
                let dims = (body.hidden, body.ff);
                FfnWide::over_twin(gpu, w, &body.layers, (rows, ff_rows), dims)
            })
            .transpose()?,
        ids_h: vec![0; rows],
        slots: SlotWords::reserved(gpu, inputs, body.slots_planned)?,
        shape: shape_of,
        planned,
    };
    if weights == PassWeights::Fp4Rows {
        pass.wide.read_as_fp4(gpu)?;
        pass.b.attention.read_as_fp4(gpu)?;
    }
    refuse_reserve_past(
        WHAT_A,
        "prompt pass buffers",
        inputs.prompt_reserve,
        pass.bytes() as u64,
        PARTS,
    )?;
    body.pass = Some(pass);
    crate::body::set_pass_dense(m, shape_of.dense)
}

/// The prompt `ids` from the model's position as units of the pass's rows; the argmax after the
/// last. Refused by name before anything runs: no id, no pass on the load, an id past the
/// vocabulary (every id is checked before the first unit: a unit's rows reach the window rings
/// as it walks, and a call refused inside its third unit would leave the first two units' rows
/// written), and the run's own refusals (a position past the stores among them).
pub fn prompt(m: &mut GlimmerModel, ids: &[u32]) -> Result<u32, GpuError> {
    prompt_with(m, ids, None)
}

/// [`prompt`] with the draft taps' rows of the call's last `window` positions handed to `sink`
/// after each unit that holds any of them: the first position they hold, then one tapped row a
/// position ([`bloomery_gpu::draft_taps::DraftTaps::read_into`]). The stores and the argmax are [`prompt`]'s, bit for bit:
/// the taps copy rows the walk leaves as they are. Refused by name with no draft taps set
/// ([`crate::rows::set_draft_taps`]), as [`prompt`] refuses.
pub fn prompt_tapped(
    m: &mut GlimmerModel,
    ids: &[u32],
    window: usize,
    sink: &mut TapRowsSink<'_>,
) -> Result<u32, GpuError> {
    refuse_untapped(m)?;
    prompt_with(m, ids, Some((window, TapsTo::Host(sink))))
}

/// [`prompt_tapped`] with a unit's rows handed over in one piece where they lie on the card, behind the
/// unit's walk and with no wait for it: the next unit is launched while the card is still in this one.
/// `None`, nothing run, for a load whose host layers hand their rows over there.
pub fn prompt_on_card(
    m: &mut GlimmerModel,
    ids: &[u32],
    window: usize,
    sink: &mut CardTapsSink<'_>,
) -> Result<Option<u32>, GpuError> {
    if m.body(CALL)?.host.is_some() {
        return Ok(None);
    }
    refuse_untapped(m)?;
    prompt_with(m, ids, Some((window, TapsTo::Card(sink)))).map(Some)
}

/// Refused by name with no draft taps set ([`crate::rows::set_draft_taps`]).
fn refuse_untapped(m: &GlimmerModel) -> Result<(), GpuError> {
    match m.body(CALL)?.draft {
        Some(_) => Ok(()),
        None => Err(GpuError::State {
            what: CALL,
            missing: "the draft taps (rows::set_draft_taps)",
        }),
    }
}

/// Where a tapped prompt call's rows go.
enum TapsTo<'a, 's> {
    Host(&'a mut TapRowsSink<'s>),
    Card(&'a mut CardTapsSink<'s>),
}

/// [`prompt`], the taps' rows of the last `window` positions to the sink when one is given.
fn prompt_with(
    m: &mut GlimmerModel,
    ids: &[u32],
    mut tapped: Option<(usize, TapsTo<'_, '_>)>,
) -> Result<u32, GpuError> {
    let body = m.body(CALL)?;
    let rows = body.pass.as_ref().map(Pass::rows).ok_or(GpuError::State {
        what: CALL,
        missing: "the load's prompt pass (pass::attach_shaped)",
    })?;
    refuse_past_vocab(body.vocab, ids, "unit")?;
    let start = m.pos();
    let n = u32::try_from(ids.len()).map_err(|_| shape("a call past u32"))?;
    let call = PassCall::new(CALL, ids)?;
    let token = call.held(m, rows, |gpu, w, body, head, unit| {
        let Unit { ids, at, last } = unit;
        // Before the pass is taken out of the body: a refusal here leaves it there.
        body.run_host(gpu.stream(), ids, at, HostRows::Unit)?;
        let mut pass = body.pass.take().ok_or(GpuError::State {
            what: CALL,
            missing: "the load's prompt pass (pass::attach_shaped)",
        })?;
        upload_on(gpu.stream(), &mut pass, (ids, at))?;
        let r = walk_unit(
            gpu,
            w,
            body,
            &mut pass,
            (ids.len(), Of::Live(at)),
            last.then_some(head),
        );
        body.pass = Some(pass);
        r?;
        body.land_host(gpu.stream(), ids.len())?;
        let m = u32::try_from(ids.len()).map_err(|_| shape("a unit past u32"))?;
        body.at = body.at.max(at + m);
        if let Some((window, sink)) = tapped.as_mut() {
            // The window's first position, from the call's end: rows of this unit at or past it
            // go to the sink, the earlier ones are left.
            let from = (start + n).saturating_sub(u32::try_from(*window).unwrap_or(u32::MAX));
            let skip = from.saturating_sub(at).min(m);
            match sink {
                // [`PASS_ROWS`] rows a call, so the pinned read buffer and its host copy are the common batch's whatever the unit.
                TapsTo::Host(sink) => {
                    for (first, count) in chunks(skip as usize, m as usize, PASS_ROWS) {
                        let rows = body.read_taps(gpu, first, count)?;
                        (**sink)(at + first as u32, rows)?;
                    }
                }
                TapsTo::Card(sink) if skip < m => {
                    let taps = body.draft.as_mut().ok_or(GpuError::State {
                        what: CALL,
                        missing: "the draft taps of the unit's walk",
                    })?;
                    let taps = taps.on_card(gpu.stream(), m as usize)?;
                    (**sink)(at + skip, taps.past(skip as usize)?)?;
                }
                TapsTo::Card(_) => {}
            }
        }
        Ok(())
    })?;
    token.ok_or_else(|| shape("a prompt pass that read no token"))
}

/// The `(first, count)` of the chunks of at most `most` rows that cover `from .. to`.
fn chunks(from: usize, to: usize, most: usize) -> impl Iterator<Item = (usize, usize)> {
    (from..to)
        .step_by(most)
        .map(move |first| (first, (to - first).min(most)))
}

/// A unit's `ids` at positions `at ..` into the pass's id and position words: host work, never
/// inside a capture. The lookup reads the unit's ids and no word past them.
pub(crate) fn upload_on(
    stream: &CudaStream,
    p: &mut Pass,
    (ids, at): (&[u32], u32),
) -> Result<(), GpuError> {
    let (m, cap) = (ids.len(), p.rows);
    if m == 0 || m > cap {
        return Err(shape(format!(
            "a unit of {m} rows; the pass holds 1..={cap}"
        )));
    }
    p.ids_h[..m].copy_from_slice(ids);
    WindowMut::<u32>::of_mut(&mut p.b.s.ids, 0, m)?.copy_from_host(stream, &p.ids_h[..m])?;
    bloomery_gpu::write_u32_async(stream, &mut p.b.s.pos0, at)
}

/// Whose rows a walk's are.
pub(crate) enum Of<'a, 'p> {
    /// The live sequence's, at consecutive positions from this one.
    Live(u32),
    /// Several slots', each at its own positions ([`SlotWords`]): slot 0's are the live sequence's,
    /// every other range's the next of the parked ones.
    Slots(&'a [SlotRange], &'a mut [&'p mut Seq]),
}

/// The walk of a unit of `m` rows, the sequences' `of` says, over the ids [`upload_on`] staged: every layer,
/// the draft taps laid in where they are set (planned at `m` rows), and with a head its last
/// `head.m()` rows through it with the step's logit epilogue — the call's last row for a prompt,
/// every row for a verify ([`crate::rows`]). A unit takes the dense block's wide arm where
/// [`crate::body::rows_wide`] says, unless the rows are held to the step's ([`crate::body::set_rows_exact`]). Launches only: a capture
/// records it as an eager walk runs it.
pub(crate) fn walk_unit(
    gpu: &Gpu,
    w: &bloomery_gpu::weights::Weights,
    body: &mut GlimmerBody,
    p: &mut Pass,
    (m, of): (usize, Of<'_, '_>),
    head: Option<&mut bloomery_gpu::head::Head>,
) -> Result<(), GpuError> {
    let h = body.hidden;
    let exact = body.rows_exact || (body.slots_exact && matches!(of, Of::Slots(..)));
    let stream = gpu.stream();
    // The attention projections keep their own switch; at a verify's rows the served walk takes their W4A16 arm, the
    // twin the by-name gemv's columns.
    let arm = match p.twin.as_mut() {
        Some(twin) if m >= TWIN_ROWS => twin,
        _ => &mut p.wide,
    };
    let wide = !exact && arm.takes(m);
    p.b.attention.set_narrow(body.attn_narrow);
    p.b.attention.set_served(!exact);
    p.b.attention.set_wide_fp4(body.attn_fp4 && !exact);
    p.b.attention.set_tiles(body.attn_tiles);
    p.b.attention.set_twin(!exact);
    // Beside a twin the arm on the file's values may hold no fused launch: its shorter units run split.
    arm.set_arm(if arm.holds(body.dense) {
        body.dense
    } else {
        DenseArm::Split
    });
    p.b.attention.clear_joined();
    arm.clear_joined();
    let joins = body.join_fused && wide;
    if wide {
        arm.fill(gpu, m)?;
    } else if m > p.ff_rows {
        return Err(shape(format!(
            "a unit of {m} rows held to the step's arms (set_rows_exact) on a pass whose gate and up rows hold {}",
            p.ff_rows
        )));
    }
    let GlimmerBody {
        bindings,
        stores,
        k,
        rope,
        by_k,
        g32,
        q38,
        layers,
        ones,
        embed,
        hidden,
        ff,
        eps,
        taps,
        draft,
        host,
        ..
    } = body;
    if let Some(d) = draft.as_mut() {
        d.plan(m);
    }
    let fx = Fixed {
        gpu,
        w,
        bindings,
        k,
        rope,
        layers,
        by_k,
        g32,
        q38,
        ones,
        embed,
        host: host.as_ref().map(crate::host::HostPart::page),
        eps: *eps,
        hidden: *hidden,
        ff: *ff,
        joins,
    };
    let (at, stores, words) = match of {
        Of::Live(at) => (at, Stores::One(stores), None),
        Of::Slots(rows, parked) => {
            let words = p.slots.as_ref().ok_or_else(no_slot_words)?;
            let seqs = seq_caches(stores, parked, rows)?;
            (0, Stores::Seqs(seqs), Some(words.on_card()))
        }
    };
    let mut walk = Walk {
        m,
        at,
        stores,
        words,
        b: &mut p.b,
        by: &mut p.by,
        taps,
        draft: draft.as_mut(),
        wide: wide.then_some(arm),
    };
    fx.embed(&mut walk)?;
    if let Some(host) = host.as_mut() {
        host.walk(&fx, &mut walk)?;
    }
    fx.layers(&mut walk, None)?;
    drop(walk);
    if let Some(head) = head {
        let hm = head.m();
        if hm > m {
            return Err(shape(format!("a head of {hm} rows over a unit of {m}")));
        }
        let rows = Window::<f32>::of(&p.b.s.x, (m - hm) * h * size_of::<f32>(), hm * h)?;
        head.input_mut().copy_from_device_raw(&rows, stream)?;
        head.set_served(!exact);
        head.enqueue_softcapped(gpu, w, body.epilogue)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Muse Glimmer 1.5's widths with the attention's partial segments of its full-attention layers.
    fn glimmer() -> Geometry {
        Geometry {
            hidden: 6656,
            ff: 19968,
            heads: 32,
            kv: 2,
            segments: window_segments(0).max(window_segments(2048)),
            nvfp4_dense: true,
            twin_dense: true,
            layers: 60,
        }
    }

    const SHAPES: [PassShape; 11] = [
        PassShape::SPLIT,
        PassShape {
            weights: PassWeights::Fp4Weights,
            ..PassShape::SPLIT
        },
        PassShape {
            rows: PASS_ROWS_MAX,
            weights: PassWeights::Fp4Weights,
            ..PassShape::SPLIT
        },
        PassShape {
            weights: PassWeights::Fp4Rows,
            ..PassShape::SPLIT
        },
        PassShape {
            rows: 512,
            dense: DenseArm::Fused(BlockOrder::Rows),
            ..PassShape::SPLIT
        },
        PassShape {
            rows: 512,
            dense: DenseArm::Fused(BlockOrder::Rows),
            weights: PassWeights::Fp4,
        },
        PassShape {
            rows: PASS_ROWS_MAX,
            dense: DenseArm::Fused(BlockOrder::Rows),
            weights: PassWeights::Fp4,
        },
        PassShape {
            rows: 1024,
            ..PassShape::SPLIT
        },
        PassShape {
            rows: 1024,
            dense: DenseArm::Fused(BlockOrder::Rows),
            ..PassShape::SPLIT
        },
        PassShape {
            rows: PASS_ROWS_MAX,
            ..PassShape::SPLIT
        },
        PassShape {
            rows: PASS_ROWS_MAX,
            dense: DenseArm::Fused(BlockOrder::Rows),
            ..PassShape::SPLIT
        },
    ];

    /// A unit cut to a context never needs more than the reserve the plan counts for the asked shape
    /// ([`pass_bytes_of`]): every context from 1 to past the widest unit.
    #[test]
    fn a_cut_unit_fits_the_reserve_of_the_asked_shape() {
        let g = glimmer();
        for shape_of in SHAPES {
            let reserve = g.bytes(shape_of.held(shape_of.rows)).expect("the reserve");
            for ctx in 1..=PASS_ROWS_MAX {
                let held = shape_of.held(ctx);
                assert_eq!(held.rows, shape_of.rows.min(ctx), "{shape_of:?} at {ctx}");
                let bytes = g.bytes(held).expect("the cut pass");
                assert!(
                    bytes <= reserve,
                    "{shape_of:?} at {ctx} positions holds {held:?}: {bytes} bytes, the reserve {reserve}"
                );
            }
        }
    }

    /// The fused gate and up launch's columns are counted where the dense sites are NVFP4, else not at all.
    #[test]
    fn the_fused_columns_are_counted_for_nvfp4_sites_alone() {
        let (nvfp4, other) = (
            glimmer(),
            Geometry {
                nvfp4_dense: false,
                ..glimmer()
            },
        );
        let held = PassShape::SPLIT.held(PASS_ROWS);
        let want = if Gemm32Kernels::gate_up_fused_takes(nvfp4.ff, BlockOrder::Tiles) {
            PASS_ROWS as u64 * gate_up_fp4_col_bytes(nvfp4.ff as u64)
        } else {
            0
        };
        assert_eq!(
            nvfp4.bytes(held).expect("nvfp4") - other.bytes(held).expect("other"),
            want
        );
    }

    /// The three unset words on each kind of card ([`fused_unset`]): an integrated one keeps the split launches, 512 rows and
    /// (in `set_prompt_arms`) split joins; a named word or count is taken as given on either.
    #[test]
    fn an_integrated_card_keeps_the_unset_words_as_they_were() {
        let fused = DenseArm::Fused(BlockOrder::Rows);
        let served =
            |fits, integrated, rows, dense| PassShape::served_on(fits, integrated, rows, dense);
        let shape = |rows, dense| PassShape {
            rows,
            dense,
            ..PassShape::SPLIT
        };
        assert_eq!(served(true, false, None, None), shape(PASS_ROWS_MAX, fused));
        assert_eq!(served(true, true, None, None), PassShape::SPLIT);
        assert_eq!(served(false, false, None, None), PassShape::SPLIT);
        assert_eq!(
            served(true, true, None, Some(fused)),
            shape(PASS_ROWS, fused)
        );
        assert_eq!(
            served(true, true, Some(PASS_ROWS_MAX), Some(fused)),
            shape(PASS_ROWS_MAX, fused)
        );
        assert!(fused_unset(false) && !fused_unset(true));
    }

    /// A low-bit GGUF's load on a card with memory of its own and the native FP4 product, which nothing holds from NVFP4.
    const LOW_BIT: LoadKind = LoadKind {
        fused: false,
        twin: None,
        finer: false,
        integrated: false,
    };

    /// The unset weights of a load ([`PassShape::settled`]): NVFP4 made on the card, the fused launch and the widest unit
    /// with it, where the load can run them; the file's values, the shape a load without the word made, and the one word why
    /// where it does not: each lack of the description, a finer type in the file, an integrated card, a named split launch,
    /// and what the seat holds against it, in that order. A named word is not settled: a lack refuses it, and a finer type
    /// does not.
    #[test]
    fn unset_weights_are_nvfp4_where_the_load_can_run_it() {
        let rows = DenseArm::Fused(BlockOrder::Rows);
        let unset = |on, dense, held| {
            PassShape::settled_on(on, None, (None, dense), held)
                .expect("an unset word is never refused")
        };
        let fp4 = PassShape {
            rows: PASS_ROWS_MAX,
            dense: rows,
            weights: PassWeights::Fp4,
        };
        assert_eq!(unset(LOW_BIT, None, None), (fp4, None));
        let tiles = DenseArm::Fused(BlockOrder::Tiles);
        assert_eq!(
            unset(LOW_BIT, Some(tiles), None),
            (
                PassShape {
                    dense: tiles,
                    ..fp4
                },
                None
            )
        );
        let lacks = |word| LoadKind {
            twin: Some((word, "in words")),
            ..LOW_BIT
        };
        for word in ["no-fp4-product", "dense-type", "ff-width"] {
            assert_eq!(
                unset(lacks(word), None, Some("no-room")),
                (PassShape::SPLIT, Some(word))
            );
        }
        let integrated = LoadKind {
            integrated: true,
            ..LOW_BIT
        };
        let finer = LoadKind {
            finer: true,
            ..LOW_BIT
        };
        let finer_beside = |on| LoadKind { finer: true, ..on };
        for (on, dense, held, why) in [
            (finer, None, Some("no-room"), "fine-type"),
            (finer_beside(integrated), None, None, "fine-type"),
            (finer_beside(lacks("dense-type")), None, None, "dense-type"),
            (integrated, None, None, "integrated-card"),
            (LOW_BIT, Some(DenseArm::Split), None, "pass-mlp-split"),
            (LOW_BIT, None, Some("host-layers"), "host-layers"),
            (LOW_BIT, None, Some("no-room"), "no-room"),
        ] {
            assert_eq!(unset(on, dense, held), (PassShape::SPLIT, Some(why)));
        }
        // NVFP4 as the file holds it: the fused launch and the widest unit, over the file's values.
        let nvfp4 = LoadKind {
            fused: true,
            ..lacks("dense-nvfp4")
        };
        let of_the_file = PassShape {
            weights: PassWeights::File,
            ..fp4
        };
        assert_eq!(unset(nvfp4, None, None), (of_the_file, Some("dense-nvfp4")));
        let named = |on, word| PassShape::settled_on(on, Some(word), (None, None), Some("no-room"));
        assert_eq!(
            named(LOW_BIT, PassWeights::Fp4).expect("fp4 where it runs"),
            (fp4, None)
        );
        assert_eq!(
            named(finer, PassWeights::Fp4).expect("fp4 named over a finer type"),
            (fp4, None)
        );
        assert_eq!(
            named(LOW_BIT, PassWeights::File).expect("file"),
            (PassShape::SPLIT, None)
        );
        let said = named(lacks("dense-type"), PassWeights::Fp4)
            .expect_err("a named word the load cannot run")
            .to_string();
        assert!(
            said.contains("BLOOMERY_PASS_WEIGHTS=fp4") && said.contains("in words"),
            "{said}"
        );
    }

    /// The sites whose type keeps unset weights on the file's values: a layer's eight matrices, at a type of more bytes a
    /// value than Q4_K. Not a k or v projection of Q8_0, as a low-bit file holds them, nor the norms, the embedding and the
    /// head beside them.
    #[test]
    fn a_site_finer_than_q4_k_keeps_the_files_values() {
        use GgmlType as T;
        let attention = |stem: &str, ty| finer_site(Role::Attention, &format!("blk.7.{stem}"), ty);
        let block = |stem: &str, ty| finer_site(Role::DenseFfn, &format!("blk.7.{stem}"), ty);
        for (ty, finer) in [
            (T::Q5_K, true),
            (T::Q6_K, true),
            (T::Q8_0, true),
            (T::BF16, true),
            (T::Q4_K, false),
            (T::IQ4_XS, false),
            (T::Q3_K, false),
            (T::IQ1_S, false),
            (T::Q2_0, false),
        ] {
            for stem in [names::ATTN_Q, names::ATTN_GATE, names::ATTN_OUTPUT] {
                assert_eq!(attention(stem, ty), finer, "{stem} {ty:?}");
            }
            for stem in [names::FFN_GATE, names::FFN_UP, names::FFN_DOWN] {
                assert_eq!(block(stem, ty), finer, "{stem} {ty:?}");
            }
            for stem in [names::ATTN_K, names::ATTN_V] {
                assert_eq!(attention(stem, ty), finer && ty != T::Q8_0, "{stem} {ty:?}");
            }
        }
        assert!(!attention(names::ATTN_Q_NORM, T::F32));
        assert!(!finer_site(Role::FfnNorm, "blk.7.ffn_norm.weight", T::F32));
        assert!(!finer_site(Role::Head, "output.weight", T::Q6_K));
        assert!(!finer_site(
            Role::TokenEmbedding,
            "token_embd.weight",
            T::BF16
        ));
    }

    /// The prompt reserve of unset weights is that of the word they settle on: held from NVFP4, to the byte what a load on
    /// the file's values plans; with the twins, their bytes in it and still under the pass they replace, whose split
    /// launches hold a whole unit's gate and up rows. So a card with room for the file's pass has it for the twins, a
    /// DFlash2 draft's taps apart, which follow the unit's rows.
    #[test]
    fn the_reserve_of_unset_weights_follows_the_word_they_settle_on() {
        let g = Geometry {
            nvfp4_dense: false,
            ..glimmer()
        };
        let reserve = |held| {
            let (shape_of, _) =
                PassShape::settled_on(LOW_BIT, None, (None, None), held).expect("unset");
            let held = shape_of.held(shape_of.rows);
            let bytes = g.bytes(held).expect("the pass");
            (bytes, g.twin_bytes(held).expect("the twins"))
        };
        let file = g
            .bytes(PassShape::SPLIT.held(PASS_ROWS))
            .expect("the pass over the file's values");
        assert_eq!(reserve(Some("no-room")), (file, 0));
        let (bytes, twins) = reserve(None);
        assert!(
            0 < twins && twins < bytes && bytes < file,
            "{bytes} bytes with twins of {twins}, {file} without"
        );
    }

    /// A pass over NVFP4 made on the card holds the gate, up and SwiGLU rows of its shorter units alone, whatever its
    /// unit, and its reserve counts the twins once: the same pass over the file's NVFP4 plus them, less what the arm on the
    /// file's values no longer holds.
    #[test]
    fn a_twin_pass_holds_the_short_units_rows_and_its_twins() {
        let g = glimmer();
        for rows in [PASS_ROWS, PASS_ROWS_MAX] {
            let twin = PassShape {
                rows,
                dense: DenseArm::Fused(BlockOrder::Rows),
                weights: PassWeights::Fp4,
            };
            let held = twin.held(rows);
            assert_eq!((held.ff_rows, held.weights), (TWIN_ROWS, PassWeights::Fp4));
            assert_eq!(twin.held(TWIN_ROWS / 2).ff_rows, TWIN_ROWS / 2);
            let short = Held {
                weights: PassWeights::File,
                ..held
            };
            let bytes = |h| g.bytes(h).expect("a pass's bytes");
            assert!(bytes(held) < bytes(short) + g.twin_bytes(held).expect("the twins"));
            assert!(bytes(held) > bytes(short));
        }
        let slots = 2 * twin_slot_bytes(6656 * 19968);
        assert_eq!(slots, 149_520_384);
        // The split launches of the arm that rounds the weights alone hold a third slot and a unit's 8-bit SwiGLU rows.
        let held = |weights| {
            let shape = PassShape {
                weights,
                ..PassShape::SPLIT
            };
            let held = shape.held(PASS_ROWS);
            assert_eq!(held.ff_rows, PASS_ROWS);
            held
        };
        let twin = |weights| g.twin_bytes(held(weights)).expect("the twins");
        assert_eq!(twin(PassWeights::Fp4Rows), 0);
        assert!(twin(PassWeights::Fp4Weights) > (slots * 3 / 2) as u64);
        let bytes = |weights| g.bytes(held(weights)).expect("a pass's bytes");
        assert_eq!(bytes(PassWeights::Fp4Rows), bytes(PassWeights::File));
    }

    #[test]
    fn a_tapped_unit_is_handed_over_a_batch_at_a_time() {
        let got: Vec<_> = chunks(3, 1030, PASS_ROWS).collect();
        assert_eq!(got, [(3, 512), (515, 512), (1027, 3)]);
        assert_eq!(chunks(5, 5, PASS_ROWS).count(), 0);
    }
}
