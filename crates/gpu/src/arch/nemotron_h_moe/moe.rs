//! The MoE layer, the one layer kind the hybrid trunk does not hold. In
//! llama.cpp's order (`src/models/nemotron-h.cpp` at cd0a5b6a1,
//! `build_ffn_layer`:294-346, `build_moe_ffn` in llama-graph.cpp:2121-2490):
//!
//! 1. the layer's RMS norm of the residual row (`attn_norm`, :224) — the one
//!    row the router, the latent down and the shared expert all read
//!    (`inp_emb = inp_latent = cur`, :304-305);
//! 2. the router on the normed row (:311): the F32 `ffn_gate_inp` rows, the
//!    sigmoid, the selection bias for the pick, the top of the file, the
//!    unbiased scores renormalized and scaled ([`super::router`]);
//! 3. `ffn_latent_down` (Q8_0, `hidden → latent`, :307-309), where the file
//!    has a latent; a file without one (Lightning) has the experts act on
//!    the normed row itself;
//! 4. each kept expert on the latent: the up rows of its id (`latent → w`,
//!    the slots' one column), the squared ReLU, the down rows (`w → latent`)
//!    (llama-graph.cpp :2321, :2422-2430, :2435): IQ2_XXS stacks (Bolt) by
//!    `iq2_xxs_gemv_sel`, 32-value-block stacks (Lightning's Q5_0, Q5_1 and
//!    Q8_0) and NVFP4 stacks in their planes (Lightning's checkpoint folder) by
//!    the card leg's relu² form ([`Relu2Leg`]), both stacks of a layer one
//!    form ([`Form`]);
//! 5. the slots' downs times their weights, summed in slot order
//!    (:2451-2480);
//! 6. `ffn_latent_up` (Q8_0, `latent → hidden`, :332-334), where the file
//!    has a latent; without one the experts' sum is the hidden row;
//! 7. the shared expert on the normed row: up (IQ2_XXS, `hidden → 5376`), the
//!    squared ReLU, down (:336-341), each a one-expert `iq2_xxs_gemv_sel`; a
//!    file whose shared expert is Q8_0, NVFP4 or Q5_0 runs it as a dense site instead;
//! 8. `moe_out + shared` (:344), then the residual add (:243) — one three-input add,
//!    `(moe_out + shared) + residual`.
//!
//! The step enqueues the shared expert's chain (7) first, on a second stream beside the router
//! and the routed chain (2-6) where the layer's q8_1 forms are apart ([`moe_core`]); the output
//! add (8) waits for both.
//!
//! The expert count and width are the layer's own (its router's rows, its
//! stacks' shape), so one body runs every (count, width) pair of the file.

use super::router::{RouteOut, Routers};
use crate::arch::hybrid::{self, Acts, Cx, Names, Site};
use crate::card_leg::{LegShape, Relu2Bufs, Relu2Leg, Relu2Run, Relu2Stacks};
use crate::graph::Forked;
use crate::kquant::SelDown;
use crate::quant_sel::QuantSelKernels;
use crate::site::SiteTy;
use crate::weights::{DevWeight, Weights};
use crate::{Branch, DeviceTensor, GpuError};
use chain::arch::nemotron_h_moe::plan::MoePlan;
use cuda_core::{CudaStream, DeviceBuffer};
use gguf::{GgmlType, Split};
use model::arch::names::blk as layer_name;
use model::arch::nemotron_h_moe::hparams::Hparams;
use model::arch::nemotron_h_moe::names::{FFN_DOWN_EXPS, FFN_UP_EXPS};
use model::placement::{accepts, kernels};

/// The latent pair's site types: Q8_0 through the f32 gemv.
const LATENT_TYPES: &[SiteTy] = &[SiteTy::Q8_0];

/// The shared expert's site types: Q8_0 through the f32 gemv, NVFP4 through
/// the gemv or, at a width the q8_1 form does not take, the 32-value `_sel`
/// gemv ([`crate::site::reads_at`]), Q5_0 through its gemv on the q8 blocks of 32.
const SHARED_TYPES: &[SiteTy] = &[SiteTy::Q8_0, SiteTy::Nvfp4, SiteTy::Q5_0];

/// The shared expert's two projections: the IQ2_XXS stack the card's
/// one-expert sel reads (Bolt), or the dense sites its gemv reads (a file
/// whose shared expert is Q8_0, NVFP4 or Q5_0, Lightning and Cascade-3).
pub(super) enum Shared {
    /// The IQ2_XXS stacks, in the file's blocks.
    Sel { up: String, down: String },
    /// The dense sites ([`SHARED_TYPES`]).
    Site { up: Site, down: Site },
}

/// The form a layer's card experts run in: the routed up and down are one form.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Form {
    /// IQ2_XXS stacks, which `iq2_xxs_gemv_sel` reads.
    Iq2,
    /// Stacks of a type the relu² form runs ([`kernels::card_relu2_runs`]:
    /// Q5_0, Q5_1, Q8_0, IQ4_NL, NVFP4), which the card leg's relu² form
    /// ([`Relu2Leg`]) and the 32-value GEMM read.
    Sel32,
}

/// The form layer `l`'s routed stacks (`up`, `down`) in `file` take on the card: both IQ2_XXS, or
/// both of a type the relu² form runs. A stack absent from the file, of another type, or a pair of
/// two forms is refused by name.
fn form_of(
    file: &Split,
    l: usize,
    (up, down): (&str, &str),
    what: &'static str,
) -> Result<Form, GpuError> {
    let ty = |name: &str| {
        file.find(name)
            .map(|(_, t)| t.ty)
            .ok_or_else(|| GpuError::tensor(what, name, "a routed stack of the file"))
    };
    let (up, down) = (ty(up)?, ty(down)?);
    match (up, down) {
        (GgmlType::IQ2_XXS, GgmlType::IQ2_XXS) => Ok(Form::Iq2),
        (u, d) if kernels::card_relu2_runs(u) && kernels::card_relu2_runs(d) => Ok(Form::Sel32),
        (u, d) => Err(GpuError::shape(
            what,
            format!(
                "layer {l}: the routed up is {u:?} and the down {d:?}; the card runs a layer's \
                 two stacks as IQ2_XXS or as 32-value-block types (Q5_0, Q5_1, Q8_0, IQ4_NL) or \
                 NVFP4 planes, one form"
            ),
        )),
    }
}

/// The routed stacks of `hp`'s MoE layers in `file` that a whole-card load
/// lays out other than in the layout the relu² form's `_sel`s and the
/// 32-value GEMM read, uploaded again in it ([`accepts::relu2_relayout`]:
/// Q8_0's planes and Q5_1's packed codes as the file's blocks; Q5_0's packed
/// words stay). An IQ4_NL stack has no whole-card layout, so a whole-card
/// load of it is refused by name before this runs; a placed load takes the
/// plan's format. Load-time only.
pub(super) fn sel32_words(
    stream: &CudaStream,
    file: &Split,
    w: &mut Weights,
    hp: &Hparams,
) -> Result<(), GpuError> {
    for l in (0..hp.n_trunk).filter(|&l| hp.experts[l].is_some()) {
        for stem in [FFN_UP_EXPS, FFN_DOWN_EXPS] {
            let name = layer_name(l, stem);
            let Some((_, t)) = file.find(&name) else {
                continue;
            };
            if let Some(format) = accepts::relu2_relayout(t.ty) {
                w.relayout(stream, file, &name, format)?;
            }
        }
    }
    Ok(())
}

/// Whether `moe_in` pre-quantizes the normed hidden row into a 1-column
/// `Q8Blocks32` alongside writing `t.buf.xn`, so `up_exps` (and a Q5_0 shared
/// up) skip separate quantize launches.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Prequant {
    None,
    /// Written into `acts.blocks32_at(hidden)` (shared by Q5_0 shared up and Q5_0 routed up).
    Acts,
    /// Written into column 0 of `ms.relu2[i].act_x` (Q8_0 shared up + Q5_0 routed up).
    Buf,
}

/// One MoE layer's resident pieces.
pub(super) struct MoeLayer {
    pub(super) norm: String,
    /// The F32 router rows, `n_expert × hidden`.
    pub(super) router: String,
    /// The selection bias, `n_expert` values.
    pub(super) bias: String,
    /// One expert's values (`expert_feed_forward_length` at the layer).
    pub(super) ff: usize,
    /// The experts a token keeps (`expert_used_count` at the layer).
    pub(super) top_k: usize,
    /// The latent down and up, where the file has a latent.
    pub(super) latent_down: Option<Site>,
    pub(super) latent_up: Option<Site>,
    /// The experts the card holds of the layer: the router's count on a
    /// whole-card load, the plan's card segment on a placed one (a stack of
    /// `n_card` experts' rows, in the plan's order: slot `s` is the `s`-th
    /// expert the plan puts on the card).
    pub(super) n_card: usize,
    /// The stacks of those experts, in the file's blocks, and the form they
    /// run in; `None` where `n_card` is 0, which has no tensor.
    up_exps: Option<String>,
    down_exps: Option<String>,
    form: Option<Form>,
    /// Whether the relu² form's card experts are NVFP4 planes
    /// ([`kernels::card_planes_runs`] of the file's up type): the pass's
    /// 32-value GEMM forms hold the native FP4 columns beside them, where the
    /// build has them.
    fp4: bool,
    /// The shared expert's two projections.
    pub(super) shared: Shared,
    /// Whether `moe_in` fuses `rms_norm` + 1-col `q5_quantize_q8`.
    pub(super) prequant: Prequant,
    /// Whether the shared expert's chain may run on the branch stream beside the routed
    /// chain ([`moe_core`]): an IQ2_XXS stack whose q8_1 forms are apart, or a dense Q8_0/Q5_0
    /// site beside a latent-free `Sel32` routed leg whose scratch is disjoint.
    pub(super) fork: bool,
    pub(super) route: RouteOut,
}

/// The widths every MoE layer shares: the latent, the shared expert's, the
/// experts a token keeps and the file's `expert_weights_scale`.
#[derive(Clone, Copy)]
pub(super) struct MoeShape {
    /// The width the routed experts read and write: the latent the file's
    /// down projection makes, or the hidden row where the file has no
    /// latent.
    pub(super) width: usize,
    /// The experts a token keeps (`expert_used_count`).
    pub(super) top_k: usize,
    pub(super) shared_ff: usize,
    pub(super) scale: f32,
}

/// The kernels a MoE layer launches beyond the trunk's: the relu² form's
/// where a layer's card experts are 32-value stacks.
pub(super) struct MoeKernels {
    pub(super) routers: Routers,
    pub(super) iq: QuantSelKernels,
    pub(super) relu2: Option<Relu2Leg>,
}

impl MoeKernels {
    /// The relu² form's modules; a load that made none is refused by name.
    fn relu2(&self) -> Result<&Relu2Leg, GpuError> {
        self.relu2.as_ref().ok_or(GpuError::state(
            "nemotron_h_moe::MoeKernels",
            "the relu² form's modules (a load whose card holds no 32-value stack makes none)",
        ))
    }
}

/// The buffers a MoE layer runs over, m = 1.
pub(super) struct MoeScratch {
    /// The latent down's output, the experts' input.
    pub(super) lat: DeviceBuffer<f32>,
    /// The slots' up outputs, `top_k × w`.
    pub(super) up: DeviceBuffer<f32>,
    /// The slots' down outputs, `top_k × width`.
    pub(super) down: DeviceBuffer<f32>,
    /// The weighted sum of the slots, `width`.
    pub(super) moe: DeviceBuffer<f32>,
    /// The shared expert's up output, its relu², then its down.
    pub(super) sh_up: DeviceBuffer<f32>,
    pub(super) sh_relu: DeviceBuffer<f32>,
    pub(super) sh: DeviceBuffer<f32>,
    /// The one id of a one-expert stack (the shared expert's).
    pub(super) zero_id: DeviceBuffer<u32>,
    /// The relu² form's buffers for one token, one an expert width of the
    /// layers whose card experts are 32-value stacks.
    relu2: Vec<Relu2Bufs>,
}

impl MoeScratch {
    /// The scratch for `sh` over a `hidden`-value row, the widest expert
    /// width `ff`, and the relu² form's buffers for each width of `relu2`.
    /// Load-time only.
    pub(super) fn new(
        stream: &CudaStream,
        sh: MoeShape,
        (hidden, ff): (usize, usize),
        relu2: &[usize],
    ) -> Result<MoeScratch, GpuError> {
        let z = |n: usize| -> Result<DeviceBuffer<f32>, GpuError> {
            Ok(DeviceBuffer::zeroed(stream, n.max(1))?)
        };
        let width = sh.width;
        Ok(MoeScratch {
            lat: z(width)?,
            up: z(sh.top_k * ff)?,
            down: z(sh.top_k * width)?,
            moe: z(width)?,
            sh_up: z(sh.shared_ff)?,
            sh_relu: z(sh.shared_ff)?,
            sh: z(hidden)?,
            zero_id: DeviceBuffer::zeroed(stream, 1)?,
            relu2: relu2
                .iter()
                .map(|&ff| Relu2Bufs::new(stream, relu2_shape(sh, ff)))
                .collect::<Result<_, _>>()?,
        })
    }

    pub(super) fn bytes(&self) -> usize {
        [
            &self.lat,
            &self.up,
            &self.down,
            &self.moe,
            &self.sh_up,
            &self.sh_relu,
            &self.sh,
        ]
        .iter()
        .map(|b| b.num_bytes())
        .sum::<usize>()
            + self.zero_id.num_bytes()
            + self.relu2.iter().map(Relu2Bufs::bytes).sum::<usize>()
    }

    /// The rows a layer's card slots write ([`card_slots`]).
    pub(super) fn slots(&mut self) -> SlotBufs<'_> {
        SlotBufs {
            up: &mut self.up,
            down: &mut self.down,
            relu2: &mut self.relu2,
        }
    }

    /// The latent down's row, the experts' input on a file with a latent,
    /// beside the rows the card slots write.
    pub(super) fn lat_and_slots(&mut self) -> (&DeviceBuffer<f32>, SlotBufs<'_>) {
        let slots = SlotBufs {
            up: &mut self.up,
            down: &mut self.down,
            relu2: &mut self.relu2,
        };
        (&self.lat, slots)
    }
}

/// The rows a layer's card slots write ([`card_slots`]), borrowed apart from
/// the rest of [`MoeScratch`]: the IQ2_XXS slots' up and down rows, and the
/// relu² form's buffers.
pub(super) struct SlotBufs<'a> {
    up: &'a mut DeviceBuffer<f32>,
    down: &'a mut DeviceBuffer<f32>,
    relu2: &'a mut [Relu2Bufs],
}

/// The one-token shape of the relu² form over experts `ff` wide: `top_k`
/// slots of `width` values.
fn relu2_shape(sh: MoeShape, ff: usize) -> LegShape {
    LegShape {
        cap: 1,
        slots_per_col: sh.top_k,
        n: sh.width,
        ff,
    }
}

fn relu2_missing(ff: usize) -> GpuError {
    GpuError::shape(
        "nemotron_h_moe::MoeScratch",
        format!("no relu² buffers for experts {ff} wide"),
    )
}

/// The resident IQ2_XXS weight `name` of `rows` rows of `k` values, in the
/// file's blocks: its name; any other variant, type or shape is refused by
/// name as `what`'s.
fn iq2_xxs(
    w: &Weights,
    what: &'static str,
    name: &str,
    (rows, k): (usize, usize),
) -> Result<String, GpuError> {
    match w.resident(what, name)? {
        DevWeight::KQuant {
            ty: GgmlType::IQ2_XXS,
            w: t,
            k: got,
        } if t.rows() == rows && *got == k => Ok(name.to_string()),
        _ => Err(GpuError::shape(
            what,
            format!(
                "{name} is not an IQ2_XXS weight of {rows} rows of {k} values in the file's blocks"
            ),
        )),
    }
}

/// The resident stack `name` a launch reads.
pub(super) fn stack<'w>(
    w: &'w Weights,
    what: &'static str,
    name: &str,
) -> Result<&'w DeviceTensor<u32>, GpuError> {
    match w.resident(what, name)? {
        DevWeight::KQuant { w, .. } => Ok(w),
        _ => Err(GpuError::tensor(
            what,
            name,
            "a weight in the file's blocks",
        )),
    }
}

impl MoeLayer {
    /// Latent MoE layer `l` of `hp` as the chain planned it (`p`, whose names and counts the
    /// description read from the file's header) with `n_card` of its experts resident (the
    /// router's count for the whole card). A layer whose count no router instance is built for,
    /// whose top-k is not [`TOP_K`], whose kept weights are not renormalized or whose `n_card` is
    /// past its experts is refused by name. Load-time only.
    pub(super) fn load(
        names: &Names<'_>,
        p: &MoePlan,
        l: usize,
        hp: &Hparams,
        n_card: usize,
        stream: &CudaStream,
    ) -> Result<MoeLayer, GpuError> {
        let what = names.what;
        let (n, ff, top_k) = (p.n_expert, p.ff, p.top_k);
        let route = RouteOut::new(what, stream, n)?;
        hp.refuse_card_keeps(l, route.n_used())
            .map_err(|e| GpuError::shape(what, e))?;
        let (hidden, shf) = (hp.n_embd, hp.shared_ff);
        let width = hp.experts_width() as usize;
        if n_card > n {
            return Err(GpuError::shape(
                what,
                format!("layer {l}: {n_card} experts on the card of its {n}"),
            ));
        }
        let router = p.router.clone();
        let rows = names.w.f32_tensor(what, &router)?;
        if (rows.rows(), rows.cols()) != (n, hidden) {
            return Err(GpuError::shape(
                what,
                format!("{router} is not {n} f32 rows of {hidden} values"),
            ));
        }
        let w = names.w;
        // The latent pair, where the file has a latent.
        let (latent_down, latent_up) = match (hp.latent, &p.latent_down, &p.latent_up) {
            (Some(lat), Some(down), Some(up)) => (
                Some(names.site(down, (lat, hidden), LATENT_TYPES)?),
                Some(names.site(up, (hidden, lat), LATENT_TYPES)?),
            ),
            (None, None, None) => (None, None),
            _ => {
                return Err(GpuError::state(
                    what,
                    "the latent pair a plan read beside the file's own latent",
                ));
            }
        };
        // The shared expert: the IQ2_XXS stack the card's one-expert sel
        // reads, or the Q8_0 or NVFP4 sites its gemv reads.
        let shared = match names.file.find(&p.shared_up).map(|(_, t)| t.ty) {
            Some(GgmlType::IQ2_XXS) => Shared::Sel {
                up: iq2_xxs(w, what, &p.shared_up, (shf, hidden))?,
                down: iq2_xxs(w, what, &p.shared_down, (hidden, shf))?,
            },
            Some(GgmlType::Q8_0 | GgmlType::NVFP4 | GgmlType::Q5_0) => Shared::Site {
                up: names.site(&p.shared_up, (shf, hidden), SHARED_TYPES)?,
                down: names.site(&p.shared_down, (hidden, shf), SHARED_TYPES)?,
            },
            other => {
                return Err(GpuError::shape(
                    what,
                    format!(
                        "layer {l}: the shared expert is {other:?}, neither the iq2_xxs stack the \
                         card's sel reads nor the q8_0, nvfp4 or q5_0 site its gemv reads"
                    ),
                ));
            }
        };
        // The card's stacks, in the form their two types take; a layer with
        // no expert on the card holds none and reads no type.
        let form = (n_card > 0)
            .then(|| form_of(names.file, l, (&p.up_exps, &p.down_exps), what))
            .transpose()?;
        let (up_exps, down_exps) = match form {
            None => (None, None),
            Some(Form::Iq2) => (
                Some(iq2_xxs(w, what, &p.up_exps, (n_card * ff, width))?),
                Some(iq2_xxs(w, what, &p.down_exps, (n_card * width, ff))?),
            ),
            Some(Form::Sel32) => {
                let (up, down) = (&p.up_exps, &p.down_exps);
                let shape = LegShape {
                    cap: 1,
                    slots_per_col: top_k,
                    n: width,
                    ff,
                };
                Relu2Stacks::of(w, [up, down])?.check(n_card, shape)?;
                (Some(up.clone()), Some(down.clone()))
            }
        };
        let fp4 = form == Some(Form::Sel32)
            && names
                .file
                .find(&p.up_exps)
                .is_some_and(|(_, t)| kernels::card_planes_runs(t.ty));
        let up_is_q5_0 = form == Some(Form::Sel32)
            && names
                .file
                .find(&p.up_exps)
                .is_some_and(|(_, t)| t.ty == GgmlType::Q5_0);
        let shared_up_q5_0 = matches!(&shared, Shared::Site { up, .. } if up.ty == SiteTy::Q5_0);
        let prequant = if latent_down.is_none() && hidden <= crate::elem::RMS_NARROW_K {
            if shared_up_q5_0 {
                Prequant::Acts
            } else if up_is_q5_0 {
                Prequant::Buf
            } else {
                Prequant::None
            }
        } else {
            Prequant::None
        };
        let site_fork = matches!(
            &shared,
            Shared::Site { up, down }
                if matches!(up.ty, SiteTy::Q8_0 | SiteTy::Q5_0)
                    && matches!(down.ty, SiteTy::Q8_0 | SiteTy::Q5_0)
        ) && form == Some(Form::Sel32)
            && latent_down.is_none()
            && latent_up.is_none()
            && shf != hidden;
        let fork = (matches!(shared, Shared::Sel { .. })
            && forks_apart((width, ff, hidden, shf, hp.top_k_max())))
            || site_fork;
        let layer = MoeLayer {
            router,
            bias: names.planned_vector(&p.bias, n)?,
            ff,
            top_k,
            latent_down,
            latent_up,
            n_card,
            up_exps,
            down_exps,
            form,
            fp4,
            shared,
            prequant,
            fork,
            route,
            norm: names.planned_vector(&p.norm, hidden)?,
        };
        Ok(layer)
    }

    /// The q8_1 forms (values, columns) the layer's launches read: the
    /// experts' only where they are IQ2_XXS stacks (the relu² form quantizes
    /// into its own buffers).
    pub(super) fn forms(&self, hp: &Hparams) -> Vec<(usize, usize)> {
        let iq2_card = if self.form == Some(Form::Iq2) {
            self.n_card
        } else {
            0
        };
        forms_of(
            (iq2_card, self.shared_is_sel()),
            (
                hp.experts_width() as usize,
                self.ff,
                hp.n_embd,
                hp.shared_ff,
                hp.top_k_max(),
            ),
        )
    }

    /// Whether the shared expert is an IQ2_XXS stack the card's one-expert
    /// `_sel` launch reads (the q8_1 forms) rather than dense sites.
    pub(super) fn shared_is_sel(&self) -> bool {
        matches!(self.shared, Shared::Sel { .. })
    }

    /// The sites the layer's launches read: the latent pair, where the file
    /// has one, and the shared expert's dense sites.
    pub(super) fn sites(&self) -> Vec<&Site> {
        let mut sites = Vec::new();
        if let Some(s) = &self.latent_down {
            sites.push(s);
        }
        if let Some(s) = &self.latent_up {
            sites.push(s);
        }
        if let Shared::Site { up, down } = &self.shared {
            sites.push(up);
            sites.push(down);
        }
        sites
    }

    /// The routed up stack of the layer's card experts; a layer with none is
    /// refused by name.
    pub(super) fn up(&self) -> Result<&str, GpuError> {
        stack_name(&self.up_exps)
    }

    /// The routed down stack of the layer's card experts; a layer with none
    /// is refused by name.
    pub(super) fn down(&self) -> Result<&str, GpuError> {
        stack_name(&self.down_exps)
    }

    /// The form the layer's card experts run in; a layer with none is
    /// refused by name.
    pub(super) fn form(&self) -> Result<Form, GpuError> {
        self.form.ok_or_else(no_card_stack)
    }

    /// The width of the relu² form's buffers the layer runs in: its experts'
    /// where they are 32-value stacks on the card, else none.
    pub(super) fn relu2_ff(&self) -> Option<usize> {
        (self.form == Some(Form::Sel32)).then_some(self.ff)
    }

    /// Whether the layer's card experts in the relu² form are NVFP4 planes.
    pub(super) fn relu2_fp4(&self) -> bool {
        self.fp4
    }
}

/// Whether [`card_slots`] reads the column-0 pre-quantized activation that
/// [`moe_in`] prepared or quantizes `input` itself (e.g. after a latent
/// projection or on a placed shadow step).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum CardInput {
    /// Quantize `input` inside the routed leg.
    Quantize,
    /// Reuse the pre-quantized column 0 from `moe_in` when `m.prequant != Prequant::None`.
    Prequant,
}

/// Layer `l`'s card slots over the one token's experts' input `input`
/// (`width` values) at the places `sel` (an id below `m.n_card` a card
/// expert; a [`HOST`](crate::hybrid::HOST) place is left alone): each slot's
/// down rows, which [`card_down`] names. IQ2_XXS stacks: the input's q8_1, the
/// up `_sel` into `s.up`, the squared ReLU's q8_1, the down `_sel` into
/// `s.down`; 32-value stacks: the relu² form's four launches into its own
/// buffers. A layer with no card expert is refused by name. Asynchronous.
pub(super) fn card_slots(
    cx: &Cx<'_>,
    (k, sh): (&MoeKernels, MoeShape),
    (l, m): (usize, &MoeLayer),
    (input, sel): (&DeviceBuffer<f32>, &DeviceBuffer<u32>),
    (s, acts): (SlotBufs<'_>, &mut Acts),
    card_in: CardInput,
) -> Result<(), GpuError> {
    let (gpu, what) = (cx.gpu, cx.what);
    match m.form()? {
        Form::Iq2 => {
            let stream = gpu.stream();
            let fault = gpu.layer_sink(l)?;
            let act = acts.q8_1_at(what, sh.width, 1)?;
            gpu.enqueue_quantize_q8_1_layer(input, act, l)?;
            let up = SelDown {
                w: stack(cx.w, what, m.up()?)?,
                act,
                sel,
                n_slots: sh.top_k,
                rows_per_expert: m.ff,
            };
            k.iq.enqueue_gemv_sel_cols(stream, GgmlType::IQ2_XXS, &up, sh.top_k, fault, s.up)?;
            let act = acts.q8_1_at(what, m.ff, sh.top_k)?;
            gpu.enqueue_quantize_q8_1_layer_relu_sqr(s.up, act, l)?;
            let down = SelDown {
                w: stack(cx.w, what, m.down()?)?,
                act,
                sel,
                n_slots: sh.top_k,
                rows_per_expert: sh.width,
            };
            k.iq.enqueue_gemv_sel(stream, GgmlType::IQ2_XXS, &down, fault, s.down)
        }
        Form::Sel32 => {
            let stacks = Relu2Stacks::of(cx.w, [m.up()?, m.down()?])?;
            let run = Relu2Run {
                layer: l,
                stacks: &stacks,
                normed: input,
                m: 1,
                sel,
                n_card: m.n_card,
            };
            let bufs = s
                .relu2
                .iter_mut()
                .find(|b| b.shape().ff == m.ff)
                .ok_or_else(|| relu2_missing(m.ff))?;
            if card_in == CardInput::Prequant
                && m.prequant != Prequant::None
                && crate::imatrix::collector().is_none()
            {
                let ext = match m.prequant {
                    Prequant::Acts => acts.blocks32_ref(cx.sh.hidden),
                    Prequant::Buf | Prequant::None => None,
                };
                k.relu2()?.enqueue_prequant(gpu, bufs, &run, ext)
            } else {
                k.relu2()?.enqueue(gpu, bufs, &run, None)
            }
        }
    }
}

/// The down rows [`card_slots`] left for layer `m`'s slots, `width` a slot,
/// slot-major: `s.down` for IQ2_XXS stacks, the relu² form's own for
/// 32-value ones.
pub(super) fn card_down<'s>(
    m: &MoeLayer,
    s: &'s MoeScratch,
) -> Result<&'s DeviceBuffer<f32>, GpuError> {
    down_of(m, &s.down, &s.relu2)
}

/// [`card_down`] over the scratch's fields, so a caller can hold the sum's
/// buffer mutably beside it.
fn down_of<'s>(
    m: &MoeLayer,
    down: &'s DeviceBuffer<f32>,
    relu2: &'s [Relu2Bufs],
) -> Result<&'s DeviceBuffer<f32>, GpuError> {
    match m.form()? {
        Form::Iq2 => Ok(down),
        Form::Sel32 => relu2
            .iter()
            .find(|b| b.shape().ff == m.ff)
            .map(Relu2Bufs::down)
            .ok_or_else(|| relu2_missing(m.ff)),
    }
}

/// The q8_1 forms (values, columns) a MoE layer's launches read: the
/// experts' input and the slots' squared ReLU where the card holds IQ2_XXS
/// experts of the layer (`n_card` above 0), and the normed row and the shared
/// expert's where the shared expert is an IQ2_XXS stack (`shared_is_sel`).
/// A launch that reads no q8_1 form asks for none: the form's block is the
/// K-quant's 256 values, and a width no K-quant form takes (a file whose
/// sites are Q8_0 alone) would refuse the load for a form nothing reads.
///
/// The widths are the experts' (`width`, the latent the file's down
/// projection makes or the hidden row where it has none), the slots' squared
/// ReLU (`ff`), the normed row (`hidden`), the shared expert's
/// (`shared_ff`) and the experts a token keeps (`top_k`).
fn forms_of(
    (n_card, shared_is_sel): (usize, bool),
    (width, ff, hidden, shared_ff, top_k): (usize, usize, usize, usize, usize),
) -> Vec<(usize, usize)> {
    let mut forms = Vec::new();
    if n_card > 0 {
        forms.push((width, 1));
        forms.push((ff, top_k));
    }
    if shared_is_sel {
        forms.push((hidden, 1));
        forms.push((shared_ff, 1));
    }
    forms
}

/// Whether the shared expert's q8_1 forms and the routed chain's are different buffers, so the
/// two chains can run on two streams (`widths` as for [`forms_of`]). [`Acts`] keys a form by
/// `(values, columns)` alone: a file whose experts' width is the hidden or the shared width, or
/// whose slots' squared ReLU has the shared form's shape, has the chains write one buffer.
fn forks_apart(widths: (usize, usize, usize, usize, usize)) -> bool {
    let routed = forms_of((1, false), widths);
    let shared = forms_of((0, true), widths);
    !routed.iter().any(|form| shared.contains(form))
}

/// A card stack's name, or the refusal of a layer that holds no expert on
/// the card (a placed load's walks skip such a layer's card slots).
fn stack_name(name: &Option<String>) -> Result<&str, GpuError> {
    name.as_deref().ok_or_else(no_card_stack)
}

/// The refusal of a layer that holds no expert on the card.
fn no_card_stack() -> GpuError {
    GpuError::state(
        "nemotron_h_moe::MoeLayer",
        "a routed stack on the card (a layer with no card expert holds none)",
    )
}

/// `y = W · col` for the one-expert IQ2_XXS stack `name` of `rows` rows: the
/// shared expert's projections, each `iq2_xxs_gemv_sel` over the stack as its
/// expert 0, enqueued on `stream`.
#[allow(
    clippy::too_many_arguments,
    reason = "the launch's stack, activation, id and output, the stream it runs on and the layer it raises in"
)]
pub(super) fn one_expert(
    cx: &Cx<'_>,
    k: &MoeKernels,
    stream: &CudaStream,
    l: usize,
    name: &str,
    rows: usize,
    act: &crate::Q8Act,
    zero_id: &DeviceBuffer<u32>,
    y: &mut DeviceBuffer<f32>,
) -> Result<(), GpuError> {
    let a = SelDown {
        w: stack(cx.w, cx.what, name)?,
        act,
        sel: zero_id,
        n_slots: 1,
        rows_per_expert: rows,
    };
    k.iq.enqueue_gemv_sel(stream, GgmlType::IQ2_XXS, &a, cx.gpu.layer_sink(l)?, y)
}

/// A MoE layer's input side: the norm of `src` into `t.buf.xn` — the fused norm +
/// quantize where the shared expert is an IQ2_XXS stack, which leaves the row's `(hidden, 1)`
/// q8_1 form the shared up and the latent down read; a dense site's plain norm writes the row alone.
pub(super) fn moe_in(
    cx: &Cx<'_>,
    (l, m): (usize, &MoeLayer),
    (t, ms, acts): (&mut hybrid::Scratch, &mut MoeScratch, &mut Acts),
    src: &DeviceBuffer<f32>,
) -> Result<(), GpuError> {
    let gpu = cx.gpu;
    match &m.shared {
        Shared::Sel { .. } => gpu.fused().enqueue_norm_quant(
            gpu.stream(),
            src,
            cx.f32(&m.norm)?,
            cx.sh.eps,
            acts.q8_1_at(cx.what, cx.sh.hidden, 1)?,
            &mut t.buf.xn,
            gpu.layer_sink(l)?,
        ),
        Shared::Site { .. } => {
            hybrid::norm(cx, &m.norm, src, &mut t.buf.xn)?;
            if crate::imatrix::collector().is_none() {
                match m.prequant {
                    Prequant::Acts => {
                        let act = acts.blocks32_at(cx.what, cx.sh.hidden)?;
                        return gpu.q5().enqueue_quantize_q8(
                            gpu.stream(),
                            &t.buf.xn,
                            act,
                            gpu.layer_sink(l)?,
                        );
                    }
                    Prequant::Buf => {
                        let bufs = ms
                            .relu2
                            .iter_mut()
                            .find(|b| b.shape().ff == m.ff)
                            .ok_or_else(|| relu2_missing(m.ff))?;
                        return gpu.q5().enqueue_quantize_q8_cols(
                            gpu.stream(),
                            &t.buf.xn,
                            bufs.act_x_mut(),
                            1,
                            gpu.layer_sink(l)?,
                        );
                    }
                    Prequant::None => {}
                }
            }
            Ok(())
        }
    }
}

/// The shared expert's chain on the normed row, enqueued on `stream`: the up, the squared
/// ReLU (fused into the up gemv for Q8_0 or the down quantize for Q5_0 / IQ2_XXS) and the
/// down, into `s.sh`.
fn shared_chain(
    cx: &Cx<'_>,
    (k, sh): (&MoeKernels, MoeShape),
    (l, m): (usize, &MoeLayer),
    (t, s, acts): (&hybrid::Scratch, &mut MoeScratch, &mut Acts),
    stream: &CudaStream,
) -> Result<(), GpuError> {
    let (gpu, what) = (cx.gpu, cx.what);
    let hidden = cx.sh.hidden;
    match &m.shared {
        Shared::Sel { up, down } => {
            let act = acts.q8_1_at(what, hidden, 1)?;
            one_expert(
                cx,
                k,
                stream,
                l,
                up,
                sh.shared_ff,
                act,
                &s.zero_id,
                &mut s.sh_up,
            )?;
            let act = acts.q8_1_at(what, sh.shared_ff, 1)?;
            gpu.enqueue_quantize_q8_1_relu_sqr_on(stream, &s.sh_up, act, gpu.layer_sink(l)?)?;
            one_expert(cx, k, stream, l, down, hidden, act, &s.zero_id, &mut s.sh)
        }
        Shared::Site { up, down } => {
            let no_imatrix = crate::imatrix::collector().is_none();
            if no_imatrix && up.ty == SiteTy::Q8_0 {
                let (qs, d) = crate::site::q8_0_planes(cx.w, what, up.name())?;
                gpu.q8f32()
                    .enqueue_q8_0_gemv_relu_sqr(stream, qs, d, &t.buf.xn, &mut s.sh_relu)?;
                return down.project_on(stream, &cx.gqa(), acts, l, &s.sh_relu, &mut s.sh);
            }
            if no_imatrix && up.ty == SiteTy::Q5_0 && m.prequant == Prequant::Acts {
                let act_in = acts.blocks32_ref(hidden).ok_or_else(|| {
                    GpuError::state(what, "prequantized Q8Blocks32 for shared up")
                })?;
                crate::site::blocks32_gemv_on(
                    gpu,
                    stream,
                    (up.ty, cx.w, up.name()),
                    act_in,
                    &mut s.sh_up,
                )?;
                if down.ty == SiteTy::Q5_0 {
                    let act_dn = acts.blocks32_at(what, sh.shared_ff)?;
                    gpu.q5().enqueue_quantize_q8_relu_sqr(
                        stream,
                        &s.sh_up,
                        act_dn,
                        gpu.layer_sink(l)?,
                    )?;
                    return crate::site::blocks32_gemv_on(
                        gpu,
                        stream,
                        (down.ty, cx.w, down.name()),
                        act_dn,
                        &mut s.sh,
                    );
                }
                gpu.elem()
                    .enqueue_relu_sqr(stream, &s.sh_up, sh.shared_ff, &mut s.sh_relu)?;
                return down.project_on(stream, &cx.gqa(), acts, l, &s.sh_relu, &mut s.sh);
            }
            up.project_on(stream, &cx.gqa(), acts, l, &t.buf.xn, &mut s.sh_up)?;
            gpu.elem()
                .enqueue_relu_sqr(stream, &s.sh_up, sh.shared_ff, &mut s.sh_relu)?;
            down.project_on(stream, &cx.gqa(), acts, l, &s.sh_relu, &mut s.sh)
        }
    }
}

/// A MoE layer's middle: the shared expert's chain, the router, the latent down where the
/// file has a latent, the card's slots over the latent (or the normed row itself where the file
/// has no latent), their weighted sum, and the latent up into `t.buf.delta` — the layer's delta,
/// which [`moe_out`] reads back by the same match.
///
/// The shared expert's chain reads the norm's `(hidden, 1)` form and writes buffers and a form of
/// its own, so it shares nothing with the routed chain where the layer's forms are apart
/// (`m.fork`): it then runs on `branch`, forked right after the norm and joined before the output
/// add, beside the router and the experts. Elsewhere it runs on the main stream ahead of them:
/// [`Acts`] keys forms by `(k, m)` alone, and the experts' width may equal the hidden or the
/// shared width, making two chains' forms one buffer, which the chain's order then keeps whole.
pub(super) fn moe_core(
    cx: &Cx<'_>,
    (k, sh): (&MoeKernels, MoeShape),
    (l, m): (usize, &mut MoeLayer),
    (t, s, acts): (&mut hybrid::Scratch, &mut MoeScratch, &mut Acts),
    branch: &mut Branch,
) -> Result<(), GpuError> {
    let (gpu, what) = (cx.gpu, cx.what);
    let stream = gpu.stream();
    let fork = if m.fork { Some(branch.fork()?) } else { None };
    let side = fork.as_ref().map_or(stream, Forked::stream);
    if fork.is_some() {
        // Enqueue the small 32-block router on the main stream FIRST so it
        // dispatches immediately alongside shared_chain on `side` instead of
        // waiting behind shared_up's full-GPU grid.
        k.routers.enqueue(
            stream,
            cx.w.f32_tensor(what, &m.router)?,
            &t.buf.xn,
            cx.f32(&m.bias)?,
            sh.scale,
            &mut m.route,
            gpu.layer_sink(l)?,
        )?;
        shared_chain(cx, (k, sh), (l, &*m), (&*t, &mut *s, &mut *acts), side)?;
    } else {
        shared_chain(cx, (k, sh), (l, &*m), (&*t, &mut *s, &mut *acts), side)?;
        k.routers.enqueue(
            stream,
            cx.w.f32_tensor(what, &m.router)?,
            &t.buf.xn,
            cx.f32(&m.bias)?,
            sh.scale,
            &mut m.route,
            gpu.layer_sink(l)?,
        )?;
    }
    if let Some(site) = &m.latent_down {
        site.project(&cx.gqa(), acts, l, &t.buf.xn, &mut s.lat)?;
        let (lat, slots) = s.lat_and_slots();
        card_slots(
            cx,
            (k, sh),
            (l, &*m),
            (lat, m.route.ids()),
            (slots, acts),
            CardInput::Quantize,
        )?;
    } else {
        card_slots(
            cx,
            (k, sh),
            (l, &*m),
            (&t.buf.xn, m.route.ids()),
            (s.slots(), acts),
            CardInput::Prequant,
        )?;
    }
    if let Some(site) = &m.latent_up {
        let MoeScratch {
            down, relu2, moe, ..
        } = &mut *s;
        gpu.elem().enqueue_weighted_sum(
            stream,
            down_of(m, down, relu2)?,
            m.route.weights(),
            sh.width,
            sh.top_k as u32,
            1,
            moe,
        )?;
        site.project(&cx.gqa(), acts, l, &s.moe, &mut t.buf.delta)?;
    }
    if let Some(fork) = fork {
        fork.join()?;
    }
    Ok(())
}

/// A MoE layer's output side: [`layer_out`] of the latent up's delta and the shared expert's
/// down with the residual `src`, or — where the file has no latent — `weighted_sum_add2`
/// combining the routed down slots, the shared expert's down and the residual in one launch.
pub(super) fn moe_out(
    cx: &Cx<'_>,
    sh: MoeShape,
    m: &MoeLayer,
    (t, s): (&hybrid::Scratch, &MoeScratch),
    (src, dst): (&DeviceBuffer<f32>, &mut DeviceBuffer<f32>),
) -> Result<(), GpuError> {
    if m.latent_up.is_some() {
        layer_out(cx, (&t.buf.delta, &s.sh), src, dst)
    } else {
        cx.gpu.elem().enqueue_weighted_sum_add2(
            cx.gpu.stream(),
            card_down(m, s)?,
            m.route.weights(),
            (&s.sh, src),
            (sh.width, sh.top_k as u32),
            dst,
        )
    }
}

/// The layer's output row: `dst = (delta + sh) + src`, the routed delta plus the shared
/// expert's down, then the residual `src` — one launch, the bits of the add of `delta` and
/// `sh` followed by the residual add (a float sum commutes, so `src + (delta + sh)` is the
/// same value).
pub(super) fn layer_out(
    cx: &Cx<'_>,
    (delta, sh): (&DeviceBuffer<f32>, &DeviceBuffer<f32>),
    src: &DeviceBuffer<f32>,
    dst: &mut DeviceBuffer<f32>,
) -> Result<(), GpuError> {
    cx.gpu
        .elem()
        .enqueue_add3(cx.gpu.stream(), (delta, sh, src), cx.sh.hidden, dst)
}

/// One MoE layer's last routing, read back: the kept expert ids in rank
/// order, their weights, and every expert's unbiased score.
pub struct Routing {
    pub ids: Vec<u32>,
    pub weights: Vec<f32>,
    pub scores: Vec<f32>,
}

/// Layer `m`'s last routing (a gate's instrument; it synchronizes `stream`).
pub(super) fn routed(m: &MoeLayer, stream: &CudaStream) -> Result<Routing, GpuError> {
    Ok(Routing {
        ids: m.route.ids().to_host_vec(stream)?,
        weights: m.route.weights().to_host_vec(stream)?,
        scores: m.route.probs().to_host_vec(stream)?,
    })
}

#[cfg(test)]
mod tests {
    use super::{forks_apart, forms_of};

    /// A layer whose card holds no expert and whose shared expert is a
    /// dense site reads no q8_1 form: the K-quant's 256-value blocks are not
    /// allocated for it, so a width no K-quant form takes (a file whose
    /// sites are Q8_0 alone) does not refuse the load for a form nothing
    /// reads.
    #[test]
    fn a_layer_that_reads_no_q8_1_form_asks_for_none() {
        assert!(forms_of((0, false), (2688, 1856, 2688, 3712, 6)).is_empty());
    }

    /// A layer whose card holds experts asks for the experts' input and the
    /// slots' squared ReLU, and one whose shared expert is an IQ2_XXS stack
    /// asks for the normed row and the shared expert's.
    #[test]
    fn a_layer_asks_for_the_forms_its_launches_read() {
        assert_eq!(
            forms_of((240, true), (1024, 1536, 4096, 5376, 9)),
            vec![(1024, 1), (1536, 9), (4096, 1), (5376, 1)]
        );
        assert_eq!(
            forms_of((240, false), (1024, 1536, 4096, 5376, 9)),
            vec![(1024, 1), (1536, 9)]
        );
    }

    /// The shared expert's chain runs on a second stream only where its forms are not the routed
    /// chain's: Bolt's widths are apart; an experts' width equal to the hidden or to the shared
    /// width, or slots' squared ReLU form of the shared form's shape, makes one buffer of two.
    #[test]
    fn the_shared_chain_forks_only_over_forms_apart() {
        assert!(forks_apart((1024, 1536, 4096, 5376, 9)));
        assert!(!forks_apart((4096, 1536, 4096, 5376, 9)));
        assert!(!forks_apart((5376, 1536, 4096, 5376, 9)));
        assert!(!forks_apart((1024, 5376, 4096, 5376, 1)));
        assert!(!forks_apart((1024, 4096, 4096, 5376, 1)));
    }
}
