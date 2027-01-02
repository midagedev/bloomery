//! The 8-bit twins of a body's dense sites, by name: what a prompt unit of [`TWIN_ROWS`](super::TWIN_ROWS) rows or more
//! reads in place of a low-bit matrix whose own product is slower and whose NVFP4 twin moves the answers too far. All of
//! one [`TwinForm`], the load's: MXFP8 ([`Fp8Twin`]) or int8 ([`Int8Twin`]).
//!
//! A slot is written only when it holds another matrix than the one asked for ([`Twin8Sites::stand`]): a walk whose units
//! follow each other within a layer, with a slot for each matrix a layer reads, writes each once whatever the units; one
//! whose units each run every layer writes each once a unit, in a slot its sites share. The load lists the sites by slot,
//! and the slots' bytes follow from the list alone ([`TwinForm::slot_bytes`], [`TwinForm::once_bytes`]), which its plan
//! counts before it.

use super::fp8::{Fp8Planes, Fp8Twin};
use super::int8::{Int8Planes, Int8Twin, Outliers, ValueRows};
use crate::fault::FaultSink;
use crate::gemm::{GemmAct32, MmaForm};
use crate::hc_gated::Int8Down;
use crate::weights::{DevWeight, Weights};
use crate::{Gpu, GpuError};
use cuda_core::{CudaStream, DeviceBuffer};
use model::arch::qwen35moe::place::PromptTwin;
use model::placement::kernels::TwinForm;

/// A matrix a slot takes: the resident weight `name`, and the rows of the F32 weight `below`, where it names one, under its
/// own as one matrix (a hyper-connection's down and its inject).
#[derive(Clone, Copy, Debug)]
pub struct TwinOf<'a> {
    pub name: &'a str,
    pub below: Option<&'a str>,
}

impl<'a> From<&'a str> for TwinOf<'a> {
    fn from(name: &'a str) -> TwinOf<'a> {
        TwinOf { name, below: None }
    }
}

impl<'a> TwinOf<'a> {
    /// A matrix of a plan's list ([`PromptTwin`]).
    pub(crate) fn planned(m: &'a PromptTwin) -> TwinOf<'a> {
        TwinOf {
            name: &m.name,
            below: m.below.as_deref(),
        }
    }
}

/// One matrix that can stand in a slot.
struct Site {
    name: String,
    /// The F32 weight whose rows stand below its own ([`TwinOf`]), `rows` counting both.
    below: Option<String>,
    rows: usize,
    k: usize,
    slot: usize,
}

/// The slots, in the load's form.
#[allow(
    clippy::large_enum_variant,
    reason = "one value a load, which its launches read through a reference"
)]
enum Slots {
    Mxfp8(Fp8Twin),
    Int8(Int8Twin),
}

/// A site's planes, and for int8 ones the twin whose kernels multiply them.
pub(crate) enum Planes8<'a> {
    Mxfp8(Fp8Planes<'a>),
    Int8(&'a Int8Twin, Int8Planes<'a>),
}

/// Named sites' 8-bit planes, in slots they take turns in.
pub struct Twin8Sites {
    twin: Slots,
    sites: Vec<Site>,
    /// The site each slot was last written for; `None` before its first and behind a write that failed.
    held: Vec<Option<usize>>,
    writes: u64,
}

impl Twin8Sites {
    /// Whether the resident weight `w` has a twin of `form` on this build.
    #[must_use]
    pub fn takes(form: TwinForm, w: &DevWeight) -> bool {
        let takes = match w {
            DevWeight::KQuant { ty, .. } => form.takes(*ty),
            DevWeight::Bf16 { .. } => form.takes_values(),
            _ => false,
        };
        crate::NATIVE_FP4 && takes
    }

    /// A slot a list of `slots` in `form`, the resident matrices that take turns in it, as large as the largest of them;
    /// an empty list makes none. Load-time only. Refused by name: no matrix at all, one whose type has no twin
    /// ([`Twin8Sites::takes`]), a width of no whole super-blocks, one listed twice, rows below another matrix than one of
    /// BF16 values or of another width, and a build without the native products.
    pub fn new(
        gpu: &Gpu,
        w: &Weights,
        form: TwinForm,
        slots: &[Vec<TwinOf<'_>>],
    ) -> Result<Twin8Sites, GpuError> {
        const WHAT: &str = "Twin8Sites::new";
        let mut sites: Vec<Site> = Vec::new();
        let mut made: Vec<(usize, usize)> = Vec::new();
        for names in slots.iter().filter(|names| !names.is_empty()) {
            let (mut values, mut scales) = (0, 0);
            for &TwinOf { name, below } in names {
                let weight = w.resident(WHAT, name)?;
                let k = weight.k();
                let under = match below {
                    None => 0,
                    Some(low) => match (weight, w.resident(WHAT, low)?) {
                        (DevWeight::Bf16 { .. }, DevWeight::F32 { w, k: of }) if *of == k => {
                            w.rows()
                        }
                        (DevWeight::Bf16 { .. }, _) => {
                            let need = "F32 rows of the width of the BF16 matrix above them";
                            return Err(GpuError::tensor(WHAT, low, need));
                        }
                        _ => {
                            let need =
                                "BF16 values on the card, above the rows that stand below it";
                            return Err(GpuError::tensor(WHAT, name, need));
                        }
                    },
                };
                let rows = weight.rows() + under;
                if !Twin8Sites::takes(form, weight) {
                    return Err(GpuError::tensor(WHAT, name, "a type with an 8-bit twin"));
                }
                if rows == 0 || k == 0 || !k.is_multiple_of(256) {
                    return Err(GpuError::shape(
                        WHAT,
                        format!("{name}: {rows} rows of {k} values, not whole super-blocks of 256"),
                    ));
                }
                if sites.iter().any(|s| s.name == name) {
                    return Err(GpuError::shape(WHAT, format!("{name}: listed twice")));
                }
                values = values.max(rows * k);
                scales = scales.max(super::int8::scales(rows, k));
                sites.push(Site {
                    name: name.to_string(),
                    below: below.map(str::to_string),
                    rows,
                    k,
                    slot: made.len(),
                });
            }
            made.push((values, scales));
        }
        if sites.is_empty() {
            return Err(GpuError::shape(WHAT, "no site"));
        }
        let twin = match form {
            TwinForm::Mxfp8 => {
                let values: Vec<usize> = made.iter().map(|&(values, _)| values).collect();
                Slots::Mxfp8(Fp8Twin::new(gpu, &values)?)
            }
            TwinForm::Int8 => Slots::Int8(Int8Twin::new(gpu, &made)?),
        };
        Ok(Twin8Sites {
            twin,
            held: vec![None; made.len()],
            sites,
            writes: 0,
        })
    }

    /// The form of the sites' planes.
    #[must_use]
    pub fn form(&self) -> TwinForm {
        match self.twin {
            Slots::Mxfp8(_) => TwinForm::Mxfp8,
            Slots::Int8(_) => TwinForm::Int8,
        }
    }

    /// The form of its rows a site's product reads.
    #[must_use]
    pub(crate) fn rows_form(&self) -> MmaForm {
        match self.twin {
            Slots::Mxfp8(_) => MmaForm::Mxfp8,
            Slots::Int8(_) => MmaForm::Int8,
        }
    }

    fn at(&self, name: &str) -> Option<usize> {
        self.sites.iter().position(|s| s.name == name)
    }

    /// Whether `name` is one of the sites.
    #[must_use]
    pub fn holds(&self, name: &str) -> bool {
        self.at(name).is_some()
    }

    /// The sites, and the writes the slots have taken.
    #[must_use]
    pub fn counts(&self) -> (usize, u64) {
        (self.sites.len(), self.writes)
    }

    /// Device bytes of the slots and of what their form holds once beside them.
    #[must_use]
    pub fn bytes(&self) -> usize {
        match &self.twin {
            Slots::Mxfp8(t) => t.bytes(),
            Slots::Int8(t) => t.bytes(),
        }
    }

    /// The int8 blocks made since the last call of this and the outliers' among them ([`Outliers`]); `None` for none, and for
    /// MXFP8, whose scale covers 32 values. It waits for the card where there are any.
    pub fn take_outliers(&self, stream: &CudaStream) -> Result<Option<Outliers>, GpuError> {
        match &self.twin {
            Slots::Mxfp8(_) => Ok(None),
            Slots::Int8(t) => t.take_outliers(stream),
        }
    }

    /// Site `name`'s planes stand in its slot for the products enqueued next: a launch on the engine stream, one more for
    /// the rows below its own ([`TwinOf`]), and none where the slot was last written for it. No allocation, no wait.
    pub fn stand(&mut self, gpu: &Gpu, w: &Weights, name: &str) -> Result<(), GpuError> {
        const WHAT: &str = "Twin8Sites::stand";
        let at =
            (self.at(name)).ok_or_else(|| GpuError::tensor(WHAT, name, "a site with a slot"))?;
        let Site {
            rows,
            k,
            slot,
            ref below,
            ..
        } = self.sites[at];
        if self.held[slot] == Some(at) {
            return Ok(());
        }
        self.held[slot] = None;
        match (w.resident(WHAT, name)?, &mut self.twin) {
            (DevWeight::KQuant { ty, w, .. }, Slots::Mxfp8(t)) => {
                t.write(gpu, slot, (*ty, w), rows * k)?;
            }
            (DevWeight::KQuant { ty, w, .. }, Slots::Int8(t)) => {
                t.write(gpu, slot, (*ty, w), (rows, k))?;
            }
            (DevWeight::Bf16 { w: own, .. }, Slots::Int8(t)) => {
                let own = ValueRows::Bf16(own);
                match below {
                    None => t.write_values(gpu, slot, &[own])?,
                    Some(low) => {
                        let DevWeight::F32 { w: low, .. } = w.resident(WHAT, low)? else {
                            return Err(GpuError::tensor(WHAT, low, "F32 rows"));
                        };
                        t.write_values(gpu, slot, &[own, ValueRows::F32(low)])?;
                    }
                }
            }
            _ => return Err(GpuError::tensor(WHAT, name, "the file's blocks")),
        }
        self.held[slot] = Some(at);
        self.writes += 1;
        Ok(())
    }

    /// Site `name`'s planes, refused by name where its slot was last written for another.
    pub(crate) fn planes(&self, what: &'static str, name: &str) -> Result<Planes8<'_>, GpuError> {
        let at =
            (self.at(name)).ok_or_else(|| GpuError::tensor(what, name, "a site with a slot"))?;
        let Site { rows, k, slot, .. } = self.sites[at];
        if self.held[slot] != Some(at) {
            return Err(GpuError::shape(
                what,
                format!("{name}: its slot of the 8-bit twins was not written for it"),
            ));
        }
        Ok(match &self.twin {
            Slots::Mxfp8(t) => Planes8::Mxfp8(t.planes(slot, (rows, k))?),
            Slots::Int8(t) => Planes8::Int8(t, t.planes(slot, (rows, k))?),
        })
    }

    /// Site `name`'s int8 planes as a hyper-connection's down, its inject's rows below it
    /// ([`HcWideKernels::enqueue_mix`](crate::hc_gated::HcWideKernels::enqueue_mix)); refused by name where its slot was
    /// last written for another, and on MXFP8 twins.
    pub(crate) fn int8_down(
        &self,
        what: &'static str,
        name: &str,
    ) -> Result<Int8Down<'_>, GpuError> {
        match self.planes(what, name)? {
            Planes8::Int8(twin, planes) => Ok(Int8Down::new(twin, planes)),
            Planes8::Mxfp8(_) => Err(GpuError::state(what, "int8 twins")),
        }
    }

    /// The int8 form of the first `m` columns of the f32 rows `x` into `act`, by the twin's own launch
    /// ([`Int8Twin::columns`]); refused by name on MXFP8 twins, whose rows the 32-value kernels write.
    pub(crate) fn int8_columns(
        &self,
        stream: &CudaStream,
        (x, m): (&DeviceBuffer<f32>, usize),
        act: &mut GemmAct32,
        fault: FaultSink,
    ) -> Result<(), GpuError> {
        match &self.twin {
            Slots::Int8(t) => t.columns(stream, x, m, act, fault),
            Slots::Mxfp8(_) => Err(GpuError::state("Twin8Sites::int8_columns", "int8 twins")),
        }
    }
}

#[cfg(all(test, bloomery_nvfp4_mma))]
mod tests {
    use super::super::TWIN_ROWS;
    use super::super::tests::stack;
    use super::{Planes8, Twin8Sites, TwinOf};
    use crate::gemm::{Gemm32Kernels, GemmInput, GemmKernels, GemmRoute, Int8Host, MmaForm};
    use crate::kquant::Act;
    use crate::mxfp8_sel::{block_scale, e4m3_int};
    use crate::site::{self, DenseActs, Gated, GatedIo, Reads, SwigluRows, WideKernels};
    use crate::weights::{DevWeight, Weights};
    use crate::{DeviceTensor, Gpu, GpuError};
    use cuda_core::DeviceBuffer;
    use gguf::GgmlType;
    use model::placement::kernels::TwinForm;

    /// A unit's rows, no whole tiles of them.
    const COLS: usize = TWIN_ROWS + 2;
    const ROWS: usize = 256;
    const K: usize = 1280;
    const GATE: &str = "derived.gate";
    const UP: &str = "derived.up";
    const DOWN: &str = "derived.down";

    /// The first `n` values of MXFP8 planes.
    fn values(q: &[u32], e: &[u32], n: usize) -> Vec<f64> {
        (0..n)
            .map(|i| {
                let code = q[i / 4] >> (8 * (i % 4)) & 255;
                let scale = e[i / 128] >> (8 * (i / 32 % 4)) & 255;
                f64::from(e4m3_int(code)) * f64::from(block_scale(scale))
            })
            .collect()
    }

    /// The card and the kernels a product runs on, and the unit's one-expert table.
    struct Card {
        gpu: Gpu,
        gemm: GemmKernels,
        g32: Gemm32Kernels,
        route: GemmRoute,
    }

    impl Card {
        fn new() -> Result<Card, GpuError> {
            let gpu = Gpu::new()?;
            let gemm = GemmKernels::load(gpu.context())?;
            let g32 = Gemm32Kernels::load(gpu.context())?;
            let mut route = GemmRoute::new(gpu.stream(), COLS, 1)?;
            gemm.enqueue_route_dense(gpu.stream(), COLS, &mut route, gpu.unlabelled_sink())?;
            Ok(Card {
                gpu,
                gemm,
                g32,
                route,
            })
        }

        fn kernels(&self) -> WideKernels<'_> {
            WideKernels {
                gemm: &self.gemm,
                g32: Some(&self.g32),
            }
        }

        /// The forms of `x` every site of `names` reads through `r`.
        fn forms(
            &self,
            (r, names): (Reads<'_>, &[&str]),
            x: &DeviceBuffer<f32>,
            acts: &mut DenseActs,
        ) -> Result<(), GpuError> {
            let sink = self.gpu.unlabelled_sink();
            let k = self.kernels();
            site::resident_quantize(&self.gpu, &k, (r, names), (x, COLS), acts.out(), sink)
        }

        fn product(
            &self,
            r: Reads<'_>,
            name: &str,
            (x, acts): (&DeviceBuffer<f32>, &DenseActs),
        ) -> Result<Vec<f32>, GpuError> {
            let stream = self.gpu.stream();
            let mut y = DeviceBuffer::from_host(stream, &vec![f32::NAN; COLS * ROWS])?;
            let (k, x) = (self.kernels(), acts.input(x));
            site::resident_gemm(&self.gpu, &k, (r, name), &x, &self.route, COLS, &mut y)?;
            Ok(y.to_host_vec(stream)?)
        }
    }

    fn bits(y: &[f32]) -> Vec<u32> {
        y.iter().map(|v| v.to_bits()).collect()
    }

    /// The gate, the up and the down of a gated block, of type `ty`, each other values; the gate's first super-block is
    /// zeros.
    fn block(gpu: &Gpu, ty: GgmlType, bb: usize, d_at: &[usize]) -> Result<Weights, GpuError> {
        let (wide, down) = (ROWS * K / 256, ROWS);
        let (words, _) = stack(ty, bb, 2 * wide + down, d_at);
        let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let (gate, rest) = bytes.split_at(wide * bb);
        let (up, down) = rest.split_at(wide * bb);
        let mut w = Weights::default();
        for (name, of, k) in [(GATE, gate, K), (UP, up, K), (DOWN, down, 256)] {
            let mut of = of.to_vec();
            if name == GATE {
                for &at in d_at {
                    of[at..at + 2].fill(0);
                }
            }
            let mut words: Vec<u32> = (of.as_chunks::<4>().0.iter())
                .map(|&b| u32::from_le_bytes(b))
                .collect();
            words.resize(words.len().next_multiple_of(ROWS), 0);
            let held = DevWeight::KQuant {
                ty,
                w: DeviceTensor::upload(gpu.stream(), &words, ROWS, words.len() / ROWS)?,
                k,
            };
            w.insert_derived(name.to_string(), held)?;
        }
        Ok(w)
    }

    /// Every cell of `y` is the f64 dot of `name`'s MXFP8 planes with the MXFP8 form of its rows, to the f32 rounding of its
    /// `K` terms taken in any order, or of its int8 planes the rule's bits ([`Int8Host::cell`]), every fifth cell of them;
    /// `file`, the product at the file's values, is not.
    fn dots(
        card: &Card,
        (sites, name): (&Twin8Sites, &str),
        (x, acts): (&DeviceBuffer<f32>, &DenseActs),
        (y, file): (&[f32], &[f32]),
    ) -> Result<(), GpuError> {
        let stream = card.gpu.stream();
        let p = match sites.planes("the test", name)? {
            Planes8::Mxfp8(p) => p,
            Planes8::Int8(_, p) => {
                let p = Int8Host::of(stream, p, (x, COLS, &acts.q32))?;
                let (mut seen, mut apart) = (0, 0);
                for i in (0..COLS * ROWS).step_by(5) {
                    let (r, c) = (i % ROWS, i / ROWS);
                    let want = p.cell(r, c).to_bits();
                    assert_eq!(
                        y[i].to_bits(),
                        want,
                        "{name}, row {r} of column {c}: the planes' rule"
                    );
                    seen += 1;
                    apart += usize::from(file[i].to_bits() != want);
                }
                assert!(2 * apart > seen, "{name}: the file's values pass");
                return Ok(());
            }
        };
        let (q, e) = (
            p.dense().qs.buf().to_host_vec(stream)?,
            p.dense().e.buf().to_host_vec(stream)?,
        );
        let form = (acts.q32.form_of(MmaForm::Mxfp8, x, COLS)).expect("the form of the rows");
        let refused = form.refused.to_host_vec(stream)?;
        assert!(refused[..COLS].iter().all(|&r| r == 0), "a refused row");
        let rows = values(
            &form.words.to_host_vec(stream)?,
            &form.scales.to_host_vec(stream)?,
            COLS * K,
        );
        let w = values(&q, &e, ROWS * K);
        let mut apart = 0;
        for (c, x) in rows.as_chunks::<K>().0.iter().enumerate() {
            for (r, w) in w.as_chunks::<K>().0.iter().enumerate() {
                let terms = w.iter().zip(x).map(|(w, x)| w * x);
                let (want, size) =
                    terms.fold((0.0, 0.0), |(s, a): (f64, f64), t| (s + t, a + t.abs()));
                let bound = K as f64 * f64::from(f32::EPSILON) * size;
                let (got, file) = (f64::from(y[c * ROWS + r]), f64::from(file[c * ROWS + r]));
                assert!(
                    (got - want).abs() <= bound,
                    "{name}, row {r} of column {c}: {got:e}, the planes' {want:e} to {bound:e}"
                );
                apart += usize::from((file - want).abs() > bound);
            }
        }
        assert!(2 * apart > COLS * ROWS, "{name}: the file's values pass");
        Ok(())
    }

    /// A long unit's product at a site with 8-bit planes is those planes' dot with its rows' same form, by the owner every
    /// walk calls ([`site::resident_gemm`]), and a gated block's gate and up are the same products. Two matrices that take
    /// turns in a slot are each written once for the units that follow one another, and again behind the other; the one the
    /// slot no longer holds is refused by name. A block of zeros keeps its row on the tile. A unit under
    /// [`TWIN_ROWS`] rows, a load with no planes and a site the planes do not name read the file's values, the bits of the
    /// resident weight's own product. The slots' bytes are the ones a plan counts.
    ///
    /// Mutants: `site::write_forms` leaving the int8 form unwritten ("the int8 form of its rows"); [`Twin8Sites::stand`] returning for a slot that holds any site ("was not written for it", at the up), and
    /// writing at every call ("writes": 6, not 3); [`Reads::of_unit`] without its filter ("a short unit"); `Reads::src`
    /// without the twin ("the planes'", at the first cell); `round::LEAST` at 1 (row 0 of the gate, replayed over the f32
    /// rows).
    #[test]
    #[ignore = "needs a native FP4 card"]
    fn hw_a_long_unit_reads_its_sites_8_bit_planes() -> Result<(), GpuError> {
        let types: [(GgmlType, usize, &[usize]); 5] = [
            (GgmlType::IQ3_S, 110, &[0]),
            (GgmlType::IQ4_XS, 136, &[0]),
            (GgmlType::Q4_K, 144, &[0, 2]),
            (GgmlType::Q5_K, 176, &[0, 2]),
            (GgmlType::Q6_K, 210, &[208]),
        ];
        let card = Card::new()?;
        let (gpu, stream) = (&card.gpu, card.gpu.stream());
        let mut units = Vec::new();
        for step in [37, 101] {
            let x: Vec<f32> = (0..COLS * K)
                .map(|i| ((i * step % 257) as f32 - 128.0) / 64.0)
                .collect();
            units.push(DeviceBuffer::from_host(stream, &x)?);
        }
        let forms = [TwinForm::Mxfp8, TwinForm::Int8];
        for (form, (ty, bb, d_at)) in forms.into_iter().flat_map(|f| types.map(|t| (f, t))) {
            let w = block(gpu, ty, bb, d_at)?;
            let names = [GATE, UP];
            let mut shared = Twin8Sites::new(gpu, &w, form, &[names.map(TwinOf::from).to_vec()])?;
            let planned = form.slot_bytes([(ROWS as u64, K as u64); 2]) + form.once_bytes();
            assert_eq!(shared.bytes() as u64, planned);
            let alone = Reads::from(&w);
            let wants = site::resident_wants(alone, &names);
            let mut acts = DenseActs::new(stream, wants, (COLS, K), &[shared.rows_form()])?;

            let mut files = Vec::new();
            for x in &units {
                card.forms((alone, &names), x, &mut acts)?;
                files.push([GATE, UP].map(|name| card.product(alone, name, (x, &acts))));
            }
            let files: Vec<[Vec<f32>; 2]> = (files.into_iter())
                .map(|[gate, up]| Ok([gate?, up?]))
                .collect::<Result<_, GpuError>>()?;

            assert!(
                shared.planes("the test", GATE).is_err(),
                "before its first write"
            );
            for (turn, at) in [0, 1, 0].into_iter().enumerate() {
                let name = names[at];
                for (x, file) in units.iter().zip(&files) {
                    shared.stand(gpu, &w, name)?;
                    let long = Reads::of_unit(&w, Some(&shared), COLS);
                    card.forms((long, &[name]), x, &mut acts)?;
                    let y = card.product(long, name, (x, &acts))?;
                    dots(&card, (&shared, name), (x, &acts), (&y, &file[at]))?;
                    let other = names[1 - at];
                    let stale = card.product(long, other, (x, &acts));
                    let said = stale.expect_err("a slot of another site").to_string();
                    assert!(said.contains("was not written for it"), "{said}");

                    let short = Reads::of_unit(&w, Some(&shared), TWIN_ROWS - 1);
                    card.forms((short, &[name]), x, &mut acts)?;
                    let y = card.product(short, name, (x, &acts))?;
                    assert!(
                        bits(&y) == bits(&file[at]),
                        "{form:?} {ty:?} {name}: a short unit"
                    );
                }
                assert_eq!(
                    shared.counts(),
                    (2, turn as u64 + 1),
                    "{form:?} {ty:?}: writes"
                );
            }

            // The gated block, its gate and up a slot each and its down the file's.
            let mut own = Twin8Sites::new(gpu, &w, form, &[vec![GATE.into()], vec![UP.into()]])?;
            for name in names {
                own.stand(gpu, &w, name)?;
            }
            let long = Reads::of_unit(&w, Some(&own), COLS);
            let x = &units[0];
            card.forms((long, &names), x, &mut acts)?;
            let want = [
                card.product(long, GATE, (x, &acts))?,
                card.product(long, UP, (x, &acts))?,
            ];
            let blk = Gated {
                w: &w,
                route: &card.route,
                gate: long.site("the test", GATE)?,
                up: long.site("the test", UP)?,
                down: long.site("the test", DOWN)?,
                ff: ROWS,
                hidden: ROWS,
                rule: Act::SiluMul,
                input: GemmInput::PerSlot,
            };
            let wants = site::resident_wants(long, &[DOWN]);
            let mut ff = DenseActs::new(stream, wants, (COLS, ROWS), &[])?;
            let cells = || DeviceBuffer::from_host(stream, &vec![f32::NAN; COLS * ROWS]);
            let (mut gate, mut up, mut h, mut y) = (cells()?, cells()?, cells()?, cells()?);
            let io = GatedIo {
                x: &acts.input(x),
                gate: &mut gate,
                up: &mut up,
                rows: SwigluRows::held(ff.q128.as_mut(), Some(&mut ff.q32), Some(&mut h)),
                y: &mut y,
            };
            let sink = gpu.unlabelled_sink();
            site::gated(gpu, &card.kernels(), &blk, (COLS, COLS), io, sink)?;
            for (name, got, want) in [(GATE, &gate, &want[0]), (UP, &up, &want[1])] {
                let got = got.to_host_vec(stream)?;
                assert!(
                    bits(&got) == bits(want),
                    "{form:?} {ty:?} {name}: in a gated block"
                );
            }
            let y = y.to_host_vec(stream)?;
            assert!(
                y.iter().all(|v| v.is_finite()),
                "{form:?} {ty:?}: the block's rows"
            );
        }
        assert!(gpu.take_fault()?.is_none());
        let w = block(gpu, GgmlType::Q4_K, 144, &[0, 2])?;
        let gate = || vec![TwinOf::from(GATE)];
        for slots in [vec![], vec![vec![]], vec![gate(), gate()]] {
            assert!(
                Twin8Sites::new(gpu, &w, TwinForm::Int8, &slots).is_err(),
                "{slots:?}"
            );
        }
        Ok(())
    }

    /// A connection's down stands with its inject's rows below its own, both by the int8 rule on the file's values, and two
    /// downs take turns in a slot, each written as it stands and not again while it does. A unit of 127 rows reads the
    /// weights alone. Refused, each by the name of the matrix that is not what it has to be: BF16 values as MXFP8, rows of
    /// another width below a down, rows below a low-bit matrix; and a down whose slot was last written for the other.
    ///
    /// Mutants: the inject's rows written from row 0; its rows left out of the slot's size; a site's `held` left at the one
    /// before it; the rows named where the matrix above them is the low-bit one.
    #[test]
    #[ignore = "needs a native FP4 card"]
    fn hw_a_connections_down_stands_with_its_inject_below_it() -> Result<(), GpuError> {
        const DOWNS: [&str; 2] = ["derived.hc_down.0", "derived.hc_down.1"];
        const LOW: [&str; 2] = ["derived.hc_inject.0", "derived.hc_inject.1"];
        const NARROW: &str = "derived.hc_narrow";
        const DIMS: [usize; 2] = [6, 4];
        let card = Card::new()?;
        let gpu = &card.gpu;
        let stream = gpu.stream();
        // BF16 values as they are widened, so both tensors' are f32s a host holds.
        let values = |rows: usize, seed: usize| -> Vec<f32> {
            let bits = |i: usize| 0x3c00 + ((i * 2_971 + seed * 677) % 0x380) as u32;
            (0..rows * K)
                .map(|i| f32::from_bits((bits(i) | ((i as u32 & 1) << 15)) << 16))
                .collect()
        };
        let mut w = block(gpu, GgmlType::Q4_K, 144, &[0, 2])?;
        let mut want = Vec::new();
        for (at, (down, low)) in DOWNS.into_iter().zip(LOW).enumerate() {
            let (a, b) = (values(DIMS[0], at), values(DIMS[1], at + 5));
            let words: Vec<u32> = (a.as_chunks::<2>().0.iter())
                .map(|[lo, hi]| (lo.to_bits() >> 16) | (hi.to_bits() & 0xffff_0000))
                .collect();
            let words = DeviceTensor::upload(stream, &words, DIMS[0], K / 2)?;
            w.insert_derived(down.to_string(), DevWeight::Bf16 { w: words, k: K })?;
            let rows = DeviceTensor::upload(stream, &b, DIMS[1], K)?;
            w.insert_derived(low.to_string(), DevWeight::F32 { w: rows, k: K })?;
            want.push([a, b].concat());
        }
        let narrow = DeviceTensor::upload(stream, &vec![1.0f32; 4 * 256], 4, 256)?;
        w.insert_derived(NARROW.to_string(), DevWeight::F32 { w: narrow, k: 256 })?;
        let of = |name, below| TwinOf {
            name,
            below: Some(below),
        };
        let slots = [vec![of(DOWNS[0], LOW[0]), of(DOWNS[1], LOW[1])]];
        for (form, slots, named) in [
            (TwinForm::Mxfp8, slots.to_vec(), DOWNS[0]),
            (TwinForm::Int8, vec![vec![of(DOWNS[0], NARROW)]], NARROW),
            (TwinForm::Int8, vec![vec![of(GATE, LOW[0])]], GATE),
        ] {
            let got = Twin8Sites::new(gpu, &w, form, &slots).map(|_| ());
            assert!(
                matches!(&got, Err(GpuError::Tensor { name, .. }) if name == named),
                "{form:?} {slots:?}: {got:?}, want {named} refused"
            );
        }
        let mut sites = Twin8Sites::new(gpu, &w, TwinForm::Int8, &slots)?;
        let dims = (DIMS[0] + DIMS[1], K);
        let room = TwinForm::Int8.slot_bytes([(dims.0 as u64, K as u64)]);
        let once = TwinForm::Int8.once_bytes();
        assert_eq!(sites.bytes() as u64, room + once);
        for (m, held) in [(TWIN_ROWS - 1, false), (TWIN_ROWS, true)] {
            assert_eq!(Reads::of_unit(&w, Some(&sites), m).twins.is_some(), held);
        }
        for (turn, at) in [0, 0, 1, 1, 0].into_iter().enumerate() {
            sites.stand(gpu, &w, DOWNS[at])?;
            assert_eq!(sites.counts().1, [1, 1, 2, 2, 3][turn], "turn {turn}");
            assert!(sites.int8_down("the test", DOWNS[1 - at]).is_err());
            sites.int8_down("the test", DOWNS[at])?;
            let Planes8::Int8(_, planes) = sites.planes("the test", DOWNS[at])? else {
                panic!("int8 planes");
            };
            let host = Int8Host::over(stream, planes, (Vec::new(), Vec::new()))?;
            for (r, row) in want[at].as_chunks::<K>().0.iter().enumerate() {
                let (codes, scales) = Int8Host::rule(row)?;
                let rule = (codes.iter().enumerate())
                    .map(|(i, &q)| f64::from(q) * f64::from(scales[i / 256]));
                assert!(
                    host.row_values(r).into_iter().eq(rule),
                    "turn {turn}, row {r}"
                );
            }
        }
        Ok(())
    }
}
