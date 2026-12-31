//! Dense sites a body reads joined, in the forms the file holds them: several tensors' rows as one
//! matrix (`y = [A; B; …] · x`, one launch over the rows of all where they are of one form), and
//! the quantized rows of `x` a block-quantized site reads.
//!
//! [`Joins::join`] makes the tensors one weight where they share a form and a width
//! ([`Weights::join_rows`]). Where the file holds them in several (an i-quant mix picks a type a
//! tensor), each run of parts of one form is one weight, and the joined name stands for the runs:
//! [`JoinedSites::enqueue_on`] launches each into its rows of the joined column, so a reader of
//! the output sees the one layout. `x` is quantized once for the runs of a form.
//!
//! [`JoinedSites`] launches up to [`BY_NAME_COLS`] rows in one launch where [`JoinedGemv`] walks
//! every run and by name ([`ByName`]) elsewhere, and more through the caller's one-expert route
//! table ([`WideSites`]), and holds the quantized rows they read. A
//! caller with rows of its own to lend ([`WideRows::cut`]) runs [`WideSites`] over those. A load whose sites read the f32 rows alone and whose joins are each one weight needs none
//! ([`JoinedSites::new`] is `None`): its sites are [`site::resident_gemv_cols_on`]'s.

use std::cell::RefCell;
use std::collections::BTreeMap;
use std::mem::discriminant;

use cuda_core::{CudaStream, DeviceBuffer};
use gguf::GgmlType;

use crate::gemm::{Gemm32Kernels, GemmKernels, GemmRoute};
use crate::host::bulk::Rooms;
use crate::joined_gemv::{JoinedGemv, JoinedGemvKernels};
use crate::site::{
    self, BY_NAME_COLS, ByName, ByNameKernels, Out, SiteTy, WideActs, WideForms, WideIn,
    WideKernels,
};
use crate::weights::{DevWeight, Weights};
use crate::{FaultSink, Gpu, GpuError};

const WHAT: &str = "joined sites";

/// The weights that hold a joined site's rows, in its row order, each with its first row there.
#[derive(Clone, Debug, PartialEq, Eq)]
struct Runs {
    rows: usize,
    parts: Vec<(String, usize)>,
}

/// The joined sites a load holds in more than one weight, by the joined name.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Joins(BTreeMap<String, Runs>);

/// The runs of equal neighbours in `forms`, as ranges.
fn runs_of<T: PartialEq>(forms: &[T]) -> Vec<std::ops::Range<usize>> {
    let mut runs: Vec<std::ops::Range<usize>> = Vec::new();
    for (i, f) in forms.iter().enumerate() {
        match runs.last_mut() {
            Some(r) if forms[r.start] == *f => r.end = i + 1,
            _ => runs.push(i..i + 1),
        }
    }
    runs
}

impl Joins {
    /// The rows of `parts` as the one site `joint` (a derived name): one weight of that name where
    /// the parts share a form and a width, else a weight a run of parts that do
    /// (`{joint}.{first part}`, a run of one part under its own name). Refused by name: no part, a
    /// part that is not resident, parts of several widths. Load-time only.
    pub fn join(
        &mut self,
        stream: &CudaStream,
        w: &mut Weights,
        parts: &[&str],
        joint: String,
    ) -> Result<(), GpuError> {
        let forms = parts
            .iter()
            .map(|p| {
                let r = w.resident(WHAT, p)?;
                let ty = match r {
                    DevWeight::KQuant { ty, .. } => Some(*ty),
                    _ => None,
                };
                Ok((discriminant(r), ty, r.k()))
            })
            .collect::<Result<Vec<(_, Option<GgmlType>, usize)>, GpuError>>()?;
        let Some(&(_, _, k)) = forms.first() else {
            return Err(GpuError::shape(WHAT, format!("{joint}: a join of no part")));
        };
        if let Some(i) = forms.iter().position(|f| f.2 != k) {
            return Err(GpuError::shape(
                WHAT,
                format!(
                    "{joint}: {} is {} values a row beside {k}: a joined site reads one row",
                    parts[i], forms[i].2
                ),
            ));
        }
        let runs = runs_of(&forms);
        if runs.len() == 1 {
            return w.join_rows(stream, parts, joint);
        }
        let mut held = Runs {
            rows: 0,
            parts: Vec::with_capacity(runs.len()),
        };
        for run in runs {
            let name = if run.len() == 1 {
                parts[run.start].to_owned()
            } else {
                let name = format!("{joint}.{}", run.start);
                w.join_rows(stream, &parts[run], name.clone())?;
                name
            };
            let rows = w.resident(WHAT, &name)?.rows();
            held.parts.push((name, held.rows));
            held.rows += rows;
        }
        self.0.insert(joint, held);
        Ok(())
    }

    /// These joins and `other`'s, of weights with other names (a trunk's and its draft's).
    #[must_use]
    pub fn and(mut self, other: Joins) -> Joins {
        self.0.extend(other.0);
        self
    }

    /// Whether `name` is a part of a joined site.
    fn holds_part(&self, name: &str) -> bool {
        self.0
            .values()
            .any(|r| r.parts.iter().any(|(n, _)| n == name))
    }
}

/// The q8 forms a wide product of a site of type `ty` reads: none for a site that reads the f32
/// rows.
fn q8_wide(ty: SiteTy) -> WideForms {
    let f = WideActs::wants(ty);
    WideForms::q8(f.q128, f.q32)
}

/// The dense sites of a load past [`BY_NAME_COLS`] rows, joined or whole: which quantized forms of
/// `x` they read, by row width, and the rows of the widest part.
#[derive(Clone, Debug, Default)]
pub struct WideSites {
    joins: Joins,
    forms: Vec<(usize, WideForms)>,
    part_rows: usize,
}

/// What a wide launch of [`WideSites`] writes beside its output.
pub struct WideRows {
    /// The forms of `x`, one unit a row width.
    acts: Vec<(usize, WideActs)>,
    /// A run's product before its copy into the joined columns.
    stage: Option<DeviceBuffer<f32>>,
}

impl WideRows {
    /// The rows of passes of up to `cap` rows over `sites`. Load-time only.
    fn new(stream: &CudaStream, sites: &WideSites, cap: usize) -> Result<WideRows, GpuError> {
        let acts = |&(k, f): &(usize, WideForms)| Ok((k, WideActs::new(stream, f, cap, k)?));
        let stage = sites.part_rows * cap;
        Ok(WideRows {
            acts: (sites.forms.iter().map(acts)).collect::<Result<_, GpuError>>()?,
            stage: (stage > 0)
                .then(|| DeviceBuffer::zeroed(stream, stage))
                .transpose()?,
        })
    }

    /// [`WideRows::new`]'s as views of `room`: one launch reads one width's forms, so the widths lie
    /// over the same bytes ([`WideSites::room_bytes`]).
    pub fn cut(room: &mut Rooms, sites: &WideSites, cap: usize) -> Result<WideRows, GpuError> {
        let stage = sites.part_rows * cap;
        let stage = (stage > 0).then(|| room.take(stage)).transpose()?;
        let (at, mut end) = (room.mark(), room.mark());
        let mut acts = Vec::with_capacity(sites.forms.len());
        for &(k, f) in &sites.forms {
            room.back_to(at);
            acts.push((k, WideActs::cut(room, f, cap, k)?));
            end = end.max(room.mark());
        }
        room.back_to(end);
        Ok(WideRows { acts, stage })
    }

    fn bytes(&self) -> usize {
        self.acts.iter().map(|(_, a)| a.bytes()).sum::<usize>()
            + self.stage.as_ref().map_or(0, DeviceBuffer::num_bytes)
    }
}

impl WideSites {
    /// The wide side of `sites` of `w` with `joins`, and the names among them that need quantized
    /// rows or are parts of a joined site.
    fn of<'n>(
        w: &'n Weights,
        joins: Joins,
        sites: impl IntoIterator<Item = &'n str>,
    ) -> Result<(WideSites, Vec<&'n str>), GpuError> {
        let mut names: Vec<&str> = Vec::new();
        let mut wide = WideSites {
            joins,
            ..WideSites::default()
        };
        for name in sites {
            let r = w.resident(WHAT, name)?;
            let Some(ty) = site::of_resident(r) else {
                continue;
            };
            let part = wide.joins.holds_part(name);
            let forms = q8_wide(ty);
            if !part && forms == WideForms::NONE && ty.reads() != site::Form::Q8x128 {
                continue;
            }
            names.push(name);
            if part {
                wide.part_rows = wide.part_rows.max(r.rows());
            }
            wide.wants(r.k(), forms);
        }
        Ok((wide, names))
    }

    /// Rows of `k` values are read in `forms` too.
    fn wants(&mut self, k: usize, forms: WideForms) {
        if forms == WideForms::NONE {
            return;
        }
        match self.forms.iter_mut().find(|(held, _)| *held == k) {
            Some((_, f)) => *f = f.union(forms),
            None => self.forms.push((k, forms)),
        }
    }

    /// These sites and `other`'s, of weights with other names (a trunk's and its draft's).
    #[must_use]
    pub fn and(mut self, other: WideSites) -> WideSites {
        self.joins = self.joins.and(other.joins);
        self.part_rows = self.part_rows.max(other.part_rows);
        for (k, forms) in other.forms {
            self.wants(k, forms);
        }
        self
    }

    /// The bytes [`WideRows::cut`] takes of a room for passes of up to `cap` rows.
    pub fn room_bytes(&self, cap: usize) -> Result<usize, GpuError> {
        let mut widest = 0;
        for &(k, f) in &self.forms {
            widest = widest.max(WideActs::room_bytes(f, cap, k)?);
        }
        Ok(widest + Rooms::taken::<f32>(self.part_rows * cap))
    }

    /// Enqueue `y = W · x` over `m` rows for the site `name`, a resident weight or a joined name,
    /// over `unit` on the card's stream; `rows` holds what the launches write besides. Refused by
    /// name: a site of a width or a part `rows` was not made for. A fault of a quantization raises
    /// into `fault`. Asynchronous, allocation-free.
    #[allow(
        clippy::too_many_arguments,
        reason = "the card, the wide unit, the site, the sink, the rows, their count, the output and the scratch (rust-quality R8)"
    )]
    pub fn enqueue(
        &self,
        gpu: &Gpu,
        unit: &WideUnit<'_>,
        (w, name): (&Weights, &str),
        fault: FaultSink,
        x: &DeviceBuffer<f32>,
        m: usize,
        y: &mut DeviceBuffer<f32>,
        rows: &mut WideRows,
    ) -> Result<(), GpuError> {
        let kernels = WideKernels {
            gemm: unit.gemm,
            g32: Some(unit.g32),
        };
        let WideRows { acts, stage } = rows;
        // The forms of `x` written so far: a run reads what a run before it had quantized.
        let mut held = WideForms::NONE;
        let mut launch = |name: &str, y: &mut DeviceBuffer<f32>| -> Result<usize, GpuError> {
            let r = w.resident(WHAT, name)?;
            let ty = site::resident_type(w, WHAT, name)?;
            let forms = q8_wide(ty);
            let (q128, q32) = if forms == WideForms::NONE {
                (None, None)
            } else {
                let acts = acts
                    .iter_mut()
                    .find(|(k, _)| *k == r.k())
                    .map(|(_, a)| a)
                    .ok_or_else(|| {
                        let detail = format!("{name}: no rows of {} values were made", r.k());
                        GpuError::shape(WHAT, detail)
                    })?;
                if held.union(forms) != held {
                    acts.quantize(gpu, &kernels, fault, x, m, &[ty])?;
                    held = held.union(forms);
                }
                (acts.q128.as_ref(), acts.q32.as_ref())
            };
            let input = WideIn {
                q128: q128.filter(|_| forms.q128),
                q32: q32.filter(|_| forms.q32),
                f32: Some(x),
            };
            site::resident_gemm(gpu, &kernels, (w, name), &input, unit.route, m, y)?;
            Ok(r.rows())
        };
        let Some(r) = self.joins.0.get(name) else {
            return launch(name, y).map(drop);
        };
        let stage = stage
            .as_mut()
            .ok_or_else(|| GpuError::shape(WHAT, format!("{name}: no rows of a part were made")))?;
        for (part, at) in &r.parts {
            let n = launch(part, stage)?;
            site::scatter(gpu.stream(), stage, (n, m), y, (*at, r.rows))?;
        }
        Ok(())
    }
}

/// What the launches write beside their output.
struct Rows {
    /// The by-name units: the card's stream's, and a second stream's beside it, so a site on each
    /// at once shares no buffer.
    narrow: [ByName; 2],
    /// The wide launches'; `None` for passes of at most [`BY_NAME_COLS`] rows.
    wide: Option<WideRows>,
}

/// The launches of a load's dense sites, joined or whole, by name (module doc).
pub struct JoinedSites {
    wide: WideSites,
    kernels: ByNameKernels,
    joined: JoinedGemvKernels,
    rows: RefCell<Rows>,
    bytes: usize,
}

/// The kernels and the route table of a wide unit, filled for its `m` slots.
pub struct WideUnit<'a> {
    pub gemm: &'a GemmKernels,
    pub g32: &'a Gemm32Kernels,
    pub route: &'a GemmRoute,
}

impl JoinedSites {
    /// The kernels and rows for passes of up to `cap` rows over the sites of `w` that need them:
    /// the parts of `joins`, and each of `sites` whose launch reads quantized rows. `None` where
    /// there is none. Load-time only.
    pub fn new<'n>(
        gpu: &Gpu,
        w: &'n Weights,
        joins: Joins,
        sites: impl IntoIterator<Item = &'n str>,
        cap: usize,
    ) -> Result<Option<JoinedSites>, GpuError> {
        let (wide, names) = WideSites::of(w, joins, sites)?;
        if names.is_empty() {
            return Ok(None);
        }
        let narrow = || ByName::for_sites(gpu, w, names.iter().copied(), cap.min(BY_NAME_COLS));
        let rows = Rows {
            narrow: [narrow()?, narrow()?],
            wide: (cap > BY_NAME_COLS)
                .then(|| WideRows::new(gpu.stream(), &wide, cap))
                .transpose()?,
        };
        let kernels = ByNameKernels::load(gpu)?;
        let bytes = rows.narrow.iter().map(ByName::bytes).sum::<usize>()
            + rows.wide.as_ref().map_or(0, WideRows::bytes)
            + kernels.device_bytes();
        Ok(Some(JoinedSites {
            wide,
            kernels,
            joined: JoinedGemvKernels::load(gpu.context())?,
            rows: RefCell::new(rows),
            bytes,
        }))
    }

    /// Device bytes of the rows and the kernels' tables.
    #[must_use]
    pub fn bytes(&self) -> usize {
        self.bytes
    }

    /// The sites' wide side, for passes over rows of another owner ([`WideRows::cut`]).
    #[must_use]
    pub fn wide(&self) -> &WideSites {
        &self.wide
    }

    /// The one launch of `m` rows `x` over the site `name`: a joined site whose `runs` it walks, or
    /// at two rows and more a whole one, whose rows it decodes once for all of them; `None` where
    /// the site takes its launches by name.
    fn one_launch<'w>(
        &self,
        (w, name): (&'w Weights, &str),
        runs: Option<&Runs>,
        x: &DeviceBuffer<f32>,
        m: usize,
    ) -> Result<Option<JoinedGemv<'w>>, GpuError> {
        Ok(match runs {
            Some(r) => {
                let mut held = [None; crate::joined_gemv::MAX_RUNS];
                if r.parts.len() > held.len() {
                    return Ok(None);
                }
                for (h, (part, _)) in held.iter_mut().zip(&r.parts) {
                    *h = Some(w.resident(WHAT, part)?);
                }
                JoinedGemv::over(held.into_iter().flatten(), x)
            }
            None if m > 1 => JoinedGemv::over([w.resident(WHAT, name)?], x),
            None => None,
        })
    }

    /// Enqueue `y = W · x` over `m` rows for the site `name`, a resident weight or a joined name:
    /// at most [`BY_NAME_COLS`] rows by name on `stream`, more over `wide` on the card's stream,
    /// which the caller checked `stream` to be. A fault of a quantization raises into `fault`.
    /// Asynchronous, allocation-free.
    #[allow(
        clippy::too_many_arguments,
        reason = "the card and stream, the wide unit, the site, the sink, the rows, their count and the output (rust-quality R8)"
    )]
    pub fn enqueue_on(
        &self,
        (gpu, stream): (&Gpu, &CudaStream),
        wide: &WideUnit<'_>,
        (w, name): (&Weights, &str),
        fault: FaultSink,
        x: &DeviceBuffer<f32>,
        m: usize,
        y: &mut DeviceBuffer<f32>,
    ) -> Result<(), GpuError> {
        let mut rows = self
            .rows
            .try_borrow_mut()
            .map_err(|_| GpuError::state(WHAT, "the rows of a launch no other is enqueueing"))?;
        let rows = &mut *rows;
        if m <= BY_NAME_COLS {
            let runs = self.wide.joins.0.get(name);
            let second = stream.cu_stream() != gpu.stream().cu_stream();
            let unit = &mut rows.narrow[usize::from(second)];
            if let Some(j) = self.one_launch((w, name), runs, x, m)? {
                let act = unit.quantized((gpu, stream), name, x, (m, j.k()), fault)?;
                return self.joined.enqueue(stream, &j, (x, act), y);
            }
            let k = (Some(&self.kernels), None);
            return match runs {
                Some(r) => {
                    let site = (w, r.parts.as_slice());
                    unit.gemv_parts_on(gpu, stream, k, site, fault, x, m, (y, r.rows))
                }
                None => unit.gemv_on(gpu, stream, k, (w, name), fault, x, m, Out::whole(y)),
            };
        }
        let held = rows.wide.as_mut().ok_or_else(|| {
            GpuError::shape(
                WHAT,
                format!("{name}: {m} rows of a load of {BY_NAME_COLS}"),
            )
        })?;
        (self.wide).enqueue(gpu, wide, (w, name), fault, x, m, y, held)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::DeviceTensor;
    use crate::span_test::Lcg;

    /// Neighbours of one form are one weight, whatever stands between two runs of it.
    #[test]
    fn the_runs_are_the_neighbours_of_one_form() {
        assert_eq!(runs_of::<u8>(&[]), []);
        assert_eq!(runs_of(&[1, 1, 1]).len(), 1);
        assert_eq!(runs_of(&[3, 1, 1, 3, 2, 2]), [0..1, 1..3, 3..4, 4..6]);
    }

    /// A site that reads the f32 rows asks for no quantized form, a block-quantized one for its own.
    #[test]
    fn a_site_asks_for_the_forms_its_product_reads() {
        for ty in [SiteTy::F32, SiteTy::Bf16, SiteTy::Mxfp8, SiteTy::Mxfp6] {
            assert_eq!(q8_wide(ty), WideForms::NONE, "{ty}");
        }
        assert_eq!(q8_wide(SiteTy::Q4K), WideForms::q8(true, false));
        assert_eq!(q8_wide(SiteTy::Iq4Xs), WideForms::q8(true, false));
        assert_eq!(q8_wide(SiteTy::Q8_0), WideForms::q8(false, true));
    }

    /// One part of a joined matrix: its name, its type and its rows.
    type Part = (&'static str, GgmlType, usize);

    /// `rows` rows of `k` values of `ty` from `rng`, as the file holds them, every value finite: an
    /// F32 row in [-0.5, 0.5), a block-quantized one of random bytes with its f16 scales in
    /// [2^-10, 2^-9).
    fn file_rows(rng: &mut Lcg, ty: GgmlType, rows: usize, k: usize) -> Vec<u8> {
        if ty == GgmlType::F32 {
            let value = |_| (rng.half_to_one_and_a_half() - 1.0).to_le_bytes();
            return (0..rows * k).flat_map(value).collect();
        }
        // The super-block's bytes and where its f16 scales stand.
        let (sb, scales): (usize, &[usize]) = match ty {
            GgmlType::Q3_K => (110, &[108]),
            GgmlType::Q4_K => (144, &[0, 2]),
            GgmlType::IQ4_XS => (136, &[0]),
            other => panic!("{other} is no type of this test"),
        };
        let mut bytes: Vec<u8> = (0..rows * k / 256 * sb)
            .map(|_| (rng.next_u32() >> 24) as u8)
            .collect();
        for block in bytes.chunks_mut(sb) {
            for &at in scales {
                block[at + 1] = 0x14 | (block[at + 1] & 3);
            }
        }
        bytes
    }

    /// A matrix whose rows lie in tensors of several types is one matrix to the reader of its
    /// product: at one row, by name, and over the route table, each output is the f64 dot of the
    /// row's dequantized values within what rounding the activation to 8 bits moves it, in the
    /// order the parts were named, and a load of one type is joined to one weight.
    ///
    /// Past [`BY_NAME_COLS`] rows the same launches over a room's views give the same bits, and the
    /// room is as large as [`WideSites::room_bytes`] says.
    ///
    /// Mutants: a part copied to row 0 of the column in place of its own (`Out::part`,
    /// `site::scatter`) leaves the later parts' rows at the sentinel; the q8_1 form kept across two
    /// calls (`held` never false) gives the second call the first one's rows; the parts' stage cut
    /// from the forms' bytes ([`WideRows::cut`]) overwrites the rows a later part reads.
    #[test]
    #[ignore = "needs a CUDA device; `just gate-gpu-lib` runs it on the box"]
    fn hw_a_matrix_in_several_types_is_one_matrix() {
        const K: usize = 1536;
        const CAP: usize = 40;
        const SENT: f32 = 7.5;
        // A run of a block-quantized type is whole tiles of 16 rows, the grouped GEMM's, as the
        // projections of a mixer are; its few-row parts are held in BF16 or F32, of any row count.
        let parts: [Part; 5] = [
            ("derived.q", GgmlType::Q4_K, 24),
            ("derived.k", GgmlType::Q4_K, 40),
            ("derived.v", GgmlType::IQ4_XS, 16),
            ("derived.z", GgmlType::Q3_K, 16),
            ("derived.beta", GgmlType::F32, 5),
        ];
        let gpu = Gpu::new().expect("a card");
        let stream = gpu.stream();
        let mut rng = Lcg(0x5eed_0061);
        let mut w = Weights::default();
        let mut values: Vec<f32> = Vec::new();
        for (name, ty, rows) in parts {
            let bytes = file_rows(&mut rng, ty, rows, K);
            let mut row = vec![0.0f32; K];
            for b in bytes.chunks(bytes.len() / rows) {
                gguf::quant::dequant_row(ty, b, &mut row).expect("a row of the type");
                values.extend(&row);
            }
            let held = if ty == GgmlType::F32 {
                let v = &values[values.len() - rows * K..];
                DevWeight::F32 {
                    w: DeviceTensor::upload(stream, v, rows, K).expect("the matrix"),
                    k: K,
                }
            } else {
                let (words, _) = bytes.as_chunks::<4>();
                let words: Vec<u32> = words.iter().map(|&b| u32::from_le_bytes(b)).collect();
                let cols = words.len() / rows;
                DevWeight::KQuant {
                    ty,
                    w: DeviceTensor::upload(stream, &words, rows, cols).expect("the matrix"),
                    k: K,
                }
            };
            w.insert_derived(name.to_owned(), held)
                .expect("a free name");
        }
        let names = parts.map(|(n, ..)| n);
        let n_rows: usize = parts.iter().map(|p| p.2).sum();
        let mut joins = Joins::default();
        joins
            .join(stream, &mut w, &names, "derived.all".to_owned())
            .expect("the join");
        let held = &joins.0["derived.all"];
        let at: Vec<usize> = held.parts.iter().map(|p| p.1).collect();
        assert_eq!((held.rows, at), (n_rows, vec![0, 64, 80, 96]));

        let gemm = GemmKernels::load(gpu.context()).expect("the kernels");
        let g32 = Gemm32Kernels::load(gpu.context()).expect("the kernels");
        let mut route = GemmRoute::new(stream, CAP, 1).expect("the table");
        let sites: Vec<String> = w.names().map(str::to_owned).collect();
        let sites = sites.iter().map(String::as_str);
        let j = JoinedSites::new(&gpu, &w, joins, sites, CAP)
            .expect("the rows")
            .expect("a load of quantized sites");
        // The same sites beside those of a load of another width, over a room of their size alone.
        let wide = j.wide().clone().and(WideSites {
            joins: Joins::default(),
            forms: vec![(512, WideForms::q8(true, true))],
            part_rows: 8,
        });
        let bytes = wide.room_bytes(CAP).expect("the room's size");
        let span = DeviceBuffer::<u32>::zeroed(stream, bytes.div_ceil(4)).expect("the room");
        // SAFETY: `span` is dropped after the views (declared before them) and nothing else reads it.
        let mut room = unsafe { Rooms::over(&span, gpu.context()) };
        let mut room_rows = WideRows::cut(&mut room, &wide, CAP).expect("the room's rows");
        // Two calls a width, on rows of their own: the second reads its own.
        for m in [1, 1, 3, 8, 8, 9, CAP, CAP] {
            if m > BY_NAME_COLS {
                gemm.enqueue_route_dense(stream, m, &mut route, gpu.unlabelled_sink())
                    .expect("the table's fill");
            }
            let x: Vec<f32> = (0..m * K)
                .map(|_| rng.half_to_one_and_a_half() - 1.0)
                .collect();
            let dx = DeviceBuffer::from_host(stream, &x).expect("x");
            let sent = vec![SENT; (m + 1) * n_rows];
            let mut y = DeviceBuffer::from_host(stream, &sent).expect("y");
            let unit = WideUnit {
                gemm: &gemm,
                g32: &g32,
                route: &route,
            };
            let site = (&w, "derived.all");
            j.enqueue_on(
                (&gpu, stream),
                &unit,
                site,
                gpu.unlabelled_sink(),
                &dx,
                m,
                &mut y,
            )
            .expect("the launch");
            let y = y.to_host_vec(stream).expect("rows");
            if m > BY_NAME_COLS {
                let mut lent = DeviceBuffer::from_host(stream, &sent).expect("y");
                let sink = gpu.unlabelled_sink();
                wide.enqueue(&gpu, &unit, site, sink, &dx, m, &mut lent, &mut room_rows)
                    .expect("the launch over the room");
                let lent = lent.to_host_vec(stream).expect("rows");
                let same = lent.iter().zip(&y).all(|(a, b)| a.to_bits() == b.to_bits());
                assert!(
                    same,
                    "{m} rows over a room's: other values than over its own"
                );
            }
            assert!(y[m * n_rows..].iter().all(|&v| v == SENT), "{m}: past");
            for (c, x) in x.chunks(K).enumerate() {
                for (r, row) in values.chunks(K).enumerate() {
                    let (mut want, mut size) = (0.0f64, 0.0f64);
                    for (a, b) in row.iter().zip(x) {
                        want += f64::from(*a) * f64::from(*b);
                        size += f64::from(a.abs());
                    }
                    // |x| is at most a half, so a rounded value is at most 0.5 / 127 / 2 off.
                    let band = size * (0.5 / 127.0 / 2.0) * 1.05;
                    let got = f64::from(y[c * n_rows + r]);
                    assert!(
                        (got - want).abs() <= band,
                        "{m} rows, column {c}, row {r}: {got}, the dot {want} within {band}"
                    );
                }
            }
        }
        assert!(gpu.take_fault().expect("the fault word").is_none());

        // Parts of one type are one weight under the joined name.
        let mut one = Joins::default();
        let names = ["derived.v", "derived.w"];
        let bytes = file_rows(&mut rng, GgmlType::IQ4_XS, 4, K);
        let (words, _) = bytes.as_chunks::<4>();
        let words: Vec<u32> = words.iter().map(|&b| u32::from_le_bytes(b)).collect();
        let w4 = DevWeight::KQuant {
            ty: GgmlType::IQ4_XS,
            w: DeviceTensor::upload(stream, &words, 4, words.len() / 4).expect("the matrix"),
            k: K,
        };
        w.insert_derived(names[1].to_owned(), w4)
            .expect("a free name");
        one.join(stream, &mut w, &names, "derived.vw".to_owned())
            .expect("the join");
        assert_eq!(one, Joins::default());
        assert_eq!(w.resident(WHAT, "derived.vw").expect("the join").rows(), 20);
    }
}
