//! The MXFP8 twins of a body's dense sites, by name ([`Fp8Twin`]): what a prompt unit of [`TWIN_ROWS`](super::TWIN_ROWS)
//! rows or more reads in place of a low-bit matrix whose own product is slower and whose NVFP4 twin moves the answers too
//! far.
//!
//! A slot is written only when it holds another matrix than the one asked for ([`Fp8Sites::stand`]): a walk whose units
//! follow each other within a layer, with a slot for each matrix a layer reads, writes each once whatever the units; one
//! whose units each run every layer writes each once a unit, in a slot its sites share. The load lists the sites by slot,
//! and the slots' bytes follow from the list alone ([`Fp8Sites::bytes_of`]), which its plan counts before it.

use super::fp8::{Fp8Planes, Fp8Twin};
use crate::weights::{DevWeight, Weights};
use crate::{Gpu, GpuError};
use model::placement::kernels::mxfp8_slot_bytes;

/// One matrix that can stand in a slot.
struct Site {
    name: String,
    rows: usize,
    k: usize,
    slot: usize,
}

/// Named sites' MXFP8 planes, in slots they take turns in.
pub struct Fp8Sites {
    twin: Fp8Twin,
    sites: Vec<Site>,
    /// The site each slot was last written for; `None` before its first and behind a write that failed.
    held: Vec<Option<usize>>,
    writes: u64,
}

impl Fp8Sites {
    /// Whether the resident weight `w` has an MXFP8 twin on this build.
    #[must_use]
    pub fn takes(w: &DevWeight) -> bool {
        matches!(w, DevWeight::KQuant { ty, .. } if Fp8Twin::takes(*ty))
    }

    /// The device bytes of a slot a list of `slots`, each list the values of the matrices that take turns in it; an empty
    /// list makes none.
    #[must_use]
    pub fn bytes_of(slots: &[Vec<usize>]) -> usize {
        let most = slots.iter().filter_map(|values| values.iter().max());
        most.map(|&values| mxfp8_slot_bytes(values as u64) as usize)
            .sum()
    }

    /// A slot a list of `slots`, the resident matrices that take turns in it, as large as the largest of them; an empty
    /// list makes none. Load-time only. Refused by name: no matrix at all, one whose type has no twin
    /// ([`Fp8Sites::takes`]), a width of no whole super-blocks, one listed twice, and a build without the native FP8
    /// product.
    pub fn new(gpu: &Gpu, w: &Weights, slots: &[Vec<&str>]) -> Result<Fp8Sites, GpuError> {
        const WHAT: &str = "Fp8Sites::new";
        let (mut sites, mut made): (Vec<Site>, Vec<Vec<usize>>) = (Vec::new(), Vec::new());
        for names in slots.iter().filter(|names| !names.is_empty()) {
            let mut values = Vec::with_capacity(names.len());
            for &name in names {
                let weight = w.resident(WHAT, name)?;
                let (rows, k) = (weight.rows(), weight.k());
                if !Fp8Sites::takes(weight) {
                    return Err(GpuError::tensor(WHAT, name, "a type with an MXFP8 twin"));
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
                values.push(rows * k);
                sites.push(Site {
                    name: name.to_string(),
                    rows,
                    k,
                    slot: made.len(),
                });
            }
            made.push(values);
        }
        if sites.is_empty() {
            return Err(GpuError::shape(WHAT, "no site"));
        }
        let most: Vec<usize> = (made.iter())
            .filter_map(|values| values.iter().max().copied())
            .collect();
        Ok(Fp8Sites {
            twin: Fp8Twin::new(gpu, &most)?,
            held: vec![None; most.len()],
            sites,
            writes: 0,
        })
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

    /// Device bytes of the slots.
    #[must_use]
    pub fn bytes(&self) -> usize {
        self.twin.bytes()
    }

    /// Site `name`'s planes stand in its slot for the products enqueued next: one launch on the engine stream, and none
    /// where the slot was last written for it. No allocation, no wait.
    pub fn stand(&mut self, gpu: &Gpu, w: &Weights, name: &str) -> Result<(), GpuError> {
        const WHAT: &str = "Fp8Sites::stand";
        let at =
            (self.at(name)).ok_or_else(|| GpuError::tensor(WHAT, name, "a site with a slot"))?;
        let Site { rows, k, slot, .. } = self.sites[at];
        if self.held[slot] == Some(at) {
            return Ok(());
        }
        let DevWeight::KQuant { ty, w, .. } = w.resident(WHAT, name)? else {
            return Err(GpuError::tensor(WHAT, name, "the file's blocks"));
        };
        self.held[slot] = None;
        self.twin.write(gpu, slot, (*ty, w), rows * k)?;
        self.held[slot] = Some(at);
        self.writes += 1;
        Ok(())
    }

    /// Site `name`'s planes, refused by name where its slot was last written for another.
    pub(crate) fn planes(&self, what: &'static str, name: &str) -> Result<Fp8Planes<'_>, GpuError> {
        let at =
            (self.at(name)).ok_or_else(|| GpuError::tensor(what, name, "a site with a slot"))?;
        let Site { rows, k, slot, .. } = self.sites[at];
        if self.held[slot] != Some(at) {
            return Err(GpuError::shape(
                what,
                format!("{name}: its slot of the MXFP8 twins was not written for it"),
            ));
        }
        self.twin.planes(slot, (rows, k))
    }
}

#[cfg(all(test, bloomery_nvfp4_mma))]
mod tests {
    use super::super::TWIN_ROWS;
    use super::super::tests::stack;
    use super::Fp8Sites;
    use crate::gemm::{Gemm32Kernels, GemmInput, GemmKernels, GemmRoute, MmaForm};
    use crate::kquant::Act;
    use crate::mxfp8_sel::{block_scale, e4m3_int};
    use crate::site::{self, DenseActs, Gated, GatedIo, Reads, SwigluRows, WideKernels};
    use crate::weights::{DevWeight, Weights};
    use crate::{DeviceTensor, Gpu, GpuError};
    use cuda_core::DeviceBuffer;
    use gguf::GgmlType;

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

    /// Every cell of `y` is the f64 dot of `name`'s planes with the MXFP8 form of its rows, to the f32 rounding of its `K`
    /// terms taken in any order; `file`, the product at the file's values, is not.
    fn dots(
        card: &Card,
        (sites, name): (&Fp8Sites, &str),
        (x, acts): (&DeviceBuffer<f32>, &DenseActs),
        (y, file): (&[f32], &[f32]),
    ) -> Result<(), GpuError> {
        let stream = card.gpu.stream();
        let p = sites.planes("the test", name)?;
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

    /// A long unit's product at a site with MXFP8 planes is those planes' dot with its rows' MXFP8 form, by the owner every
    /// walk calls ([`site::resident_gemm`]), and a gated block's gate and up are the same products. Two matrices that take
    /// turns in a slot are each written once for the units that follow one another, and again behind the other; the one the
    /// slot no longer holds is refused by name. A block of zeros keeps its row on the tile. A unit under
    /// [`TWIN_ROWS`] rows, a load with no planes and a site the planes do not name read the file's values, the bits of the
    /// resident weight's own product. The slots' bytes are the ones a plan counts.
    ///
    /// Mutants: [`Fp8Sites::stand`] returning for a slot that holds any site ("was not written for it", at the up), and
    /// writing at every call ("writes": 6, not 3); [`Reads::of_unit`] without its filter ("a short unit"); `Reads::src`
    /// without the twin ("the planes'", at the first cell); `round::LEAST` at 1 (row 0 of the gate, replayed over the f32
    /// rows).
    #[test]
    #[ignore = "needs a native FP4 card"]
    fn hw_a_long_unit_reads_its_sites_mxfp8_planes() -> Result<(), GpuError> {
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
        for (ty, bb, d_at) in types {
            let w = block(gpu, ty, bb, d_at)?;
            let names = [GATE, UP];
            let mut shared = Fp8Sites::new(gpu, &w, &[names.to_vec()])?;
            let values = ROWS * K;
            assert_eq!(shared.bytes(), values / 32 * 33);
            assert_eq!(shared.bytes(), Fp8Sites::bytes_of(&[vec![values; 2]]));
            let alone = Reads::from(&w);
            let wants = site::resident_wants(alone, &names);
            let mut acts = DenseActs::new(stream, wants, (COLS, K), &[MmaForm::Mxfp8])?;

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
                    assert!(bits(&y) == bits(&file[at]), "{ty:?} {name}: a short unit");
                }
                assert_eq!(shared.counts(), (2, turn as u64 + 1), "{ty:?}: writes");
            }

            // The gated block, its gate and up a slot each and its down the file's.
            let mut own = Fp8Sites::new(gpu, &w, &[vec![GATE], vec![UP]])?;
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
                assert!(bits(&got) == bits(want), "{ty:?} {name}: in a gated block");
            }
            let y = y.to_host_vec(stream)?;
            assert!(y.iter().all(|v| v.is_finite()), "{ty:?}: the block's rows");
        }
        assert!(gpu.take_fault()?.is_none());
        let w = block(gpu, GgmlType::Q4_K, 144, &[0, 2])?;
        for slots in [vec![], vec![vec![]], vec![vec![GATE], vec![GATE]]] {
            assert!(Fp8Sites::new(gpu, &w, &slots).is_err(), "{slots:?}");
        }
        Ok(())
    }
}
