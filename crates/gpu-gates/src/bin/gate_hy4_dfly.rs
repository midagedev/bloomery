//! Hy4.1-flash's DFly2.1 block draft on the card (`bloomery_gpu_hy4::dfly`, over the common latent
//! draft and the correction head) against its host reference in f64 (`tools/ref/hy4/dfly_ref.py`,
//! written from SGLang's definition): the frozen seeded cut `refset::arch::hy4::dfly`, whose weights
//! Q8_0 holds exactly. No target model: the target's cache, lists and rows are the set's.
//!
//! Two cases on one set of target buffers, in the shape the target's tap hands them ([`Side`]):
//! `short`, 40 kept rows in a list 64 wide; `long`, 200 rows through a full list, read at row 1 of a
//! pass of 3 whose other rows name other lists, with a rotary position 37 below the store's. Store
//! rows no list names and rows past the position are NaN, as are the hidden rows the pass did not
//! write; the lists of rows it did not write hold a length the draft faults on.
//!
//! 1. `open`: the set's folder and its file by name open as the released form does; a target of
//!    another architecture, width, vocabulary, list width or layer kind, a GGUF path and a folder with
//!    a second draft file are refused by name; a target whose name states another release opens, its
//!    name told (`Target::unpaired`), which the seat refuses or warns of.
//! 2. `<case> <stage>`: the block run eagerly: the fused rows, each layer's attention and output rows,
//!    the normed rows, the base logits, the scaled low rows and the corrected logits, each by its
//!    largest difference over the reference's largest value, within the stage's band ([`BANDS`]); the
//!    confidences within [`CONF_BAND`]; the ids equal.
//! 3. `<case> store`: the block wrote rows `pos .. pos + 7` of the store and no other.
//! 4. `<case> replay`: the captured graph's ids, confidences and logits are the eager block's bits; the
//!    capture is made at the first case and replayed at the second.
//! 5. `mxfp8 head`: the long block over the output matrix in MXFP8 planes, the form a card with
//!    native FP8 holds a BF16 one in, gives the ids and, within [`HEAD_BAND`], the logits of the block
//!    over the same values as BF16.
//! 6. `refusals`: a block past the store's end, a list longer than the target's width and an id past
//!    the vocabulary, each by name.
//! 7. `draft`: through `runtime::Draft`, a round of 3 ids proposes the block's first 3 with their
//!    confidences, which `runtime::width::Choosing` rates a width by; a pass of the chooser keeps the
//!    ids the target agrees with.
//!
//! No seeded sampling run: the block is greedy and the other block drafts' gates hold no such clause;
//! sampling over a draft is the accept rule's (`runtime`).
//!
//! `--draft FOLDER` runs clauses 2 to 4 on the released draft's folder instead, over the seeded target
//! its set's writer ran ([`refset::arch::hy4::dfly::RELEASED`]), against the block on the file's weights
//! rounded to Q8_0 as the card packs them, within the same bands. It then prints, as no clause, how far
//! that lands from the block on the file's own BF16 weights: the format's cost on a seeded target, which
//! is no measure of its cost on the model's rows.
//!
//! [measured, FAIL-first 2026-12-24] Each of these turned the gate red, the stages before it green:
//! - the block's own rows listed one store row low: `short attn` 3.8e-1, `long attn` 2.5e-1;
//! - layer `i` over layer `i + 1`'s list: the long block's `f32_product` fault, since a store row no list
//!   names is NaN (`short` lists every kept row on every layer and stays green);
//! - two slots' scales swapped: `short low` 9.3e-1, the stages before it green;
//! - the attention gate dropped: `short attn` 6.7e-1; the fusion gates dropped: `short fused` 1.5;
//! - every slot's correction fed the block's own token: `short low` 1.4, the first id alone right.
//!
//!     gate_hy4_dfly [--draft FOLDER]

#[cfg(feature = "gpu")]
#[path = "shared/hy4_draft.rs"]
mod hy4_draft;

#[cfg(feature = "gpu")]
fn main() -> std::process::ExitCode {
    bloomery_gpu_gates::exit_with("gate_hy4_dfly", gate::run())
}

#[cfg(not(feature = "gpu"))]
fn main() {}

#[cfg(feature = "gpu")]
mod gate {
    use std::mem::ManuallyDrop;
    use std::path::Path;

    use bloomery_gpu::dspark::correction::EmbedRow;
    use bloomery_gpu::dspark::latent_draft::{BlockTarget, ROW, Seat};
    use bloomery_gpu::dspark::stage::Inbox;
    use bloomery_gpu::dspark::{InPlace, Submit, TargetHead};
    use bloomery_gpu::mxfp8_sel::{block_scale, e4m3_int};
    use bloomery_gpu::q8f32::bf16_mxfp8_planes;
    use bloomery_gpu::{DeviceTensor, Gpu, GpuError};
    use bloomery_gpu_gates::{GateError, checks_failed, max_rel_err, verdict};
    use bloomery_gpu_hy4::dfly::{Dfly, DflyTarget, SCRATCH_BUFFERS, TargetSide, WIDTH};
    use cuda_core::DeviceBuffer;
    use hf::dspark::hy4::{TARGET, Target as Facts};
    use refset::arch::hy4::dfly::{
        CASES, RELEASED, RELEASED_CASE, RELEASED_Q8_CASE, RELEASED_SET, SEEDED, SET, Seeded,
        seeded_row,
    };
    use refset::arch::mistral5::TapSet;
    use runtime::width::{Chosen, Mode, WidthError};
    use runtime::{Advance, Draft, Out, Speculative, Target, Verify, Want};
    use safetensors::Safetensors;

    use crate::hy4_draft::{self, DflyFile};

    /// Each stage's band on `max|y − ref| / max|ref|`. The card stages the query rows and the previous
    /// ids' rows in f16, half an ulp of which is 4.9e-4 of a value; the stages before the first of
    /// them are f32 products of exact weights.
    const BANDS: [(&str, f32); 7] = [
        ("fused", 1e-5),
        ("attn", 1e-3),
        ("layers", 1e-3),
        ("normed", 1e-3),
        ("low", 1e-3),
        ("logits", 1e-3),
        ("base", 1e-3),
    ];
    /// The confidences', absolute.
    const CONF_BAND: f32 = 1e-3;
    /// The logits' over one output matrix in two forms of the same values, relative to the largest: f32
    /// sums of 256 products in two orders, `256 · 2^-24` at most each [derived].
    const HEAD_BAND: f32 = 3e-5;
    /// Rows of the target's last pass its tap holds.
    const PASS_ROWS: usize = 8;

    fn clause(name: &str, pass: bool, detail: &str) -> bool {
        println!("{} {name}: {detail}", verdict(pass));
        pass
    }

    /// A clause that a call is refused with `why` in its message.
    fn refused<T>(name: &str, r: Result<T, impl std::fmt::Display>, why: &str) -> bool {
        match r {
            Ok(_) => clause(name, false, "was taken"),
            Err(e) => {
                let e = e.to_string();
                clause(name, e.contains(why), &e)
            }
        }
    }

    /// The set's reference tensors by name.
    struct Set {
        st: Safetensors,
    }

    impl Set {
        fn f32s(&self, name: &str) -> Result<Vec<f32>, GateError> {
            Ok(self.st.tensor(name).map_err(|e| e.to_string())?.data)
        }

        fn u32s(&self, name: &str) -> Result<Vec<u32>, GateError> {
            let raw = self.st.raw(name).map_err(|e| e.to_string())?;
            if raw.dtype != safetensors::Dtype::U32 {
                return Err(format!("{name} is {}, not U32", raw.dtype.name()).into());
            }
            let words = raw.bytes.as_chunks::<4>().0;
            Ok(words.iter().map(|b| u32::from_le_bytes(*b)).collect())
        }

        fn f16_bits(&self, name: &str) -> Result<Vec<u16>, GateError> {
            let raw = self.st.raw(name).map_err(|e| e.to_string())?;
            if raw.dtype != safetensors::Dtype::F16 {
                return Err(format!("{name} is {}, not F16", raw.dtype.name()).into());
            }
            let halves = raw.bytes.as_chunks::<2>().0;
            Ok(halves.iter().map(|b| u16::from_le_bytes(*b)).collect())
        }
    }

    /// One case's inputs and results.
    struct Case {
        name: &'static str,
        seat: Seat,
        last: u32,
        /// `[layers][rows][ROW]`.
        store: Vec<u16>,
        /// `[layers][pass rows][top_k]` and `[layers][pass rows]`.
        lists: Vec<u32>,
        counts: Vec<u32>,
        /// `[pass rows][hidden]`.
        hidden: Vec<f32>,
        ids: Vec<u32>,
        conf: Vec<f32>,
    }

    impl Case {
        fn read(set: &Set, name: &'static str) -> Result<Case, GateError> {
            let seat = set.u32s(&format!("{name}.seat"))?;
            Ok(Case {
                name,
                seat: Seat {
                    pos: seat[0],
                    turn: seat[1],
                    row: seat[2] as usize,
                },
                last: seat[3],
                store: set.f16_bits(&format!("{name}.store"))?,
                lists: set.u32s(&format!("{name}.lists"))?,
                counts: set.u32s(&format!("{name}.counts"))?,
                hidden: set.f32s(&format!("{name}.hidden"))?,
                ids: set.u32s(&format!("{name}.ids"))?,
                conf: set.f32s(&format!("{name}.conf"))?,
            })
        }
    }

    /// One tapped layer's buffers.
    struct Layer {
        /// Declared first: a window on `rows`' device buffer.
        cache: ManuallyDrop<DeviceTensor<u16>>,
        rows: Inbox<u16>,
        list: Inbox<u32>,
        counts: Inbox<u32>,
    }

    /// The target's side of a block: buffers at one address for every case, as a load's are.
    struct Side<'a> {
        layers: Vec<Layer>,
        hidden: Inbox<f32>,
        embed: &'a EmbedRow<'a>,
        seat: Seat,
        width: usize,
        top_k: usize,
    }

    impl<'a> Side<'a> {
        fn new(
            gpu: &Gpu,
            (layers, rows, top_k, width): (usize, usize, usize, usize),
            embed: &'a EmbedRow<'a>,
        ) -> Result<Side<'a>, GateError> {
            let one = || -> Result<Layer, GpuError> {
                let store = Inbox::<u16>::new(gpu, rows * ROW)?;
                let at = store.dev().cu_deviceptr();
                Ok(Layer {
                    // SAFETY: the window is the whole of `store`'s device buffer, `rows * ROW` u16 of
                    // this context, which the same struct holds and never replaces.
                    cache: unsafe { DeviceTensor::window(at, rows, ROW, gpu.context()) },
                    rows: store,
                    list: Inbox::new(gpu, PASS_ROWS * top_k)?,
                    counts: Inbox::new(gpu, PASS_ROWS)?,
                })
            };
            Ok(Side {
                layers: (0..layers).map(|_| one()).collect::<Result<_, _>>()?,
                hidden: Inbox::new(gpu, PASS_ROWS * width)?,
                embed,
                seat: Seat {
                    pos: 0,
                    turn: 0,
                    row: 0,
                },
                width,
                top_k,
            })
        }

        /// Put `c` in the buffers. What the case's pass did not write is what a read of it shows: NaN
        /// rows, lists no store row has, a length past the list.
        fn load(&mut self, gpu: &Gpu, c: &Case) -> Result<(), GateError> {
            let (s, n) = (gpu.stream(), self.layers.len());
            let rows = c.counts.len() / n;
            for (i, l) in self.layers.iter_mut().enumerate() {
                let len = l.rows.dev().len();
                l.rows
                    .host_mut()?
                    .copy_from_slice(&c.store[i * len..][..len]);
                l.rows.upload(s, len)?;
                let list = l.list.host_mut()?;
                list.fill(u32::MAX);
                list[..rows * self.top_k]
                    .copy_from_slice(&c.lists[i * rows * self.top_k..][..rows * self.top_k]);
                l.list.upload(s, PASS_ROWS * self.top_k)?;
                let counts = l.counts.host_mut()?;
                counts.fill(u32::MAX);
                counts[..rows].copy_from_slice(&c.counts[i * rows..][..rows]);
                l.counts.upload(s, PASS_ROWS)?;
            }
            let hidden = self.hidden.host_mut()?;
            hidden.fill(f32::NAN);
            hidden[..c.hidden.len()].copy_from_slice(&c.hidden);
            self.hidden.upload(s, PASS_ROWS * self.width)?;
            self.seat = c.seat;
            Ok(())
        }

        /// Whether the block since [`Side::load`] wrote its own seven rows of every store and no other.
        fn stores_kept(&self, gpu: &Gpu, c: &Case) -> Result<bool, GateError> {
            let own = c.seat.pos as usize * ROW..(c.seat.pos as usize + WIDTH) * ROW;
            for (i, l) in self.layers.iter().enumerate() {
                let len = l.rows.dev().len();
                let (now, was) = (
                    l.rows.dev().to_host_vec(gpu.stream())?,
                    &c.store[i * len..][..len],
                );
                let kept = now[..own.start] == was[..own.start] && now[own.end..] == was[own.end..];
                let wrote = now[own.clone()]
                    .iter()
                    .all(|&v| gguf::quant::half_to_f32(v).is_finite());
                if !(kept && wrote) {
                    return Ok(false);
                }
            }
            Ok(true)
        }
    }

    impl BlockTarget for Side<'_> {
        fn selected(&self, i: usize) -> Result<(&DeviceBuffer<u32>, &DeviceBuffer<u32>), GpuError> {
            Ok((self.layers[i].list.dev(), self.layers[i].counts.dev()))
        }

        fn cache(&self, i: usize) -> Result<&DeviceTensor<u16>, GpuError> {
            Ok(&self.layers[i].cache)
        }

        fn cache_mut(&mut self, i: usize) -> Result<&mut DeviceTensor<u16>, GpuError> {
            Ok(&mut self.layers[i].cache)
        }

        fn hidden(&self) -> Result<&DeviceBuffer<f32>, GpuError> {
            Ok(self.hidden.dev())
        }

        fn seat(&self) -> Result<Seat, GpuError> {
            Ok(self.seat)
        }

        fn fit(&mut self, _rows: usize) -> Result<(), GpuError> {
            Ok(())
        }

        fn embed(&self, id: u32, out: &mut [f32]) -> Result<(), GpuError> {
            (self.embed)(id, out)
        }
    }

    fn row_of(table: &[f32], width: usize, id: u32, out: &mut [f32]) -> Result<(), GpuError> {
        let row = table
            .get(id as usize * width..(id as usize + 1) * width)
            .ok_or_else(|| GpuError::shape("the set's embedding", format!("no row {id}")))?;
        out.copy_from_slice(row);
        Ok(())
    }

    /// What a stand's call fails with.
    #[derive(Debug)]
    struct StandError(String);

    impl std::fmt::Display for StandError {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.write_str(&self.0)
        }
    }

    impl std::error::Error for StandError {}

    impl From<GpuError> for StandError {
        fn from(e: GpuError) -> StandError {
            StandError(e.to_string())
        }
    }

    impl From<WidthError> for StandError {
        fn from(e: WidthError) -> StandError {
            StandError(e.to_string())
        }
    }

    /// A drafted loop's target over a loaded case: it stands at the case's seat, and its own ids are
    /// `ids`.
    struct Stand<'a, 'b> {
        gpu: &'a Gpu,
        side: &'a mut Side<'b>,
        ids: [u32; WIDTH + 1],
        kept: Vec<usize>,
    }

    impl Target for Stand<'_, '_> {
        type Error = StandError;

        fn pos(&self) -> u32 {
            self.side.seat.pos
        }

        fn ctx(&self) -> u32 {
            1024
        }

        fn prompt(&mut self, _ids: &[u32], _want: Want) -> Result<Out<'_>, StandError> {
            Err(StandError("the stand walks no prompt".into()))
        }

        fn step(&mut self, _id: u32, _want: Want) -> Result<Out<'_>, StandError> {
            Ok(Out::Argmax(self.ids[0]))
        }

        fn keepable(&self, n: u32) -> u32 {
            n
        }

        fn cut(&mut self, _n: u32) -> Result<(), StandError> {
            Ok(())
        }

        fn reset(&mut self) -> Result<(), StandError> {
            Ok(())
        }
    }

    impl Verify for Stand<'_, '_> {
        const MAX_ROWS: usize = WIDTH + 1;

        fn verify<const M: usize>(&mut self, _rows: [u32; M]) -> Result<[u32; M], StandError> {
            Ok(std::array::from_fn(|i| self.ids[i]))
        }

        fn commit(&mut self, accepted: usize) -> Result<(), StandError> {
            self.kept.push(accepted);
            Ok(())
        }
    }

    impl DflyTarget for Stand<'_, '_> {
        fn with_block<R>(
            &mut self,
            _layers: &[usize],
            f: impl FnOnce(&Gpu, &mut dyn BlockTarget) -> Result<R, GpuError>,
        ) -> Result<R, StandError> {
            Ok(f(self.gpu, self.side)?)
        }
    }

    /// Each stage of the last block, by [`BANDS`], against case `name`'s: its largest difference over
    /// the reference's largest value.
    fn stages(
        gpu: &Gpu,
        draft: &mut Dfly,
        set: &Set,
        name: &str,
    ) -> Result<Vec<Result<f32, GateError>>, GateError> {
        let s = gpu.stream();
        let all = |rows: &[DeviceBuffer<f32>]| -> Result<Vec<f32>, GateError> {
            let mut out = Vec::new();
            for r in rows {
                out.extend(r.to_host_vec(s)?);
            }
            Ok(out)
        };
        let mut far = Vec::new();
        for (stage, _) in BANDS {
            let (taps, head) = (draft.net().taps(), draft.net().head());
            let taps = taps.ok_or("the draft's taps are not armed")?;
            let have = match stage {
                "fused" => taps.fused.to_host_vec(s)?,
                "attn" => all(&taps.attn)?,
                "layers" => all(&taps.out)?,
                "normed" => head.normed_to_host(s, WIDTH)?,
                "low" => head.low_rows(s, WIDTH)?,
                "logits" => by_row(&head.logits(s, WIDTH)?),
                // Last: it runs the head's projection again.
                "base" => by_row(&draft.net_mut().base_logits(gpu)?),
                _ => return Err(format!("no stage {stage}").into()),
            };
            let want = set.f32s(&format!("{name}.{stage}"))?;
            far.push(max_rel_err(&have, &want));
        }
        Ok(far)
    }

    /// The stages of the last block within their bands.
    fn stage_clauses(
        gpu: &Gpu,
        draft: &mut Dfly,
        set: &Set,
        name: &str,
    ) -> Result<Vec<bool>, GateError> {
        let far = stages(gpu, draft, set, name)?;
        Ok(BANDS
            .iter()
            .zip(far)
            .map(|((stage, band), far)| {
                let label = format!("{name} {stage}");
                match far {
                    Ok(rel) => clause(
                        &label,
                        rel <= *band,
                        &format!("max_rel {rel:.3e} (band {band:.0e})"),
                    ),
                    Err(e) => clause(&label, false, &e.to_string()),
                }
            })
            .collect())
    }

    /// The last block against case `name`, printed and judged by nothing.
    fn distance(gpu: &Gpu, draft: &mut Dfly, set: &Set, name: &str) -> Result<(), GateError> {
        let far = stages(gpu, draft, set, name)?;
        let mut line = String::new();
        for ((stage, _), far) in BANDS.iter().zip(far) {
            line += &format!(" {stage} {:.3e}", far?);
        }
        let ids = set.u32s(&format!("{name}.ids"))?;
        println!("gate_hy4_dfly: from the file's BF16 weights (no clause):{line}; its ids {ids:?}");
        Ok(())
    }

    /// The head's logits, `[id][row]`, as `[row][id]`.
    fn by_row(logits: &[f32]) -> Vec<f32> {
        (0..WIDTH)
            .flat_map(|r| logits.iter().skip(r).step_by(WIDTH))
            .copied()
            .collect()
    }

    type Round = ([u32; WIDTH], [f32; WIDTH], Vec<u32>);

    /// One whole block: its ids, confidences and the logits' bits.
    fn block(
        gpu: &Gpu,
        draft: &mut Dfly,
        side: &mut Side<'_>,
        c: &Case,
        submit: Submit,
    ) -> Result<Round, GateError> {
        side.load(gpu, c)?;
        draft.submit = submit;
        let (mut ids, mut p) = ([0u32; WIDTH], [0f32; WIDTH]);
        draft.block(gpu, side, c.last, &mut ids, &mut p)?;
        let logits = draft.net().head().logits(gpu.stream(), WIDTH)?;
        Ok((ids, p, logits.iter().map(|v| v.to_bits()).collect()))
    }

    fn case_clauses(
        gpu: &Gpu,
        draft: &mut Dfly,
        side: &mut Side<'_>,
        set: &Set,
        c: &Case,
    ) -> Result<Vec<bool>, GateError> {
        let name = c.name;
        let eager = block(gpu, draft, side, c, Submit::Eager)?;
        let mut ok = stage_clauses(gpu, draft, set, name)?;
        ok.push(clause(
            &format!("{name} ids"),
            eager.0[..] == c.ids[..],
            &format!("{:?} (reference {:?})", eager.0, c.ids),
        ));
        let far = eager.1.iter().zip(&c.conf).map(|(a, b)| (a - b).abs());
        let far = far.fold(0f32, |m, d| if d.is_nan() { f32::NAN } else { m.max(d) });
        ok.push(clause(
            &format!("{name} conf"),
            far <= CONF_BAND,
            &format!("max_abs {far:.3e} (band {:.0e})", CONF_BAND),
        ));
        ok.push(clause(
            &format!("{name} store"),
            side.stores_kept(gpu, c)?,
            "the block's seven rows written, no other",
        ));
        let replay = block(gpu, draft, side, c, Submit::Graph)?;
        let nodes = draft.net().graph_nodes();
        ok.push(clause(
            &format!("{name} replay"),
            replay == eager && nodes.len() == 1,
            &format!("one capture of {nodes:?} nodes, the eager block's bits"),
        ));
        Ok(ok)
    }

    fn draft_clauses(
        gpu: &Gpu,
        mut draft: Dfly,
        side: &mut Side<'_>,
        c: &Case,
    ) -> Result<Vec<bool>, GateError> {
        side.load(gpu, c)?;
        draft.submit = Submit::Graph;
        let mut ids = [0u32; WIDTH + 1];
        // The target agrees with the first two drafted ids, then says another.
        ids[..2].copy_from_slice(&c.ids[..2]);
        ids[2] = (c.ids[2] + 1) % 2048;
        let mut t = Stand {
            gpu,
            side,
            ids,
            kept: Vec::new(),
        };
        let (mut out, mut p) = ([0u32; 3], [0f32; 3]);
        let n = Draft::<Stand<'_, '_>>::propose_p(&mut draft, &mut t, c.last, &mut out, &mut p)?;
        let near = p
            .iter()
            .zip(&c.conf)
            .all(|(a, b)| (a - b).abs() <= CONF_BAND);
        let mut ok = vec![clause(
            "draft propose_p",
            n == 3 && out[..] == c.ids[..3] && near,
            &format!("{n} ids {out:?}, p {p:.3?}"),
        )];
        let choosing = Chosen::<Stand<'_, '_>>::choosing(draft, Mode::Cost)?;
        let mut looped = Speculative::<_, { WIDTH + 1 }>::new(choosing);
        let mut kept = Vec::new();
        let done = Advance::pass(&mut looped, &mut t, c.last, &mut kept);
        ok.push(match done {
            Ok(done) => clause(
                "draft pass",
                t.kept == [done.rows.min(3)] && kept[..] == ids[..done.rows.min(3)],
                &format!("{} rows, kept {:?}, ids {kept:?}", done.rows, t.kept),
            ),
            Err(e) => clause("draft pass", false, &e.to_string()),
        });
        Ok(ok)
    }

    fn open_clauses(dir: &Path, facts: &Facts<'_>) -> Result<Vec<bool>, GateError> {
        let file = dir.join("model.safetensors");
        let by_name = hy4_draft::open(&file, facts)?;
        let mut ok = vec![clause(
            "open",
            by_name.file == file,
            &format!("the folder and {}", file.display()),
        )];
        let sparse_but = |l: usize| {
            let mut s = facts.sparse.to_vec();
            s[l] = false;
            s
        };
        let dense = sparse_but(33);
        for (name, t, why) in [
            (
                "open: another architecture",
                Facts {
                    arch: "qwen3moe",
                    ..*facts
                },
                "qwen3moe",
            ),
            (
                "open: another width",
                Facts {
                    hidden: 512,
                    ..*facts
                },
                "hidden width",
            ),
            (
                "open: another vocabulary",
                Facts {
                    vocab: 4096,
                    ..*facts
                },
                "vocabulary",
            ),
            (
                "open: another list width",
                Facts {
                    top_k: 2048,
                    ..*facts
                },
                "list width",
            ),
            (
                "open: a dense layer",
                Facts {
                    sparse: &dense,
                    ..*facts
                },
                "layer 33",
            ),
        ] {
            ok.push(refused(name, hy4_draft::open(dir, &t), why));
        }
        // Names can be wrong: the draft opens, and the seat hears whose the target says it is.
        let other = Facts {
            names: &["Huggingface", "Hy4-flash-Q4_K_M-00001-of-00002.gguf"],
            ..*facts
        };
        let said = other.unpaired().unwrap_or_default();
        let opened = hy4_draft::open(dir, &other);
        ok.push(clause(
            "open: another release",
            opened.is_ok() && said.contains("state Hy4,"),
            &format!("opened {}; {said:?}", opened.is_ok()),
        ));
        let tmp = std::env::temp_dir().join(format!("hy4-dfly-{}", std::process::id()));
        std::fs::create_dir_all(&tmp)?;
        for to in ["config.json", "a.safetensors", "b.safetensors"] {
            let from = if to == "config.json" {
                to
            } else {
                "model.safetensors"
            };
            std::os::unix::fs::symlink(dir.join(from), tmp.join(to))?;
        }
        std::fs::write(tmp.join("draft.gguf"), b"GGUF")?;
        ok.push(refused(
            "open: two draft files",
            hy4_draft::open(&tmp, facts),
            "2 files",
        ));
        ok.push(refused(
            "open: a GGUF file",
            hy4_draft::open(&tmp.join("draft.gguf"), facts),
            "GGUF",
        ));
        std::fs::remove_dir_all(&tmp)?;
        Ok(ok)
    }

    fn refusal_clauses(
        gpu: &Gpu,
        draft: &mut Dfly,
        side: &mut Side<'_>,
        c: &Case,
    ) -> Result<Vec<bool>, GateError> {
        let mut ok = Vec::new();
        let (mut ids, mut p) = ([0u32; WIDTH], [0f32; WIDTH]);
        draft.submit = Submit::Graph;
        side.load(gpu, c)?;
        side.seat.pos = u32::try_from(side.layers[0].cache.rows() - WIDTH + 1)?;
        let r = draft.block(gpu, side, c.last, &mut ids, &mut p);
        ok.push(refused("refusal: past the store", r, "a store of"));
        side.load(gpu, c)?;
        side.seat.row = PASS_ROWS - 1;
        // The row holds a length past the list, and its hidden row is NaN: the fault is what shows.
        let r = draft.block(gpu, side, c.last, &mut ids, &mut p);
        ok.push(refused("refusal: a list past its width", r, "key_count"));
        gpu.clear_fault()?;
        side.load(gpu, c)?;
        let r = draft.block(gpu, side, 2048, &mut ids, &mut p);
        ok.push(refused(
            "refusal: an id past the vocabulary",
            r,
            "no row 2048",
        ));
        Ok(ok)
    }

    /// A target's output matrix as a load holds it.
    enum Matrix<'a> {
        /// BF16 bits, `vocab · hidden`.
        Bf16(&'a [u16]),
        /// The code and scale planes of [`bf16_mxfp8_planes`].
        Mxfp8(&'a [u32], &'a [u32]),
    }

    /// The draft on the card beside a target's tensors.
    struct Loaded {
        /// Declared first: its head reads `_output` in place.
        draft: Dfly,
        _output: Vec<DeviceTensor<u32>>,
    }

    /// The draft of `file` over a target of the output matrix `matrix`, the output norm `norm` and
    /// the embedding rows `embed`.
    fn load(
        gpu: &Gpu,
        file: &DflyFile,
        matrix: &Matrix<'_>,
        norm: &[f32],
        embed: &EmbedRow<'_>,
    ) -> Result<Loaded, GateError> {
        let d = &file.d;
        let held = |words: &[u32]| {
            DeviceTensor::upload(gpu.stream(), words, d.vocab, words.len() / d.vocab)
        };
        let output = match matrix {
            Matrix::Bf16(bits) => {
                let pairs = bits.as_chunks::<2>().0.iter();
                let words = pairs.map(|p| u32::from(p[0]) | u32::from(p[1]) << 16);
                vec![held(&words.collect::<Vec<_>>())?]
            }
            Matrix::Mxfp8(qs, e) => vec![held(qs)?, held(e)?],
        };
        // SAFETY: `output` is this context's, and `Loaded` keeps it past the draft.
        let plane = |i: usize| unsafe { InPlace::new(&output[i], gpu.context()) };
        let head = match matrix {
            Matrix::Bf16(_) => TargetHead::Bf16InPlace(plane(0)),
            Matrix::Mxfp8(..) => TargetHead::Mxfp8InPlace {
                qs: plane(0),
                e: plane(1),
            },
        };
        let side = TargetSide {
            head,
            norm: (norm, 1e-5),
            embed,
        };
        let mut draft = Dfly::new(gpu, d, file, side)?;
        println!(
            "draft buffers {} B of the {SCRATCH_BUFFERS} the plan leaves them",
            draft.net().scratch_bytes()
        );
        draft.net_mut().arm_taps(gpu)?;
        Ok(Loaded {
            draft,
            _output: output,
        })
    }

    /// Clause `mxfp8 head`: a block over the output matrix `bits` as a load on a card with native FP8
    /// holds it, against the block over the same values as BF16, which holds an E4M3 value times a
    /// power of two whole. The two sum the same products in another order.
    fn mxfp8_head_clause(
        gpu: &Gpu,
        (file, norm, embed): (&DflyFile, &[f32], &EmbedRow<'_>),
        bits: &[u16],
        side: &mut Side<'_>,
        c: &Case,
    ) -> Result<bool, GateError> {
        let (rows, k) = (file.d.vocab, file.d.hidden);
        let bytes: Vec<u8> = bits.iter().flat_map(|b| b.to_le_bytes()).collect();
        let (qs, e) = bf16_mxfp8_planes(&bytes, rows, k)?;
        let byte = |plane: &[u32], i: usize| plane[i / 4] >> (8 * (i % 4)) & 0xff;
        let blocks = 4 * (e.len() / rows);
        let same: Vec<u16> = (0..rows * k)
            .map(|i| {
                let scale = block_scale(byte(&e, i / k * blocks + i % k / 32));
                ((e4m3_int(byte(&qs, i)) as f32 * scale).to_bits() >> 16) as u16
            })
            .collect();
        let mut run = |matrix: &Matrix<'_>| -> Result<_, GateError> {
            let Loaded { mut draft, _output } = load(gpu, file, matrix, norm, embed)?;
            let (ids, _, logits) = block(gpu, &mut draft, side, c, Submit::Eager)?;
            Ok((
                ids,
                logits.into_iter().map(f32::from_bits).collect::<Vec<_>>(),
            ))
        };
        let got = run(&Matrix::Mxfp8(&qs, &e))?;
        let want = run(&Matrix::Bf16(&same))?;
        let far = max_rel_err(&got.1, &want.1)?;
        let moved = same.iter().zip(bits).filter(|(a, b)| a != b).count();
        Ok(clause(
            "mxfp8 head",
            got.0 == want.0 && far <= HEAD_BAND && moved > 0,
            &format!(
                "ids {:?} (BF16 of the same values {:?}), logits {far:.3e} apart (band {HEAD_BAND:.0e}), \
                 {moved} of {} values rounded",
                got.0,
                want.0,
                bits.len()
            ),
        ))
    }

    fn opened(gpu: &Gpu, set: &TapSet, file: &DflyFile) -> Result<(), GateError> {
        println!(
            "gate_hy4_dfly: device {} — {} ({}), draft {}, {} layers over {:?}, block {WIDTH}",
            gpu.device_name()?,
            set.dir.display(),
            set.build.as_deref().unwrap_or("-"),
            file.file.display(),
            file.d.layers.len(),
            file.d.layers,
        );
        Ok(())
    }

    /// The seeded cut's clauses.
    fn seeded(gpu: &Gpu, sparse: &[bool]) -> Result<Vec<bool>, GateError> {
        let tapset = TapSet::named(&SEEDED, SET)?;
        let dir = tapset.dir.as_path();
        let facts = Facts {
            arch: TARGET,
            hidden: 256,
            vocab: 2048,
            top_k: 64,
            sparse,
            names: &["Hy4.1-flash"],
        };
        let file = hy4_draft::open(dir, &facts)?;
        let d = &file.d;
        opened(gpu, &tapset, &file)?;
        let set = Set {
            st: open(&dir.join("cases.safetensors"))?,
        };
        let cases: Vec<Case> = CASES
            .iter()
            .map(|c| Case::read(&set, c))
            .collect::<Result<_, _>>()?;
        let mut ok = open_clauses(dir, &facts)?;
        let t = open(&dir.join("target.safetensors"))?;
        let f32s = |name: &str| t.tensor(name).map(|t| t.data).map_err(|e| e.to_string());
        let table = f32s("token_embd.weight")?;
        let (bits, _) = t.bf16("output.weight").map_err(|e| e.to_string())?;
        let norm = f32s("output_norm.weight")?;
        let embed = |id: u32, out: &mut [f32]| row_of(&table, d.hidden, id, out);
        let Loaded { mut draft, _output } = load(gpu, &file, &Matrix::Bf16(bits), &norm, &embed)?;
        let rows = cases[0].store.len() / (d.layers.len() * ROW);
        let mut side = Side::new(gpu, (d.layers.len(), rows, d.top_k, d.hidden), &embed)?;
        for c in &cases {
            ok.extend(case_clauses(gpu, &mut draft, &mut side, &set, c)?);
        }
        ok.push(mxfp8_head_clause(
            gpu,
            (&file, &norm, &embed),
            bits,
            &mut side,
            &cases[1],
        )?);
        ok.extend(refusal_clauses(gpu, &mut draft, &mut side, &cases[1])?);
        ok.extend(draft_clauses(gpu, draft, &mut side, &cases[1])?);
        Ok(ok)
    }

    /// The released draft's clauses, over the folder `draft`.
    fn released(gpu: &Gpu, sparse: &[bool], draft: &Path) -> Result<Vec<bool>, GateError> {
        let tapset = TapSet::named(&RELEASED, RELEASED_SET)?;
        let facts = Facts {
            arch: TARGET,
            hidden: 3072,
            vocab: 120_832,
            top_k: 2048,
            sparse,
            names: &["Hy4.1-flash"],
        };
        let file = hy4_draft::open(draft, &facts)?;
        let d = &file.d;
        opened(gpu, &tapset, &file)?;
        let set = Set {
            st: open(&tapset.dir.join("cases.safetensors"))?,
        };
        let case = Case::read(&set, RELEASED_Q8_CASE)?;
        let mut bits = vec![0u16; d.vocab * d.hidden];
        let mut row = vec![0f32; d.hidden];
        for (id, dst) in (0u64..).zip(bits.chunks_exact_mut(d.hidden)) {
            seeded_row(Seeded::Output, id, &mut row);
            for (b, v) in dst.iter_mut().zip(&row) {
                *b = (v.to_bits() >> 16) as u16;
            }
        }
        let embed = |id: u32, out: &mut [f32]| {
            if id as usize >= d.vocab {
                return Err(GpuError::shape(
                    "the seeded embedding",
                    format!("no row {id}"),
                ));
            }
            seeded_row(Seeded::Embed, u64::from(id), out);
            Ok(())
        };
        let Loaded { mut draft, _output } = load(
            gpu,
            &file,
            &Matrix::Bf16(&bits),
            &vec![1.0; d.hidden],
            &embed,
        )?;
        let rows = case.store.len() / (d.layers.len() * ROW);
        let mut side = Side::new(gpu, (d.layers.len(), rows, d.top_k, d.hidden), &embed)?;
        let ok = case_clauses(gpu, &mut draft, &mut side, &set, &case)?;
        distance(gpu, &mut draft, &set, RELEASED_CASE)?;
        Ok(ok)
    }

    fn open(file: &Path) -> Result<Safetensors, GateError> {
        Ok(Safetensors::open(file).map_err(|e| e.to_string())?)
    }

    pub fn run() -> Result<(), GateError> {
        let mut args = std::env::args().skip(1);
        let draft = match (args.next().as_deref(), args.next(), args.next()) {
            (None, None, None) => None,
            (Some("--draft"), Some(folder), None) => Some(folder),
            _ => return Err("usage: gate_hy4_dfly [--draft FOLDER]".into()),
        };
        let gpu = Gpu::new()?;
        let sparse: Vec<bool> = (0..42).map(|l| l % 4 == 1).collect();
        let ok = match draft {
            None => seeded(&gpu, &sparse)?,
            Some(folder) => released(&gpu, &sparse, Path::new(&folder))?,
        };
        let failed = ok.iter().filter(|p| !**p).count();
        println!(
            "gate_hy4_dfly: {} — {} clauses, {failed} failed",
            verdict(failed == 0),
            ok.len()
        );
        if failed == 0 {
            Ok(())
        } else {
            Err(checks_failed())
        }
    }
}
