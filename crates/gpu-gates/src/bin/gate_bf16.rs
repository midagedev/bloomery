//! GPU gate for BF16 weights read in their words (`DevWeight::Bf16`, two
//! values a u32 word, the placed load's `CardFormat::Bf16Raw` under
//! `ModelTensors::bf16_words`): the dense site, the head, the head's row
//! list and the embedding lookup, on synthetic tensors written to a GGUF
//! and loaded through the engine's placed path (`ModelTensors::card_format`,
//! `placement::whole_on_card`, `Weights::load_rows`).
//!
//! The tensors: every value a BF16 of a random sign, exponent in 2^-20 to
//! 2^2 and significand, so every product with an activation (uniform on ±2)
//! is a normal f32. Every output is checked, over a NaN sentinel the launch
//! must overwrite:
//! - `written`: finite;
//! - `band`: within the derived band of the reference `Σ_j w_j x_j` in f64,
//!   `w` the host's widened values (`gguf::quant::dequant_row`);
//! - `bits`: equal bit for bit to the host rule of the walk the launch took, over the
//!   widened values. A launch's walk is read from its captured node (`entry`) and held to its
//!   want by name: rows of a multiple of 256 values run the vector walk
//!   (`runtime::hc_gated::card::bf16_vec_dot`: lane `L` takes eight consecutive values
//!   `256s + 8L + j` of each step `s`, one fused multiply-add each in increasing `j`, the
//!   steps in increasing `s`, then the warp butterfly), every other row and the tile the F32
//!   walk (`card::f32_dot`: lane `L` the values `32i + L` in increasing `i`, the same fused
//!   multiply-adds, the same butterfly). A clause holds two launches' outputs to one another only
//!   where both take one walk: `ids.full` (the row list against the full gemv), `by_name` (the
//!   m-column gemv against its columns alone, the wide GEMM against its rows alone) and
//!   `graph.bits` (a replay against the eager launch). A launch on another walk than its want
//!   prints FAIL on its `entry` clause and the run goes on to its summary: the walk's rule is
//!   read from the entry and the width (`walk_rule`), so no host rule is asked for a width it
//!   refuses by panic.
//!
//! 1. site: projection shapes (8,192 × 2,560, 2,560 × 4,096 and
//!    1,024 × 128), plus a 19 × 128 tail, through `site::gemv` at every
//!    width in 1..=8 (the token-major gemv), `site::resident_gemv` at one
//!    (the call GLM's `body::gemv` is) and `site::gemm` at 64 columns (the tile).
//!    On a compute capability 12 device that `site::gemm` runs the
//!    BF16-operand MMA product: its outputs are held to the operand band, and
//!    a subnormal first activation in column 1 leaves every other column's
//!    outputs their bits (`mma.neighbours`, `shared/dense_file.rs`); the bit
//!    checks then read the exact tile's outputs.
//! 2. f32: the same tensors loaded as f32 values (`Weights::load_where`,
//!    `CardFormat::Bf16AsF32`, the load of every body that does not set
//!    `bf16_words`) through the F32 site at 1..=8 and 64 columns: bit for bit
//!    the F32 rule (so the BF16 site's outputs where it takes the F32 walk),
//!    and each width's launch read from the captured
//!    node (`f32.entry`: `f32_gemv` at one column, `f32_gemv_mcol` to eight,
//!    `f32_tile_gemm` past them, which the bits cannot show). The BF16 tile
//!    (`bf16_tile_gemm`) at 1..=8 columns the same (`tile.bits`). A BF16 site
//!    over that F32 resident is refused by name. Each small site call
//!    captures as one graph node and replays bit for bit the eager output.
//! 3. join: two BF16 parts joined at load (`Weights::join_rows`) through
//!    `site::resident_gemv`, bit for bit the rule over the parts' rows; the
//!    same parts loaded as f32 values the same. Over each joint the dense
//!    calls by name hold their outputs to one another bit for bit
//!    (`by_name`, `shared/dense_file.rs`): the m-column gemv, the last part's
//!    rows alone through the wide GEMM, and rows past the joint refused by
//!    name.
//! 4. head: a BF16 `output.weight` of 4,099 rows through `head::Head` at one
//!    and three rows (`HeadNorm::Mixed`): its logits the rule of the walk its step's
//!    gemv launches bit for bit (`head.entry`),
//!    each row's token the host argmax; the Q8_0 head of the same shape the
//!    same against the Q8_0 rule (`card::q8_dot`), the shared path.
//! 5. ids: the head's row list (`Q8F32Kernels::enqueue_bf16_gemv_ids`, what
//!    the MTP draft's head runs over the target's BF16 `output`) and the same list over a
//!    128-wide tensor (the row walk's entry) at one and
//!    three columns, on the walk the full gemv takes (`ids.entry`): row `i` bit
//!    for bit the full head gemv's row `ids[i]`,
//!    over a list with repeats and the last row; an id past the matrix
//!    raises `FaultSite::TokenId` and writes its row NaN, the other rows
//!    their bits.
//! 6. embed: the token embedding through the common owner
//!    (`Q38Kernels::enqueue_embed_lookup`) in each resident form it reads: the
//!    BF16 words, Q8_0 planes, Q5_0 packed rows and Q4_K words each gather an
//!    id's row bit for bit against `dequant_row`, with each row's position and
//!    live key count and no fault; a table whose rows are not the unit's width
//!    is refused by name in every one of the four forms (`embed.width`), and a
//!    table of a form the owner does not read (the BF16 values widened to f32)
//!    is refused by name (`embed.form`).
//! 7. refusal: the BF16 tile refuses a row of 96 values (not a whole staged
//!    line) by name; the gemv runs it, every output checked as above.
//! 8. shape: the seven BF16 entries (the row and vector gemvs, the row lists, the tile, the
//!    embedding) compile with no local depot.
//!
//! The band. Every term enters its lane by one fused multiply-add of the
//! exact widened value, so a lane's sum has `k / 32` roundings on either walk
//! and the butterfly five more: `|ours − ref| ≤ γ(k/32 + 5) · Σ_j |w_j x_j|`, plus
//! the f64 reference's own `k · u64`.

#[path = "shared/dense_file.rs"]
mod dense_file;

fn main() -> std::process::ExitCode {
    bloomery_gpu_gates::exit_with("gate_bf16", gate::run())
}

mod gate {
    use crate::dense_file::{
        Decl, by_name, check, columns, decl, host_rows, mma_neighbours, q8_0_bytes,
    };
    use bloomery_gpu::DeviceBufferRaw;
    use bloomery_gpu::gemm::{Gemm32Kernels, GemmInput, GemmKernels, GemmRoute};
    use bloomery_gpu::head::{Head, HeadNorm};
    use bloomery_gpu::q8f32::Bf16GemvIdsArgs;
    use bloomery_gpu::q38::{EmbedIo, Q38Kernels};
    use bloomery_gpu::site::{self, SiteTy, SiteWeight, WideIn, WideKernels};
    use bloomery_gpu::weights::{DevWeight, Weights};
    use bloomery_gpu::{Fault, FaultSite, Gpu, GpuError, LAYER_NONE};
    use bloomery_gpu_gates::rounding::check_mma;
    use bloomery_gpu_gates::{
        GateError, GateRng, checks_failed, no_local_depot, par_map, verdict, write_gguf,
    };
    use cuda_core::{CudaStream, DeviceBuffer};
    use gguf::Split;
    use gguf::quant::GgmlType;
    use model::placement::{self, ModelTensor, ModelTensors, Role};
    use runtime::hc_gated::card::{bf16_vec_dot, f32_dot, q8_dot};
    use std::path::Path;

    const WHAT: &str = "gate_bf16";

    struct Shape {
        name: &'static str,
        rows: usize,
        k: usize,
        seed: u64,
    }

    const SHAPES: [Shape; 4] = [
        Shape {
            name: "blk.3.attn_q.weight",
            rows: 8192,
            k: 2560,
            seed: 0x5eed_b001,
        },
        Shape {
            name: "blk.3.attn_output.weight",
            rows: 2560,
            k: 4096,
            seed: 0x5eed_b002,
        },
        Shape {
            name: "blk.3.ssm_beta.weight",
            rows: 1024,
            k: 128,
            seed: 0x5eed_b003,
        },
        Shape {
            name: "blk.3.tail.weight",
            rows: 19,
            k: 128,
            seed: 0x5eed_b004,
        },
    ];

    /// Columns of the wide tile.
    const WIDE: usize = 64;
    /// The head's and the embedding's rows and width: a row count off the
    /// gemvs' blocks of eight rows (four rows for the `_vec` entries).
    const VOCAB: usize = 4099;
    const HIDDEN: usize = 2560;
    const HEAD: &str = bloomery_gpu::weights::HEAD_TENSOR;
    const EMBD: &str = "token_embd.weight";
    const JOIN: [(&str, usize); 2] = [("blk.3.join_a.weight", 96), ("blk.3.join_b.weight", 32)];
    const K96: &str = "blk.3.k96.weight";

    /// A host rule over one widened row and one activation column.
    type Dot = fn(&[f32], &[f32]) -> f32;

    /// The kernel the one node of a capture of `launch` runs: nothing runs, the capture only
    /// records. `None` for a capture of no kernel node or of several.
    fn entry_of(
        gpu: &Gpu,
        launch: impl FnOnce(&CudaStream) -> Result<(), GpuError>,
    ) -> Result<Option<String>, GateError> {
        let graph = gpu.capture(launch)?;
        Ok(match graph.nodes()?.as_slice() {
            [node] => node.kernel.as_ref().map(|k| k.name.clone()),
            _ => None,
        })
    }

    /// The BF16 gemv launch over rows of `k` values and `cols` columns of the placed words (an
    /// arena's 16-byte aligned tensors): the vector walk where `k` is a multiple of 256, the row
    /// walk where not. Stated here from the walk's own rule, not read from the engine's predicate.
    fn gemv_entry(k: usize, cols: usize) -> &'static str {
        match (k.is_multiple_of(256), cols) {
            (true, 1) => "bf16_gemv_1col_vec",
            (true, _) => "bf16_gemv_mcol_vec",
            (false, _) => "bf16_gemv",
        }
    }

    /// The row list's launch over rows of `k` values: the same walk as the gemv's.
    fn ids_entry(k: usize) -> &'static str {
        if k.is_multiple_of(256) {
            "bf16_gemv_ids_vec"
        } else {
            "bf16_gemv_ids"
        }
    }

    /// The host rule of the walk a launch of `entry` over rows of `k` values takes: the vector
    /// walk's for a `_vec` entry at a width it is defined at (a positive multiple of 256), the F32
    /// lane walk's for every other. An entry on the wrong walk is held to its want by name
    /// (`entry_clause`), so a `_vec` entry at another width reads the F32 rule here and its bits
    /// FAIL there; `bf16_vec_dot` is never asked for a width it panics on.
    fn walk_rule(entry: Option<&str>, k: usize) -> Dot {
        if entry.is_some_and(|e| e.ends_with("_vec")) && k > 0 && k.is_multiple_of(256) {
            bf16_vec_dot
        } else {
            f32_dot
        }
    }

    /// Prints one `entry` clause: the launch read from a capture against the launch wanted.
    fn entry_clause(ty: &str, tag: &str, got: Option<&str>, want: &str) -> bool {
        let pass = got == Some(want);
        println!(
            "{ty} clause={tag} entry={} want={want} {}",
            got.unwrap_or("-"),
            verdict(pass)
        );
        pass
    }

    /// Whether every output is `rule`'s bits; output `at` is row `r` of column `c` by `index(at)`.
    fn bits_rule(
        out: &[f32],
        index: &(dyn Fn(usize) -> (usize, usize) + Sync),
        rule: &(dyn Fn(usize, usize) -> f32 + Sync),
    ) -> bool {
        par_map(out.len(), |at| {
            let (r, c) = index(at);
            out[at].to_bits() == rule(r, c).to_bits()
        })
        .into_iter()
        .all(|same| same)
    }

    /// `n` BF16 values from `seed` as file bytes (little-endian halves).
    fn bf16_bytes(n: usize, seed: u64) -> Vec<u8> {
        let mut rng = GateRng(seed);
        (0..n)
            .flat_map(|_| {
                let sign = (rng.below(2) as u16) << 15;
                let exp = (127 - 20 + rng.below(23)) as u16;
                let bits = sign | exp << 7 | rng.below(128) as u16;
                bits.to_le_bytes()
            })
            .collect()
    }

    /// `rows` rows of `k` values of the 22-byte Q5_0 blocks or the 144-byte Q4_K super-blocks
    /// (`k` a multiple of 256) from `seed`: every byte random but the f16 scales (`d` at 0, and
    /// Q4_K's `dmin` at 2), positive and normal so no NaN or Inf enters.
    fn blocks_bytes(ty: GgmlType, rows: usize, k: usize, seed: u64) -> Vec<u8> {
        let (values, size, halves): (usize, usize, &[usize]) = match ty {
            GgmlType::Q5_0 => (32, 22, &[0]),
            GgmlType::Q4_K => (256, 144, &[0, 2]),
            other => panic!("blocks_bytes: {other} is not a type of this helper"),
        };
        assert!(
            k.is_multiple_of(values),
            "{k} values are not whole {ty} blocks"
        );
        let mut rng = GateRng(seed);
        let mut out = Vec::with_capacity(rows * k / values * size);
        for _ in 0..rows * k / values {
            let at = out.len();
            out.extend((0..size).map(|_| rng.below(256) as u8));
            for &h in halves {
                let bits = ((7 + rng.below(9)) << 10 | rng.below(1024)) as u16;
                out[at + h..at + h + 2].copy_from_slice(&bits.to_le_bytes());
            }
        }
        out
    }

    /// The role a tensor of this gate's files plays.
    fn role(name: &str) -> Role {
        match name {
            HEAD => Role::Head,
            EMBD => Role::TokenEmbedding,
            _ => Role::Attention,
        }
    }

    /// The tensors of `split` that `keep` names, each whole on card 0 in the
    /// format the placed load of a model whose `bf16_words` names every
    /// tensor gives it: a BF16 matrix in its words.
    fn load_placed(
        gpu: &Gpu,
        split: &Split,
        keep: impl Fn(&str) -> bool,
    ) -> Result<Weights, GateError> {
        let model = ModelTensors {
            tensors: split
                .iter_tensors()
                .map(|(_, t)| ModelTensor {
                    name: t.name.clone(),
                    shard: 0,
                    layer: t.name.starts_with("blk.").then_some(3),
                    role: role(&t.name),
                    ty: t.ty,
                    dims: t.dims.clone(),
                    file_bytes: t.nbytes,
                    gathered_rows: None,
                })
                .collect(),
            layers: 4,
            experts: 0,
            experts_used: 0,
            bf16_words: |_| true,
            dense_slab: None,
        };
        let rows = model
            .tensors
            .iter()
            .enumerate()
            .filter(|(_, t)| keep(&t.name))
            .map(|(i, t)| {
                placement::whole_on_card(i, t, 0, &model).map(|mut row| {
                    // This gate retains the BF16 head pins; gate_mxfp8 checks default conversion.
                    if t.name == HEAD && t.ty == GgmlType::BF16 {
                        let format = placement::CardFormat::Bf16Raw;
                        row.segments[0].format = placement::Format::Card(format);
                        row.segments[0].resident_bytes = format
                            .resident_bytes(t.ty, t.dims[0], t.dims[1])
                            .expect("fixed BF16 fixture dimensions");
                    }
                    row
                })
            })
            .collect::<Result<Vec<_>, _>>()
            .map_err(|e| format!("rows: {e}"))?;
        Ok(Weights::load_rows(gpu.stream(), split, &model, &rows, 0)?)
    }

    pub fn run() -> Result<(), GateError> {
        bloomery_levers::at_main(&[])?;
        let gpu = Gpu::new()?;
        println!("bf16 device={}", gpu.device_name()?);
        let dir = std::env::temp_dir().join(format!("bloomery-bf16-{}", std::process::id()));
        std::fs::create_dir_all(&dir)?;
        let outcome = cases(&gpu, &dir);
        let cleanup = std::fs::remove_dir_all(&dir).map_err(|e| format!("cleanup: {e}"));
        let mut ok = outcome?;
        cleanup?;
        ok &= no_local_depot(&[
            "bf16_gemv",
            "bf16_gemv_1col_vec",
            "bf16_gemv_mcol_vec",
            "bf16_gemv_ids",
            "bf16_gemv_ids_vec",
            "bf16_tile_gemm",
            "embed_rows_bf16",
        ])?;
        if ok { Ok(()) } else { Err(checks_failed()) }
    }

    fn cases(gpu: &Gpu, dir: &Path) -> Result<bool, GateError> {
        let mut decls: Vec<Decl> = SHAPES
            .iter()
            .map(|s| {
                let bytes = bf16_bytes(s.rows * s.k, s.seed);
                decl(s.name, GgmlType::BF16, (s.rows, s.k), bytes)
            })
            .collect();
        for (i, (name, rows)) in JOIN.iter().enumerate() {
            let bytes = bf16_bytes(rows * 256, 0x5eed_b010 + i as u64);
            decls.push(decl(name, GgmlType::BF16, (*rows, 256), bytes));
        }
        decls.push(decl(
            K96,
            GgmlType::BF16,
            (8, 96),
            bf16_bytes(8 * 96, 0x5eed_b020),
        ));
        let head = bf16_bytes(VOCAB * HIDDEN, 0x5eed_b030);
        decls.push(decl(HEAD, GgmlType::BF16, (VOCAB, HIDDEN), head));
        let embd = bf16_bytes(VOCAB * HIDDEN, 0x5eed_b031);
        decls.push(decl(EMBD, GgmlType::BF16, (VOCAB, HIDDEN), embd));
        let bf16_path = dir.join("bf16.gguf");
        write_gguf(&bf16_path, &[], &decls)?;
        let q8_decls = [
            decl(
                HEAD,
                GgmlType::Q8_0,
                (VOCAB, HIDDEN),
                q8_0_bytes(VOCAB, HIDDEN, 0x5eed_b040),
            ),
            decl(
                EMBD,
                GgmlType::Q8_0,
                (VOCAB, HIDDEN),
                q8_0_bytes(VOCAB, HIDDEN, 0x5eed_b041),
            ),
        ];
        let q8_path = dir.join("q8_0.gguf");
        write_gguf(&q8_path, &[], &q8_decls)?;
        // The token tables the nemotron_h_moe body reads beyond Q8_0 (Q5_0 rows, Q4_K at a width
        // of whole super-blocks): the embedding alone, as the owner reads it.
        let q5_decls = [decl(
            EMBD,
            GgmlType::Q5_0,
            (VOCAB, HIDDEN),
            blocks_bytes(GgmlType::Q5_0, VOCAB, HIDDEN, 0x5eed_b042),
        )];
        let q4k_decls = [decl(
            EMBD,
            GgmlType::Q4_K,
            (VOCAB, HIDDEN),
            blocks_bytes(GgmlType::Q4_K, VOCAB, HIDDEN, 0x5eed_b043),
        )];
        let q5_path = dir.join("q5_0.gguf");
        write_gguf(&q5_path, &[], &q5_decls)?;
        let q4k_path = dir.join("q4_k.gguf");
        write_gguf(&q4k_path, &[], &q4k_decls)?;
        let open = |p: &Path| Split::open(p).map_err(|e| format!("open {}: {e}", p.display()));
        let (split, q8_split) = (open(&bf16_path)?, open(&q8_path)?);
        let w = load_placed(gpu, &split, |_| true)?;
        let q8_w = load_placed(gpu, &q8_split, |_| true)?;
        let q5_w = load_placed(gpu, &open(&q5_path)?, |_| true)?;
        let q4k_w = load_placed(gpu, &open(&q4k_path)?, |_| true)?;

        let g32 = Gemm32Kernels::load(gpu.context())?;
        let gemm = GemmKernels::load(gpu.context())?;
        let mut route = GemmRoute::new(gpu.stream(), WIDE, 1)?;
        gemm.enqueue_route_dense(gpu.stream(), WIDE, &mut route, gpu.unlabelled_sink())?;
        let wide = (&g32, &gemm, &route);
        let host = |d: &Decl| host_rows(d.2, &d.3, d.1[1] as usize, d.1[0] as usize);

        let mut ok = true;
        for (s, d) in SHAPES.iter().zip(&decls) {
            ok &= site_case(gpu, wide, (&split, &w), s, &host(d))?;
        }
        let parts: Vec<Vec<f32>> = decls[SHAPES.len()..][..JOIN.len()]
            .iter()
            .flat_map(host)
            .collect();
        let joined = load_placed(gpu, &split, |n| JOIN.iter().any(|j| j.0 == n))?;
        let widened = Weights::load_where(gpu.stream(), &split, |n| JOIN.iter().any(|j| j.0 == n))?;
        let wide_at = (&g32, &gemm, &route, WIDE);
        ok &= join_case(gpu, wide_at, ("bf16", joined), &parts)?;
        ok &= join_case(gpu, wide_at, ("f32", widened), &parts)?;
        ok &= k96_case(gpu, &w, &host(&decls[SHAPES.len() + JOIN.len()]))?;
        let head_rows = host(&decls[SHAPES.len() + JOIN.len() + 1]);
        let embd_rows = host(&decls[SHAPES.len() + JOIN.len() + 2]);
        let q8_head = host(&q8_decls[0]);
        let q8_embd = host(&q8_decls[1]);
        ok &= head_case(gpu, &w, "bf16", &head_rows, None)?;
        ok &= head_case(gpu, &q8_w, "q8_0", &q8_head, Some(q8_dot))?;
        ok &= ids_case(gpu, &w, (HEAD, HIDDEN, VOCAB), &head_rows)?;
        // A width off the vector walk's 256: the row list's row walk, the other entry.
        let narrow = &SHAPES[2];
        ok &= ids_case(
            gpu,
            &w,
            (narrow.name, narrow.k, narrow.rows),
            &host(&decls[2]),
        )?;
        let q38 = Q38Kernels::load(gpu.context())?;
        let (q5_embd, q4k_embd) = (host(&q5_decls[0]), host(&q4k_decls[0]));
        let widened = Weights::load_where(gpu.stream(), &split, |n| n == EMBD)?;
        for (ty, table, rows) in [
            ("bf16", &w, &embd_rows),
            ("q8_0", &q8_w, &q8_embd),
            ("q5_0", &q5_w, &q5_embd),
            ("q4_k", &q4k_w, &q4k_embd),
        ] {
            ok &= embed_case(gpu, &q38, (ty, table), rows)?;
            ok &= embed_width_case(gpu, &q38, (ty, table))?;
        }
        ok &= embed_form_case(gpu, &q38, &widened)?;
        Ok(ok)
    }

    /// Clauses 1 and 2 at one shape (module doc).
    fn site_case(
        gpu: &Gpu,
        (g32, gemm, route): (&Gemm32Kernels, &GemmKernels, &GemmRoute),
        (split, w): (&Split, &Weights),
        s: &Shape,
        wf: &[Vec<f32>],
    ) -> Result<bool, GateError> {
        let stream = gpu.stream();
        let (name, rows, k) = (s.name, s.rows, s.k);
        let ty = site::file_site(split, WHAT, name, (rows, k), &[SiteTy::Bf16])?;
        site::site(w, WHAT, name, (rows, k), ty)?;
        let f32_w = Weights::load_where(stream, split, |n| n == name)?;
        let token_major = |at: usize| (at % rows, at / rows);
        let mut ok = true;
        // m = 0 marks the resident gemv's one column.
        for (i, m) in (0..=8).chain([WIDE]).enumerate() {
            let cols = m.max(1);
            let seed = s.seed ^ (0x1000 + i as u64);
            let (x, x_dev, mut y_dev) = columns(gpu, (cols, k, rows), seed, 1.0)?;
            let call = match m {
                0 => {
                    site::resident_gemv(gpu, w, name, &x_dev, &mut y_dev)?;
                    "resident_gemv"
                }
                WIDE => {
                    let x_in = WideIn {
                        q128: None,
                        q32: None,
                        f32: Some(&x_dev),
                    };
                    let kernels = WideKernels {
                        gemm,
                        g32: Some(g32),
                    };
                    let src = (ty, w, SiteWeight::Resident(name));
                    let table = (route, GemmInput::PerSlot);
                    site::gemm(gpu, &kernels, src, rows, &x_in, table, m, &mut y_dev)?;
                    if bloomery_gpu::dense_mma(gpu.context())? {
                        stream.synchronize()?;
                        let mma = y_dev.to_host_vec(stream)?;
                        ok &= check_mma(name, (&mma, &x, k), wf);
                        let tag = format!("shape={name} rows={rows} k={k} m={m}");
                        ok &= mma_neighbours(
                            gpu,
                            &kernels,
                            (src, route),
                            (&x, k, rows),
                            ("bf16", &tag),
                        )?;
                        // PIN(2026-10-22): the BF16 operand rounding of a compute capability 12
                        // device replaces the site's F32 bit contract with the band/KL check above;
                        // the exact tile's output replaces the site's here, so the bit checks below
                        // hold for the exact tile only.
                        gpu.q8f32().enqueue_bf16_tile(
                            stream,
                            w.bf16(WHAT, name)?,
                            &x_dev,
                            m,
                            &mut y_dev,
                        )?;
                    }
                    "gemm"
                }
                _ => {
                    site::gemv(gpu, g32, (ty, w, name), &x_dev, m, &mut y_dev)?;
                    "gemv"
                }
            };
            stream.synchronize()?;
            let y = y_dev.to_host_vec(stream)?;
            let tag = format!("shape={name} rows={rows} k={k} call={call} m={cols}");
            // The walk the call took, read from its captured node (nothing runs): its host rule
            // is the one the bits are held to, and the launch is held to its want by name.
            let entry = match m {
                0 => entry_of(gpu, |_| {
                    site::resident_gemv(gpu, w, name, &x_dev, &mut y_dev)
                })?,
                WIDE => None,
                _ => entry_of(gpu, |_| {
                    site::gemv(gpu, g32, (ty, w, name), &x_dev, m, &mut y_dev)
                })?,
            };
            let f32_rule = |r: usize, c: usize| f32_dot(&wf[r], &x[c * k..][..k]);
            let dot: Dot = if m == WIDE {
                f32_dot
            } else {
                walk_rule(entry.as_deref(), k)
            };
            let rule = |r: usize, c: usize| dot(&wf[r], &x[c * k..][..k]);
            if m != WIDE {
                ok &= entry_clause(
                    "bf16",
                    &format!("site.entry {tag}"),
                    entry.as_deref(),
                    gemv_entry(k, cols),
                );
            }
            ok &= check(("bf16", "site"), &tag, (&y, &x, k), wf, &token_major, &rule);
            {
                // PIN(2026-12-19): `f32.bits` and `tile.bits` held the BF16 site's outputs equal
                // to another launch's. A BF16 gemv over rows of a multiple of 256 values walks
                // the vector order (`bf16_vec_walk`, `site.entry` names the launch), the F32 site
                // and the tile the F32 lane order, so those two outputs are different sums of
                // the same terms and no longer equal to one another. Each launch is held to its
                // own host rule instead: the BF16 site to the rule of the walk it took
                // (`site.bits`), the F32 site and the tile to `f32_dot` (here), every one bit
                // for bit. Where the BF16 site takes the row walk its rule is `f32_dot` and the
                // old equality follows from these clauses. FAIL-first: the tree before this
                // change fails 58 clauses of this gate, and a kernel or a rule in the wrong
                // order fails its `bits` clause.
                // The F32 site over the values loaded as f32: the F32 rule's bits.
                let mut f_dev = DeviceBuffer::from_host(stream, &vec![f32::NAN; cols * rows])?;
                site::gemv(
                    gpu,
                    g32,
                    (SiteTy::F32, &f32_w, name),
                    &x_dev,
                    cols,
                    &mut f_dev,
                )?;
                stream.synchronize()?;
                let f = f_dev.to_host_vec(stream)?;
                let same = bits_rule(&f, &token_major, &f32_rule);
                println!(
                    "bf16 clause=f32.bits {tag} the f32 site's outputs equal the F32 rule={same} {}",
                    verdict(same)
                );
                ok &= same;
                // The F32 site's launch by width, from the captured node.
                let want = match cols {
                    1 => "f32_gemv",
                    2..=8 => "f32_gemv_mcol",
                    _ => "f32_tile_gemm",
                };
                let got = entry_of(gpu, |_| {
                    site::gemv(
                        gpu,
                        g32,
                        (SiteTy::F32, &f32_w, name),
                        &x_dev,
                        cols,
                        &mut f_dev,
                    )
                })?;
                ok &= entry_clause("bf16", &format!("f32.entry {tag}"), got.as_deref(), want);
                if (1..=8).contains(&m) {
                    // Poisoned again, so a tile that skips a write cannot pass on the site's values.
                    f_dev = DeviceBuffer::from_host(stream, &vec![f32::NAN; cols * rows])?;
                    gpu.q8f32().enqueue_bf16_tile(
                        stream,
                        w.bf16(WHAT, name)?,
                        &x_dev,
                        m,
                        &mut f_dev,
                    )?;
                    stream.synchronize()?;
                    let tile = f_dev.to_host_vec(stream)?;
                    let same = bits_rule(&tile, &token_major, &f32_rule);
                    println!(
                        "bf16 clause=tile.bits {tag} equal the F32 rule={same} {}",
                        verdict(same)
                    );
                    ok &= same;
                }
            }
            if (1..=8).contains(&m) {
                y_dev.zero_raw(stream)?;
                stream.synchronize()?;
                let graph =
                    gpu.capture(|_| site::gemv(gpu, g32, (ty, w, name), &x_dev, m, &mut y_dev))?;
                graph.launch(stream)?;
                stream.synchronize()?;
                let replay = y_dev.to_host_vec(stream)?;
                let same = bloomery_gpu_gates::bits_equal(&replay, &y);
                let pass = same && graph.node_count() == 1;
                println!(
                    "bf16 clause=graph.bits {tag} equal={same} nodes={} {}",
                    graph.node_count(),
                    verdict(pass)
                );
                ok &= pass;
            }
        }
        let got = site::site(&f32_w, WHAT, name, (rows, k), ty);
        let refused = got
            .as_ref()
            .is_err_and(|e| e.to_string().contains(name) && e.to_string().contains("as F32"));
        println!(
            "bf16 clause=f32.refusal tensor={name} a bf16 site over the f32 resident: {} {}",
            match &got {
                Ok(()) => "accepted".to_owned(),
                Err(e) => e.to_string(),
            },
            verdict(refused)
        );
        Ok(ok && refused)
    }

    /// Clause 3 (module doc), over the parts resident as `tag`.
    fn join_case(
        gpu: &Gpu,
        wide: (&Gemm32Kernels, &GemmKernels, &GemmRoute, usize),
        (tag, mut w): (&str, Weights),
        wf: &[Vec<f32>],
    ) -> Result<bool, GateError> {
        const JOINT: &str = "derived.bf16_joint";
        let stream = gpu.stream();
        w.join_rows(stream, &JOIN.map(|(n, _)| n), JOINT.to_string())?;
        let (rows, k) = (wf.len(), 256);
        let (x, x_dev, mut y_dev) = columns(gpu, (1, k, rows), 0x5eed_b011, 1.0)?;
        site::resident_gemv(gpu, &w, JOINT, &x_dev, &mut y_dev)?;
        stream.synchronize()?;
        let y = y_dev.to_host_vec(stream)?;
        let shown = format!("parts={} rows={rows} k={k} m=1", JOIN.len());
        // The joint's launch, read from its captured node: the BF16 joint on the walk its row
        // width takes, the widened one the F32 gemv.
        let entry = entry_of(gpu, |_| {
            site::resident_gemv(gpu, &w, JOINT, &x_dev, &mut y_dev)
        })?;
        let want = if tag == "bf16" {
            gemv_entry(k, 1)
        } else {
            "f32_gemv"
        };
        let entry_ok = entry_clause(tag, &format!("join.entry {shown}"), entry.as_deref(), want);
        let dot = walk_rule(entry.as_deref(), k);
        let rule = |r: usize, c: usize| dot(&wf[r], &x[c * k..][..k]);
        let joined = check((tag, "join"), &shown, (&y, &x, k), wf, &|at| (at, 0), &rule);
        let part = (JOIN[0].1, JOIN[1].1);
        let named = by_name(gpu, wide, (tag, &w, JOINT), (rows, k), part, 0x5eed_b012)?;
        Ok(entry_ok && joined && named)
    }

    /// Clause 7 (module doc).
    fn k96_case(gpu: &Gpu, w: &Weights, wf: &[Vec<f32>]) -> Result<bool, GateError> {
        let stream = gpu.stream();
        let words = w.bf16(WHAT, K96)?;
        let x_host = [0.5f32; 2 * 96];
        let x = DeviceBuffer::from_host(stream, &x_host)?;
        let mut y = DeviceBuffer::from_host(stream, &[f32::NAN; 2 * 8])?;
        gpu.q8f32()
            .enqueue_bf16_gemv(stream, words, &x, 2, &mut y)?;
        stream.synchronize()?;
        let got = y.to_host_vec(stream)?;
        let rule = |r: usize, c: usize| f32_dot(&wf[r], &x_host[c * 96..][..96]);
        let gemv_ok = check(
            ("bf16", "k96"),
            "rows=8 k=96 m=2",
            (&got, &x_host, 96),
            wf,
            &|at| (at / 2, at % 2),
            &rule,
        );
        for m in 1..=8 {
            let (host, input, mut output) = columns(gpu, (m, 96, 8), 0x5eed_b021, 1.0)?;
            site::resident_gemv_cols(gpu, None, (w, K96), &input, m, &mut output)?;
            stream.synchronize()?;
            let got = output.to_host_vec(stream)?;
            let rule = |r: usize, c: usize| f32_dot(&wf[r], &host[c * 96..][..96]);
            if !check(
                ("bf16", "k96.site"),
                &format!("rows=8 k=96 m={m}"),
                (&got, &host, 96),
                wf,
                &|at| (at % 8, at / 8),
                &rule,
            ) {
                return Err(checks_failed());
            }
        }
        let tile = gpu.q8f32().enqueue_bf16_tile(stream, words, &x, 2, &mut y);
        let mma = gpu.q8f32().enqueue_bf16_mma(stream, words, &x, 2, &mut y);
        stream.synchronize()?;
        let pass = gemv_ok
            && [&tile, &mma]
                .iter()
                .all(|r| r.as_ref().is_err_and(|e| e.to_string().contains("96")));
        println!(
            "bf16 clause=refusal k=96 gemv_outputs={gemv_ok} tile={:?} mma={:?} {}",
            tile.as_ref().map_err(ToString::to_string),
            mma.as_ref().map_err(ToString::to_string),
            verdict(pass)
        );
        Ok(pass)
    }

    /// The host argmax of each of `m` rows of `logits` (`[v·m + c]`): the
    /// first largest.
    fn argmax(logits: &[f32], m: usize) -> Vec<u32> {
        (0..m)
            .map(|c| {
                let mut best = 0;
                for v in 1..logits.len() / m {
                    if logits[v * m + c] > logits[best * m + c] {
                        best = v;
                    }
                }
                best as u32
            })
            .collect()
    }

    /// Clause 4 at one head type (module doc). `dot` is the type's one rule; a BF16 head has
    /// none (`None`): its rule is the walk's whose gemv the captured step launches.
    fn head_case(
        gpu: &Gpu,
        w: &Weights,
        ty: &str,
        wf: &[Vec<f32>],
        dot: Option<Dot>,
    ) -> Result<bool, GateError> {
        let mut ok = true;
        for m in [1, 3] {
            let mut head = Head::with_norm(gpu, w, 1e-6, m, HeadNorm::Mixed)?;
            let mut rng = GateRng(0x5eed_b050 + m as u64);
            let x: Vec<f32> = (0..m * HIDDEN).map(|_| rng.uni(-2.0, 2.0)).collect();
            head.set_input(gpu, &x)?;
            let tag = format!("type={ty} rows={VOCAB} k={HIDDEN} m={m}");
            let dot = match dot {
                Some(dot) => dot,
                None => {
                    let graph = gpu.capture(|_| head.enqueue(gpu, w))?;
                    let gemv = graph.nodes()?.into_iter().find_map(|node| {
                        node.kernel
                            .map(|k| k.name)
                            .filter(|name| name.starts_with("bf16_gemv"))
                    });
                    ok &= entry_clause(
                        "bf16",
                        &format!("head.entry {tag}"),
                        gemv.as_deref(),
                        gemv_entry(HIDDEN, m),
                    );
                    walk_rule(gemv.as_deref(), HIDDEN)
                }
            };
            head.enqueue(gpu, w)?;
            let tokens = head.tokens(gpu)?;
            let logits = head.logits_to_host(gpu)?;
            let rule = |r: usize, c: usize| dot(&wf[r], &x[c * HIDDEN..][..HIDDEN]);
            let row_major = |at: usize| (at / m, at % m);
            ok &= check(
                ("bf16", "head"),
                &tag,
                (&logits, &x, HIDDEN),
                wf,
                &row_major,
                &rule,
            );
            let want = argmax(&logits, m);
            let pass = tokens == want;
            println!(
                "bf16 clause=head.tokens {tag} tokens={tokens:?} argmax={want:?} {}",
                verdict(pass)
            );
            ok &= pass;
        }
        Ok(ok)
    }

    /// Clause 5 (module doc) over tensor `name` of `n` rows of `k` values, `wf` its widened rows.
    fn ids_case(
        gpu: &Gpu,
        w: &Weights,
        (name, k, n): (&str, usize, usize),
        wf: &[Vec<f32>],
    ) -> Result<bool, GateError> {
        let stream = gpu.stream();
        let words = w.bf16(WHAT, name)?;
        let mut rng = GateRng(0x5eed_b060);
        let mut ids: Vec<u32> = (0..34).map(|_| rng.below(n) as u32).collect();
        ids.extend([n as u32 - 1, ids[3], 0]);
        let ids_dev = DeviceBuffer::from_host(stream, &ids)?;
        let mut ok = true;
        for m in [1, 3] {
            let (x, x_dev, mut full) = columns(gpu, (m, k, n), 0x5eed_b061 + m as u64, 1.0)?;
            gpu.q8f32()
                .enqueue_bf16_gemv(stream, words, &x_dev, m, &mut full)?;
            let mut y = DeviceBuffer::from_host(stream, &vec![f32::NAN; ids.len() * m])?;
            let launch = |y: &mut DeviceBuffer<f32>| {
                let args = Bf16GemvIdsArgs {
                    w: words,
                    ids: &ids_dev,
                    rows: ids.len(),
                    x: &x_dev,
                    m,
                    y,
                };
                gpu.q8f32()
                    .enqueue_bf16_gemv_ids(stream, args, gpu.unlabelled_sink())
            };
            launch(&mut y)?;
            stream.synchronize()?;
            // The row list's walk, read from its captured node (nothing runs): its host rule.
            let entry = entry_of(gpu, |_| launch(&mut y))?;
            let (full, y) = (full.to_host_vec(stream)?, y.to_host_vec(stream)?);
            let same = (0..ids.len() * m)
                .all(|at| y[at].to_bits() == full[ids[at / m] as usize * m + at % m].to_bits());
            let fault = gpu.take_fault()?;
            let dot = walk_rule(entry.as_deref(), k);
            let rule = |r: usize, c: usize| dot(&wf[r], &x[c * k..][..k]);
            let listed = |at: usize| (ids[at / m] as usize, at % m);
            let tag = format!("rows={} k={k} m={m}", ids.len());
            ok &= entry_clause(
                "bf16",
                &format!("ids.entry {tag}"),
                entry.as_deref(),
                ids_entry(k),
            );
            ok &= check(("bf16", "ids"), &tag, (&y, &x, k), wf, &listed, &rule);
            let pass = same && fault.is_none();
            println!(
                "bf16 clause=ids.full {tag} each row the full head's row ids[i] equal={same} \
                 fault={fault:?} {}",
                verdict(pass)
            );
            ok &= pass;
        }
        // An id past the matrix: its row NaN and a raise, the other row its bits.
        let bad = DeviceBuffer::from_host(stream, &[5u32, n as u32])?;
        let (_, x_dev, mut full) = columns(gpu, (1, k, n), 0x5eed_b064, 1.0)?;
        gpu.q8f32()
            .enqueue_bf16_gemv(stream, words, &x_dev, 1, &mut full)?;
        let mut y = DeviceBuffer::from_host(stream, &[0.0f32; 2])?;
        let args = Bf16GemvIdsArgs {
            w: words,
            ids: &bad,
            rows: 2,
            x: &x_dev,
            m: 1,
            y: &mut y,
        };
        gpu.q8f32()
            .enqueue_bf16_gemv_ids(stream, args, gpu.unlabelled_sink())?;
        stream.synchronize()?;
        let (full, y) = (full.to_host_vec(stream)?, y.to_host_vec(stream)?);
        let fault = gpu.take_fault()?;
        let want = Some(Fault::of_sites(LAYER_NONE, &[FaultSite::TokenId]));
        let pass = y[0].to_bits() == full[5].to_bits() && y[1].is_nan() && fault == want;
        println!(
            "bf16 clause=ids.past id={n} k={k} rows={y:?} fault={fault:?} want={want:?} {}",
            verdict(pass)
        );
        Ok(ok && pass)
    }

    /// The resident form each table type of clause 6 is read as.
    fn resident_as(w: &Weights, ty: &str) -> bool {
        matches!(
            (ty, w.get(EMBD)),
            ("bf16", Some(DevWeight::Bf16 { .. }))
                | ("q8_0", Some(DevWeight::Q8_0 { .. }))
                | ("q5_0", Some(DevWeight::Q5_0 { .. }))
                | (
                    "q4_k",
                    Some(DevWeight::KQuant {
                        ty: GgmlType::Q4_K,
                        ..
                    })
                )
        )
    }

    /// A lookup's outputs on the host: the rows, the positions and the key count.
    type Looked = (Vec<f32>, Vec<u32>, Vec<u32>);

    /// One `enqueue_embed_lookup` of `ids` from `w`'s token table over `width` values a row:
    /// the outputs read back, or the owner's refusal.
    fn lookup(
        gpu: &Gpu,
        q38: &Q38Kernels,
        w: &Weights,
        (ids, pos0, first, width): (&[u32], u32, usize, usize),
    ) -> Result<Looked, bloomery_gpu::GpuError> {
        let stream = gpu.stream();
        let ids_dev = DeviceBuffer::from_host(stream, ids)?;
        let pos0_dev = DeviceBuffer::from_host(stream, &[pos0])?;
        let mut y = DeviceBuffer::from_host(stream, &vec![f32::NAN; ids.len() * HIDDEN])?;
        let mut pos = DeviceBuffer::from_host(stream, &vec![0u32; ids.len()])?;
        let mut n_keys = DeviceBuffer::from_host(stream, &vec![0u32; ids.len()])?;
        q38.enqueue_embed_lookup(
            gpu,
            WHAT,
            (w, EMBD),
            EmbedIo {
                ids: &ids_dev,
                pos0: &pos0_dev,
                first,
                width,
                y: &mut y,
                pos: &mut pos,
                n_keys: &mut n_keys,
            },
        )?;
        stream.synchronize()?;
        Ok((
            y.to_host_vec(stream)?,
            pos.to_host_vec(stream)?,
            n_keys.to_host_vec(stream)?,
        ))
    }

    /// Clause 6's gather at one table type (module doc).
    fn embed_case(
        gpu: &Gpu,
        q38: &Q38Kernels,
        (ty, w): (&str, &Weights),
        rows: &[Vec<f32>],
    ) -> Result<bool, GateError> {
        let ids = [0u32, 17, VOCAB as u32 - 1, 5, 17];
        let (pos0, first) = (7u32, 2usize);
        let (y, pos, n_keys) = match lookup(gpu, q38, w, (&ids, pos0, first, HIDDEN)) {
            Ok(got) => got,
            Err(e) => {
                println!(
                    "bf16 clause=embed type={ty} the owner refused the table: {e} {}",
                    verdict(false)
                );
                return Ok(false);
            }
        };
        let fault = gpu.take_fault()?;
        let bits = ids.iter().enumerate().all(|(t, &id)| {
            y[t * HIDDEN..][..HIDDEN]
                .iter()
                .zip(&rows[id as usize])
                .all(|(a, b)| a.to_bits() == b.to_bits())
        });
        let want_pos: Vec<u32> = (0..ids.len() as u32)
            .map(|t| pos0 + first as u32 + t)
            .collect();
        let want_keys: Vec<u32> = want_pos.iter().map(|p| p + 1).collect();
        let resident = resident_as(w, ty);
        let pass = bits && pos == want_pos && n_keys == want_keys && fault.is_none() && resident;
        println!(
            "bf16 clause=embed type={ty} ids={ids:?} rows_bit_equal={bits} pos={pos:?} \
             n_keys={n_keys:?} fault={fault:?} read_as_{ty}={resident} {}",
            verdict(pass)
        );
        Ok(pass)
    }

    /// Clause 6's width refusal at one table type: a unit whose rows hold more values than the
    /// table's is refused, the table named, and the outputs left unwritten.
    fn embed_width_case(
        gpu: &Gpu,
        q38: &Q38Kernels,
        (ty, w): (&str, &Weights),
    ) -> Result<bool, GateError> {
        let refused = lookup(gpu, q38, w, (&[0u32, 1], 7, 0, HIDDEN + 256)).err();
        let text = refused.as_ref().map(ToString::to_string);
        let named = text.as_deref().is_some_and(|t| {
            t.contains(EMBD) && t.contains(&format!("rows are {HIDDEN} values wide"))
        });
        let pass = named && gpu.take_fault()?.is_none();
        println!(
            "bf16 clause=embed.width type={ty} unit_width={} refusal={text:?} {}",
            HIDDEN + 256,
            verdict(pass)
        );
        Ok(pass)
    }

    /// Clause 6's form refusal: the BF16 values widened to f32 are a form the owner does not
    /// read, refused by name with the forms it does.
    fn embed_form_case(gpu: &Gpu, q38: &Q38Kernels, widened: &Weights) -> Result<bool, GateError> {
        let refused = lookup(gpu, q38, widened, (&[0u32, 1], 7, 0, HIDDEN)).err();
        let text = refused.as_ref().map(ToString::to_string);
        let named = text
            .as_deref()
            .is_some_and(|t| t.contains(EMBD) && t.contains("Q5_0 packed rows"));
        let pass = named && gpu.take_fault()?.is_none();
        println!(
            "bf16 clause=embed.form type=f32 refusal={text:?} {}",
            verdict(pass)
        );
        Ok(pass)
    }
}
