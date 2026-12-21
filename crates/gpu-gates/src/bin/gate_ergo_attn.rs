//! GPU gate for Amazon Ergo's attention on the card: the head-128 binding
//! (`bloomery_gpu::attention_h128`) over the cut's GGUF twin (`refset::arch::ergo::MODEL`, the
//! file the sets were dumped from), its four layers loaded as the body loads them — the fused q|k|v
//! stack cut into three resident stems (`split_fused_qkv`), 64 query heads over 8 key heads of
//! 128, the q/k head norms, a NORM-pair turn at base 1e6 on the window-512 layers 0–2 over a
//! 1,024-row ring, and no turn on the full layer 3 over the plane — against mainline llama.cpp's
//! node dumps (refset family `lcpp-ergo`, sets a–e, `src/models/ergo.cpp` at 9cc2807ba: the CPU
//! backend, an f16 KV cache, `-fa on`).
//!
//! Every comparison is `max_rel_err` (`max|got − want| / max|want|`) of one node of one layer and
//! occurrence against a band, the rule of the nearest family's attention gate,
//! `gate_inkling2_attn` (Inkling 2: head 128, llama.cpp's frozen sets on the fixture, a card
//! re-dot in f64 and the vendor's `kqv_out`).
//!
//! 1. `kinds`: the four bindings' turn, window, rows and chunk — NORM pairs, 512, 1,024 rows and a
//!    chunk of 513 on layers 0–2 (a prompt batch of 512 fits one append-then-attend chunk), no
//!    turn, no window and the plane on layer 3; and a binding loaded over the fused stack before
//!    the split is refused naming `split_fused_qkv`.
//! 2. `norm` (set a): stage 1 from the layer's stream — the token embedding's rows of the prompt
//!    for layer 0 (the file's Q8_0 rows, dequantized), `l_out` of the layer before for the others —
//!    against `attn_norm` within [`NORM_BAND`].
//! 3. `qkv` (set a): stage 2 from the dumped `attn_norm` against `Qcur` (occurrence 0, the
//!    projection), `Kcur` (0) and `Vcur` within [`PROJ_BAND`].
//! 4. `heads` (set a): stage 3 with an identity table (every cos 1, sin 0: the NORM turn returns
//!    its pair unchanged) against `Qcur_normed` and `Kcur_normed` on the window layers, and with
//!    the layer's table against `Qcur` and `Kcur` occurrence 1 (turned on the window layers,
//!    normed alone on the NoPE layer) within [`PROJ_BAND`].
//! 5. `redot` (sets a and e): the card's attention rows against an f64 attention over the card's
//!    own turned query rows and its f16 cache (the ring's rows read at `p mod rows`), over the
//!    gate's own window — the last 512 keys, `p1 − p0 < 512` (`src/llama-hparams.h`) — within
//!    [`REDOT_BAND`].
//! 6. `kqv` (sets a and e): the card's attention rows against the dumped `kqv_out` within
//!    [`KQV_BAND`]; set e (1,207 ids, three ubatches of 512, 512 and 183) runs each layer's
//!    ubatches in order through one cache, stage 1 from the stream, so its last two ubatches'
//!    window rows read across the 512-key edge and, on the ring, rows the third ubatch wrapped.
//! 7. `post` (sets a–d): stage 4 (the O projection) and an RMS norm by `post_attention_norm`
//!    against `attn_post_norm` (the last row alone on layer 3, which gathers its output rows)
//!    within [`POST_BAND`].
//!
//! Each (set, layer) ends with the fault word clean.
//!
//! The FAIL-first mutants this gate holds red, one a contract: (a) the NORM-pair turn read as the
//! NeoX turn in admission — `kinds` and `heads` occurrence 1 of the window layers; (b) the partner
//! shuffle at `xor 2` — `heads` occurrence 1 of the window layers (the identity table leaves the
//! partner unread, so `Qcur_normed` holds); (c) the ring row at `min(p, rows − 1)` instead of
//! `p mod rows` — set e's `kqv` of the third ubatch on the window layers (the re-dot reads the same
//! ring, so it agrees: the ring's placement is held by `kqv` alone); (d) the fused stack's k and v
//! parts swapped — `qkv`'s `Kcur` and `Vcur`; (e) a window of 513 in the gate's re-dot — `redot` of
//! set e's window layers past position 512.

#[cfg(feature = "gpu")]
fn main() -> std::process::ExitCode {
    bloomery_gpu_gates::exit_with("gate_ergo_attn", gate::run())
}

#[cfg(feature = "gpu")]
mod gate {
    use bloomery_gpu::Gpu;
    use bloomery_gpu::attention_h128::{Binding, Cache, Kernels, Scratch, Turn, split_fused_qkv};
    use bloomery_gpu::rope_table::{RopeRows, RopeSpec, RopeTable};
    use bloomery_gpu::weights::Weights;
    use bloomery_gpu_gates::{
        GateError, RefManifest, checks_failed, max_rel_err, par_map, verdict,
    };
    use cuda_core::DeviceBuffer;
    use gguf::Split;
    use gguf::quant::half_to_f32;
    use model::arch::ergo::names as ergo_names;
    use model::arch::models::{Gqa, Mixer, ModelSpec};
    use model::arch::names;
    use refset::arch::ergo::{self, Tap, tap_named, tap_values, ubatch_rows};
    use std::time::Duration;

    const NAME: &str = "gate_ergo_attn";
    /// The cache's positions: past set e's 1,207.
    const CTX: usize = 2048;
    /// The scratch's rows: the dump's ubatch.
    const ROWS: usize = 512;
    const HEAD: usize = 128;
    /// The window of Ergo's sliding layers, the gate's own (`src/llama-hparams.h`: a key at `p0`
    /// is masked from the query at `p1` when `p1 − p0 >= n_swa`).
    const WINDOW: usize = 512;

    /// [derived] The input RMS norm against the CPU's: both f32 over the same 8,192 values, the
    /// CPU's sum in f64 and the card's a tree in f32 (≲ 13 · 2^-24 of the mean), the scale and
    /// the gain's product rounded in another order (2 ulp): ~1e-6 of a value; 1e-5 is ten times.
    const NORM_BAND: f32 = 1e-5;
    /// [derived] A Q8_0 projection against the CPU's: the weight codes and scales are the file's
    /// on both sides and the activations are Q8_0 blocks of 32 on both, but the CPU stores each
    /// block's scale as f16 (≤ 2^-12 of it a block) where the card keeps the f32, and turns the
    /// codes by `x · (127/amax)` to nearest even where the card divides by `amax/127` and rounds
    /// half away (a code apart where the two land on either side of a half). Block terms of
    /// random sign leave ≲ 2^-12 of an output; with the code flips, 2 · 2^-11 ≈ 1e-3 holds both.
    /// The head norms and the turn add ~1 ulp and keep the bound.
    const PROJ_BAND: f32 = 1e-3;
    /// [derived] The card's attention against its f64 re-dot over the same f16 rows: the f32 logit
    /// sums, `ex2.approx` (2^-22 a weight) and the f32 value sums over at most 1,207 keys
    /// (`gate_inkling2_attn`'s `FX_F64_BAND` terms at that count): 2e-4.
    const REDOT_BAND: f32 = 2e-4;
    /// [derived] The card's attention against the vendor's `kqv_out`: the re-dot's band, the
    /// vendor's two f16 roundings of its own operands (`gate_inkling2_attn`'s `FX_VENDOR_BAND`,
    /// 2 · 2^-11, its q and its softmax weights in f16 for the CPU flash), and our q, k and v
    /// each within [`PROJ_BAND`] of the vendor's, which move a weight by the logit's error and a
    /// row by the value's: 2e-4 + 1e-3 + 2 · 1e-3 → 4e-3.
    const KQV_BAND: f32 = 4e-3;
    /// [derived] The post norm of the O projection of rows within [`KQV_BAND`]: the projection's
    /// own activation term ([`PROJ_BAND`]) on top, the norm adding ~1 ulp: 5e-3.
    const POST_BAND: f32 = 5e-3;

    /// One comparison's outcome.
    struct Row {
        what: String,
        rel: f32,
        band: f32,
    }

    impl Row {
        fn pass(&self) -> bool {
            self.rel <= self.band
        }
    }

    /// The loaded layers and the gate's device state.
    struct Rig<'a> {
        gpu: &'a Gpu,
        file: &'a Split,
        w: &'a Weights,
        k: &'a Kernels,
        bindings: &'a [Binding],
        s: Scratch,
        rope: RopeRows,
        ident: RopeRows,
        post: DeviceBuffer<f32>,
        hidden: usize,
        heads: usize,
        kv: usize,
        eps: f32,
        rows: Vec<Row>,
    }

    fn tap(name: &str) -> Result<&'static Tap, GateError> {
        tap_named(name).ok_or_else(|| format!("{NAME}: the ergo tap table has no {name}").into())
    }

    /// The first `n` values of `buf`.
    fn host(gpu: &Gpu, buf: &DeviceBuffer<f32>, n: usize) -> Result<Vec<f32>, GateError> {
        let mut v = buf.to_host_vec(gpu.stream())?;
        if v.len() < n {
            return Err(format!("{NAME}: a buffer of {} values read for {n}", v.len()).into());
        }
        v.truncate(n);
        Ok(v)
    }

    /// The prompt's rows of the token embedding, dequantized from the file's own type.
    fn embedding(file: &Split, ids: &[u32]) -> Result<Vec<f32>, GateError> {
        let name = names::token_embd();
        let (_, t) = file
            .find(&name)
            .ok_or_else(|| format!("{NAME}: the file has no {name}"))?;
        let k = t.dims[0] as usize;
        let blocks = k / t.ty.blck_size().ok_or("token_embd: no block size")? as usize;
        let row = blocks * t.ty.type_size().ok_or("token_embd: no type size")? as usize;
        let data = file.data(&name)?;
        let mut out = vec![0.0f32; ids.len() * k];
        for (i, &id) in ids.iter().enumerate() {
            let at = id as usize * row;
            gguf::quant::dequant_row(t.ty, &data[at..at + row], &mut out[i * k..(i + 1) * k])?;
        }
        Ok(out)
    }

    /// f64 attention of `n` query rows (`heads` heads of [`HEAD`] a row, positions `p0..p0+n`)
    /// over the f16 planes `kc`, `vc` (`[kv][rows][HEAD]`, key position `p` in row `p mod rows`),
    /// each over keys `[p − window + 1, p]` (every key from 0 when `window` is 0 or `p` shorter).
    #[allow(
        clippy::too_many_arguments,
        reason = "one launch's shape, flat (rust-quality R8)"
    )]
    fn redot(
        q: &[f32],
        kc: &[u16],
        vc: &[u16],
        (p0, n): (usize, usize),
        (heads, kv): (usize, usize),
        rows: usize,
        window: usize,
    ) -> Vec<f32> {
        let group = heads / kv;
        let scale = 1.0 / (HEAD as f64).sqrt();
        par_map(n * heads, |th| {
            let (t, h) = (th / heads, th % heads);
            let p = p0 + t;
            let first = if window == 0 || p + 1 < window {
                0
            } else {
                p + 1 - window
            };
            let qh = &q[th * HEAD..(th + 1) * HEAD];
            let plane = h / group * rows;
            let logits: Vec<f64> = (first..=p)
                .map(|j| {
                    let r = (plane + j % rows) * HEAD;
                    let dot: f64 = (0..HEAD)
                        .map(|d| f64::from(qh[d]) * f64::from(half_to_f32(kc[r + d])))
                        .sum();
                    dot * scale
                })
                .collect();
            let mx = logits.iter().fold(f64::NEG_INFINITY, |a, &b| a.max(b));
            let mut acc = [0.0f64; HEAD];
            let mut den = 0.0f64;
            for (i, j) in (first..=p).enumerate() {
                let e = (logits[i] - mx).exp();
                den += e;
                let r = (plane + j % rows) * HEAD;
                for (d, a) in acc.iter_mut().enumerate() {
                    *a += e * f64::from(half_to_f32(vc[r + d]));
                }
            }
            acc.map(|a| (a / den) as f32)
        })
        .into_iter()
        .flatten()
        .collect()
    }

    impl Rig<'_> {
        fn check(&mut self, what: String, got: &[f32], want: &[f32], band: f32) {
            let rel = match max_rel_err(got, want) {
                Ok(r) => r,
                Err(e) => {
                    println!("  {what}: {e}");
                    f32::INFINITY
                }
            };
            let row = Row { what, rel, band };
            println!(
                "  {}: rel {:.3e} band {:.1e} {}",
                row.what,
                row.rel,
                row.band,
                verdict(row.pass())
            );
            self.rows.push(row);
        }

        fn clause(&mut self, what: String, holds: bool) {
            println!("  {what}: {}", verdict(holds));
            self.rows.push(Row {
                what,
                rel: if holds { 0.0 } else { f32::INFINITY },
                band: 0.0,
            });
        }

        fn fault_clean(&mut self, what: String) -> Result<(), GateError> {
            let fault = self.gpu.take_fault()?;
            self.clause(
                format!("{what} fault word clean ({fault:?})"),
                fault.is_none(),
            );
            Ok(())
        }

        /// The dumped `attn_norm` of `n` rows into the scratch's normed rows (the rest zero).
        fn feed_normed(&mut self, man: &RefManifest, l: u32, n: usize) -> Result<(), GateError> {
            let mut x = tap_values(man, tap("attn_norm")?, Some(l), 0, n as u64)?;
            x.resize(ROWS * self.hidden, 0.0);
            self.s.normed_mut().copy_from_host(self.gpu.stream(), &x)?;
            Ok(())
        }

        /// Layer `l`'s stream for positions `p0..p0+n` of `ids`: the embedding's rows on layer 0,
        /// `l_out` of the layer before (occurrence `occ`) above it.
        fn stream_rows(
            &self,
            man: &RefManifest,
            ids: &[u32],
            l: u32,
            (p0, n, occ): (usize, usize, u32),
        ) -> Result<Vec<f32>, GateError> {
            if l == 0 {
                embedding(self.file, &ids[p0..p0 + n])
            } else {
                Ok(tap_values(man, tap("l_out")?, Some(l - 1), occ, n as u64)?)
            }
        }

        /// Stage 3 of `n` rows at positions `p0..` with table `rope`, into a fresh or the given
        /// cache.
        fn attend(
            &mut self,
            l: usize,
            cache: &mut Cache,
            p0: usize,
            n: usize,
            identity: bool,
        ) -> Result<(), GateError> {
            let pos: Vec<u32> = (p0..p0 + n).map(|p| p as u32).collect();
            let keys: Vec<u32> = pos.iter().map(|p| p + 1).collect();
            let st = self.gpu.stream();
            let pos = DeviceBuffer::from_host(st, &pos)?;
            let keys = DeviceBuffer::from_host(st, &keys)?;
            let rope = if identity { &self.ident } else { &self.rope };
            // SAFETY: consecutive positions from p0 with n_keys = pos + 1; every earlier readable
            // row of `cache` was appended by this layer's earlier ubatches of the same prompt.
            unsafe {
                self.bindings[l].enqueue_attend(
                    self.gpu,
                    self.w,
                    self.k,
                    &mut self.s,
                    cache,
                    &pos,
                    &keys,
                    n,
                    rope,
                )?;
            }
            Ok(())
        }

        /// The `redot` and `kqv` clauses of the attended rows of positions `p0..p0+n`.
        fn attended(
            &mut self,
            label: &str,
            l: usize,
            cache: &Cache,
            (p0, n): (usize, usize),
            want: &[f32],
        ) -> Result<(), GateError> {
            let b = &self.bindings[l];
            let (heads, kv) = (self.heads, self.kv);
            let got = host(self.gpu, self.s.attended(), n * heads * HEAD)?;
            let q = host(self.gpu, self.s.q(), n * heads * HEAD)?;
            let st = self.gpu.stream();
            let kc = cache.k_f16()?.to_host_vec(st)?;
            let vc = cache.v_f16()?.to_host_vec(st)?;
            let f64_rows = redot(&q, &kc, &vc, (p0, n), (heads, kv), b.capacity(), b.window());
            self.check(format!("redot {label}"), &got, &f64_rows, REDOT_BAND);
            self.check(format!("kqv {label} kqv_out"), &got, want, KQV_BAND);
            Ok(())
        }

        /// Stage 4 and the post norm of `n` rows against `attn_post_norm` (its last row on the
        /// layer that gathers).
        fn post(
            &mut self,
            label: &str,
            man: &RefManifest,
            l: u32,
            n: usize,
        ) -> Result<(), GateError> {
            let li = l as usize;
            self.bindings[li].enqueue_out(self.gpu, self.w, self.k, &mut self.s, n)?;
            let gain = self.w.f32_buf(NAME, &ergo_names::post_attention_norm(li))?;
            self.gpu.elem().enqueue_rms_norm(
                self.gpu.stream(),
                self.s.delta(),
                gain,
                self.eps,
                self.hidden,
                n,
                &mut self.post,
            )?;
            let got = host(self.gpu, &self.post, n * self.hidden)?;
            let gathered = ergo::is_last(l);
            let got = if gathered {
                got[(n - 1) * self.hidden..].to_vec()
            } else {
                got
            };
            let want = tap_values(man, tap("attn_post_norm")?, Some(l), 0, n as u64)?;
            self.check(
                format!(
                    "post {label} attn_post_norm{}",
                    if gathered { " (last row)" } else { "" }
                ),
                &got,
                &want,
                POST_BAND,
            );
            Ok(())
        }

        /// Set a's clauses 2–7 on layer `l`.
        fn set_a(&mut self, man: &RefManifest, ids: &[u32], l: u32) -> Result<(), GateError> {
            let li = l as usize;
            let n = ids.len();
            let (h, kvw) = (self.heads * HEAD, self.kv * HEAD);
            let label = format!("a L{l}");
            // 2. stage 1 from the stream.
            let x = self.stream_rows(man, ids, l, (0, n, 0))?;
            let x = DeviceBuffer::from_host(self.gpu.stream(), &x)?;
            self.bindings[li].enqueue_norm(self.gpu, self.w, &mut self.s, &x, n)?;
            let got = host(self.gpu, self.s.normed_mut(), n * self.hidden)?;
            let want = tap_values(man, tap("attn_norm")?, Some(l), 0, n as u64)?;
            self.check(format!("norm {label} attn_norm"), &got, &want, NORM_BAND);
            // 3. stage 2 from the dumped input.
            self.feed_normed(man, l, n)?;
            self.bindings[li].enqueue_qkv(self.gpu, self.w, self.k, &mut self.s, n)?;
            for (node, buf, width) in [("Qcur", 0, h), ("Kcur", 1, kvw), ("Vcur", 2, kvw)] {
                let b = [self.s.q(), self.s.k(), self.s.v()][buf];
                let got = host(self.gpu, b, n * width)?;
                let want = tap_values(man, tap(node)?, Some(l), 0, n as u64)?;
                self.check(format!("qkv {label} {node}#0"), &got, &want, PROJ_BAND);
            }
            let turned = self.bindings[li].turn() != Turn::None;
            // 4. the norms alone (identity table) on a window layer.
            if turned {
                let mut cache = Cache::new(self.gpu, &self.bindings[li])?;
                self.attend(li, &mut cache, 0, n, true)?;
                for (node, width) in [("Qcur_normed", h), ("Kcur_normed", kvw)] {
                    let b = if width == h { self.s.q() } else { self.s.k() };
                    let got = host(self.gpu, b, n * width)?;
                    let want = tap_values(man, tap(node)?, Some(l), 0, n as u64)?;
                    self.check(format!("heads {label} {node}"), &got, &want, PROJ_BAND);
                }
                self.bindings[li].enqueue_qkv(self.gpu, self.w, self.k, &mut self.s, n)?;
            }
            // 4–6. the layer's own turn, the attention.
            let mut cache = Cache::new(self.gpu, &self.bindings[li])?;
            self.attend(li, &mut cache, 0, n, false)?;
            for (node, width) in [("Qcur", h), ("Kcur", kvw)] {
                let b = if width == h { self.s.q() } else { self.s.k() };
                let got = host(self.gpu, b, n * width)?;
                let want = tap_values(man, tap(node)?, Some(l), 1, n as u64)?;
                self.check(format!("heads {label} {node}#1"), &got, &want, PROJ_BAND);
            }
            let want = tap_values(man, tap("kqv_out")?, Some(l), 0, n as u64)?;
            self.attended(&label, li, &cache, (0, n), &want)?;
            // 7.
            self.post(&label, man, l, n)?;
            self.fault_clean(label)
        }

        /// Sets b–d: stage 2 from the dumped input, stage 3 with the layer's table, clause 7.
        fn set_post(
            &mut self,
            set: &str,
            man: &RefManifest,
            n: usize,
            l: u32,
        ) -> Result<(), GateError> {
            let li = l as usize;
            let label = format!("{set} L{l}");
            self.feed_normed(man, l, n)?;
            self.bindings[li].enqueue_qkv(self.gpu, self.w, self.k, &mut self.s, n)?;
            let mut cache = Cache::new(self.gpu, &self.bindings[li])?;
            self.attend(li, &mut cache, 0, n, false)?;
            self.post(&label, man, l, n)?;
            self.fault_clean(label)
        }

        /// Set e on layer `l`: each ubatch in order through one cache, stages 1–3 from the stream.
        fn set_e(&mut self, man: &RefManifest, ids: &[u32], l: u32) -> Result<(), GateError> {
            let li = l as usize;
            let mut cache = Cache::new(self.gpu, &self.bindings[li])?;
            let mut p0 = 0usize;
            for (occ, r) in ubatch_rows(ids.len() as u64).into_iter().enumerate() {
                let n = r as usize;
                let occ = occ as u32;
                let x = self.stream_rows(man, ids, l, (p0, n, occ))?;
                let x = DeviceBuffer::from_host(self.gpu.stream(), &x)?;
                self.bindings[li].enqueue_norm(self.gpu, self.w, &mut self.s, &x, n)?;
                self.bindings[li].enqueue_qkv(self.gpu, self.w, self.k, &mut self.s, n)?;
                self.attend(li, &mut cache, p0, n, false)?;
                let want = tap_values(man, tap("kqv_out")?, Some(l), occ, n as u64)?;
                let label = format!("e L{l} ubatch {occ} (positions {p0}..{})", p0 + n);
                self.attended(&label, li, &cache, (p0, n), &want)?;
                p0 += n;
            }
            self.fault_clean(format!("e L{l}"))
        }
    }

    fn gqa(spec: &ModelSpec, l: usize) -> Result<&Gqa, GateError> {
        match &spec.layers[l].mixer {
            Mixer::Gqa(g) => Ok(g),
            other => Err(format!("{NAME}: layer {l} is {other:?}, not GQA").into()),
        }
    }

    /// No lever is parsed: the gate places nothing, and the fixture tier's runner exports a card
    /// budget the binary would otherwise have to claim it acts on (`gate_inkling2_attn` likewise).
    pub fn run() -> Result<(), GateError> {
        let gpu = Gpu::new()?;
        println!("{NAME}: device {}", gpu.device_name()?);
        let file = Split::open(ergo::MODEL)?;
        let spec = model::arch::spec(&file)?.spec;
        let (hidden, eps) = (spec.hidden as usize, spec.rms_eps);
        let layers = ergo::LAYERS as usize;
        if spec.layers.len() != layers {
            return Err(format!(
                "{NAME}: {} has {} layers, the sets {layers}",
                ergo::MODEL,
                spec.layers.len()
            )
            .into());
        }
        let keep = |n: &str| {
            (0..layers).any(|l| {
                [
                    names::attn_norm(l),
                    names::blk(l, "attn_qkv.weight"),
                    names::attn_q_norm(l),
                    names::attn_k_norm(l),
                    names::attn_output(l),
                    ergo_names::post_attention_norm(l),
                ]
                .iter()
                .any(|k| k == n)
            })
        };
        let mut w = Weights::load_where(gpu.stream(), &file, keep)?;
        let mut kinds = Vec::new();
        // The refusal of a binding over the fused stack before the split.
        let early = Binding::load(&file, &w, 0, &spec.layers[0], hidden, eps, CTX);
        kinds.push((
            "a binding over the unsplit fused stack is refused naming split_fused_qkv".to_string(),
            matches!(&early, Err(e) if e.to_string().contains("split_fused_qkv")),
        ));
        for l in 0..layers {
            let split = split_fused_qkv(&file, &mut w, gpu.stream(), l, gqa(&spec, l)?)?;
            kinds.push((
                format!("L{l} the fused q|k|v stack is cut into three stems"),
                split,
            ));
        }
        let bindings = (0..layers)
            .map(|l| Binding::load(&file, &w, l, &spec.layers[l], hidden, eps, CTX))
            .collect::<Result<Vec<_>, _>>()?;
        for (l, b) in bindings.iter().enumerate() {
            let want = if ergo::is_full(l as u32) {
                (Turn::None, 0, CTX, CTX)
            } else {
                (Turn::NormPair, WINDOW, 1024, 513)
            };
            let got = (b.turn(), b.window(), b.capacity(), b.chunk_rows());
            kinds.push((
                format!("L{l} turn, window, rows, chunk {got:?} (want {want:?})"),
                got == want,
            ));
        }
        let g = gqa(&spec, 0)?;
        let (heads, kv) = (g.heads as usize, g.kv_heads as usize);
        let st = gpu.stream();
        let table = RopeTable::new(&RopeSpec::window(g.rope.base, HEAD))?;
        let rope = RopeRows::new(st, &table, HEAD, CTX)?;
        let ident: Vec<f32> = (0..CTX * HEAD / 2).flat_map(|_| [1.0f32, 0.0]).collect();
        let ident = RopeRows {
            table: DeviceBuffer::from_host(st, &ident)?,
            width: HEAD,
            build: Duration::ZERO,
        };
        let k = Kernels::load(&gpu)?;
        let mut rig = Rig {
            gpu: &gpu,
            file: &file,
            w: &w,
            k: &k,
            bindings: &bindings,
            s: Scratch::new(&gpu, &bindings, ROWS)?,
            rope,
            ident,
            post: DeviceBuffer::zeroed(st, ROWS * hidden)?,
            hidden,
            heads,
            kv,
            eps,
            rows: Vec::new(),
        };
        println!("{NAME}: kinds");
        for (what, holds) in kinds {
            rig.clause(format!("kinds {what}"), holds);
        }
        for set in ergo::SETS {
            let dir = bloomery_gpu_gates::data_dir().join(set);
            let man = RefManifest::open(&dir, &ergo::LCPP)?;
            let ids = man
                .header
                .tokens
                .clone()
                .ok_or_else(|| format!("{NAME}: {set} states no tokens"))?;
            println!("{NAME}: {set} ({} ids)", ids.len());
            for l in 0..ergo::LAYERS {
                match *set {
                    ergo::A => rig.set_a(&man, &ids, l)?,
                    ergo::E => rig.set_e(&man, &ids, l)?,
                    _ => rig.set_post(set.trim_start_matches("ref_ergo_"), &man, ids.len(), l)?,
                }
            }
        }
        let failed = rig.rows.iter().filter(|r| !r.pass()).count();
        for r in rig.rows.iter().filter(|r| !r.pass()) {
            println!("  FAILED {}: rel {:.3e} band {:.1e}", r.what, r.rel, r.band);
        }
        println!(
            "{NAME}: {} — {} checks, {failed} failed",
            verdict(failed == 0),
            rig.rows.len()
        );
        if failed == 0 {
            Ok(())
        } else {
            Err(checks_failed())
        }
    }
}
