//! GPU gate for Amazon Ergo's block epilogue: the two gated residual joins of a layer on the card
//! (`bloomery_gpu::elem::GatedJoin`, `ElemKernels::enqueue_gated_join` after the attention,
//! `enqueue_gated_join_sum` after the feed-forward block) and the host form of the same join
//! (`model::ops::GatedJoin`), against the frozen sets `ref_ergo_{a..d}` mainline llama.cpp dumped from the cut's GGUF twin
//! (`refset::arch::ergo`). The graph (`src/models/ergo.cpp`): `attn_post_norm = rms_norm(kqv_out)·w_post`, `ffn_inp =
//! attn_post_norm + inpSA·attn_resid_scale`, `ffn_out = ffn_moe_out + ffn_shexp_out`, `ffn_post_norm = rms_norm(ffn_out)·w`,
//! `l_out = ffn_post_norm + ffn_inp·ffn_resid_scale`; the checkpoint's gate vector is folded at conversion into `w` and the
//! scale, so the file states both rows. Layer 0 is the dense block: its `ffn_out` is the tap itself, with no router or shared
//! taps. Layer 3 is the cut's last: its nodes after the attention are gathered to the last position's row.
//!
//! Clauses:
//! - **probe** (first): the existing kernels alone, `enqueue_rms_norm` at a gain of ones then `enqueue_mix_rows` with the
//!   post-norm weight and the stream scale, against `ffn_inp` of layer 1 of set a, within the bound below;
//! - **tap**: the fused kernels against the frozen taps in a bound this file derives from the rounding counts of both
//!   sides (`u = 2^-24`; [`Bound`] counts them) — never a tuned band: set a's `attn_post_norm` and `ffn_inp` from `kqv_out`
//!   and the layer's input (layer 0's input is the embedding rows of the prompt, dequantized from the file), sets a to d's
//!   `ffn_out` (bit for bit: the add is one rounding), `ffn_post_norm` and `l_out` from `ffn_moe_out` and `ffn_shexp_out`
//!   (layer 0 from `ffn_out`); the host form against the same taps in its own bound;
//! - **bit**: the fused kernels against the chains of the existing kernels they replace (`rms_norm` of a gain of ones and
//!   `mix_rows`; `add`, `rms_norm`, `mix_rows`), every value bit for bit: the order `(v·root)·gain + s·scale` with four
//!   roundings, which no band against the frozen sets can tell from `(root·gain)·v`;
//! - **synthetic**: a width that is no multiple of the block and rows of different magnitudes against the f64 rule, a row
//!   alone against its place in the rows' launch bit for bit;
//! - **fence**: a branch row that is not finite, or whose squares overflow, comes back NaN with the F32Product fault, a zero
//!   row joins as the stream's term alone, the launchers and the loader refuse what they cannot launch by name, a captured
//!   graph replays the eager run bit for bit.
//!
//! This gate needs an NVIDIA device and the fixture tier's GGUF (`--gguf PATH`, the file the sets were dumped from).

#[cfg(feature = "gpu")]
fn main() -> std::process::ExitCode {
    bloomery_gpu_gates::exit_with("gate_ergo_block", gate::run())
}

#[cfg(feature = "gpu")]
mod gate {
    use bloomery_gpu::elem::GatedJoin as CardJoin;
    use bloomery_gpu::{Fault, FaultSite, Gpu, GpuError, LAYER_NONE};
    use bloomery_gpu_gates::{
        GateError, RefManifest, bits_equal, checks_failed, data_dir, expect_arch, max_ulps,
        row_bytes, split_f32, verdict,
    };
    use cuda_core::DeviceBuffer;
    use gguf::Split;
    use gguf::quant::dequant_row;
    use model::arch::Arch;
    use model::arch::ergo::{names, spec};
    use model::arch::models::Residual;
    use model::ops::GatedJoin as HostJoin;
    use refset::arch::ergo::{self, LCPP};

    /// One unit roundoff of f32.
    const U: f64 = 1.0 / 16_777_216.0;
    /// Second-order terms of every first-order bound below are at most `(rounding count · u)^2 ≈ 1e-6` of it; a bound carries
    /// this factor.
    const SECOND_ORDER: f64 = 1.0 + 1e-3;
    const EMBD: usize = ergo::EMBD as usize;
    const LAYERS: usize = ergo::LAYERS as usize;
    /// The sets this gate reads (`ref_ergo_e` holds `kqv_out` and `l_out` only: no join to compare).
    const SETS: [(&str, &str); 4] = [
        (ergo::A, "a"),
        (ergo::B, "b"),
        (ergo::C, "c"),
        (ergo::D, "d"),
    ];

    /// A layer's two joins' rows, from the file.
    struct LayerRows {
        post_a: Vec<f32>,
        scale_a: Vec<f32>,
        post_f: Vec<f32>,
        scale_f: Vec<f32>,
    }

    struct Cx {
        gpu: Gpu,
        eps: f32,
        rows: Vec<LayerRows>,
        /// Per layer, the card's join after the attention and after the feed-forward block.
        card: Vec<(CardJoin, CardJoin)>,
        /// Per layer, the host's join after the feed-forward block.
        host: Vec<HostJoin>,
        split: Split,
    }

    fn clause(name: &str, pass: bool, detail: &str) -> bool {
        println!("{name} {detail} {}", verdict(pass));
        pass
    }

    // ------------------------------------------------------------ the bound

    /// The rule of a join in f64 over `m` rows of one layer and the bound a launch's value stands from the frozen tap.
    ///
    /// The bound counts the roundings of both sides, each at most `u` relative to the value it rounds:
    /// - the card's sum of squares: a thread's `k/256` fused multiply-adds, five butterfly levels and three tree levels,
    ///   `R = k/256 + 8` roundings; the host's: a lane's `k/8` values each a product and an add and the lane tree,
    ///   `R = 2·(k/8) + 8`; all terms are positive, so the sum is within `R·u` relative;
    /// - the mean divides (`u`), `eps` adds (`u`), the root and the reciprocal round (`u` each; the square root halves
    ///   what it takes in): the root is within `((R + 2)/2 + 2)·u`;
    /// - the frozen side: `ggml_rms_norm` sums the f32 squares in f64 (`u` each, halved by the root), casts the mean (`u`),
    ///   adds `eps`, takes `sqrtf` and divides: `3.5·u`;
    /// - a normed value `v·root·gain` rounds twice on each side (`4u`); a joined value adds the stream's product (one
    ///   rounding each side, `2u` of it) and the sum (one rounding each side, `2u` of the joined value).
    ///
    /// So `|post − tap| <= |post|·(s + 4u)` with `s = ((R + 2)/2 + 2 + 3.5)·u`, and `|join − tap| <= |post|·(s + 4u) +
    /// 2u·|stream·scale| + 2u·|join|`, each times [`SECOND_ORDER`].
    struct Bound {
        post: Vec<f64>,
        e_post: Vec<f64>,
        e_join: Vec<f64>,
    }

    fn bound(
        (branch, residual): (&[f32], &[f32]),
        (gain, scale): (&[f32], &[f32]),
        eps: f64,
        r: f64,
    ) -> Bound {
        let k = gain.len();
        let s = ((r + 2.0) / 2.0 + 2.0 + 3.5) * U;
        let mut out = Bound {
            post: vec![],
            e_post: vec![],
            e_join: vec![],
        };
        for (row, res) in branch.chunks_exact(k).zip(residual.chunks_exact(k)) {
            let squares: f64 = row.iter().map(|&v| f64::from(v) * f64::from(v)).sum();
            let root = 1.0 / (squares / k as f64 + eps).sqrt();
            for i in 0..k {
                let post = f64::from(row[i]) * root * f64::from(gain[i]);
                let t = f64::from(res[i]) * f64::from(scale[i]);
                let e_post = post.abs() * (s + 4.0 * U);
                out.post.push(post);
                out.e_post.push(e_post * SECOND_ORDER);
                out.e_join
                    .push((e_post + 2.0 * U * t.abs() + 2.0 * U * (post + t).abs()) * SECOND_ORDER);
            }
        }
        out
    }

    /// Every `|dev − tap| <= bound`, the largest `|dev − tap| / bound` over the values with a bound, and the largest distance
    /// in ulps.
    fn within(dev: &[f32], tap: &[f32], bound: &[f64]) -> (bool, f64, u32) {
        if dev.len() != tap.len() || tap.len() != bound.len() {
            return (false, f64::INFINITY, u32::MAX);
        }
        let (mut ok, mut worst) = (true, 0.0f64);
        for ((&d, &t), &b) in dev.iter().zip(tap).zip(bound) {
            let err = (f64::from(d) - f64::from(t)).abs();
            if !d.is_finite() || err > b {
                ok = false;
            }
            if b > 0.0 {
                worst = worst.max(err / b);
            }
        }
        (ok, worst, max_ulps(dev, tap))
    }

    /// One tap clause line: the verdict, the worst ratio to the bound and the worst ulps.
    fn tap_clause(name: &str, dev: &[f32], tap: &[f32], bound: &[f64]) -> bool {
        let (ok, worst, ulps) = within(dev, tap, bound);
        clause(
            name,
            ok,
            &format!(
                "{} values, worst |dev − tap| / bound {worst:.3}, {ulps} ulps",
                tap.len()
            ),
        )
    }

    // ------------------------------------------------------------ launches

    fn upload(cx: &Cx, v: &[f32]) -> Result<DeviceBuffer<f32>, GateError> {
        Ok(DeviceBuffer::from_host(cx.gpu.stream(), v)?)
    }

    /// Run `f` (its launches enqueued on the engine's stream), wait, and prove no fault was raised.
    fn finish(cx: &Cx) -> Result<(), GateError> {
        cx.gpu.stream().synchronize()?;
        match cx.gpu.take_fault()? {
            None => Ok(()),
            Some(f) => Err(format!("a launch raised {f:?}").into()),
        }
    }

    /// `enqueue_gated_join` of `m` rows.
    fn join_dev(
        cx: &Cx,
        j: &CardJoin,
        branch: &[f32],
        residual: &[f32],
    ) -> Result<Vec<f32>, GateError> {
        let m = branch.len() / j.width();
        let (b, r) = (upload(cx, branch)?, upload(cx, residual)?);
        let mut y = DeviceBuffer::zeroed(cx.gpu.stream(), branch.len())?;
        cx.gpu
            .elem()
            .enqueue_gated_join(cx.gpu.stream(), j, (&b, &r), m, &mut y)?;
        finish(cx)?;
        Ok(y.to_host_vec(cx.gpu.stream())?)
    }

    /// `enqueue_gated_join_sum` of `m` rows, with the card's term when given: the branch row `ffn` and the joined row.
    fn sum_dev(
        cx: &Cx,
        j: &CardJoin,
        (moe, card, shexp): (&[f32], Option<&[f32]>, &[f32]),
        residual: &[f32],
    ) -> Result<(Vec<f32>, Vec<f32>), GateError> {
        let m = moe.len() / j.width();
        let (h, s, r) = (upload(cx, moe)?, upload(cx, shexp)?, upload(cx, residual)?);
        let c = card.map(|c| upload(cx, c)).transpose()?;
        let mut ffn = DeviceBuffer::zeroed(cx.gpu.stream(), moe.len())?;
        let mut y = DeviceBuffer::zeroed(cx.gpu.stream(), moe.len())?;
        cx.gpu.elem().enqueue_gated_join_sum(
            cx.gpu.stream(),
            j,
            (&h, c.as_ref()),
            (&s, &r),
            m,
            (&mut ffn, &mut y),
        )?;
        finish(cx)?;
        Ok((
            ffn.to_host_vec(cx.gpu.stream())?,
            y.to_host_vec(cx.gpu.stream())?,
        ))
    }

    /// The chain of the existing kernels the fused join replaces: `rms_norm` at a gain of ones, then `mix_rows` of the
    /// normed row and the stream by the gain and scale rows tiled over the `m` rows. `pre` is the feed-forward block's
    /// `add` of the two branches first, when given.
    fn chain_dev(
        cx: &Cx,
        (gain, scale): (&[f32], &[f32]),
        eps: f32,
        (branch, pre): (&[f32], Option<&[f32]>),
        residual: &[f32],
    ) -> Result<Vec<f32>, GateError> {
        let (k, st) = (gain.len(), cx.gpu.stream());
        let m = branch.len() / k;
        let elem = cx.gpu.elem();
        let mut x = upload(cx, branch)?;
        if let Some(pre) = pre {
            let (a, b) = (upload(cx, branch)?, upload(cx, pre)?);
            elem.enqueue_add(st, &a, &b, m * k, &mut x)?;
        }
        let ones = upload(cx, &vec![1.0f32; k])?;
        let mut normed = DeviceBuffer::zeroed(st, m * k)?;
        elem.enqueue_rms_norm(st, &x, &ones, eps, k, m, &mut normed)?;
        let (ga, gb) = (upload(cx, &gain.repeat(m))?, upload(cx, &scale.repeat(m))?);
        let r = upload(cx, residual)?;
        let mut y = DeviceBuffer::zeroed(st, m * k)?;
        elem.enqueue_mix_rows(st, &normed, &ga, &r, &gb, m * k, &mut y)?;
        finish(cx)?;
        Ok(y.to_host_vec(st)?)
    }

    /// `enqueue_mix_rows` of `m` rows: `a·ga + b·gb`, the rows `ga` and `gb` tiled over the rows.
    fn mix_dev(
        cx: &Cx,
        (a, ga): (&[f32], &[f32]),
        (b, gb): (&[f32], &[f32]),
    ) -> Result<Vec<f32>, GateError> {
        let m = a.len() / ga.len();
        let st = cx.gpu.stream();
        let (da, db) = (upload(cx, a)?, upload(cx, b)?);
        let (dga, dgb) = (upload(cx, &ga.repeat(m))?, upload(cx, &gb.repeat(m))?);
        let mut y = DeviceBuffer::zeroed(st, a.len())?;
        cx.gpu
            .elem()
            .enqueue_mix_rows(st, &da, &dga, &db, &dgb, a.len(), &mut y)?;
        finish(cx)?;
        Ok(y.to_host_vec(st)?)
    }

    // ------------------------------------------------------------ the sets

    fn tap(man: &RefManifest, name: &str, l: usize, n: usize) -> Result<Vec<f32>, GateError> {
        let t = ergo::tap_named(name).ok_or_else(|| format!("the tap table has no {name}"))?;
        Ok(ergo::tap_values(man, t, Some(l as u32), 0, n as u64)?)
    }

    /// The prompt's ids (`tools/ref/data/ergo/<set>.ids`, one decimal id a line).
    fn ids_of(set: &str) -> Result<Vec<u32>, GateError> {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../tools/ref/data/ergo")
            .join(format!("{set}.ids"));
        let text =
            std::fs::read_to_string(&path).map_err(|e| format!("{}: {e}", path.display()))?;
        text.lines()
            .map(|l| {
                l.parse::<u32>()
                    .map_err(|e| format!("{}: '{l}': {e}", path.display()).into())
            })
            .collect()
    }

    /// The embedding rows of `ids`: layer 0's input, dequantized from the file as the graph's `get_rows` dequantizes them.
    fn embedding(split: &Split, ids: &[u32]) -> Result<Vec<f32>, GateError> {
        let name = names::token_embd();
        let (_, t) = split
            .find(&name)
            .ok_or_else(|| format!("{name} is not in the model file"))?;
        if t.dims.first() != Some(&(EMBD as u64)) {
            return Err(format!("{name} is {:?} {:?}, want rows of {EMBD}", t.ty, t.dims).into());
        }
        let rb = row_bytes(t.ty, EMBD)?;
        let data = split.data(&name)?;
        let mut out = vec![0.0f32; ids.len() * EMBD];
        for (i, &id) in ids.iter().enumerate() {
            let at = id as usize * rb;
            let src = data
                .get(at..at + rb)
                .ok_or_else(|| format!("{name}: id {id} is past the table"))?;
            dequant_row(t.ty, src, &mut out[i * EMBD..(i + 1) * EMBD])
                .map_err(|e| format!("{name}: {e:?}"))?;
        }
        Ok(out)
    }

    /// The last row of `v` (rows of [`EMBD`]) for the last layer, whose nodes after the attention are gathered to the last
    /// position, and all rows for another.
    fn rows_of(v: &[f32], l: usize) -> &[f32] {
        if ergo::is_last(l as u32) {
            &v[v.len() - EMBD..]
        } else {
            v
        }
    }

    /// The probe, before any new kernel's clause: layer 1 of set a through `enqueue_mix_rows` and `enqueue_rms_norm` alone.
    /// The join's second half, `ffn_inp = attn_post_norm + inpSA·scale` with the derived scale the file holds (the post-norm
    /// weight, folded into the tap's `attn_post_norm`, rides in the tap), must be the frozen `ffn_inp` bit for bit; and the
    /// feed-forward join, `l_out = rms_norm(ffn_out)·w + ffn_inp·scale` with the folded norm weight, must be the frozen
    /// `l_out` within the derived bound.
    fn probe(cx: &Cx) -> Result<bool, GateError> {
        let man = RefManifest::open(&data_dir().join(ergo::A), &LCPP)?;
        let n = ids_of("a")?.len();
        let rows = &cx.rows[1];
        let mut ok = true;
        let (apn, input, ffn_inp) = (
            tap(&man, "attn_post_norm", 1, n)?,
            tap(&man, "l_out", 0, n)?,
            tap(&man, "ffn_inp", 1, n)?,
        );
        let half = mix_dev(cx, (&apn, &vec![1.0f32; EMBD]), (&input, &rows.scale_a))?;
        ok &= clause(
            "probe a layer 1 ffn_inp = attn_post_norm + inpSA·scale (mix_rows)",
            bits_equal(&half, &ffn_inp),
            &format!("{} values bit for bit", ffn_inp.len()),
        );
        let (ffn_out, l_out) = (tap(&man, "ffn_out", 1, n)?, tap(&man, "l_out", 1, n)?);
        let b = bound(
            (&ffn_out, &ffn_inp),
            (&rows.post_f, &rows.scale_f),
            f64::from(cx.eps),
            (EMBD / 256 + 8) as f64,
        );
        let got = chain_dev(
            cx,
            (&rows.post_f, &rows.scale_f),
            cx.eps,
            (&ffn_out, None),
            &ffn_inp,
        )?;
        ok &= tap_clause(
            "probe a layer 1 l_out (rms_norm + mix_rows)",
            &got,
            &l_out,
            &b.e_join,
        );
        Ok(ok)
    }

    /// The norm's output over its gain row has a unit mean square: `(p/g)_i = o_i·root` up to the roundings, and
    /// `mean(o²)·root² = 1 − eps·root²`. It checks the gain row a join loads against the one the frozen `attn_post_norm` was
    /// made with, where the norm's input (the output projection's result, which mainline names no node on) is not in the sets.
    /// The bound: `q_i = o_i·root·(1 + δ)` with `|δ| <= 2u` (the two products) `+ u` (the division here) `+ 3.5u` (the frozen
    /// root, [`bound`]'s count), so `q²` and its mean are within `13u`; `eps·root² <= 1e-10` for a row whose mean square is at
    /// least `1e-2`, which the bound's `1e-9` covers. A zero in the gain hides its channel from the mean: it is a named fail.
    fn unit_rms(name: &str, post: &[f32], gain: &[f32]) -> bool {
        let k = gain.len();
        let zeros = gain.iter().filter(|&&g| g == 0.0).count();
        let mut worst = 0.0f64;
        for row in post.chunks_exact(k) {
            let sum: f64 = row
                .iter()
                .zip(gain)
                .filter(|&(_, &g)| g != 0.0)
                .map(|(&p, &g)| (f64::from(p) / f64::from(g)).powi(2))
                .sum();
            worst = worst.max((sum / k as f64 - 1.0).abs());
        }
        let band = 13.0 * U * SECOND_ORDER + 1e-9;
        clause(
            name,
            zeros == 0 && worst <= band,
            &format!(
                "{} rows, worst |mean((p/g)²) − 1| {worst:.3e} against {band:.3e}, {zeros} zero gains",
                post.len() / k
            ),
        )
    }

    /// Set a's attention clauses, then the feed-forward clauses of the set.
    fn set_clauses(cx: &Cx, (set, short): (&str, &str)) -> Result<bool, GateError> {
        let dir = data_dir().join(set);
        let man = RefManifest::open(&dir, &LCPP)?;
        let ids = ids_of(short)?;
        let n = ids.len();
        let eps = f64::from(cx.eps);
        let mut ok = true;
        let has_kqv = short == "a";
        let embed = embedding(&cx.split, &ids)?;
        for l in 0..LAYERS {
            let (rows, (ja, jf), hf) = (&cx.rows[l], &cx.card[l], &cx.host[l]);
            let tag = format!("{short} layer {l}");
            let r_card = (EMBD / 256 + 8) as f64;
            let r_host = (2 * (EMBD / 8) + 8) as f64;

            // ---- after the attention (sets a to d). Mainline names no node on the output projection's result, the norm's
            // input, so the join is checked from `attn_post_norm`: its second half exactly, and the gain row by the unit
            // mean square the norm leaves over it. Set a's `kqv_out` (the attention before the projection) stands in as
            // a branch row for the fused kernel against the chain it replaces, bit for bit.
            let ffn_inp = tap(&man, "ffn_inp", l, n)?;
            let apn = tap(&man, "attn_post_norm", l, n)?;
            let input = if l == 0 {
                embed.clone()
            } else {
                tap(&man, "l_out", l - 1, n)?
            };
            let input = rows_of(&input, l);
            let half = mix_dev(cx, (&apn, &vec![1.0f32; EMBD]), (input, &rows.scale_a))?;
            ok &= clause(
                &format!("{tag} ffn_inp = attn_post_norm + inpSA·scale (mix_rows)"),
                bits_equal(&half, &ffn_inp),
                &format!("{} values bit for bit", ffn_inp.len()),
            );
            ok &= unit_rms(
                &format!("{tag} attn_post_norm over its gain row"),
                &apn,
                &rows.post_a,
            );
            if has_kqv {
                let kqv = tap(&man, "kqv_out", l, n)?;
                let kqv = rows_of(&kqv, l);
                let joined = join_dev(cx, ja, kqv, input)?;
                let chain = chain_dev(
                    cx,
                    (&rows.post_a, &rows.scale_a),
                    cx.eps,
                    (kqv, None),
                    input,
                )?;
                ok &= clause(
                    &format!("{tag} attention join of kqv_out: fused = rms_norm + mix_rows"),
                    bits_equal(&joined, &chain),
                    &format!("{} values bit for bit", chain.len()),
                );
            }

            // ---- after the feed-forward block: sets a to d.
            let (ffn_out, ffn_post, l_out) = (
                tap(&man, "ffn_out", l, n)?,
                tap(&man, "ffn_post_norm", l, n)?,
                tap(&man, "l_out", l, n)?,
            );
            let zeros = vec![0.0f32; ffn_out.len()];
            let b_card = bound(
                (&ffn_out, &ffn_inp),
                (&rows.post_f, &rows.scale_f),
                eps,
                r_card,
            );
            let b_host = bound(
                (&ffn_out, &ffn_inp),
                (&rows.post_f, &rows.scale_f),
                eps,
                r_host,
            );
            if l == 0 {
                // The dense block: ffn_out is the block's own output, joined by the plain launch.
                let post = join_dev(cx, jf, &ffn_out, &zeros)?;
                let joined = join_dev(cx, jf, &ffn_out, &ffn_inp)?;
                ok &= tap_clause(
                    &format!("{tag} ffn_post_norm (card)"),
                    &post,
                    &ffn_post,
                    &b_card.e_post,
                );
                ok &= tap_clause(
                    &format!("{tag} l_out (card)"),
                    &joined,
                    &l_out,
                    &b_card.e_join,
                );
                let chain = chain_dev(
                    cx,
                    (&rows.post_f, &rows.scale_f),
                    cx.eps,
                    (&ffn_out, None),
                    &ffn_inp,
                )?;
                ok &= clause(
                    &format!("{tag} l_out fused = rms_norm + mix_rows"),
                    bits_equal(&joined, &chain),
                    &format!("{} values bit for bit", chain.len()),
                );
            } else {
                let (moe, shexp) = (
                    tap(&man, "ffn_moe_out", l, n)?,
                    tap(&man, "ffn_shexp_out", l, n)?,
                );
                let (ffn, joined) = sum_dev(cx, jf, (&moe, None, &shexp), &ffn_inp)?;
                let (_, post) = sum_dev(cx, jf, (&moe, None, &shexp), &zeros)?;
                ok &= clause(
                    &format!("{tag} ffn_out (card)"),
                    bits_equal(&ffn, &ffn_out),
                    &format!(
                        "{} values bit for bit: the add of ffn_moe_out and ffn_shexp_out",
                        ffn.len()
                    ),
                );
                ok &= tap_clause(
                    &format!("{tag} ffn_post_norm (card)"),
                    &post,
                    &ffn_post,
                    &b_card.e_post,
                );
                ok &= tap_clause(
                    &format!("{tag} l_out (card)"),
                    &joined,
                    &l_out,
                    &b_card.e_join,
                );
                let chain = chain_dev(
                    cx,
                    (&rows.post_f, &rows.scale_f),
                    cx.eps,
                    (&moe, Some(&shexp)),
                    &ffn_inp,
                )?;
                ok &= clause(
                    &format!("{tag} l_out fused = add + rms_norm + mix_rows"),
                    bits_equal(&joined, &chain),
                    &format!("{} values bit for bit", chain.len()),
                );
            }
            let (mut hp, mut hj) = (vec![0.0f32; ffn_out.len()], vec![0.0f32; ffn_out.len()]);
            hf.post(&ffn_out, &mut hp);
            hf.join(&ffn_out, &ffn_inp, &mut hj);
            ok &= tap_clause(
                &format!("{tag} ffn_post_norm (host)"),
                &hp,
                &ffn_post,
                &b_host.e_post,
            );
            ok &= tap_clause(&format!("{tag} l_out (host)"), &hj, &l_out, &b_host.e_join);
        }
        Ok(ok)
    }

    // ------------------------------------------------------------ synthetic

    /// A deterministic generator of values in `[-1, 1)`.
    struct Rng(u64);

    impl Rng {
        fn next(&mut self) -> f64 {
            self.0 = self
                .0
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            ((self.0 >> 40) as f64 / 16_777_216.0) * 2.0 - 1.0
        }

        fn fill(&mut self, n: usize, amp: f64) -> Vec<f32> {
            (0..n).map(|_| (self.next() * amp) as f32).collect()
        }
    }

    /// Widths that are no multiple of the block's 256 threads (nor of 32), rows of different magnitudes, a gain and scale of
    /// their own: the card's join and sum against the f64 rule (the bound of [`bound`] without the frozen side: the same
    /// counts, the reference's `3.5u` kept as slack), and a row alone against its place in the rows' launch.
    fn synthetic(cx: &Cx) -> Result<bool, GateError> {
        let mut ok = true;
        let mut rng = Rng(0x00e6_90b1_0c4e_5eed);
        for k in [1000usize, 992, 8192] {
            let m = 3;
            let gain: Vec<f32> = rng.fill(k, 2.0).iter().map(|v| v + 2.1).collect();
            let scale: Vec<f32> = rng.fill(k, 0.5).iter().map(|v| v + 1.0).collect();
            let mut branch = Vec::new();
            for r in 0..m {
                branch.extend(rng.fill(k, 0.5 + 40.0 * r as f64));
            }
            let moe = rng.fill(m * k, 3.0);
            let shexp = rng.fill(m * k, 2.0);
            let stream = rng.fill(m * k, 5.0);
            let j = CardJoin::load(cx.gpu.stream(), &gain, &scale, cx.eps)?;
            let r = (k / 256 + 8) as f64;
            let b = bound((&branch, &stream), (&gain, &scale), f64::from(cx.eps), r);
            let joined = join_dev(cx, &j, &branch, &stream)?;
            let t: Vec<f64> = stream
                .iter()
                .enumerate()
                .map(|(i, &v)| f64::from(v) * f64::from(scale[i % k]))
                .collect();
            let want: Vec<f32> = b.post.iter().zip(&t).map(|(p, t)| (p + t) as f32).collect();
            // The tap here is the f64 rule rounded to f32: its own rounding is one more `u` of the value.
            let slack: Vec<f64> = b
                .e_join
                .iter()
                .zip(&want)
                .map(|(e, w)| e + U * f64::from(w.abs()))
                .collect();
            ok &= tap_clause(
                &format!("synthetic k={k} join vs f64 rule"),
                &joined,
                &want,
                &slack,
            );
            let alone = join_dev(cx, &j, &branch[k..2 * k], &stream[k..2 * k])?;
            ok &= clause(
                &format!("synthetic k={k} row 1 alone = its place in 3 rows"),
                bits_equal(&alone, &joined[k..2 * k]),
                &format!("{k} values bit for bit"),
            );
            let (ffn, y) = sum_dev(cx, &j, (&moe, None, &shexp), &stream)?;
            let want_ffn: Vec<f32> = moe.iter().zip(&shexp).map(|(a, b)| a + b).collect();
            ok &= clause(
                &format!("synthetic k={k} sum: ffn is the f32 add"),
                bits_equal(&ffn, &want_ffn),
                &format!("{} values bit for bit", ffn.len()),
            );
            let bs = bound((&want_ffn, &stream), (&gain, &scale), f64::from(cx.eps), r);
            let want_y: Vec<f32> = bs
                .post
                .iter()
                .zip(&t)
                .map(|(p, t)| (p + t) as f32)
                .collect();
            let slack: Vec<f64> = bs
                .e_join
                .iter()
                .zip(&want_y)
                .map(|(e, w)| e + U * f64::from(w.abs()))
                .collect();
            ok &= tap_clause(
                &format!("synthetic k={k} sum: y vs f64 rule"),
                &y,
                &want_y,
                &slack,
            );
            // The card's term: `ffn = (host + card) + shared`, each add on its own.
            let cardv = rng.fill(m * k, 2.5);
            let (ffn_c, y_c) = sum_dev(cx, &j, (&moe, Some(&cardv), &shexp), &stream)?;
            let want_c: Vec<f32> = moe
                .iter()
                .zip(&cardv)
                .zip(&shexp)
                .map(|((h, c), s)| (h + c) + s)
                .collect();
            ok &= clause(
                &format!("synthetic k={k} sum with the card's term: ffn is (host + card) + shared"),
                bits_equal(&ffn_c, &want_c),
                &format!("{} values bit for bit", ffn_c.len()),
            );
            let bc = bound((&want_c, &stream), (&gain, &scale), f64::from(cx.eps), r);
            let want_yc: Vec<f32> = bc
                .post
                .iter()
                .zip(&t)
                .map(|(p, t)| (p + t) as f32)
                .collect();
            let slack: Vec<f64> = bc
                .e_join
                .iter()
                .zip(&want_yc)
                .map(|(e, w)| e + U * f64::from(w.abs()))
                .collect();
            ok &= tap_clause(
                &format!("synthetic k={k} sum with the card's term: y vs f64 rule"),
                &y_c,
                &want_yc,
                &slack,
            );
            if k.is_multiple_of(32) {
                // `enqueue_rms_norm` takes widths of whole warps only: the chain is the comparison where it can run.
                let chain = chain_dev(cx, (&gain, &scale), cx.eps, (&moe, Some(&shexp)), &stream)?;
                ok &= clause(
                    &format!("synthetic k={k} sum: y is add + rms_norm + mix_rows"),
                    bits_equal(&y, &chain),
                    &format!("{} values bit for bit", y.len()),
                );
            }
        }
        Ok(ok)
    }

    // ------------------------------------------------------------ fences

    fn norm_fault() -> Option<Fault> {
        Some(Fault::at(LAYER_NONE, FaultSite::F32Product))
    }

    /// What a row the norm cannot scale does, what a zero row does, what the launchers and the loader refuse, and the
    /// captured graph.
    fn fences(cx: &Cx) -> Result<bool, GateError> {
        let mut ok = true;
        let st = cx.gpu.stream();
        let k = 512usize;
        let gain = vec![1.5f32; k];
        let scale = vec![0.5f32; k];
        let j = CardJoin::load(st, &gain, &scale, cx.eps)?;
        let stream = vec![2.0f32; 3 * k];
        cx.gpu.take_fault()?;

        // Row 0 holds a NaN, row 1 values whose squares overflow, row 2 is zero: rows 0 and 1 are NaN with the fault,
        // row 2 is the stream's term alone.
        let mut branch = vec![1.0f32; 3 * k];
        branch[3] = f32::NAN;
        branch[k..2 * k].fill(1e30);
        branch[2 * k..].fill(0.0);
        let run = |sum: bool| -> Result<(Vec<f32>, Option<Fault>), GateError> {
            let (b, r) = (upload(cx, &branch)?, upload(cx, &stream)?);
            let mut y = DeviceBuffer::zeroed(st, 3 * k)?;
            if sum {
                let zero = upload(cx, &vec![0.0f32; 3 * k])?;
                let mut ffn = DeviceBuffer::zeroed(st, 3 * k)?;
                cx.gpu.elem().enqueue_gated_join_sum(
                    st,
                    &j,
                    (&b, None),
                    (&zero, &r),
                    3,
                    (&mut ffn, &mut y),
                )?;
            } else {
                cx.gpu
                    .elem()
                    .enqueue_gated_join(st, &j, (&b, &r), 3, &mut y)?;
            }
            st.synchronize()?;
            Ok((y.to_host_vec(st)?, cx.gpu.take_fault()?))
        };
        for (what, sum) in [("join", false), ("sum", true)] {
            let (y, fault) = run(sum)?;
            let nan0 = y[..k].iter().all(|v| v.is_nan());
            let nan1 = y[k..2 * k].iter().all(|v| v.is_nan());
            let zero_row = y[2 * k..].iter().all(|&v| v == 1.0);
            ok &= clause(
                &format!("fence {what}: a non-finite row and an overflowing row"),
                nan0 && nan1 && fault == norm_fault(),
                "NaN rows with the F32Product fault",
            );
            ok &= clause(
                &format!("fence {what}: a zero row"),
                zero_row,
                "joins as the stream's term alone (2 · 0.5), no fault of its own",
            );
        }

        // The launchers and the loader refuse by name.
        let (b, r) = (upload(cx, &vec![1.0f32; k])?, upload(cx, &vec![1.0f32; k])?);
        let mut short = DeviceBuffer::zeroed(st, k - 1)?;
        let e = cx
            .gpu
            .elem()
            .enqueue_gated_join(st, &j, (&b, &r), 1, &mut short);
        ok &= clause(
            "fence join: a short y",
            matches!(e, Err(GpuError::Shape { what, .. }) if what == "enqueue_gated_join"),
            "a named Shape error",
        );
        let mut y = DeviceBuffer::zeroed(st, k)?;
        let e = cx
            .gpu
            .elem()
            .enqueue_gated_join(st, &j, (&b, &r), 0, &mut y);
        ok &= clause(
            "fence join: no rows",
            matches!(e, Err(GpuError::Shape { what, .. }) if what == "enqueue_gated_join"),
            "a named Shape error",
        );
        let mut ffn = DeviceBuffer::zeroed(st, k - 1)?;
        let e = cx.gpu.elem().enqueue_gated_join_sum(
            st,
            &j,
            (&b, None),
            (&b, &r),
            1,
            (&mut ffn, &mut y),
        );
        ok &= clause(
            "fence sum: a short ffn",
            matches!(e, Err(GpuError::Shape { what, .. }) if what == "enqueue_gated_join_sum"),
            "a named Shape error",
        );
        let named = |e: Result<CardJoin, GpuError>| matches!(e, Err(GpuError::Shape { what, .. }) if what == "GatedJoin::load");
        ok &= clause(
            "fence load: an empty row, rows of two widths, an epsilon of zero or NaN",
            named(CardJoin::load(st, &[], &[], 1e-6))
                && named(CardJoin::load(st, &[1.0; 8], &[1.0; 7], 1e-6))
                && named(CardJoin::load(st, &[1.0; 8], &[1.0; 8], 0.0))
                && named(CardJoin::load(st, &[1.0; 8], &[1.0; 8], f32::NAN)),
            "each a named Shape error",
        );
        cx.gpu.take_fault()?;

        // One captured launch of each replays the eager run bit for bit.
        let (b, r) = (
            upload(cx, &vec![0.75f32; 2 * k])?,
            upload(cx, &vec![-1.25f32; 2 * k])?,
        );
        let mut eager = DeviceBuffer::zeroed(st, 2 * k)?;
        cx.gpu
            .elem()
            .enqueue_gated_join(st, &j, (&b, &r), 2, &mut eager)?;
        st.synchronize()?;
        let want = eager.to_host_vec(st)?;
        let mut y2 = DeviceBuffer::zeroed(st, 2 * k)?;
        let graph = cx.gpu.capture(|s| {
            cx.gpu
                .elem()
                .enqueue_gated_join(s, &j, (&b, &r), 2, &mut y2)
        })?;
        let mut replay = graph.node_count() == 1;
        for _ in 0..2 {
            graph.launch(st)?;
            st.synchronize()?;
            replay &= bits_equal(&y2.to_host_vec(st)?, &want);
        }
        replay &= cx.gpu.take_fault()?.is_none();
        ok &= clause("fence join capture", replay, "one node, two exact replays");
        Ok(ok)
    }

    // ------------------------------------------------------------ run

    /// The value of `--gguf PATH`.
    fn gguf_arg() -> Result<std::path::PathBuf, GateError> {
        let mut args = std::env::args().skip(1);
        while let Some(a) = args.next() {
            if a == "--gguf" {
                return args
                    .next()
                    .map(Into::into)
                    .ok_or_else(|| "--gguf takes the path of the cut's GGUF twin".into());
            }
        }
        Err("usage: gate_ergo_block --gguf PATH (the cut's GGUF twin, the fixture tier's file: `just gate-gpu-ergo-block`)".into())
    }

    pub fn run() -> Result<(), GateError> {
        bloomery_levers::at_main(&[])?;
        let path = gguf_arg()?;
        if path != std::path::Path::new(ergo::MODEL) {
            return Err(format!(
                "the sets were dumped from {}, not {}: a set of another file is stale by its `# model` line",
                ergo::MODEL,
                path.display()
            )
            .into());
        }
        let split = Split::open(&path).map_err(|e| format!("open {}: {e}", path.display()))?;
        expect_arch(&split, Arch::Ergo, "gate-gpu-ergo-block")?;
        let read = spec::read(&split)?;
        if read.spec.layers.len() < LAYERS {
            return Err(format!(
                "the file has {} layers, the gate reads {LAYERS}",
                read.spec.layers.len()
            )
            .into());
        }
        let eps = match read.spec.layers[0].residual {
            Residual::Gated { eps } => eps,
            ref other => return Err(format!("layer 0's residual is {other:?}, want Gated").into()),
        };
        let gpu = Gpu::new()?;
        println!(
            "gate_ergo_block: device {}, eps {eps:e}",
            gpu.device_name()?
        );
        let mut rows = Vec::new();
        let (mut card, mut host) = (Vec::new(), Vec::new());
        for l in 0..LAYERS {
            if read.spec.layers[l].residual != (Residual::Gated { eps }) {
                return Err(
                    format!("layer {l}'s residual is not layer 0's gated join at {eps:e}").into(),
                );
            }
            let v = |name: String| split_f32(&split, &name, EMBD);
            let r = LayerRows {
                post_a: v(names::post_attention_norm(l))?,
                scale_a: v(names::attn_resid_scale(l))?,
                post_f: v(names::post_ffw_norm(l))?,
                scale_f: v(names::ffn_resid_scale(l))?,
            };
            card.push((
                CardJoin::load(gpu.stream(), &r.post_a, &r.scale_a, eps)?,
                CardJoin::load(gpu.stream(), &r.post_f, &r.scale_f, eps)?,
            ));
            let h = |g: &[f32], s: &[f32]| {
                HostJoin::new(g.to_vec(), s.to_vec(), eps)
                    .ok_or_else(|| format!("layer {l}: the host join refused its rows"))
            };
            host.push(h(&r.post_f, &r.scale_f)?);
            rows.push(r);
        }
        let cx = Cx {
            gpu,
            eps,
            rows,
            card,
            host,
            split,
        };
        let mut ok = true;
        ok &= probe(&cx)?;
        for (set, short) in SETS {
            ok &= set_clauses(&cx, (set, short))?;
        }
        ok &= synthetic(&cx)?;
        ok &= fences(&cx)?;
        println!("gate_ergo_block: {}", verdict(ok));
        if ok { Ok(()) } else { Err(checks_failed()) }
    }
}
