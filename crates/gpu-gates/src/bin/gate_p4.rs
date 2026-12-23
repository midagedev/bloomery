//! GPU kernel gate for package P4 (docs/gpu-design.md work package): the
//! element-wise and reduction kernels of `bloomery_gpu::elem` — embedding row
//! dequant, rms_norm, rope, swiglu, the logit softcap (`softcap_rows`), the
//! per-head SSMax query scale (`ssmax_rows`), residual add (and the fused
//! three-input add, held to the two launches it replaces), routed-expert
//! weighted sum, argmax. Two layers per op (the package's gate rule):
//! - **Asserted**: device output vs a host scalar reference computed in this
//!   binary from the SAME input, f64 where a sum is involved, mirroring the
//!   CPU engine's op order per op (cited at each reference fn). Band: exact
//!   bits where the op is exact by construction (embed, add, argmax index);
//!   1e-5 for rms_norm and weighted_sum (reduction tree vs f64 serial);
//!   1e-6 for rope, swiglu and ssmax (plain f32 ops; swiglu's device `expf` vs
//!   the host's is the distance, printed; ssmax is also held to its graph's
//!   float order bit for bit). Plus a bit-identical rerun per shape.
//! - **Printed, never asserted**: `ik_rel` — the distance to ik CUDA's own
//!   dumped output for the same real input (the block-layer bands are pinned
//!   from these numbers by the lead, not chosen here). `swiglu` has no
//!   isolated oracle row (the reference fuses it with the matmul) and
//!   `argmax` compares indices, so those print `ik_rel=n/a`.
//!
//! Real inputs come from the CUDA oracle dump wherever it holds the op's
//! input; synthetic `activations()` only for shapes the dump cannot supply
//! (swiglu). Every chain is proven from MANIFEST.tsv (dims + op) before use;
//! the residual-add operand pairs are proven by element sums. An embedding id
//! past the table raises `FaultSite::TokenId` and writes a NaN row. One captured
//! graph (embed -> rms_norm -> argmax) must replay byte-identically to the
//! eager sequence.
//!
//! Dump convention this gate relies on, probe-verified on the box: VIEW
//! tensors are dumped as flat memory from the view's base pointer, not
//! materialized — `kv_compressed-L.0` is `kv_rope_compressed-L[0..]`,
//! `k_rope-L.0` is `[latent..]`, `q_rope-L.0` is `q-L[nope..]`. The flat
//! property is asserted before each use (`view_flat`); the kernel INPUTS
//! are the logical tensors, read through `load_ref_logical_in` (the v2
//! `.logical.f32` twins).

#[cfg(feature = "gpu")]
use bloomery_gpu_gates::oracle::deepseek2::{L_OUT_0, L_OUT_1, L_OUT_26};
#[cfg(feature = "gpu")]
use bloomery_gpu_gates::{GateError, RefManifest, RefRow};
#[cfg(feature = "gpu")]
use bloomery_gpu_gates::{
    activations, bits_equal, bytes_to_words, f32_tensor, load_ref_in, load_ref_logical_in,
    max_rel_err, open_model, ptx_shapes, ref_dir, ref_tensor_of, row_bytes, tensor_bytes,
    tensor_bytes_as, verdict, view_flat,
};
#[cfg(feature = "gpu")]
use cuda_core::DeviceBuffer;
#[cfg(feature = "gpu")]
use gguf::quant::{GgmlType, dequant_row};

#[cfg(feature = "gpu")]
fn main() -> std::process::ExitCode {
    bloomery_gpu_gates::exit_with("gate_p4", run())
}

#[cfg(feature = "gpu")]
fn run() -> Result<(), GateError> {
    use bloomery_gpu::arch::deepseek2::MlaParams;
    use bloomery_gpu::elem::{
        ARGMAX_THREADS, ElemKernels, HALF_ENCODE_MUL, HALF_ENCODE_REPORT, HALF_ENCODE_SAMPLES,
    };
    use bloomery_gpu::{DeviceTensor, Gpu};

    // Reduction ops' band vs the f64 host reference (the package's gate rule:
    // 1e-5 for a tree-vs-serial sum); 1e-6 for the plain-op band of rope and
    // swiglu where only last ulps can move.
    const REDUCE_BAND: f32 = 1e-5;
    const PLAIN_BAND: f32 = 1e-6;
    // The six-token prompt the CUDA dump was made for (positions 0..5).
    const PROMPT: [u32; 6] = [100000, 549, 6077, 280, 7239, 317];
    // The oracle's own sampled token for `result_output` (the dump's argmax).
    const IK_ARGMAX: u32 = 8913;

    let mut ok = true;
    let gguf = open_model()?;
    let gpu = Gpu::new()?;
    let elem = ElemKernels::load(gpu.context(), gpu.fault_word())?;
    let stream = gpu.stream();
    let man = RefManifest::read(&ref_dir())?;

    // The one architecture-wide rms epsilon the CPU engine reads for every
    // norm (attn_norm, ffn_norm, kv_a norm, output_norm alike) — the key
    // `forward::rms_eps` reads, never a literal.
    let eps: f32 = gguf
        .arch_get_f32("attention.layer_norm_rms_epsilon")
        .ok_or("gate_p4: metadata <arch>.attention.layer_norm_rms_epsilon missing")?;

    // The rope parameters, built by the CPU engine's own reader — the same
    // call the engine's own load makes; the YaRN cache must be the engine's
    // exact math.
    let mla = MlaParams::read(&gguf, 0)?;

    // The embedding table, uploaded once in the load-time format.
    let (emb_info, emb_bytes) = tensor_bytes_as(&gguf, "token_embd.weight", GgmlType::Q3_K, None)?;
    let &[2048, vocab, ..] = emb_info.dims.as_slice() else {
        return Err(format!(
            "token_embd.weight is {:?}, want [2048, vocab, ..]",
            emb_info.dims
        )
        .into());
    };
    let vocab = vocab as usize;
    let emb_words = bytes_to_words(emb_bytes);
    if !(vocab > 0 && emb_words.len().is_multiple_of(vocab) && emb_words.len() / vocab == 220) {
        return Err(format!(
            "token_embd.weight: {} words over {vocab} rows, want 220 per row",
            emb_words.len()
        )
        .into());
    }
    if let Some(&id) = PROMPT.iter().find(|&&id| id as usize >= vocab) {
        return Err(format!("prompt id {id} is past token_embd.weight's {vocab} rows").into());
    }
    let emb_dev = DeviceTensor::upload(stream, &emb_words, vocab, 220)?;
    let m = PROMPT.len();
    let ids_dev = DeviceBuffer::from_host(stream, &PROMPT)?;

    // ============================================================ embed
    {
        let mut y_dev = DeviceBuffer::<f32>::zeroed(stream, m * 2048)?;
        elem.enqueue_embed_rows(stream, &emb_dev, &ids_dev, &mut y_dev)?;
        stream.synchronize()?;
        let y = y_dev.to_host_vec(stream)?;
        elem.enqueue_embed_rows(stream, &emb_dev, &ids_dev, &mut y_dev)?;
        stream.synchronize()?;
        let rerun = bits_equal(&y, &y_dev.to_host_vec(stream)?);

        // Host reference: the scalar dequantizer on the same row bytes
        // (`forward::embed_with` runs dequant_row per id).
        let rb = row_bytes(GgmlType::Q3_K, 2048)?;
        let mut y_ref = vec![0.0f32; m * 2048];
        for (t, &id) in PROMPT.iter().enumerate() {
            dequant_row(
                GgmlType::Q3_K,
                &emb_bytes[id as usize * rb..][..rb],
                &mut y_ref[t * 2048..(t + 1) * 2048],
            )?;
        }
        let rel = max_rel_err(&y, &y_ref)?;
        let exact = bits_equal(&y, &y_ref);

        // Oracle: inp_embd (GET_ROWS of the same prompt).
        let row = man.tensor("inp_embd", 0)?;
        row.expect("inp_embd", "f32", [2048, 6, 1, 1], "GET_ROWS")?;
        let ik = ref_tensor_of(row)?;
        let ik_rel = max_rel_err(&y, &ik)?;

        let pass = exact && rel == 0.0 && rerun;
        println!(
            "shape op=embed ty=q3_K K=2048 vocab={vocab} m={m} max_rel_err={rel:.3e} bit_exact_host={exact} bit_identical_rerun={rerun} ik_rel={ik_rel:.3e} {}",
            verdict(pass)
        );
        if !pass {
            ok = false;
        }

        // An id past the table: the named fault, a NaN row, the other rows
        // unchanged.
        let clean = gpu.take_fault()?;
        let bad = [PROMPT[1], u32::try_from(vocab)? + 3, PROMPT[2]];
        let bad_dev = DeviceBuffer::from_host(stream, &bad)?;
        let mut yb = DeviceBuffer::<f32>::zeroed(stream, bad.len() * 2048)?;
        elem.enqueue_embed_rows(stream, &emb_dev, &bad_dev, &mut yb)?;
        let yb = yb.to_host_vec(stream)?;
        let fault = gpu.take_fault()?;
        let want =
            bloomery_gpu::Fault::at(bloomery_gpu::LAYER_NONE, bloomery_gpu::FaultSite::TokenId);
        let nan = yb[2048..4096].iter().filter(|v| v.is_nan()).count();
        let others =
            bits_equal(&yb[..2048], &y[2048..4096]) && bits_equal(&yb[4096..], &y[4096..6144]);
        let pass = clean.is_none() && fault == Some(want) && nan == 2048 && others;
        println!(
            "shape op=embed ty=q3_K id past the table ids={bad:?}: word_before={clean:?} fault=\"{}\" \
             (want \"{want}\") bad_row_nan={nan}/2048 (want all) other_rows_bit_identical={others} {}",
            fault.map_or_else(|| "none".to_owned(), |f| f.to_string()),
            verdict(pass)
        );
        if !pass {
            ok = false;
        }
    }

    // ========================================================== rms_norm
    // (label, input, output, out_occ, gain tensor). Each output row's op is
    // FUSED_RMS_NORM and its dims [K, m] match the input's, which proves the
    // chain. result_norm's input is dumped for the sampled position only
    // (m=1) — checked, not assumed.
    let rms_chains: [(&str, &str, &str, u32, &str); 4] = [
        (
            "attn_norm-0",
            "inp_embd",
            "attn_norm-0",
            0,
            "blk.0.attn_norm.weight",
        ),
        (
            "attn_norm-1",
            L_OUT_0,
            "attn_norm-1",
            0,
            "blk.1.attn_norm.weight",
        ),
        (
            "ffn_norm-1",
            "ffn_inp-1",
            "ffn_norm-1",
            0,
            "blk.1.ffn_norm.weight",
        ),
        (
            "result_norm",
            L_OUT_26,
            "result_norm",
            0,
            "output_norm.weight",
        ),
    ];
    for (label, in_name, out_name, out_occ, gain_name) in rms_chains {
        let (in_row, x) = load_ref_in(&man, in_name, 0)?;
        let out_row = man.tensor(out_name, out_occ)?;
        let k = in_row.ne[0] as usize;
        let mi = in_row.ne[1] as usize;
        in_row.expect(in_name, "f32", [k as u64, mi as u64, 1, 1], "in")?;
        out_row.expect(
            out_name,
            "f32",
            [k as u64, mi as u64, 1, 1],
            "FUSED_RMS_NORM",
        )?;
        let pass = rms_case(&elem, stream, &x, (k, mi), (&gguf, gain_name), out_row, eps)?;
        println!(
            "shape op=rms_norm site={label} K={k} m={mi} gain={gain_name} {}",
            pass.1
        );
        if !pass.0 {
            ok = false;
        }
    }
    // The kv_a norm: the input is the latent slice of kv_rope_compressed
    // (the dump's kv_compressed.0 VIEW is the flat base memory — proved
    // below — so the input is the row's logical twin).
    {
        let label = "kv_compressed-1";
        let (base_row, krc) = load_ref_in(&man, "kv_rope_compressed-1", 0)?;
        let kv_w = mla.latent + mla.rope_dims;
        base_row.expect(
            "kv_rope_compressed-1",
            "f32",
            [kv_w as u64, m as u64, 1, 1],
            "MUL_MAT",
        )?;
        let (view_row, view) = load_ref_in(&man, label, 0)?;
        view_row.expect(label, "f32", [mla.latent as u64, m as u64, 1, 1], "VIEW")?;
        view_flat(&view, &krc, 0, label)?;
        let x = load_ref_logical_in(&man, label, 0)?.1;
        let out_row = man.tensor(label, 1)?;
        out_row.expect(
            label,
            "f32",
            [mla.latent as u64, m as u64, 1, 1],
            "FUSED_RMS_NORM",
        )?;
        let pass = rms_case(
            &elem,
            stream,
            &x,
            (mla.latent, m),
            (&gguf, "blk.1.attn_kv_a_norm.weight"),
            out_row,
            eps,
        )?;
        println!(
            "shape op=rms_norm site={label} K={} m={m} gain=blk.1.attn_kv_a_norm.weight {}",
            mla.latent, pass.1
        );
        if !pass.0 {
            ok = false;
        }
    }

    // ============================================================== rope
    // q_rope-L occurrence 0 (VIEW) -> occurrence 1 (ROPE), same for k_rope-L;
    // positions 0..5, one host YaRN cache per position. The VIEW inputs are
    // flat base memory in the dump (proved per layer); the kernel inputs are
    // the rows' logical twins — the rope slice of each q-L head and the rope
    // tail of each token's kv_rope_compressed-L.
    {
        let nd = mla.rope_dims;
        if !nd.is_multiple_of(2) {
            return Err(format!("rope_dims {nd} is odd; rope rotates dim pairs").into());
        }
        let mut cs = vec![0.0f32; m * nd];
        let mut buf: Vec<f32> = Vec::new();
        for t in 0..m {
            mla.rope.cache_into(t as u32, &mut buf);
            cs[t * nd..(t + 1) * nd].copy_from_slice(&buf);
        }
        let cs_dev = DeviceBuffer::from_host(stream, &cs)?;
        for l in [0usize, 1, 26] {
            // The q side's base tensor, loaded for the flat-view proof.
            let q_name = format!("q-{l}");
            let (q_row, qv) = load_ref_in(&man, &q_name, 0)?;
            q_row.expect(
                &q_name,
                "f32",
                [(mla.n_head * mla.kq_head) as u64, m as u64, 1, 1],
                "MUL_MAT",
            )?;
            // The k side's base tensor, same proof.
            let krc_name = format!("kv_rope_compressed-{l}");
            let (krc_row, krc) = load_ref_in(&man, &krc_name, 0)?;
            let kv_w = mla.latent + nd;
            krc_row.expect(&krc_name, "f32", [kv_w as u64, m as u64, 1, 1], "MUL_MAT")?;
            for (what, n_vec) in [("q_rope", mla.n_head as u32), ("k_rope", 1u32)] {
                let name = format!("{what}-{l}");
                let (in_row, view) = load_ref_in(&man, &name, 0)?;
                let out_row = man.tensor(&name, 1)?;
                in_row.expect(&name, "f32", [nd as u64, n_vec as u64, m as u64, 1], "VIEW")?;
                out_row.expect(&name, "f32", [nd as u64, n_vec as u64, m as u64, 1], "ROPE")?;
                // Prove the flat-view convention: the dump equals the base
                // memory from the slice's start, which is NOT the logical
                // tensor fed to the kernel below.
                let base_off = if n_vec == 1 { mla.latent } else { mla.nope };
                view_flat(&view, if n_vec == 1 { &krc } else { &qv }, base_off, &name)?;
                let src = load_ref_logical_in(&man, &name, 0)?.1;

                let src_dev = DeviceBuffer::from_host(stream, &src)?;
                let mut dst_dev = DeviceBuffer::<f32>::zeroed(stream, src.len())?;
                elem.enqueue_rope(stream, &src_dev, &cs_dev, nd, n_vec, m, &mut dst_dev)?;
                stream.synchronize()?;
                let y = dst_dev.to_host_vec(stream)?;
                elem.enqueue_rope(stream, &src_dev, &cs_dev, nd, n_vec, m, &mut dst_dev)?;
                stream.synchronize()?;
                let rerun = bits_equal(&y, &dst_dev.to_host_vec(stream)?);

                let y_ref = rope_ref(&src, &cs, nd, n_vec as usize, m);
                let rel = max_rel_err(&y, &y_ref)?;
                let exact = bits_equal(&y, &y_ref);
                let ik = ref_tensor_of(out_row)?;
                let ik_rel = max_rel_err(&y, &ik)?;
                let pass = rel <= PLAIN_BAND && rerun;
                println!(
                    "shape op=rope site={name} n_dims={nd} n_vec={n_vec} m={m} max_rel_err={rel:.3e} bit_exact_host={exact} bit_identical_rerun={rerun} ik_rel={ik_rel:.3e} {}",
                    verdict(pass)
                );
                if !pass {
                    ok = false;
                }
            }
        }
    }

    // ============================================================ swiglu
    // No isolated oracle row exists: the reference fuses the combine with the
    // gate/up matmuls, so the dump holds only the fused output. Synthetic
    // activations at the three widths of the model (read from the file).
    {
        let sites = [
            ("shexp", "blk.1.ffn_gate_shexp.weight", 2816usize),
            ("dense0", "blk.0.ffn_gate.weight", 10944usize),
            ("expert", "blk.1.ffn_gate_exps.weight", 1408usize),
        ];
        let mut case = 0u32;
        for (site, tensor, ff) in sites {
            let (info, _) = tensor_bytes(&gguf, tensor)?;
            if info.dims.get(1) != Some(&(ff as u64)) {
                return Err(format!(
                    "{tensor} is {:?}, want intermediate width {ff} at dims[1]",
                    info.dims
                )
                .into());
            }
            for mm in [1usize, 8] {
                case += 1;
                let gate = activations(ff, mm, 7000 + case * 31);
                let up = activations(ff, mm, 9000 + case * 31);
                let g_dev = DeviceBuffer::from_host(stream, &gate)?;
                let u_dev = DeviceBuffer::from_host(stream, &up)?;
                let n = ff * mm;
                let mut y_dev = DeviceBuffer::<f32>::zeroed(stream, n)?;
                elem.enqueue_swiglu(stream, &g_dev, &u_dev, n, &mut y_dev)?;
                stream.synchronize()?;
                let y = y_dev.to_host_vec(stream)?;
                elem.enqueue_swiglu(stream, &g_dev, &u_dev, n, &mut y_dev)?;
                stream.synchronize()?;
                let rerun = bits_equal(&y, &y_dev.to_host_vec(stream)?);

                let y_ref: Vec<f32> = gate
                    .iter()
                    .zip(&up)
                    .map(|(&g, &u)| g / (1.0 + (-g).exp()) * u)
                    .collect();
                let rel = max_rel_err(&y, &y_ref)?;
                let pass = rel <= PLAIN_BAND && rerun;
                println!(
                    "shape op=swiglu site={site} n={ff} m={mm} max_rel_err={rel:.3e} bit_identical_rerun={rerun} ik_rel=n/a (fused into the matmul in the reference) {}",
                    verdict(pass)
                );
                if !pass {
                    ok = false;
                }
            }
        }
    }

    // ============================================================= softcap
    // `y = cap·tanh(y/cap)` in place, the head's epilogue: no oracle row
    // (the reference fuses it into the head dump), so synthetic logits at
    // the head's own cap (20) and one smaller (7), values planted across
    // tanh's range and past its saturation, plus the NaN and ±inf a
    // poisoned logit row can hold.
    {
        let mut case = 0u32;
        for (cap, name) in [(20.0f32, "head"), (7.0, "small")] {
            for n in [1024usize, 65536] {
                case += 1;
                // Small logits, ±cap (tanh saturates to ±1), values past ±cap
                // and one NaN, one +inf, one -inf in every case.
                let mut x = activations(n, 1, 8000 + case * 17);
                x[0] = f32::NAN;
                x[1] = f32::INFINITY;
                x[2] = f32::NEG_INFINITY;
                for &i in &[3usize, 4, 5] {
                    x[i] = cap * 1e3 * (i as f32 - 4.0);
                }
                let mut y_dev = DeviceBuffer::from_host(stream, &x)?;
                elem.enqueue_softcap_rows(stream, &mut y_dev, n, cap)?;
                stream.synchronize()?;
                let y = y_dev.to_host_vec(stream)?;
                // In place: the rerun starts again from `x`.
                y_dev = DeviceBuffer::from_host(stream, &x)?;
                elem.enqueue_softcap_rows(stream, &mut y_dev, n, cap)?;
                stream.synchronize()?;
                let rerun = bits_equal(&y, &y_dev.to_host_vec(stream)?);

                let y_ref: Vec<f32> = x.iter().map(|&v| (v / cap).tanh() * cap).collect();
                // `max_rel_err` refuses a non-finite side, so the band runs
                // on the finite tail past the six planted values.
                let rel = max_rel_err(&y[6..], &y_ref[6..])?;
                // The device tanh is libdevice's and the host's differs by
                // ulps (crate::gelu's note), so a band, not bits; the planted
                // NaN and the two infs are exact: tanh's own values.
                let nan_nan = y[0].is_nan();
                let inf_cap = y[1] == cap && y[2] == -cap;
                let pass = rel <= PLAIN_BAND && rerun && nan_nan && inf_cap;
                println!(
                    "shape op=softcap cap={name}({cap}) n={n} max_rel_err={rel:.3e} \
                     bit_identical_rerun={rerun} nan_stays_nan={nan_nan} inf_is_pm_cap={inf_cap} \
                     ik_rel=n/a (fused into the head in the reference) {}",
                    verdict(pass)
                );
                if !pass {
                    ok = false;
                }
            }
        }
        // Refusals by name: a zero and a non-finite cap, a zero n, a short y.
        for (cap, why) in [
            (0.0f32, "cap_zero"),
            (f32::NAN, "cap_nan"),
            (f32::INFINITY, "cap_inf"),
        ] {
            let mut y_dev = DeviceBuffer::zeroed(stream, 8)?;
            let refused = elem
                .enqueue_softcap_rows(stream, &mut y_dev, 8, cap)
                .is_err();
            println!(
                "refusal op=softcap {why} refused={refused} {}",
                verdict(refused)
            );
            if !refused {
                ok = false;
            }
        }
        let mut y_dev = DeviceBuffer::zeroed(stream, 8)?;
        let refused = elem
            .enqueue_softcap_rows(stream, &mut y_dev, 0, 20.0)
            .is_err();
        println!(
            "refusal op=softcap n_zero refused={refused} {}",
            verdict(refused)
        );
        ok &= refused;
        let refused = elem
            .enqueue_softcap_rows(stream, &mut y_dev, 9, 20.0)
            .is_err();
        println!(
            "refusal op=softcap y_short refused={refused} {}",
            verdict(refused)
        );
        ok &= refused;
    }

    // ============================================================= ssmax
    // `x[t][head][i] *= (basis(pos_t)·s[head]) + b[head]` in place, the
    // per-head SSMax query scale of Mistral Large 4 (llama.cpp's graph:
    // `build_ssmax` over the attention-temperature input): no oracle row, so
    // synthetic rows at one and 37 tokens, 64 and 32 heads of 128 values, the
    // positions at the table's ends and scattered. The asserted band is the
    // plain-op band against an f64 host reference (the position's logarithm
    // in f64, the whole expression in f64), and the kernel is also held to the
    // reference graph's own float order on the host — the position basis
    // `((ln(pos + 1) + 1) rounded to f32) − 1`, the product and the sum each
    // rounded — bit for bit, with a rerun.
    {
        // The reference graph's order, from the position (llama.cpp's
        // `llm_graph_input_attn_temp::set_input` with the log form, floor
        // scale 1, scale 1, offset 0, then `ggml_scale_bias(…, 1, −1)`).
        let basis_ref = |p: u32| -> f32 {
            let at = f64::from(p as f32) + 1.0;
            let attn_scale = (at.ln() * 1.0 + 1.0) as f32;
            attn_scale * 1.0 + -1.0
        };
        const D: usize = 128;
        let per_head = |h: usize, seed: u32| -> (Vec<f32>, Vec<f32>) {
            let s = (0..h)
                .map(|j| 0.1 + 0.2 * ((j * 37 + seed as usize) % 17) as f32 / 17.0)
                .collect();
            let b = (0..h)
                .map(|j| 0.8 + 0.4 * ((j * 11 + seed as usize) % 13) as f32 / 13.0)
                .collect();
            (s, b)
        };
        let mut case = 0u32;
        let cases: [(&str, usize, Vec<u32>); 5] = [
            ("one_pos0", 1, vec![0]),
            ("one_pos1500", 1, vec![1500]),
            ("t37_from0", 37, (0..37).collect()),
            ("t37_from2011", 37, (2011..2048).collect()),
            (
                "t37_scattered",
                37,
                (0..37).map(|i| (i * 55 + 3) % 2048).collect(),
            ),
        ];
        for (label, t, pos) in &cases {
            for h in [64usize, 32] {
                case += 1;
                let n = t * h * D;
                let x = activations(n, 1, 9000 + case * 13);
                let (s, b) = per_head(h, case);
                let pos_dev = DeviceBuffer::from_host(stream, pos)?;
                let s_dev = DeviceBuffer::from_host(stream, &s)?;
                let b_dev = DeviceBuffer::from_host(stream, &b)?;
                let mut y_dev = DeviceBuffer::from_host(stream, &x)?;
                elem.enqueue_ssmax_rows(
                    stream,
                    &mut y_dev,
                    &pos_dev,
                    &s_dev,
                    &b_dev,
                    h,
                    D,
                    *t,
                    gpu.unlabelled_sink(),
                )?;
                stream.synchronize()?;
                let y = y_dev.to_host_vec(stream)?;
                // In place: the rerun starts again from `x`.
                y_dev = DeviceBuffer::from_host(stream, &x)?;
                elem.enqueue_ssmax_rows(
                    stream,
                    &mut y_dev,
                    &pos_dev,
                    &s_dev,
                    &b_dev,
                    h,
                    D,
                    *t,
                    gpu.unlabelled_sink(),
                )?;
                stream.synchronize()?;
                let rerun = bits_equal(&y, &y_dev.to_host_vec(stream)?);

                let mut y_f64 = Vec::with_capacity(n);
                let mut y_graph = Vec::with_capacity(n);
                for (tok, &p) in pos.iter().enumerate() {
                    let lp = (f64::from(p) + 1.0).ln();
                    let basis = basis_ref(p);
                    for head in 0..h {
                        let factor = f64::from(s[head]) * lp + f64::from(b[head]);
                        let f32_factor = (basis * s[head]) + b[head];
                        for i in 0..D {
                            let v = x[(tok * h + head) * D + i];
                            y_f64.push((f64::from(v) * factor) as f32);
                            y_graph.push(v * f32_factor);
                        }
                    }
                }
                let rel = max_rel_err(&y, &y_f64)?;
                let exact = bits_equal(&y, &y_graph);
                let pass = rel <= PLAIN_BAND && exact && rerun;
                println!(
                    "shape op=ssmax case={label} t={t} h={h} d={D} max_rel_err={rel:.3e} \
                     bit_exact_graph_order={exact} bit_identical_rerun={rerun} \
                     ik_rel=n/a (no isolated oracle row) {}",
                    verdict(pass)
                );
                if !pass {
                    ok = false;
                }
            }
        }

        // The basis alone, over every position below 4096 and the ends of the
        // f32's integer range: one head of one value, `x = 1`, `s = 1`, `b =
        // 0`, so the product and the sum change no bit and the value is the
        // basis. A position the f32 cannot hold rounds first, as the
        // reference's input holds it.
        let mut pos: Vec<u32> = (0..4096).collect();
        pos.extend([1 << 20, (1 << 24) - 1, 1 << 24, (1 << 24) + 1, u32::MAX]);
        let m = pos.len();
        let pos_dev = DeviceBuffer::from_host(stream, &pos)?;
        let one = DeviceBuffer::from_host(stream, &[1.0f32])?;
        let zero = DeviceBuffer::from_host(stream, &[0.0f32])?;
        let mut y_dev = DeviceBuffer::from_host(stream, &vec![1.0f32; m])?;
        elem.enqueue_ssmax_rows(
            stream,
            &mut y_dev,
            &pos_dev,
            &one,
            &zero,
            1,
            1,
            m,
            gpu.unlabelled_sink(),
        )?;
        stream.synchronize()?;
        let y = y_dev.to_host_vec(stream)?;
        let want: Vec<f32> = pos.iter().map(|&p| basis_ref(p)).collect();
        let bad = y
            .iter()
            .zip(&want)
            .filter(|(g, w)| g.to_bits() != w.to_bits())
            .count();
        let pass = bad == 0;
        println!(
            "shape op=ssmax basis positions={m} (0..4096 and 2^20, 2^24±1, u32::MAX) h=1 d=1 \
             bits_off_the_graph_order={bad} {}",
            verdict(pass)
        );
        if !pass {
            ok = false;
        }

        // Refusals by name: an empty token, head and width, a short `x`, a
        // short `pos`, `s` and `b`.
        let pos1 = DeviceBuffer::from_host(stream, &[0u32])?;
        let s2 = DeviceBuffer::from_host(stream, &[0.5f32, 0.5])?;
        let b2 = DeviceBuffer::from_host(stream, &[1.0f32, 1.0])?;
        let mut x8 = DeviceBuffer::from_host(stream, &[1.0f32; 8])?;
        let refusals: [(&str, bool); 7] = [
            (
                "m_zero",
                elem.enqueue_ssmax_rows(
                    stream,
                    &mut x8,
                    &pos1,
                    &s2,
                    &b2,
                    2,
                    4,
                    0,
                    gpu.unlabelled_sink(),
                )
                .is_err(),
            ),
            (
                "h_zero",
                elem.enqueue_ssmax_rows(
                    stream,
                    &mut x8,
                    &pos1,
                    &s2,
                    &b2,
                    0,
                    4,
                    1,
                    gpu.unlabelled_sink(),
                )
                .is_err(),
            ),
            (
                "d_zero",
                elem.enqueue_ssmax_rows(
                    stream,
                    &mut x8,
                    &pos1,
                    &s2,
                    &b2,
                    2,
                    0,
                    1,
                    gpu.unlabelled_sink(),
                )
                .is_err(),
            ),
            (
                "x_short",
                elem.enqueue_ssmax_rows(
                    stream,
                    &mut x8,
                    &pos1,
                    &s2,
                    &b2,
                    2,
                    5,
                    1,
                    gpu.unlabelled_sink(),
                )
                .is_err(),
            ),
            (
                "pos_short",
                elem.enqueue_ssmax_rows(
                    stream,
                    &mut x8,
                    &pos1,
                    &s2,
                    &b2,
                    2,
                    2,
                    2,
                    gpu.unlabelled_sink(),
                )
                .is_err(),
            ),
            (
                "s_short",
                elem.enqueue_ssmax_rows(
                    stream,
                    &mut x8,
                    &pos1,
                    &one,
                    &b2,
                    2,
                    4,
                    1,
                    gpu.unlabelled_sink(),
                )
                .is_err(),
            ),
            (
                "b_short",
                elem.enqueue_ssmax_rows(
                    stream,
                    &mut x8,
                    &pos1,
                    &s2,
                    &zero,
                    2,
                    4,
                    1,
                    gpu.unlabelled_sink(),
                )
                .is_err(),
            ),
        ];
        for (why, refused) in refusals {
            println!(
                "refusal op=ssmax {why} refused={refused} {}",
                verdict(refused)
            );
            ok &= refused;
        }

        // A value the rule leaves not finite raises the fault word and the
        // write stays defined: a NaN scale (a corrupted ssmax bias makes the
        // index queries it scales NaN), a finite value and scale whose
        // product overflows, and a normal input that raises nothing.
        let clean = gpu.take_fault()?;
        let s_nan = DeviceBuffer::from_host(stream, &[f32::NAN])?;
        let mut y1 = DeviceBuffer::from_host(stream, &[1.0f32])?;
        elem.enqueue_ssmax_rows(
            stream,
            &mut y1,
            &pos1,
            &s_nan,
            &zero,
            1,
            1,
            1,
            gpu.unlabelled_sink(),
        )?;
        stream.synchronize()?;
        let nan = y1.to_host_vec(stream)?[0];
        let nan_fault = gpu.take_fault()?;
        let b_two = DeviceBuffer::from_host(stream, &[2.0f32])?;
        let mut y2 = DeviceBuffer::from_host(stream, &[f32::MAX])?;
        elem.enqueue_ssmax_rows(
            stream,
            &mut y2,
            &pos1,
            &one,
            &b_two,
            1,
            1,
            1,
            gpu.unlabelled_sink(),
        )?;
        stream.synchronize()?;
        let inf = y2.to_host_vec(stream)?[0];
        let inf_fault = gpu.take_fault()?;
        let mut y3 = DeviceBuffer::from_host(stream, &[1.0f32])?;
        elem.enqueue_ssmax_rows(
            stream,
            &mut y3,
            &pos1,
            &one,
            &one,
            1,
            1,
            1,
            gpu.unlabelled_sink(),
        )?;
        stream.synchronize()?;
        let norm = y3.to_host_vec(stream)?[0];
        let none_fault = gpu.take_fault()?;
        let want = bloomery_gpu::Fault::at(
            bloomery_gpu::LAYER_NONE,
            bloomery_gpu::FaultSite::F32Product,
        );
        let pass = clean.is_none()
            && nan_fault == Some(want)
            && inf_fault == Some(want)
            && none_fault.is_none()
            && nan.is_nan()
            && inf.is_infinite();
        println!(
            "shape op=ssmax non-finite products: word_before={clean:?} nan_scale fault=\"{}\" \
             (want \"{want}\") overflow fault=\"{}\" normal fault={none_fault:?}, the writes stay \
             defined (NaN {nan}, inf {inf}, normal {norm}) {}",
            nan_fault.map_or_else(|| "none".to_owned(), |f| f.to_string()),
            inf_fault.map_or_else(|| "none".to_owned(), |f| f.to_string()),
            verdict(pass)
        );
        if !pass {
            ok = false;
        }
    }

    // =============================================================== add
    // (out, a, b) with the operand pairs proven by element sums before use.
    {
        let chains = [
            ("ffn_inp-1", "kqv_out-1", L_OUT_0),
            ("ffn_out-1", "ffn_moe_out-1", "ffn_shexp-1"),
            (L_OUT_1, "ffn_out-1", "ffn_inp-1"),
            (L_OUT_0, "ffn_out-0", "ffn_inp-0"),
        ];
        for (out_name, a_name, b_name) in chains {
            let (a_row, a) = load_ref_in(&man, a_name, 0)?;
            let (b_row, b) = load_ref_in(&man, b_name, 0)?;
            let (out_row, out) = load_ref_in(&man, out_name, 0)?;
            a_row.expect(a_name, "f32", [2048, 6, 1, 1], "in")?;
            b_row.expect(b_name, "f32", [2048, 6, 1, 1], "in")?;
            out_row.expect(out_name, "f32", [2048, 6, 1, 1], "ADD")?;
            let (sa, sb, so) = (f64_sum(&a), f64_sum(&b), f64_sum(&out));
            if (sa + sb - so).abs() > 1e-3 * so.abs().max(1.0) {
                println!(
                    "skip op=add out={out_name} reason=\"sum({a_name})+sum({b_name})={} != sum({out_name})={} — dump does not pair these operands\"",
                    sa + sb,
                    so
                );
                continue;
            }
            let n = a.len();
            let a_dev = DeviceBuffer::from_host(stream, &a)?;
            let b_dev = DeviceBuffer::from_host(stream, &b)?;
            let mut y_dev = DeviceBuffer::<f32>::zeroed(stream, n)?;
            elem.enqueue_add(stream, &a_dev, &b_dev, n, &mut y_dev)?;
            stream.synchronize()?;
            let y = y_dev.to_host_vec(stream)?;
            elem.enqueue_add(stream, &a_dev, &b_dev, n, &mut y_dev)?;
            stream.synchronize()?;
            let rerun = bits_equal(&y, &y_dev.to_host_vec(stream)?);

            // Exact: the host reference is the same single add per element.
            let y_ref: Vec<f32> = a.iter().zip(&b).map(|(&av, &bv)| av + bv).collect();
            let rel = max_rel_err(&y, &y_ref)?;
            let exact = bits_equal(&y, &y_ref);
            let ik_rel = max_rel_err(&y, &out)?;
            let pass = exact && rel == 0.0 && rerun;
            println!(
                "shape op=add site={out_name}={a_name}+{b_name} n=2048 m=6 max_rel_err={rel:.3e} bit_exact_host={exact} bit_identical_rerun={rerun} ik_rel={ik_rel:.3e} {}",
                verdict(pass)
            );
            if !pass {
                ok = false;
            }

            // The fused three-input add is the two launches it replaces: `a + b` into a
            // temporary, then `c + that` (the MoE layer's delta plus the shared expert's down,
            // then the residual), bit for bit, and the host's `(a + b) + c`. `c` is `b` shifted
            // by one element, so the two association orders round differently (`a + (b + c)`
            // would not pass).
            let c: Vec<f32> = (0..n).map(|i| b[(i + 1) % n]).collect();
            let c_dev = DeviceBuffer::from_host(stream, &c)?;
            let mut tmp_dev = DeviceBuffer::<f32>::zeroed(stream, n)?;
            let mut two_dev = DeviceBuffer::<f32>::zeroed(stream, n)?;
            let mut fused_dev = DeviceBuffer::<f32>::zeroed(stream, n)?;
            elem.enqueue_add(stream, &a_dev, &b_dev, n, &mut tmp_dev)?;
            elem.enqueue_add(stream, &c_dev, &tmp_dev, n, &mut two_dev)?;
            elem.enqueue_add3(stream, (&a_dev, &b_dev, &c_dev), n, &mut fused_dev)?;
            stream.synchronize()?;
            let (two, fused) = (two_dev.to_host_vec(stream)?, fused_dev.to_host_vec(stream)?);
            let fused_ref: Vec<f32> = (0..n).map(|i| (a[i] + b[i]) + c[i]).collect();
            let same_two = bits_equal(&fused, &two);
            let same_host = bits_equal(&fused, &fused_ref);
            // The shifted `c` must make the order matter, or the clause proves nothing.
            let order_moves = (0..n)
                .any(|i| ((a[i] + b[i]) + c[i]).to_bits() != (a[i] + (b[i] + c[i])).to_bits());
            let pass3 = same_two && same_host && order_moves;
            println!(
                "shape op=add3 site={out_name}=({a_name}+{b_name})+{b_name}<<1 n=2048 m=6 bit_equal_two_launches={same_two} bit_exact_host={same_host} order_moves={order_moves} {}",
                verdict(pass3)
            );
            if !pass3 {
                ok = false;
            }
        }
    }

    // ====================================================== weighted_sum
    // ffn_moe_down-1 [2048, 6, 6] (MUL_MAT_ID) with ffn_moe_weights-1
    // [1, 6, 6] (GET_ROWS) -> ffn_moe_out-1 (MUL_MULTI_ADD); token 0 alone
    // for the m=1 shape.
    {
        let (down_row, down) = load_ref_in(&man, "ffn_moe_down-1", 0)?;
        let (w_row, wts) = load_ref_in(&man, "ffn_moe_weights-1", 0)?;
        let (out_row, out) = load_ref_in(&man, "ffn_moe_out-1", 0)?;
        down_row.expect("ffn_moe_down-1", "f32", [2048, 6, 6, 1], "MUL_MAT_ID")?;
        w_row.expect("ffn_moe_weights-1", "f32", [1, 6, 6, 1], "GET_ROWS")?;
        out_row.expect("ffn_moe_out-1", "f32", [2048, 6, 1, 1], "MUL_MULTI_ADD")?;
        let (rows, n_exp) = (2048usize, 6u32);
        for mm in [6usize, 1] {
            let span = n_exp as usize * rows * mm;
            let down_dev = DeviceBuffer::from_host(stream, &down[..span])?;
            let w_dev = DeviceBuffer::from_host(stream, &wts[..n_exp as usize * mm])?;
            let mut y_dev = DeviceBuffer::<f32>::zeroed(stream, rows * mm)?;
            elem.enqueue_weighted_sum(stream, &down_dev, &w_dev, rows, n_exp, mm, &mut y_dev)?;
            stream.synchronize()?;
            let y = y_dev.to_host_vec(stream)?;
            elem.enqueue_weighted_sum(stream, &down_dev, &w_dev, rows, n_exp, mm, &mut y_dev)?;
            stream.synchronize()?;
            let rerun = bits_equal(&y, &y_dev.to_host_vec(stream)?);

            // f64 reference, experts ascending in the buffer's expert axis
            // (`moe`'s scatter order: plain multiply then add per term).
            let mut y_ref = vec![0.0f32; rows * mm];
            for t in 0..mm {
                for d in 0..rows {
                    let mut acc = 0.0f64;
                    for e in 0..n_exp as usize {
                        acc += f64::from(wts[t * n_exp as usize + e])
                            * f64::from(down[(t * n_exp as usize + e) * rows + d]);
                    }
                    y_ref[t * rows + d] = acc as f32;
                }
            }
            let rel = max_rel_err(&y, &y_ref)?;
            let ik_rel = max_rel_err(&y, &out[..rows * mm])?;
            let pass = rel <= REDUCE_BAND && rerun;
            println!(
                "shape op=weighted_sum site=ffn_moe_out-1 rows={rows} n_exp={n_exp} m={mm} max_rel_err={rel:.3e} bit_identical_rerun={rerun} ik_rel={ik_rel:.3e} {}",
                verdict(pass)
            );
            if !pass {
                ok = false;
            }
        }
    }

    // ============================================================ argmax
    {
        let (out_row, logits) = load_ref_in(&man, "result_output", 0)?;
        out_row.expect("result_output", "f32", [102400, 1, 1, 1], "MUL_MAT")?;
        let host = argmax_ref(&logits);
        let x_dev = DeviceBuffer::from_host(stream, &logits)?;
        // The index, then the fault word and its layer's site mask — the
        // head's readback. Read as `Head::tokens` reads it: a raised word is
        // a fault, never an index.
        let read_argmax = |buf: &DeviceBuffer<u32>| -> Result<(u32, bool), GateError> {
            let out = buf.to_host_vec(stream)?;
            Ok((
                out[0],
                bloomery_gpu::Fault::from_words(out[1], out[2]).is_none(),
            ))
        };
        let mut idx_dev = DeviceBuffer::<u32>::zeroed(stream, 3)?;
        elem.enqueue_argmax_fault(
            stream,
            &x_dev,
            logits.len(),
            gpu.unlabelled_sink(),
            &mut idx_dev,
        )?;
        stream.synchronize()?;
        let (dev, clean1) = read_argmax(&idx_dev)?;
        elem.enqueue_argmax_fault(
            stream,
            &x_dev,
            logits.len(),
            gpu.unlabelled_sink(),
            &mut idx_dev,
        )?;
        stream.synchronize()?;
        let (dev2, clean2) = read_argmax(&idx_dev)?;
        let rerun = dev2 == dev;
        let clean = clean1 && clean2;

        let pass = dev == host && dev == IK_ARGMAX && rerun && clean;
        println!(
            "shape op=argmax n={} argmax_dev={dev} argmax_host={host} bit_identical_rerun={rerun} fault_clean={clean} ik_rel=n/a (integer index; ik_argmax={IK_ARGMAX}) {}",
            logits.len(),
            verdict(pass)
        );
        if !pass {
            ok = false;
        }

        // Tie rule: equal maxima, the LOWEST index must win. The parallel
        // reduce merges in three stages, and a careless combine breaks a
        // different one of them, so every case below names the stage it
        // aims at (ARGMAX_THREADS threads, 32 lanes per warp): two indices
        // ARGMAX_THREADS apart land in one thread's own strided scan, two
        // adjacent indices in one warp's butterfly, two 32 apart in
        // different warps' shared slots — that last one is the only case a
        // `>=` in the final warp walk cannot survive. The boundary cases are
        // a tie at index 0, a tie at the last index, and an all-equal
        // vector, where every stage compares equal values from start to end.
        // The last case is a length that is not a multiple of the block
        // width, with a poison maximum parked one past `n` in a longer
        // buffer: a scan bound rounded up to the stride reads it and loses.
        {
            const TIE_N: usize = 102400;
            let base = |seed: u32, n: usize| -> Vec<f32> {
                let mut v = activations(n, 1, seed);
                for x in v.iter_mut() {
                    *x *= 0.25;
                }
                v
            };
            let mut cases: Vec<(&str, Vec<f32>, usize, u32)> = Vec::new();

            // Same thread's own scan: 100 and 100 + ARGMAX_THREADS.
            let mut v = base(5555, TIE_N);
            v[100] = 4.0;
            v[100 + ARGMAX_THREADS] = 4.0;
            cases.push(("same_thread", v, TIE_N, 100));

            // Same warp, adjacent lanes.
            let mut v = base(5556, TIE_N);
            v[100] = 4.0;
            v[101] = 4.0;
            cases.push(("same_warp", v, TIE_N, 100));

            // Different warps (32 apart), plus a third far-away tie.
            let mut v = base(5557, TIE_N);
            v[100] = 4.0;
            v[132] = 4.0;
            v[70000] = 4.0;
            cases.push(("cross_warp", v, TIE_N, 100));

            // The first index tied with a later one.
            let mut v = base(5558, TIE_N);
            v[0] = 4.0;
            v[9999] = 4.0;
            cases.push(("first_index", v, TIE_N, 0));

            // The last index tied with an earlier one: the winner is the
            // earlier one, and the tail must still have been scanned.
            let mut v = base(5559, TIE_N);
            v[TIE_N - 1] = 4.0;
            v[TIE_N - 1 - ARGMAX_THREADS] = 4.0;
            cases.push(("last_index", v, TIE_N, (TIE_N - 1 - ARGMAX_THREADS) as u32));

            // The last index alone: the unique maximum at the very end.
            let mut v = base(5560, TIE_N);
            v[TIE_N - 1] = 4.0;
            cases.push(("tail_unique", v, TIE_N, (TIE_N - 1) as u32));

            // Every value equal.
            cases.push(("all_equal", vec![0.5f32; TIE_N], TIE_N, 0));

            // n not a multiple of the block width, with a poison maximum at
            // index n of a longer buffer.
            const RAGGED_N: usize = 1000;
            let mut v = base(5561, RAGGED_N + ARGMAX_THREADS);
            v[777] = 4.0;
            for x in v.iter_mut().skip(RAGGED_N) {
                *x = 9.0;
            }
            cases.push(("ragged_n_poison_past_n", v, RAGGED_N, 777));

            let mut t_idx = DeviceBuffer::<u32>::zeroed(stream, 3)?;
            for (label, x, n, want) in cases {
                let host = argmax_ref(&x[..n]);
                let x_dev = DeviceBuffer::from_host(stream, &x)?;
                elem.enqueue_argmax_fault(stream, &x_dev, n, gpu.unlabelled_sink(), &mut t_idx)?;
                stream.synchronize()?;
                let (got, clean) = read_argmax(&t_idx)?;
                let pass = got == want && host == want && clean;
                println!(
                    "shape op=argmax tie_case={label} n={n} buf={} argmax_dev={got} argmax_host={host} want={want} fault_clean={clean} {}",
                    x.len(),
                    verdict(pass)
                );
                if !pass {
                    ok = false;
                }
            }
        }

        // ======================================= captured graph (3 ops)
        // embed -> rms_norm -> argmax over resident buffers, eager vs one
        // captured replay: byte identity, three nodes.
        let gain0 = f32_tensor(&gguf, "blk.0.attn_norm.weight", 2048)?;
        let gain0_dev = DeviceBuffer::from_host(stream, &gain0)?;
        let mut emb_y = DeviceBuffer::<f32>::zeroed(stream, m * 2048)?;
        let mut norm_y = DeviceBuffer::<f32>::zeroed(stream, m * 2048)?;
        let mut am_y = DeviceBuffer::<u32>::zeroed(stream, 3)?;
        let run3 = |emb_y: &mut DeviceBuffer<f32>,
                    norm_y: &mut DeviceBuffer<f32>,
                    am_y: &mut DeviceBuffer<u32>|
         -> Result<(), bloomery_gpu::GpuError> {
            elem.enqueue_embed_rows(stream, &emb_dev, &ids_dev, emb_y)?;
            elem.enqueue_rms_norm(stream, emb_y, &gain0_dev, eps, 2048, m, norm_y)?;
            elem.enqueue_argmax_fault(stream, &x_dev, logits.len(), gpu.unlabelled_sink(), am_y)
        };
        run3(&mut emb_y, &mut norm_y, &mut am_y)?;
        stream.synchronize()?;
        let (e_e, n_e, a_e) = (
            emb_y.to_host_vec(stream)?,
            norm_y.to_host_vec(stream)?,
            am_y.to_host_vec(stream)?,
        );
        let graph = gpu.capture(|_| run3(&mut emb_y, &mut norm_y, &mut am_y))?;
        graph.launch(stream)?;
        stream.synchronize()?;
        let identical = bits_equal(&e_e, &emb_y.to_host_vec(stream)?)
            && bits_equal(&n_e, &norm_y.to_host_vec(stream)?)
            && a_e == am_y.to_host_vec(stream)?;
        let nodes = graph.node_count();
        let g_pass = identical && nodes == 3;
        println!(
            "graph ops=embed+rms_norm+argmax eager_vs_graph_bit_identical={identical} graph_nodes={nodes} {}",
            verdict(g_pass)
        );
        if !g_pass {
            ok = false;
        }

        // ---- lead-only timing under the machine lease
        // (`time-gate.sh gate_p4 --time-argmax`); correctness runs never
        // reach this. What it prices is the argmax's launch geometry over
        // the head's real width: one captured single-node graph replayed N
        // times, with an empty-kernel graph as the submission floor, so the
        // difference is the kernel body and not the submit path.
        if std::env::args().any(|a| a == "--time-argmax") {
            const N: u32 = 2000;
            let probe = bloomery_gpu::probe::Probe::load(gpu.context())?;
            let mut tbuf = DeviceBuffer::<f32>::zeroed(stream, 32)?;
            let empty = gpu.capture(|_| probe.enqueue_touch(stream, &mut tbuf))?;
            let am = gpu.capture(|_| {
                elem.enqueue_argmax_fault(
                    stream,
                    &x_dev,
                    logits.len(),
                    gpu.unlabelled_sink(),
                    &mut idx_dev,
                )
            })?;
            let time_replays = |g: &bloomery_gpu::Graph| -> Result<f64, GateError> {
                for _ in 0..2 {
                    g.launch(stream)?;
                }
                stream.synchronize()?;
                let t0 = std::time::Instant::now();
                for _ in 0..N {
                    g.launch(stream)?;
                }
                stream.synchronize()?;
                Ok(t0.elapsed().as_secs_f64() * 1e6 / f64::from(N))
            };
            let argmax_us = time_replays(&am)?;
            let touch_us = time_replays(&empty)?;
            println!(
                "time op=argmax n={} reps={N} argmax_us_per_replay={argmax_us:.3} \
                 touch1_us_per_replay={touch_us:.3} net_us={:.3}",
                logits.len(),
                argmax_us - touch_us
            );
        }
    }

    // ======================================================= f16 decode
    // Exhaustive: every one of the 65,536 f16 bit patterns through the
    // device's `cores::half_to_f32` against `gguf::quant::half_to_f32`, the
    // host transcription gate-1-1 pins against ggml's own table. Compared
    // bit for bit over the whole input space, NaN payloads included — that
    // is the decode's contract, and it is what separates the transcription
    // from the hardware's `cvt.f32.f16`, which agrees on every finite and
    // infinite input and canonicalizes every NaN payload to one quiet NaN.
    // The two mismatch classes are counted apart so a failure says which.
    {
        const N16: usize = 1 << 16;
        let bits: Vec<u32> = (0..N16 as u32).collect();
        let bits_dev = DeviceBuffer::from_host(stream, &bits)?;
        let mut y_dev = DeviceBuffer::<f32>::zeroed(stream, N16)?;
        elem.enqueue_half_decode(stream, &bits_dev, &mut y_dev)?;
        stream.synchronize()?;
        let y = y_dev.to_host_vec(stream)?;

        let mut finite_bad = 0usize;
        let mut nan_bad = 0usize;
        let mut first_bad: Option<(u16, u32, u32)> = None;
        for (b, &got) in y[..N16].iter().enumerate() {
            let want = gguf::quant::half_to_f32(b as u16);
            if got.to_bits() == want.to_bits() {
                continue;
            }
            if want.is_nan() && got.is_nan() {
                nan_bad += 1;
            } else {
                finite_bad += 1;
            }
            if first_bad.is_none() {
                first_bad = Some((b as u16, want.to_bits(), got.to_bits()));
            }
        }
        let shown = match first_bad {
            Some((b, w, g)) => format!("first_diff=0x{b:04x}:host=0x{w:08x},dev=0x{g:08x}"),
            None => "first_diff=none".to_string(),
        };
        let pass = finite_bad == 0 && nan_bad == 0;
        println!(
            "shape op=half_decode patterns={N16} non_nan_mismatches={finite_bad} \
             nan_bit_pattern_diffs={nan_bad} {shown} {}",
            verdict(pass)
        );
        if !pass {
            ok = false;
        }
    }

    // ======================================================= f16 encode
    // Exhaustive: every one of the 2^32 f32 bit patterns through the device's
    // `flash::f32x2_to_f16x2_bits` (the hardware's `cvt.rn.f16x2.f32` with a
    // NaN select), in the low half and in the high, against the device build
    // of `f32_to_f16_bits` — the engine's one f32 -> f16 rounding — bit for
    // bit, NaN signs included. A sample of 2^20 patterns scattered over the
    // space then holds that device build against the host's, so the
    // reference itself is pinned. The two mismatch classes are counted apart
    // so a failure says which.
    {
        let mut report = DeviceBuffer::from_host(stream, &[0u32, 0, u32::MAX])?;
        let mut sample = DeviceBuffer::<u32>::zeroed(stream, HALF_ENCODE_SAMPLES)?;
        elem.enqueue_half_encode_check(stream, &mut report, &mut sample)?;
        stream.synchronize()?;
        let rep = report.to_host_vec(stream)?;
        let sample = sample.to_host_vec(stream)?;
        let [non_nan, nan, first] =
            <[u32; HALF_ENCODE_REPORT]>::try_from(&rep[..HALF_ENCODE_REPORT])
                .map_err(|_| "half_encode report length")?;
        let shown = if first == u32::MAX {
            "first_diff=none".to_string()
        } else {
            let want = gguf::quant::f32_to_f16_bits(f32::from_bits(first));
            format!("first_diff=0x{first:08x}:host=0x{want:04x}")
        };
        // The slot's pattern: the multiplier's inverse mod 2^32 (Newton).
        let mut inv = HALF_ENCODE_MUL;
        for _ in 0..5 {
            inv = inv.wrapping_mul(2u32.wrapping_sub(HALF_ENCODE_MUL.wrapping_mul(inv)));
        }
        let mut ref_bad = 0usize;
        let mut ref_first: Option<u32> = None;
        for (k, &got) in sample.iter().enumerate() {
            let x = (k as u32).wrapping_mul(inv);
            if got != u32::from(gguf::quant::f32_to_f16_bits(f32::from_bits(x))) {
                ref_bad += 1;
                ref_first.get_or_insert(x);
            }
        }
        let ref_shown = ref_first.map_or("none".to_string(), |x| format!("0x{x:08x}"));
        let pass = non_nan == 0 && nan == 0 && ref_bad == 0;
        println!(
            "shape op=half_encode patterns=4294967296 non_nan_mismatches={non_nan} \
             nan_mismatches={nan} {shown} ref_sample={HALF_ENCODE_SAMPLES} \
             ref_mismatches={ref_bad} ref_first_diff={ref_shown} {}",
            verdict(pass)
        );
        if !pass {
            ok = false;
        }
    }

    ok &= norm_geometry()?;

    // =========================================================== ln_rows
    // `y = gain·LayerNorm(x, eps) + bias` over m rows of k values, the
    // biased LayerNorm of Mistral Large 4's indexer (its `q_norm` over the
    // hidden row). No oracle row: synthetic rows at the family's two hidden
    // widths (the fixture's 1,024 and the real file's 6,144), the mean and
    // variance mirrored in f64 op for op (the lightning index key's own
    // order), each output's two products and sum rounded on their own, every
    // output finite, and a bit-identical rerun. A row holding an inf leaves
    // every value NaN and raises `F32Product`.
    {
        use bloomery_gpu::FaultSite;
        let ln_ref = |x: &[f32], gain: &[f32], bias: &[f32], eps: f32| -> Vec<f32> {
            let k = x.len();
            let mean = (x.iter().map(|&v| f64::from(v)).sum::<f64>() / k as f64) as f32;
            let var = ((0..k)
                .map(|i| {
                    let dev = x[i] - mean;
                    f64::from(dev * dev)
                })
                .sum::<f64>()
                / k as f64) as f32;
            let scale = 1.0 / (var + eps).sqrt();
            (0..k)
                .map(|i| (((x[i] - mean) * scale) * gain[i]) + bias[i])
                .collect()
        };
        for (label, k, m) in [
            ("k1024", 1024usize, 1usize),
            ("k6144", 6144, 1),
            ("k1024_m3", 1024, 3),
        ] {
            let n = k * m;
            let x = activations(n, 1, 9500 + k as u32 + m as u32);
            let (gain, bias): (Vec<f32>, Vec<f32>) = (
                (0..k).map(|i| 0.5 + ((i % 17) as f32) / 17.0).collect(),
                (0..k).map(|i| -0.4 + ((i % 13) as f32) / 13.0).collect(),
            );
            let eps = 1e-6_f32;
            let x_dev = DeviceBuffer::from_host(stream, &x)?;
            let gain_dev = DeviceBuffer::from_host(stream, &gain)?;
            let bias_dev = DeviceBuffer::from_host(stream, &bias)?;
            let mut y_dev = DeviceBuffer::zeroed(stream, n)?;
            elem.enqueue_ln_rows(
                stream,
                &x_dev,
                &gain_dev,
                &bias_dev,
                eps,
                k,
                m,
                gpu.unlabelled_sink(),
                &mut y_dev,
            )?;
            stream.synchronize()?;
            let y = y_dev.to_host_vec(stream)?;
            elem.enqueue_ln_rows(
                stream,
                &x_dev,
                &gain_dev,
                &bias_dev,
                eps,
                k,
                m,
                gpu.unlabelled_sink(),
                &mut y_dev,
            )?;
            stream.synchronize()?;
            let rerun = bits_equal(&y, &y_dev.to_host_vec(stream)?);
            let want: Vec<f32> = (0..m)
                .flat_map(|t| ln_ref(&x[t * k..(t + 1) * k], &gain, &bias, eps))
                .collect();
            let band = (0..n).fold(0.0f32, |w, i| {
                w.max((y[i] - want[i]).abs() / want[i].abs().max(1e-3))
            });
            // A row holding an inf: every value NaN, the fault F32Product.
            let mut bad = x.clone();
            bad[k / 2] = f32::INFINITY;
            let bad_dev = DeviceBuffer::from_host(stream, &bad)?;
            let mut bad_y = DeviceBuffer::zeroed(stream, k)?;
            elem.enqueue_ln_rows(
                stream,
                &bad_dev,
                &gain_dev,
                &bias_dev,
                eps,
                k,
                1,
                gpu.unlabelled_sink(),
                &mut bad_y,
            )?;
            stream.synchronize()?;
            let refused = bad_y.to_host_vec(stream)?.iter().all(|v| v.is_nan())
                && gpu
                    .take_fault()?
                    .is_some_and(|f| f.code == FaultSite::F32Product as u32);
            // `f32::max` drops a NaN, so a NaN output has no band: every
            // output value must be finite on its own.
            let finite = y.iter().all(|v| v.is_finite());
            let pass = finite && band <= PLAIN_BAND * 64.0 && rerun && refused;
            println!(
                "ln_rows {label}: band {band:.3e} (band {:.0e}) finite {finite}",
                PLAIN_BAND * 64.0
            );
            ok &= pass;
            if !pass {
                println!("ln_rows {label} FAIL (rerun {rerun}, refused {refused})");
            }
        }
    }

    if !ok {
        return Err(bloomery_gpu_gates::checks_failed());
    }
    println!(
        "PASSED: elem kernels within their bands of the host references; bit-identical reruns; \
         eager == graph replay; chains proven from the dump; the argmax's tie rule holds at \
         every stage of its parallel reduce; the norm's launch geometry keeps every row's \
         serial load depth inside NORM_MAX_TRIPS and the argmax's block stays wide"
    );
    Ok(())
}

/// The norm's launch geometry, asserted as a shape and not as a clock: a
/// token's row is walked `k / RMS_THREADS` times per thread, and that trip
/// count is the row's serial memory depth — one warp per token turns a
/// 2048-value norm into 64 loads deep per lane with a single warp resident
/// to cover them, which no band and no bit-identity here can see. The bound
/// is the architecture's widest norm (`k = 2048`) at the block width the
/// kernels are written for. The width is taken from the compiled entry's own
/// `.reqntid`, so the constant cannot drift from the block the device code
/// was built for; the grid (one block per token) is not in the device code
/// and stays uncovered. Returns the verdict of these lines and of
/// [`argmax_geometry`]'s.
#[cfg(feature = "gpu")]
fn norm_geometry() -> Result<bool, GateError> {
    use bloomery_gpu::elem::{RMS_THREADS, RMS_WARPS};
    use bloomery_gpu::fused::NORM_QUANT_THREADS;

    /// Loads deep a norm's row may be per thread.
    const NORM_MAX_TRIPS: usize = 8;
    /// Every `k` a decode step norms: the hidden width and the MLA latent.
    const NORM_K: [usize; 2] = [2048, 512];

    let shaped =
        RMS_THREADS.is_multiple_of(32) && RMS_THREADS <= 1024 && RMS_WARPS == RMS_THREADS / 32;
    // Both norms share the sum of squares on RMS_THREADS threads; norm_quant's
    // block is wider, its quantizer dealt over every warp.
    // PIN(2026-09-24): norm_quant's block is NORM_QUANT_THREADS, its sum on the first RMS_THREADS (ds41dense).
    let mut ok = ptx_shapes(&["rms_norm", "norm_quant"], |c, _| {
        let ntid = c
            .reqntid
            .ok_or_else(|| format!("gate_p4: PTX entry {} declares no .reqntid", c.name))?;
        let want = if c.name == "norm_quant" {
            NORM_QUANT_THREADS
        } else {
            RMS_THREADS
        };
        Ok((
            ntid == want && (RMS_THREADS..=1024).contains(&want),
            format!(
                "shape op={} geometry block_reqntid={ntid} want={want} RMS_THREADS={RMS_THREADS}",
                c.name
            ),
        ))
    })?;
    for k in NORM_K {
        let trips = k.div_ceil(RMS_THREADS);
        let pass = shaped && trips <= NORM_MAX_TRIPS;
        println!(
            "shape op=rms_norm geometry k={k} threads_per_token={RMS_THREADS} \
             warps={RMS_WARPS} trips_per_thread={trips} max={NORM_MAX_TRIPS} {}",
            if pass { "PASS" } else { "FAIL" }
        );
        ok &= pass;
    }
    ok &= argmax_geometry()?;
    Ok(ok)
}

/// The argmax's launch geometry, the same shape assertion as the norm's and
/// for the same defect: the head's vector is the widest reduction a decode
/// step runs, and one warp over it is a serial load chain no band and no
/// bit-identity can see. The block width is read from the compiled entry's
/// own `.reqntid`, so the host's `LaunchConfig1D` and the device code cannot
/// drift apart; `ARGMAX_MIN_WARPS` is the residency the shape has to buy,
/// and the trip count is what the stride actually costs at the head's width.
#[cfg(feature = "gpu")]
fn argmax_geometry() -> Result<bool, GateError> {
    use bloomery_gpu::elem::{ARGMAX_THREADS, ARGMAX_WARPS};

    /// Warps the argmax block must keep resident — one warp was the defect.
    const ARGMAX_MIN_WARPS: usize = 8;
    /// The head's vocabulary: the one vector a decode step argmaxes.
    const ARGMAX_N: usize = 102_400;

    // The one-block argmax entries: a draft's Markov step and Muse Spark's head run them. The
    // shared head's spreads over blocks (`argmax_spread`), whose own test holds its shape.
    ptx_shapes(&["argmax_fault", "argmax_rows_fault"], |c, _| {
        let ntid = c
            .reqntid
            .ok_or_else(|| format!("gate_p4: PTX entry {} declares no .reqntid", c.name))?;
        let trips = ARGMAX_N.div_ceil(ARGMAX_THREADS);
        let pass = ntid == ARGMAX_THREADS
            && ARGMAX_THREADS.is_multiple_of(32)
            && ARGMAX_THREADS <= 1024
            && ARGMAX_WARPS == ARGMAX_THREADS / 32
            && ARGMAX_WARPS >= ARGMAX_MIN_WARPS;
        Ok((
            pass,
            format!(
                "shape op={} geometry block_reqntid={ntid} ARGMAX_THREADS={ARGMAX_THREADS} \
                 warps={ARGMAX_WARPS} min_warps={ARGMAX_MIN_WARPS} n={ARGMAX_N} \
                 trips_per_thread={trips}",
                c.name
            ),
        ))
    })
}

/// One rms_norm case: run the kernel twice on `x`, assert against the host
/// reference and the bit-identical rerun, print the shape line. Returns
/// (pass, printed line).
#[cfg(feature = "gpu")]
#[allow(clippy::type_complexity)]
fn rms_case(
    elem: &bloomery_gpu::elem::ElemKernels,
    stream: &cuda_core::CudaStream,
    x: &[f32],
    (k, mi): (usize, usize),
    (gguf, gain_name): (&gguf::Gguf, &str),
    out_row: &RefRow,
    eps: f32,
) -> Result<(bool, String), GateError> {
    let gain = f32_tensor(gguf, gain_name, k)?;
    let gain_dev = DeviceBuffer::from_host(stream, &gain)?;
    let x_dev = DeviceBuffer::from_host(stream, x)?;
    let mut y_dev = DeviceBuffer::<f32>::zeroed(stream, x.len())?;
    elem.enqueue_rms_norm(stream, &x_dev, &gain_dev, eps, k, mi, &mut y_dev)?;
    stream.synchronize()?;
    let y = y_dev.to_host_vec(stream)?;
    elem.enqueue_rms_norm(stream, &x_dev, &gain_dev, eps, k, mi, &mut y_dev)?;
    stream.synchronize()?;
    let rerun = bits_equal(&y, &y_dev.to_host_vec(stream)?);

    let y_ref = rms_ref(x, k, &gain, eps);
    let rel = max_rel_err(&y, &y_ref)?;
    let ik = ref_tensor_of(out_row)?;
    let ik_rel = max_rel_err(&y, &ik)?;
    let pass = rel <= 1e-5 && rerun;
    Ok((
        pass,
        format!(
            "max_rel_err={rel:.3e} bit_identical_rerun={rerun} ik_rel={ik_rel:.3e} {}",
            verdict(pass)
        ),
    ))
}

/// Element sum in f64 — the operand-pair proof of the add chains.
#[cfg(feature = "gpu")]
fn f64_sum(x: &[f32]) -> f64 {
    x.iter().map(|&v| f64::from(v)).sum()
}

/// Host rms_norm reference, the CPU engine's op order (`ops::rms_norm`):
/// f32 squares summed in f64 serially, the mean narrowed to f32,
/// `scale = 1/sqrt(mean + eps)`, then `(scale · gain) · x`.
#[cfg(feature = "gpu")]
fn rms_ref(x: &[f32], k: usize, gain: &[f32], eps: f32) -> Vec<f32> {
    let mm = x.len() / k;
    let mut out = vec![0.0f32; x.len()];
    for t in 0..mm {
        let src = &x[t * k..(t + 1) * k];
        let sum: f64 = src.iter().map(|&v| f64::from(v * v)).sum();
        let mean = (sum / k as f64) as f32;
        let scale = 1.0f32 / (mean + eps).sqrt();
        for i in 0..k {
            out[t * k + i] = (scale * gain[i]) * src[i];
        }
    }
    out
}

/// Host rope reference, the CPU apply fn's op order (`attn::rope_pair`):
/// adjacent pairs (2i, 2i+1), `y0 = x0·cos − x1·sin`, `y1 = x0·sin + x1·cos`.
#[cfg(feature = "gpu")]
fn rope_ref(src: &[f32], cs: &[f32], nd: usize, n_vec: usize, m: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; src.len()];
    for c in 0..m * n_vec {
        let t = c / n_vec;
        let mut i = 0;
        while i < nd {
            let (x0, x1) = (src[c * nd + i], src[c * nd + i + 1]);
            let (cc, s) = (cs[t * nd + i], cs[t * nd + i + 1]);
            out[c * nd + i] = x0 * cc - x1 * s;
            out[c * nd + i + 1] = x0 * s + x1 * cc;
            i += 2;
        }
    }
    out
}

/// Host argmax, the greedy sampler's rule (`forward::argmax`): strict `>`,
/// so ties keep the lower index.
#[cfg(feature = "gpu")]
fn argmax_ref(x: &[f32]) -> u32 {
    let mut best = 0usize;
    for (i, &v) in x.iter().enumerate() {
        if v > x[best] {
            best = i;
        }
    }
    best as u32
}
