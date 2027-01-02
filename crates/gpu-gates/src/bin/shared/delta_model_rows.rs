//! A real model's own rows of its delta layers, for `gate_linear --case
//! model_scan`: the q·k·v channels, β and decays that Qwen3.6-35B-A3B
//! computes for a prompt of prose, as the delta step reads them.
//!
//! The model runs one layer at a time over the whole prompt
//! (`GpuModel::<Body35>::layer_rows`, the e2e gate's instrument: eight rows a
//! call, each layer's store carried from call to call), each layer on the
//! outputs of the one before it and the first on the prompt's embedding rows.
//! Nothing here runs on an engine path, and no reference set is read.

use bloomery_gpu::Gpu;
use bloomery_gpu::arch::qwen3moe::{LayerKind35, Mixer35Run, Open35, Qwen35moeModel};
use bloomery_gpu::kv_format::KvQ8;
use bloomery_gpu::model::{MAX_PASS_ROWS, StepMode};
use bloomery_gpu_gates::tier::Tier;
use bloomery_gpu_gates::{GateError, prose_ids, ref_model_path};
use bloomery_levers::PassWeights;
use gguf::Split;
use gguf::quant::dequant_row;
use std::time::Instant;

const WHAT: &str = "delta_model_rows";

/// The directory of `$BLOOMERY_DATA` whose `corpus-prose.ids` is the prompt:
/// the files of this architecture share its vocabulary.
const PROSE: &str = "qwen4exp";

/// One delta layer's inputs over the prompt, as the conv leaves them: `m · C`
/// channels (q normed and scaled, k normed, v), and β and the decay a value
/// head, `m · n_v` each.
pub struct DeltaRows {
    pub layer: usize,
    pub qkv: Vec<f32>,
    pub beta: Vec<f32>,
    pub decay: Vec<f32>,
}

/// The rows of `token_embd.weight` that `ids` name, dequantized.
fn embedding(file: &Split, ids: &[u32]) -> Result<Vec<f32>, GateError> {
    const NAME: &str = "token_embd.weight";
    let (shard, t) = file.find(NAME).ok_or_else(|| format!("no {NAME}"))?;
    let bytes = file.shard(shard).ok_or("the embedding's shard")?.data(t)?;
    let [width, rows] = t.dims[..] else {
        return Err(format!("{NAME} is {:?}, not a matrix", t.dims).into());
    };
    let (width, rows) = (usize::try_from(width)?, usize::try_from(rows)?);
    if rows == 0 || !bytes.len().is_multiple_of(rows) {
        return Err(format!("{NAME} is {:?}, {} bytes", t.dims, bytes.len()).into());
    }
    let row_bytes = bytes.len() / rows;
    let mut out = vec![0.0f32; ids.len() * width];
    for (&id, row) in ids.iter().zip(out.chunks_mut(width)) {
        let at = id as usize * row_bytes;
        let src = bytes
            .get(at..at + row_bytes)
            .ok_or_else(|| format!("token {id} past {NAME}'s {rows} rows"))?;
        dequant_row(t.ty, src, row)?;
    }
    Ok(out)
}

/// The first, the middle and the last delta layer's rows for the first `m`
/// ids of the prose, and how many delta layers the file has. The model is
/// dropped before this returns. Refused by name: the fixture tier (its
/// weights are random, so its rows are no model's), a file of another
/// architecture, and a fault the run leaves.
pub fn delta_rows(m: usize) -> Result<(Vec<DeltaRows>, usize), GateError> {
    if Tier::from_env()? == Tier::Fixture {
        return Err(
            "model_scan: the fixture tier's weights are random; run it on a real file".into(),
        );
    }
    let path = ref_model_path()?;
    let file = Split::open(&path).map_err(|e| format!("open {}: {e}", path.display()))?;
    if file.architecture() != Some("qwen35moe") {
        return Err(format!(
            "{} is {:?}, not qwen35moe",
            path.display(),
            file.architecture()
        )
        .into());
    }
    let mut x = embedding(&file, &prose_ids(PROSE, m)?)?;
    let t = Instant::now();
    let mut model = Qwen35moeModel::open(
        Gpu::new()?,
        file,
        Open35 {
            ctx: m,
            mma: true,
            ubatch: MAX_PASS_ROWS,
            kv: KvQ8::F16,
            media: false,
            weights: PassWeights::File,
        },
    )?;
    model.set_mode(StepMode::Eager);
    model.reset()?;
    println!(
        "model scan: {} open in {:.1} s",
        path.display(),
        t.elapsed().as_secs_f64()
    );
    let t = Instant::now();
    let body = model.body(WHAT)?;
    let (kinds, hidden) = (body.kinds(), body.hidden());
    let delta: Vec<usize> = (0..kinds.len())
        .filter(|&l| kinds[l] == LayerKind35::Delta)
        .collect();
    let (Some(&first), Some(&last)) = (delta.first(), delta.last()) else {
        return Err(format!("{} has no delta layer", path.display()).into());
    };
    let wanted = [first, delta[delta.len() / 2], last];
    let mut out = Vec::new();
    for l in 0..=last {
        let mut next = Vec::with_capacity(x.len());
        let mut kept = wanted.contains(&l).then(|| DeltaRows {
            layer: l,
            qkv: Vec::new(),
            beta: Vec::new(),
            decay: Vec::new(),
        });
        for (i, rows) in x.chunks(MAX_PASS_ROWS * hidden).enumerate() {
            let run = model.layer_rows(l, rows, u32::try_from(i * MAX_PASS_ROWS)?)?;
            next.extend_from_slice(&run.ffn.l_out);
            if let Some(k) = &mut kept {
                let Mixer35Run::Delta(d) = run.mixer else {
                    return Err(format!("layer {l}: a delta layer that ran another mixer").into());
                };
                k.qkv.extend_from_slice(&d.conv);
                k.beta.extend_from_slice(&d.beta);
                k.decay.extend_from_slice(&d.decay);
            }
        }
        out.extend(kept);
        x = next;
    }
    if let Some(f) = model.gpu().take_fault()? {
        return Err(format!("model scan: the layers raised {f}").into());
    }
    println!(
        "model scan: {m} rows of prose through layers 0..={last} in {:.1} s",
        t.elapsed().as_secs_f64()
    );
    Ok((out, delta.len()))
}
