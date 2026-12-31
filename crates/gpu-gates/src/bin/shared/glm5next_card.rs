//! The GLM-5.3-Flash card experts' checks, on the e2e gate's load at its
//! `CTX` (`gate_glm5next_e2e`, the gate placement `workstation::plan_gate`,
//! under the levers parsed at `main` — the card budget), right after the
//! open and before any other clause. The card experts are checked against
//! sources made here, never against the plan's own segments:
//!
//! - (i) slot map: every routed layer's row of the host tier's slot map
//!   holds the layer's card experts — `[0, n_l)`, `n_l` the plan's — in slots `0..n_l` in ascending
//!   id order, and the host mark on the rest; card experts sit only on
//!   layers whose three stacks the card leg runs (`accepts::leg_runs`), and those layers' counts
//!   differ by at most one (the expert rule deals one at a time in turn);
//!   without a card budget (`BLOOMERY_CARD_BUDGET`) each of them holds at
//!   least one, so a plan that quietly keeps every expert on the host fails.
//! - (ii) slots: on every layer with card experts, at slots 0, n/2 and
//!   n − 1, each resident stack's `_sel` at the slot is bit for bit the same
//!   entry, or the plain gemv, over that expert's rows uploaded alone from
//!   the file: each stack by the one-stack `_sel` entry the common card
//!   leg's table names for its type (`kernels::down`: Q4_K's `q4k_gemv_sel`
//!   against the plain `q4k_gemv`, every other type against itself on a
//!   one-expert stack at id 0), and the gate·up entry the step runs
//!   (`kernels::gate_up`, the layer's routed limit) against itself on the
//!   expert's own pair. A list whose gather put another expert in a slot
//!   fails here.
//! - (iii) card copy: read back from the card, the slot map's copy the
//!   handoff reads holds each routed layer's host row at the map's
//!   `row_offset(l)` — the offset the layer's handoff adds an id to — entry
//!   for entry, so a copy laid out or indexed by another rule than the host's
//!   fails here.

use app::Session;
use bloomery_gpu::hybrid::HOST;
use bloomery_gpu::iq_sel::IqGateUp;
use bloomery_gpu::kquant::{Act, GateUpAct, SelDown};
use bloomery_gpu::mxfp4_sel::Mxfp4SelKernels;
use bloomery_gpu::q3k_sel::Q3kSelKernels;
use bloomery_gpu::q6k_sel::Q6kSelKernels;
use bloomery_gpu::quant_sel::QuantSelKernels;
use bloomery_gpu::weights::{DevWeight, Weights};
use bloomery_gpu::{DeviceTensor, Gpu, Q8Act};
use bloomery_gpu_gates::tier;
use bloomery_gpu_gates::{GateError, bits_equal, bytes_to_words, ref_model_path, verdict};
use bloomery_gpu_glm5next::Body;
use cuda_core::DeviceBuffer;
use gguf::{GgmlType, Split};
use model::arch::glm5next::hparams::Hparams;
use model::arch::glm5next::place::PlanInputs;
use model::arch::names::routed_stacks;
use model::placement::accepts::{self, Program};
use model::placement::kernels::{self, DownEntry, GateUpEntry};

/// The modules of the card leg's one-slot entries, by the common rule's
/// entry for a type ([`kernels::gate_up`], [`kernels::down`]).
struct SelKernels {
    quant: QuantSelKernels,
    mx: Mxfp4SelKernels,
    q3k: Q3kSelKernels,
    q6k: Q6kSelKernels,
}

/// The checks (i)–(iii) on `s`'s model, whose plan put `n_l[l]` card experts
/// on layer `l`, of `experts` a layer; `budgeted` when the plan ran under a
/// card budget. `false` when one is red. On a fixture variant the card reads no routed layer of
/// the clause is left by name ([`tier::card_clause`]) and nothing runs.
pub fn clauses(
    s: &mut Session<Body>,
    n_l: &[u64],
    experts: u64,
    budgeted: bool,
) -> Result<bool, GateError> {
    let path = ref_model_path()?;
    let split = Split::open(&path).map_err(|e| format!("open {}: {e}", path.display()))?;
    let hp = PlanInputs::read(&split)?.hp;
    if !tier::card_clause(
        "(card) the card experts' slot map, slots and copy",
        !readable_layers(&split, &hp).is_empty(),
    )? {
        return Ok(true);
    }
    let lists = card_lists(n_l)?;
    let experts = usize::try_from(experts)?;
    let (gpu, w, body) = s.model_mut().body_parts("glm5next card checks")?;
    let mut ok = check_map(body, &split, &lists, &hp, budgeted)?;
    ok &= check_copy(gpu, body, &lists)?;
    ok &= check_slots(gpu, w, &split, &lists, &hp, experts)?;
    if ok {
        println!(
            "card checks passed: the slot map holds the prefix's card experts, only on layers \
             whose stacks the card reads; the card copy is the host map at its row offsets; each \
             stack's `_sel` and the gate·up at slots 0, n/2 and n-1 are the listed expert's own \
             bit for bit"
        );
    }
    Ok(ok)
}

/// Each layer's card experts from their source: `[0, n_l[l])`, ascending.
fn card_lists(n_l: &[u64]) -> Result<Vec<Vec<u32>>, GateError> {
    n_l.iter()
        .map(|&n| Ok((0..u32::try_from(n)?).collect()))
        .collect()
}

/// The trunk's routed layers whose three stacks the card leg runs (`accepts::leg_runs`, the
/// arms the plan's rule reads), from the file's types.
fn readable_layers(split: &Split, hp: &Hparams) -> Vec<usize> {
    (hp.dense_lead..hp.n_trunk)
        .filter(|&l| {
            match routed_stacks(l).map(|name| split.find(&name).map(|(_, info)| info.ty)) {
                [Some(gate), Some(up), Some(down)] => {
                    accepts::leg_runs(Program::Glm5nextBody, [gate, up, down]) == Some(true)
                }
                _ => false,
            }
        })
        .collect()
}

/// Check (i): the host tier's slot map against `lists`, and the layers
/// the card holds experts on against the stacks' types.
fn check_map(
    body: &Body,
    split: &Split,
    lists: &[Vec<u32>],
    hp: &Hparams,
    budgeted: bool,
) -> Result<bool, GateError> {
    let map = body.hybrid().slots();
    let n = map.n_expert();
    let mut bad = Vec::new();
    for l in map.layers() {
        let row = map
            .row(l)
            .ok_or_else(|| format!("no slot-map row for layer {l}"))?;
        let list = &lists[l];
        let want = |e: usize| {
            u32::try_from(e)
                .ok()
                .and_then(|e| list.binary_search(&e).ok())
                .and_then(|s| u32::try_from(s).ok())
                .unwrap_or(HOST)
        };
        if let Some(e) = (0..n).find(|&e| row[e] != want(e)) {
            bad.push(format!(
                "layer {l}: expert {e} at {}, the layer's {} card experts put it at {}",
                row[e],
                list.len(),
                want(e)
            ));
        }
    }
    let readable = readable_layers(split, hp);
    for (l, list) in lists
        .iter()
        .enumerate()
        .take(hp.n_trunk)
        .skip(hp.dense_lead)
    {
        if !readable.contains(&l) && !list.is_empty() {
            bad.push(format!(
                "layer {l}: card experts on stacks the card does not read"
            ));
        }
    }
    let counts: Vec<usize> = readable.iter().map(|&l| lists[l].len()).collect();
    let (lo, hi) = (
        counts.iter().min().copied().unwrap_or(0),
        counts.iter().max().copied().unwrap_or(0),
    );
    if !budgeted && lo == 0 {
        bad.push(format!(
            "no card budget, and a layer the card reads holds no expert ({lo}..{hi} over \
             {readable:?}): the A6000 and 3090 plans keep some on each"
        ));
    }
    if hi > lo + 1 {
        bad.push(format!(
            "the layers the card reads hold {lo} to {hi} experts: the expert rule deals one \
             at a time in turn, so they differ by at most one"
        ));
    }
    let on_card: usize = lists.iter().map(Vec::len).sum();
    println!(
        "check i slot map: {} layers x {n} experts, {on_card} on the card from the prefix, \
         {lo}..{hi} a layer on the {} layers whose stacks the card reads {readable:?}: {}",
        map.layers().len(),
        readable.len(),
        verdict(bad.is_empty())
    );
    for b in &bad {
        println!("FAIL: check i: {b}");
    }
    Ok(bad.is_empty())
}

/// Check (iii) (module doc): the card copy against the host map, row by
/// row at `row_offset`.
fn check_copy(gpu: &Gpu, body: &Body, lists: &[Vec<u32>]) -> Result<bool, GateError> {
    let map = body.hybrid().slots();
    let copy = body.slot_copy().buf().to_host_vec(gpu.stream())?;
    let n = map.n_expert();
    let mut bad = Vec::new();
    if copy.len() != map.stage_view().len() {
        bad.push(format!(
            "the card copy holds {} entries, the host map {}",
            copy.len(),
            map.stage_view().len()
        ));
    }
    for l in map.layers() {
        let at = map
            .row_offset(l)
            .ok_or_else(|| format!("no row offset for layer {l}"))?;
        let row = map
            .row(l)
            .ok_or_else(|| format!("no slot-map row for layer {l}"))?;
        if copy.get(at..at + n) != Some(row) {
            bad.push(format!(
                "layer {l}: the card copy at {at} is not the host row"
            ));
        }
    }
    let card: Vec<&Vec<u32>> = lists.iter().filter(|l| !l.is_empty()).collect();
    let distinct = card.windows(2).any(|w| w[0] != w[1]);
    println!(
        "check iii card copy: {} rows of {n} at their row offsets equal to the host map, \
         {} card layers, rows {}: {}",
        map.layers().len(),
        card.len(),
        if distinct {
            "differ between layers"
        } else {
            "all one"
        },
        verdict(bad.is_empty())
    );
    for b in &bad {
        println!("FAIL: check iii: {b}");
    }
    Ok(bad.is_empty())
}

/// `k` values of a fixed pattern in about [-1, 1], quantized to q8_1 on
/// the card.
fn activation(gpu: &Gpu, k: usize) -> Result<Q8Act, GateError> {
    let x: Vec<f32> = (0..k)
        .map(|i| ((i * 7919 + 13) % 2001) as f32 / 1000.0 - 1.0)
        .collect();
    let x_dev = DeviceBuffer::from_host(gpu.stream(), &x)?;
    let mut act = Q8Act::with_k(gpu.stream(), 1, k)?;
    gpu.enqueue_quantize_q8_1(&x_dev, &mut act)?;
    Ok(act)
}

/// Expert `id`'s rows of stack `name` from the file, uploaded alone:
/// the stack's type, the upload, its rows and their values.
fn own_rows(
    gpu: &Gpu,
    split: &Split,
    name: &str,
    experts: usize,
    id: usize,
) -> Result<(GgmlType, DeviceTensor<u32>, usize, usize), GateError> {
    let (shard, info) = split
        .find(name)
        .ok_or_else(|| format!("{name} is not in the split"))?;
    let data = split.shard(shard).ok_or("shard out of range")?.data(info)?;
    let rows = usize::try_from(info.dims[1..].iter().product::<u64>())?;
    let rpe = rows / experts;
    let rb = usize::try_from(info.nbytes)? / rows;
    let bytes = data
        .get(id * rpe * rb..(id + 1) * rpe * rb)
        .ok_or_else(|| format!("{name}: expert {id} runs past the file bytes"))?;
    let words = bytes_to_words(bytes);
    let own = DeviceTensor::upload(gpu.stream(), &words, rpe, words.len() / rpe)?;
    Ok((info.ty, own, rpe, usize::try_from(info.dims[0])?))
}

/// The resident stack `name` as K-quant words.
fn resident<'w>(w: &'w Weights, name: &str) -> Result<&'w DeviceTensor<u32>, GateError> {
    match w.get(name) {
        Some(DevWeight::KQuant { w, .. }) => Ok(w),
        _ => Err(format!("{name}: not resident as a K-quant stack").into()),
    }
}

/// One stack's gemv at `slot` of the resident `stack` and at the
/// expert's own upload, by the one-stack entry [`kernels::down`] names for
/// `ty`: the Q4_K `_sel` against the plain Q4_K gemv, every other entry
/// against itself at id 0 of the one-expert upload.
#[allow(
    clippy::too_many_arguments,
    reason = "the gate's card, kernels, both stacks and the launch's shape (rust-quality R8)"
)]
fn gemv_pair(
    gpu: &Gpu,
    k: &SelKernels,
    ty: GgmlType,
    stack: &DeviceTensor<u32>,
    own: &DeviceTensor<u32>,
    act: &Q8Act,
    slot: u32,
    rpe: usize,
) -> Result<(Vec<f32>, Vec<f32>), GateError> {
    let stream = gpu.stream();
    let sel = DeviceBuffer::from_host(stream, &[slot])?;
    let zero = DeviceBuffer::from_host(stream, &[0u32])?;
    let mut y_sel = DeviceBuffer::<f32>::zeroed(stream, rpe)?;
    let mut y_own = DeviceBuffer::<f32>::zeroed(stream, rpe)?;
    let entry = kernels::down(ty).map(|(e, _)| e);
    if entry == Some(DownEntry::Q4k) {
        gpu.q4k_sel()
            .enqueue_gemv_q4k_sel(stream, stack, act, &sel, 1, rpe, &mut y_sel)?;
        gpu.enqueue_gemv_q4k(own, act, &mut y_own)?;
    } else {
        let sink = gpu.unlabelled_sink();
        for (w, sel, y) in [(stack, &sel, &mut y_sel), (own, &zero, &mut y_own)] {
            let a = SelDown {
                w,
                act,
                sel,
                n_slots: 1,
                rows_per_expert: rpe,
            };
            match entry {
                Some(DownEntry::Q3k) => k.q3k.enqueue_down(stream, &a, sink, y)?,
                Some(DownEntry::Q5k) => k.quant.enqueue_gemv_q5k_sel(stream, &a, sink, y)?,
                // Q6_K's `_sel` takes the activation itself, the Q4_K
                // launch's shape, not a `SelDown`.
                Some(DownEntry::Q6k) => {
                    k.q6k.enqueue_gemv_q6k_sel(stream, w, act, sel, 1, rpe, y)?
                }
                Some(DownEntry::Mxfp4) => k.mx.enqueue_down(stream, &a, sink, y)?,
                Some(
                    DownEntry::Iq2xs
                    | DownEntry::Iq2s
                    | DownEntry::Iq1s
                    | DownEntry::Iq1m
                    | DownEntry::Q1_0
                    | DownEntry::Iq3xxs
                    | DownEntry::Iq3s
                    | DownEntry::Iq4xs
                    | DownEntry::Q2k,
                ) => k.quant.enqueue_gemv_sel(stream, ty, &a, sink, y)?,
                _ => return Err(format!("{ty} has no `_sel` gemv here").into()),
            }
        }
    }
    Ok((y_sel.to_host_vec(stream)?, y_own.to_host_vec(stream)?))
}

/// The step's gate·up entry of type `ty` at `slot` of the resident pair
/// and at id 0 of the expert's own pair, one slot on one column.
#[allow(
    clippy::too_many_arguments,
    reason = "the gate's card, kernels, both pairs and the launch's shape (rust-quality R8)"
)]
fn gate_up_pair(
    gpu: &Gpu,
    k: &SelKernels,
    ty: GgmlType,
    pair: [&DeviceTensor<u32>; 2],
    own: [&DeviceTensor<u32>; 2],
    act: &Q8Act,
    slot: u32,
    rpe: usize,
    limit: f32,
) -> Result<(Vec<f32>, Vec<f32>), GateError> {
    let stream = gpu.stream();
    let sel = DeviceBuffer::from_host(stream, &[slot])?;
    let zero = DeviceBuffer::from_host(stream, &[0u32])?;
    let mut h_sel = DeviceBuffer::<f32>::zeroed(stream, rpe)?;
    let mut h_own = DeviceBuffer::<f32>::zeroed(stream, rpe)?;
    let sink = gpu.unlabelled_sink();
    for ([wg, wu], sel, h) in [(pair, &sel, &mut h_sel), (own, &zero, &mut h_own)] {
        let a = GateUpAct {
            wg,
            wu,
            act,
            sel,
            n_slots: 1,
            rows_per_expert: rpe,
            slots_per_col: 1,
            rule: Act::SwigluClamp { limit },
        };
        match kernels::gate_up(ty) {
            Some(GateUpEntry::Q3k) => k.q3k.enqueue_gate_up(stream, &a, sink, h)?,
            Some(GateUpEntry::Q4k) => k.quant.enqueue_gate_up_q4k(stream, &a, sink, h)?,
            Some(GateUpEntry::Q5k) => k.quant.enqueue_gate_up_q5k(stream, &a, sink, h)?,
            Some(GateUpEntry::Mxfp4) => k.mx.enqueue_gate_up(stream, &a, sink, h)?,
            Some(
                GateUpEntry::Iq2xs
                | GateUpEntry::Iq2s
                | GateUpEntry::Iq1s
                | GateUpEntry::Iq1m
                | GateUpEntry::Q1_0
                | GateUpEntry::Q2k
                | GateUpEntry::Q2_0
                | GateUpEntry::Iq3xxs
                | GateUpEntry::Iq3s
                | GateUpEntry::Iq4xs,
            ) => {
                let iq = IqGateUp {
                    ty,
                    wg: a.wg,
                    wu: a.wu,
                    act: a.act,
                    sel: a.sel,
                    n_slots: a.n_slots,
                    rows_per_expert: a.rows_per_expert,
                    slots_per_col: a.slots_per_col,
                    rule: a.rule,
                };
                k.quant.enqueue_gate_up(stream, &iq, sink, h)?;
            }
            _ => return Err(format!("{ty} has no gate·up entry here").into()),
        }
    }
    Ok((h_sel.to_host_vec(stream)?, h_own.to_host_vec(stream)?))
}

/// Check (ii) (module doc) over the layers with card experts in
/// `lists`.
fn check_slots(
    gpu: &Gpu,
    w: &Weights,
    split: &Split,
    lists: &[Vec<u32>],
    hp: &Hparams,
    experts: usize,
) -> Result<bool, GateError> {
    let (ctx, word) = (gpu.context(), gpu.fault_word());
    let sk = SelKernels {
        quant: QuantSelKernels::load(ctx, word)?,
        mx: Mxfp4SelKernels::load(ctx, word)?,
        q3k: Q3kSelKernels::load(ctx)?,
        q6k: Q6kSelKernels::load(ctx, word)?,
    };
    let (mut pairs, mut layers, mut bad) = (0usize, 0usize, Vec::new());
    for (l, list) in lists.iter().enumerate() {
        if list.is_empty() {
            continue;
        }
        if !(hp.dense_lead..hp.n_trunk).contains(&l) {
            bad.push(format!("layer {l}: card experts off the routed layers"));
            continue;
        }
        let limit = hp.limit_exp[l];
        layers += 1;
        let names = routed_stacks(l);
        let stacks = [
            resident(w, &names[0])?,
            resident(w, &names[1])?,
            resident(w, &names[2])?,
        ];
        let mut slots = vec![0, list.len() / 2, list.len() - 1];
        slots.dedup();
        for s in slots {
            let id = usize::try_from(list[s])?;
            let slot = u32::try_from(s)?;
            let mut own = Vec::with_capacity(3);
            for (name, &stack) in names.iter().zip(&stacks) {
                let (ty, rows, rpe, k) = own_rows(gpu, split, name, experts, id)?;
                let act = activation(gpu, k)?;
                let (a, b) = gemv_pair(gpu, &sk, ty, stack, &rows, &act, slot, rpe)?;
                pairs += 1;
                if !bits_equal(&a, &b) {
                    bad.push(format!(
                        "layer {l} {name} slot {s}: `_sel` differs from expert {id}'s own \
                         first at row {:?}",
                        a.iter()
                            .zip(&b)
                            .position(|(x, y)| x.to_bits() != y.to_bits())
                    ));
                }
                own.push((ty, rows, rpe, act));
            }
            let (ty, _, rpe, act) = &own[0];
            let (a, b) = gate_up_pair(
                gpu,
                &sk,
                *ty,
                [stacks[0], stacks[1]],
                [&own[0].1, &own[1].1],
                act,
                slot,
                *rpe,
                limit,
            )?;
            pairs += 1;
            if !bits_equal(&a, &b) {
                bad.push(format!(
                    "layer {l} gate·up slot {s}: the entry differs from expert {id}'s own pair \
                     first at row {:?}",
                    a.iter()
                        .zip(&b)
                        .position(|(x, y)| x.to_bits() != y.to_bits())
                ));
            }
        }
    }
    let fault = gpu.take_fault()?;
    let pass = bad.is_empty() && pairs > 0 && fault.is_none();
    println!(
        "check ii: {pairs} launches paired on {layers} layers, slots 0, n/2 and n-1: each \
         stack's `_sel` and the gate·up at the slot are its listed expert's own bit for bit, \
         fault word {}: {}",
        fault.map_or_else(|| "clear".to_string(), |f| f.to_string()),
        verdict(pass)
    );
    for b in bad.iter().take(12) {
        println!("FAIL: check ii: {b}");
    }
    if bad.len() > 12 {
        println!("FAIL: check ii: … and {} more", bad.len() - 12);
    }
    Ok(pass)
}
