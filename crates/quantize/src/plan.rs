//! The plan: what becomes of every tensor, decided before anything is written. [`Plan::build`] orders the tensors
//! as llama-quantize's driver walks them, types them ([`crate::resolve`]), checks that each conversion can be made
//! (a source the host reads, the importance llama-quantize needs, `--allow-requantize`), lays out every output
//! shard's header ([`crate::meta`]) and, with `--llama-plan`, holds all of it against llama-quantize's own
//! `--dry-run` plan. [`Plan::render`] prints it, and `--plan` stops there.

use crate::cli::Args;
use crate::fit::stem_of;
use crate::imatrix::Imatrix;
use crate::resolve::{self, Model, Options, TensorRef, layer_of};
use crate::rules::{Pattern, Rules};
use crate::scan::{SOURCE_TYPES, row_bytes};
use crate::source::Source;
use crate::{Error, Result};
use gguf::iq_quant::IqKind;
use gguf::kquant::KType;
use gguf::quant::GgmlType;
use gguf::write::{Layout, TensorDecl};
use std::collections::HashMap;
use std::fmt::Write as _;
use std::ops::Range;
use std::path::PathBuf;

/// llama-quantize's `--dry-run` rows by tensor name: type, dims as it spells them, bytes.
#[derive(Debug, Default)]
pub struct LlamaPlan(HashMap<String, (String, String, u64)>);

impl LlamaPlan {
    /// Read the plan step's TSV (`what` names the file in a refusal).
    pub fn parse(text: &str, what: &str) -> Result<LlamaPlan> {
        let mut rows = HashMap::new();
        for (i, line) in text.lines().enumerate() {
            let f: Vec<&str> = line.split('\t').collect();
            let bytes = f.get(3).and_then(|b| b.parse::<u64>().ok());
            let (4, Some(bytes)) = (f.len(), bytes) else {
                return Err(Error::refused(format!(
                    "{what} line {}: not name TAB type TAB dims TAB bytes",
                    i + 1
                )));
            };
            if rows
                .insert(
                    f[0].to_string(),
                    (f[1].to_uppercase(), f[2].to_string(), bytes),
                )
                .is_some()
            {
                return Err(Error::refused(format!("{what}: {} is planned twice", f[0])));
            }
        }
        Ok(LlamaPlan(rows))
    }
}

/// `dims` as the plan spells them: `x`-joined, trailing 1s dropped.
#[must_use]
pub fn plan_dims(dims: &[u64]) -> String {
    let mut d: Vec<String> = dims.iter().map(u64::to_string).collect();
    while d.len() > 1 && d.last().is_some_and(|x| x == "1") {
        d.pop();
    }
    d.join("x")
}

/// What quantizes a target type.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Target {
    /// The card or the host rule's IQ search.
    Iq(IqKind),
    /// The host's K-quant rules.
    K(KType),
    /// A widening to f32.
    F32,
}

impl Target {
    /// The writer of `ty`, when this quantizer has one.
    #[must_use]
    pub fn of(ty: GgmlType) -> Option<Target> {
        match ty {
            GgmlType::IQ1_S => Some(Target::Iq(IqKind::Iq1S)),
            GgmlType::IQ2_XXS => Some(Target::Iq(IqKind::Iq2Xxs)),
            GgmlType::IQ3_XXS => Some(Target::Iq(IqKind::Iq3Xxs)),
            GgmlType::F32 => Some(Target::F32),
            t => KType::of(t).map(Target::K),
        }
    }
}

/// What becomes of one tensor.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Fate {
    /// Written byte for byte.
    Copy,
    /// Converted to the item's `dst` by the target.
    Convert(Target),
}

/// One tensor of the plan.
#[derive(Debug, Clone)]
pub struct Item {
    pub name: String,
    pub dims: Vec<u64>,
    pub src: GgmlType,
    pub dst: GgmlType,
    /// The input shard it is read from.
    pub shard_in: usize,
    pub bytes_in: u64,
    pub bytes_out: u64,
    pub fate: Fate,
    /// Whether the importance matrix has an entry the quantizer uses.
    pub importance: bool,
    /// How the rows divide into the slabs the importance is kept per.
    pub slabs: Slabs,
}

/// How a tensor's rows divide into slabs, each with its own importance vector of `ne0` values: the experts of a
/// stacked tensor, the groups of a block-diagonal one. Slab `s` holds rows `s * rows .. (s + 1) * rows`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Slabs {
    pub count: u64,
    pub rows: u64,
}

impl Slabs {
    /// The experts of a stacked tensor: one slab to each index of dims 2.., of `dims[1]` rows (llama-quantize's
    /// `nrows_per_expert`). A plain 2-D tensor is one slab.
    #[must_use]
    pub fn stacked(dims: &[u64]) -> Slabs {
        Slabs {
            count: dims.get(2..).map_or(1, |d| d.iter().product()),
            rows: dims.get(1).copied().unwrap_or(1),
        }
    }

    /// The `groups` of a block-diagonal 2-D tensor: group `g` is rows `g * rows .. (g + 1) * rows` and reads the
    /// `g`-th importance vector. A tensor of more dimensions, or whose rows the groups do not divide equally, is
    /// refused by name.
    pub fn grouped(name: &str, dims: &[u64], groups: u64) -> Result<Slabs> {
        let rows = dims.get(1).copied().unwrap_or(1);
        if groups == 0
            || dims
                .get(2..)
                .is_some_and(|d| d.iter().product::<u64>() != 1)
        {
            return Err(Error::refused(format!(
                "{name}: {groups} row groups of a tensor of dims {}: a block-diagonal tensor is 2-D with at least one group",
                plan_dims(dims)
            )));
        }
        if !rows.is_multiple_of(groups) {
            return Err(Error::refused(format!(
                "{name}: {rows} rows do not divide into {groups} equal groups"
            )));
        }
        Ok(Slabs {
            count: groups,
            rows: rows / groups,
        })
    }
}

/// The GGML type an IQ kind writes.
#[must_use]
pub fn target_type(k: IqKind) -> GgmlType {
    match k {
        IqKind::Iq1S => GgmlType::IQ1_S,
        IqKind::Iq2Xxs => GgmlType::IQ2_XXS,
        IqKind::Iq3Xxs => GgmlType::IQ3_XXS,
    }
}

/// The card's rate for a kind, in weights per second: the search kernel's rows in `docs/research/iq-quant-card.md`
/// (derived terms of `--plan`, never a measurement of this run; `tools/ref/quant-measure.sh` is the measurement).
/// `None` for a kind the card has no kernels of.
fn card_weights_per_s(k: IqKind) -> Option<f64> {
    match k {
        IqKind::Iq1S => Some(1.09e9),
        IqKind::Iq2Xxs => Some(8.3e8),
        IqKind::Iq3Xxs => None,
    }
}
/// The drive rates `--plan` derives its I/O terms from, bytes per second.
const READ_BPS: f64 = 1.6e9;
const WRITE_BPS: f64 = 1.5e9;
/// The host rule's rate on one thread, weights per second, per target: measured on the box (docs/quantize.md),
/// carried here as the plan's derived term.
const HOST_WEIGHTS_PER_S_PER_THREAD: f64 = 8.0e6;

/// The derived wall's terms, seconds.
#[derive(Debug, Clone, Copy)]
pub struct Wall {
    pub card: f64,
    pub host: f64,
    pub read: f64,
    pub write: f64,
    pub total: f64,
}

/// The whole plan.
#[derive(Debug)]
pub struct Plan {
    /// Every tensor in output order.
    pub items: Vec<Item>,
    /// Per output shard, the indices of its items.
    pub shards: Vec<Vec<usize>>,
    /// Per output shard, the layout of its file.
    pub layouts: Vec<Layout>,
    /// The output files, shard by shard.
    pub outs: Vec<PathBuf>,
    /// The output shards a run writes, 0-based and half-open: all of them, or `--shards`'s. `items`, `shards`,
    /// `layouts` and `outs` are the whole set's whatever it is, so a shard written under a range is the shard a full
    /// run writes; the weights, the bytes and the converted count below are those of the range's shards.
    pub range: Range<usize>,
    /// For each item, the rows of the chunks it streams in when it does ([`crate::run::prepare_from`] decides it,
    /// once the input has opened what the run reads); empty until then.
    pub stream: Vec<Option<usize>>,
    /// Weights quantized by an IQ target, `[kind as usize]`.
    pub iq_weights: [f64; IqKind::ALL.len()],
    /// Weights converted by the host's K rules and widenings.
    pub host_weights: f64,
    pub bytes_in: u64,
    pub bytes_out: u64,
    /// The output's file bytes, headers and padding included.
    pub out_file_bytes: u64,
    /// What the plan rests on that a reader of it should know (the input's [`Source::note`]).
    pub note: Option<String>,
}

/// The output names: `PREFIX-0000i-of-0000n.gguf` under `--keep-split`, else the path as given.
fn out_names(a: &Args, n_split: usize) -> Vec<PathBuf> {
    if a.keep_split {
        (0..n_split)
            .map(|i| PathBuf::from(format!("{}-{:05}-of-{n_split:05}.gguf", a.out, i + 1)))
            .collect()
    } else {
        vec![PathBuf::from(&a.out)]
    }
}

/// Whether `ty` is one of the quantized types (`ggml_is_quantized`).
fn is_quantized(ty: GgmlType) -> bool {
    !matches!(ty, GgmlType::F32 | GgmlType::F16 | GgmlType::BF16)
}

/// The source types the host reads for a K or f32 target.
fn readable(ty: GgmlType) -> bool {
    SOURCE_TYPES.contains(&ty) || ty.has_dequant()
}

impl Plan {
    /// Decide every tensor of `set`; no file is written and none but the inputs' headers is read.
    pub fn build(
        set: &dyn Source,
        rules: &Rules,
        lcpp: Option<&LlamaPlan>,
        im: Option<&Imatrix>,
        a: &Args,
    ) -> Result<Plan> {
        let model = Model::read(set)?;
        if let Some(v) = set.value(gguf::GENERAL_ALIGNMENT)
            && gguf::write::alignment_value(v).map_err(|e| Error::refused(e.to_string()))? != 32
        {
            return Err(Error::refused(
                "general.alignment is not 32: llama-quantize pads every tensor to 32 whatever the header says",
            ));
        }
        // The order ggml's driver walks: the loader's map (by layer, then name), or under --keep-split the files'.
        let tensors = set.tensors();
        let mut ts: Vec<(usize, &gguf::TensorInfo)> =
            tensors.iter().map(|(s, t)| (*s, t)).collect();
        if a.keep_split {
            ts.sort_by_key(|(s, t)| (*s, t.offset));
        } else {
            ts.sort_by(|(_, x), (_, y)| {
                (layer_of(&x.name).unwrap_or(-1), &x.name)
                    .cmp(&(layer_of(&y.name).unwrap_or(-1), &y.name))
            });
        }
        let refs: Vec<TensorRef<'_>> = ts
            .iter()
            .map(|(_, t)| TensorRef {
                name: &t.name,
                dims: &t.dims,
                ty: t.ty,
            })
            .collect();
        let opts = Options {
            ftype: a.ftype,
            output_tensor_type: a.output_tensor_type,
            token_embedding_type: a.token_embedding_type,
        };
        let dst = resolve::resolve(&refs, rules, &model, &opts)?;
        let n_split = if a.keep_split { set.shard_count() } else { 1 };
        let range = match a.shards {
            Some(r) if r.last > n_split => {
                return Err(Error::Usage(format!(
                    "--shards {r}: the plan has {n_split} output shard(s), one for each shard of the input; \
                     bloomery-quantize --help prints the usage"
                )));
            }
            Some(r) => r.indices(),
            None => 0..n_split,
        };
        // `--only`: the types are the whole file's (resolved over every tensor above), the file holds the matches.
        let only = a.only.as_deref().map(Pattern::parse).transpose()?;
        let mut items = Vec::with_capacity(ts.len());
        let mut shards = vec![Vec::new(); n_split];
        for ((shard, t), dst) in ts.iter().zip(dst) {
            let item = decide(set, t, *shard, dst, a, im)?;
            if only
                .as_ref()
                .is_some_and(|p| !p.search(&t.name.to_ascii_lowercase()))
            {
                continue;
            }
            shards[if a.keep_split { *shard } else { 0 }].push(items.len());
            items.push(item);
        }
        if let (Some(p), true) = (&a.only, items.is_empty()) {
            return Err(Error::refused(format!(
                "--only {p:?} finds no tensor of the input"
            )));
        }
        if let Some(lp) = lcpp {
            cross_check(&items, lp)?;
        }
        let outs = out_names(a, n_split);
        let kvs = crate::meta::output_kvs(set, a, im, items.len(), n_split);
        let mut p = Plan {
            items,
            shards,
            layouts: Vec::new(),
            outs,
            range,
            stream: Vec::new(),
            iq_weights: [0.0; IqKind::ALL.len()],
            host_weights: 0.0,
            bytes_in: 0,
            bytes_out: 0,
            out_file_bytes: 0,
            note: None,
        };
        for (s, kv) in kvs.iter().enumerate() {
            let decls = p.shards[s]
                .iter()
                .map(|&i| {
                    let it = &p.items[i];
                    TensorDecl {
                        name: it.name.clone(),
                        dims: ggml_dims(&it.dims),
                        type_id: it.dst.file_id(),
                        nbytes: it.bytes_out,
                    }
                })
                .collect();
            let layout = Layout::new(kv, decls).map_err(|e| Error::refused(e.to_string()))?;
            if p.range.contains(&s) {
                p.out_file_bytes += layout.file_len();
            }
            p.layouts.push(layout);
        }
        for &i in p.shards[p.range.clone()].iter().flatten() {
            let it = &p.items[i];
            let w = it.dims.iter().product::<u64>() as f64;
            match it.fate {
                Fate::Convert(Target::Iq(k)) => {
                    p.iq_weights[k as usize] += w;
                    p.bytes_in += it.bytes_in;
                    p.bytes_out += it.bytes_out;
                }
                Fate::Convert(_) => {
                    p.host_weights += w;
                    p.bytes_in += it.bytes_in;
                    p.bytes_out += it.bytes_out;
                }
                Fate::Copy => {}
            }
        }
        Ok(p)
    }

    /// The tensors of the shards this run writes, shard by shard in output order.
    pub fn written(&self) -> impl Iterator<Item = &Item> {
        self.shards[self.range.clone()]
            .iter()
            .flatten()
            .map(|&i| &self.items[i])
    }

    /// The number of tensors this run converts.
    #[must_use]
    pub fn converted(&self) -> usize {
        self.written()
            .filter(|i| matches!(i.fate, Fate::Convert(_)))
            .count()
    }

    /// The wall `--plan` derives: the card's search of the IQ stacks (host cores when `cpu`), the host rules on the
    /// rest (under the card's shadow when the card runs), the reads and the write. `None` with nothing converted.
    #[must_use]
    pub fn derived_wall(&self, cpu: bool, threads: usize) -> Option<Wall> {
        if self.converted() == 0 {
            return None;
        }
        let host_rate = HOST_WEIGHTS_PER_S_PER_THREAD * threads as f64;
        let iq: f64 = self.iq_weights.iter().sum();
        let card: f64 = if cpu {
            0.0
        } else {
            IqKind::ALL
                .iter()
                .zip(&self.iq_weights)
                .filter_map(|(&k, w)| card_weights_per_s(k).map(|r| w / r))
                .sum()
        };
        let host = (self.host_weights + if cpu { iq } else { 0.0 }) / host_rate;
        let copied: u64 = self
            .written()
            .filter(|i| i.fate == Fate::Copy)
            .map(|i| i.bytes_in)
            .sum();
        let read = (self.bytes_in + copied) as f64 / READ_BPS;
        let write = self.out_file_bytes as f64 / WRITE_BPS;
        let compute = if cpu { host } else { card.max(host) };
        Some(Wall {
            card,
            host,
            read,
            write,
            total: compute.max(read).max(write),
        })
    }

    /// What `--plan` prints; `free` is the free bytes of the output's drive, when it could be read.
    #[must_use]
    pub fn render(&self, a: &Args, free: Option<u64>, threads: usize) -> String {
        let mut s = String::new();
        let gb = |b: u64| b as f64 / 1e9;
        let part = a.shards.map_or(String::new(), |r| {
            format!(" (this run writes {})", r.label())
        });
        let _ = writeln!(
            s,
            "bloomery-quantize --plan: {} output shard(s){part}, {} tensors, file type {:?}; source type, target type, bytes in -> out, fate",
            self.shards.len(),
            self.written().count(),
            a.ftype
        );
        if let Some(note) = &self.note {
            let _ = writeln!(s, "input: {note}");
        }
        for sh in self.range.clone() {
            if self.shards.len() > 1 {
                let _ = writeln!(
                    s,
                    "shard {}/{}: {} tensors, {:.2} GB: {}",
                    sh + 1,
                    self.shards.len(),
                    self.shards[sh].len(),
                    gb(self.layouts[sh].file_len()),
                    self.outs[sh].display()
                );
            }
            for &i in &self.shards[sh] {
                let item = &self.items[i];
                let fate = match item.fate {
                    Fate::Convert(Target::Iq(_)) if a.cpu => "converted on the host",
                    Fate::Convert(Target::Iq(_)) => "converted on the card",
                    Fate::Convert(_) => "converted on the host",
                    Fate::Copy => "copied",
                };
                // a tensor over the streaming size says how it goes through: in chunks of rows, or whole
                let rows = item.slabs.rows * item.slabs.count;
                let how = match self.stream.get(i) {
                    Some(Some(chunk)) => format!(
                        ", streamed in {} chunks of {chunk} rows",
                        rows.div_ceil(*chunk as u64)
                    ),
                    Some(None)
                        if item.bytes_in > a.stream.over
                            && !matches!(item.fate, Fate::Convert(Target::Iq(_))) =>
                    {
                        ", read whole: its source reads no run of rows alone".to_string()
                    }
                    _ => String::new(),
                };
                let _ = writeln!(
                    s,
                    "  {} {:?} -> {:?} [{}] {} -> {} B: {fate}{how}",
                    item.name,
                    item.src,
                    item.dst,
                    plan_dims(&item.dims),
                    item.bytes_in,
                    item.bytes_out
                );
            }
        }
        let _ = writeln!(
            s,
            "converted: {} tensors, IQ1_S {:.3e} + IQ2_XXS {:.3e} + IQ3_XXS {:.3e} weights on {}, {:.3e} weights on the host; {:.2} GB in -> {:.2} GB out; the rest copied",
            self.converted(),
            self.iq_weights[IqKind::Iq1S as usize],
            self.iq_weights[IqKind::Iq2Xxs as usize],
            self.iq_weights[IqKind::Iq3Xxs as usize],
            if a.cpu { "the host" } else { "the card" },
            self.host_weights,
            gb(self.bytes_in),
            gb(self.bytes_out)
        );
        match self.derived_wall(a.cpu, threads) {
            Some(w) => {
                let _ = writeln!(
                    s,
                    "wall [derived: card {:.0} s, host rules {:.0} s on {threads} threads at {:.1e} weights/s/thread (under the card's), reads {:.0} s at 1.6 GB/s, write {:.0} s at 1.5 GB/s, the largest of them]: {:.0} s; the measurement is the run's own",
                    w.card, w.host, HOST_WEIGHTS_PER_S_PER_THREAD, w.read, w.write, w.total
                );
            }
            None => {
                let _ = writeln!(s, "wall: nothing is converted");
            }
        }
        let _ = writeln!(
            s,
            "room: the output needs {:.2} GB under {}{}",
            gb(self.out_file_bytes),
            a.out_dir().display(),
            match free {
                Some(f) if f >= self.out_file_bytes => format!(" ({:.2} GB free)", gb(f)),
                Some(f) => format!(" ({:.2} GB free: NOT ENOUGH, a run is refused)", gb(f)),
                None => " (free space not readable)".to_string(),
            }
        );
        s
    }
}

/// `ggml_n_dims`: the dims a tensor header lists, trailing 1s dropped.
#[must_use]
pub fn ggml_dims(dims: &[u64]) -> Vec<u64> {
    gguf::ggml_n_dims(dims).to_vec()
}

/// The plan's row of one tensor.
fn decide(
    set: &dyn Source,
    t: &gguf::TensorInfo,
    shard_in: usize,
    dst: GgmlType,
    a: &Args,
    im: Option<&Imatrix>,
) -> Result<Item> {
    let ne0 = t.dims[0] as usize;
    let rows: u64 = t.dims[1..].iter().product();
    let base = |fate: Fate, bytes_out: u64, importance: bool, slabs: Slabs| Item {
        name: t.name.clone(),
        dims: t.dims.clone(),
        src: t.ty,
        dst,
        shard_in,
        bytes_in: t.nbytes,
        bytes_out,
        fate,
        importance,
        slabs,
    };
    let is_embd_or_out = t.name == "token_embd.weight"
        || t.name == "per_layer_token_embd.weight"
        || t.name == "output.weight";
    let needs_importance = matches!(Target::of(dst), Some(Target::Iq(_))) && !is_embd_or_out;
    if needs_importance && im.is_none() && dst != t.ty && !a.plan {
        return Err(Error::refused(format!(
            "{}: {dst:?} needs an importance matrix (--imatrix): the rule here reads one (--plan alone prints without)",
            t.name
        )));
    }
    if dst == t.ty {
        return Ok(base(Fate::Copy, t.nbytes, false, Slabs::stacked(&t.dims)));
    }
    let target = Target::of(dst).ok_or_else(|| {
        Error::refused(format!(
            "{}: target type {dst:?} is not one this quantizer writes",
            t.name
        ))
    })?;
    if let Target::Iq(k) = target
        && !a.cpu
        && !k.on_card()
    {
        return Err(Error::refused(format!(
            "{}: the card has no {dst:?} kernels: run with --cpu, the host's rule",
            t.name
        )));
    }
    if is_quantized(t.ty) && !a.allow_requantize {
        return Err(Error::refused(format!(
            "{}: requantizing from type {:?} is disabled (--allow-requantize)",
            t.name, t.ty
        )));
    }
    let src_ok = match target {
        Target::Iq(_) => SOURCE_TYPES.contains(&t.ty),
        _ => readable(t.ty),
    };
    if !src_ok {
        return Err(Error::refused(format!(
            "{} is {:?}: the source types read here for {dst:?} do not include it",
            t.name, t.ty
        )));
    }
    row_bytes(t.ty, ne0).ok_or_else(|| {
        Error::refused(format!(
            "{}: {:?} rows of {ne0} values are not read",
            t.name, t.ty
        ))
    })?;
    let groups = row_groups(set, &t.name)?;
    let slabs = match groups {
        Some(g) => Slabs::grouped(&t.name, &t.dims, g)?,
        None => Slabs::stacked(&t.dims),
    };
    let importance = match im.and_then(|m| m.len_of(&t.name)) {
        None => false,
        Some(n) if n == t.dims[0] * slabs.count => true,
        // one vector for every row: llama-quantize's rule for a 2-D tensor, which a block-diagonal one is
        Some(n) if n == t.dims[0] && groups.is_some() => true,
        Some(_) if t.name == "token_embd.weight" || t.name == "per_layer_token_embd.weight" => {
            false
        }
        Some(n) => {
            let (what, shared) = match groups {
                Some(_) => ("row groups", format!("{} or ", t.dims[0])),
                None => ("experts", String::new()),
            };
            return Err(Error::refused(format!(
                "imatrix {}: {n} values, the tensor needs {shared}{} ({} x {} {what})",
                t.name,
                t.dims[0] * slabs.count,
                t.dims[0],
                slabs.count
            )));
        }
    };
    if needs_importance && !importance && !a.plan {
        return Err(Error::refused(format!(
            "Missing importance matrix for tensor {} in a very low-bit quantization",
            t.name
        )));
    }
    let row = row_bytes(dst, ne0)
        .ok_or_else(|| Error::refused(format!("{}: {dst:?} rows of {ne0} values", t.name)))?;
    Ok(base(
        Fate::Convert(target),
        rows * row as u64,
        importance,
        slabs,
    ))
}

/// The number of equal row groups of a block-diagonal tensor, from the fact its architecture names for it
/// (`gguf::arch::row_groups_fact`); `None` for a tensor that is not one.
fn row_groups(set: &dyn Source, name: &str) -> Result<Option<u64>> {
    let Some(arch) = set.architecture() else {
        return Ok(None);
    };
    let Some(fact) = gguf::arch::row_groups_fact(arch, stem_of(name)) else {
        return Ok(None);
    };
    gguf::facts::count(set.keys(), arch, fact)
        .map(Some)
        .map_err(|e| {
            Error::refused(format!(
                "{name}: its row groups, {} {}",
                e.key(),
                e.detail()
            ))
        })
}

/// The plan's size column is MiB printed to two decimals for a converted tensor and three for a copied one, so the
/// table's bytes are that print read back: the two sizes are the same when they print the same.
fn same_mib(plan_bytes: u64, bytes: u64, fate: Fate) -> bool {
    let mib = |b: u64| b as f64 / 1_048_576.0;
    match fate {
        Fate::Convert(_) => format!("{:.2}", mib(plan_bytes)) == format!("{:.2}", mib(bytes)),
        Fate::Copy => format!("{:.3}", mib(plan_bytes)) == format!("{:.3}", mib(bytes)),
    }
}

/// Every tensor's type, dims and sizes against llama-quantize's own plan, in either direction.
fn cross_check(items: &[Item], lp: &LlamaPlan) -> Result<()> {
    if lp.0.len() != items.len() {
        let missing: Vec<&String> =
            lp.0.keys()
                .filter(|k| !items.iter().any(|i| &i.name == *k))
                .take(3)
                .collect();
        return Err(Error::refused(format!(
            "the llama.cpp plan names {} tensors, the set holds {}; plan rows the set does not hold: {missing:?}",
            lp.0.len(),
            items.len()
        )));
    }
    for it in items {
        let Some((lty, ldims, lbytes)) = lp.0.get(&it.name) else {
            return Err(Error::refused(format!(
                "the llama.cpp plan has no row for {}",
                it.name
            )));
        };
        let ours = format!("{:?}", it.dst).to_uppercase();
        if *lty != ours
            || *ldims != plan_dims(&it.dims)
            || !same_mib(*lbytes, it.bytes_out, it.fate)
        {
            return Err(Error::refused(format!(
                "{}: llama-quantize's plan says {lty} [{ldims}] {lbytes} B, this plan {ours} [{}] {} B: the two must agree",
                it.name,
                plan_dims(&it.dims),
                it.bytes_out
            )));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dims_are_spelled_as_the_plan_spells_them() {
        assert_eq!(plan_dims(&[512, 4, 3]), "512x4x3");
        assert_eq!(plan_dims(&[256, 3, 1]), "256x3");
        assert_eq!(plan_dims(&[8, 1]), "8");
        assert_eq!(ggml_dims(&[256, 3, 1]), vec![256, 3]);
        assert_eq!(ggml_dims(&[8, 1, 1]), vec![8]);
        assert_eq!(ggml_dims(&[4, 1, 256]), vec![4, 1, 256]);
    }

    #[test]
    fn the_llama_plan_reads_four_columns_and_refuses_the_rest() {
        let p = LlamaPlan::parse("a\tiq1_s\t4x2\t10\nb\tF32\t8\t32\n", "plan.tsv").unwrap();
        assert_eq!(p.0["a"], ("IQ1_S".to_string(), "4x2".to_string(), 10));
        for bad in ["a\tx\t1\n", "a\tx\t1\tmany\n"] {
            assert!(
                LlamaPlan::parse(bad, "plan.tsv")
                    .unwrap_err()
                    .to_string()
                    .contains("plan.tsv line 1")
            );
        }
        assert!(
            LlamaPlan::parse("a\tx\t1\t2\na\ty\t1\t2\n", "p")
                .unwrap_err()
                .to_string()
                .contains("planned twice")
        );
    }

    #[test]
    fn a_plan_row_that_differs_is_refused_in_either_direction() {
        let item = |name: &str, dst| Item {
            name: name.into(),
            dims: vec![256, 2],
            src: GgmlType::F32,
            dst,
            shard_in: 0,
            bytes_in: 2048,
            bytes_out: 288,
            fate: Fate::Copy,
            importance: false,
            slabs: Slabs::stacked(&[256, 2]),
        };
        let items = [item("a", GgmlType::Q4_K)];
        let ok = LlamaPlan::parse("a\tQ4_K\t256x2\t288\n", "p").unwrap();
        assert!(cross_check(&items, &ok).is_ok());
        for bad in [
            "a\tQ5_K\t256x2\t288\n",
            "a\tQ4_K\t256x2\t2880000\n",
            "a\tQ4_K\t256x3\t288\n",
            "a\tQ4_K\t256x2\t288\nb\tQ4_K\t1\t1\n",
            "b\tQ4_K\t256x2\t288\n",
        ] {
            let lp = LlamaPlan::parse(bad, "p").unwrap();
            assert!(cross_check(&items, &lp).is_err(), "{bad}");
        }
    }
}
