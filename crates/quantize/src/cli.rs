//! The arguments and the usage text of `bloomery-quantize`.

use crate::resolve::{Ftype, parse_type};
use crate::{Error, Result};
use gguf::quant::GgmlType;
use std::path::PathBuf;

/// What `--help` prints.
pub const USAGE: &str = "\
bloomery-quantize: llama-quantize's job, byte for byte, in one pass: the routed-expert stacks on the card (or the
host's cores), every other tensor on the host's cores, the metadata and the shard layout as llama-quantize writes
them (docs/quantize.md).

usage:
  bloomery-quantize [options] <in first shard> <out> <ftype> [nthreads]
  bloomery-quantize [options] --hf DIR <out> <ftype> [nthreads]
  bloomery-quantize r8 convert|verify|path <first shard>   the r8 sidecar of a V4.1 file (docs/quantize.md)
  bloomery-quantize --help | --version

  <in first shard>       the first file of the input set
  --hf DIR               the input is the Hugging Face checkpoint folder DIR, read as `prepare` reads it and
                         quantized without writing that GGUF set first: exactly one of <in first shard> and --hf
  --hf-arch WORD         with --hf: the architecture word of the header (`prepare --arch`)
  --hf-drop GLOB         with --hf: leave out the tensors a GGUF-name glob matches (`prepare --drop`; repeatable)
  --hf-shard-gib N       with --hf: the input's shard size, GiB (`prepare --shard-gib`, 48 by default): the shards
                         --keep-split writes one each of
  <out>                  the output file; with --keep-split its prefix (a trailing .gguf is dropped) and the shards
                         are PREFIX-0000i-of-0000n.gguf; an existing file is refused, never overwritten
  <ftype>                Q3_K_M, Q4_K_M, Q5_K_M, Q6_K, Q8_0, IQ2_XXS or IQ1_S
  [nthreads]             accepted for llama-quantize's command line and ignored: the host rules run on the resident
                         pool, one thread a core
  --imatrix FILE         the GGUF importance matrix llama-imatrix wrote (IQ1_S, IQ2_XXS and IQ3_XXS need it)
  --tensor-type-file FILE
                         llama-quantize's type rules (regex=type tokens)
  --output-tensor-type T the type of output.weight
  --token-embedding-type T
                         the type of token_embd.weight
  --allow-requantize     quantize a tensor whose source is already a quantized type (MXFP4 included)
  --keep-split           write one output shard per input shard, as llama-quantize does
  --only PATTERN         write only the tensors whose lowercased name PATTERN finds (the rules' regex subset), each
                         typed as the whole file's plan types it: a patch for a lab overlay (generate_ergo --overlay),
                         not a model; one output file, so no --keep-split, --resume, --llama-plan or --fit
  --resume               with --keep-split: a whole output shard an earlier run of this same plan wrote is kept
                         (not read, not quantized again), a stale .partial is removed and written again, and a whole
                         file that is not this plan's shard (its length or its header differs) refuses the run by name;
                         a failure then leaves every whole shard in place
  --shards A-B           with --keep-split: write only output shards A to B (1-based, inclusive; N alone is one shard).
                         The plan is the whole set's, so each shard is byte for byte the one a full run writes; the
                         other shards are neither read, written nor checked (--resume and the room check count only
                         these), and with --hf only the input files these shards' tensors live in are opened. Two
                         machines write the two halves, each from its own copy of the input; the shards are then
                         copied into one directory (docs/quantize.md)
  --plan                 print every tensor's source and target type, bytes in and out, the derived wall and the
                         room needed; write nothing
  --llama-plan TSV       llama-quantize's own --dry-run plan (name TAB type TAB dims TAB bytes): every tensor's type,
                         dims and bytes must equal this plan's, or the run is refused
  --check N              run N rows of every card-quantized tensor through the host rule as well and stop by name
                         (tensor, expert, row, byte) on the first byte that differs
  --cpu                  run every tensor on the host's cores; open no card
  --card N               the card to use, by CUDA ordinal (default: the first)
  --batch N              experts per card call (default 32)
  --fit-ladder           print every unit (a tensor class over a layer range) with the types it may take and their
                         bytes, a rules token each; write nothing, open no card (docs/research/quant-fit.md)
  --fit-group N          with --fit-ladder: layers to a unit (default 0, one unit a class over all its layers)
  --fit BYTES            choose each unit's type from --sensitivity so the output file fits BYTES (a number of bytes,
                         or with B, KB, MB, GB, TB, KiB, MiB, GiB, TiB) at the least summed KLD, and write the
                         rules to --fit-out; the --tensor-type-file's rules follow the units' in that file; write
                         no tensor, open no card
  --sensitivity TSV      with --fit: the table tools/ref/qfit.py measures (class layers type dkld se positions)
  --fit-out FILE         with --fit: the rules file to write (an existing file is refused)

Types are written for F32, Q3_K, Q4_K, Q5_K, Q6_K, Q8_0, IQ1_S, IQ2_XXS and IQ3_XXS (--cpu alone) and the architectures
kimi-k3, exaone-moe, deepseek41, ernie5_5, qwen4exp, ergo, hy_v4_flash, glm_loop, bailingmoe3 and dflash (Ling 3.3's block
draft, whose matrices beside its expert stacks take Q8_0 under every file type); a flag or a rule may also
name a type the quantizer copies (F16, BF16, MXFP4, FP8_B128, IQ4_NL): a tensor already in it is copied and any other is refused by name; anything else is
refused by name. An ernie5_5 set keeps as converted every tensor its reader holds in one stored type (the embedding, the
head, the routers and the compressor BF16, the routed stacks MXFP4, the mixers F32) and takes the file type for its FP8
projections. A qwen4exp set has no row of its own (docs/quantize.md): what it holds in a type the file type would move
stays only behind a rule naming that type. A hy_v4_flash, glm_loop or bailingmoe3 set's attn_k_b and attn_v_b take Q8_0
where no rule types them; a rule may name another type its body reads (glm_loop's attn_v_b: Q4_K, Q5_K, Q6_K, IQ1_S, IQ2_XXS;
bailingmoe3's: Q4_K, Q5_K, Q6_K), and any other is refused by name.

exit: 0 done; 1 a refusal, named (a source row that is not finite, an imatrix entry that is unusable, a type this
quantizer does not write, too little room, a whole output shard that is not this plan's under --resume, a --check or
--llama-plan difference, a --fit budget no pick can meet); 64 a usage error (an --shards range past the plan's last
shard included); 66 a missing input file.";

/// A Hugging Face checkpoint folder as the input, with what `prepare` takes of one.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HfInput {
    pub dir: PathBuf,
    pub arch: Option<String>,
    pub drop: Vec<String>,
    pub shard_gib: u64,
}

/// The input set: the first shard of a GGUF split or a checkpoint folder.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Input {
    First(PathBuf),
    Hf(Box<HfInput>),
}

impl Input {
    /// The file or folder the input is at.
    #[must_use]
    pub fn path(&self) -> &std::path::Path {
        match self {
            Input::First(p) => p,
            Input::Hf(h) => &h.dir,
        }
    }
}

/// What `--fit-ladder` and `--fit` ask for instead of a write.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Fit {
    /// `--fit-ladder [--fit-group N]`: the units and their types.
    Ladder { group: usize },
    /// `--fit BYTES --sensitivity TSV --fit-out FILE`: the pick for a byte budget.
    Select {
        budget: u64,
        table: PathBuf,
        out: PathBuf,
    },
}

/// `--shards A-B`: the output shards a run writes, 1-based and inclusive.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ShardRange {
    pub first: usize,
    pub last: usize,
}

impl ShardRange {
    /// `N` or `A-B`: whole numbers from 1, `A` not above `B`; anything else is `None`.
    #[must_use]
    pub fn parse(text: &str) -> Option<ShardRange> {
        let number = |t: &str| -> Option<usize> {
            if !t.bytes().all(|b| b.is_ascii_digit()) {
                return None;
            }
            t.parse().ok().filter(|&n| n >= 1)
        };
        let (first, last) = match text.split_once('-') {
            Some((a, b)) => (number(a)?, number(b)?),
            None => (number(text)?, number(text)?),
        };
        (first <= last).then_some(ShardRange { first, last })
    }

    /// `shard 2` or `shards 3-5`, as a log line names the range.
    #[must_use]
    pub fn label(self) -> String {
        format!(
            "shard{} {self}",
            if self.first == self.last { "" } else { "s" }
        )
    }

    /// The 0-based, half-open range of shard indices.
    #[must_use]
    pub fn indices(self) -> std::ops::Range<usize> {
        self.first - 1..self.last
    }
}

impl std::fmt::Display for ShardRange {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        if self.first == self.last {
            write!(f, "{}", self.first)
        } else {
            write!(f, "{}-{}", self.first, self.last)
        }
    }
}

/// How a source tensor too large to hold is read, converted and written a chunk of rows at a time: one whose bytes
/// exceed `over` goes through in chunks of about `chunk` source bytes (whole rows, whole experts of a stack), the
/// memory a tensor takes being a few chunks. Not on the command line: the defaults hold for any machine, and the
/// tests shrink them. A tensor under `over` is read, converted and written whole.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Stream {
    pub over: u64,
    pub chunk: u64,
}

impl Default for Stream {
    fn default() -> Stream {
        Stream {
            over: 16 << 30,
            chunk: 1 << 30,
        }
    }
}

/// The arguments of a run.
#[derive(Debug, Clone)]
pub struct Args {
    pub input: Input,
    pub out: String,
    pub ftype: Ftype,
    pub imatrix: Option<String>,
    pub rules: Option<PathBuf>,
    pub output_tensor_type: Option<GgmlType>,
    pub token_embedding_type: Option<GgmlType>,
    pub allow_requantize: bool,
    pub keep_split: bool,
    pub resume: bool,
    /// `--shards A-B`: the run writes these output shards of the whole plan and no others.
    pub shards: Option<ShardRange>,
    /// The size past which a host-converted or copied tensor streams in chunks.
    pub stream: Stream,
    pub llama_plan: Option<PathBuf>,
    pub plan: bool,
    pub check: usize,
    pub cpu: bool,
    pub card: Option<usize>,
    pub batch: usize,
    pub fit: Option<Box<Fit>>,
    /// `--only PATTERN`: the plan keeps only the tensors the pattern finds (checked to parse by [`parse`]).
    pub only: Option<Box<str>>,
}

/// What the command line asks for.
#[derive(Debug)]
#[allow(
    clippy::large_enum_variant,
    reason = "one value a process, the run's arguments parsed once; boxing them changes every caller's pattern"
)]
pub enum Parsed {
    Help,
    Version,
    Run(Args),
}

impl Args {
    /// The directory the output goes under: the output path's parent, `.` for a bare name.
    #[must_use]
    pub fn out_dir(&self) -> PathBuf {
        match std::path::Path::new(&self.out).parent() {
            Some(p) if !p.as_os_str().is_empty() => p.to_path_buf(),
            _ => PathBuf::from("."),
        }
    }
}

fn usage(what: impl std::fmt::Display) -> Error {
    Error::Usage(format!("{what}; bloomery-quantize --help prints the usage"))
}

/// Read the arguments after the program name.
pub fn parse(args: impl IntoIterator<Item = String>) -> Result<Parsed> {
    let mut it = args.into_iter();
    let mut pos = Vec::new();
    let (mut imatrix, mut rules, mut llama_plan) = (None, None, None);
    let (mut out_t, mut emb_t) = (None, None);
    let (mut allow, mut keep, mut resume, mut plan, mut cpu) = (false, false, false, false, false);
    let (mut check, mut card, mut batch) = (0usize, None, 32usize);
    let (mut hf, mut hf_arch, mut hf_drop, mut hf_gib) = (None, None, Vec::new(), None);
    let (mut ladder, mut group, mut budget) = (false, None, None);
    let (mut table, mut fit_out, mut only, mut shards) = (None, None, None, None);
    while let Some(a) = it.next() {
        let value = |it: &mut dyn Iterator<Item = String>| {
            it.next().ok_or_else(|| usage(format!("{a} needs a value")))
        };
        let ty = |s: String| parse_type(&s).map_err(|e| usage(format!("{a}: {e}")));
        match a.as_str() {
            "--help" | "-h" => return Ok(Parsed::Help),
            "--version" => return Ok(Parsed::Version),
            "--hf" => {
                if hf.replace(PathBuf::from(value(&mut it)?)).is_some() {
                    return Err(usage("--hf given twice"));
                }
            }
            "--hf-arch" => hf_arch = Some(value(&mut it)?),
            "--hf-drop" => hf_drop.push(value(&mut it)?),
            "--hf-shard-gib" => {
                hf_gib = Some(
                    value(&mut it)?
                        .parse::<u64>()
                        .ok()
                        .filter(|&g| g > 0 && g.checked_mul(1 << 30).is_some())
                        .ok_or_else(|| usage("--hf-shard-gib takes whole GiB above 0"))?,
                );
            }
            "--fit-ladder" => ladder = true,
            "--fit-group" => {
                group =
                    Some(value(&mut it)?.parse::<usize>().map_err(|_| {
                        usage("--fit-group takes a layer count (0 for whole classes)")
                    })?);
            }
            "--fit" => budget = Some(crate::fit::parse_bytes(&value(&mut it)?)?),
            "--sensitivity" => table = Some(PathBuf::from(value(&mut it)?)),
            "--fit-out" => fit_out = Some(PathBuf::from(value(&mut it)?)),
            "--imatrix" => imatrix = Some(value(&mut it)?),
            "--tensor-type-file" => rules = Some(PathBuf::from(value(&mut it)?)),
            "--llama-plan" => llama_plan = Some(PathBuf::from(value(&mut it)?)),
            "--output-tensor-type" => out_t = Some(ty(value(&mut it)?)?),
            "--token-embedding-type" => emb_t = Some(ty(value(&mut it)?)?),
            "--allow-requantize" => allow = true,
            "--keep-split" => keep = true,
            "--only" => {
                let p = value(&mut it)?;
                crate::rules::Pattern::parse(&p)
                    .map_err(|e| usage(format!("--only {p:?}: {e}")))?;
                only = Some(p.into_boxed_str());
            }
            "--resume" => resume = true,
            "--shards" => {
                let v = value(&mut it)?;
                shards = Some(ShardRange::parse(&v).ok_or_else(|| {
                    usage(format!(
                        "--shards {v:?}: a shard number N or a range A-B of whole numbers from 1, A not above B"
                    ))
                })?);
            }
            "--plan" => plan = true,
            "--cpu" => cpu = true,
            "--check" => {
                check = value(&mut it)?
                    .parse()
                    .map_err(|_| usage("--check takes a row count"))?;
            }
            "--card" => {
                card = Some(
                    value(&mut it)?
                        .parse()
                        .map_err(|_| usage("--card takes a CUDA ordinal"))?,
                );
            }
            "--batch" => {
                batch = value(&mut it)?
                    .parse()
                    .map_err(|_| usage("--batch takes an expert count"))?;
                if batch == 0 {
                    return Err(usage("--batch 0"));
                }
            }
            o if o.starts_with('-') => return Err(usage(format!("unknown argument {o}"))),
            _ => pos.push(a),
        }
    }
    let lead = usize::from(hf.is_none());
    if pos.len() == lead + 3 && pos[lead + 2].parse::<usize>().is_ok() {
        pos.pop();
    }
    if hf.is_none() && (hf_arch.is_some() || !hf_drop.is_empty() || hf_gib.is_some()) {
        return Err(usage(
            "--hf-arch, --hf-drop and --hf-shard-gib take --hf DIR",
        ));
    }
    let (input, out, ftype) = match hf {
        Some(dir) => {
            let [out, ftype] = <[String; 2]>::try_from(pos).map_err(|p| {
                usage(format!(
                    "exactly one of <in first shard> and --hf DIR, then <out> <ftype> (got {} positional arguments)",
                    p.len()
                ))
            })?;
            let input = Input::Hf(Box::new(HfInput {
                dir,
                arch: hf_arch,
                drop: hf_drop,
                shard_gib: hf_gib.unwrap_or(48),
            }));
            (input, out, ftype)
        }
        None => {
            let [first, out, ftype] = <[String; 3]>::try_from(pos).map_err(|p| {
                usage(format!(
                    "three positional arguments (<in first shard> <out> <ftype>) or --hf DIR with two, got {}",
                    p.len()
                ))
            })?;
            (Input::First(PathBuf::from(first)), out, ftype)
        }
    };
    if cpu && card.is_some() {
        return Err(usage("--cpu opens no card: it takes no --card"));
    }
    if cpu && check > 0 {
        return Err(usage(
            "--check compares the card with the host rule: --cpu is the host rule",
        ));
    }
    if resume && !keep {
        return Err(usage(
            "--resume resumes an output shard at a time: it takes --keep-split (one output file has nothing to resume)",
        ));
    }
    if shards.is_some() && !keep {
        return Err(usage(
            "--shards writes some of the output shards: it takes --keep-split (one output file has no shards to choose from)",
        ));
    }
    let fit = match (ladder, budget, table, fit_out) {
        (false, None, None, None) => {
            if group.is_some() {
                return Err(usage("--fit-group takes --fit-ladder"));
            }
            None
        }
        (true, None, None, None) => Some(Box::new(Fit::Ladder {
            group: group.unwrap_or(0),
        })),
        (false, Some(budget), Some(table), Some(out)) => {
            if group.is_some() {
                return Err(usage("--fit-group takes --fit-ladder"));
            }
            Some(Box::new(Fit::Select { budget, table, out }))
        }
        (false, Some(_), _, _) => {
            return Err(usage("--fit takes --sensitivity TSV and --fit-out FILE"));
        }
        (false, None, _, _) => {
            return Err(usage("--sensitivity and --fit-out take --fit BYTES"));
        }
        (true, _, _, _) => {
            return Err(usage(
                "--fit-ladder is its own mode: it takes only --fit-group",
            ));
        }
    };
    if only.is_some() && (keep || llama_plan.is_some() || fit.is_some()) {
        return Err(usage(
            "--only writes one patch file of some tensors: it takes no --keep-split, --resume, --llama-plan, --fit or --fit-ladder",
        ));
    }
    if fit.is_some() && (check > 0 || resume || llama_plan.is_some() || shards.is_some()) {
        return Err(usage(
            "--fit and --fit-ladder write no tensor: they take no --check, --resume, --llama-plan or --shards",
        ));
    }
    let plan = plan || fit.is_some();
    let out = match (keep, out.strip_suffix(".gguf")) {
        (true, Some(p)) => p.to_string(),
        _ => out,
    };
    Ok(Parsed::Run(Args {
        input,
        out,
        ftype: Ftype::parse(&ftype)?,
        imatrix,
        rules,
        output_tensor_type: out_t,
        token_embedding_type: emb_t,
        allow_requantize: allow,
        keep_split: keep,
        resume,
        shards,
        stream: Stream::default(),
        llama_plan,
        plan,
        check,
        cpu,
        card,
        batch,
        fit,
        only,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run(a: &[&str]) -> Result<Parsed> {
        parse(a.iter().map(|s| (*s).to_string()))
    }

    #[test]
    fn a_full_command_line() {
        let Parsed::Run(a) = run(&[
            "in.gguf",
            "out/p.gguf",
            "q4_k_m",
            "--imatrix",
            "im.gguf",
            "--tensor-type-file",
            "r.txt",
            "--output-tensor-type",
            "q6_k",
            "--token-embedding-type",
            "Q4_K",
            "--allow-requantize",
            "--keep-split",
            "--resume",
            "--check",
            "4",
            "--card",
            "1",
            "--batch",
            "8",
            "--plan",
        ])
        .unwrap() else {
            panic!("a run")
        };
        assert_eq!(
            (a.check, a.card, a.batch, a.plan, a.ftype),
            (4, Some(1), 8, true, Ftype::Q4KM)
        );
        assert_eq!(a.out, "out/p", "--keep-split drops a trailing .gguf");
        assert_eq!(a.out_dir(), PathBuf::from("out"));
        assert_eq!(a.output_tensor_type, Some(GgmlType::Q6_K));
        assert_eq!(a.token_embedding_type, Some(GgmlType::Q4_K));
        assert!(a.allow_requantize && a.keep_split && a.resume);
    }

    #[test]
    fn only_takes_a_pattern_and_writes_one_file() {
        let Parsed::Run(a) = run(&["in", "out", "q8_0", "--only", r"blk\.1\.ffn_up_exps"]).unwrap()
        else {
            panic!("a run")
        };
        assert_eq!(a.only.as_deref(), Some(r"blk\.1\.ffn_up_exps"));
        for bad in [
            &["in", "out", "q8_0", "--only", "x", "--keep-split"][..],
            &["in", "out", "q8_0", "--only", "x", "--llama-plan", "p.tsv"][..],
            &["in", "out", "q8_0", "--only", "blk(1"][..],
            &["in", "out", "q8_0", "--only"][..],
        ] {
            assert!(matches!(run(bad), Err(Error::Usage(_))), "{bad:?}");
        }
    }

    #[test]
    fn the_input_is_a_first_shard_or_a_folder_and_never_both() {
        let Parsed::Run(a) = run(&[
            "--hf",
            "dir",
            "out",
            "iq1_s",
            "--hf-arch",
            "kimi-k3",
            "--hf-drop",
            "*.tmp.*",
            "--hf-shard-gib",
            "8",
            "16",
        ])
        .unwrap() else {
            panic!("a run")
        };
        let Input::Hf(h) = &a.input else {
            panic!("a folder")
        };
        assert_eq!(
            (
                h.dir.as_path(),
                h.arch.as_deref(),
                h.drop.as_slice(),
                h.shard_gib
            ),
            (
                std::path::Path::new("dir"),
                Some("kimi-k3"),
                &["*.tmp.*".to_string()][..],
                8
            )
        );
        let Parsed::Run(b) = run(&["in.gguf", "out", "q4_k_m"]).unwrap() else {
            panic!("a run")
        };
        assert_eq!(b.input, Input::First(PathBuf::from("in.gguf")));
        for bad in [
            &["--hf", "dir", "in.gguf", "out", "q4_k_m"][..],
            &["--hf", "dir", "out"],
            &["--hf", "a", "--hf", "b", "out", "q4_k_m"],
            &["in", "out", "q4_k_m", "--hf-arch", "x"],
            &["--hf", "dir", "out", "q4_k_m", "--hf-shard-gib", "0"],
        ] {
            let e = run(bad).unwrap_err();
            assert_eq!(e.status(), 64, "{bad:?}: {e}");
        }
    }

    #[test]
    fn refusals_are_usage_errors() {
        for bad in [
            &["in", "out"][..],
            &["in", "out", "q4_k_m", "--cpu", "--card", "0"],
            &["in", "out", "q4_k_m", "--cpu", "--check", "2"],
            &["in", "out", "q2_k"],
            &["in", "out", "q4_k_m", "--output-tensor-type", "q2_k"],
            &["in", "out", "q4_k_m", "--batch", "0"],
            &["in", "out", "q4_k_m", "--bogus"],
            &["in", "out", "q4_k_m", "--imatrix"],
        ] {
            let e = run(bad).unwrap_err();
            assert_eq!(e.status(), 64, "{bad:?}: {e}");
        }
        assert!(matches!(run(&["--help"]).unwrap(), Parsed::Help));
        assert!(matches!(run(&["x", "--version"]).unwrap(), Parsed::Version));
    }

    #[test]
    fn the_fit_modes_and_their_refusals() {
        let Parsed::Run(a) =
            run(&["in", "out", "q4_k_m", "--fit-ladder", "--fit-group", "4"]).unwrap()
        else {
            panic!("a run")
        };
        assert_eq!(a.fit.as_deref(), Some(&Fit::Ladder { group: 4 }));
        assert!(a.plan, "a fit mode writes no tensor");
        let Parsed::Run(b) = run(&[
            "in",
            "out",
            "q4_k_m",
            "--fit",
            "6.5GB",
            "--sensitivity",
            "t.tsv",
            "--fit-out",
            "r.rules",
        ])
        .unwrap() else {
            panic!("a run")
        };
        assert_eq!(
            b.fit.as_deref(),
            Some(&Fit::Select {
                budget: 6_500_000_000,
                table: PathBuf::from("t.tsv"),
                out: PathBuf::from("r.rules")
            })
        );
        for bad in [
            &["in", "out", "q4_k_m", "--fit", "9"][..],
            &["in", "out", "q4_k_m", "--fit", "9", "--sensitivity", "t"],
            &["in", "out", "q4_k_m", "--sensitivity", "t"],
            &["in", "out", "q4_k_m", "--fit-out", "r"],
            &["in", "out", "q4_k_m", "--fit-group", "2"],
            &["in", "out", "q4_k_m", "--fit-ladder", "--fit", "9"],
            &["in", "out", "q4_k_m", "--fit-ladder", "--fit-group", "x"],
            &["in", "out", "q4_k_m", "--fit-ladder", "--check", "2"],
            &[
                "in",
                "out",
                "q4_k_m",
                "--fit",
                "0",
                "--sensitivity",
                "t",
                "--fit-out",
                "r",
            ],
            &[
                "in",
                "out",
                "q4_k_m",
                "--fit",
                "9XB",
                "--sensitivity",
                "t",
                "--fit-out",
                "r",
            ],
        ] {
            let e = run(bad).unwrap_err();
            assert_eq!(e.status(), 64, "{bad:?}: {e}");
        }
    }

    /// `--resume` goes shard by shard over a split output, so without `--keep-split` it is a usage
    /// error. Mutant (red at the refusal): the check out of `parse`.
    #[test]
    fn resume_without_keep_split_is_a_usage_error() {
        for bad in [
            &["in", "out", "q4_k_m", "--resume"][..],
            &["--hf", "dir", "out", "q8_0", "--resume"],
        ] {
            let e = run(bad).unwrap_err();
            assert_eq!(e.status(), 64, "{bad:?}: {e}");
            assert!(e.to_string().contains("--keep-split"), "{bad:?}: {e}");
        }
    }

    /// `--shards` takes a shard number or a range, 1-based and inclusive, and reads back as typed.
    /// Mutant (red at the range): `indices` as `first..last`, one shard short at the front.
    #[test]
    fn shards_take_a_number_or_a_range_and_keep_split() {
        for (text, first, last) in [("3", 3, 3), ("1-5", 1, 5), ("2-2", 2, 2), ("12-30", 12, 30)] {
            let Parsed::Run(a) =
                run(&["in", "out", "q4_k_m", "--keep-split", "--shards", text]).unwrap()
            else {
                panic!("a run")
            };
            let r = a.shards.expect("the range");
            assert_eq!((r.first, r.last), (first, last), "{text}");
            assert_eq!(r.indices(), first - 1..last, "{text}: 0-based, half-open");
        }
        let r = ShardRange::parse("4-6").unwrap();
        assert_eq!(
            (r.to_string(), r.label()),
            ("4-6".into(), "shards 4-6".into())
        );
        let r = ShardRange::parse("5-5").unwrap();
        assert_eq!((r.to_string(), r.label()), ("5".into(), "shard 5".into()));
        let Parsed::Run(a) = run(&["in", "out", "q4_k_m", "--keep-split"]).unwrap() else {
            panic!("a run")
        };
        assert_eq!(a.shards, None);
    }

    /// A malformed `--shards`, one without `--keep-split` and one beside a `--fit` mode are usage errors that name
    /// the flag. Mutant (red at the missing `--keep-split`): the check out of `parse`.
    #[test]
    fn shards_refusals_are_usage_errors() {
        for bad in [
            &["in", "out", "q4_k_m", "--keep-split", "--shards", "0"][..],
            &["in", "out", "q4_k_m", "--keep-split", "--shards", "3-2"],
            &["in", "out", "q4_k_m", "--keep-split", "--shards", "1-"],
            &["in", "out", "q4_k_m", "--keep-split", "--shards", "-1"],
            &["in", "out", "q4_k_m", "--keep-split", "--shards", "a"],
            &["in", "out", "q4_k_m", "--keep-split", "--shards", "1-2-3"],
            &["in", "out", "q4_k_m", "--keep-split", "--shards", ""],
            &["in", "out", "q4_k_m", "--keep-split", "--shards"],
            &["in", "out", "q4_k_m", "--shards", "1-2"],
            &["--hf", "dir", "out", "q4_k_m", "--shards", "2"],
            &[
                "in",
                "out",
                "q4_k_m",
                "--keep-split",
                "--shards",
                "1",
                "--fit-ladder",
            ],
        ] {
            let e = run(bad).unwrap_err();
            assert_eq!(e.status(), 64, "{bad:?}: {e}");
            assert!(e.to_string().contains("--shards"), "{bad:?}: {e}");
        }
        let e = run(&["in", "out", "q4_k_m", "--shards", "1-2"]).unwrap_err();
        assert!(e.to_string().contains("--keep-split"), "{e}");
    }
}
