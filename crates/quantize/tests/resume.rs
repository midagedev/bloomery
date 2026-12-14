//! `--resume`'s and `--shards`'s contracts over a synthetic three-shard set, host only (`--cpu`), no
//! card and no oracle: a shard an earlier run of the same plan finished is kept and the finished set
//! is byte-identical to one pass; a whole file that is not this plan's shard is refused by name and
//! left in place; a failure keeps every whole shard and removes the `.partial` it was writing; a
//! range of shards writes exactly those shards, byte for byte the full run's, reads and checks no
//! other, and two complementary ranges make the full set.

mod common;

use common::{Rng, f32_bytes, scratch};
use gguf::Value;
use gguf::iq_quant::IqKind;
use gguf::quant::GgmlType;
use gguf::write::{Layout, TensorDecl, Writer};
use quantize::cli::{Parsed, parse};
use quantize::run::Summary;
use quantize::source::{Source, SplitSource};
use quantize::{BackendError, Error, Result};
use std::borrow::Cow;
use std::ops::Range;
use std::path::{Path, PathBuf};

/// The synthetic set's tensors, shard by shard: quantized weights and one copied norm.
const SHARDS: [&[(&str, &[u64])]; 3] = [
    &[
        ("token_embd.weight", &[256, 2]),
        ("blk.0.attn_q.weight", &[256, 2]),
        ("blk.0.attn_v.weight", &[256, 2]),
        ("blk.0.attn_norm.weight", &[256]),
    ],
    &[
        ("blk.1.ffn_gate.weight", &[256, 2]),
        ("blk.1.ffn_up.weight", &[256, 2]),
    ],
    &[
        ("blk.1.ffn_down.weight", &[256, 2]),
        ("output.weight", &[256, 2]),
    ],
];

/// One shard of the set: seeded finite F32 tensors, the kimi-k3 header on the first.
fn write_shard(dir: &Path, i: usize, rng: &mut Rng) {
    let mut kvs: Vec<(String, Value)> = vec![(
        gguf::GENERAL_ARCHITECTURE.to_string(),
        Value::String("kimi-k3".to_string()),
    )];
    if i == 0 {
        kvs.push(("kimi-k3.block_count".to_string(), Value::U32(2)));
        kvs.push(("kimi-k3.expert_count".to_string(), Value::U32(8)));
    }
    kvs.push(("split.no".to_string(), Value::U16(i as u16)));
    kvs.push(("split.tensors.count".to_string(), Value::I32(8)));
    kvs.push(("split.count".to_string(), Value::U16(3)));
    let tensors: Vec<(String, Vec<u64>, GgmlType, Vec<u8>)> = SHARDS[i]
        .iter()
        .map(|&(name, dims)| {
            let n: usize = dims.iter().product::<u64>() as usize;
            let values: Vec<f32> = (0..n).map(|_| 2.0 * rng.unit() - 1.0).collect();
            (
                name.to_string(),
                dims.to_vec(),
                GgmlType::F32,
                f32_bytes(&values),
            )
        })
        .collect();
    let decls: Vec<TensorDecl> = tensors
        .iter()
        .map(|(name, dims, ty, bytes)| TensorDecl {
            name: name.clone(),
            dims: dims.clone(),
            type_id: ty.as_u32(),
            nbytes: bytes.len() as u64,
        })
        .collect();
    let path = dir.join(format!("synth-{:05}-of-00003.gguf", i + 1));
    let mut w = Writer::new(
        std::fs::File::create(&path).unwrap(),
        Layout::new(&kvs, decls).unwrap(),
    )
    .unwrap();
    for (name, _, _, bytes) in &tensors {
        w.tensor(name, bytes).unwrap();
    }
    w.finish().unwrap();
}

/// The set's first shard under a fresh `work/synth`.
fn synth_set(work: &Path) -> PathBuf {
    let dir = work.join("synth");
    std::fs::create_dir_all(&dir).unwrap();
    let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
    for i in 0..SHARDS.len() {
        write_shard(&dir, i, &mut rng);
    }
    dir.join("synth-00001-of-00003.gguf")
}

/// The set read through a `Source` that refuses the named tensors' bytes: a run fails on one
/// after the shards before it are whole, or proves it reads none of them (a kept shard's).
struct FailOn {
    inner: SplitSource,
    names: Vec<String>,
}

impl Source for FailOn {
    fn label(&self) -> String {
        self.inner.label()
    }
    fn keys(&self) -> &[(String, Value)] {
        self.inner.keys()
    }
    fn shard_count(&self) -> usize {
        self.inner.shard_count()
    }
    fn tensors(&self) -> Vec<(usize, gguf::TensorInfo)> {
        self.inner.tensors()
    }
    fn read(&self, name: &str, _bytes: Range<u64>) -> Result<Cow<'_, [u8]>> {
        if self.names.iter().any(|n| n == name) {
            return Err(Error::Refused(format!(
                "{name}: this read is what the test refuses"
            )));
        }
        self.inner.read(name, _bytes)
    }
}

/// A backend shaped like the card's for the host-ahead path: its work runs off the host pool, so
/// the host tensors are converted on the ahead thread and the writer waits for them in order. The
/// synthetic set holds no IQ tensor, so the quantizing half refuses by name if it is ever reached.
struct CardLikeBackend;

impl quantize::Backend for CardLikeBackend {
    fn name(&self) -> String {
        "card-like".to_string()
    }
    fn uses_host_pool(&self) -> bool {
        false
    }
    fn bind(&mut self, kind: IqKind, _qw: &[f32]) -> std::result::Result<(), BackendError> {
        Err(format!("bind of {kind:?}: the synthetic set holds no IQ tensor").into())
    }
    fn quantize(
        &self,
        _ty: GgmlType,
        _src: &[u8],
        _ne0: usize,
        _row0: usize,
        _rows: usize,
    ) -> std::result::Result<Vec<u8>, BackendError> {
        Err("no IQ tensor is quantized over this backend".into())
    }
}

/// A `--cpu --keep-split` run of the synthetic set under `out` (a fresh directory the caller made),
/// `--resume` when asked, its log collected; `fail` names the tensors whose reads refuse.
fn run(first: &Path, out: &Path, resume: bool, fail: &[&str]) -> (Result<Summary>, Vec<String>) {
    run_with(
        first,
        out,
        resume,
        fail,
        &mut quantize::host::HostBackend::new(),
    )
}

/// [`run`] over the caller's backend: the card-like one turns the host-ahead thread on.
fn run_with(
    first: &Path,
    out: &Path,
    resume: bool,
    fail: &[&str],
    backend: &mut dyn quantize::Backend,
) -> (Result<Summary>, Vec<String>) {
    run_range(first, out, resume, None, fail, backend)
}

/// [`run_with`] under `--shards RANGE` when given: the plan's refusal comes back as the run's.
fn run_range(
    first: &Path,
    out: &Path,
    resume: bool,
    shards: Option<&str>,
    fail: &[&str],
    backend: &mut dyn quantize::Backend,
) -> (Result<Summary>, Vec<String>) {
    let mut argv = vec!["--cpu".to_string(), "--keep-split".to_string()];
    if resume {
        argv.push("--resume".to_string());
    }
    if let Some(r) = shards {
        argv.extend(["--shards".to_string(), r.to_string()]);
    }
    argv.extend([
        first.display().to_string(),
        out.display().to_string(),
        "Q8_0".to_string(),
    ]);
    let Parsed::Run(a) = parse(argv).unwrap() else {
        panic!("a run");
    };
    let split = gguf::Split::open(first).unwrap();
    let set: Box<dyn Source + Send> = if fail.is_empty() {
        Box::new(SplitSource(split))
    } else {
        Box::new(FailOn {
            inner: SplitSource(split),
            names: fail.iter().map(|n| (*n).to_string()).collect(),
        })
    };
    let mut log = Vec::new();
    let r = quantize::run::prepare_from(&a, set)
        .and_then(|prep| quantize::run(&a, prep, backend, &mut |l: &str| log.push(l.to_string())));
    (r, log)
}

/// The run's three output shards, `PREFIX-00001-of-00003.gguf` and on.
fn outs(dir: &Path) -> Vec<PathBuf> {
    (1..=3)
        .map(|i| dir.join(format!("set-{:05}-of-00003.gguf", i)))
        .collect()
}

/// Every file under `dir` whose name ends in `.partial`.
fn partials(dir: &Path) -> Vec<PathBuf> {
    std::fs::read_dir(dir)
        .unwrap()
        .map(|e| e.unwrap().path())
        .filter(|p| {
            p.file_name()
                .is_some_and(|n| n.as_encoded_bytes().ends_with(b".partial"))
        })
        .collect()
}

/// A whole run of the plan gives bytes A; a run made to fail once its first shard is whole leaves
/// that shard, and `--resume` finishes to the same bytes A, keeping the shard without reading or
/// converting it. Mutant (red at the resume run): a whole shard treated as `check_absent` treats
/// it — the resume run is refused "exists".
#[test]
fn resume_equals_one_pass() {
    let work = scratch("resume-one-pass");
    let first = synth_set(&work);
    let a_dir = work.join("a");
    std::fs::create_dir_all(&a_dir).unwrap();
    let (r, _) = run(&first, &a_dir.join("set"), false, &[]);
    let a = r.unwrap();
    assert_eq!(a.kept, 0, "a plain run keeps nothing");
    assert_eq!(
        (a.iq_tensors, a.host_weights),
        (0, 512.0 * a.quantized as f64),
        "a Q8_0 run converts every tensor by the host rules, each of 256 x 2 weights, and none as IQ"
    );
    let want: Vec<Vec<u8>> = outs(&a_dir)
        .iter()
        .map(|p| std::fs::read(p).unwrap())
        .collect::<Vec<_>>();
    assert!(
        want.iter().all(|v| !v.is_empty()),
        "run A wrote three shards"
    );

    // a run of the same plan that fails reading shard 2's second tensor: shard 1 is whole, and the
    // `.partial` of shard 2 is removed by the failure
    let b_dir = work.join("b");
    std::fs::create_dir_all(&b_dir).unwrap();
    let (r, _) = run(&first, &b_dir.join("set"), true, &["blk.1.ffn_up.weight"]);
    let e = r.unwrap_err().to_string();
    assert!(e.contains("blk.1.ffn_up.weight"), "{e}");
    assert!(outs(&b_dir)[0].is_file(), "the failure left shard 1 whole");
    assert!(
        partials(&b_dir).is_empty(),
        "the failure removed its partial"
    );

    // the resume run: shard 1 kept (named in the log), shards 2 and 3 written, the bytes are A's;
    // the kept shard's tensors refuse their reads, so a green run proves none of them was read, and
    // the card-like backend turns the host-ahead thread on, so its list is proved skip-filtered too
    let kept_names: Vec<&str> = SHARDS[0].iter().map(|&(n, _)| n).collect();
    let (r, log) = run_with(
        &first,
        &b_dir.join("set"),
        true,
        &kept_names,
        &mut CardLikeBackend,
    );
    let s = r.unwrap();
    assert_eq!(
        (s.files, s.kept),
        (outs(&b_dir)[1..].to_vec(), 1),
        "the resume run wrote the two missing shards and kept one"
    );
    assert!(
        s.quantized < a.quantized,
        "the kept shard's tensors were not converted again"
    );
    let kept_line = format!("  shard 1/3: kept {}", outs(&b_dir)[0].display());
    let kept_at = log
        .iter()
        .position(|l| l == &kept_line)
        .unwrap_or_else(|| panic!("no kept line; log:\n{}", log.join("\n")));
    let wrote_2 = log
        .iter()
        .position(|l| l.starts_with("  shard 2/3: "))
        .expect("shard 2 was written");
    assert!(kept_at < wrote_2, "the consumer stays in shard order");
    assert!(
        log.last()
            .is_some_and(|l| l == "bloomery-quantize: 2 shard(s) written, 1 kept"),
        "the summary line: {:?}",
        log.last()
    );
    let got: Vec<Vec<u8>> = outs(&b_dir)
        .iter()
        .map(|p| std::fs::read(p).unwrap())
        .collect::<Vec<_>>();
    for (i, (w, g)) in want.iter().zip(&got).enumerate() {
        assert_eq!(w, g, "shard {} differs from the one-pass run", i + 1);
    }
    let _ = std::fs::remove_dir_all(&work);
}

/// A whole shard that is not this plan's — one metadata byte flipped, or a byte short — refuses
/// the run by name (the path and the first field that differs, both byte counts for a length) and
/// the file is left as it was. Mutant (red at the flip): the header comparison out of
/// `kept_whole`, so only the length is checked and the flipped shard is kept.
#[test]
fn a_foreign_shard_is_refused() {
    let work = scratch("resume-foreign");
    let first = synth_set(&work);
    let dir = work.join("out");
    std::fs::create_dir_all(&dir).unwrap();
    let (r, _) = run(&first, &dir.join("set"), true, &[]);
    r.unwrap();
    let files = outs(&dir);

    // one byte of the second shard's only metadata pair's value (split.no, U16): the pairs of a
    // non-first shard are the three split.* ones, so its value sits at 24 + 8 + 8 + 4
    let mut b = std::fs::read(&files[1]).unwrap();
    assert_eq!(
        &b[32..40],
        b"split.no",
        "the first pair of a non-first shard is split.no"
    );
    b[44] ^= 0x08;
    std::fs::write(&files[1], &b).unwrap();
    let (r, _) = run(&first, &dir.join("set"), true, &[]);
    let e = r.unwrap_err();
    assert_eq!(e.status(), 1, "a named refusal: {e}");
    let t = e.to_string();
    assert!(
        t.contains(files[1].display().to_string().as_str()) && t.contains("\"split.no\""),
        "{t}"
    );
    assert_eq!(
        std::fs::read(&files[1]).unwrap(),
        b,
        "the refusal removed nothing"
    );
    b[44] ^= 0x08;
    std::fs::write(&files[1], &b).unwrap();

    // a byte short: the lengths are named, both of them
    let whole = std::fs::read(&files[2]).unwrap();
    std::fs::write(&files[2], &whole[..whole.len() - 1]).unwrap();
    let (r, _) = run(&first, &dir.join("set"), true, &[]);
    let e = r.unwrap_err().to_string();
    assert!(
        e.contains(files[2].display().to_string().as_str())
            && e.contains(&format!("{} B", whole.len() - 1))
            && e.contains(&format!("{} B", whole.len())),
        "{e}"
    );
    assert_eq!(
        std::fs::metadata(&files[2]).unwrap().len() as usize,
        whole.len() - 1,
        "the truncated shard is still there"
    );
    let _ = std::fs::remove_dir_all(&work);
}

/// A failure under `--resume` keeps the whole shards (the kept ones and the ones this run
/// finished) and removes the `.partial` it was writing, so the next `--resume` goes on. Mutant
/// (red at the state after the failure): the cleanup without `--resume`, which removes the whole
/// shard this run finished as well.
#[test]
fn a_failure_under_resume_keeps_whole_shards_and_removes_the_partial() {
    let work = scratch("resume-failure");
    let first = synth_set(&work);
    let dir = work.join("out");
    std::fs::create_dir_all(&dir).unwrap();
    let (r, _) = run(&first, &dir.join("set"), true, &["blk.1.ffn_up.weight"]);
    assert!(r.is_err(), "the run fails on the refused read");
    assert!(
        outs(&dir)[0].is_file(),
        "the whole shard this run finished stays"
    );
    assert!(
        !outs(&dir)[1].exists() && !outs(&dir)[2].exists(),
        "the shards it did not reach are absent"
    );
    assert!(
        partials(&dir).is_empty(),
        "the .partial it was writing is removed"
    );
    let (r, log) = run(&first, &dir.join("set"), true, &[]);
    let s = r.unwrap();
    assert_eq!((s.files.len(), s.kept), (2, 1), "the next resume goes on");
    assert!(
        log.contains(&format!("  shard 1/3: kept {}", outs(&dir)[0].display())),
        "the finished shard is the kept one"
    );
    let _ = std::fs::remove_dir_all(&work);
}

/// The tensors of output shards `shards` (0-based, half-open) of the synthetic set.
fn names_of(shards: std::ops::Range<usize>) -> Vec<&'static str> {
    SHARDS[shards]
        .iter()
        .flat_map(|s| s.iter().map(|&(n, _)| n))
        .collect()
}

/// A whole run of the synthetic set into a new directory `work/<tag>`: the directory and the bytes of its shards.
fn whole_run(work: &Path, first: &Path, tag: &str) -> (PathBuf, Vec<Vec<u8>>) {
    let dir = work.join(tag);
    std::fs::create_dir_all(&dir).unwrap();
    run(first, &dir.join("set"), false, &[]).0.unwrap();
    let bytes = outs(&dir)
        .iter()
        .map(|p| std::fs::read(p).unwrap())
        .collect();
    (dir, bytes)
}

/// The names of the files under `dir`, sorted.
fn listing(dir: &Path) -> Vec<String> {
    let mut v: Vec<String> = std::fs::read_dir(dir)
        .unwrap()
        .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
        .collect();
    v.sort();
    v
}

/// `--shards RANGE` writes exactly the range's shards, each the bytes of the same shard of a full run, and the
/// directory holds nothing else (no `.partial`). The tensors of every other shard refuse their reads, so a green run
/// proves none was read, over the host path and over the card-like backend, whose host-ahead thread would otherwise
/// convert them in the writer's place. Mutants, each red here: the range's start off by one (`ShardRange::indices` as
/// `first..last`, which writes shards 2 and 3 for `--shards 1-2`), and the host-ahead list not cut to the range
/// (`write_all` filtering on `!keep[s]` alone: "--shards 2 (card-like true): token_embd.weight: this read is what the
/// test refuses").
#[test]
fn a_range_writes_exactly_its_shards_and_reads_no_other() {
    let work = scratch("shards-range");
    let first = synth_set(&work);
    let (_, want) = whole_run(&work, &first, "full");
    for (text, range) in [
        ("1-2", 0..2),
        ("2", 1..2),
        ("3", 2..3),
        ("2-3", 1..3),
        ("1-3", 0..3),
        ("1", 0..1),
    ] {
        let outside: Vec<&str> = names_of(0..range.start)
            .into_iter()
            .chain(names_of(range.end..3))
            .collect();
        for card_like in [false, true] {
            let dir = work.join(format!("r{text}-{card_like}"));
            std::fs::create_dir_all(&dir).unwrap();
            let mut host = quantize::host::HostBackend::new();
            let backend: &mut dyn quantize::Backend = if card_like {
                &mut CardLikeBackend
            } else {
                &mut host
            };
            let (r, log) = run_range(
                &first,
                &dir.join("set"),
                false,
                Some(text),
                &outside,
                backend,
            );
            let s = r.unwrap_or_else(|e| panic!("--shards {text} (card-like {card_like}): {e}"));
            let files: Vec<PathBuf> = outs(&dir)[range.clone()].to_vec();
            assert_eq!(s.files, files, "--shards {text}: the shards written");
            assert_eq!(
                listing(&dir),
                files
                    .iter()
                    .map(|p| p.file_name().unwrap().to_string_lossy().into_owned())
                    .collect::<Vec<_>>(),
                "--shards {text}: the directory holds the range's shards and nothing else"
            );
            for (i, f) in range.clone().zip(&files) {
                assert_eq!(
                    std::fs::read(f).unwrap(),
                    want[i],
                    "--shards {text}: shard {} differs from the full run's",
                    i + 1
                );
            }
            let n_quantized = SHARDS[range.clone()]
                .iter()
                .flat_map(|s| s.iter())
                .filter(|&&(_, dims)| dims.len() > 1)
                .count();
            assert_eq!(
                (s.quantized, s.host_weights),
                (n_quantized, 512.0 * n_quantized as f64),
                "--shards {text}: only the range's tensors were converted"
            );
            let label = if range.len() == 1 {
                format!("shard {text}")
            } else {
                format!("shards {text}")
            };
            assert_eq!(
                log.last().map(String::as_str),
                Some(
                    format!(
                        "bloomery-quantize: {} shard(s) written, 0 kept ({label} of 3)",
                        files.len()
                    )
                    .as_str()
                ),
                "the summary line names the range"
            );
        }
    }
    let _ = std::fs::remove_dir_all(&work);
}

/// Two machines, each with its own copy of the input, write the two halves of the set into two directories, and
/// the shards put into one directory are the full run's: every shard equal to the bytes of one pass (a byte
/// comparison, which holds what a sha256 per shard holds and more), in both ways of cutting the set in two. Mutant
/// (red at the first half's count): the range's start off by one, as above.
#[test]
fn two_complementary_ranges_equal_one_full_run() {
    let work = scratch("shards-halves");
    let first = synth_set(&work);
    let (_, want) = whole_run(&work, &first, "full");
    let copy = work.join("copy");
    std::fs::create_dir_all(&copy).unwrap();
    for e in std::fs::read_dir(first.parent().unwrap()).unwrap() {
        let p = e.unwrap().path();
        std::fs::copy(&p, copy.join(p.file_name().unwrap())).unwrap();
    }
    let second_first = copy.join(first.file_name().unwrap());
    for (a, b) in [("1-2", "3"), ("1", "2-3")] {
        let (x, y, joined) = (
            work.join(format!("x-{a}")),
            work.join(format!("y-{b}")),
            work.join(format!("z-{a}")),
        );
        for d in [&x, &y, &joined] {
            std::fs::create_dir_all(d).unwrap();
        }
        let r1 = run_range(
            &first,
            &x.join("set"),
            false,
            Some(a),
            &[],
            &mut CardLikeBackend,
        )
        .0;
        let r2 = run_range(
            &second_first,
            &y.join("set"),
            false,
            Some(b),
            &[],
            &mut CardLikeBackend,
        )
        .0;
        let (r1, r2) = (r1.unwrap(), r2.unwrap());
        assert_eq!(
            r1.files.len() + r2.files.len(),
            3,
            "the halves are the three shards"
        );
        for f in r1.files.iter().chain(&r2.files) {
            std::fs::copy(f, joined.join(f.file_name().unwrap())).unwrap();
        }
        let got: Vec<Vec<u8>> = outs(&joined)
            .iter()
            .map(|p| std::fs::read(p).unwrap())
            .collect();
        assert_eq!(got, want, "--shards {a} and {b} make the full run's set");
        // the joined directory is a set a `--resume` run keeps whole
        let (r, _) = run(&first, &joined.join("set"), true, &[]);
        assert_eq!(
            r.unwrap().kept,
            3,
            "--resume keeps every shard of the joined set"
        );
    }
    let _ = std::fs::remove_dir_all(&work);
}

/// Under `--shards` `--resume` classifies only the range: a whole shard of the plan is kept, a stale `.partial` is
/// removed and written again, and a foreign file or a stale `.partial` of a shard outside the range is not looked at
/// and not touched; a foreign file inside the range refuses the run by name, with nothing removed. Without
/// `--resume` an existing output outside the range is no refusal and one inside is. Mutants, each red here:
/// `kept_whole` over every shard (refuses the foreign shard 3 of a run that writes shards 1 and 2), `check_absent`
/// over every output (refuses shard 1 of a run that writes shard 2), `resume_states` over every shard (removes the
/// stale partial of shard 3).
#[test]
fn resume_and_absence_look_only_at_the_range() {
    let work = scratch("shards-resume");
    let first = synth_set(&work);
    let (full, want) = whole_run(&work, &first, "full");
    let dir = work.join("out");
    std::fs::create_dir_all(&dir).unwrap();
    let files = outs(&dir);
    std::fs::copy(&outs(&full)[0], &files[0]).unwrap();
    let junk = vec![0xAB_u8; 77];
    std::fs::write(&files[2], &junk).unwrap();
    let partial = |i: usize| PathBuf::from(format!("{}.partial", files[i].display()));
    std::fs::write(partial(1), b"stale").unwrap();
    std::fs::write(partial(2), b"stale").unwrap();
    let outside = names_of(2..3);

    let (r, log) = run_range(
        &first,
        &dir.join("set"),
        true,
        Some("1-2"),
        &outside,
        &mut CardLikeBackend,
    );
    let s = r.unwrap();
    assert_eq!(
        (s.files, s.kept),
        (vec![files[1].clone()], 1),
        "shard 1 kept, shard 2 written"
    );
    assert!(
        log.contains(&format!("  removed stale {}", partial(1).display())),
        "the range's stale partial is removed and named"
    );
    assert!(
        log.last().is_some_and(|l| l == "bloomery-quantize: 1 shard(s) written, 1 kept (shards 1-2 of 3)"),
        "{:?}",
        log.last()
    );
    assert_eq!(std::fs::read(&files[1]).unwrap(), want[1]);
    assert_eq!(
        std::fs::read(&files[2]).unwrap(),
        junk,
        "the foreign shard 3 is not touched"
    );
    assert!(
        partial(2).exists(),
        "the stale partial of shard 3 stays: it is not this run's"
    );
    assert!(!partial(1).exists());

    // a foreign file inside the range: refused by name, nothing removed
    let (r, _) = run_range(
        &first,
        &dir.join("set"),
        true,
        Some("3"),
        &[],
        &mut CardLikeBackend,
    );
    let e = r.unwrap_err();
    assert_eq!(e.status(), 1, "{e}");
    assert!(
        e.to_string()
            .contains(files[2].display().to_string().as_str()),
        "{e}"
    );
    assert_eq!(
        std::fs::read(&files[2]).unwrap(),
        junk,
        "the refusal removed nothing"
    );
    assert!(partial(2).exists(), "the refusal removed no partial");

    // without --resume: shard 1 and the foreign shard 3 exist; shard 2 is the range
    std::fs::remove_file(&files[1]).unwrap();
    std::fs::remove_file(partial(2)).unwrap();
    let (r, _) = run_range(
        &first,
        &dir.join("set"),
        false,
        Some("2"),
        &outside,
        &mut CardLikeBackend,
    );
    assert_eq!(
        r.unwrap().files,
        vec![files[1].clone()],
        "an output outside the range is no refusal"
    );
    assert_eq!(std::fs::read(&files[2]).unwrap(), junk);
    let (r, _) = run_range(
        &first,
        &dir.join("set"),
        false,
        Some("1-2"),
        &outside,
        &mut CardLikeBackend,
    );
    let e = r.unwrap_err().to_string();
    assert!(
        e.contains(files[0].display().to_string().as_str()) && e.contains("not overwritten"),
        "{e}"
    );
    assert_eq!(
        std::fs::read(&files[1]).unwrap(),
        want[1],
        "a refusal leaves the shard it found"
    );
    let _ = std::fs::remove_dir_all(&work);
}

/// The room a range needs is the range's shards' bytes: the plan's figure is the sum of the layouts of the range,
/// which is the length of the files a range run writes, and the whole set's under no range. A failed range run removes
/// what it made and no file outside the range. Mutant (red at the figure): `out_file_bytes` summed over every
/// layout (5856 B for `--shards 2`, whose shard is 1344 B).
#[test]
fn the_range_counts_only_its_own_bytes_and_a_failure_is_clean() {
    let work = scratch("shards-room");
    let first = synth_set(&work);
    let (full, want) = whole_run(&work, &first, "full");
    let plan = |shards: Option<&str>| {
        let mut argv = vec!["--cpu", "--keep-split", "--plan"];
        argv.extend(shards.iter().flat_map(|r| ["--shards", *r]));
        let first_s = first.display().to_string();
        let out = full.join("set").display().to_string();
        argv.extend([first_s.as_str(), out.as_str(), "Q8_0"]);
        let Parsed::Run(a) = parse(argv.iter().map(|s| (*s).to_string())).unwrap() else {
            panic!("a run");
        };
        let set = Box::new(SplitSource(gguf::Split::open(&first).unwrap()));
        quantize::run::prepare_from(&a, set).unwrap().plan
    };
    let len = |i: usize| want[i].len() as u64;
    assert_eq!(plan(None).out_file_bytes, len(0) + len(1) + len(2));
    for (text, range) in [("2", 1..2), ("1-2", 0..2), ("2-3", 1..3)] {
        let p = plan(Some(text));
        assert_eq!(
            p.out_file_bytes,
            range.clone().map(len).sum::<u64>(),
            "--shards {text}: the room is the range's"
        );
        assert_eq!(p.layouts.len(), 3, "the plan keeps every shard's layout");
        assert_eq!(p.range, range);
    }

    let dir = work.join("out");
    std::fs::create_dir_all(&dir).unwrap();
    let files = outs(&dir);
    std::fs::copy(&outs(&full)[2], &files[2]).unwrap();
    let (r, _) = run_range(
        &first,
        &dir.join("set"),
        false,
        Some("1-2"),
        &["blk.1.ffn_up.weight"],
        &mut CardLikeBackend,
    );
    assert!(r.is_err(), "the run fails on the refused read");
    assert_eq!(
        listing(&dir),
        [files[2].file_name().unwrap().to_string_lossy().into_owned()],
        "only shard 3, which the run does not own, is left"
    );
    let _ = std::fs::remove_dir_all(&work);
}

/// Every refusal of `--shards` is by name: a malformed value and a missing `--keep-split` are usage errors at the
/// command line, a range past the plan's last shard one at the plan, each exit 64, and nothing is written.
/// Mutant (red at the range past the plan): the bound of `Plan::build` as `r.last > n_split + 1`, which lets
/// `--shards 4` through.
#[test]
fn the_shards_refusals_are_by_name() {
    let work = scratch("shards-refuse");
    let first = synth_set(&work);
    let base = |extra: &[&str]| -> Vec<String> {
        let mut v: Vec<String> = [
            "--cpu",
            first.to_str().unwrap(),
            work.join("out/set").to_str().unwrap(),
            "Q8_0",
        ]
        .map(String::from)
        .into();
        v.extend(extra.iter().map(|s| (*s).to_string()));
        v
    };
    for extra in [&["--shards", "1-2"][..], &["--shards"]] {
        let e = parse(base(extra)).unwrap_err();
        assert_eq!(e.status(), 64, "{extra:?}: {e}");
        assert!(e.to_string().contains("--shards"), "{extra:?}: {e}");
    }
    let e = parse(base(&["--shards", "1-2"])).unwrap_err().to_string();
    assert!(e.contains("--keep-split"), "{e}");
    for bad in ["0", "0-2", "3-2", "x", "1-", "-2", "1-2-3", "+1", ""] {
        let e = parse(base(&["--keep-split", "--shards", bad])).unwrap_err();
        assert_eq!(e.status(), 64, "{bad:?}: {e}");
        assert!(e.to_string().contains("--shards"), "{bad:?}: {e}");
    }
    std::fs::create_dir_all(work.join("out")).unwrap();
    for bad in ["4", "2-4", "4-5"] {
        let (r, _) = run_range(
            &first,
            &work.join("out/set"),
            false,
            Some(bad),
            &[],
            &mut CardLikeBackend,
        );
        let e = r.unwrap_err();
        assert_eq!(e.status(), 64, "{bad}: {e}");
        let t = e.to_string();
        assert!(
            t.contains(&format!("--shards {bad}")) && t.contains("3 output shard(s)"),
            "{t}"
        );
        assert!(listing(&work.join("out")).is_empty(), "nothing was written");
    }
    let _ = std::fs::remove_dir_all(&work);
}
