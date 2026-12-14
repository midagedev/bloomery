//! A tensor too large to hold goes through in chunks (`Args::stream`): read, scanned, converted on the host's pool
//! and written a chunk of whole rows (whole experts of a stack) at a time, each stage on a thread of its own, so a
//! tensor takes a few chunks of memory. Over a synthetic deepseek41-headed file (a stack of three experts, a plain
//! matrix whose rows a chunk divides unevenly, a copied router) on both backend shapes (the host's pool inline, the
//! card-like one's host-ahead thread): the output is the whole path's bytes for every chunk size, no read of a
//! streamed tensor is longer than a chunk, and a bad value in a late chunk is refused as the whole path refuses it.

mod common;

use common::{Rng, SetTensor, f32_bytes, scratch, write_gguf, write_imatrix};
use gguf::Value;
use gguf::iq_quant::IqKind;
use gguf::quant::GgmlType;
use quantize::cli::{Parsed, Stream, parse};
use quantize::plan::Fate;
use quantize::source::{Source, SplitSource};
use quantize::{BackendError, Result};
use std::borrow::Cow;
use std::ops::Range;
use std::path::Path;
use std::sync::{Arc, Mutex};

const NE0: usize = 256;
/// The stack's experts and their rows, the matrix's rows, the router's rows.
const EXPERTS: usize = 3;
const PER_EXPERT: usize = 5;
const MATRIX_ROWS: usize = 7;
const ROUTER_ROWS: usize = 6;
/// An F32 row's bytes.
const ROW: u64 = NE0 as u64 * 4;

const STACK: &str = "blk.0.ffn_down_exps.weight";
const MATRIX: &str = "blk.0.attn_q_a.weight";
const ROUTER: &str = "blk.0.ffn_gate_inp.weight";

/// The card's shape for the host-ahead path: the host tensors convert on the ahead thread; the synthetic set holds
/// no IQ tensor, so the quantizing half refuses by name if it is reached.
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

/// The file's source with every read recorded; `rows` is its answer to [`Source::reads_rows`].
struct Meter {
    inner: SplitSource,
    reads: Arc<Mutex<Vec<(String, u64)>>>,
    rows: bool,
}

impl Source for Meter {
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
    fn reads_rows(&self, _name: &str) -> bool {
        self.rows
    }
    fn read(&self, name: &str, bytes: Range<u64>) -> Result<Cow<'_, [u8]>> {
        self.reads
            .lock()
            .unwrap()
            .push((name.to_string(), bytes.end - bytes.start));
        self.inner.read(name, bytes)
    }
}

/// The synthetic file and its importance matrix (one vector a expert for the stack, one for the matrix), with
/// `poison` F32 values set to NaN: `(tensor, row)` puts one in that row's first value.
fn write_set(
    work: &Path,
    poison: Option<(&str, usize)>,
) -> (std::path::PathBuf, std::path::PathBuf) {
    let mut rng = Rng(0x57ea_0001);
    let mut tensor = |name: &str, dims: &[u64]| -> SetTensor {
        let n: usize = dims.iter().product::<u64>() as usize;
        let mut v: Vec<f32> = (0..n).map(|_| 2.0 * rng.unit() - 1.0).collect();
        if let Some((t, row)) = poison
            && t == name
        {
            v[row * NE0] = f32::NAN;
        }
        (
            name.to_string(),
            dims.to_vec(),
            GgmlType::F32,
            f32_bytes(&v),
        )
    };
    let tensors = vec![
        tensor(STACK, &[NE0 as u64, PER_EXPERT as u64, EXPERTS as u64]),
        tensor(MATRIX, &[NE0 as u64, MATRIX_ROWS as u64]),
        tensor(ROUTER, &[NE0 as u64, ROUTER_ROWS as u64]),
    ];
    let kvs = vec![
        (
            gguf::GENERAL_ARCHITECTURE.to_string(),
            Value::String("deepseek41".to_string()),
        ),
        ("deepseek41.block_count".to_string(), Value::U32(43)),
        ("deepseek41.expert_count".to_string(), Value::U32(256)),
    ];
    let file = work.join("stream.gguf");
    write_gguf(&file, &kvs, &tensors);
    let mut imp = |n: usize| -> Vec<f32> { (0..n).map(|_| 0.05 + 4.0 * rng.unit()).collect() };
    let (stack_im, matrix_im) = (imp(NE0 * EXPERTS), imp(NE0));
    let im = work.join("stream.imatrix.gguf");
    write_imatrix(
        &im,
        &[
            (STACK, &stack_im, &[2.0; EXPERTS]),
            (MATRIX, &matrix_im, &[2.0]),
        ],
    );
    (file, im)
}

/// What one run gave: its output file's bytes (or its refusal), its log, the plan's text and every read of the
/// source.
struct Ran {
    render: String,
    out: std::result::Result<Vec<u8>, String>,
    log: Vec<String>,
    reads: Vec<(String, u64)>,
    fates: Vec<(String, Fate)>,
}

/// `Q3_K_M` over the set on the host with `stream` (the defaults when `None`), on the card-like backend when
/// `card_like`.
fn run(
    work: &Path,
    tag: &str,
    file: &Path,
    im: &Path,
    stream: Option<Stream>,
    card_like: bool,
) -> Ran {
    run_rows(work, tag, file, im, stream, card_like, true)
}

/// [`run`] over a source that answers `rows` to [`Source::reads_rows`].
fn run_rows(
    work: &Path,
    tag: &str,
    file: &Path,
    im: &Path,
    stream: Option<Stream>,
    card_like: bool,
    rows: bool,
) -> Ran {
    let out = work.join(format!("{tag}.out.gguf"));
    let argv = vec![
        "--cpu".to_string(),
        "--imatrix".to_string(),
        im.display().to_string(),
        file.display().to_string(),
        out.display().to_string(),
        "Q3_K_M".to_string(),
    ];
    let Parsed::Run(mut a) = parse(argv).unwrap() else {
        panic!("a run");
    };
    if let Some(s) = stream {
        a.stream = s;
    }
    let reads = Arc::new(Mutex::new(Vec::new()));
    let set = Box::new(Meter {
        inner: SplitSource(gguf::Split::open(file).unwrap()),
        reads: reads.clone(),
        rows,
    });
    let mut log = Vec::new();
    let mut fates = Vec::new();
    let mut render = String::new();
    let r = quantize::run::prepare_from(&a, set).and_then(|prep| {
        render = prep.plan.render(&a, None, 4);
        fates = prep
            .plan
            .items
            .iter()
            .map(|i| (i.name.clone(), i.fate))
            .collect();
        let mut host = quantize::host::HostBackend::new();
        let mut card = CardLikeBackend;
        let backend: &mut dyn quantize::Backend = if card_like { &mut card } else { &mut host };
        quantize::run(&a, prep, backend, &mut |l: &str| log.push(l.to_string()))
    });
    let reads = reads.lock().unwrap().clone();
    Ran {
        render,
        out: r
            .map(|_| std::fs::read(&out).unwrap())
            .map_err(|e| e.to_string()),
        log,
        reads,
        fates,
    }
}

/// The longest read of `name`'s bytes in `ran`.
fn longest(ran: &Ran, name: &str) -> u64 {
    ran.reads
        .iter()
        .filter(|(n, _)| n == name)
        .map(|r| r.1)
        .max()
        .unwrap_or_else(|| panic!("{name}: no read"))
}

/// The chunks a log says `name` went through, `None` for a tensor written whole.
fn chunks(ran: &Ran, name: &str) -> Option<usize> {
    let line = ran
        .log
        .iter()
        .find(|l| l.trim_start().starts_with(name) && l.contains(" chunks"))?;
    line.split(" in ")
        .last()?
        .split(" chunks")
        .next()?
        .trim()
        .parse()
        .ok()
}

/// A streamed tensor is the whole path's bytes: for every chunk size that cuts the stack by experts and the
/// matrix and the router by rows (a chunk of one row or expert, of three and four rows, of two experts, of a size past
/// every tensor), on the
/// host's inline path and the card-like host-ahead path, each tensor reads no more than a chunk at a time and the
/// log counts the chunks. Mutants (each red): `convert_rows` of a chunk given row 0 (the stack's importance is
/// read per expert, so its experts after the first take the first's vector); the reader reading the tensor
/// whole for each chunk (the read-size bound); `stream_rows` answering `None` always (no chunk is counted).
#[test]
fn a_streamed_tensor_is_the_whole_runs_bytes_and_reads_a_chunk_at_a_time() {
    let work = scratch("stream-bytes");
    let (file, im) = write_set(&work, None);
    let whole = run(&work, "whole", &file, &im, None, false);
    let want = whole.out.clone().expect("the whole run");
    assert!(
        chunks(&whole, STACK).is_none() && chunks(&whole, MATRIX).is_none(),
        "{:?}",
        whole.log
    );
    assert!(
        whole
            .fates
            .iter()
            .any(|(n, f)| n == ROUTER && matches!(f, Fate::Copy)),
        "the router is a copied tensor: {:?}",
        whole.fates
    );
    assert!(
        whole
            .fates
            .iter()
            .any(|(n, f)| n == MATRIX && matches!(f, Fate::Convert(_))),
        "{:?}",
        whole.fates
    );

    let rows = |n: u64| n * ROW;
    // (chunk bytes, the chunks of the stack, of the matrix, of the router): the stack is cut by whole experts
    // (a chunk smaller than one takes one), the others by rows
    #[allow(clippy::type_complexity, reason = "a table of expectations")]
    let cases: [(u64, Option<usize>, Option<usize>, Option<usize>); 5] = [
        (1, Some(3), Some(7), Some(6)),
        (rows(3), Some(3), Some(3), Some(2)),
        (rows(4), Some(3), Some(2), Some(2)),
        (rows(2 * PER_EXPERT as u64), Some(2), None, None),
        (rows(100), None, None, None),
    ];
    for (n, (chunk, stack_n, matrix_n, router_n)) in cases.into_iter().enumerate() {
        for card_like in [false, true] {
            let tag = format!("c{n}-{card_like}");
            let ran = run(
                &work,
                &tag,
                &file,
                &im,
                Some(Stream { over: 1, chunk }),
                card_like,
            );
            let got = ran.out.clone().unwrap_or_else(|e| panic!("{tag}: {e}"));
            assert!(
                got == want,
                "{tag}: chunks of {chunk} bytes: the output is not the whole path's"
            );
            // the plan says it too: the chunks of each tensor, and nothing of the sort for a tensor written whole
            for (name, n) in [(STACK, stack_n), (MATRIX, matrix_n), (ROUTER, router_n)] {
                let line = ran
                    .render
                    .lines()
                    .find(|l| l.trim_start().starts_with(name))
                    .unwrap_or_else(|| panic!("{tag}: no plan line for {name}"));
                assert_eq!(
                    line.contains(", streamed in "),
                    n.is_some(),
                    "{tag}: {line}"
                );
                if let Some(n) = n {
                    assert!(
                        line.contains(&format!(", streamed in {n} chunks of ")),
                        "{tag}: {line}"
                    );
                }
            }
            assert_eq!(chunks(&ran, STACK), stack_n, "{tag}: {:?}", ran.log);
            assert_eq!(chunks(&ran, MATRIX), matrix_n, "{tag}: {:?}", ran.log);
            assert_eq!(chunks(&ran, ROUTER), router_n, "{tag}: {:?}", ran.log);
            // a streamed tensor is never read longer than its chunk: a row at least, an expert at least for a stack
            if stack_n.is_some() {
                let experts = (chunk / rows(PER_EXPERT as u64)).max(1);
                assert!(
                    longest(&ran, STACK) <= experts * rows(PER_EXPERT as u64),
                    "{tag}: {} bytes of the stack in one read, chunks of {experts} expert(s)",
                    longest(&ran, STACK)
                );
            }
            if matrix_n.is_some() {
                assert!(
                    longest(&ran, MATRIX) <= (chunk / ROW).max(1) * ROW,
                    "{tag}: {} bytes of the matrix in one read",
                    longest(&ran, MATRIX)
                );
            }
            if router_n.is_some() {
                assert!(
                    longest(&ran, ROUTER) <= (chunk / ROW).max(1) * ROW,
                    "{tag}: {} bytes of the router in one read",
                    longest(&ran, ROUTER)
                );
            }
        }
    }
    println!(
        "streamed in chunks of 1 byte, 3 and 4 rows, 2 experts and 100 rows, both backends: the whole run's bytes: PASS"
    );
    let _ = std::fs::remove_dir_all(&work);
}

/// A value that is not finite in a late chunk is refused as the whole path refuses it, naming the same expert and
/// row, the threads end (no hang on either backend) and no output file is left.
#[test]
fn a_bad_value_in_a_late_chunk_is_refused_as_the_whole_path_refuses() {
    let work = scratch("stream-bad");
    for (tensor, row) in [(MATRIX, 5), (STACK, 11)] {
        let (file, im) = write_set(&work, Some((tensor, row)));
        let whole = run(&work, "whole", &file, &im, None, false);
        let want = whole.out.clone().expect_err("the whole path refuses a NaN");
        assert!(want.contains(tensor), "{want}");
        for card_like in [false, true] {
            let tag = format!("bad-{card_like}");
            let ran = run(
                &work,
                &tag,
                &file,
                &im,
                Some(Stream { over: 1, chunk: 1 }),
                card_like,
            );
            let got = ran
                .out
                .clone()
                .expect_err("the streamed path refuses it too");
            assert_eq!(got, want, "{tensor} row {row}, card-like {card_like}");
            assert!(
                !work.join(format!("{tag}.out.gguf")).exists(),
                "a refusal leaves no output"
            );
        }
    }
    let _ = std::fs::remove_dir_all(&work);
}

/// A source that reads no run of rows alone (`Source::reads_rows` false: its read of a part makes the whole tensor)
/// is read whole whatever the size: the plan says so for each tensor over the streaming size, the log counts no
/// chunk, and the bytes are the same.
#[test]
fn a_source_that_reads_no_rows_alone_is_read_whole() {
    let work = scratch("stream-whole");
    let (file, im) = write_set(&work, None);
    let whole = run(&work, "whole", &file, &im, None, false);
    let want = whole.out.clone().expect("the whole run");
    assert!(!whole.render.contains("read whole"), "{}", whole.render);
    let ran = run_rows(
        &work,
        "norows",
        &file,
        &im,
        Some(Stream { over: 1, chunk: 1 }),
        false,
        false,
    );
    assert!(ran.out.clone().expect("the run") == want);
    assert!(
        ran.log.iter().all(|l| !l.contains(" chunks")),
        "{:?}",
        ran.log
    );
    for name in [STACK, MATRIX, ROUTER] {
        let line = ran
            .render
            .lines()
            .find(|l| l.trim_start().starts_with(name))
            .unwrap();
        assert!(
            line.contains(", read whole: its source reads no run of rows alone"),
            "{line}"
        );
        assert_eq!(
            longest(&ran, name),
            whole_bytes(name),
            "{name} is read whole"
        );
    }
    let _ = std::fs::remove_dir_all(&work);
}

/// A tensor's F32 bytes.
fn whole_bytes(name: &str) -> u64 {
    match name {
        STACK => (EXPERTS * PER_EXPERT) as u64 * ROW,
        MATRIX => MATRIX_ROWS as u64 * ROW,
        _ => ROUTER_ROWS as u64 * ROW,
    }
}
