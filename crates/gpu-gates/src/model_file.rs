//! The model file a gate or a server opens, named on its command line: `-m PATH` (or another
//! spelling the binary gives the path flag) or, in a build with the `hf` feature, `--hf
//! <repo>[:<quant>]`, fetched into the cache ([`fetch`]). A server takes the flags out of its
//! arguments (`take`) before anything else parses them, and the path it resolves is the process's
//! model file ([`set_model_file`]), which [`crate::ref_model_path`] reads before the gates'
//! `$BLOOMERY_REF_MODEL` ([`reference`]; `bloomery-serve` reads none of it, [`ignore_reference`]).
//! The `hf` feature adds what fetches: the rules of a model named twice
//! (`hf::source`'s), a decision model's head from the repo a `--hf` repo's model card says it
//! quantizes (`quantized_from`), a family's MTP draft fetched beside a set only when its
//! architecture's rule says the set can run that file, and a seat's image projector under `--hf`
//! (`hf_projector`), the repo's own beside the model. A `--hf` repo that holds a safetensors
//! checkpoint and no GGUF set resolves to the checkpoint's folder only for a caller that can
//! open checkpoints; other callers refuse it before fetching its files.

use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use gguf::Split;

use crate::GateError;

#[cfg(feature = "hf")]
mod fetch;
#[cfg(feature = "hf")]
pub use fetch::{
    cache_root, fetch_exact, hf_projector, hf_repo, keep_listing, name, on_transfer, pin_revision,
    quantized_from, repo_architecture, resolve, sentence_prompts, take,
};
#[cfg(feature = "hf")]
pub mod pick;

/// The refusal when nothing names the model.
pub const NONE: &str = "no model file: pass -m PATH (the first shard, or a checkpoint folder) \
                               or --hf <repo>[:<quant>], or set BLOOMERY_REF_MODEL";

/// The refusal when nothing names the model of a process that reads no `$BLOOMERY_REF_MODEL`
/// ([`ignore_reference`]): the server's, whose model is its command line's.
pub const NONE_FLAGS: &str = "no model file: pass -m PATH (the first shard, or a checkpoint folder), \
                              --hf <repo>[:<quant>], or --model NAME for a catalog model";

/// Set once by a process whose model is its command line's alone: it reads no `$BLOOMERY_REF_MODEL`.
static REFERENCE_IGNORED: OnceLock<()> = OnceLock::new();

/// This process reads no model from `$BLOOMERY_REF_MODEL`, the gates' variable, from now on:
/// `bloomery-serve` names its model by `-m`, `--hf` or `--model` (or llama-server's `LLAMA_ARG_MODEL`
/// and `LLAMA_ARG_HF_REPO`), so a variable a test harness exports into every command (`tools/box.sh`)
/// is no second naming and no fallback. The stand-alone seat binaries (`bloomery-serve-ds41`,
/// `-qwen38`) have no model flag and keep the variable.
pub fn ignore_reference() {
    let _ = REFERENCE_IGNORED.set(());
}

/// `$BLOOMERY_REF_MODEL` as this process reads it: the gates' variable, `None` where it is unset or
/// empty, and `None` for a process that [`ignore_reference`]s it.
#[must_use]
pub fn reference() -> Option<std::ffi::OsString> {
    reference_of(
        REFERENCE_IGNORED.get().is_some(),
        std::env::var_os("BLOOMERY_REF_MODEL"),
    )
}

/// [`reference`] over its two inputs: whether the process ignores the variable, and its value.
fn reference_of(ignored: bool, value: Option<std::ffi::OsString>) -> Option<std::ffi::OsString> {
    value.filter(|v| !ignored && !v.is_empty())
}

/// The refusal for a process whose model nothing names: [`NONE_FLAGS`] where the process ignores
/// `$BLOOMERY_REF_MODEL`, else [`NONE`].
#[must_use]
pub fn none() -> &'static str {
    if REFERENCE_IGNORED.get().is_some() {
        NONE_FLAGS
    } else {
        NONE
    }
}

/// A checkpoint folder as read ([`open_folder`]) and the part source its load reads card tensors
/// through, named here so a seat reaches the folder reader through this crate's `checkpoint` feature.
#[cfg(feature = "checkpoint")]
pub use model_hf::{folder::Opened as Folder, part::Checkpoint};

#[cfg(feature = "checkpoint")]
static KEPT: std::sync::Mutex<Option<(PathBuf, model_hf::folder::Opened)>> =
    std::sync::Mutex::new(None);

/// The folder at `path`, reusing the open whose header selected its server seat.
#[cfg(feature = "checkpoint")]
pub fn open_folder(path: &Path) -> Result<model_hf::folder::Opened, GateError> {
    let kept = KEPT
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .take();
    match kept {
        Some((p, opened)) if p == path => Ok(opened),
        _ => read_folder(path),
    }
}

/// Whether this build's card runs FP8 products, which a folder's FP8 matrices are then kept for.
#[cfg(all(feature = "hf", feature = "gpu"))]
const FP8: bool = bloomery_gpu::NATIVE_FP4;
#[cfg(all(feature = "hf", not(feature = "gpu")))]
const FP8: bool = false;

/// What a load on this build's card asks of a folder's map: the FP8 matrices kept where it runs
/// their products, and the matrices of a decode step in six-bit words as `mxfp6` says
/// (`BLOOMERY_MXFP6` as set), unset where it runs their tile.
#[cfg(feature = "hf")]
#[must_use]
pub fn ask(mxfp6: Option<bool>) -> model_hf::folder::Ask {
    model_hf::folder::Ask {
        q8: false,
        fp8: FP8,
        six: mxfp6.unwrap_or(FP8),
    }
}

/// Whether a load of tensors of `types` holds the matrices of a decode step in six-bit words ([`ask`]).
#[cfg(feature = "hf")]
#[must_use]
pub fn six_held(types: impl IntoIterator<Item = gguf::GgmlType>) -> bool {
    types.into_iter().any(|t| t == gguf::GgmlType::MXFP6)
}

/// The line a Mistral 5 start says of those words: the ones held (`six`, [`six_held`]) and why, from a checkpoint folder or
/// (`folder` false) a `.gguf`, with `BLOOMERY_MXFP6` as set; a lever that changed nothing is named.
#[cfg(feature = "hf")]
#[must_use]
pub fn step_words_line(six: bool, folder: bool, mxfp6: Option<bool>) -> String {
    let lever = bloomery_levers::MXFP6;
    let why = match (folder, mxfp6) {
        (false, None) => IN_A_FILE.to_owned(),
        (false, Some(set)) => not_applied(set, IN_A_FILE),
        (true, Some(set)) if set == six => format!("{lever}={}", word(set)),
        (true, Some(set)) => not_applied(set, NO_SECTION),
        (true, None) if six => {
            format!(
                "the default where this build's card has the FP8 tile; {lever}=off holds eight-bit ones"
            )
        }
        (true, None) if ask(None).six => NO_SECTION.to_owned(),
        (true, None) => {
            format!(
                "the default where this build's card has no FP8 tile; {lever}=on holds six-bit ones"
            )
        }
    };
    let held = match (six, folder) {
        (true, _) => "six-bit words (MXFP6)",
        (false, true) => "eight-bit words (MXFP8)",
        (false, false) => "the words of the file",
    };
    format!("the matrices of a decode step are held in {held}: {why}")
}

/// Why `BLOOMERY_MXFP6` changes nothing of a `.gguf`.
#[cfg(feature = "hf")]
const IN_A_FILE: &str = "a .gguf's words are the file's own";

/// Why a folder's matrices stay eight-bit where six were asked (`model_hf::arch::mistral5`'s `for_six`).
#[cfg(feature = "hf")]
const NO_SECTION: &str = "this folder's params have no `quantization` section";

#[cfg(feature = "hf")]
fn word(set: bool) -> &'static str {
    if set { "on" } else { "off" }
}

/// What a start says of `BLOOMERY_MXFP6` where the load's words do not follow it.
#[cfg(feature = "hf")]
#[must_use]
pub fn not_applied(set: bool, why: &str) -> String {
    format!(
        "{}={} is not applied: {why}",
        bloomery_levers::MXFP6,
        word(set)
    )
}

#[cfg(feature = "checkpoint")]
fn read_folder(path: &Path) -> Result<model_hf::folder::Opened, GateError> {
    let ask = ask(bloomery_levers::Levers::from_env()?.mxfp6());
    model_hf::folder::open_for(path, ask)
        .map_err(|e| format!("checkpoint folder {}: {e}", path.display()).into())
}

/// `f` of the folder at `path`, which is kept for the next read of it.
#[cfg(feature = "checkpoint")]
fn with_folder<R>(
    path: &Path,
    f: impl FnOnce(&model_hf::folder::Opened) -> R,
) -> Result<R, GateError> {
    let mut kept = KEPT
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let opened = match kept.take() {
        Some((p, opened)) if p == path => opened,
        _ => read_folder(path)?,
    };
    let result = f(&opened);
    *kept = Some((path.to_path_buf(), opened));
    Ok(result)
}

/// The Engram file `--ple` names in the server arguments `args` becomes this process's
/// ([`gguf::engram::name_companion`]). A server calls it once its arguments are checked and before
/// it opens a model file: the header that picks the seat is opened with its companion.
pub fn name_engram(args: &[String]) -> Result<(), GateError> {
    for path in engram_files(args)? {
        gguf::engram::name_companion(path)?;
    }
    Ok(())
}

/// The files `--ple` names in the server arguments `args`, another flag's value never read as one.
fn engram_files(args: &[String]) -> Result<Vec<&Path>, GateError> {
    crate::llama_launch::serve_args(args)
        .filter(|(flag, _)| *flag == gguf::engram::COMPANION_FLAG)
        .map(|(flag, value)| match value {
            Some(v) => Ok(Path::new(v)),
            None => Err(format!("{flag} needs a value").into()),
        })
        .collect()
}

/// `f` of the model's header, keeping a checkpoint folder for its seat's open.
pub fn with_header<R>(path: &Path, f: impl FnOnce(&Split) -> R) -> Result<R, GateError> {
    #[cfg(feature = "checkpoint")]
    if path.is_dir() {
        return with_folder(path, |opened| f(&opened.header));
    }
    header(path).map(|header| f(&header))
}

/// `f` of the model's header and its tokenizer: a GGUF file's, read from its metadata, or a
/// checkpoint folder's, which is kept for its seat's open.
#[cfg(all(feature = "deepseek41", feature = "clef"))]
pub fn with_tokenizer<R>(
    path: &Path,
    f: impl FnOnce(&Split, &tokenizer::Tokenizer) -> R,
) -> Result<R, GateError> {
    #[cfg(feature = "checkpoint")]
    if path.is_dir() {
        return with_folder(path, |opened| f(&opened.header, &opened.tokenizer));
    }
    let header = header(path)?;
    Ok(f(&header, &tokenizer::Tokenizer::from_gguf(path)?))
}

/// The header of the model at `path`, which a server seats it by and `-ngl N` is compared with:
/// its GGUF split's first shard, or a checkpoint folder's when `path` is a directory, which the
/// map its config names reads (`model_hf::folder::open`), so the seat is chosen from the header's
/// `general.architecture` as a split's is.
pub fn header(path: &Path) -> Result<Split, GateError> {
    if path.is_dir() {
        return folder_header(path);
    }
    Split::open(path).map_err(|e| format!("open {}: {e}", path.display()).into())
}

/// The header of the checkpoint folder `path`.
#[cfg(feature = "checkpoint")]
fn folder_header(path: &Path) -> Result<Split, GateError> {
    read_folder(path).map(|f| f.header)
}

/// A checkpoint folder in a build without the `checkpoint` feature, refused by name.
#[cfg(not(feature = "checkpoint"))]
fn folder_header(path: &Path) -> Result<Split, GateError> {
    Err(format!(
        "{} is a directory: a checkpoint folder is opened by a build with the checkpoint feature",
        path.display()
    )
    .into())
}

/// A present decision marker is a string; malformed metadata is not an absent head.
pub fn decision_type<'a>(
    key: &str,
    value: Option<&'a gguf::Value>,
) -> Result<Option<&'a str>, GateError> {
    value
        .map(|value| {
            value
                .as_str()
                .ok_or_else(|| format!("{key}: expected a string").into())
        })
        .transpose()
}

/// The refusal a generative seat gives a file that declares a decision type: a decision model is
/// the decide seat's, whatever trunk it shares with a generative family. A marker that is not a
/// string is `decision_type`'s error.
pub fn refuse_decision_model(file: &Split) -> Result<(), GateError> {
    let key = file.arch_key("decision.type");
    match decision_type(&key, file.value(&key))? {
        None => Ok(()),
        Some(kind) => Err(format!(
            "a {} file declares {key} = {kind}: a decision model is the decide seat's, not generation",
            file.architecture().unwrap_or("<missing>"),
        )
        .into()),
    }
}

/// The model file a server named on its command line, set once.
static MODEL_FILE: OnceLock<PathBuf> = OnceLock::new();

/// The process's model file is `path` from now on; a second call is
/// refused by name.
pub fn set_model_file(path: PathBuf) -> Result<(), GateError> {
    let shown = path.display().to_string();
    MODEL_FILE.set(path).map_err(|_| {
        format!(
            "the model file is set already ({}), and a second set names {shown}",
            MODEL_FILE
                .get()
                .map_or_else(String::new, |p| p.display().to_string())
        )
        .into()
    })
}

/// The model file a server set, if one.
#[must_use]
pub fn model_file() -> Option<&'static PathBuf> {
    MODEL_FILE.get()
}

/// The `--hf` repo the process's model file came from; no build without the `hf` feature has one.
#[cfg(not(feature = "hf"))]
#[must_use]
pub fn hf_repo() -> Option<&'static str> {
    None
}

/// The image projector the `--hf` repo holds beside the process's model file; `None` in a build
/// without the `hf` feature, whose model file is always named by path.
#[cfg(not(feature = "hf"))]
pub fn hf_projector() -> Result<Option<PathBuf>, GateError> {
    Ok(None)
}

/// A header of architecture `arch` with `keys` beside it, written to `path` and opened: the files
/// the decision-marker tests read.
#[cfg(test)]
pub(crate) fn test_header(
    path: &std::path::Path,
    arch: &str,
    keys: Vec<(String, gguf::Value)>,
) -> Split {
    let mut all = vec![(
        gguf::GENERAL_ARCHITECTURE.to_owned(),
        gguf::Value::String(arch.into()),
    )];
    all.extend(keys);
    let file = std::fs::File::create_new(path).unwrap();
    let layout = gguf::write::Layout::new(&all, Vec::new()).unwrap();
    gguf::write::Writer::new(file, layout)
        .and_then(gguf::write::Writer::finish)
        .unwrap();
    Split::open(path).unwrap()
}

#[cfg(test)]
mod tests {
    use super::{
        NONE, NONE_FLAGS, Split, decision_type, engram_files, header, reference_of,
        refuse_decision_model, test_header,
    };

    #[test]
    fn a_servers_engram_files_are_the_values_of_ple() {
        let files = |line: &str| {
            let args: Vec<String> = line.split_whitespace().map(str::to_owned).collect();
            engram_files(&args)
                .map(|v| {
                    v.iter()
                        .map(|p| p.display().to_string())
                        .collect::<Vec<_>>()
                })
                .map_err(|e| e.to_string())
        };
        assert_eq!(files("--ctx 4096 --plan"), Ok(vec![]));
        assert_eq!(
            files("--plan --ple a.gguf --port 0 --ple b.gguf"),
            Ok(vec!["a.gguf".to_owned(), "b.gguf".to_owned()])
        );
        assert_eq!(files("--alias --ple --port 0"), Ok(vec![]));
        assert_eq!(
            files("--port 0 --ple"),
            Err("--ple needs a value".to_owned())
        );
    }

    use gguf::Value;

    /// A header of architecture `fixture` with the optional `fixture.decision.type` marker.
    fn marked_header(path: &std::path::Path, marker: Option<Value>) -> Split {
        let keys = marker
            .map(|m| vec![("fixture.decision.type".to_owned(), m)])
            .unwrap_or_default();
        test_header(path, "fixture", keys)
    }

    /// The words line says which words are held and whose choice they are, and names a `BLOOMERY_MXFP6` that changed nothing:
    /// `on` for a folder with no `quantization` section, either word for a `.gguf`. Mutant: a set lever read as followed.
    #[cfg(feature = "hf")]
    #[test]
    fn a_words_lever_that_changed_nothing_is_named() {
        use super::{ask, step_words_line};
        for (six, set) in [(true, "on"), (false, "off")] {
            let line = step_words_line(six, true, Some(six));
            assert!(
                line.contains(if six { "six-bit" } else { "eight-bit" }),
                "{line}"
            );
            assert!(line.ends_with(&format!("BLOOMERY_MXFP6={set}")), "{line}");
        }
        let flash = step_words_line(false, true, Some(true));
        assert!(
            flash
                .contains("eight-bit words (MXFP8): BLOOMERY_MXFP6=on is not applied: this folder"),
            "{flash}"
        );
        for set in [true, false] {
            let file = step_words_line(false, false, Some(set));
            assert!(file.contains(" is not applied: a .gguf's words"), "{file}");
        }
        for (six, folder) in [(ask(None).six, true), (false, true), (false, false)] {
            let line = step_words_line(six, folder, None);
            assert!(!line.contains("not applied"), "{line}");
        }
    }

    /// A path that is no model file is refused naming it, and a directory is a checkpoint folder:
    /// a build without the `checkpoint` feature refuses it by that name instead of failing to
    /// open it as a GGUF file, which `-ngl N` read as the file's layer count before.
    #[test]
    fn a_header_is_a_file_or_a_checkpoint_folder() {
        let e = match header(std::path::Path::new("/no/such/model.gguf")) {
            Ok(_) => panic!("no such file opened"),
            Err(e) => e.to_string(),
        };
        assert!(e.starts_with("open /no/such/model.gguf: "), "{e}");
        #[cfg(not(feature = "checkpoint"))]
        {
            let dir = std::env::temp_dir();
            let e = match header(&dir) {
                Ok(_) => panic!("a directory opened as a model file"),
                Err(e) => e.to_string(),
            };
            assert_eq!(
                e,
                format!(
                    "{} is a directory: a checkpoint folder is opened by a build with the \
                     checkpoint feature",
                    dir.display()
                )
            );
        }
    }

    #[test]
    fn decision_header_distinguishes_absent_string_and_malformed_markers() {
        let cases = [
            (None, Ok(None)),
            (Some(Value::String("clef".into())), Ok(Some("clef"))),
            (Some(Value::String(String::new())), Ok(Some(""))),
            (
                Some(Value::U32(1)),
                Err("fixture.decision.type: expected a string"),
            ),
        ];
        for (index, (marker, expected)) in cases.into_iter().enumerate() {
            let path = std::env::temp_dir().join(format!(
                "bloomery-decision-header-{}-{index}.gguf",
                std::process::id()
            ));
            let split = marked_header(&path, marker);
            let key = split.arch_key("decision.type");
            match expected {
                Ok(value) => assert_eq!(decision_type(&key, split.value(&key)).unwrap(), value),
                Err(error) => assert_eq!(
                    decision_type(&key, split.value(&key))
                        .unwrap_err()
                        .to_string(),
                    error
                ),
            }
            drop(split);
            std::fs::remove_file(path).unwrap();
        }
    }

    #[test]
    fn a_declared_decision_type_is_refused_by_name_and_no_marker_passes() {
        let cases = [
            (None, Ok(())),
            (
                Some(Value::String("lev".into())),
                Err(
                    "a fixture file declares fixture.decision.type = lev: a decision model is the decide seat's, not generation",
                ),
            ),
            (
                Some(Value::U32(1)),
                Err("fixture.decision.type: expected a string"),
            ),
        ];
        for (index, (marker, expected)) in cases.into_iter().enumerate() {
            let path = std::env::temp_dir().join(format!(
                "bloomery-decision-refuse-{}-{index}.gguf",
                std::process::id()
            ));
            let split = marked_header(&path, marker);
            let got = refuse_decision_model(&split).map_err(|e| e.to_string());
            assert_eq!(got, expected.map_err(str::to_owned));
            drop(split);
            std::fs::remove_file(path).unwrap();
        }
    }
    /// The gates' variable is read as set and non-empty by a gate, and by a process that ignores it
    /// ([`super::ignore_reference`], the server's) as no model; the refusal of a start that names
    /// none sends a gate to the variable and a server to its flags.
    #[test]
    fn a_server_reads_none_of_the_gates_variable() {
        use std::ffi::OsString;
        let set = || Some(OsString::from("/m/x.gguf"));
        assert_eq!(reference_of(false, set()), set());
        assert_eq!(reference_of(true, set()), None);
        assert_eq!(reference_of(false, Some(OsString::new())), None);
        assert_eq!(reference_of(false, None), None);
        assert!(NONE.contains("BLOOMERY_REF_MODEL"));
        assert!(
            !NONE_FLAGS.contains("BLOOMERY_REF_MODEL") && NONE_FLAGS.starts_with("no model file")
        );
    }
}
