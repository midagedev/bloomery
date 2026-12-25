//! Opening Hy4.1-flash's DFly2.1 draft: a checkpoint folder in the released form (`config.json` and
//! the safetensors file that holds the draft's tensors, whatever its other shards are) or that file
//! by name, its folder's `config.json` beside it. The config is read and held to the target before
//! any weight file is opened ([`hf::dspark::hy4`]), so a draft named for another target is refused by
//! what differs.

use std::path::{Path, PathBuf};

use bloomery_gpu::GpuError;
use bloomery_gpu::dspark::dense::Bf16Source;
use bloomery_gpu_gates::GateError;
use hf::dspark::hy4::{self, PREFIX};
use refset::arch::draft::DsparkForm;
use safetensors::Safetensors;

const WHAT: &str = "the DFly2.1 draft";

pub use hf::dspark::hy4::Target;

/// A draft's statement and its open file.
pub struct DflyFile {
    pub d: hy4::Draft,
    pub file: PathBuf,
    st: Safetensors,
}

impl Bf16Source for DflyFile {
    fn bf16(&self, name: &str) -> Result<(&[u16], &[usize]), GpuError> {
        self.st.bf16(name).map_err(|e| GpuError::Shape {
            what: "the DFly2.1 draft's file",
            detail: e.to_string(),
        })
    }
}

/// The draft at `path` for `target`. A path of another form, a config of another target or of a form
/// the draft's layers do not have, and a file whose tensors are not the statement's are refused by
/// name.
pub fn open(path: &Path, target: &Target<'_>) -> Result<DflyFile, GateError> {
    let folder = match DsparkForm::of(path).map_err(|e| format!("{WHAT}: {e}"))? {
        DsparkForm::Folder(folder) => folder,
        DsparkForm::Gguf(file) => {
            return Err(format!(
                "{WHAT}: {} is a GGUF file; the draft is a checkpoint folder or its safetensors file",
                file.display()
            )
            .into());
        }
    };
    let config = folder.join("config.json");
    let named = |e: &dyn std::fmt::Display| format!("{WHAT}: {}: {e}", config.display());
    let text = std::fs::read_to_string(&config).map_err(|e| named(&e))?;
    let d = hy4::read(&text).map_err(|e| named(&e))?;
    hy4::fits(&d, target).map_err(|e| named(&e))?;
    let (file, st) = if path.is_file() {
        (path.to_path_buf(), opened(path)?)
    } else {
        holder(&folder)?
    };
    hy4::check(&d, &st).map_err(|e| format!("{WHAT}: {}: {e}", file.display()))?;
    let out = DflyFile { d, file, st };
    if let Some(name) = unfilled(&out)? {
        return Err(format!(
            "{WHAT}: {}: {name} holds a run of zeros at an end, as a download that made the file whole \
             and did not fill it leaves",
            out.file.display()
        )
        .into());
    }
    Ok(out)
}

/// The first of the draft's tensors whose first or last values are all zero, which no trained tensor's
/// are: at most [`ENDS`] values an end are read, so a file on a hard disk costs a seek or two a tensor.
/// A hole that reaches no tensor's end goes unseen.
fn unfilled(f: &DflyFile) -> Result<Option<String>, GateError> {
    const ENDS: usize = 2048;
    // A short tensor (a bias, the slots' scales) may hold a zero of its own.
    const SHORT: usize = 64;
    for (name, _) in hy4::tensors(&f.d) {
        let (v, _) = f.bf16(&name)?;
        let n = v.len().min(ENDS);
        let zeros = |v: &[u16]| v.iter().all(|&x| x & 0x7fff == 0);
        if v.len() >= SHORT && (zeros(&v[..n]) || zeros(&v[v.len() - n..])) {
            return Ok(Some(name));
        }
    }
    Ok(None)
}

fn opened(file: &Path) -> Result<Safetensors, GateError> {
    Safetensors::open(file).map_err(|e| format!("{WHAT}: {}: {e}", file.display()).into())
}

/// The one file of `folder` that holds the draft's tensors; none or several are refused by name.
fn holder(folder: &Path) -> Result<(PathBuf, Safetensors), GateError> {
    let mut held = Vec::new();
    for e in std::fs::read_dir(folder).map_err(|e| format!("{WHAT}: {}: {e}", folder.display()))? {
        let file = e?.path();
        if file.extension().is_some_and(|x| x == "safetensors") {
            let st = opened(&file)?;
            if st.names().any(|n| n.starts_with(PREFIX)) {
                held.push((file, st));
            }
        }
    }
    match held.pop() {
        Some(one) if held.is_empty() => Ok(one),
        last => Err(format!(
            "{WHAT}: {} files of {} hold `{PREFIX}` tensors; the draft is one file",
            held.len() + usize::from(last.is_some()),
            folder.display()
        )
        .into()),
    }
}
