//! The writer of a Mistral 5 checkpoint folder as one GGUF file (`generate_mistral5 --write-split`, and the
//! `gate_mistral5_stream` gate's cut): each tensor a folder file holds whole copied as stored, each other the part
//! source's bytes, a routed stack the folder holds in place (`MXFP4_ROWS` planes) written as the blocks the source
//! makes of it (ggml's MXFP4).

/// Whether a tensor the header states as `header` is written as the part source's `made` type: the same type,
/// or the planes a folder holds in place (`MXFP4_ROWS`) as the blocks the source makes of them.
fn written_as(header: gguf::GgmlType, made: gguf::GgmlType) -> bool {
    header == made || (header == gguf::GgmlType::MXFP4_ROWS && made == gguf::GgmlType::MXFP4)
}

/// The folder's header and part source written to `out` as one GGUF file (`--write-split`).
pub fn write_split(
    header: &gguf::Split,
    source: &model_hf::part::Checkpoint,
    out: &std::path::Path,
    keep: &dyn Fn(&str) -> bool,
) -> Result<(), bloomery_gpu_gates::GateError> {
    use gguf::write::{Layout, TensorDecl, Writer};
    use model::part::{Source, Take};
    use std::collections::HashMap;

    let t = std::time::Instant::now();
    let stored = |name: &str| matches!(header.place(name), Some(gguf::Place::File { .. }));
    let tensors: Vec<gguf::TensorInfo> = header
        .iter_tensors()
        .map(|(_, t)| t.clone())
        .filter(|t| keep(&t.name))
        .collect();
    let planned = source
        .plan(|name, _, _| {
            Ok::<_, String>(if stored(name) || !keep(name) {
                Take::Skip
            } else {
                Take::Whole
            })
        })
        .map_err(|e| format!("--write-split: the part source's plan: {e}"))?;
    let mut made: HashMap<String, model::part::Planned> = planned
        .into_iter()
        .map(|p| (p.info.name.clone(), p))
        .collect();
    for t in tensors.iter().filter(|t| !stored(&t.name)) {
        let Some(p) = made.get(&t.name) else {
            return Err(format!(
                "--write-split: {} is held by no folder file whole and the part source makes none",
                t.name
            )
            .into());
        };
        if !written_as(t.ty, p.info.ty) || p.info.dims != t.dims || p.info.nbytes != t.nbytes {
            return Err(format!(
                "--write-split: {}: the header states {} {:?} ({} B), the source makes {} {:?} \
                 ({} B)",
                t.name, t.ty, t.dims, t.nbytes, p.info.ty, p.info.dims, p.info.nbytes
            )
            .into());
        }
    }
    let kvs: Vec<(String, gguf::Value)> = header
        .keys()
        .iter()
        .filter(|(k, _)| !k.starts_with("split."))
        .cloned()
        .collect();
    let decls = tensors
        .iter()
        .map(|t| TensorDecl {
            name: t.name.clone(),
            dims: t.dims.clone(),
            type_id: made.get(&t.name).map_or(t.ty, |p| p.info.ty).file_id(),
            nbytes: t.nbytes,
        })
        .collect();
    let layout = Layout::new(&kvs, decls).map_err(|e| format!("--write-split: {e}"))?;
    let file = std::fs::File::create(out).map_err(|e| format!("{}: {e}", out.display()))?;
    let mut w = Writer::new(std::io::BufWriter::with_capacity(8 << 20, file), layout)
        .map_err(|e| format!("--write-split: {e}"))?;
    let (mut copied, mut wrote_made) = (0u64, 0u64);
    for t in &tensors {
        if stored(&t.name) {
            let bytes = header
                .data(&t.name)
                .map_err(|e| format!("--write-split: {}: {e}", t.name))?;
            w.tensor(&t.name, bytes)
                .map_err(|e| format!("--write-split: {}: {e}", t.name))?;
            copied += t.nbytes;
            continue;
        }
        let p = made.remove(&t.name).expect("checked above");
        let part = source
            .read(&p)
            .map_err(|e| format!("--write-split: {}: {e}", t.name))?;
        if part.scale.is_some() {
            return Err(format!(
                "--write-split: {} carries tensor scales, which one GGUF tensor does not hold",
                t.name
            )
            .into());
        }
        w.tensor_parts(&t.name, part.spans())
            .map_err(|e| format!("--write-split: {}: {e}", t.name))?;
        wrote_made += t.nbytes;
    }
    let out_file = w.finish().map_err(|e| format!("--write-split: {e}"))?;
    out_file
        .into_inner()
        .map_err(|e| format!("--write-split: flush: {e}"))?
        .sync_all()
        .map_err(|e| format!("--write-split: sync: {e}"))?;
    println!(
        "wrote {}: {} tensors, {copied} B copied as stored, {wrote_made} B made by the part \
         source, {} keys, in {:.1} s",
        out.display(),
        tensors.len(),
        kvs.len(),
        t.elapsed().as_secs_f64()
    );
    Ok(())
}
