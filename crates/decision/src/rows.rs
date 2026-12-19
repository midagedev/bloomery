//! The output embedding rows the head's lexical means read, from a GGUF file.
//!
//! The rows are the output head's: the `output` tensor, else `token_embd` (the rule llama.cpp uses
//! for a tied head); a file with neither is refused by name. Each row is dequantized through
//! `crates/gguf`.

use gguf::{Split, TensorInfo};

use crate::Error;

/// The output head's tensor: its name, its shard and its header entry.
pub fn output_head(split: &Split) -> Result<(&'static str, usize, &TensorInfo), Error> {
    ["output.weight", "token_embd.weight"]
        .into_iter()
        .find_map(|n| split.find(n).map(|(shard, t)| (n, shard, t)))
        .ok_or(Error::NoOutputHead)
}

/// The output head's rows of `ids`, `[ids.len(), width]` row-major f32.
pub fn output_rows(split: &Split, ids: &[u32]) -> Result<Vec<f32>, Error> {
    let (name, shard, t) = output_head(split)?;
    let gguf = split.shard(shard).ok_or(Error::NoOutputHead)?;
    let bad = |what: String| Error::OutputHead { name, what };
    let &[width, vocab] = t.dims.as_slice() else {
        return Err(bad(format!("dims {:?} are not [width, vocab]", t.dims)));
    };
    let width = usize::try_from(width).map_err(|_| bad("the width does not fit usize".into()))?;
    // `dequant_row` leaves a tensor's `<stem>.scale` to its caller, and nothing here multiplies it.
    if !t.ty.dequants_alone() {
        return Err(bad(format!(
            "{} is not a type whose rows decode alone: it reads a tensor scale or has no decode \
             (`GgmlType::dequants_alone`)",
            t.ty
        )));
    }
    let (blck, size) =
        t.ty.blck_size()
            .zip(t.ty.type_size())
            .ok_or_else(|| bad(format!("{} has no block table", t.ty)))?;
    let blck =
        usize::try_from(blck).map_err(|_| bad("the block size does not fit usize".into()))?;
    let size = usize::try_from(size).map_err(|_| bad("the block bytes do not fit usize".into()))?;
    if blck == 0 || !width.is_multiple_of(blck) {
        return Err(bad(format!("width {width} is not whole {} blocks", t.ty)));
    }
    let row_bytes = width / blck * size;
    let data = gguf.data(t).map_err(|e| bad(e.to_string()))?;
    let mut out = vec![0f32; ids.len() * width];
    for (&id, dst) in ids.iter().zip(out.chunks_exact_mut(width)) {
        if u64::from(id) >= vocab {
            return Err(bad(format!("id {id} is past the vocabulary of {vocab}")));
        }
        let at = id as usize * row_bytes;
        let src = data
            .get(at..at + row_bytes)
            .ok_or_else(|| bad(format!("row {id} runs past the tensor's bytes")))?;
        gguf::quant::dequant_row(t.ty, src, dst).map_err(|e| bad(e.to_string()))?;
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use gguf::GgmlType;
    use gguf::write::{Layout, TensorDecl, Writer};

    use super::*;

    const WIDTH: u64 = 256;
    const VOCAB: u64 = 4;

    /// A file holding one `output.weight` of `ty`, `VOCAB` rows of `WIDTH`, every byte zero, and its path.
    fn file_of(tag: &str, ty: GgmlType) -> std::path::PathBuf {
        let (blck, size) = (
            ty.blck_size().expect("a block table"),
            ty.type_size().expect("block bytes"),
        );
        let bytes = vec![0u8; usize::try_from(WIDTH / blck * size * VOCAB).expect("a size")];
        let decl = TensorDecl {
            name: "output.weight".into(),
            dims: vec![WIDTH, VOCAB],
            type_id: ty.as_u32(),
            nbytes: bytes.len() as u64,
        };
        let dir = std::env::temp_dir().join(format!("bloomery-rows-{tag}-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("a temp dir");
        let path = dir.join("head.gguf");
        let layout = Layout::new(&[], vec![decl]).expect("a layout");
        let file = std::io::BufWriter::new(std::fs::File::create(&path).expect("the file"));
        let mut writer = Writer::new(file, layout).expect("a writer");
        writer.tensor("output.weight", &bytes).expect("a tensor");
        writer.finish().expect("a finished file");
        path
    }

    /// The label rows of a head are decoded alone, so a head type that reads a tensor scale is
    /// refused by name, not decoded unscaled; the types that decode alone read.
    /// Mutant: the check removed (NVFP4 zero rows decode and the call answers).
    #[test]
    fn the_label_rows_of_a_head_that_reads_a_tensor_scale_are_refused_by_name() {
        for ty in [GgmlType::BF16, GgmlType::Q8_0] {
            let path = file_of(&format!("{ty}"), ty);
            let split = Split::open(&path).expect("the file opens");
            let rows = output_rows(&split, &[0, 3]).expect("rows that decode alone");
            assert_eq!(rows.len(), 2 * WIDTH as usize, "{ty}");
            let _ = std::fs::remove_dir_all(path.parent().expect("the temp dir"));
        }
        let ty = GgmlType::NVFP4;
        let path = file_of("nvfp4", ty);
        let split = Split::open(&path).expect("the file opens");
        let err = output_rows(&split, &[0])
            .expect_err("an NVFP4 head")
            .to_string();
        assert!(
            err.contains("output.weight")
                && err.contains(&ty.to_string())
                && err.contains("dequants_alone"),
            "{err}"
        );
        let _ = std::fs::remove_dir_all(path.parent().expect("the temp dir"));
    }
}
