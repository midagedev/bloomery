//! The V4.1 encoder file `BLOOMERY_V41_MMPROJ` names, read host-side the way `gpu_vision`'s
//! `Encoder::load` reads it before any upload: the header (`Hparams::read`, which names on stderr a
//! key llama.cpp mainline's converter does not write), the tensor table (`tensors::check`) and the
//! patch embedding narrowed as the card takes it (`tensors::patch_weight_bf16`). No card, no
//! reference set: it says whether this crate accepts the file, not that the tower's output is right.
//!
//! `cargo test -p bloomery-vision --release --test v41_mmproj_file -- --ignored --nocapture`

use gguf::Gguf;
use vision::arch::deepseek41v::{Hparams, names, tensors};

#[test]
#[ignore = "reads the encoder file BLOOMERY_V41_MMPROJ names"]
fn hw_v41_mmproj_loads_host_side() {
    let path = std::env::var("BLOOMERY_V41_MMPROJ")
        .expect("BLOOMERY_V41_MMPROJ names the encoder file to read");
    let g = Gguf::open(&path).unwrap_or_else(|e| panic!("{path}: {e}"));
    let hp = Hparams::read(&g).unwrap_or_else(|e| panic!("{path}: {e}"));
    let named = tensors::check(
        &hp,
        g.iter_tensors()
            .map(|t| (t.name.as_str(), t.dims.as_slice(), t.ty)),
    )
    .unwrap_or_else(|e| panic!("{path}: {e}"));
    assert_eq!(named, g.tensor_count(), "{path}: every tensor named");

    let patch = names::patch_embd_weight();
    let t = g
        .find(&patch)
        .unwrap_or_else(|| panic!("{path}: no {patch}"));
    let data = g.data(t).unwrap_or_else(|e| panic!("{path}: {patch}: {e}"));
    let bits = tensors::patch_weight_bf16(t.ty, data).unwrap_or_else(|e| panic!("{path}: {e}"));
    let row = tensors::expected(&hp)
        .into_iter()
        .find(|e| e.name == patch)
        .expect("the table holds the patch embedding");
    assert_eq!(
        bits.len() as u64 * 2,
        row.bytes(),
        "{path}: the upload's bytes are the card figure's"
    );
    println!(
        "{path}: {named} tensors named, max {} tokens",
        hp.max_tokens
    );
    println!(
        "{patch}: file {} {} bytes -> {} bf16 values ({} B on the card), first bits {:04x?}",
        t.ty,
        data.len(),
        bits.len(),
        bits.len() * 2,
        &bits[..4]
    );
}
