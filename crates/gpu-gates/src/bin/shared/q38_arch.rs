//! The one piece of `q38_fixture` that reads the Qwen3.8 family's layer kinds off the file's
//! description. It sits beside the gates that read it; the library module keeps the family-free
//! formulas and the tier helpers.

use bloomery_gpu_gates::GateError;
use bloomery_gpu_gates::q38_fixture::{ByName, Folds, Head, Shape};
use gguf::{GgmlType, Split};
use model::arch::models::{Extra, Mixer, ModelSpec, NgramRule};
use model::placement::kernels::{self, DownAct, DownEntry, GateUpEntry, HeadEntry, SiteAct};

/// The shape of a file's description: its layers, the attention layers among them, the PLE
/// site's layer and the image id the site hashes.
fn layers_of(spec: &ModelSpec) -> Result<Shape, GateError> {
    let attention: Vec<usize> = spec
        .layers
        .iter()
        .enumerate()
        .filter(|(_, l)| matches!(l.mixer, Mixer::Gqa(_)))
        .map(|(layer, _)| layer)
        .collect();
    if attention.is_empty() {
        return Err("the description holds no attention layer".into());
    }
    let ple_layer = spec
        .layers
        .iter()
        .position(|l| l.extras.contains(&Extra::Ple));
    let image = spec.engram.and_then(|e| match e.rule {
        NgramRule::Ple { image, .. } => image,
        NgramRule::Engram | NgramRule::EngramMasked => None,
    });
    Shape::from_layers(spec.layers.len(), attention, ple_layer, image)
}

/// The shape of `file`: the layers its description names (the attention layers among them, the
/// PLE site's layer and the image id the site hashes), with the head and the dense sites counted
/// by its tensor types, read from its header. A K-quant `output` plane the common head reads
/// ([`kernels::head`]) quantizes its input rows to q8_1 first, and a Q5_K one, whose gemv writes
/// token-major, copies its logits into the argmax's layout past one row; each dense site that
/// reads q8_1 rows adds launches too ([`dense_launches`]), and the forms that run several
/// launches as one save some ([`folded_launches`]).
///
/// # Errors
/// A file with no layer or no attention layer, or a PLE site past the layers.
pub fn shape_of(spec: &ModelSpec, file: &Split) -> Result<Shape, GateError> {
    let entry = file
        .find("output.weight")
        .and_then(|(_, t)| kernels::head(t.ty));
    let head = Head {
        quantizes: matches!(
            entry,
            Some(HeadEntry::Q6k | HeadEntry::Q5k | HeadEntry::Q4k)
        ),
        copies_rows: matches!(entry, Some(HeadEntry::Q5k)),
    };
    let shape = layers_of(spec)?.with_head(head);
    let by_name = dense_launches(&shape, file);
    let folds = folded_launches(&shape, file);
    Ok(shape.with_by_name(by_name).with_folds(folds))
}

/// The launches the file's forms save, from its header's types and widths by the rules the
/// engine's plan follows. A mix after a combine or an init (every one but the first of a PLE site's
/// layer past layer 0, whose combine is the site's) enters in one launch where its down and up are
/// Q8_0 over four streams of 2,048 values and a rank of 256; a walk's entries are even, so an odd
/// count takes the head's mix in or, where that one has no entry, one out; a selecting layer's q, k
/// and v (Q8_0) and its indexer's key and query (BF16) are one launch where all read rows of one
/// width, a multiple of 256; elsewhere the BF16 ones are, k and v among them where all four are; the
/// routed down of Q5_K, Q6_K, Q2_K or i-quant super-block rows of 512 values runs the slots' sum and
/// the shared add, and the Q4_K or Q5_K gate·up before it an F32 router's selection. Before a raw
/// one, an i-quant gate·up over rows of 2,048 values reads the router's ids and quantizes its own
/// rows.
#[must_use]
fn folded_launches(shape: &Shape, file: &Split) -> Folds {
    use model::arch::qwen35moe::names as n;
    let info = |name: &str| file.find(name).map(|(_, t)| t);
    let width = |name: &str, ty: GgmlType| {
        info(name)
            .filter(|t| t.ty == ty)
            .and_then(|t| t.dims.first().copied())
    };
    let enters = |down: &str, up: &str| {
        width(down, GgmlType::Q8_0) == Some(4 * 2048) && width(up, GgmlType::Q8_0) == Some(256)
    };
    // A layer's down is a tensor of its own, or the first rows of the one it shares with the inject.
    let down_of = |l: usize, sub: n::Sub| match info(&n::hc_down(l, sub)) {
        Some(_) => n::hc_down(l, sub),
        None => n::hc_down_inject(l, sub),
    };
    let mut folds = Folds::default();
    for l in 0..shape.n_layer {
        let mix = |sub: n::Sub| enters(&down_of(l, sub), &n::hc_up(l, sub));
        let plain = l > 0 && shape.ple_layer == Some(l);
        folds.enters += usize::from(!plain && mix(n::Sub::Attn));
        folds.enters += usize::from(mix(n::Sub::Ffn));
        if shape.qsa.contains(&l) {
            let k = width(&n::attn_q(l), GgmlType::Q8_0);
            let coded = [n::attn_k(l), n::attn_v(l)];
            let wide = [n::indexer_k_proj(l), n::indexer_q_proj(l)];
            let one = k.is_some_and(|k| k > 0 && k.is_multiple_of(256))
                && coded.iter().all(|s| width(s, GgmlType::Q8_0) == k)
                && wide.iter().all(|s| width(s, GgmlType::BF16) == k);
            let bf16 = |s: &[String]| {
                let k = width(&s[0], GgmlType::BF16);
                k.is_some_and(|k| k > 0 && k.is_multiple_of(256))
                    && s.iter().all(|s| width(s, GgmlType::BF16) == k)
            };
            let saves = match (bf16(&wide), bf16(&coded)) {
                (true, true)
                    if width(&coded[0], GgmlType::BF16) == width(&wide[0], GgmlType::BF16) =>
                {
                    3
                }
                (true, _) => 1,
                (false, _) => 0,
            };
            folds.wide += saves;
            folds.joined += (4 - saves) * usize::from(one);
        }
        let joins = info(&n::ffn_down_exps(l)).is_some_and(|t| {
            t.dims.first() == Some(&512)
                && matches!(
                    kernels::down(t.ty),
                    Some((
                        DownEntry::Q5k
                            | DownEntry::Q6k
                            | DownEntry::Q2k
                            | DownEntry::Iq1s
                            | DownEntry::Iq1m
                            | DownEntry::Iq2xxs
                            | DownEntry::Iq2xs
                            | DownEntry::Iq2s
                            | DownEntry::Iq3xxs
                            | DownEntry::Iq3s
                            | DownEntry::Iq4xs,
                        DownAct::Q8Act
                    ))
                )
        });
        if joins {
            folds.downs.push(l);
            let gate_up = info(&n::ffn_up_exps(l)).and_then(|t| kernels::gate_up(t.ty));
            if matches!(gate_up, Some(GateUpEntry::Q4k | GateUpEntry::Q5k))
                && info(&n::ffn_gate_inp(l)).is_some_and(|t| t.ty == GgmlType::F32)
            {
                folds.routes.push(l);
            }
            let raw = info(&n::ffn_down_exps(l)).is_some_and(|t| {
                !matches!(
                    kernels::down(t.ty),
                    Some((DownEntry::Q5k | DownEntry::Q6k, _))
                )
            });
            let wide = info(&n::ffn_up_exps(l)).is_some_and(|t| t.dims.first() == Some(&2048));
            if raw
                && wide
                && matches!(
                    gate_up,
                    Some(
                        GateUpEntry::Iq1s
                            | GateUpEntry::Iq1m
                            | GateUpEntry::Iq2xxs
                            | GateUpEntry::Iq2xs
                            | GateUpEntry::Iq2s
                            | GateUpEntry::Iq3xxs
                            | GateUpEntry::Iq3s
                            | GateUpEntry::Iq4xs
                    )
                )
            {
                folds.fused.push(l);
            }
        }
    }
    if !folds.enters.is_multiple_of(2) {
        if enters(&n::output_hc_down(), &n::output_hc_up()) {
            folds.enters += 1;
        } else {
            folds.enters -= 1;
        }
    }
    folds
}

/// The extra launches of the file's dense sites over what a site of f32 rows makes, from its
/// header's types by the rule the engine's walks follow: a type whose dense entry reads q8_1
/// rows (the K-quants, NVFP4) quantizes its input first, and past one row Q3_K, whose gemv is
/// row-major, copies the result token-major; Q4_K and Q6_K read two to four rows side by side and
/// write token-major, and copy at more or on an integrated device. The sites are the delta layer's
/// q·k·v, z and output, the selecting layer's q, k, v, output and the indexer's key and query,
/// every layer's shared expert and the PLE site's key and value; the joined β·α stack and the
/// router read f32 rows.
#[must_use]
fn dense_launches(shape: &Shape, file: &Split) -> ByName {
    use model::arch::qwen35moe::names as n;
    let site = |name: &str| -> ByName {
        let q8_1 = |t: GgmlType| kernels::dense(t).is_some_and(|e| e.reads() == SiteAct::Q8x128);
        match file.find(name).map(|(_, t)| t.ty) {
            Some(t) if q8_1(t) => ByName {
                one: 1,
                rows: 1 + usize::from(t == GgmlType::Q3_K),
                copies: usize::from(matches!(t, GgmlType::Q4_K | GgmlType::Q6_K)),
            },
            _ => ByName::default(),
        }
    };
    let mut by = ByName::default();
    for l in 0..shape.n_layer {
        let mut names = if shape.qsa.contains(&l) {
            vec![
                n::attn_q(l),
                n::attn_k(l),
                n::attn_v(l),
                n::attn_output(l),
                n::indexer_k_proj(l),
                n::indexer_q_proj(l),
            ]
        } else {
            vec![n::attn_qkv(l), n::attn_gate(l), n::ssm_out(l)]
        };
        names.extend([
            n::ffn_gate_shexp(l),
            n::ffn_up_shexp(l),
            n::ffn_down_shexp(l),
        ]);
        if shape.ple_layer == Some(l) {
            names.extend([n::ple_key(l), n::ple_value(l)]);
        }
        for name in &names {
            let s = site(name);
            by.one += s.one;
            by.rows += s.rows;
            by.copies += s.copies;
        }
    }
    by
}
