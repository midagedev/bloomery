//! The gate's verdict on one node, pure: our rows mapped to the oracle's order, the distance and
//! the class row against the node's pin, the projected rows' cosines. The same function judges
//! the device's rows (`frozen-taps`) and the CPU twin's (`verdict-self`, where a fact of the
//! mapping flipped must fail), so the clause that would catch a wrong tower is shown to fail
//! without a device run of a mutant.
//!
//! The oracle's nodes are the patches in the raster order of the patch grid (the class row first
//! in every node but `patch_embd` and `projected`); ours run in merge order, so each node is
//! mapped through `refset::clefvis::inkling_block_row` before it is compared. `projected` is in
//! the same order on both sides.

use refset::clefvis::inkling_block_row;

/// The class row's pin at every `layer_out`: its distance from the reference's.
/// PIN(2026-12-08): the CUDA tower gate's (`gpu-gates`' `gate_inkling2v_tower.rs`, 2026-12-04,
/// fixed from the numpy emulation of the bf16 chain: the emulated class row within 0.0004 at every
/// `layer_out`, the class coordinate (1, 1) for (0, 0) at least 0.0025), taken as it is, and a
/// wrong class coordinate is the same distance off. This chain holds f16 operands where that one
/// holds bf16; that its distances would be at or below the bf16 chain's was an expectation, and
/// the measured run does not hold to it at every node. Correction (2026-12-09, from the
/// 2026-12-08 tower-gate sittings, two runs with the same value): the closest node,
/// `patch_embd` of rgba-320x200, is 2.227e-3 against its pin 3.0e-3 (74 %), above the emulation's
/// worst `patch_embd` 0.0021. The pins stand on that 26 % of margin and on the emulated mutants
/// above them ([`band`]); they are unchanged and not derived from the f16-below-bf16 expectation.
/// The same reason is [`band`]'s and [`COS_MIN`]'s.
pub const CLS_BAND: f64 = 0.0015;

/// The least row cosine of `projected`.
/// PIN(2026-12-08): the CUDA tower gate's (2026-12-04; the emulated bf16 chain's least row cosine
/// is 0.994), taken as it is ([`CLS_BAND`]'s reason and its 2026-12-09 correction).
pub const COS_MIN: f64 = 0.98;

/// The pin of a node: the largest `rms(ours − ref) / rms(ref)` it passes.
/// PIN(2026-12-08): the CUDA tower gate's (2026-12-04, from the numpy emulation of the bf16
/// chain: worst emulated `patch_embd` and `embeddings` 0.0021, `pre_ln` 0.0011, `layer_out-0`
/// 0.0029 to `layer_out-22` 0.0308, `projected` 0.0266; the emulated mutants — no `ls`
/// multiply, no query/key permutation, the RoPE's w and h swapped — above the pin at the node
/// that must catch them), taken as they are ([`CLS_BAND`]'s reason).
pub fn band(node: &str) -> f64 {
    match node {
        "patch_embd" | "embeddings" | "pre_ln" => 0.003,
        "projected" => 0.05,
        _ => {
            let b: f64 = node
                .strip_prefix("layer_out-")
                .and_then(|s| s.parse().ok())
                .unwrap_or_else(|| panic!("{node}: not a node of the tower's list"));
            0.006 + (0.05 - 0.006) * b / 22.0
        }
    }
}

/// The images of the frozen set the `frozen-taps` clause judges.
/// PIN(2026-12-09): five, the gate's contract (`ref_inkling2_vis_taps`, `refset::clefvis`) and the
/// 2026-12-08 sitting's count (`135 nodes of 5 images`); a set re-dumped with another count is a
/// re-pin with its derivation, not a pass on fewer nodes.
pub const FROZEN_IMAGES: usize = 5;

/// The nodes of each image ([`refset::clefvis::inkling_tap_names`]): `patch_embd`, `embeddings`,
/// `pre_ln`, the 23 blocks' `layer_out` and `projected`, 3 + 23 + 1 [derived from
/// `INKLING_BLOCKS`].
pub const FROZEN_NODES: usize = 27;

/// The count `frozen-taps` judged, pure: every node of every image of the frozen set, 27 of each of
/// five (135). A set cut to fewer images, a list of fewer nodes, or a loop that judged fewer than
/// they hold cannot pass on a smaller count: it is refused by its numbers.
pub fn nodes_judged(images: usize, names: usize, judged: usize) -> Result<usize, String> {
    if images != FROZEN_IMAGES {
        return Err(format!(
            "the frozen set holds {images} images, the gate's contract is {FROZEN_IMAGES}"
        ));
    }
    if names != FROZEN_NODES {
        return Err(format!(
            "the node list holds {names} nodes an image, the gate's contract is {FROZEN_NODES}"
        ));
    }
    if judged != images * names {
        return Err(format!(
            "{judged} nodes judged of the {} the set holds ({images} images of {names} nodes)",
            images * names
        ));
    }
    Ok(judged)
}

/// The rows a node leads with before its patches: the class row, in every node but
/// `patch_embd` and `projected`.
pub fn lead_rows(node: &str) -> usize {
    usize::from(node != "patch_embd" && node != "projected")
}

/// The oracle's raster order of `merge`'s rows of `dim` values: the first `lead` rows (the class
/// row) stay, each patch row `(y, x)` of the `h × w` grid comes from the merge-order row.
pub fn to_raster(
    merge: &[f32],
    dim: usize,
    (h, w): (usize, usize),
    lead: usize,
) -> Result<Vec<f32>, String> {
    if merge.len() != (lead + h * w) * dim {
        return Err(format!(
            "{} values for {lead} lead rows and {h}x{w} patches of {dim}",
            merge.len()
        ));
    }
    let mut out = vec![0.0f32; merge.len()];
    out[..lead * dim].copy_from_slice(&merge[..lead * dim]);
    for y in 0..h {
        for x in 0..w {
            let dst = (lead + y * w + x) * dim;
            let src = (lead + inkling_block_row(w, y, x)) * dim;
            out[dst..dst + dim].copy_from_slice(&merge[src..src + dim]);
        }
    }
    Ok(out)
}

/// The inverse of [`to_raster`]: the oracle's raster rows in merge order (the twin's rows as a
/// merge-order tower would hand them over).
pub fn to_merge(
    raster: &[f32],
    dim: usize,
    (h, w): (usize, usize),
    lead: usize,
) -> Result<Vec<f32>, String> {
    if raster.len() != (lead + h * w) * dim {
        return Err(format!(
            "{} values for {lead} lead rows and {h}x{w} patches of {dim}",
            raster.len()
        ));
    }
    let mut out = vec![0.0f32; raster.len()];
    out[..lead * dim].copy_from_slice(&raster[..lead * dim]);
    for y in 0..h {
        for x in 0..w {
            let src = (lead + y * w + x) * dim;
            let dst = (lead + inkling_block_row(w, y, x)) * dim;
            out[dst..dst + dim].copy_from_slice(&raster[src..src + dim]);
        }
    }
    Ok(out)
}

/// `rms(a − b) / rms(b)`.
pub fn rms_rel(a: &[f32], b: &[f32]) -> f64 {
    let (mut sd, mut sr) = (0.0f64, 0.0f64);
    for (&x, &y) in a.iter().zip(b) {
        let (x, y) = (f64::from(x), f64::from(y));
        sd += (x - y) * (x - y);
        sr += y * y;
    }
    if sr == 0.0 {
        if sd == 0.0 { 0.0 } else { f64::INFINITY }
    } else {
        (sd / sr).sqrt()
    }
}

/// The least and the median cosine of the rows of `width` values.
pub fn row_cos(a: &[f32], b: &[f32], width: usize) -> (f64, f64) {
    let mut cos: Vec<f64> = a
        .chunks_exact(width)
        .zip(b.chunks_exact(width))
        .map(|(x, y)| {
            let (mut xy, mut xx, mut yy) = (0.0f64, 0.0f64, 0.0f64);
            for (&p, &q) in x.iter().zip(y) {
                let (p, q) = (f64::from(p), f64::from(q));
                xy += p * q;
                xx += p * p;
                yy += q * q;
            }
            if xx == 0.0 || yy == 0.0 {
                0.0
            } else {
                xy / (xx.sqrt() * yy.sqrt())
            }
        })
        .collect();
    if cos.is_empty() {
        return (0.0, 0.0);
    }
    cos.sort_by(f64::total_cmp);
    (cos[0], cos[cos.len() / 2])
}

/// One node's verdict and the line that says it.
pub struct Line {
    pub pass: bool,
    pub dist: f64,
    pub text: String,
}

/// Node `node` of image `image`: `ours` in merge order (the class row first where the node has
/// one), `refv` in the oracle's order, rows of `width` values over the `grid` of patches (`h, w`);
/// the distance against [`band`], the class row against [`CLS_BAND`] at a `layer_out`, the row
/// cosines against [`COS_MIN`] at `projected`. A length that does not match fails by name.
pub fn node(
    image: &str,
    node: &str,
    ours: &[f32],
    refv: &[f32],
    width: usize,
    grid: (usize, usize),
) -> Line {
    let direct = node == "projected";
    let ours_r = if direct {
        Ok(ours.to_vec())
    } else {
        to_raster(ours, width, grid, lead_rows(node))
    };
    let ours_r = match ours_r {
        Ok(v) if v.len() == refv.len() => v,
        Ok(v) => {
            return Line {
                pass: false,
                dist: f64::INFINITY,
                text: format!(
                    "tap {image:<14} {node:<13} FAIL: {} values, the set has {}",
                    v.len(),
                    refv.len()
                ),
            };
        }
        Err(e) => {
            return Line {
                pass: false,
                dist: f64::INFINITY,
                text: format!("tap {image:<14} {node:<13} FAIL: {e}"),
            };
        }
    };
    let dist = rms_rel(&ours_r, refv);
    let pin = band(node);
    let mut pass = dist <= pin;
    let mut extra = String::new();
    if node.starts_with("layer_out-") {
        let cls = rms_rel(&ours_r[..width], &refv[..width]);
        pass &= cls <= CLS_BAND;
        extra = format!("  cls {cls:.2e} (at most {CLS_BAND:.1e})");
    }
    if direct {
        let (min, med) = row_cos(&ours_r, refv, width);
        pass &= min >= COS_MIN;
        extra = format!("  row cos min {min:.5} median {med:.5} (min at least {COS_MIN})");
    }
    Line {
        pass,
        dist,
        text: format!(
            "tap {image:<14} {node:<13} rms rel {dist:.3e} (at most {pin:.3e}){extra}  {}",
            if pass { "ok" } else { "FAIL" }
        ),
    }
}

#[cfg(test)]
mod tests {
    use super::{CLS_BAND, band, node, nodes_judged, to_merge, to_raster};

    /// A smooth node of `rows` rows of `width`: every row distinct.
    fn synthetic(rows: usize, width: usize) -> Vec<f32> {
        (0..rows * width)
            .map(|i| ((i as f32) * 0.37).sin() + (i / width) as f32 * 0.01)
            .collect()
    }

    /// The two orders are each other's inverse, and a 4×6 grid's merge row 5 is raster row
    /// (0, 3): group (0, 1), its second patch.
    #[test]
    fn the_orders_invert() {
        let (h, w, d) = (4, 6, 3);
        let raster = synthetic(1 + h * w, d);
        let merge = to_merge(&raster, d, (h, w), 1).unwrap();
        assert_eq!(to_raster(&merge, d, (h, w), 1).unwrap(), raster);
        assert_eq!(
            merge[d * (1 + 5)..d * (1 + 6)],
            raster[d * (1 + 3)..d * (1 + 4)]
        );
        assert_eq!(merge[..d], raster[..d], "the class row stays");
    }

    /// The reference's own rows in merge order pass every node; the same rows left in raster
    /// order (a tower that ran the raster order, or a gate that skipped the mapping) fail at the
    /// first node, by its line.
    #[test]
    fn the_mapping_skipped_fails() {
        let (h, w, d) = (4, 6, 8);
        for n in [
            "patch_embd",
            "embeddings",
            "pre_ln",
            "layer_out-0",
            "layer_out-22",
        ] {
            let lead = usize::from(n != "patch_embd");
            let refv = synthetic(lead + h * w, d);
            let ours = to_merge(&refv, d, (h, w), lead).unwrap();
            let line = node("img", n, &ours, &refv, d, (h, w));
            assert!(line.pass, "{}", line.text);
            assert_eq!(line.dist, 0.0);
            let skipped = node("img", n, &refv, &refv, d, (h, w));
            assert!(!skipped.pass, "{}", skipped.text);
            assert!(skipped.text.contains("FAIL"), "{}", skipped.text);
            assert!(skipped.dist > band(n), "{n}: {}", skipped.dist);
        }
    }

    /// A class row off by a fraction too small for the node's mean distance fails by its own
    /// clause at a `layer_out`.
    #[test]
    fn a_class_row_off_fails_by_its_own_clause() {
        let (h, w, d) = (8, 8, 16);
        let refv = synthetic(1 + h * w, d);
        let mut ours = to_merge(&refv, d, (h, w), 1).unwrap();
        for v in &mut ours[..d] {
            *v *= 1.0 + 4.0 * CLS_BAND as f32;
        }
        let line = node("img", "layer_out-0", &ours, &refv, d, (h, w));
        assert!(line.dist < band("layer_out-0"), "{}", line.text);
        assert!(!line.pass, "{}", line.text);
        assert!(line.text.contains("cls"), "{}", line.text);
    }

    /// The count `frozen-taps` judged is every node of every image: 135 passes, and a set of four
    /// images, a list of 26 nodes or 134 nodes judged is refused by its numbers. Mutant: a count
    /// that is not held to the product.
    #[test]
    fn a_count_short_of_the_set_fails() {
        assert_eq!(nodes_judged(5, 27, 135), Ok(135));
        assert!(nodes_judged(4, 27, 108).unwrap_err().contains("4 images"));
        assert!(nodes_judged(5, 26, 130).unwrap_err().contains("26 nodes"));
        assert!(
            nodes_judged(5, 27, 134)
                .unwrap_err()
                .contains("134 nodes judged of the 135")
        );
    }

    /// One projected row turned against the reference fails the cosine clause while the mean
    /// distance stays inside its pin; a row count that differs fails by name.
    #[test]
    fn a_turned_row_fails_the_cosine() {
        let (rows, d) = (400, 32);
        let refv = synthetic(rows, d);
        let mut ours = refv.clone();
        ours[..d].iter_mut().for_each(|v| *v = -*v);
        let line = node("img", "projected", &ours, &refv, d, (1, 1));
        assert!(line.dist < band("projected"), "{}", line.text);
        assert!(!line.pass, "{}", line.text);
        let short = node("img", "projected", &ours[d..], &refv, d, (1, 1));
        assert!(
            !short.pass && short.text.contains("values"),
            "{}",
            short.text
        );
    }
}
