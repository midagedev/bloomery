//! Ergo's routed block as the common host and NVMe expert tiers serve it: the squared-ReLU
//! experts (an up and a down, no gate) with each expert's own output norm, and the gain rows of a
//! card's experts in its stacks' order.

use gguf::{GgmlType, Split};
use models::{Act, Ffn, ModelSpec, PostExpNorm};

use crate::ModelError;
use crate::arch::ergo::names;
use crate::moe::{HostLayer, Relu2Spec};
use crate::ops::PostNorm;
use crate::r8file::R8Source;

/// Build layer `l`'s routed stacks as a relu² host layer ([`HostLayer::build_relu2`]) with the
/// description's per-expert output norm over the file's gain rows ([`PostNorm::per_expert`], the
/// rows of [`gains`]). A dense layer, a layer outside the description, a routed block of another
/// activation or with no per-expert norm is refused by name before a tensor is opened. Load-time
/// only.
pub fn layer(src: R8Source<'_>, spec: &ModelSpec, l: usize) -> Result<HostLayer, ModelError> {
    let refuse = |detail: String| ModelError::Metadata {
        key: format!("layer {l} routed block"),
        detail,
    };
    let block = spec
        .layers
        .get(l)
        .ok_or_else(|| refuse(format!("outside the file's {} layers", spec.layers.len())))?;
    let Ffn::Moe(moe) = &block.ffn else {
        return Err(refuse("is dense, not a routed block".to_string()));
    };
    if moe.act != Act::ReluSqr {
        return Err(refuse(format!(
            "activation {:?}; this host runs the squared ReLU",
            moe.act
        )));
    }
    let Some(PostExpNorm::PerExpert { eps }) = moe.post_exp_norm else {
        return Err(refuse(format!(
            "output norm {:?}; this host runs each expert's own",
            moe.post_exp_norm
        )));
    };
    let (n_expert, embd) = (moe.experts as usize, spec.hidden as usize);
    let (up, down) = (names::ffn_up_exps(l), names::ffn_down_exps(l));
    let mut layer = HostLayer::build_relu2(
        src,
        &Relu2Spec {
            up: &up,
            down: &down,
            n_expert,
            embd,
            ff: moe.expert_ff as usize,
        },
    )?;
    let gain = gains(src.split(), l, n_expert, embd)?;
    let post = PostNorm::per_expert(gain, n_expert, eps).ok_or_else(|| {
        refuse(format!(
            "a per-expert norm of {n_expert} rows of {embd} at epsilon {eps}"
        ))
    })?;
    layer.set_post_norm(post)?;
    Ok(layer)
}

/// Layer `l`'s per-expert gain rows (`ffn_post_exp_norm`), `n_expert` rows of `embd` values in
/// expert id order. A tensor that is missing, not F32, or not `n_expert · embd` values is refused
/// by name. Load-time only.
pub fn gains(
    split: &Split,
    l: usize,
    n_expert: usize,
    embd: usize,
) -> Result<Vec<f32>, ModelError> {
    let name = names::ffn_post_exp_norm(l);
    let (_, t) = split
        .find(&name)
        .ok_or_else(|| ModelError::MissingTensor(name.clone()))?;
    if t.ty != GgmlType::F32 {
        return Err(ModelError::Metadata {
            key: name,
            detail: format!("{:?}; the per-expert gain rows are read as F32", t.ty),
        });
    }
    let bytes = split.data(&name)?;
    let (words, rest) = bytes.as_chunks::<4>();
    if !rest.is_empty() || words.len() != n_expert * embd {
        return Err(ModelError::Shape {
            what: "ergo per-expert gain rows: one row of the width an expert",
            want_ne0: embd,
            want_ne1: n_expert,
            got_ne0: bytes.len() / 4,
            got_ne1: 1,
        });
    }
    Ok(words.iter().map(|b| f32::from_le_bytes(*b)).collect())
}

/// The rows of the experts `ids`, in the order of `ids`, out of `rows` (`width` values an expert in
/// id order): the gain rows of a card's experts in its stacks' order, row `p` the expert at place
/// `p` — what the card leg's per-expert norm reads (`card_leg::Relu2Post`). An id past the rows
/// or a width that does not divide them is refused by name. Load-time only.
pub fn rows_in_order(rows: &[f32], width: usize, ids: &[u32]) -> Result<Vec<f32>, ModelError> {
    let shape = |got: usize| ModelError::Shape {
        what: "per-expert rows in a card's order: whole rows of the width, an id below their count",
        want_ne0: width,
        want_ne1: rows.len().checked_div(width).unwrap_or(0),
        got_ne0: width,
        got_ne1: got,
    };
    if width == 0 || !rows.len().is_multiple_of(width) {
        return Err(shape(0));
    }
    let n = rows.len() / width;
    let mut out = Vec::with_capacity(ids.len() * width);
    for &id in ids {
        let e = id as usize;
        if e >= n {
            return Err(shape(e));
        }
        out.extend_from_slice(&rows[e * width..(e + 1) * width]);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Row `p` of the gathered rows is the row of the expert `ids[p]`: a card that holds the
    /// stack's last experts first reads their rows, not the first ones'. Mutants: the rows in id
    /// order whatever the ids (`out` the first `ids.len()` rows); the ids read as places.
    #[test]
    fn the_rows_follow_the_cards_order_not_the_ids() {
        let rows: Vec<f32> = (0..5 * 3).map(|v| v as f32).collect();
        let got = rows_in_order(&rows, 3, &[3, 4, 0]).unwrap();
        assert_eq!(got, [9.0, 10.0, 11.0, 12.0, 13.0, 14.0, 0.0, 1.0, 2.0]);
        assert_eq!(rows_in_order(&rows, 3, &[0, 1]).unwrap(), rows[..6]);
        assert!(rows_in_order(&rows, 3, &[]).unwrap().is_empty());
    }

    /// An id past the rows, a width of zero and rows the width does not divide are refused by
    /// name, not read short.
    #[test]
    fn an_id_past_the_rows_and_a_ragged_width_are_refused() {
        let rows = vec![0.0f32; 12];
        for (width, ids) in [(3usize, vec![4u32]), (0, vec![0]), (5, vec![0])] {
            let e = rows_in_order(&rows, width, &ids).expect_err("refused");
            assert!(
                e.to_string().contains("per-expert rows in a card's order"),
                "{e}"
            );
        }
    }
}
