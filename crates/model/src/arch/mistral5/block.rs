//! One Mistral 5 block as host reference math: the order of reads, writes and the shortcut input of `nvidia/model.py:447-685`
//! (`MistralLarge5DecoderLayer.forward`, single device, no side stream), with the mixer left to the caller.
//!
//! A block is a mixer (`M` Gated DeltaProduct or `*` sparse MQA) and, when the pattern puts an FFN char after it, an FFN (`-` dense
//! or `E` latent MoE). The steps, per token, on the streams `X` the previous block left:
//!
//! 1. **Block-start reads**, both from `X`: `mixer_in = read(attention reader) -> attention_norm`; for an `E` block also
//!    `shortcut = read(shortcut_moe_reader) -> shortcut_moe_pre_norm`.
//! 2. The mixer on `mixer_in` (a closure: the GDP and attention rounds plug in here).
//! 3. A block with no FFN writes the mixer output through the attention writer and is done.
//! 4. Otherwise the attention writer takes the mixer output into `X`, and `ffn_in = read(ffn reader) -> ffn_norm`.
//! 5. `-`: `update = ffn(ffn_in)`. `E`: the routed branch from **`shortcut`** (block-start row, not `ffn_in`) plus the shared expert
//!    on `ffn_in`; `update = routed + shared`.
//! 6. The FFN writer takes the update into `X`.
//!
//! The reference fuses step 6 with the next block's step 1 (and the last block's with the readout); the values are the same as
//! reading at the next block's start, which is what a step does here.
//!
//! Every tensor is f32 (see [`super::wide::Precision`] for the residual's own rounding points); a block takes `n_tokens` rows at
//! once because a prompt pass hands its mixer the whole chunk, a decode step one row.

use std::fmt::{Debug, Display};

use super::moe::{FfnWeights, MoeSpec, Picks, RoutedWeights, ffn, routed_branch};
use super::wide::{Reader, RefError, WideSpec, Writer, ensure_finite, expect_len};

/// A block's refusal: this module's own, or the mixer's.
#[derive(Debug, thiserror::Error)]
pub enum BlockError<E: Debug + Display> {
    /// The reference math refused a length, a value or a spec.
    #[error(transparent)]
    Ref(#[from] RefError),
    /// The caller's mixer returned an error.
    #[error("the mixer refused: {0}")]
    Mixer(E),
}

/// The block's shapes: the residual's and the MoE's (`wide.dim` and `moe.dim` are the same `dim`; the clamp scale is shared by the
/// dense FFN, the shared expert and the routed experts, one config key).
#[derive(Clone, Copy, Debug)]
pub struct BlockSpec {
    pub wide: WideSpec,
    pub moe: MoeSpec,
}

/// The weights an `E` block adds to the FFN's: the shortcut read and the routed branch, beside the shared expert.
#[derive(Clone, Copy, Debug)]
pub struct MoeFfn<'a> {
    /// `shortcut_moe_reader.read_logit`.
    pub shortcut_reader: Reader<'a>,
    /// `shortcut_moe_pre_norm.weight`, `[dim]`.
    pub shortcut_norm: &'a [f32],
    /// The router, the latent experts and the latent projections.
    pub routed: RoutedWeights<'a>,
    /// `shared_experts.w1`, `w2`.
    pub shared: FfnWeights<'a>,
}

/// Which FFN follows the mixer.
#[derive(Clone, Copy, Debug)]
pub enum FfnKind<'a> {
    /// `-`: `ffn.ffn.w1`, `w2`.
    Dense(FfnWeights<'a>),
    /// `E`.
    Moe(MoeFfn<'a>),
}

/// A block's FFN half: its connection (`ffn_connection.reader`, `.writer`), `ffn_norm.weight` and the FFN itself.
#[derive(Clone, Copy, Debug)]
pub struct FfnPart<'a> {
    pub reader: Reader<'a>,
    pub writer: Writer<'a>,
    /// `ffn_norm.weight`, `[dim]`.
    pub norm: &'a [f32],
    pub kind: FfnKind<'a>,
}

/// One block's weights (the mixer's are the closure's): `attention_connection`, `attention_norm.weight` and, where the pattern gives
/// the mixer an FFN, that FFN.
#[derive(Clone, Copy, Debug)]
pub struct BlockWeights<'a> {
    pub attn_reader: Reader<'a>,
    pub attn_writer: Writer<'a>,
    /// `attention_norm.weight`, `[dim]`.
    pub attn_norm: &'a [f32],
    /// `None`: a mixer followed by another mixer.
    pub ffn: Option<FfnPart<'a>>,
}

/// What a block computed on the way, for the gates that compare it with the reference stage by stage. A stage the block does not have
/// is an empty vector; per-token rows are `[n_tokens][width]`, back to back.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct BlockTap {
    /// The normed block-start row the mixer reads, `[dim]`.
    pub mixer_in: Vec<f32>,
    /// The normed block-start row the router and the latent down-projection read (`E` blocks), `[dim]`.
    pub shortcut: Vec<f32>,
    /// The mixer's output, `[dim]`.
    pub mixer_out: Vec<f32>,
    /// The streams after the attention writer took the mixer output (blocks with an FFN), `[streams * dim]`.
    pub after_mixer: Vec<f32>,
    /// The normed row the FFN and the shared expert read, `[dim]`.
    pub ffn_in: Vec<f32>,
    /// The router's logits (`E`), `[n_experts]`.
    pub router_logits: Vec<f32>,
    /// The router's picks, one per token (`E`).
    pub picks: Vec<Picks>,
    /// The routed experts' latent input (`E`), `[latent]`.
    pub latent: Vec<f32>,
    /// The routed experts' weighted sum before the routed norm (`E`), `[latent]`.
    pub latent_sum: Vec<f32>,
    /// The routed branch's output (`E`), `[dim]`.
    pub routed: Vec<f32>,
    /// The shared expert's output (`E`), `[dim]`.
    pub shared: Vec<f32>,
    /// The dense FFN's output (`-`), `[dim]`.
    pub dense: Vec<f32>,
}

/// One block over `n_tokens` tokens' `streams` (`[n_tokens][streams][dim]`, updated in place). `mixer` runs once, on all the tokens'
/// normed rows `[n_tokens][dim]`, and returns the mixer's output rows of the same shape; a stateful mixer (GDP's recurrent state,
/// attention's cache) is a closure over its state.
pub fn block_step<E: Debug + Display>(
    spec: &BlockSpec,
    w: &BlockWeights<'_>,
    streams: &mut [f32],
    n_tokens: usize,
    mixer: impl FnOnce(&[f32]) -> Result<Vec<f32>, E>,
) -> Result<BlockTap, BlockError<E>> {
    spec.wide.check()?;
    if spec.wide.dim != spec.moe.dim {
        return Err(RefError::Spec {
            what: "block: the residual's dim and the MoE's dim are one dim",
        }
        .into());
    }
    let (d, row, clamp) = (spec.wide.dim, spec.wide.row_len(), spec.moe.clamp_scale);
    expect_len("block streams", streams, n_tokens * row)?;
    let mut tap = BlockTap::default();

    for (t, x) in streams.chunks_exact(row).enumerate() {
        let at = |e: RefError| e.at_token(t);
        tap.mixer_in.extend(
            spec.wide
                .read_normed(x, w.attn_reader, w.attn_norm)
                .map_err(at)?,
        );
        if let Some(FfnPart {
            kind: FfnKind::Moe(m),
            ..
        }) = &w.ffn
        {
            tap.shortcut.extend(
                spec.wide
                    .read_normed(x, m.shortcut_reader, m.shortcut_norm)
                    .map_err(at)?,
            );
        }
    }

    tap.mixer_out = mixer(&tap.mixer_in).map_err(BlockError::Mixer)?;
    expect_len("mixer output", &tap.mixer_out, n_tokens * d)?;
    for (t, out) in tap.mixer_out.chunks_exact(d).enumerate() {
        ensure_finite("mixer output", out).map_err(|e| e.at_token(t))?;
    }

    for (t, (x, out)) in streams
        .chunks_exact_mut(row)
        .zip(tap.mixer_out.chunks_exact(d))
        .enumerate()
    {
        spec.wide
            .write(x, w.attn_writer, out, None)
            .map_err(|e| e.at_token(t))?;
    }
    let Some(part) = &w.ffn else {
        check_streams(streams, row)?;
        return Ok(tap);
    };
    tap.after_mixer = streams.to_vec();

    for (t, x) in streams.chunks_exact_mut(row).enumerate() {
        let at = |e: RefError| e.at_token(t);
        let ffn_in = spec
            .wide
            .read_normed(x, part.reader, part.norm)
            .map_err(at)?;
        match &part.kind {
            FfnKind::Dense(fw) => {
                let out = ffn(d, clamp, *fw, &ffn_in).map_err(at)?;
                ensure_finite("dense ffn output", &out).map_err(at)?;
                spec.wide.write(x, part.writer, &out, None).map_err(at)?;
                tap.dense.extend(out);
            }
            FfnKind::Moe(m) => {
                let shortcut = &tap.shortcut[t * d..(t + 1) * d];
                let routed = routed_branch(&spec.moe, &m.routed, shortcut).map_err(at)?;
                let shared = ffn(d, clamp, m.shared, &ffn_in).map_err(at)?;
                ensure_finite("routed output", &routed.out).map_err(at)?;
                ensure_finite("shared expert output", &shared).map_err(at)?;
                spec.wide
                    .write(x, part.writer, &routed.out, Some(&shared))
                    .map_err(at)?;
                tap.router_logits.extend(routed.logits);
                tap.picks.push(routed.picks);
                tap.latent.extend(routed.latent);
                tap.latent_sum.extend(routed.latent_sum);
                tap.routed.extend(routed.out);
                tap.shared.extend(shared);
            }
        }
        tap.ffn_in.extend(ffn_in);
    }
    check_streams(streams, row)?;
    Ok(tap)
}

/// The block's last check: every written stream is finite.
fn check_streams(streams: &[f32], row: usize) -> Result<(), RefError> {
    for (t, x) in streams.chunks_exact(row).enumerate() {
        ensure_finite("block streams", x).map_err(|e| e.at_token(t))?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::convert::Infallible;

    use super::super::moe::{BiasSpace, matvec};
    use super::super::wide::Precision;
    use super::super::wide::fixture::{Fixture, close};
    use super::*;

    /// Band, relative to each tap's max, for three chained blocks. Derived worst case: a 32..40-term dot is within 40 * 6e-8 =
    /// 2.4e-6 of exact, a block is about 12 dependent stages of that size and each stage's error is damped by the norm after it, so
    /// 4e-5 bounds the stack from above. Measured on the Spark (aarch64) 2026-12-18: 3.1e-7; the band is 10x that.
    const STACK_BAND: f64 = 3e-6;

    fn spec_of(f: &Fixture, precision: Precision) -> BlockSpec {
        BlockSpec {
            wide: WideSpec {
                dim: f.spec_usize("dim"),
                streams: f.spec_usize("streams"),
                norm_eps: f.spec_f32("norm_eps"),
                max_forget: f.spec_f32("max_forget"),
                precision,
            },
            moe: MoeSpec {
                dim: f.spec_usize("dim"),
                latent: f.spec_usize("latent"),
                n_experts: f.spec_usize("n_experts"),
                n_used: f.spec_usize("n_used"),
                expert_ff: f.spec_usize("expert_ff"),
                routed_scale: f.spec_f32("routed_scale"),
                clamp_scale: f.spec_f32("clamp_scale"),
                norm_eps: f.spec_f32("norm_eps"),
                bias_space: BiasSpace::Score,
            },
        }
    }

    /// Block `i` of the fixture's stack: 0 a mixer alone, 1 a mixer and the MoE, 2 a mixer and the dense FFN.
    fn weights_of(f: &Fixture, i: usize) -> BlockWeights<'_> {
        let g = |n: &str| f.get(&format!("s.b{i}.{n}"));
        let ffn = (i > 0).then(|| FfnPart {
            reader: Reader {
                read_logit: g("ffn_conn.read_logit"),
            },
            writer: Writer {
                write_logit: g("ffn_conn.write_logit"),
                retention_logit: g("ffn_conn.retention_logit"),
            },
            norm: g("ffn_norm"),
            kind: if i == 1 {
                FfnKind::Moe(MoeFfn {
                    shortcut_reader: Reader {
                        read_logit: g("shortcut_conn.read_logit"),
                    },
                    shortcut_norm: g("shortcut_norm"),
                    routed: RoutedWeights {
                        gate: g("gate"),
                        biases: Some(g("biases")),
                        down_proj: g("down"),
                        w1: g("w1"),
                        w2: g("w2"),
                        norm: g("routed_norm"),
                        up_proj: g("up"),
                    },
                    shared: FfnWeights {
                        w1: g("sw1"),
                        w2: g("sw2"),
                    },
                })
            } else {
                FfnKind::Dense(FfnWeights {
                    w1: g("w1"),
                    w2: g("w2"),
                })
            },
        });
        BlockWeights {
            attn_reader: Reader {
                read_logit: g("attn_conn.read_logit"),
            },
            attn_writer: Writer {
                write_logit: g("attn_conn.write_logit"),
                retention_logit: g("attn_conn.retention_logit"),
            },
            attn_norm: g("attn_norm"),
            ffn,
        }
    }

    /// The fixture's toy mixer: one f32 matrix on each row.
    fn toy_mixer(m: &[f32], d: usize) -> impl FnOnce(&[f32]) -> Result<Vec<f32>, Infallible> + '_ {
        move |x| Ok(x.chunks_exact(d).flat_map(|r| matvec(m, d, d, r)).collect())
    }

    #[test]
    fn a_three_block_stack_matches_the_reference_modules() {
        let f = Fixture::load();
        let spec = spec_of(&f, Precision::F32);
        let (t, d) = (f.spec_usize("tokens"), spec.wide.dim);
        let mut streams = f.get("s.streams_in").to_vec();
        let mut worst = 0.0f64;
        for i in 0..3 {
            let g = |n: &str| f.get(&format!("s.b{i}.{n}"));
            let tap = block_step(
                &spec,
                &weights_of(&f, i),
                &mut streams,
                t,
                toy_mixer(g("mixer"), d),
            )
            .unwrap();
            let mut taps = vec![("mixer_in", &tap.mixer_in), ("mixer_out", &tap.mixer_out)];
            if i > 0 {
                taps.push(("after_mixer", &tap.after_mixer));
                taps.push(("ffn_in", &tap.ffn_in));
            }
            if i == 1 {
                taps.extend([
                    ("shortcut", &tap.shortcut),
                    ("router_logits", &tap.router_logits),
                    ("latent", &tap.latent),
                    ("latent_sum", &tap.latent_sum),
                    ("routed_up", &tap.routed),
                    ("shared", &tap.shared),
                ]);
                let ids: Vec<u32> = tap.picks.iter().flat_map(|p| p.ids.clone()).collect();
                assert_eq!(ids, f.ints("s.b1.ids"), "block 1 router picks");
                let weights: Vec<f32> = tap.picks.iter().flat_map(|p| p.weights.clone()).collect();
                worst = worst.max(close("b1 pick weights", &weights, g("weights"), STACK_BAND));
            }
            if i == 2 {
                taps.push(("dense", &tap.dense));
            }
            for (name, got) in taps {
                worst = worst.max(close(&format!("b{i} {name}"), got, g(name), STACK_BAND));
            }
            worst = worst.max(close(
                &format!("b{i} out_streams"),
                &streams,
                g("out_streams"),
                STACK_BAND,
            ));
        }
        let hidden: Vec<f32> = streams
            .chunks_exact(spec.wide.row_len())
            .flat_map(|x| {
                spec.wide
                    .readout(x, f.get("s.final.read_logit"), f.get("s.final.norm"))
                    .unwrap()
            })
            .collect();
        worst = worst.max(close("hidden", &hidden, f.get("s.hidden"), STACK_BAND));
        eprintln!("stack f32: worst error {worst:e} of the tap max (band {STACK_BAND:e})");
    }

    /// The fixture is built so that a block which reads the wrong row, or leaves out the clamp, cannot pass: these are the
    /// distances the reference itself shows between the right and the wrong variant, far above the band.
    #[test]
    fn the_fixture_separates_the_shortcut_row_and_the_clamp_from_the_band() {
        let f = Fixture::load();
        let t = f.spec_usize("tokens");
        let k = f.spec_usize("n_used");
        let (right, wrong) = (f.ints("s.b1.ids"), f.ints("s.b1.wrong_row.ids"));
        for token in 0..t {
            assert_ne!(
                right[token * k..(token + 1) * k],
                wrong[token * k..(token + 1) * k],
                "token {token}: the post-mixer row picks the same experts as the block-start row"
            );
        }
        let max = |n: &str| {
            f.get(n)
                .iter()
                .fold(0.0f64, |m, &v| m.max(f64::from(v.abs())))
        };
        let diff = |a: &str, b: &str| {
            f.get(a)
                .iter()
                .zip(f.get(b))
                .fold(0.0f64, |m, (&x, &y)| m.max(f64::from(x - y).abs()))
        };
        for (name, d) in [
            (
                "wrong row",
                diff("s.b1.wrong_row.routed_up", "s.b1.routed_up"),
            ),
            (
                "no clamp, routed",
                diff("s.b1.noclamp.routed_up", "s.b1.routed_up"),
            ),
            (
                "no clamp, shared",
                diff("s.b1.noclamp.shared", "s.b1.shared"),
            ),
            ("no clamp, dense", diff("s.b2.noclamp.dense", "s.b2.dense")),
        ] {
            assert!(
                d > 1000.0 * STACK_BAND * max("s.b1.routed_up"),
                "{name}: the variant is only {d:e} from the reference, within reach of the band"
            );
        }
        assert!(f.fact("b1.expert_pre.frac_over_8") > 0.2);
    }

    #[test]
    fn the_routed_branch_does_not_read_the_mixer() {
        let f = Fixture::load();
        let spec = spec_of(&f, Precision::F32);
        let (t, d) = (f.spec_usize("tokens"), spec.wide.dim);
        let run = |zero_mixer: bool| {
            let mut streams = f.get("s.b0.out_streams").to_vec();
            let m = f.get("s.b1.mixer");
            let tap = if zero_mixer {
                block_step(&spec, &weights_of(&f, 1), &mut streams, t, |x| {
                    Ok::<_, Infallible>(vec![0.0; x.len()])
                })
            } else {
                block_step(&spec, &weights_of(&f, 1), &mut streams, t, toy_mixer(m, d))
            };
            tap.unwrap()
        };
        let (a, b) = (run(false), run(true));
        // The host expert call needs only the block's input streams: everything up to the routed output is bit-identical.
        assert_eq!(a.shortcut, b.shortcut);
        assert_eq!(a.router_logits, b.router_logits);
        assert_eq!(a.picks, b.picks);
        assert_eq!(a.latent, b.latent);
        assert_eq!(a.latent_sum, b.latent_sum);
        assert_eq!(a.routed, b.routed);
        // ... while what follows the mixer does change, so the comparison above is not vacuous.
        assert_ne!(a.ffn_in, b.ffn_in);
        assert_ne!(a.shared, b.shared);
    }

    #[test]
    fn a_mixer_error_and_a_bad_mixer_output_are_refused_by_name() {
        let f = Fixture::load();
        let spec = spec_of(&f, Precision::F32);
        let t = f.spec_usize("tokens");
        let start = f.get("s.streams_in");
        let w = weights_of(&f, 0);
        let err = block_step(&spec, &w, &mut start.to_vec(), t, |_| {
            Err::<Vec<f32>, &str>("no state for this sequence")
        })
        .unwrap_err();
        assert!(matches!(
            err,
            BlockError::Mixer("no state for this sequence")
        ));
        let err = block_step(&spec, &w, &mut start.to_vec(), t, |x| {
            Ok::<_, Infallible>(x[1..].to_vec())
        })
        .unwrap_err();
        assert!(matches!(
            err,
            BlockError::Ref(RefError::Shape {
                what: "mixer output",
                ..
            })
        ));
        let err = block_step(&spec, &w, &mut start.to_vec(), t, |x| {
            let mut out = x.to_vec();
            out[spec.wide.dim + 2] = f32::INFINITY;
            Ok::<_, Infallible>(out)
        })
        .unwrap_err();
        assert!(matches!(
            err,
            BlockError::Ref(RefError::NonFinite {
                what: "mixer output",
                token: 1,
                index: 2
            })
        ));
        let err =
            block_step(&spec, &w, &mut start[1..].to_vec(), t, toy_mixer(&[], 1)).unwrap_err();
        assert!(matches!(
            err,
            BlockError::Ref(RefError::Shape {
                what: "block streams",
                ..
            })
        ));
    }
}
