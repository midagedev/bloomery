//! The Qwen4 family's narrow arm (`GpuModel::<Body38>::set_narrow`) as its gates judge it: what the
//! file's header says the arm adds and runs, the captured graph's launches against that, and each
//! launch of a step against an f64 host product over the operands the launch itself read.
//!
//! The last is the clause that tells rounding from a defect. A layer output holds the roundings of
//! every launch before it, so its band is wide; one launch over its own BF16
//! operands owes nothing but its F32 sums, orders below a BF16 rounding.

use bloomery_gpu::NodeInfo;
use bloomery_gpu::arch::qwen3moe::NarrowSite;
use bloomery_gpu_gates::q38_fixture::Shape;
use bloomery_gpu_gates::rounding::{U_BF16, bf16_round, gamma};
use bloomery_gpu_gates::{GateError, verdict};
use gguf::quant::{GgmlType, half_to_f32};
use gguf::{Split, TensorInfo};
use model::arch::qwen35moe::names::{self, Sub};

/// Bytes of a Q8_0 block: its f16 scale and its 32 codes.
const BLOCK: usize = 34;

/// What the arm changes in a step's and a verify's launches, from the file's header.
#[derive(Clone, Copy, Debug)]
pub struct Narrow {
    /// Launches that pack rows into BF16 pairs ([`Narrow::packs_of`]).
    pub packs: usize,
    /// Dense sites the tensor cores run: Q8_0 over rows of a multiple of 128 values.
    pub sites: usize,
    /// Mixes the tensor cores run, the head's among them; each writes its rows' pairs itself.
    pub mixes: usize,
    /// Routers that read a mix's pairs: one behind each feed-forward mix the arm runs.
    pub routers: usize,
}

impl Narrow {
    pub fn of(shape: &Shape, file: &Split) -> Narrow {
        let layers = 0..shape.n_layer;
        let ffn = layers.clone().filter(|&l| mixes(file, l, Sub::Ffn)).count();
        let attn = layers
            .clone()
            .filter(|&l| mixes(file, l, Sub::Attn))
            .count();
        let head = runs_mix(
            file.find(&names::output_hc_down()).map(|(_, t)| t),
            0,
            file.find(&names::output_hc_up()).map(|(_, t)| t),
        );
        Narrow {
            packs: layers
                .clone()
                .map(|l| Narrow::packs_of(shape, file, l))
                .sum(),
            sites: layers
                .map(|l| {
                    let [input, out, ffn, down] = sites_of(shape, file, l);
                    input + out + ffn + down
                })
                .sum(),
            mixes: attn + ffn + usize::from(head),
            routers: ffn,
        }
    }

    /// The nodes of a call that holds `wide` on the f32 arm: a mix is three launches on either.
    pub fn nodes(self, wide: usize) -> usize {
        wide + self.packs
    }

    /// The launches that pack layer `l`'s rows into BF16 pairs for its narrow sites: the mixer's
    /// input rows where one of its input projections is such a site, its output projection's rows,
    /// and the shared expert's input rows. A mix the arm runs writes its rows' pairs itself, so its
    /// block packs no input; the SwiGLU writes the shared down's.
    fn packs_of(shape: &Shape, file: &Split, l: usize) -> usize {
        let [input, out, ffn, _] = sites_of(shape, file, l);
        usize::from(input > 0 && !mixes(file, l, Sub::Attn))
            + out
            + usize::from(ffn > 0 && !mixes(file, l, Sub::Ffn))
    }

    /// The captured `nodes` hold the arm's launches as the header counts them: every narrow site
    /// once, three launches a narrow mix, a router over the pairs behind each feed-forward mix.
    /// A mix or a router that fell back to the f32 rows leaves its count short.
    pub fn ran(self, label: &str, nodes: &[NodeInfo]) -> bool {
        let named = |f: &dyn Fn(&str) -> bool| {
            nodes
                .iter()
                .filter(|n| n.kernel.as_ref().is_some_and(|k| f(&k.name)))
                .count()
        };
        let sites = named(&|n| n == "q8_0_w8a16");
        let mixes = named(&|n| n.starts_with("hc_narrow_"));
        let routers = named(&|n| n.starts_with("qwen35moe_router_pairs"));
        let ok = (sites, mixes, routers) == (self.sites, 3 * self.mixes, self.routers);
        println!(
            "narrow launches {label}: dense sites {sites} (want {}), mixes {mixes} launches (want \
             3 x {}), routers over the pairs {routers} (want {}) {}",
            self.sites,
            self.mixes,
            self.routers,
            verdict(ok)
        );
        ok
    }
}

/// Whether `t` is Q8_0 over rows of a multiple of `step` values.
fn q8_rows(t: Option<&TensorInfo>, step: u64) -> bool {
    t.is_some_and(|t| t.ty == GgmlType::Q8_0 && t.dims[0].is_multiple_of(step))
}

/// Whether the arm runs the mix of `down` (its last `inject` rows not the down's) and `up`: both
/// Q8_0, rank 256, four streams of a multiple of 256 values.
fn runs_mix(down: Option<&TensorInfo>, inject: u64, up: Option<&TensorInfo>) -> bool {
    down.is_some_and(|t| t.dims[1] == 256 + inject) && q8_rows(down, 1024) && q8_rows(up, 256)
}

/// [`runs_mix`] of layer `l`'s mix `s`, whose down stands alone or over its four inject rows.
fn mixes(file: &Split, l: usize, s: Sub) -> bool {
    let find = |name: String| file.find(&name).map(|(_, t)| t);
    let up = find(names::hc_up(l, s));
    runs_mix(find(names::hc_down(l, s)), 0, up)
        || runs_mix(find(names::hc_down_inject(l, s)), 4, up)
}

/// Layer `l`'s narrow sites: the mixer's input projections, its output projection, the shared
/// expert's gate and up, its down.
fn sites_of(shape: &Shape, file: &Split, l: usize) -> [usize; 4] {
    let site = |name: &String| {
        let q8 = |(n, _): &(String, Rows)| q8_rows(file.find(n).map(|(_, t)| t), 128);
        parts(file, l, name).is_some_and(|p| p.iter().all(q8))
    };
    let count = |names: &[String]| names.iter().filter(|n| site(n)).count();
    let (input, out) = if shape.qsa.contains(&l) {
        (
            &[
                names::attn_q(l),
                names::attn_k(l),
                names::attn_v(l),
                names::indexer_k_proj(l),
                names::indexer_q_proj(l),
            ][..],
            names::attn_output(l),
        )
    } else {
        (
            &[names::attn_qkv(l), names::attn_gate(l), beta_alpha(l)][..],
            names::ssm_out(l),
        )
    };
    [
        count(input),
        count(&[out]),
        count(&[names::ffn_gate_shexp(l), names::ffn_up_shexp(l)]),
        count(&[names::ffn_down_shexp(l)]),
    ]
}

/// The name the load gives layer `l`'s joined β·α stack.
fn beta_alpha(l: usize) -> String {
    format!("derived.blk.{l}.ssm_beta_alpha")
}

/// Which rows of a file's tensor a resident weight holds.
#[derive(Clone, Copy, Debug)]
enum Rows {
    All,
    /// All but the last `n`.
    Before(usize),
    /// The last `n`.
    Last(usize),
}

/// The file's rows behind layer `l`'s resident weight `name`, in order: the tensor of that name,
/// the merged `[qkv | z]` weight's part (`z`'s rows its last, as many as the output projection's
/// columns), or β's and α's stacks under the name the load gives their join. `None` where the file
/// holds none.
fn parts(file: &Split, l: usize, name: &str) -> Option<Vec<(String, Rows)>> {
    let has = |n: &String| file.find(n).is_some();
    let all = |n: String| vec![(n, Rows::All)];
    if name == beta_alpha(l) {
        let (joined, b, a) = (
            names::ssm_beta_alpha(l),
            names::ssm_beta(l),
            names::ssm_alpha(l),
        );
        return if has(&joined) {
            Some(all(joined))
        } else {
            (has(&b) && has(&a)).then(|| [all(b), all(a)].concat())
        };
    }
    if file.find(name).is_some() {
        return Some(all(name.to_owned()));
    }
    let merged = names::attn_qkv_gate(l);
    let z = usize::try_from(file.find(&names::ssm_out(l))?.1.dims[0]).ok()?;
    if !has(&merged) {
        None
    } else if name == names::attn_qkv(l) {
        Some(vec![(merged, Rows::Before(z))])
    } else if name == names::attn_gate(l) {
        Some(vec![(merged, Rows::Last(z))])
    } else {
        None
    }
}

/// The Q8_0 blocks of resident weight `name`'s rows of `k` values, a slice a row, off the file.
fn blocks<'f>(file: &'f Split, l: usize, name: &str, k: usize) -> Result<Vec<&'f [u8]>, GateError> {
    let row = k / 32 * BLOCK;
    let mut out = Vec::new();
    for (tensor, rows) in parts(file, l, name).ok_or_else(|| format!("{name}: not in the file"))? {
        let (_, t) = file.find(&tensor).ok_or("a tensor just found")?;
        if t.ty != GgmlType::Q8_0 || t.dims[0] != k as u64 {
            return Err(
                format!("{tensor}: {} rows of {}, not Q8_0 of {k}", t.ty, t.dims[0]).into(),
            );
        }
        let all: Vec<&[u8]> = file.data(&tensor)?.chunks_exact(row).collect();
        let cut = |tail: usize| {
            all.len()
                .checked_sub(tail)
                .ok_or_else(|| format!("{tensor}: {} rows, fewer than {tail}", all.len()))
        };
        match rows {
            Rows::All => out.extend(all),
            Rows::Before(n) => out.extend(&all[..cut(n)?]),
            Rows::Last(n) => out.extend(&all[cut(n)?..]),
        }
    }
    Ok(out)
}

/// `Σ bf(bf(d)·q)·xb` in f64 and `Σ |·|` of its terms: the tensor-core product exactly, each
/// operand rounded as the kernel rounds it (`q8_pair_bf16`: the block's scale, then scale times
/// code), the sums not rounded.
fn exact(row: &[u8], xb: &[f32]) -> (f64, f64) {
    let (mut sum, mut mag) = (0.0f64, 0.0f64);
    for (b, x) in row
        .as_chunks::<BLOCK>()
        .0
        .iter()
        .zip(xb.as_chunks::<32>().0)
    {
        let d = bf16_round(half_to_f32(u16::from_le_bytes([b[0], b[1]])));
        for (&q, &x) in b[2..].iter().zip(x) {
            let term = f64::from(bf16_round(d * f32::from(q as i8))) * f64::from(x);
            sum += term;
            mag += term.abs();
        }
    }
    (sum, mag)
}

/// One launch against its own operands.
struct Launch {
    /// Values of the pairs that are not the BF16 rounding of the row they were packed from.
    pairs_off: usize,
    /// The largest error over its bound, and the error over the output, both in RMS.
    worst: f64,
    rel: f64,
}

/// [derived] `s`'s launch: its pairs are its f32 rows' BF16 roundings bit for bit (or, where the
/// SwiGLU `h` wrote them, within one BF16 rounding of `silu(g)·u`), and each output within
/// `gamma(k/8 + 64)·Σ|w·x|` of the f64 product over those pairs and the file's weights: the launch
/// splits a row over eight warps, so a term passes at most `k/8` F32 additions in its warp and,
/// past it, the sums of the block's partials. No BF16 rounding is allowed for: the operands of the
/// host product carry them already.
fn launch(file: &Split, s: &NarrowSite, h: Option<Vec<f64>>) -> Result<Launch, GateError> {
    let k = s.xb.len();
    let rows = blocks(file, s.layer, &s.name, k)?;
    if rows.len() != s.y.len() {
        return Err(format!("{}: {} rows, {} outputs", s.name, rows.len(), s.y.len()).into());
    }
    let pairs_off = match (&s.x, h) {
        (Some(x), _) => x
            .iter()
            .zip(&s.xb)
            .filter(|(x, b)| bf16_round(**x).to_bits() != b.to_bits())
            .count(),
        (None, Some(h)) => h
            .iter()
            .zip(&s.xb)
            .filter(|(h, b)| {
                // The SiLU's F32 evaluation, under 2^-18, beside the one BF16 rounding.
                let near = (U_BF16 + 2f64.powi(-18)) * h.abs() + f64::from(f32::MIN_POSITIVE);
                let e = (f64::from(**b) - **h).abs();
                e > near || e.is_nan()
            })
            .count(),
        (None, None) => return Err(format!("{}: pairs no f32 row stands beside", s.name).into()),
    };
    let bound = gamma(k / 8 + 64);
    let threads = std::thread::available_parallelism()
        .map_or(1, usize::from)
        .min(16);
    let chunk = rows.len().div_ceil(threads);
    let parts: Vec<(f64, f64, f64)> = std::thread::scope(|scope| {
        let jobs: Vec<_> = rows
            .chunks(chunk)
            .zip(s.y.chunks(chunk))
            .map(|(rows, y)| {
                scope.spawn(move || {
                    let (mut worst, mut err2, mut sum2) = (0.0f64, 0.0f64, 0.0f64);
                    for (row, &y) in rows.iter().zip(y) {
                        let (sum, mag) = exact(row, &s.xb);
                        let e = (f64::from(y) - sum).abs();
                        // A NaN or a value where every term is zero counts as past any bound.
                        let of = e / (bound * mag);
                        worst = worst.max(match (e == 0.0, of.is_nan()) {
                            (true, _) => 0.0,
                            (_, true) => f64::INFINITY,
                            _ => of,
                        });
                        err2 += e * e;
                        sum2 += sum * sum;
                    }
                    (worst, err2, sum2)
                })
            })
            .collect();
        jobs.into_iter()
            .map(|j| j.join().expect("a host product's thread"))
            .collect()
    });
    let (worst, err2, sum2) = parts.into_iter().fold((0.0f64, 0.0, 0.0), |a, b| {
        (a.0.max(b.0), a.1 + b.1, a.2 + b.2)
    });
    Ok(Launch {
        pairs_off,
        worst,
        rel: (err2 / sum2).sqrt(),
    })
}

/// Every narrow launch of one step ([`launch`]), in the walk's order; the first past its bound is
/// named, and `print` prints each.
pub fn launches_hold(
    file: &Split,
    (label, sites): (&str, &[NarrowSite]),
    print: bool,
) -> Result<bool, GateError> {
    let (mut first, mut worst, mut rel) = (None, 0.0f64, 0.0f64);
    let y_of = |name: String| {
        let s = sites.iter().find(|s| s.name == name);
        s.map(|s| &s.y[..]).ok_or_else(|| {
            GateError::from(format!(
                "{name}: no narrow launch, and its SwiGLU wrote pairs"
            ))
        })
    };
    for s in sites {
        let h = match s.x {
            Some(_) => None,
            None => {
                let (g, u) = (
                    y_of(names::ffn_gate_shexp(s.layer))?,
                    y_of(names::ffn_up_shexp(s.layer))?,
                );
                let silu = |g: f64| g / (1.0 + (-g).exp());
                Some(
                    g.iter()
                        .zip(u)
                        .map(|(&g, &u)| silu(f64::from(g)) * f64::from(u))
                        .collect(),
                )
            }
        };
        let l = launch(file, s, h)?;
        let ok = l.pairs_off == 0 && l.worst <= 1.0;
        if print || !ok {
            println!(
                "narrow launch {label} {} ({}x{}): {} pairs off their rows, worst {:.3} of the F32 \
                 sum bound, rel_rms {:.3e} {}",
                s.name,
                s.y.len(),
                s.xb.len(),
                l.pairs_off,
                l.worst,
                l.rel,
                verdict(ok)
            );
        }
        if !ok && first.is_none() {
            first = Some(s.name.clone());
        }
        (worst, rel) = (worst.max(l.worst), rel.max(l.rel));
    }
    let ok = first.is_none() && !sites.is_empty();
    println!(
        "narrow launches {label}: {} against the f64 product of their own BF16 operands, worst \
         {worst:.3} of the F32 sum bound, largest rel_rms {rel:.3e}; first past it {first:?} {}",
        sites.len(),
        verdict(ok)
    );
    Ok(ok)
}
