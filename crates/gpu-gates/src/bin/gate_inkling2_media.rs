//! GPU gate for Inkling 2's image input on the CUDA text body (`inkling2::Body`, the media call
//! `MediaBody::prefill_media` and the load's `enable_media`): the rows of an image span enter the
//! prompt pass after the embedding norm and are never normed, every position takes the next one
//! (no M-RoPE), and the text beside them is the text call's. Tested with synthetic rows (seeded bf16
//! values, no tower): the claim is the hook's, not the tower's, so it does not wait for one.
//! Fixture tier only (`tools/ref/fixture-only.sh`): the clauses read the fixture's whole model, not
//! a set of its dumps, so the fixture is the file that carries them.
//!
//! The instrument is the media tap (`GpuModel::set_media_tap`): each pass's stream rows as the
//! first visit reads them, read back eagerly behind the embedding norm and the media copies, one
//! `(first position, rows)` entry a pass. The calls run at context [`CTX`] (passes of 512 rows):
//! the main call is [`N1`] ids with an image over 300..700 (it crosses the 512-row pass boundary)
//! and one over the call's last 40 rows; the second-call clause starts at position [`L1`] and its
//! images cross the second call's own boundary.
//!
//! 1. `media_text_load`: on a load that was never made a media load, a prompt of one span, the tap,
//!    and a read of the tap are each refused by name, the model stands at position 0 with no image
//!    held, and the call with no span through the media entry equals the plain call, id, logits
//!    and every visit's written stores bit for bit.
//! 2. `media_enable`: `enable_media` after a draft's taps are set is refused by name, a second one
//!    is refused by name, a draft's taps on a media load are refused by name (an image with a draft
//!    is refused), and the pass buffers take the bytes the plan reserves with and without the
//!    media load (`place::pass_bytes`: the staging is host memory, the buffers are untouched).
//! 3. `media_spans_refused`: at a position past 0, a span of no positions, one the call's end cuts,
//!    one with a short row, spans that overlap, spans out of order and a call of no id are each
//!    refused by name before anything runs: the model stands where it stood, holds no image, and
//!    the plain call that follows equals the run that made none of them, bit for bit.
//! 4. `media_rows_unnormed` (done-when ②): every image position's stream row is the span's bf16
//!    row widened to f32 bit for bit: the norm was not applied. Premises held with it: some image
//!    crosses the pass boundary, and no image position of the plain call's tap equals the input
//!    (the plain call's rows there are the normed embeddings).
//! 5. `media_text_rows` (done-when ①): every text position's stream row is the plain call's row
//!    at that position bit for bit (the copy lands on its own rows and no neighbour's); the key and
//!    value rows of every position before the first image equal the plain call's in every visit
//!    that holds them as written (the later positions attend the image, the earlier ones cannot).
//!    Premises: every image position's key/value row differs from the plain call's, and so do the
//!    logits.
//! 6. `media_rerun_record`: the same call again after a `reset` gives the same bits (id, logits,
//!    stores, tap), the sequence's record of images is the call's two spans at their absolute
//!    positions, and a `reset` empties it.
//! 7. `media_text_equal` (done-when ①): the media load's call with no span, tapped and untapped,
//!    equals the plain call of the unenabled load (clause 1's), fresh, after image calls and a
//!    `reset`, and a spanless call that follows an image call equals the plain call that follows
//!    the same image call.
//! 8. `media_second_call`: the call at position [`L1`] (a plain call before it), three times:
//!    two sets of rows at the same spans (the staging is rewritten: the second set's rows and not
//!    the first's are in the stream, the logits differ) and a set past every earlier call's rows
//!    (the staging grows); each image position's row is its span's row at the absolute position,
//!    each text position's row the plain call's, and the record holds the absolute positions.
//! 9. `media_cut_inside_image` (done-when ③): after a plain call and an image call that fills a
//!    call (rows 40..88), a rollback to 87 (inside the image and within the conv ring's reach, which
//!    the position rule alone would take) and to 60 are refused by name with the position, the
//!    record and the next step's logits as they were; a rollback to the image's end is taken; the
//!    keep rule's grant for 87, 60 and 40 is the image's first row (40) and for 88 is 88; a
//!    rollback to the image's first row is taken (a checkpoint stands there), the record is
//!    empty, and the next step's logits equal a run that never made the image call. A position
//!    strictly inside an image is reachable no other way: a call or a step starts where the
//!    stores stand, and a failed call stands nowhere until a reset (`Body::held`).
//!
//! Not here: the tower's rows (ivis2's gates), the serve seat's request (R4's gate), a placed load
//! (the fixture's whole-card load has the pass), and a call on a capturing stream (refused by name
//! in `prefill_media`, which the fixture's eager calls never meet).
//!
//! FAIL-first (2026-12-04): two mutated builds of the body, each run once a mutant, a switch
//! read at run time selecting it; each build with none selected passed all nine clauses, so the
//! switch changed nothing. The clauses each mutant turns red:
//!
//! - `Images::around` answering no position (the cut's refusal and the keep rule's fall back to
//!   the image's first row gone): `media_cut_inside_image` and nothing else.
//! - `Images::push` recording nothing: `media_rerun_record`, `media_second_call` (its record) and
//!   `media_cut_inside_image`.
//! - `reset` leaving the record of images: the same three.
//! - The media rows copied before the embedding norm, which then writes over them:
//!   `media_rows_unnormed` (0 of 440 rows), `media_text_rows` (its premise: no image position's
//!   key/value row differs from the plain call's) and `media_second_call`.
//! - A span staged at the call's own rows rather than the sequence's absolute positions (the
//!   call's first position dropped): `media_second_call` and nothing else, since the clauses that
//!   start at position 0 cannot see it.
//! - The runs of the pass before left planned (`plan` not clearing them): `media_text_rows`
//!   (412 of 660 text rows) and `media_second_call`: the stale copy lands on the next pass's text
//!   rows, which a clause that reads only image positions cannot see.
//! - The staging not rewritten after the first call: `media_second_call`.
//! - Each run copied one row late: the last run of a pass leaves its window, so the call itself
//!   ends in the named error `WindowMut::of_mut` and the gate ends red there, after three clauses,
//!   with no clause line for it.
//! - The spans not checked before the call runs: `media_spans_refused`.
//! - The text-load refusal removed from `media_unfit`: `media_text_load`.
//! - `enable_media` taking a load whose draft taps are set: `media_enable` (the first build of
//!   this mutant ended the gate by the named error of its second enabling, before the clause
//!   read it; the clause now reads that case itself, and the mutant turns `media_enable`).
//! - `set_draft_taps` taking taps on a media load: `media_enable`.

#[cfg(feature = "gpu")]
fn main() -> std::process::ExitCode {
    bloomery_gpu_gates::exit_with("gate_inkling2_media", gate::run())
}

#[cfg(feature = "gpu")]
mod gate {
    use bloomery_gpu::arch::inkling2::{Body, StoreHost};
    use bloomery_gpu::media::{MediaBody, MediaSpan};
    use bloomery_gpu::model::StepMode;
    use bloomery_gpu::{Gpu, GpuError, GpuModel};
    use bloomery_gpu_gates::tier::Tier;
    use bloomery_gpu_gates::{GateError, GateRng, bits_equal, checks_failed, open_split, verdict};
    use model::arch::Arch;
    use model::arch::inkling2::hparams::Hparams;
    use model::arch::inkling2::place::Inputs;
    use std::ops::Range;

    const NAME: &str = "gate_inkling2_media";
    const RECIPE: &str = "gate-inkling2-media";
    /// The load's context: passes of 512 rows, and rings of 1,536 rows that the calls below never
    /// wrap (the longest holds 1,420 positions).
    const CTX: usize = 2048;
    const SEED: u64 = 0x496e_6b32_6d65_6469;
    /// The main call's ids and the spans' positions in it: the first crosses the pass boundary at
    /// 512, the second ends the call.
    const N1: usize = 1100;
    const IMG1: [Range<usize>; 2] = [300..700, 1060..1100];
    /// The second-call clause: a plain call of `L1` ids, then a call of `N2` ids whose spans (in
    /// the call's own positions) cross its own pass boundary at 512; the third set's second span
    /// holds more rows than every call before it staged.
    const L1: usize = 520;
    const N2: usize = 900;
    const C: Range<usize> = 10..60;
    const D: Range<usize> = 480..560;
    const E: Range<usize> = 100..880;
    /// The spanless call that follows an image call in clause 7.
    const N_TAIL: usize = 30;

    fn clause(name: &str, pass: bool, detail: &str) -> bool {
        println!("{} {name}: {detail}", verdict(pass));
        pass
    }

    /// Whether `r` is an error whose text holds every one of `phrases`; the text.
    fn names<T>(r: Result<T, GpuError>, phrases: &[&str]) -> (bool, String) {
        match r {
            Ok(_) => (false, "no error".to_string()),
            Err(e) => {
                let text = e.to_string();
                (phrases.iter().all(|p| text.contains(p)), text)
            }
        }
    }

    /// One span of a call: its positions in the call and its bf16 rows.
    struct Img {
        at: Range<usize>,
        rows: Vec<u16>,
    }

    /// A bf16 value's bits: the high half of the f32's (any such pattern is a bf16 value).
    fn bf16(x: f32) -> u16 {
        (x.to_bits() >> 16) as u16
    }

    /// The f32 a bf16 value is, written out here: the value's bits over 16 zero bits.
    fn widen(b: u16) -> f32 {
        f32::from_bits(u32::from(b) << 16)
    }

    /// Seeded rows for each span of `ats`, `w` values a row, in [-2, 2).
    fn images(rng: &mut GateRng, ats: &[Range<usize>], w: usize) -> Vec<Img> {
        ats.iter()
            .map(|at| Img {
                at: at.clone(),
                rows: (0..at.len() * w)
                    .map(|_| bf16(rng.uni(-2.0, 2.0)))
                    .collect(),
            })
            .collect()
    }

    fn spans(imgs: &[Img]) -> Vec<MediaSpan<'_>> {
        imgs.iter()
            .map(|i| MediaSpan {
                at: i.at.clone(),
                rows: &i.rows,
            })
            .collect()
    }

    /// A span of `rows` over the positions `at`, whatever their number.
    fn span(at: Range<usize>, rows: &[u16]) -> MediaSpan<'_> {
        MediaSpan { at, rows }
    }

    /// A refused call: its label, ids, spans and the phrases the error holds.
    type Case<'a> = (
        &'static str,
        &'a [u32],
        Vec<MediaSpan<'a>>,
        &'static [&'static str],
    );

    fn case<'a>(
        label: &'static str,
        ids: &'a [u32],
        spans: Vec<MediaSpan<'a>>,
        phrases: &'static [&'static str],
    ) -> Case<'a> {
        (label, ids, spans, phrases)
    }

    fn ids_of(rng: &mut GateRng, n: usize, vocab: usize) -> Vec<u32> {
        (0..n).map(|_| rng.below(vocab) as u32).collect()
    }

    fn rms(x: &[f32]) -> f64 {
        (x.iter().map(|&v| f64::from(v) * f64::from(v)).sum::<f64>() / x.len().max(1) as f64).sqrt()
    }

    /// What a call leaves: the argmax, the logits row, every visit's stores, and with the tap
    /// armed the stream rows of the call's positions as the first visit reads them.
    struct Called {
        /// The call's first position and the position after its last.
        first: usize,
        end: usize,
        id: u32,
        logits: Vec<f32>,
        stores: Vec<StoreHost>,
        /// `w` values a position from `first` on; empty with no tap.
        rows: Vec<f32>,
        w: usize,
        /// The passes the tap held.
        passes: usize,
    }

    impl Called {
        fn row(&self, p: usize) -> &[f32] {
            let i = p - self.first;
            &self.rows[i * self.w..(i + 1) * self.w]
        }
    }

    /// The tap's passes as one run of rows over the call's positions: each pass's first position is
    /// where the pass before ended, and together they cover the call once.
    fn flatten(
        tap: &[(usize, Vec<f32>)],
        w: usize,
        first: usize,
        n: usize,
    ) -> Result<Vec<f32>, GateError> {
        let mut out: Vec<f32> = Vec::with_capacity(n * w);
        for (at, rows) in tap {
            if *at != first + out.len() / w || rows.len() % w != 0 {
                return Err(format!(
                    "{NAME}: the tap's pass at position {at} after {} rows of the call from {first}",
                    out.len() / w
                )
                .into());
            }
            out.extend_from_slice(rows);
        }
        if out.len() != n * w {
            return Err(format!(
                "{NAME}: the tap holds {} rows of a call of {n}",
                out.len() / w
            )
            .into());
        }
        Ok(out)
    }

    fn stores(m: &mut GpuModel<Body>) -> Result<Vec<StoreHost>, GateError> {
        let (gpu, _, body) = m.body_parts(NAME)?;
        Ok(body.stores_to_host(gpu.stream())?)
    }

    /// One call from the model's position: `ids` through the plain prompt pass (`images` is
    /// `None`) or through the media entry (`Some`: no span at all is the call with no span), with
    /// the tap armed when `tapped`.
    fn call(
        m: &mut GpuModel<Body>,
        w: usize,
        ids: &[u32],
        images: Option<&[Img]>,
        tapped: bool,
    ) -> Result<Called, GateError> {
        let first = m.pos() as usize;
        if tapped {
            m.set_media_tap(true)?;
        }
        let id = match images {
            Some(im) => <Body as MediaBody>::prefill_media(m, ids, &spans(im))?,
            None => m.prompt_pass(ids)?,
        };
        let (rows, passes) = if tapped {
            let tap = m.take_media_tap()?;
            m.set_media_tap(false)?;
            (flatten(&tap, w, first, ids.len())?, tap.len())
        } else {
            (Vec::new(), 0)
        };
        Ok(Called {
            first,
            end: first + ids.len(),
            id,
            logits: m.logits()?,
            stores: stores(m)?,
            rows,
            w,
            passes,
        })
    }

    /// Whether two calls left the same bits: the argmax, the logits, and every visit's written
    /// key and value rows and conv rings.
    fn same_called(a: &Called, b: &Called) -> bool {
        a.id == b.id
            && bits_equal(&a.logits, &b.logits)
            && a.end == b.end
            && a.stores.iter().zip(&b.stores).all(|(x, y)| {
                let rows = a.end.min(x.rows);
                let heads = x.k.len() / (x.rows * 128);
                (0..heads).all(|h| {
                    let at = h * x.rows * 128..(h * x.rows + rows) * 128;
                    x.k[at.clone()] == y.k[at.clone()] && x.v[at.clone()] == y.v[at]
                }) && bits_equal(&x.conv, &y.conv)
            })
    }

    /// Whether position `r`'s key and value rows (every head) are the same bits in `a` and `b`.
    fn kv_row_eq(a: &StoreHost, b: &StoreHost, r: usize) -> bool {
        let heads = a.k.len() / (a.rows * 128);
        (0..heads).all(|h| {
            let at = (h * a.rows + r) * 128..(h * a.rows + r + 1) * 128;
            a.k[at.clone()] == b.k[at.clone()] && a.v[at.clone()] == b.v[at]
        })
    }

    /// The stores that hold every position below `written` at its own row (a plane, or a ring that
    /// has not wrapped).
    fn whole(s: &[StoreHost], written: usize) -> impl Iterator<Item = usize> + '_ {
        s.iter()
            .enumerate()
            .filter(move |(_, x)| x.rows >= written)
            .map(|(i, _)| i)
    }

    /// Whether the key and value rows of positions `0..prefix` are the same bits in every store
    /// that holds them as written; the stores compared.
    fn prefix_same(a: &Called, b: &Called, prefix: usize) -> (bool, usize) {
        let idx: Vec<usize> = whole(&a.stores, a.end).collect();
        let eq = idx
            .iter()
            .all(|&i| (0..prefix).all(|r| kv_row_eq(&a.stores[i], &b.stores[i], r)));
        (eq, idx.len())
    }

    /// How many of `positions` have a key or value row in the first whole store that differs
    /// between `a` and `b`.
    fn differing(a: &Called, b: &Called, positions: impl Iterator<Item = usize>) -> usize {
        let Some(i) = whole(&a.stores, a.end).next() else {
            return 0;
        };
        positions
            .filter(|&p| !kv_row_eq(&a.stores[i], &b.stores[i], p))
            .count()
    }

    /// The image positions of `imgs`, each with the span's row it is (the span's rows widened).
    fn want_rows(imgs: &[Img], w: usize, shift: usize) -> Vec<(usize, Vec<f32>)> {
        imgs.iter()
            .flat_map(|im| {
                im.at.clone().enumerate().map(move |(i, p)| {
                    (
                        shift + p,
                        im.rows[i * w..(i + 1) * w]
                            .iter()
                            .map(|&b| widen(b))
                            .collect(),
                    )
                })
            })
            .collect()
    }

    /// The images the live sequence holds, as the absolute positions of their rows.
    fn record(imgs: &[Img], shift: usize) -> Vec<Range<u32>> {
        imgs.iter()
            .map(|i| (shift + i.at.start) as u32..(shift + i.at.end) as u32)
            .collect()
    }

    /// Clauses 1 and 2 on the load as it was opened: the refusals of a text load, the spanless
    /// call, then the media load's enabling. Returns the plain call (the text load's).
    fn text_load(
        m: &mut GpuModel<Body>,
        w: usize,
        ids: &[u32],
        imgs: &[Img],
        planned: u64,
    ) -> Result<(Vec<bool>, Called), GateError> {
        let base = call(m, w, ids, None, false)?;
        let made_text = m.body(NAME)?.pass_made_bytes() as u64;
        m.reset()?;
        let (named, text) = names(
            <Body as MediaBody>::prefill_media(m, ids, &spans(imgs)),
            &["media spans on a text load", "enable_media"],
        );
        let refusal = <Body as MediaBody>::media_refusal(m, imgs.len());
        let refusal_named = refusal.as_deref().is_some_and(|s| s.contains("text load"))
            && <Body as MediaBody>::media_refusal(m, 0).is_none();
        let (tap_named, tap_text) =
            names(m.set_media_tap(true), &["set_media_tap", "enable_media"]);
        let (take_named, _) = names(m.take_media_tap(), &["take_media_tap"]);
        let stands = m.pos() == 0 && m.image_rows()?.is_empty() && !m.body(NAME)?.takes_media();
        let spanless = call(m, w, ids, Some(&[]), false)?;
        let equal = same_called(&base, &spanless);
        let first = clause(
            "media_text_load",
            named && refusal_named && tap_named && take_named && stands && equal,
            &format!(
                "a prompt of {} spans refused by name {named} ({text}), the seat's refusal \
                 {refusal_named}, the tap armed {tap_named} ({tap_text}), the tap read {take_named}, \
                 position 0 and no image held {stands}; the call with no span equals the plain \
                 call (id {}, logits, written stores) {equal}",
                imgs.len(),
                base.id
            ),
        );

        // Enabling: a draft's taps, twice, the draft's taps on a media load, the reserve.
        let nv = m.body(NAME)?.visit_table().len();
        m.reset()?;
        m.set_draft_taps(&[nv])?;
        let (draft_named, draft_text) = names(m.enable_media(), &["enable_media", "no draft"]);
        m.set_draft_taps(&[])?;
        // A load that took the enabling beside the taps (the refusal gone) is the clause's red,
        // not a second enabling to make.
        if !m.body(NAME)?.takes_media() {
            m.enable_media()?;
        }
        let takes = m.body(NAME)?.takes_media();
        let (twice_named, twice_text) = names(m.enable_media(), &["enable_media", "no media yet"]);
        let (taps_named, taps_text) =
            names(m.set_draft_taps(&[nv]), &["set_draft_taps", "text load"]);
        let made_media = m.body(NAME)?.pass_made_bytes() as u64;
        let second = clause(
            "media_enable",
            draft_named
                && takes
                && twice_named
                && taps_named
                && made_text == planned
                && made_media == planned,
            &format!(
                "enabling after a draft's taps refused by name {draft_named} ({draft_text}), a \
                 second enabling {twice_named} ({twice_text}), a draft's taps on the media load \
                 {taps_named} ({taps_text}); the pass allocates {made_text} B before and \
                 {made_media} B after the media load, the plan reserves {planned} B"
            ),
        );
        Ok((vec![first, second], base))
    }

    /// Clause 3.
    fn spans_refused(m: &mut GpuModel<Body>, w: usize, ids: &[u32]) -> Result<bool, GateError> {
        let (head, tail) = (&ids[..20], &ids[20..60]);
        m.reset()?;
        call(m, w, head, Some(&[]), false)?;
        let clean = call(m, w, tail, Some(&[]), false)?;
        m.reset()?;
        call(m, w, head, Some(&[]), false)?;
        let ones = |n: usize| vec![0x3f80u16; n];
        let (r5, r10, r20, short) = (ones(5 * w), ones(10 * w), ones(20 * w), ones(10 * w - 1));
        let none: &[u32] = &[];
        let cases = [
            case(
                "no position",
                tail,
                vec![span(5..5, &[])],
                &["a media span of 0 positions at 5..5"],
            ),
            case(
                "cut by the call's end",
                tail,
                vec![span(30..50, &r20)],
                &[
                    "a media span of 20 positions at 30..50 of a prompt of 40 ids",
                    "whole or not at all",
                ],
            ),
            case(
                "a short row",
                tail,
                vec![span(10..20, &short)],
                &[
                    "a media span of 10 positions at 10..20",
                    "whole or not at all",
                ],
            ),
            case(
                "overlapping",
                tail,
                vec![span(10..20, &r10), span(15..25, &r10)],
                &["the media spans [10..20, 15..25]", "disjoint"],
            ),
            case(
                "out of order",
                tail,
                vec![span(20..30, &r10), span(5..10, &r5)],
                &["the media spans [20..30, 5..10]", "disjoint"],
            ),
            case("no id", none, vec![], &["a media prompt of no ids"]),
        ];
        let mut miss = Vec::new();
        for (label, ids, sp, phrases) in &cases {
            let (named, text) = names(<Body as MediaBody>::prefill_media(m, ids, sp), phrases);
            let stands = m.pos() == 20 && m.image_rows()?.is_empty();
            if !(named && stands) {
                miss.push(format!("{label}: named {named} ({text}), stands {stands}"));
            }
        }
        let after = call(m, w, tail, Some(&[]), false)?;
        let equal = same_called(&clean, &after);
        Ok(clause(
            "media_spans_refused",
            miss.is_empty() && equal,
            &format!(
                "{} calls at position 20 refused by name before anything ran (the model stood at \
                 20 and held no image){}; the plain call after them equals the run that made none \
                 {equal}",
                cases.len(),
                if miss.is_empty() {
                    String::new()
                } else {
                    format!(", MISSES: {}", miss.join("; "))
                }
            ),
        ))
    }

    /// Clauses 4 to 6.
    fn injection(
        m: &mut GpuModel<Body>,
        w: usize,
        ids: &[u32],
        imgs: &[Img],
    ) -> Result<Vec<bool>, GateError> {
        let n = ids.len();
        let pass_rows = m.body(NAME)?.pass_rows();
        m.reset()?;
        let plain = call(m, w, ids, Some(&[]), true)?;
        m.reset()?;
        let media = call(m, w, ids, Some(imgs), true)?;
        let held = m.image_rows()?;
        m.reset()?;
        let again = call(m, w, ids, Some(imgs), true)?;
        let held_again = m.image_rows()?;
        m.reset()?;
        let cleared = m.image_rows()?.is_empty();

        let want = want_rows(imgs, w, 0);
        let crosses = imgs.iter().any(|im| {
            (1..=n / pass_rows).any(|k| im.at.start < k * pass_rows && k * pass_rows < im.at.end)
        });
        let unnormed = want
            .iter()
            .filter(|(p, r)| bits_equal(media.row(*p), r))
            .count();
        let normed_equal = want
            .iter()
            .filter(|(p, r)| bits_equal(plain.row(*p), r))
            .count();
        let (in_rms, plain_rms) = (
            rms(&want
                .iter()
                .flat_map(|(_, r)| r.iter().copied())
                .collect::<Vec<_>>()),
            rms(&want
                .iter()
                .flat_map(|(p, _)| plain.row(*p).iter().copied())
                .collect::<Vec<_>>()),
        );
        let c4 = clause(
            "media_rows_unnormed",
            unnormed == want.len()
                && normed_equal == 0
                && crosses
                && media.passes == n.div_ceil(pass_rows),
            &format!(
                "{unnormed} of {} image positions hold the span's row widened, bit for bit; the \
                 plain call's rows there equal the input in {normed_equal} (row rms: input \
                 {in_rms:.4}, the plain call's normed rows {plain_rms:.4}); an image crosses a \
                 pass boundary {crosses}; the tap held {} passes of {n} rows",
                want.len(),
                media.passes
            ),
        );

        let in_img = |p: usize| imgs.iter().any(|im| im.at.contains(&p));
        let text: Vec<usize> = (0..n).filter(|&p| !in_img(p)).collect();
        let text_eq = text
            .iter()
            .filter(|&&p| bits_equal(media.row(p), plain.row(p)))
            .count();
        let prefix = imgs.first().map_or(0, |i| i.at.start);
        let (pre_eq, compared) = prefix_same(&media, &plain, prefix);
        let differ = differing(&media, &plain, want.iter().map(|(p, _)| *p));
        let logits_differ = !bits_equal(&media.logits, &plain.logits);
        let c5 = clause(
            "media_text_rows",
            text_eq == text.len()
                && pre_eq
                && compared > 0
                && differ == want.len()
                && logits_differ,
            &format!(
                "{text_eq} of {} text positions' stream rows equal the plain call's; the key and \
                 value rows of positions 0..{prefix} equal it in {compared} stores {pre_eq}; \
                 premises: {differ} of {} image positions' key/value rows differ from it, the \
                 logits differ {logits_differ}",
                text.len(),
                want.len()
            ),
        );

        let rerun = same_called(&media, &again) && bits_equal(&media.rows, &again.rows);
        let expect = record(imgs, 0);
        let c6 = clause(
            "media_rerun_record",
            rerun && held == expect && held_again == expect && cleared,
            &format!(
                "the call again after a reset gives the same bits {rerun}; the record after it is \
                 {held:?} then {held_again:?} (want {expect:?}), emptied by a reset {cleared}"
            ),
        );
        Ok(vec![c4, c5, c6])
    }

    /// Clause 7: the call with no span is the text call's.
    fn text_equal(
        m: &mut GpuModel<Body>,
        w: usize,
        ids: &[u32],
        imgs: &[Img],
        tail: &[u32],
        base: &Called,
    ) -> Result<bool, GateError> {
        m.reset()?;
        let fresh = call(m, w, ids, Some(&[]), true)?;
        m.reset()?;
        call(m, w, ids, Some(imgs), false)?;
        m.reset()?;
        let after_tapped = call(m, w, ids, Some(&[]), true)?;
        m.reset()?;
        let after = call(m, w, ids, Some(&[]), false)?;
        m.reset()?;
        let after_plain = call(m, w, ids, None, false)?;
        let eq = [&fresh, &after_tapped, &after, &after_plain]
            .iter()
            .map(|c| same_called(base, c))
            .collect::<Vec<_>>();
        // The call after an image call: the spanless media entry against the plain pass.
        m.reset()?;
        call(m, w, ids, Some(imgs), false)?;
        let via_media = call(m, w, tail, Some(&[]), false)?;
        m.reset()?;
        call(m, w, ids, Some(imgs), false)?;
        let via_plain = call(m, w, tail, None, false)?;
        let tail_eq = same_called(&via_media, &via_plain);
        Ok(clause(
            "media_text_equal",
            eq.iter().all(|&e| e) && tail_eq,
            &format!(
                "the text load's plain call = the media load's call with no span, fresh tapped {} \
                 / after an image call and a reset, tapped {} and untapped {} / the plain pass {}; \
                 the {} ids after an image call: spanless media entry = plain pass {tail_eq}",
                eq[0],
                eq[1],
                eq[2],
                eq[3],
                tail.len()
            ),
        ))
    }

    /// Clause 8.
    fn second_call(
        m: &mut GpuModel<Body>,
        w: usize,
        (ids_a, ids_b): (&[u32], &[u32]),
        rng: &mut GateRng,
    ) -> Result<bool, GateError> {
        let sets = [
            ("set 1", images(rng, &[C, D], w)),
            ("set 2", images(rng, &[C, D], w)),
            ("grown", images(rng, &[C, E], w)),
        ];
        m.reset()?;
        call(m, w, ids_a, Some(&[]), false)?;
        let reference = call(m, w, ids_b, None, true)?;
        let mut notes = Vec::new();
        let mut all = reference.first == L1;
        let mut runs: Vec<Called> = Vec::new();
        for (label, set) in &sets {
            m.reset()?;
            call(m, w, ids_a, Some(&[]), false)?;
            let c = call(m, w, ids_b, Some(set), true)?;
            let want = want_rows(set, w, L1);
            let got = want
                .iter()
                .filter(|(p, r)| bits_equal(c.row(*p), r))
                .count();
            let in_img = |p: usize| {
                set.iter()
                    .any(|im| L1 + im.at.start <= p && p < L1 + im.at.end)
            };
            let text: Vec<usize> = (c.first..c.end).filter(|&p| !in_img(p)).collect();
            let text_eq = text
                .iter()
                .filter(|&&p| bits_equal(c.row(p), reference.row(p)))
                .count();
            let held = m.image_rows()?;
            let ok = c.first == L1
                && got == want.len()
                && text_eq == text.len()
                && held == record(set, L1);
            notes.push(format!(
                "{label}: from {}, {got} of {} image rows at their absolute positions, {text_eq} of \
                 {} text rows the plain call's, record {held:?}",
                c.first,
                want.len(),
                text.len()
            ));
            all &= ok;
            runs.push(c);
        }
        let rewritten = {
            let (a, b) = (&runs[0], &runs[1]);
            let want = want_rows(&sets[0].1, w, L1);
            !bits_equal(&a.logits, &b.logits)
                && want.iter().all(|(p, _)| !bits_equal(a.row(*p), b.row(*p)))
        };
        all &= rewritten;
        Ok(clause(
            "media_second_call",
            all,
            &format!(
                "a call at position {L1}: {}; the second set's rows and logits differ from the \
                 first's at the same spans {rewritten}",
                notes.join("; ")
            ),
        ))
    }

    /// Clause 9.
    fn cut_inside(
        m: &mut GpuModel<Body>,
        w: usize,
        ids: &[u32],
        rng: &mut GateRng,
    ) -> Result<bool, GateError> {
        let (a, b, x) = (&ids[..40], &ids[40..88], ids[88]);
        let img = images(rng, std::slice::from_ref(&(0..48)), w);
        let stage = |m: &mut GpuModel<Body>| -> Result<(), GateError> {
            m.reset()?;
            call(m, w, a, Some(&[]), false)?;
            call(m, w, b, Some(&img), false)?;
            Ok(())
        };
        stage(m)?;
        m.step(&[x])?;
        let after_image = m.logits()?;
        m.reset()?;
        call(m, w, a, None, false)?;
        m.step(&[x])?;
        let before_image = m.logits()?;

        stage(m)?;
        let rows: Vec<Range<u32>> = std::iter::once(40..88).collect();
        let standing = m.pos() == 88 && m.image_rows()? == rows;
        let floor = m.body(NAME)?.rollback_floor();
        let (held, grants) = {
            let body = m.body(NAME)?;
            let grants: Vec<u32> = [87u32, 60, 40, 88]
                .iter()
                .map(|&n| body.kept(n, 88).at)
                .collect();
            (body.checkpoints().positions(), grants)
        };
        let (r87, t87) = names(m.rollback(87), &["inside the image at rows 40..88", "87"]);
        let (r60, _) = names(m.rollback(60), &["inside the image at rows 40..88", "60"]);
        let stands = m.pos() == 88 && m.image_rows()? == rows;
        let at_end = m.rollback(88).is_ok() && m.pos() == 88 && m.image_rows()? == rows;
        m.step(&[x])?;
        let untouched = bits_equal(&m.logits()?, &after_image);

        stage(m)?;
        m.rollback(40)?;
        let (pos, empty) = (m.pos(), m.image_rows()?.is_empty());
        m.step(&[x])?;
        let to_start = pos == 40 && empty && bits_equal(&m.logits()?, &before_image);
        Ok(clause(
            "media_cut_inside_image",
            standing
                && floor <= 87
                && grants == [40, 40, 40, 88]
                && r87
                && r60
                && stands
                && at_end
                && untouched
                && to_start,
            &format!(
                "image at rows 40..88, rollback floor {floor}, checkpoints {held:?}: a rollback to \
                 87 refused by name {r87} ({t87}) and to 60 {r60}, the model stood at 88 with the \
                 record as it was {stands}, a rollback to the image's end taken {at_end}, the next \
                 step's logits as a run that made no cut {untouched}; the keep rule's grants for \
                 87, 60, 40 and 88 are {grants:?} (want [40, 40, 40, 88]); a rollback to 40 taken \
                 with the record emptied, and the next step's logits equal a run that never made \
                 the image call {to_start}"
            ),
        ))
    }

    pub fn run() -> Result<(), GateError> {
        if Tier::from_env()? != Tier::Fixture {
            return Err(format!(
                "{NAME}: the clauses read the fixture's whole model, so the gate runs the fixture \
                 tier: BLOOMERY_TIER=fixture just {RECIPE}"
            )
            .into());
        }
        let split = open_split(Arch::Inkling2, RECIPE)?;
        let hp = Hparams::read(&split).map_err(|e| format!("{NAME}: the file's header: {e}"))?;
        let planned = Inputs::describe(&split)
            .and_then(|i| i.pass_reserve(CTX as u64, bloomery_gpu::NATIVE_FP4))
            .map_err(|e| format!("{NAME}: the plan's pass reserve: {e}"))?;
        let (w, vocab) = (hp.n_embd, hp.n_vocab_unpadded);
        let gpu = Gpu::new()?;
        println!(
            "{NAME}: device {} — fixture, width {w}, context {CTX}",
            gpu.device_name()?
        );
        let mut m = GpuModel::<Body>::open(gpu, split, CTX)?;
        m.set_mode(StepMode::Eager);
        println!(
            "{NAME}: pass rows {}, the main call {N1} ids with images over {IMG1:?}",
            m.body(NAME)?.pass_rows()
        );

        let mut rng = GateRng(SEED);
        let ids = ids_of(&mut rng, N2.max(N1) + L1, vocab);
        let imgs1 = images(&mut rng, &IMG1, w);
        let mut results = Vec::new();
        let (text, base) = text_load(&mut m, w, &ids[..N1], &imgs1, planned)?;
        results.extend(text);
        results.push(spans_refused(&mut m, w, &ids)?);
        results.extend(injection(&mut m, w, &ids[..N1], &imgs1)?);
        results.push(text_equal(
            &mut m,
            w,
            &ids[..N1],
            &imgs1,
            &ids[N1..N1 + N_TAIL],
            &base,
        )?);
        results.push(second_call(
            &mut m,
            w,
            (&ids[..L1], &ids[L1..L1 + N2]),
            &mut rng,
        )?);
        results.push(cut_inside(&mut m, w, &ids, &mut rng)?);

        let failed = results.iter().filter(|p| !**p).count();
        println!(
            "{NAME}: {} — {} clauses, {failed} failed",
            verdict(failed == 0),
            results.len()
        );
        if failed == 0 {
            Ok(())
        } else {
            Err(checks_failed())
        }
    }
}
