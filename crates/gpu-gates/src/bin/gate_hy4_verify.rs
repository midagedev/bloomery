//! The Hy4-flash verify gate: `runtime::Verify` over a placed load of the fixture file (five layers,
//! the cut [0, 1, 6, 11, 41]: sparse + dense, sparse + engram + routed, window, window + engram,
//! sparse; window 64, top-k 64) whose routed layers hold experts on the card and on the host, and
//! over the whole-card load. The contract is bit for bit, so no clause has a band but the one under
//! a residency machine.
//!
//! Every clause runs from the starts of [`STARTS`]: rows that wrap the window ring inside the pass
//! (and split a pool), rows that split a pool with no wrap, and rows that wrap the index ring.
//!
//! - `verify_is_steps`: a verify of each width 2 to 8 against as many decode steps of the same ids:
//!   every row's argmax and logits, and after the whole commit everything the stores hold that a
//!   later launch reads (`Body::live_stores`: the cache rows, the open pool's index rows, the
//!   closed pools' keys, the window rings, the engram history, the position), in graph and, for one
//!   width, in eager mode.
//! - `commit_takes_back`: each width and each accepted count from 1 to it, the refused rows' ids
//!   wrong ones: the stores after the commit against those of the accepted ids stepped, then
//!   [`AFTER`] steps' ids and logits, and the stores again.
//! - `the_clause_reads_each_store`: the same with one store left out of the take-back
//!   ([`LeaveOut`]): the comparison must find it, in that store, for the window ring, the open
//!   pool's rows and the engram history (the negative controls: a clause that passes them reads
//!   nothing).
//! - `windows_follow_windows`: [`CHAIN`] passes one after another, their widths (a width of 1 is a
//!   step) and accepted counts cycling, against the accepted ids stepped.
//! - `a_window_crosses_a_page`: a widest pass from [`PAGE_START`], whose rows end past the cache
//!   rooms' first page: the first call to reach the next one, which the prompt left unbacked, is as
//!   many steps; then `commit_takes_back` there.
//! - `a_window_ends_the_context`: `verify_is_steps` at the widest pass whose last row takes the
//!   context's last position; then one row more is refused by name, by a step, by a verify and by the
//!   draft's fit.
//! - `a_cut_after_windows`: windows with refused rows, then a cut to the prompt's checkpoint, one id
//!   before its end, and that id again: its argmax, the steps after it and the stores are the
//!   prompt's own. From a checkpoint at a pool's end and from one inside a pool.
//! - `a_swap_keeps_the_waiting_verify`: the session refuses a change of slot by name while a verify
//!   waits. The model under it takes one: another slot's prompt and steps, then back: the first slot
//!   holds every row of its verify and steps on as the steps do, the other slot what its own prompt
//!   leaves.
//! - `a_waiting_verify_is_dropped`: a verify never committed, then a reset: the next prompt and its
//!   steps are the first ones'.
//! - `a_state_put_back_is_the_sequence`: the sequence of a prompt and two kept rows of a verify, saved
//!   ([`bloomery_gpu_hy4::seq`]), three rows into an open pool, from each start and from [`WRAPPED`], whose
//!   pool lies over the index ring's end: after the save, and after another prompt and its steps took the
//!   stores and the state was put back, from the host and from its bytes, [`AFTER`] steps' ids, logits and
//!   stores are those of the sequence nobody saved. The order is a server's: a verify, its commit
//!   (`Session::commit`: the refused rows taken back in the body, then the kept ones said to the host), and
//!   only then the save. The same where the body's half of the commit still waits at the save, the kept rows
//!   already said to the host: the save commits every row. No server saves there: a served pass commits its
//!   verify before it returns. The state holds the bytes [`seq_save_bytes`] counts without reading the card,
//!   and at most what the plan counts for it ([`seq::seq_bytes`]). Mutants in `crates/gpu-hy4/src/seq.rs`:
//!   `Body::settled` without its `apply_cut` (the window rings' rows of the verify that waits);
//!   `Body::stand` with `stands_at(n, None)` (the engram history) and `Body::lend` without its
//!   `Spans::by_pool` (the pooled keys), which no other clause sees; `Tail::put_back` without its
//!   `copy_index_row` (the open pool) and `ring_window`'s `window` one row less, which `a_cut_after_windows`
//!   sees too.
//! - `a_branch_goes_back_to_a_message`: a prompt told that a user's message opens at [`TURN_AT`] keeps a
//!   point there and one before its last id, and its saved state carries both. Another text from there on, after
//!   a cut of the sequence itself and after a prefix of the saved state was put back behind another prompt, gives the
//!   ids, the logits and the stores of that text read from the start. Mutant: `Body::marks` without its turns.
//! - `a_state_with_an_image_is_the_sequence`: a text prompt's call and a step, then a call whose last
//!   [`IMAGE_ROWS`] positions take given rows, so the window rings, the open pool and every id of the engram
//!   history are an image's at the save: put back as `a_state_put_back_is_the_sequence`'s, it goes on as the
//!   sequence nobody saved, the history dead at once. The fixture has no tower: the rows are the clause's own, so
//!   it holds the stores and the dead ids, and neither a tower's rows nor the image's key, which is the server's
//!   (`serve::media`). Mutant: `Tail::put_back` of `crates/gpu-hy4/src/seq.rs` giving a dead id back as id 0,
//!   which no clause of text alone sees.
//! - `an_image_call_leaves_its_ends`: that call leaves a point at its start and at its end and none inside it, and
//!   takes none for the start of a user's message, which an earlier call was told. After [`AFTER`] steps a cut to
//!   its end goes on as before, and so does the call read again after a cut to its start. Mutants in
//!   `Body::prefill_media` of `crates/gpu-hy4/src/batch/pass.rs`: either `point(m)?` left out, and
//!   `body.turns.clear()` left out (a saved state then carries the start too).
//! - `a_state_partly_on_the_host`: a whole-card load whose cache rooms spill (`BLOOMERY_KV_HOST=spill`) reads a
//!   prompt of [`WRAPPED`]'s ids, the card filled up to the margin after the first [`CARD_IDS`]: each room's first
//!   page is the card's and its second the host's. Its saved bytes are those of a load with every page on the card,
//!   and it comes back as that load goes on: onto pages of both kinds, and with the card's bytes given back onto
//!   the card's alone. Skipped by name where the card and the host are one memory. Mutant: `Body::open_rooms`
//!   handing `Body::load` the backings `KvBackings::CARD`, whose rooms hold no host page.
//! - `a_foreign_state_is_refused`: the placed load's saved bytes on the whole-card load, whose context is
//!   another: refused by name, its sequence as it was. Its own bytes cut one short: refused by name, the
//!   model untouched when they are only read, empty and fit for a prompt when they were being put back.
//!   Mutant: `Body::load` naming its state by `ctx.max(4_096)` positions.
//! - `lookup_is_undrafted`: the lookup draft's windows (`Session::with_draft`) against [`DRAFTED`]
//!   plain steps, twice: from the prompt's own ids, and from a context that holds the answer ahead
//!   of the prompt, whose proposals are kept. The same ids both times.
//! - `whole_card_verify_is_steps`: `verify_is_steps` and `commit_takes_back` at the widest pass on
//!   the load with no host share (`arm_verify`, whose second call is refused by name).
//! - `second_stream_is_steps`: the same with passes that run the output gate's projection and the shared expert on a
//!   stream beside the chain, as an integrated device's do unasked, opened here on any card
//!   (`Body::set_verify_stream`): every width as the card runs it on a whole-card load and on the placed one, whose
//!   layers with a host share keep one stream while the others fork (the forks of a pass are counted: two a routed
//!   layer with no host share, one a dense layer), then on a whole-card load the narrowest and the widest pass with
//!   each fork held back past what the chain runs beside it ([`SecondStream::Late`]), so that a launch of the chain
//!   that reads the fork's rows ahead of the join reads old ones. The forms the fork writes are inside the reserve,
//!   and the stream is not changed after a pass. Two things it does not see. The fixture's shared expert is 256 wide
//!   beside latent rows of 1,536, where the released model has both at 1,536: a fork that wrote the chain's forms
//!   would pass here, and only on the released file part from the steps. And a late fork reads the chain's rows
//!   later, never sooner: a launch of the fork that does not wait for the chain's is not shown.
//! - `draft_tap_is_the_step`: the draft's tap (`arm_draft`) on the sparse layers: each verified row's
//!   selected list and hidden row the step's at that position; after a prompt call, of more ids than
//!   a list is wide and of fewer, lists of the call's last row (every row before it where they fit)
//!   and that row's hidden values, the same as after a call of the prompt less its last [`SPLIT`] ids
//!   and one of those, the lists equal and the values within [`SINGLE_BAND`] (how far the step's row
//!   stands is printed, no band: the free chains part by the choices the rounding turns, as
//!   `gate_hy4_pp` measures); the store's bounds and the kept rows after a commit; the refusals by name.
//! - `a_block_after_an_image`: a prompt whose positions [`IMAGE_AT`] take given rows in place of
//!   their ids' embeddings, as an image's do: the seat a block draft is given is the position after
//!   the prompt in the store and in the rotary table alike (the body lays an image's rows at the
//!   sequence's own positions), its row the call's last, its lists that row's, and a verify after it
//!   is as many steps.
//! - `verify_under_residency`: the plan's load under a `mid` word, its card sets reseeded host
//!   experts first, verifies the rows the load with no machine stepped within [`RESIDENCY_BAND`]
//!   (a moved expert is computed by the other side's kernel, whose rounding differs).

fn main() -> std::process::ExitCode {
    bloomery_gpu_gates::exit_with("gate_hy4_verify", gate::run())
}

#[allow(
    dead_code,
    reason = "the card the gate plans on; the placed load reads its spec"
)]
#[path = "shared/gate_card.rs"]
mod gate_card;

#[allow(
    dead_code,
    reason = "the shared placed-load body; this gate reads the plan's levers, the context, the host \
              configuration and the load line"
)]
#[path = "shared/placed_load.rs"]
mod placed_load;

#[allow(
    dead_code,
    reason = "the residency clauses serve several gates; this one reads the mid word and the \
              reseed orders"
)]
#[path = "shared/residency_clauses.rs"]
mod residency_clauses;

#[allow(
    dead_code,
    reason = "the quiet log serves loads too; this gate captures the lookup's window"
)]
#[path = "shared/quiet.rs"]
mod quiet;

mod gate {
    use std::time::Instant;

    use app::Session;
    use bloomery_gpu::checkpoint::bytes::{Put, Take};
    use bloomery_gpu::checkpoint::pointed::{
        PointSeq, seq_put, seq_restore, seq_resume, seq_resume_prefix, seq_save, seq_save_bytes,
        seq_take,
    };
    use bloomery_gpu::dspark::latent_draft::{BlockTarget as _, Seat};
    use bloomery_gpu::host::PassKind;
    use bloomery_gpu::host::served::TierBody;
    use bloomery_gpu::host::swap::Residency;
    use bloomery_gpu::media::MediaSpan;
    use bloomery_gpu::model::StepMode;
    use bloomery_gpu::{CardKeep, Gpu, GpuModel, KvBackings, KvRoomBody as _};
    use bloomery_gpu_gates::rel::rel;
    use bloomery_gpu_gates::tier::{self, Tag, Tier};
    use bloomery_gpu_gates::{
        GateError, RefManifest, checks_failed, hy4_pass, open_split, verdict,
    };
    use bloomery_gpu_hy4::dfly::Tapped;
    use bloomery_gpu_hy4::{
        Body, LeaveOut, LiveStore, LiveStores, MAX_ROWS, PASS_ROWS, PassShape, RowsPass,
        SecondStream, arm_draft, arm_verify, draft_tap_bytes, seq, verify_bytes,
    };
    use bloomery_levers::KvHost;
    use cuda_core::DeviceBuffer;
    use model::arch::Arch;
    use model::arch::hy4::hparams::Hparams;
    use model::arch::hy4::place::PlanInputs;
    use model::placement::{Plan, workstation};
    use refset::arch::hy4::fixture::{self, E};
    use refset::arch::prompt_tables;
    use runtime::prompt::CallEnd;
    use runtime::swaprule::KeptRows;
    use runtime::{Advance, Lookup, RowLogits, Target, Verify, Want};

    use crate::placed_load::{self, CTX, HOST_CFG};
    use crate::quiet::Quiet;
    use crate::{gate_card, residency_clauses};

    const NAME: &str = "gate_hy4_verify";
    /// The recipe that runs it.
    const RECIPE: &str = "gate-gpu-hy4-verify";
    /// The positions the passes start at, and what their eight rows cross: the 64-row window ring's
    /// end (125 .. 133 over 128) and two pools' ends, a pool's end alone (41 .. 49), and the 1,027-row
    /// index ring's end (1,025 .. 1,033).
    const STARTS: [(&str, usize); 3] = [("ring", 125), ("pool", 41), ("index ring", 1_025)];
    /// The start whose widest pass crosses the cache rooms' first page: 2 MiB of rows of 1,152 bytes
    /// end inside row 1,820.
    const PAGE_START: usize = 1_816;
    /// The steps after a commit.
    const AFTER: usize = 20;
    /// The rows of its last verify a saved sequence keeps: every start is one past a pool's end, so the
    /// state stands three rows into an open pool.
    const SAVED_ROWS: usize = 2;
    /// A start whose saved state's open pool is rows 1,025, 1,026 and 0 of the index ring.
    const WRAPPED: (&str, usize) = ("index ring's end", 2_053);
    /// Where a user's message opens in the prompt of `a_branch_goes_back_to_a_message`: past the pass's
    /// 512 rows, the least a point stands from the one before, and three rows into an open pool.
    const TURN_AT: usize = 515;
    /// The passes of `windows_follow_windows`.
    const CHAIN: usize = 24;
    /// The ids of `lookup_is_undrafted`.
    const DRAFTED: usize = 400;
    /// The whole-card load's context.
    const CARD_CTX: usize = 512;
    /// The widest relative L2 of a logits row between two loads whose card sets differ, that of
    /// `gate_hy4_pp`'s residency clause.
    const RESIDENCY_BAND: f64 = 2.5e-1;
    /// The positions of `a_block_after_an_image` that take given rows.
    const IMAGE_AT: std::ops::Range<usize> = 10..34;
    /// Where the call that ends in an image starts, and the given rows it ends in: more than the engram
    /// history holds ids and the open pool rows.
    const IMAGE_FROM: usize = 41;
    const IMAGE_ROWS: usize = 24;
    /// The ids a spilling load reads before its card is filled: rows of the cache rooms' first page.
    const CARD_IDS: usize = 1_024;
    const _: () = assert!(CARD_IDS < PAGE_START && PAGE_START + MAX_ROWS < WRAPPED.1);
    /// The free bytes a spilling load's card starts with past its margin: many times the pages it takes, so
    /// what another process allocates meanwhile moves no page.
    const CARD_LEFT: usize = 512 << 20;
    /// The ids of the short call whose last row is held to a whole prompt call's.
    const SPLIT: usize = 3;
    /// The relative L2 between a row of one prompt call and of two, the walk invariance
    /// `gate_hy4_pp` pins (its band of the same name).
    const SINGLE_BAND: f64 = 1.0e-6;
    /// [`HOST_CFG`] with the host set read in, which a machine's source stages its parts from.
    const HOST_RESIDENCY: bloomery_levers::HostCfg = bloomery_levers::HostCfg {
        populate: true,
        ..HOST_CFG
    };

    type S = Session<Body>;

    /// What one way to a position left: the rows' ids and logits, and the stores.
    struct Ran {
        ids: Vec<u32>,
        logits: Vec<Vec<f32>>,
        stores: LiveStores,
    }

    fn stores(s: &S) -> Result<LiveStores, GateError> {
        Ok(s.model().body(NAME)?.live_stores(s.model().gpu())?)
    }

    /// The bits of two logits rows are the same.
    fn same(a: &[f32], b: &[f32]) -> bool {
        a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
    }

    /// The parts of `a` and `b` that differ, by name.
    fn differs(a: &LiveStores, b: &LiveStores) -> Vec<String> {
        let mut out = Vec::new();
        if a.pos != b.pos {
            out.push(format!("position {} and {}", a.pos, b.pos));
        }
        if a.history != b.history {
            out.push("engram history".to_owned());
        }
        for (l, (x, y)) in a.layers.iter().zip(&b.layers).enumerate() {
            match (x, y) {
                (LiveStore::Swa { ring: x }, LiveStore::Swa { ring: y }) if x != y => {
                    out.push(format!("layer {l} window ring"));
                }
                (
                    LiveStore::Dsa {
                        cache,
                        index,
                        pooled,
                    },
                    LiveStore::Dsa {
                        cache: c,
                        index: i,
                        pooled: p,
                    },
                ) => {
                    let parts = [
                        ("cache", cache != c),
                        ("open pool's index rows", index != i),
                        ("pooled keys", pooled != p),
                    ];
                    let bad = parts.iter().filter(|(_, bad)| *bad);
                    out.extend(bad.map(|(name, _)| format!("layer {l} {name}")));
                }
                _ => {}
            }
        }
        out
    }

    /// `s` reset and stood at `prompt`'s end by its prompt call: the argmax after it.
    fn stand(s: &mut S, prompt: &[u32]) -> Result<u32, GateError> {
        s.reset()?;
        s.prompt_call(prompt, CallEnd::Close)?
            .ok_or_else(|| "the prompt call left no argmax".into())
    }

    /// `ids` stepped from the session's position.
    fn stepped(s: &mut S, ids: &[u32]) -> Result<Ran, GateError> {
        let mut ran = Ran {
            ids: Vec::new(),
            logits: Vec::new(),
            stores: stores(s)?,
        };
        for &id in ids {
            ran.ids.push(s.step(id, Want::Argmax)?.argmax());
            ran.logits.push(s.row_logits(0)?.to_vec());
        }
        ran.stores = stores(s)?;
        Ok(ran)
    }

    /// `n` steps from `last`, each fed the argmax before it.
    fn greedy(s: &mut S, last: u32, n: usize) -> Result<Ran, GateError> {
        let mut ran = Ran {
            ids: vec![last],
            logits: Vec::new(),
            stores: stores(s)?,
        };
        for _ in 0..n {
            let last = ran.ids[ran.ids.len() - 1];
            ran.ids.push(s.step(last, Want::Argmax)?.argmax());
            ran.logits.push(s.row_logits(0)?.to_vec());
        }
        ran.stores = stores(s)?;
        Ok(ran)
    }

    /// A verify of `rows`, its width their count: the argmax and the logits of each.
    fn verified(s: &mut S, rows: &[u32]) -> Result<(Vec<u32>, Vec<Vec<f32>>), GateError> {
        fn of<const M: usize>(s: &mut S, rows: &[u32]) -> Result<Vec<u32>, GateError> {
            Ok(s.verify::<M>(rows.try_into()?)?.to_vec())
        }
        let ids = match rows.len() {
            2 => of::<2>(s, rows)?,
            3 => of::<3>(s, rows)?,
            4 => of::<4>(s, rows)?,
            5 => of::<5>(s, rows)?,
            6 => of::<6>(s, rows)?,
            7 => of::<7>(s, rows)?,
            8 => of::<8>(s, rows)?,
            m => return Err(format!("a verify of {m} rows").into()),
        };
        let logits = (0..rows.len())
            .map(|r| Ok(s.row_logits(r)?.to_vec()))
            .collect::<Result<_, GateError>>()?;
        Ok((ids, logits))
    }

    /// The first row of `a` that is not `b`'s, ids or logits bits.
    fn row_off(a: (&[u32], &[Vec<f32>]), b: (&[u32], &[Vec<f32>])) -> Option<usize> {
        (0..a.1.len()).find(|&r| a.0.get(r) != b.0.get(r) || !same(&a.1[r], &b.1[r]))
    }

    /// A start's prompt, the eight ids after it that its rows run, and those ids' wrong twins.
    struct Case {
        name: &'static str,
        prompt: Vec<u32>,
        rows: Vec<u32>,
    }

    impl Case {
        /// The rows of a verify of `m` whose rows from `kept` on are refused: wrong ids there.
        fn window(&self, m: usize, kept: usize, vocab: u32) -> Vec<u32> {
            let wrong = |id: u32| (id + 7919) % vocab;
            (0..m)
                .map(|r| {
                    if r < kept {
                        self.rows[r]
                    } else {
                        wrong(self.rows[r])
                    }
                })
                .collect()
        }
    }

    fn cases(
        s: &mut S,
        ids: &[u32],
        starts: &[(&'static str, usize)],
    ) -> Result<Vec<Case>, GateError> {
        starts
            .iter()
            .map(|&(name, at)| {
                let prompt: Vec<u32> = ids.iter().copied().cycle().take(at).collect();
                let first = stand(s, &prompt)?;
                let ran = greedy(s, first, MAX_ROWS - 1)?;
                Ok(Case {
                    name,
                    prompt,
                    rows: ran.ids,
                })
            })
            .collect()
    }

    /// Clause `verify_is_steps` for the widths `ms`.
    fn verify_is_steps(
        s: &mut S,
        cases: &[Case],
        ms: &[usize],
        tag: &str,
    ) -> Result<bool, GateError> {
        let mut ok = true;
        for c in cases {
            stand(s, &c.prompt)?;
            for &m in ms {
                stand(s, &c.prompt)?;
                let want = stepped(s, &c.rows[..m])?;
                stand(s, &c.prompt)?;
                let (ids, logits) = verified(s, &c.rows[..m])?;
                s.commit(m)?;
                let off = row_off((&ids, &logits), (&want.ids, &want.logits));
                let left = differs(&stores(s)?, &want.stores);
                let good = off.is_none() && left.is_empty();
                ok &= good;
                println!(
                    "{tag} start={} ({}) m={m}: rows {}, stores {} {}",
                    c.prompt.len(),
                    c.name,
                    off.map_or("the steps' bits".to_owned(), |r| format!(
                        "part at row {r}, relative L2 {:.3e}",
                        rel(&logits[r], &want.logits[r])
                    )),
                    if left.is_empty() {
                        "the steps'".to_owned()
                    } else {
                        left.join(", ")
                    },
                    verdict(good)
                );
            }
        }
        Ok(ok)
    }

    /// What `kept` steps from the case's prompt leave, and [`AFTER`] more.
    fn undrafted(s: &mut S, c: &Case, kept: usize) -> Result<(Ran, Ran), GateError> {
        stand(s, &c.prompt)?;
        let at = stepped(s, &c.rows[..kept])?;
        let last = at.ids[kept - 1];
        let after = greedy(s, last, AFTER)?;
        Ok((at, after))
    }

    /// What a taken-back window left: the parts that differ after the commit and after the steps, and
    /// the first step that parts.
    type Left = (Vec<String>, Vec<String>, Option<usize>);

    /// A verify of `m` rows of which `kept` are accepted, then [`AFTER`] steps, against `want`.
    fn taken_back(
        s: &mut S,
        c: &Case,
        (m, kept): (usize, usize),
        want: &(Ran, Ran),
    ) -> Result<Left, GateError> {
        let vocab = u32::try_from(s.model().n_vocab()?)?;
        stand(s, &c.prompt)?;
        let (ids, logits) = verified(s, &c.window(m, kept, vocab))?;
        s.commit(kept)?;
        let (at, after) = want;
        let mut left = differs(&stores(s)?, &at.stores);
        if let Some(r) = row_off((&ids[..kept], &logits[..kept]), (&at.ids, &at.logits)) {
            left.push(format!("accepted row {r}"));
        }
        let ran = greedy(s, at.ids[kept - 1], AFTER)?;
        let off = row_off(
            (&ran.ids[1..], &ran.logits),
            (&after.ids[1..], &after.logits),
        );
        Ok((left, differs(&ran.stores, &after.stores), off))
    }

    /// Clause `commit_takes_back` for the widths `ms`.
    fn commit_takes_back(
        s: &mut S,
        cases: &[Case],
        ms: &[usize],
        tag: &str,
    ) -> Result<bool, GateError> {
        let mut ok = true;
        for c in cases {
            let most = ms.iter().copied().max().unwrap_or(0);
            let want = (1..=most)
                .map(|kept| undrafted(s, c, kept))
                .collect::<Result<Vec<_>, _>>()?;
            for &m in ms {
                let mut bad = Vec::new();
                for kept in 1..=m {
                    let (left, later, off) = taken_back(s, c, (m, kept), &want[kept - 1])?;
                    if !left.is_empty() || !later.is_empty() || off.is_some() {
                        bad.push(format!(
                            "kept {kept}: after the commit [{}], after {AFTER} steps [{}], first \
                             step that parts {off:?}",
                            left.join(", "),
                            later.join(", ")
                        ));
                    }
                }
                ok &= bad.is_empty();
                println!(
                    "{tag} start={} ({}) m={m}: accepted 1..={m}, each commit's stores and {AFTER} \
                     steps the undrafted run's {}",
                    c.prompt.len(),
                    c.name,
                    verdict(bad.is_empty())
                );
                for b in bad {
                    println!("FAIL: {tag} m={m} {b}");
                }
            }
        }
        Ok(ok)
    }

    /// Clause `the_clause_reads_each_store`.
    fn the_clause_reads_each_store(s: &mut S, c: &Case) -> Result<bool, GateError> {
        const CLAUSE: &str = "the_clause_reads_each_store";
        let (m, kept) = (MAX_ROWS, 2);
        let want = undrafted(s, c, kept)?;
        let mut ok = true;
        let arm = |s: &mut S, on: Option<LeaveOut>| -> Result<(), GateError> {
            let body = s.model_mut().body_parts(NAME)?.2;
            body.verify_mut()
                .ok_or("the load holds its verify")?
                .leave_out(on);
            Ok(())
        };
        for (store, part) in [
            (LeaveOut::Ring, "window ring"),
            (LeaveOut::Pool, "open pool's index rows"),
        ] {
            arm(s, Some(store))?;
            let found = taken_back(s, c, (m, kept), &want);
            arm(s, None)?;
            let (left, later, off) = found?;
            // Only that store differs after the commit, and the steps after it carry it on.
            let named = !left.is_empty() && left.iter().all(|l| l.contains(part));
            let good = named && !later.is_empty();
            ok &= good;
            println!(
                "{CLAUSE} {store:?} left out at start={} m={m} kept={kept}: after the commit [{}], \
                 after {AFTER} steps [{}], first step that parts {off:?} {}",
                c.prompt.len(),
                left.join(", "),
                later.join(", "),
                verdict(good)
            );
        }
        // A history that still holds the refused ids stands past the next row, and that step is
        // refused by name: no id comes out of it.
        arm(s, Some(LeaveOut::History))?;
        let vocab = u32::try_from(s.model().n_vocab()?)?;
        stand(s, &c.prompt)?;
        verified(s, &c.window(m, kept, vocab))?;
        s.commit(kept)?;
        let left = differs(&stores(s)?, &want.0.stores);
        let next = s.step(want.0.ids[kept - 1], Want::Argmax).err();
        arm(s, None)?;
        let refusal = next.map_or_else(|| "no refusal".to_owned(), |e| e.to_string());
        let good = left == ["engram history"] && refusal.contains("the n-gram history ends before");
        ok &= good;
        println!(
            "{CLAUSE} History left out at start={} m={m} kept={kept}: after the commit [{}], the next \
             step: {refusal} {}",
            c.prompt.len(),
            left.join(", "),
            verdict(good)
        );
        let (left, later, off) = taken_back(s, c, (m, kept), &want)?;
        let clean = left.is_empty() && later.is_empty() && off.is_none();
        println!(
            "{CLAUSE} nothing left out: no part differs {}",
            verdict(clean)
        );
        Ok(ok && clean)
    }

    /// Clause `windows_follow_windows`.
    fn windows_follow_windows(s: &mut S, c: &Case) -> Result<bool, GateError> {
        let vocab = u32::try_from(s.model().n_vocab()?)?;
        let shapes: Vec<(usize, usize)> = (0..CHAIN)
            .map(|i| {
                let m = 1 + (i * 5 + 3) % MAX_ROWS;
                (m, 1 + (i * 3 + 1) % m)
            })
            .collect();
        let total: usize = shapes.iter().map(|&(_, kept)| kept).sum();
        let first = stand(s, &c.prompt)?;
        let want = greedy(s, first, total)?;
        stand(s, &c.prompt)?;
        let (mut at, mut bad) = (0, Vec::new());
        for (i, &(m, kept)) in shapes.iter().enumerate() {
            let rows: Vec<u32> = (0..m)
                .map(|r| match want.ids.get(at + r) {
                    Some(&id) if r < kept => id,
                    _ => (at as u32 * 31 + r as u32 * 7 + 11) % vocab,
                })
                .collect();
            // A window of one row is a step.
            let (ids, logits) = if m == 1 {
                let ran = stepped(s, &rows)?;
                (ran.ids, ran.logits)
            } else {
                let rows = verified(s, &rows)?;
                s.commit(kept)?;
                rows
            };
            let part = (0..kept).find(|&r| {
                ids[r] != want.ids[at + r + 1] || !same(&logits[r], &want.logits[at + r])
            });
            if let Some(r) = part {
                bad.push(format!("pass {i} (m={m} kept={kept}) row {r}"));
            }
            at += kept;
        }
        let left = differs(&stores(s)?, &want.stores);
        let ok = bad.is_empty() && left.is_empty();
        println!(
            "windows_follow_windows start={}: {CHAIN} passes over {total} positions, rows that part \
             [{}], stores that part [{}] {}",
            c.prompt.len(),
            bad.join(", "),
            left.join(", "),
            verdict(ok)
        );
        Ok(ok)
    }

    /// Clause `a_window_crosses_a_page`.
    fn a_window_crosses_a_page(s: &mut S, ids: &[u32]) -> Result<bool, GateError> {
        const CLAUSE: &str = "a_window_crosses_a_page";
        // The verify is the first call to reach the page: no step before it backed one.
        let mut all = ids.iter().copied().cycle();
        let c = Case {
            name: "cache page",
            prompt: all.by_ref().take(PAGE_START).collect(),
            rows: all.take(MAX_ROWS).collect(),
        };
        stand(s, &c.prompt)?;
        let asks = s.model().body(NAME)?.asks(PAGE_START + MAX_ROWS);
        let (got, logits) = verified(s, &c.rows)?;
        s.commit(MAX_ROWS)?;
        let held = stores(s)?;
        stand(s, &c.prompt)?;
        let want = stepped(s, &c.rows)?;
        let off = row_off((&got, &logits), (&want.ids, &want.logits));
        let left = differs(&held, &want.stores);
        let ok = asks > 0 && off.is_none() && left.is_empty();
        println!(
            "{CLAUSE}: the prompt of {PAGE_START} left {asks} B of its rows' pages unbacked; the verify \
             of {MAX_ROWS} parts from the steps at {off:?}, stores that part [{}] {}",
            left.join(", "),
            verdict(ok)
        );
        Ok(ok & commit_takes_back(s, &[c], &[MAX_ROWS], CLAUSE)?)
    }

    /// Clause `a_window_ends_the_context`.
    fn a_window_ends_the_context(s: &mut S, ids: &[u32]) -> Result<bool, GateError> {
        const CLAUSE: &str = "a_window_ends_the_context";
        let ctx = usize::try_from(CTX)?;
        let cs = cases(s, ids, &[("context end", ctx - MAX_ROWS)])?;
        let mut ok = verify_is_steps(s, &cs, &[MAX_ROWS], CLAUSE)?;
        let at = s.model().pos() as usize;
        let refused = [
            (
                "a step",
                s.step(cs[0].rows[0], Want::Argmax)
                    .err()
                    .map(|e| e.to_string()),
            ),
            (
                "a verify",
                s.verify::<2>([cs[0].rows[0]; 2])
                    .err()
                    .map(|e| e.to_string()),
            ),
            (
                "the draft's fit",
                s.model_mut()
                    .body_parts(NAME)?
                    .2
                    .draft_fit(1)
                    .err()
                    .map(|e| e.to_string()),
            ),
        ];
        ok &= at == ctx && refused.iter().all(|(_, e)| e.is_some());
        println!(
            "{CLAUSE}: at position {at} of {ctx} one row more: {refused:?} {}",
            verdict(ok)
        );
        Ok(ok)
    }

    /// Clause `a_cut_after_windows`.
    fn a_cut_after_windows(s: &mut S, c: &Case) -> Result<bool, GateError> {
        let vocab = u32::try_from(s.model().n_vocab()?)?;
        let first = stand(s, &c.prompt)?;
        let want = greedy(s, first, AFTER)?;
        stand(s, &c.prompt)?;
        for (m, kept) in [(MAX_ROWS, 3), (5, 1), (MAX_ROWS, MAX_ROWS - 1)] {
            verified(s, &c.window(m, kept, vocab))?;
            s.commit(kept)?;
        }
        let at = s.model().pos();
        // The closing call's checkpoint stands before its last id, which a call of one row runs again.
        let last = c.prompt.len() - 1;
        s.cut(u32::try_from(last)?)?;
        let again = s
            .prompt_call(&c.prompt[last..], CallEnd::Argmax)?
            .ok_or("the last id's call left no argmax")?;
        let got = greedy(s, again, AFTER)?;
        let left = differs(&got.stores, &want.stores);
        let off = row_off((&got.ids, &got.logits), (&want.ids, &want.logits));
        let ok = left.is_empty() && off.is_none() && again == first;
        println!(
            "a_cut_after_windows start={}: from position {at} back to the prompt's checkpoint, {AFTER} steps \
             that part at {off:?}, stores that part [{}] {}",
            c.prompt.len(),
            left.join(", "),
            verdict(ok)
        );
        Ok(ok)
    }

    /// `s` at `c`'s prompt and [`SAVED_ROWS`] rows of a verify, which a commit kept of a wider one, or which
    /// still wait for theirs in the body: the id a step takes next.
    fn stand_to_save(s: &mut S, c: &Case, waits: bool) -> Result<u32, GateError> {
        let vocab = u32::try_from(s.model().n_vocab()?)?;
        stand(s, &c.prompt)?;
        if waits {
            // The session refuses every other call while a verify waits; the model under it takes a save.
            // The kept rows are said to the host, as `step_rows` asks of every caller; the body's half of
            // the commit is the save's.
            let rows: [u32; SAVED_ROWS] = c.rows[..SAVED_ROWS].try_into()?;
            let m = s.model_mut();
            m.step_rows(rows)?;
            m.keep_rows(KeptRows::prefix(SAVED_ROWS), PassKind::Pair)?;
        } else {
            verified(s, &c.window(MAX_ROWS, SAVED_ROWS, vocab))?;
            s.commit(SAVED_ROWS)?;
        }
        Ok(c.rows[SAVED_ROWS])
    }

    /// Another prompt and its steps over every store of `s`.
    fn another(s: &mut S, c: &Case) -> Result<(), GateError> {
        stand(s, &c.prompt)?;
        greedy(s, c.rows[0], AFTER).map(drop)
    }

    /// The saved sequence of `s` in its byte form.
    fn saved_bytes(s: &mut S) -> Result<Vec<u8>, GateError> {
        let mut bytes = Vec::new();
        let mut w = Put::new(&mut bytes);
        seq_put(s.model_mut(), &mut w)?;
        w.flush()?;
        Ok(bytes)
    }

    /// A saved sequence: on the host and in its bytes, and what the stores held as it was saved.
    struct State {
        held: PointSeq<Body>,
        bytes: Vec<u8>,
        stood: LiveStores,
    }

    /// The sequence of `s` saved, which it still stands at.
    fn saved(s: &mut S) -> Result<State, GateError> {
        Ok(State {
            held: seq_save(s.model_mut())?,
            bytes: saved_bytes(s)?,
            stood: stores(s)?,
        })
    }

    /// Whether `s`, which holds the sequence `state` again by `way`, stands where it was saved with its engram
    /// history, and [`AFTER`] steps from `last` are `want`'s.
    fn goes_on(
        s: &mut S,
        (tag, way): (&str, &str),
        state: &State,
        (last, want): (u32, &Ran),
    ) -> Result<bool, GateError> {
        let stands = s.model().pos();
        let history = stores(s)?.history == state.stood.history;
        let got = greedy(s, last, AFTER)?;
        let left = differs(&got.stores, &want.stores);
        let off = row_off((&got.ids, &got.logits), (&want.ids, &want.logits));
        let good = stands == state.held.positions() && history && left.is_empty() && off.is_none();
        println!(
            "{tag}, {way}: at {stands}, its engram history {history}, {AFTER} steps that part at {off:?}, \
             stores that part [{}] {}",
            left.join(", "),
            verdict(good)
        );
        Ok(good)
    }

    /// Whether `state`, which `s` still stands at, goes on ([`goes_on`]) as the save left it, and after `other`
    /// took the stores and it was put back, from the host and from its bytes.
    fn comes_back(
        s: &mut S,
        tag: &str,
        state: &State,
        other: &Case,
        want: (u32, &Ran),
    ) -> Result<bool, GateError> {
        let mut ok = goes_on(s, (tag, "left in the stores"), state, want)?;
        another(s, other)?;
        seq_resume(s.model_mut(), &state.held)?;
        ok &= goes_on(s, (tag, "held"), state, want)?;
        another(s, other)?;
        seq_restore(s.model_mut(), &mut Take::new(&mut state.bytes.as_slice()))?;
        ok &= goes_on(s, (tag, "read back"), state, want)?;
        Ok(ok)
    }

    /// Clause `a_state_put_back_is_the_sequence`, `other` the prompt that takes the stores between.
    fn a_state_put_back_is_the_sequence(
        s: &mut S,
        hp: &Hparams,
        (c, other): (&Case, &Case),
    ) -> Result<bool, GateError> {
        const CLAUSE: &str = "a_state_put_back_is_the_sequence";
        let last = stand_to_save(s, c, false)?;
        let want = greedy(s, last, AFTER)?;
        let mut ok = true;
        for waits in [false, true] {
            stand_to_save(s, c, waits)?;
            let counted = seq_save_bytes(s.model_mut())?;
            let state = saved(s)?;
            let State { held, bytes, .. } = &state;
            let at = held.positions();
            let most = seq::seq_bytes(hp, usize::try_from(at)?);
            let sized = held.bytes() as u64 == counted && counted <= most;
            ok &= sized;
            println!(
                "{CLAUSE} start={} ({}) waits={waits}: {at} positions, points {:?}, {} B held, {counted} \
                 counted, at most {most} planned, {} B written {}",
                c.prompt.len(),
                c.name,
                held.points(),
                held.bytes(),
                bytes.len(),
                verdict(sized)
            );
            let tag = format!("{CLAUSE} start={} waits={waits}", c.prompt.len());
            ok &= comes_back(s, &tag, &state, other, (last, &want))?;
        }
        Ok(ok)
    }

    /// Clause `a_branch_goes_back_to_a_message`, `other` the prompt that takes the stores between.
    fn a_branch_goes_back_to_a_message(
        s: &mut S,
        ids: &[u32],
        other: &Case,
    ) -> Result<bool, GateError> {
        const CLAUSE: &str = "a_branch_goes_back_to_a_message";
        let told = |s: &mut S, starts: &[u32], from: u32, n: usize| -> Result<(), GateError> {
            let call = (from, u32::try_from(n)?);
            s.model_mut().body_parts(NAME)?.2.turns_of(starts, call);
            Ok(())
        };
        let n = 2 * TURN_AT;
        let whole: Vec<u32> = ids.iter().copied().cycle().take(n).collect();
        let tail: Vec<u32> = whole[TURN_AT..].iter().rev().copied().collect();
        let branch = [&whole[..TURN_AT], &tail[..]].concat();
        let at = u32::try_from(TURN_AT)?;
        told(s, &[at], 0, n)?;
        let first = stand(s, &branch)?;
        let want = greedy(s, first, AFTER)?;
        stand(s, &whole)?;
        let held = seq_save(s.model_mut())?;
        let mut ok = tail != whole[TURN_AT..] && held.points() == [at, u32::try_from(n)? - 1];
        println!(
            "{CLAUSE}: {n} ids, a message at {at}, the saved state's points {:?} {}",
            held.points(),
            verdict(ok)
        );
        for put_back in [false, true] {
            let back = if put_back {
                // The next conversation tells no message.
                told(s, &[], 0, other.prompt.len())?;
                another(s, other)?;
                // A request that shares a few ids more than the point holds.
                seq_resume_prefix(s.model_mut(), &held, at + 7)?
            } else {
                s.cut(at)?;
                s.model().pos()
            };
            told(s, &[at], back, tail.len())?;
            let again = s
                .prompt_call(&tail, CallEnd::Close)?
                .ok_or("the branch's call left no argmax")?;
            let got = greedy(s, again, AFTER)?;
            let left = differs(&got.stores, &want.stores);
            let off = row_off((&got.ids, &got.logits), (&want.ids, &want.logits));
            let good = back == at && again == first && left.is_empty() && off.is_none();
            ok &= good;
            println!(
                "{CLAUSE} {}: back at {back}, another text of {} ids, {AFTER} steps that part at {off:?}, \
                 stores that part [{}] {}",
                if put_back {
                    "from the saved state"
                } else {
                    "in the slot"
                },
                tail.len(),
                left.join(", "),
                verdict(good)
            );
        }
        told(s, &[], 0, 0)?;
        Ok(ok)
    }

    /// `n` rows of width `w` that are no id's: values within a fiftieth, as bf16.
    fn given_rows(n: usize, w: usize) -> Vec<u16> {
        (0..n * w)
            .map(|k| {
                let unit = (k * 2_654_435_761 % 2_001) as f32 / 1_000.0 - 1.0;
                ((unit / 50.0).to_bits() >> 16) as u16
            })
            .collect()
    }

    /// A prompt read as text up to [`IMAGE_FROM`] and from there by one call that ends in [`IMAGE_ROWS`] given
    /// rows.
    struct Imaged<'a> {
        text: &'a [u32],
        call: &'a [u32],
        rows: Vec<u16>,
    }

    impl<'a> Imaged<'a> {
        fn of(s: &S, c: &'a Case) -> Result<Imaged<'a>, GateError> {
            let (text, call) = c.prompt.split_at(IMAGE_FROM);
            let rows = given_rows(IMAGE_ROWS, s.model().body(NAME)?.hidden());
            Ok(Imaged { text, call, rows })
        }

        /// The call with the rows from where `s` stands: the argmax after it.
        fn read(&self, s: &mut S) -> Result<u32, GateError> {
            let n = self.call.len();
            let span = MediaSpan {
                at: n - IMAGE_ROWS..n,
                rows: &self.rows,
            };
            Ok(s.prompt_media(self.call, &[span], Want::Argmax)?.argmax())
        }

        /// `s` reset and stood at the prompt's end. The text's last id is a step, so its call left no point
        /// where the call with the rows starts.
        fn stand(&self, s: &mut S) -> Result<u32, GateError> {
            let (&last, head) = self.text.split_last().ok_or("no id before the image")?;
            s.reset()?;
            s.prompt_call(head, CallEnd::Unread)?;
            s.step(last, Want::Argmax)?;
            self.read(s)
        }
    }

    /// Clause `a_state_with_an_image_is_the_sequence`, `other` the prompt that takes the stores between.
    fn a_state_with_an_image_is_the_sequence(
        s: &mut S,
        (c, other): (&Case, &Case),
    ) -> Result<bool, GateError> {
        const CLAUSE: &str = "a_state_with_an_image_is_the_sequence";
        let image = Imaged::of(s, c)?;
        let last = image.stand(s)?;
        let want = greedy(s, last, AFTER)?;
        stand(s, &c.prompt)?;
        let text = stores(s)?;
        image.stand(s)?;
        let state = saved(s)?;
        // The rows are in the stores, and the history holds no id.
        let parts = differs(&state.stood, &text);
        let dead =
            matches!(&state.stood.history, Some((ids, _)) if ids.iter().all(|&id| id == u32::MAX));
        let read = !parts.is_empty() && dead;
        println!(
            "{CLAUSE}: {IMAGE_ROWS} given rows end a prompt of {}: apart from the same ids as text in [{}], the \
             engram history dead {dead}, points {:?} {}",
            c.prompt.len(),
            parts.join(", "),
            state.held.points(),
            verdict(read)
        );
        Ok(read & comes_back(s, CLAUSE, &state, other, (last, &want))?)
    }

    /// Clause `an_image_call_leaves_its_ends`.
    fn an_image_call_leaves_its_ends(s: &mut S, c: &Case) -> Result<bool, GateError> {
        const CLAUSE: &str = "an_image_call_leaves_its_ends";
        let image = Imaged::of(s, c)?;
        let (from, end) = (u32::try_from(IMAGE_FROM)?, u32::try_from(c.prompt.len())?);
        // A message told at the start of another call from the same position.
        let told = (from, u32::try_from(image.call.len())?);
        s.model_mut()
            .body_parts(NAME)?
            .2
            .turns_of(&[from + 1], told);
        let last = image.stand(s)?;
        let points = s.model().body(NAME)?.checkpoints().positions();
        let want = greedy(s, last, AFTER)?;
        let carried = seq_save(s.model_mut())?.points();
        let mut ok = points == [from - 1, from, end] && carried == [from - 1, end];
        println!(
            "{CLAUSE}: a call from {from} to {end} leaves the points {points:?}, of which a state saved \
             {AFTER} steps on carries {carried:?} {}",
            verdict(ok)
        );
        for at in [end, from] {
            if let Err(e) = s.cut(at) {
                println!("{CLAUSE}: no cut to {at}: {e} {}", verdict(false));
                ok = false;
                continue;
            }
            let again = if at == end { last } else { image.read(s)? };
            let got = greedy(s, again, AFTER)?;
            let left = differs(&got.stores, &want.stores);
            let off = row_off((&got.ids, &got.logits), (&want.ids, &want.logits));
            let good = left.is_empty() && off.is_none();
            ok &= good;
            println!(
                "{CLAUSE}: cut back to {at}, {AFTER} steps that part at {off:?}, stores that part [{}] {}",
                left.join(", "),
                verdict(good)
            );
        }
        Ok(ok)
    }

    /// Clause `a_state_partly_on_the_host`, `other` the prompt that takes the stores between.
    fn a_state_partly_on_the_host(ids: &[u32], other: &Case) -> Result<bool, GateError> {
        const CLAUSE: &str = "a_state_partly_on_the_host";
        let prompt: Vec<u32> = ids.iter().copied().cycle().take(WRAPPED.1).collect();
        let (head, tail) = prompt.split_at(CARD_IDS);
        let open = |gpu: Gpu, kv: KvBackings| -> Result<S, GateError> {
            let file = open_split(Arch::Hy4, RECIPE)?;
            let mut m = Body::open_rooms(gpu, file, usize::try_from(CTX)?, kv)?;
            m.set_mode(StepMode::Graph);
            Ok(Session::from_model(m, u32::try_from(CTX)?))
        };
        let close = |s: &mut S| -> Result<u32, GateError> {
            s.prompt_call(tail, CallEnd::Close)?
                .ok_or_else(|| "the prompt call left no argmax".into())
        };
        let mapped = |s: &S| -> Result<_, GateError> { Ok(s.model().body(NAME)?.room_mapped()) };

        let gpu = Gpu::new()?;
        if gpu.opened_free().is_none() {
            println!("{CLAUSE}: skipped, the card and the host are one memory here");
            return Ok(true);
        }
        let mut s = open(gpu, KvBackings::CARD)?;
        // The free bytes are read once what a load dropped is given back.
        s.model().gpu().settle_frees()?;
        let free = s.model().gpu().mem_info()?.0;
        s.prompt_call(head, CallEnd::Unread)?;
        let last = close(&mut s)?;
        let card = saved_bytes(&mut s)?;
        let want = greedy(&mut s, last, AFTER)?;
        drop(s);

        let margin = free.checked_sub(CARD_LEFT).ok_or_else(|| {
            format!("{CLAUSE}: {free} B of the card free beside the model, {CARD_LEFT} asked")
        })?;
        let keep = CardKeep {
            margin: margin as u64,
            ..CardKeep::default()
        };
        let gpu = Gpu::new()?;
        gpu.settle_frees()?;
        let mut s = open(
            gpu,
            KvBackings {
                word: KvHost::Spill,
                keep,
            },
        )?;
        s.prompt_call(head, CallEnd::Unread)?;
        let first = mapped(&s)?;
        // The card's free bytes brought under the margin, by half of what they stood over it: every page from
        // here on is the host's.
        let gpu = s.model().gpu();
        gpu.settle_frees()?;
        let over = gpu.mem_info()?.0.saturating_sub(margin) + CARD_LEFT / 2;
        let filled = DeviceBuffer::<u32>::zeroed(gpu.stream(), over / size_of::<u32>())?;
        let same = close(&mut s)? == last;
        let split = mapped(&s)?;
        let state = saved(&mut s)?;
        let mut ok = first.0 > 0
            && first.1 == 0
            && split.0 == first.0
            && split.1 > 0
            && same
            && state.bytes == card;
        println!(
            "{CLAUSE}: (card, host) bytes of the cache rooms {first:?} at {CARD_IDS} positions and {split:?} at \
             {}, the card {free} B free beside the model and kept {margin}; the argmax the card load's {same}, \
             the saved {} B the card load's {} {}",
            prompt.len(),
            state.bytes.len(),
            state.bytes == card,
            verdict(ok)
        );
        ok &= comes_back(&mut s, CLAUSE, &state, other, (last, &want))?;
        let again = mapped(&s)?;
        drop(filled);
        s.model().gpu().settle_frees()?;
        another(&mut s, other)?;
        seq_resume(s.model_mut(), &state.held)?;
        let home = mapped(&s)?;
        ok &= goes_on(
            &mut s,
            (CLAUSE, "held, the card free"),
            &state,
            (last, &want),
        )?;
        let sides = again == split && home == (split.0 + split.1, 0);
        println!(
            "{CLAUSE}: put back onto {again:?}, and onto {home:?} once the card was free {}",
            verdict(sides)
        );
        Ok(ok && sides)
    }

    /// Clause `a_foreign_state_is_refused`: `foreign` the bytes of a load of [`CTX`] positions, `s` one of
    /// [`CARD_CTX`].
    fn a_foreign_state_is_refused(s: &mut S, c: &Case, foreign: &[u8]) -> Result<bool, GateError> {
        const CLAUSE: &str = "a_foreign_state_is_refused";
        stand(s, &c.prompt)?;
        let own = saved_bytes(s)?;
        let (_, short) = own.split_last().ok_or("a state of no byte")?;
        let stood = stores(s)?;
        let mut ok = true;
        for (what, bytes, says) in [
            (
                "another load's",
                foreign,
                format!("at {CTX} positions put back on"),
            ),
            (
                "its own, one byte short",
                short,
                "a short stream".to_owned(),
            ),
        ] {
            let (mut to_read, mut to_put) = (bytes, bytes);
            let read = seq_take(s.model_mut(), &mut Take::new(&mut to_read)).err();
            let left = differs(&stores(s)?, &stood);
            let put = seq_restore(s.model_mut(), &mut Take::new(&mut to_put)).err();
            let at = s.model().pos();
            // A header is refused before the reset, a stream that ends inside the arrays after it.
            let stands = if what == "another load's" {
                stood.pos
            } else {
                0
            };
            let named = [&read, &put]
                .iter()
                .all(|e| e.as_ref().is_some_and(|e| e.to_string().contains(&says)));
            let good = named && left.is_empty() && at == stands;
            ok &= good;
            println!(
                "{CLAUSE}: {what}: read {read:?}, stores that part [{}]; put back {put:?}, then at {at} {}",
                left.join(", "),
                verdict(good)
            );
        }
        let first = stand(s, &c.prompt)?;
        let good = first == c.rows[0];
        println!(
            "{CLAUSE}: the prompt after them gives its id {}",
            verdict(good)
        );
        Ok(ok && good)
    }

    /// Clause `a_swap_keeps_the_waiting_verify` over two slots, the cases' prompts one each.
    fn a_swap_keeps_the_waiting_verify(
        s: &mut S,
        (a, b): (&Case, &Case),
    ) -> Result<bool, GateError> {
        stand(s, &a.prompt)?;
        let (rows, last) = a.rows.split_at(MAX_ROWS - 1);
        stepped(s, rows)?;
        let want_a = greedy(s, last[0], AFTER)?;
        stand(s, &b.prompt)?;
        let want_b = greedy(s, b.rows[0], AFTER)?;
        s.add_slots(2)?;
        stand(s, &a.prompt)?;
        verified(s, rows)?;
        let refused = s.select_slot(1).err().map(|e| e.to_string());
        s.commit(rows.len())?;
        // The session refuses; the model under it carries the waiting rows with their sequence.
        stand(s, &a.prompt)?;
        s.model_mut()
            .step_rows::<{ MAX_ROWS - 1 }>(rows.try_into()?)?;
        s.model_mut().select_slot(1)?;
        stand(s, &b.prompt)?;
        let got_b = greedy(s, b.rows[0], AFTER)?;
        s.select_slot(0)?;
        let got_a = greedy(s, last[0], AFTER)?;
        let mut ok = refused
            .as_ref()
            .is_some_and(|e| e.contains("waits for its commit"));
        println!(
            "a_swap_keeps_the_waiting_verify: the session with a verify waiting: {refused:?} {}",
            verdict(ok)
        );
        for (slot, got, want) in [(0, &got_a, &want_a), (1, &got_b, &want_b)] {
            let left = differs(&got.stores, &want.stores);
            let off = row_off((&got.ids, &got.logits), (&want.ids, &want.logits));
            let good = left.is_empty() && off.is_none();
            ok &= good;
            println!(
                "a_swap_keeps_the_waiting_verify slot {slot}: {AFTER} steps that part at {off:?}, \
                 stores that part [{}] {}",
                left.join(", "),
                verdict(good)
            );
        }
        Ok(ok)
    }

    /// Clause `a_waiting_verify_is_dropped`.
    fn a_waiting_verify_is_dropped(s: &mut S, c: &Case) -> Result<bool, GateError> {
        let want = undrafted(s, c, 1)?;
        stand(s, &c.prompt)?;
        verified(s, &c.rows)?;
        s.reset()?;
        let got = undrafted(s, c, 1)?;
        let left = differs(&got.1.stores, &want.1.stores);
        let ok = left.is_empty()
            && row_off((&got.1.ids, &got.1.logits), (&want.1.ids, &want.1.logits)).is_none();
        println!(
            "a_waiting_verify_is_dropped: after the reset the prompt and {AFTER} steps are the \
             first ones', stores that part [{}] {}",
            left.join(", "),
            verdict(ok)
        );
        Ok(ok)
    }

    /// Clause `lookup_is_undrafted`: a prompt of a repeated block, which the lookup's proposals
    /// follow at first and the fixture's random weights then leave.
    fn lookup_is_undrafted(s: &mut S, c: &Case) -> Result<bool, GateError> {
        let first = stand(s, &c.prompt)?;
        let want = greedy(s, first, DRAFTED)?;
        let mut spec = s.with_draft::<Lookup, 2>(Lookup::new(), &mut Quiet)?;
        // The answer ahead of the prompt in the draft's context makes its proposals right.
        let told = [&want.ids[..], &c.prompt[..]].concat();
        let mut ok = true;
        for (context, least, tag) in [
            (&c.prompt, 0, "the prompt"),
            (&told, DRAFTED / 4, "the answer"),
        ] {
            s.reset()?;
            let first = Advance::prompt(&mut spec, s, &c.prompt)?;
            Advance::begin(&mut spec, s, context, first)?;
            let (mut out, mut last) = (vec![first], first);
            let (mut proposed, mut kept) = (0, 0);
            while out.len() <= DRAFTED {
                let mut took = Vec::new();
                let done = Advance::pass(&mut spec, s, last, &mut took)?;
                proposed += usize::from(done.proposed);
                kept += usize::from(took.len() > 1);
                last = *took.last().ok_or("a pass that took no id")?;
                out.extend(took);
            }
            let same = out[..=DRAFTED] == want.ids[..];
            let good = same && proposed > 0 && kept >= least;
            ok &= good;
            println!(
                "lookup_is_undrafted from {tag}: {DRAFTED} ids {}, windows proposed {proposed}, \
                 proposals kept {kept} (at least {least}) {}",
                if same { "the steps'" } else { "part" },
                verdict(good)
            );
        }
        Ok(ok)
    }

    /// Clause `draft_tap_is_the_step` on `s`, whose sparse layers `layers` are tapped.
    fn draft_tap_is_the_step(s: &mut S, c: &Case, layers: &[usize]) -> Result<bool, GateError> {
        const CLAUSE: &str = "draft_tap_is_the_step";
        let (m, kept) = (MAX_ROWS, 3);
        let mut bad = Vec::new();
        s.reset()?;
        if s.model().body(NAME)?.draft_last().is_ok() {
            bad.push("a reset leaves a last pass".to_owned());
        }
        let row = |s: &S, r: usize| -> Result<(Vec<Vec<u32>>, Vec<u32>), GateError> {
            let (gpu, body) = (s.model().gpu(), s.model().body(NAME)?);
            let lists = layers
                .iter()
                .map(|&l| {
                    let t = body.draft_selected(l)?;
                    let n = t.counts.to_host_vec(gpu.stream())?[r] as usize;
                    let list = t.list.to_host_vec(gpu.stream())?;
                    Ok(list[r * t.stride..r * t.stride + n].to_vec())
                })
                .collect::<Result<_, GateError>>()?;
            let w = body.hidden();
            let hidden = body.draft_hidden()?.to_host_vec(gpu.stream())?;
            let bits = hidden[r * w..(r + 1) * w].iter().map(|x| x.to_bits());
            Ok((lists, bits.collect()))
        };
        stand(s, &c.prompt)?;
        let last = s.model().body(NAME)?.draft_last()?;
        if (last.first as usize, last.rows, last.kept) != (c.prompt.len() - 1, 1, 1) {
            bad.push(format!("the prompt call's last pass is {last:?}"));
        }
        // The row the call left. A list ends at the row's own position; one no longer than the list's
        // width names every row before it.
        let called = row(s, 0)?;
        let top_k = s.model().body(NAME)?.draft_selected(layers[0])?.stride;
        for (list, l) in called.0.iter().zip(layers) {
            let n = u32::try_from(c.prompt.len())?;
            let whole = c.prompt.len() > top_k || list.iter().copied().eq(0..n);
            if list.last() != Some(&(n - 1)) || list.len() > top_k || !whole {
                bad.push(format!(
                    "layer {l}: the prompt call's list is no list of row {}",
                    n - 1
                ));
            }
        }
        let floats = |bits: &[u32]| bits.iter().map(|&b| f32::from_bits(b)).collect::<Vec<_>>();
        // The step's own row, which the steps leave in the tap: a call that kept none would show it.
        s.reset()?;
        for &id in &c.prompt {
            s.step(id, Want::Argmax)?;
        }
        let stepped = rel(&floats(&called.1), &floats(&row(s, 0)?.1));
        // The same row as a later walk's of a few rows: one arm, so `gate_hy4_pp`'s band.
        s.reset()?;
        let (head, tail) = c.prompt.split_at(c.prompt.len() - SPLIT);
        s.prompt_call(head, CallEnd::Unread)?;
        s.prompt_call(tail, CallEnd::Close)?;
        let split = row(s, 0)?;
        let far = rel(&floats(&called.1), &floats(&split.1));
        if split.0 != called.0 || far > SINGLE_BAND {
            bad.push(format!(
                "the prompt call's row is {far:.3e} from the same row's of a call of {SPLIT} ids, lists \
                 the same: {}",
                split.0 == called.0
            ));
        }
        stand(s, &c.prompt)?;
        let mut want = Vec::new();
        for &id in &c.rows[..m] {
            s.step(id, Want::Argmax)?;
            want.push(row(s, 0)?);
            // The tap's list is the one the step's selector left.
            for (i, &l) in layers.iter().enumerate() {
                let own = s.model().body(NAME)?.selection(s.model().gpu(), l)?.0;
                if own != want[want.len() - 1].0[i] {
                    bad.push(format!("layer {l}: the tap is not the step's list"));
                }
            }
        }
        stand(s, &c.prompt)?;
        verified(s, &c.rows[..m])?;
        for (r, want) in want.iter().enumerate() {
            let got = row(s, r)?;
            if got.0 != want.0 {
                bad.push(format!("row {r}: the lists part"));
            }
            if got.1 != want.1 {
                bad.push(format!("row {r}: the hidden rows part"));
            }
        }
        s.commit(kept)?;
        let body = s.model().body(NAME)?;
        let last = body.draft_last()?;
        if (last.first as usize, last.rows, last.anchor()) != (c.prompt.len(), m, kept - 1) {
            bad.push(format!(
                "after the commit of {kept} the last pass is {last:?}"
            ));
        }
        let kv = body.draft_kv(layers[0])?;
        if (kv.first, kv.end as usize) != (0, c.prompt.len() + kept) {
            bad.push(format!("the store's rows are {}..{}", kv.first, kv.end));
        }
        let window = body.kinds().iter().position(|&(dsa, _)| !dsa);
        if let Some(l) = window
            && body.draft_kv(l).is_ok()
        {
            bad.push(format!("window layer {l} hands out a linear store"));
        }
        match arm_draft(s.model_mut(), layers) {
            Err(e) if e.to_string().contains("before the first capture") => {}
            r => bad.push(format!("a tap armed after a capture: {r:?}")),
        }
        println!(
            "{CLAUSE} layers {layers:?} start={} m={m}: every row's list and hidden row the step's, \
             the prompt call's row that of a call of its last {SPLIT} ids within {SINGLE_BAND:.0e} \
             ({far:.3e}; the step's {stepped:.3e} away, a measure), the last pass, the store's bounds and the refusals {}",
            c.prompt.len(),
            verdict(bad.is_empty())
        );
        for b in &bad {
            println!("FAIL: {CLAUSE}: {b}");
        }
        Ok(bad.is_empty())
    }

    /// Clause `a_block_after_an_image`.
    fn a_block_after_an_image(s: &mut S, c: &Case, layers: &[usize]) -> Result<bool, GateError> {
        const CLAUSE: &str = "a_block_after_an_image";
        let rows = given_rows(IMAGE_AT.len(), s.model().body(NAME)?.hidden());
        let stand = |s: &mut S| -> Result<(), GateError> {
            s.reset()?;
            let span = MediaSpan {
                at: IMAGE_AT,
                rows: &rows,
            };
            s.prompt_media(&c.prompt, &[span], Want::Argmax)?;
            Ok(())
        };
        stand(s)?;
        let n = u32::try_from(c.prompt.len())?;
        let (_, _, body) = s.model_mut().body_parts(NAME)?;
        let seat = Tapped::new(body, layers).seat()?;
        let lists = layers
            .iter()
            .map(|&l| {
                let (gpu, body) = (s.model().gpu(), s.model().body(NAME)?);
                let t = body.draft_selected(l)?;
                let live = t.counts.to_host_vec(gpu.stream())?[0] as usize;
                Ok(t.list.to_host_vec(gpu.stream())?[..live].last().copied())
            })
            .collect::<Result<Vec<_>, GateError>>()?;
        let stood =
            seat == Seat {
                pos: n,
                turn: n,
                row: 0,
            } && lists.iter().all(|&e| e == Some(n - 1));
        let want = stepped(s, &c.rows)?;
        stand(s)?;
        let (ids, logits) = verified(s, &c.rows)?;
        s.commit(MAX_ROWS)?;
        let off = row_off((&ids, &logits), (&want.ids, &want.logits));
        let left = differs(&stores(s)?, &want.stores);
        let ok = stood && off.is_none() && left.is_empty();
        println!(
            "{CLAUSE}: {} given rows in a prompt of {n}: {seat:?}, the lists end at {lists:?}; a verify \
             of {MAX_ROWS} that parts from the steps at {off:?}, stores that part [{}] {}",
            IMAGE_AT.len(),
            left.join(", "),
            verdict(ok)
        );
        Ok(ok)
    }

    /// The placed load of `plan` under `residency`, in graph mode; the tap over `tap` armed.
    fn open(
        (plan, inputs): (&Plan<'_>, &PlanInputs),
        residency: Residency,
        tap: &[usize],
    ) -> Result<S, GateError> {
        let t = Instant::now();
        let host = match residency {
            Residency::Off => HOST_CFG,
            Residency::Mid { .. } => HOST_RESIDENCY,
        };
        let mut m: GpuModel<Body> = Body::open_placed_with(
            open_split(Arch::Hy4, RECIPE)?,
            (plan, inputs),
            0,
            host,
            (Some(PassShape::of(PASS_ROWS)), residency),
        )?;
        if !tap.is_empty() {
            arm_draft(&mut m, tap)?;
        }
        m.set_mode(StepMode::Graph);
        placed_load::load_line(m.resident_bytes(), inputs.hp.n_layer, t.elapsed());
        Ok(Session::from_model(m, u32::try_from(CTX)?))
    }

    /// A whole-card load with its verify, in graph mode.
    fn open_whole() -> Result<S, GateError> {
        let mut m = Body::open(Gpu::new()?, open_split(Arch::Hy4, RECIPE)?, CARD_CTX)?;
        arm_verify(&mut m)?;
        m.set_mode(StepMode::Graph);
        Ok(Session::from_model(m, u32::try_from(CARD_CTX)?))
    }

    /// Clause `second_stream_is_steps` on `s`, a load that ran no pass, `on` its name: the verify's second stream
    /// `how`, over the widths `ms`.
    fn second_stream_is_steps(
        (mut s, on): (S, &str),
        (hp, ids): (&Hparams, &[u32]),
        how: SecondStream,
        ms: &[usize],
    ) -> Result<bool, GateError> {
        let tag = format!("second_stream_is_steps {how:?} {on}");
        let reserve = verify_bytes(hp, usize::try_from(s.ctx())?)?;
        let (gpu, w, body) = s.model_mut().body_parts(NAME)?;
        let (one, hosted) = (body.verify_device_bytes(), body.hosted_layers());
        body.set_verify_stream(gpu, w, how)?;
        let made = body.verify_device_bytes();
        let mut ok = made as u64 <= reserve;
        println!(
            "{tag}: the verify's {made} bytes ({one} as loaded) inside its reserve of {reserve} {}",
            verdict(ok)
        );
        // Every layer's attention and every routed layer's shared expert, but on a layer with a host share, which is
        // routed.
        let routed = (0..hp.n_layer).filter(|&l| !hp.dense(l)).count();
        let want = hp.n_layer + routed - 2 * hosted;
        let forks = |s: &S, mode: &str| -> Result<bool, GateError> {
            let ran = s.model().body(NAME)?.verify().map_or(0, RowsPass::forks);
            let good = ran > 0 && ran == want;
            println!(
                "{tag} {mode}: {ran} forks a pass of {} layers, {routed} routed, {hosted} with a host share; \
                 {want} expected {}",
                hp.n_layer,
                verdict(good)
            );
            Ok(good)
        };
        let cs = cases(&mut s, ids, &STARTS[..2])?;
        ok &= verify_is_steps(&mut s, &cs, ms, &tag)?;
        ok &= commit_takes_back(&mut s, &cs[..1], &[MAX_ROWS], &tag)?;
        ok &= forks(&s, "graph")?;
        s.reset()?;
        s.model_mut().set_mode(StepMode::Eager);
        let eager = format!("{tag} eager");
        ok &= verify_is_steps(&mut s, &cs[..1], &[4, MAX_ROWS], &eager)?;
        ok &= forks(&s, "eager")?;
        let (gpu, w, body) = s.model_mut().body_parts(NAME)?;
        let late = body.set_verify_stream(gpu, w, SecondStream::Off).err();
        let good = late
            .as_ref()
            .is_some_and(|e| e.to_string().contains("a second stream set after a pass"));
        println!("{tag}: set after a pass: {late:?} {}", verdict(good));
        Ok(ok && good)
    }

    pub fn run() -> Result<(), GateError> {
        if Tier::from_env()? != Tier::Fixture {
            return Err(format!(
                "{NAME}: the clauses read the fixture's 64-row ring and its whole-card load: \
                 BLOOMERY_TIER=fixture just {RECIPE}"
            )
            .into());
        }
        let path = tier::fixture_set("the verify", &fixture::LCPP, E)?;
        let man = RefManifest::open(&path, &fixture::LCPP)?;
        let ids = prompt_tables::tokens(&man)?.to_vec();
        let widths: Vec<usize> = (2..=MAX_ROWS).collect();

        let read = PlanInputs::read(&open_split(Arch::Hy4, RECIPE)?)?;
        let ctx = usize::try_from(CTX)?;
        let sparse: Vec<usize> = (0..read.hp.n_layer).filter(|&l| read.hp.dsa(l)).collect();
        let reserve = verify_bytes(&read.hp, ctx)? + draft_tap_bytes(&read.hp, sparse.len());
        let inputs = hy4_pass::inputs_for(&read, ctx, PassShape::of(PASS_ROWS))?
            .with_verify_reserve(reserve);
        let machine =
            workstation::placed_on(gate_card::card()?, read.hp.n_layer, workstation::SCRATCH);
        let levers = placed_load::levers(&inputs, &machine, Tier::Fixture)?;
        let plan = inputs.plan(&machine, CTX, &levers)?;

        let mut s = open((&plan, &inputs), Residency::Off, &[])?;
        let body = s.model().body(NAME)?;
        let (hosted, made) = (body.hosted_layers(), body.verify_device_bytes());
        let shared = plan.n_l.iter().filter(|&&n| n > 0).count();
        let mut ok = hosted > 0 && shared > 0 && made as u64 <= reserve;
        println!(
            "the load: {hosted} layers with a host share, {shared} with experts on the card, the \
             verify's {made} bytes inside its reserve of {reserve} {}",
            verdict(ok)
        );
        let cs = cases(&mut s, &ids, &STARTS)?;
        let before = s.model().body(NAME)?.host_stats().map(|h| h.host_slots);
        ok &= verify_is_steps(&mut s, &cs, &widths, "verify_is_steps")?;
        let after = s.model().body(NAME)?.host_stats().map(|h| h.host_slots);
        let served = before.zip(after).is_some_and(|(b, a)| a > b);
        println!(
            "the host served slots of the passes: {before:?} then {after:?} {}",
            verdict(served)
        );
        ok &= served;
        ok &= commit_takes_back(&mut s, &cs, &widths, "commit_takes_back")?;
        ok &= the_clause_reads_each_store(&mut s, &cs[0])?;
        ok &= windows_follow_windows(&mut s, &cs[0])?;
        ok &= a_window_crosses_a_page(&mut s, &ids)?;
        ok &= a_window_ends_the_context(&mut s, &ids)?;
        ok &= a_cut_after_windows(&mut s, &cs[0])?;
        // Every start is one past a pool's end, so its checkpoint, one id back, holds no row of an
        // open pool. Two ids more and it holds two: the cut has the index rings to bring back.
        let inside = cases(&mut s, &ids, &[("open pool", cs[0].prompt.len() + 2)])?;
        ok &= a_cut_after_windows(&mut s, &inside[0])?;
        ok &= a_waiting_verify_is_dropped(&mut s, &cs[0])?;
        let wrapped = cases(&mut s, &ids, &[WRAPPED])?;
        for (c, other) in [
            (&cs[0], &cs[2]),
            (&cs[1], &cs[2]),
            (&cs[2], &cs[0]),
            (&wrapped[0], &cs[2]),
        ] {
            ok &= a_state_put_back_is_the_sequence(&mut s, &inputs.hp, (c, other))?;
        }
        ok &= a_branch_goes_back_to_a_message(&mut s, &ids, &cs[0])?;
        ok &= a_state_with_an_image_is_the_sequence(&mut s, (&cs[0], &cs[2]))?;
        ok &= an_image_call_leaves_its_ends(&mut s, &cs[0])?;
        stand(&mut s, &cs[0].prompt)?;
        let foreign = saved_bytes(&mut s)?;
        ok &= lookup_is_undrafted(&mut s, &cs[0])?;
        s.reset()?;
        s.model_mut().set_mode(StepMode::Eager);
        ok &= verify_is_steps(&mut s, &cs[..1], &[4], "verify_is_steps eager")?;
        stand(&mut s, &cs[0].prompt)?;
        // Every row, then the first `part` of them and one more after a refused window's.
        let part = 3;
        let mut off = stepped(&mut s, &cs[0].rows)?.logits;
        off.extend(stepped(&mut s, &cs[0].rows[..=part])?.logits);
        drop(s);

        if tier::run_clause("verify_under_residency", Tag::SelfConsistency)? {
            let residency = residency_clauses::mid_of(&plan.n_l)
                .ok_or("no routed layer holds a pinned expert, a spare and a moving slot")?;
            let mut s = open((&plan, &inputs), residency, &[])?;
            let layers = TierBody::hybrid(s.model().body(NAME)?).slots().layers();
            let orders =
                residency_clauses::host_first_orders(&plan, layers, inputs.hp.experts.n_expert);
            let order: Vec<&[u32]> = orders.iter().map(Vec::as_slice).collect();
            let seed = s
                .model_mut()
                .residency_reseed(&order)?
                .ok_or("the load runs no machine")?;
            stand(&mut s, &cs[0].prompt)?;
            let mut rows = verified(&mut s, &cs[0].rows)?.1;
            s.commit(MAX_ROWS)?;
            rows.extend(verified(&mut s, &cs[0].rows)?.1.into_iter().take(part));
            s.commit(part)?;
            rows.extend(stepped(&mut s, &cs[0].rows[part..=part])?.logits);
            let worst = rows
                .iter()
                .zip(&off)
                .map(|(a, b)| rel(a, b))
                .fold(0.0, f64::max);
            let good = seed.copies > 0 && rows.len() == off.len() && worst <= RESIDENCY_BAND;
            println!(
                "verify_under_residency {residency:?}: {} experts reseeded onto the card, {} rows of \
                 two verifies ({MAX_ROWS} and {part} of {MAX_ROWS} accepted) and a step within \
                 {worst:.3e} of the steps of the load with no machine, band {RESIDENCY_BAND:.1e} {}",
                seed.copies,
                rows.len(),
                verdict(good)
            );
            ok &= good;
        }
        let mut s = open((&plan, &inputs), Residency::Off, &sparse)?;
        for c in &cs[..2] {
            ok &= draft_tap_is_the_step(&mut s, c, &sparse)?;
        }
        ok &= a_block_after_an_image(&mut s, &cs[0], &sparse)?;
        ok &= a_swap_keeps_the_waiting_verify(&mut s, (&cs[0], &cs[1]))?;
        drop(s);

        let mut m = Body::open(Gpu::new()?, open_split(Arch::Hy4, RECIPE)?, CARD_CTX)?;
        arm_verify(&mut m)?;
        let twice = arm_verify(&mut m).err().map(|e| e.to_string());
        let good = twice
            .as_ref()
            .is_some_and(|e| e.contains("whose verify is armed"));
        ok &= good;
        println!("a second arm_verify: {twice:?} {}", verdict(good));
        m.set_mode(StepMode::Graph);
        let mut s = Session::from_model(m, u32::try_from(CARD_CTX)?);
        // The whole-card load steps its prompt, so its rows are its own.
        let cs = cases(&mut s, &ids, &STARTS[..1])?;
        let tag = "whole_card_verify_is_steps";
        ok &= verify_is_steps(&mut s, &cs, &[2, MAX_ROWS], tag)?;
        ok &= commit_takes_back(&mut s, &cs, &[MAX_ROWS], tag)?;
        ok &= a_foreign_state_is_refused(&mut s, &cs[0], &foreign)?;
        drop(s);
        ok &= a_state_partly_on_the_host(&ids, &cs[0])?;

        let text = (&read.hp, ids.as_slice());
        let placed = (open((&plan, &inputs), Residency::Off, &[])?, "placed");
        ok &= second_stream_is_steps(placed, text, SecondStream::On, &widths)?;
        let whole = (open_whole()?, "whole card");
        ok &= second_stream_is_steps(whole, text, SecondStream::On, &widths)?;
        let whole = (open_whole()?, "whole card");
        ok &= second_stream_is_steps(whole, text, SecondStream::Late, &[2, MAX_ROWS])?;

        println!("{}", tier::tally_line());
        if !ok {
            return Err(checks_failed());
        }
        println!(
            "PASSED: {NAME}: a verify of 2 to {MAX_ROWS} rows is as many decode steps bit for bit \
             in every row and every store, on the placed load and the whole-card one, on each with \
             the second stream too; a commit of \
             every accepted count leaves the undrafted run's stores and next {AFTER} steps, over a \
             page's end, up to the context's end, before a cut and across a slot swap; a saved \
             sequence put back goes on as the one nobody saved, with an image's rows and with pages on \
             the host too, and another load's is refused; an image's call leaves a point at each of its \
             ends; the take-back of the window ring, of the open pool and of the engram history is each seen \
             when left out; the lookup drafts the undrafted ids; the draft's tap holds the step's \
             lists and hidden rows"
        );
        Ok(())
    }
}
