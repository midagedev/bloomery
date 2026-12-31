//! The engram rows of a bulk pass, read beside its layers ([`RowStage`]). A row's id comes from the
//! prompt's tokens alone, so the group's plan hashes them ([`Body::plan_group`]) and threads of
//! the pass's own read the rows from the drive, site by site in layer order and batch by batch,
//! while the card and the host run the layers before the site; the site's step waits for its own
//! batch's rows and for no others'.

use std::cell::Cell;

use threads::ahead::{Ahead, AheadError};
use threads::helper::float_caller;

use bloomery_gpu::{LentUploads, PinnedStage};

use super::*;
use crate::chain::glue::{SiteReader, SiteRows};

/// Threads that read, and tokens a thread asks the drive for at a time. The threads sleep on the
/// drive; what they have in flight, a site's rows of 512 tokens, is far past a drive's queue.
const READERS: usize = 8;
const PIECE: usize = 64;

/// The host's room for a pass's rows and their ids, and the readers.
pub(super) struct RowStage {
    /// `[site][token][word]`, and `[token][site][row]`.
    rows: PinnedStage<u32>,
    ids: Vec<u32>,
    readers: Vec<SiteReader>,
    /// Tokens of a pass, ids of a token over every site, words of a token's rows of one.
    tokens: usize,
    token_ids: usize,
    site_words: usize,
    /// Tokens whose ids stand for the group under way; 0 where its images carry the rows.
    planned: usize,
}

/// A batch's rows of one site as its step takes them: the site at layer `layer`, the batch's set,
/// and the group's tokens they are of.
pub(super) struct SiteRun {
    pub layer: usize,
    pub site: usize,
    pub set: usize,
    pub tokens: Range<usize>,
}

/// One read: a site's rows of up to [`PIECE`] tokens, their ids and where they go.
struct Piece<'b> {
    site: usize,
    ids: &'b [u32],
    out: &'b mut [u32],
}

/// A group's rows while its layers run.
pub(super) struct RowsAhead<'b> {
    reads: Ahead<Piece<'b>, GpuError>,
    uploads: LentUploads<'b, u32>,
    runs: Vec<SiteRun>,
    site_words: usize,
    /// The step's waits for reads not done, in nanoseconds, and the reads it took.
    waited: Cell<u64>,
    taken: Cell<u64>,
}

/// The pieces of a run of `n` tokens.
fn pieces(n: usize) -> usize {
    n.div_ceil(PIECE)
}

/// The reads of `runs`, ascending by site and then by token, over `rows`, `[site][token][word]`,
/// and the ids of the group's tokens, `ids`: a site has room for `tokens` tokens of `words` words,
/// and a token has `token_ids` ids. Refused by name: a run past the ids or out of order.
fn deal<'b>(
    rows: &'b mut [u32],
    ids: &'b [u32],
    runs: &[SiteRun],
    [tokens, token_ids, words]: [usize; 3],
) -> Result<Vec<Piece<'b>>, GpuError> {
    let (mut rest, mut at) = (rows, 0);
    let mut reads = Vec::new();
    for r in runs {
        for t in r.tokens.clone().step_by(PIECE) {
            let end = (t + PIECE).min(r.tokens.end);
            let from = (r.site * tokens + t) * words;
            let read = ids.get(t * token_ids..end * token_ids);
            let place = from
                .checked_sub(at)
                .filter(|_| end <= tokens)
                .and_then(|skip| std::mem::take(&mut rest).get_mut(skip..))
                .and_then(|r| r.split_at_mut_checked((end - t) * words));
            let (Some(ids), Some((out, after))) = (read, place) else {
                return Err(GpuError::Shape {
                    what: WHAT,
                    detail: format!(
                        "site {}'s rows of tokens {t}..{end}, of a group of {} ids at {token_ids} \
                         a token, in a room for {tokens} a site, behind word {at} of it",
                        r.site,
                        ids.len()
                    ),
                });
            };
            (rest, at) = (after, from + (end - t) * words);
            reads.push(Piece {
                site: r.site,
                ids,
                out,
            });
        }
    }
    Ok(reads)
}

impl RowStage {
    /// The room of a pass of `tokens` tokens over `rows`' tables, whose rows are whole words.
    pub(super) fn new(gpu: &Gpu, rows: &SiteRows, tokens: usize) -> Result<RowStage, GpuError> {
        let (token_ids, site_words) = (rows.token_ids(), rows.site_bytes() / 4);
        Ok(RowStage {
            rows: PinnedStage::new(gpu.context(), rows.sites() * tokens * site_words)?,
            ids: vec![0; tokens * token_ids],
            readers: (0..READERS).map(|_| rows.reader(PIECE)).collect(),
            tokens,
            token_ids,
            site_words,
            planned: 0,
        })
    }

    /// Tokens the room holds, and its host bytes.
    pub(super) fn tokens(&self) -> usize {
        self.tokens
    }

    pub(super) fn bytes(&self) -> usize {
        4 * (self.rows.len() + self.ids.len())
    }

    /// The ids' room for a group of `n` tokens, for its plan to fill; nothing is planned until
    /// [`RowStage::plan`] says so.
    pub(super) fn ids_mut(&mut self, n: usize) -> Result<&mut [u32], GpuError> {
        self.planned = 0;
        let (have, want) = (self.tokens, n * self.token_ids);
        self.ids.get_mut(..want).ok_or_else(|| GpuError::Shape {
            what: WHAT,
            detail: format!("the engram rows of {n} tokens in a room for {have}"),
        })
    }

    pub(super) fn token_ids(&self) -> usize {
        self.token_ids
    }

    /// The group's ids stand for its first `n` tokens; 0 for a group whose images carry its rows.
    pub(super) fn plan(&mut self, n: usize) {
        self.planned = n;
    }

    /// Whether the group's images leave its rows to the stage.
    pub(super) fn planned(&self) -> bool {
        self.planned > 0
    }

    /// Run `f` while the readers read the rows of `runs`, in order: ascending by site, then by
    /// token. A failure of `f` ends the reading. `f`'s value, the step's wait in microseconds and
    /// the reads it took.
    pub(super) fn beside<R>(
        &mut self,
        runs: Vec<SiteRun>,
        f: impl FnOnce(&RowsAhead<'_>) -> Result<R, GpuError>,
    ) -> Result<(R, [u64; 2]), GpuError> {
        let planned = std::mem::take(&mut self.planned);
        let ids = &self.ids[..planned * self.token_ids];
        let (rows, uploads) = self.rows.lend()?;
        let shape = [self.tokens, self.token_ids, self.site_words];
        let reads = deal(rows, ids, &runs, shape)?;
        let ahead = RowsAhead {
            reads: Ahead::new(reads),
            uploads,
            runs,
            site_words: self.site_words,
            waited: Cell::new(0),
            taken: Cell::new(0),
        };
        let (reads, failed) = (&ahead.reads, Mutex::new(None));
        let ran = std::thread::scope(|s| {
            for (i, reader) in self.readers.iter_mut().enumerate() {
                let failed = &failed;
                let spawned = std::thread::Builder::new()
                    .name(format!("engram-rows-{i}"))
                    .spawn_scoped(s, move || match float_caller() {
                        Ok(()) => reads.work(|p| reader.read(p.site, p.ids, p.out)),
                        Err(e) => {
                            let e = GpuError::plan("an engram row reader", e);
                            failed
                                .lock()
                                .unwrap_or_else(PoisonError::into_inner)
                                .get_or_insert(e);
                            reads.stop();
                        }
                    });
                if let Err(e) = spawned {
                    reads.stop();
                    return Err(GpuError::plan("an engram row reader", e));
                }
            }
            let ran = f(&ahead);
            // The layers took every read, or failed and take no more.
            reads.stop();
            ran
        });
        // A reader that never read says why, before the step that missed its rows.
        if let Some(e) = failed.into_inner().unwrap_or_else(PoisonError::into_inner) {
            return Err(e);
        }
        Ok((ran?, [ahead.waited.get() / 1000, ahead.taken.get()]))
    }
}

impl RowsAhead<'_> {
    /// The copies of the rows of the site at layer `layer` for the batch `set`, `tokens` of them,
    /// into `dst` from its start, each enqueued on `stream` once its read is done: how many.
    pub(super) fn put(
        &self,
        stream: &CudaStream,
        (layer, set): (usize, usize),
        tokens: usize,
        dst: &mut DeviceBuffer<u32>,
    ) -> Result<u64, GpuError> {
        let mut first = 0;
        let run = self.runs.iter().find(|r| {
            let this = (r.layer, r.set) == (layer, set);
            if !this {
                first += pieces(r.tokens.len());
            }
            this
        });
        let run = run.filter(|r| r.tokens.len() == tokens);
        let run = run.ok_or_else(|| GpuError::Shape {
            what: WHAT,
            detail: format!(
                "the engram step at layer {layer} asks for the rows of {tokens} tokens of batch \
                 {set} that the pass did not read"
            ),
        })?;
        let count = pieces(run.tokens.len());
        for k in 0..count {
            let t0 = Instant::now();
            let piece = self.reads.take(first + k).map_err(|e| match e {
                AheadError::Failed(e) => e,
                AheadError::Ended => GpuError::State {
                    what: WHAT,
                    missing: "the pass's engram rows: their readers ended before they were read",
                },
                AheadError::Taken => GpuError::State {
                    what: WHAT,
                    missing: "the batch's engram rows: a step took them before",
                },
            })?;
            self.waited.set(self.waited.get() + nanos(t0.elapsed()));
            self.uploads
                .upload(stream, piece.out, dst, k * PIECE * self.site_words)?;
        }
        self.taken.set(self.taken.get() + count as u64);
        Ok(count as u64)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every read has its own tokens' ids and its own place, `[site][token]`: what a reader writes
    /// of a token's ids stands where the token's step takes it, the tokens a layer does not run
    /// and the room past the group untouched.
    #[test]
    fn a_read_has_its_tokens_ids_and_place() {
        let run = |layer, site, set, tokens| SiteRun {
            layer,
            site,
            set,
            tokens,
        };
        let runs = [
            run(1, 0, 0, 0..130),
            run(1, 0, 1, 130..200),
            run(14, 2, 0, 8..130),
            run(14, 2, 1, 130..200),
        ];
        let (tokens, token_ids, words) = (256, 6, 3);
        let ids: Vec<u32> = (0..200 * token_ids as u32).collect();
        let mut rows = vec![u32::MAX; 3 * tokens * words];
        let reads = deal(&mut rows, &ids, &runs, [tokens, token_ids, words]).unwrap();
        assert_eq!(reads.len(), 3 + 2 + 2 + 2);
        for p in reads {
            for (ids, out) in p.ids.chunks(token_ids).zip(p.out.chunks_mut(words)) {
                out.fill(ids[0] + p.site as u32);
            }
        }
        for site in 0..3 {
            for t in 0..tokens {
                let ran = site != 1 && t < 200 && (site == 0 || t >= 8);
                let want = if ran {
                    (t * token_ids + site) as u32
                } else {
                    u32::MAX
                };
                assert_eq!(
                    rows[(site * tokens + t) * words..][..words],
                    [want; 3],
                    "{site} {t}"
                );
            }
        }
    }

    /// A run past the group's ids, past a site's room, or behind one dealt already is refused.
    #[test]
    fn a_run_out_of_its_group_or_order_is_refused() {
        let refused = |ids: usize, runs: &[(usize, Range<usize>)]| {
            let runs: Vec<SiteRun> = runs
                .iter()
                .map(|(site, tokens)| SiteRun {
                    layer: 0,
                    site: *site,
                    set: 0,
                    tokens: tokens.clone(),
                })
                .collect();
            deal(&mut [0; 2 * 128], &vec![0; ids], &runs, [128, 1, 1]).is_err()
        };
        assert!(!refused(100, &[(0, 0..100), (1, 0..100)]));
        assert!(refused(100, &[(0, 0..101)]));
        assert!(refused(150, &[(0, 0..130)]));
        assert!(refused(100, &[(1, 0..64), (0, 0..64)]));
        assert!(refused(100, &[(0, 0..64), (0, 32..64)]));
        assert!(refused(100, &[(2, 0..64)]));
    }
}
