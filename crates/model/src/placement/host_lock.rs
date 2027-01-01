//! The host tier held in RAM: the file bytes of the plan's host segments,
//! read and locked where they lie — in the shards' own mappings, nothing
//! copied. One derivation, [`HostSet`], names those pages; a load populates
//! them ([`HostSet::populate`]) so that no decode step takes the first-touch
//! read, and a serving process may also lock them ([`HostLock`]) so that no
//! other reader of the page cache can evict an expert page from under a step.
//! Both walk the same set, so the populated bytes and the locked bytes are
//! the same bytes by construction. A host tier that reads its routed gates
//! and ups from the r8 sidecar has a set of both files ([`HostSet::of`] over
//! an [`R8Source`] that reads one): those stacks' runs in the sidecar's
//! mapping, everything else in the shards'.
//!
//! Every walk over a set — the populate, the lock and the residency count —
//! cuts the set's files into the same chunks of about equal pages, a thread
//! each: one thread reads a file's pages one fault's read-around at a time,
//! and the device serves several at once, so no file, however large, is left
//! to one thread.
//!
//! A disk that seeks and stands alone is the exception to every walk that
//! reads ([`reads_in_order`]): its readers take the head from each other, so a
//! populate there runs on one thread, in file order.
//!
//! The complement lives here too: [`PageDrop`] releases file bytes the load
//! has put on a card and no later reader needs, so that the upload does not
//! leave them in the page cache in place of the host tier's; what the host set
//! holds too is spared ([`PageDrop::sparing`]), and [`card_pages`] says whether
//! a load drops the rest or has the room to keep it for the next start.

use std::fmt;
use std::fs::File;
use std::io;
use std::ops::Range;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::thread;
use std::time::{Duration, Instant};

use gguf::{Gguf, Split};
use os::Populated;

use super::load_progress::{self, Tally};
use super::{
    Device, ExpertList, Format, ModelTensor, ModelTensors, PlacementError, Plan, Row, Segment,
};
use crate::ops::{StackRuns, stack_runs};
use crate::r8file::{R8Error, R8Source, Sidecar};

/// Bytes per page of this host (`sysconf(_SC_PAGESIZE)`), the unit a lock is
/// taken and counted in; a host whose base page the row room cannot count in
/// is refused by name.
pub fn page_bytes() -> Result<u64, PlacementError> {
    os::page_bytes().map_err(|e| PlacementError::Host(e.to_string()))
}

/// About how many chunks, a thread each, a walk cuts a set into: several
/// times the reads one thread keeps in flight, so that the device, not one
/// thread, bounds the walk.
pub(crate) const WALK_CHUNKS: u64 = 16;

/// Whether a load of `split` reads it in file order, one reader at a time ([`ReadOrder`]).
#[must_use]
pub fn reads_in_order(split: &Split) -> bool {
    ReadOrder::of(split).in_order()
}

/// How a load reads a split, and the disk that decides it. A shard on one disk that seeks
/// ([`os::SeekingDisk`]) is read in file order by one reader, as each more reader costs every other a
/// seek a read. An array serves its disks at once and a drive with no seek loses nothing, so both keep
/// [`WALK_CHUNKS`] readers, and so does a virtual disk, whose word on its seeks is its host's.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ReadOrder(Option<os::SeekingDisk>);

impl ReadOrder {
    /// The order of `split`'s shards: the first disk that seeks among them decides, else the first
    /// that only says so is named.
    #[must_use]
    pub fn of(split: &Split) -> ReadOrder {
        ReadOrder::by(
            (0..split.shard_count())
                .filter(|&s| split.shard(s).is_some_and(Gguf::file_backed))
                .filter_map(|s| split.shard_path(s))
                .filter_map(os::SeekingDisk::of),
        )
    }

    /// [`ReadOrder::of`] over the shards' `disks`.
    fn by(disks: impl Iterator<Item = os::SeekingDisk>) -> ReadOrder {
        let mut named = None;
        for disk in disks {
            if disk.seeks() {
                return ReadOrder(Some(disk));
            }
            named.get_or_insert(disk);
        }
        ReadOrder(named)
    }

    /// One reader, in file order.
    #[must_use]
    pub fn in_order(&self) -> bool {
        self.0.as_ref().is_some_and(os::SeekingDisk::seeks)
    }
}

impl fmt::Display for ReadOrder {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match &self.0 {
            None => f.write_str("by several readers"),
            Some(os::SeekingDisk {
                name,
                virtual_by: None,
            }) => write!(
                f,
                "by one reader in file order ({name} is one disk that seeks)"
            ),
            Some(os::SeekingDisk {
                name,
                virtual_by: Some(by),
            }) => write!(
                f,
                "by several readers ({name} says it seeks and is a virtual disk: {by})"
            ),
        }
    }
}

/// The bytes of a span a populate reads in before it says so ([`HostSet::populate`]): a span of consecutive
/// experts is gigabytes, and a load's progress would stand still over it. A multiple of every page size.
const WALK_PIECE: usize = 256 << 20;

/// A file of a host set: a shard of the split, or the r8 sidecar, which
/// messages name by its path.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum HostFile {
    Shard(usize),
    Sidecar(PathBuf),
}

impl fmt::Display for HostFile {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            HostFile::Shard(s) => write!(f, "shard {s}"),
            HostFile::Sidecar(p) => write!(f, "sidecar {}", p.display()),
        }
    }
}

/// The pages of every host segment a plan keeps, per shard: page ranges
/// `[first, end)` of the shard's mapping, sorted and merged where they touch;
/// and, for a host tier that reads the r8 sidecar, the same of its mapping.
#[derive(Clone, Debug)]
pub struct HostSet {
    page: u64,
    /// Only shards with at least one range, in shard order.
    shards: Vec<(usize, Vec<Range<u64>>)>,
    /// The sidecar the set was built beside and its ranges: every walk's
    /// pair must read this open of it ([`R8Source::reads`]).
    side: Option<(Arc<Sidecar>, Vec<Range<u64>>)>,
    /// What [`HostSet::holds`] answers from when the set also knows runs it
    /// does not walk ([`HostSet::of_known`]): per shard, then the sidecar's,
    /// the walked runs and the known ones merged. `None`: the walked runs.
    held: Option<(Vec<Runs>, Runs)>,
}

/// One chunk of a walk over a [`HostSet`]: one thread's pages of one file.
#[derive(Clone, Debug)]
pub struct ChunkWalk {
    pub file: HostFile,
    /// Page spans walked: the host segments' ranges, merged where they
    /// touch, cut where two chunks meet.
    pub spans: usize,
    /// Bytes walked, whole pages.
    pub bytes: u64,
    /// This chunk's calls end to end — the reads of the pages that were not
    /// in the page cache.
    pub wall: Duration,
}

/// One file's chunks of a [`Walk`].
#[derive(Clone, Debug)]
pub struct FileWalk {
    pub file: HostFile,
    /// Its chunks, a thread each.
    pub chunks: usize,
    /// Its chunks' spans.
    pub spans: usize,
    /// Its chunks' bytes, whole pages.
    pub bytes: u64,
    /// Its slowest chunk's wall.
    pub wall: Duration,
}

/// A walk over every file of a [`HostSet`], one thread per chunk.
#[derive(Clone, Debug)]
pub struct Walk {
    chunks: Vec<ChunkWalk>,
    wall: Duration,
}

impl Walk {
    /// Bytes walked, whole pages, over every shard and the sidecar.
    #[must_use]
    pub fn bytes(&self) -> u64 {
        self.chunks.iter().map(|c| c.bytes).sum()
    }

    /// The part of [`Walk::bytes`] in the sidecar's mapping; 0 without one.
    #[must_use]
    pub fn sidecar_bytes(&self) -> u64 {
        self.chunks
            .iter()
            .filter(|c| matches!(c.file, HostFile::Sidecar(_)))
            .map(|c| c.bytes)
            .sum()
    }

    /// Per chunk, in file order and in page order within a file.
    #[must_use]
    pub fn chunks(&self) -> &[ChunkWalk] {
        &self.chunks
    }

    /// Per file, in file order.
    #[must_use]
    pub fn files(&self) -> Vec<FileWalk> {
        let mut out: Vec<FileWalk> = Vec::new();
        for c in &self.chunks {
            match out.last_mut() {
                Some(f) if f.file == c.file => {
                    f.chunks += 1;
                    f.spans += c.spans;
                    f.bytes += c.bytes;
                    f.wall = f.wall.max(c.wall);
                }
                _ => out.push(FileWalk {
                    file: c.file.clone(),
                    chunks: 1,
                    spans: c.spans,
                    bytes: c.bytes,
                    wall: c.wall,
                }),
            }
        }
        out
    }

    /// The whole walk end to end, all chunks' threads.
    #[must_use]
    pub fn wall(&self) -> Duration {
        self.wall
    }
}

/// One file's pages in a [`HostSet`] and how many of them `mincore` found
/// resident ([`HostSet::resident`]).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FileResidency {
    pub file: HostFile,
    pub resident: u64,
    pub pages: u64,
}

impl HostSet {
    /// The file bytes of every segment `plan` puts on the host in the file's
    /// format whose tensor `keep` selects: each run of consecutive experts of
    /// an expert stack's list, or the whole tensor. Each run grows outward to
    /// whole pages and the pages merge per shard. `plan` must be a plan of
    /// `src`'s split's tensors. When `src` reads the r8 sidecar, every tensor
    /// the sidecar holds is read from it: those tensors' runs are pages of
    /// the sidecar's mapping, at its offsets — the sidecar keeps each
    /// expert's byte range of the stack — and pages of no shard; every other
    /// tensor's are the shards'.
    pub fn of(
        src: R8Source<'_>,
        plan: &Plan<'_>,
        keep: impl Fn(&ModelTensor) -> bool,
    ) -> Result<HostSet, PlacementError> {
        HostSet::of_with(src, plan, keep, &[])
    }

    /// [`HostSet::of_known`] with no known runs.
    pub fn of_with(
        src: R8Source<'_>,
        plan: &Plan<'_>,
        keep: impl Fn(&ModelTensor) -> bool,
        extra: &[(usize, ExpertList)],
    ) -> Result<HostSet, PlacementError> {
        HostSet::of_known(src, plan, keep, extra, &[])
    }

    /// [`HostSet::of`] with `extra` and `known` too: per entry, the experts
    /// of the plan's model tensor at that index which the host must serve
    /// besides its own segments (adaptive residency's churn pool,
    /// [`super::churn`]) — each expert's run in the sidecar when it holds the
    /// tensor, else in the shard. `extra`'s runs are walked as host segments
    /// of theirs are: read in and locked with them, counted in the set's
    /// bytes. `known`'s are held and never walked: [`HostSet::serves`] answers
    /// for them by `mincore`, [`HostSet::populate_run`] reads them in from the
    /// mapping, and the page cache may let them go (a churn pool the host's
    /// room did not take).
    pub fn of_known(
        src: R8Source<'_>,
        plan: &Plan<'_>,
        keep: impl Fn(&ModelTensor) -> bool,
        extra: &[(usize, ExpertList)],
        known: &[(usize, ExpertList)],
    ) -> Result<HostSet, PlacementError> {
        let (split, sidecar) = (src.split(), src.sidecar());
        let side_of = sidecar.map(Arc::as_ref);
        let page = page_bytes()?;
        let (pages, side) = host_pages(split, side_of, plan, &keep, extra, page)?;
        let held = if known.is_empty() {
            None
        } else {
            let both: Vec<(usize, ExpertList)> = extra.iter().chain(known).cloned().collect();
            Some(host_pages(split, side_of, plan, &keep, &both, page)?)
        };
        let shards = pages
            .into_iter()
            .enumerate()
            .filter(|(_, runs)| !runs.is_empty())
            .collect();
        Ok(HostSet {
            page,
            shards,
            side: sidecar.map(|s| (Arc::clone(s), side)),
            held,
        })
    }

    /// Bytes of the set, whole pages.
    #[must_use]
    pub fn bytes(&self) -> u64 {
        self.pages() * self.page
    }

    /// Pages of the set, the sidecar's included.
    #[must_use]
    pub fn pages(&self) -> u64 {
        self.shards
            .iter()
            .flat_map(|(_, runs)| runs)
            .chain(self.side.iter().flat_map(|(_, runs)| runs))
            .map(|r| r.end - r.start)
            .sum()
    }

    /// Pages of the set per file, in file order: each shard with ranges,
    /// then the sidecar, when the set reads one.
    #[must_use]
    pub fn files(&self) -> Vec<(HostFile, u64)> {
        self.runs()
            .into_iter()
            .map(|(file, runs)| (file, runs.iter().map(|r| r.end - r.start).sum()))
            .collect()
    }

    /// The set's page ranges `[first, end)` per file, in file order: each
    /// shard with ranges, then the sidecar, when the set reads one.
    #[must_use]
    pub fn runs(&self) -> Vec<(HostFile, &[Range<u64>])> {
        let mut out: Vec<(HostFile, &[Range<u64>])> = self
            .shards
            .iter()
            .map(|(s, runs)| (HostFile::Shard(*s), runs.as_slice()))
            .collect();
        if let Some((side, runs)) = &self.side {
            out.push((
                HostFile::Sidecar(side.path().to_path_buf()),
                runs.as_slice(),
            ));
        }
        out
    }

    /// The sidecar whose pages the set holds, when it holds some.
    #[must_use]
    pub(crate) fn sidecar(&self) -> Option<&Arc<Sidecar>> {
        self.side.as_ref().map(|(s, _)| s)
    }

    /// Read every page of the set into the page cache and map it in `src`'s
    /// mappings (`MADV_POPULATE_READ`, else a read a page: [`populate_span`]),
    /// one thread per chunk, or one thread for them all in file order where the split's drive asks
    /// it ([`reads_in_order`]). A page already cached costs its page-table entry
    /// only. A kernel without `MADV_POPULATE_READ` prints one line.
    pub fn populate(&self, src: R8Source<'_>) -> Result<Walk, PlacementError> {
        let by = if reads_in_order(src.split()) {
            Readers::InOrder
        } else {
            Readers::Chunks
        };
        self.populate_told(src, by, &load_progress::LOAD)
    }

    /// [`HostSet::populate`] by `by`, counting into `tally` as a load's bytes do: the set's whole pages
    /// expected before the walk, and each [`WALK_PIECE`] of a span placed once it is in.
    fn populate_told(
        &self,
        src: R8Source<'_>,
        by: Readers,
        tally: &Tally,
    ) -> Result<Walk, PlacementError> {
        let said = AtomicBool::new(false);
        tally.expect(self.bytes());
        walk_by(src, self, by, |span| {
            for piece in span.chunks(WALK_PIECE) {
                if populate_span(piece, self.page, advise_populate)? == Populated::Touched
                    && !said.swap(true, Ordering::Relaxed)
                {
                    eprintln!("{NO_POPULATE_READ}");
                }
                tally.placed((piece.len() as u64).next_multiple_of(self.page));
            }
            Ok(0)
        })
        .1
        .map(|(w, _)| w)
    }

    /// The set's pages and how many of them the page cache holds now ([`HostSet::resident`] summed over the
    /// files); `None` for an empty set. Refused by name where a mapped file of the set is one `mincore` does
    /// not tell this process the truth about ([`os::mincore_truthful`]): every page of it would read resident.
    pub fn resident_total(&self, src: R8Source<'_>) -> Result<Option<(u64, u64)>, PlacementError> {
        let split = src.split();
        let mapped = self
            .shards
            .iter()
            .filter(|(s, _)| split.shard(*s).is_some_and(Gguf::file_backed))
            .filter_map(|(s, _)| split.shard_path(*s))
            .chain(self.side.as_ref().map(|(s, _)| s.path()));
        for path in mapped {
            let truthful = os::mincore_truthful(path)
                .map_err(|e| PlacementError::Host(format!("{}: {e}", path.display())))?;
            if !truthful {
                return Err(PlacementError::Host(format!(
                    "{} is a file this process neither owns, holds CAP_FOWNER for nor may write, so \
                     Linux answers every page of it resident to mincore (mm/mincore.c, can_do_mincore)",
                    path.display()
                )));
            }
        }
        let files = self.resident(src)?;
        let pages: u64 = files.iter().map(|f| f.pages).sum();
        Ok((pages > 0).then(|| (files.iter().map(|f| f.resident).sum(), pages)))
    }

    /// Per file, the pages of the set `mincore` reports resident in the page
    /// cache, and all of them, over the same chunks as a populate, a thread
    /// each. `src`'s split must be the split the set was made from.
    pub fn resident(&self, src: R8Source<'_>) -> Result<Vec<FileResidency>, PlacementError> {
        let page = self.page;
        let (walked, counts) = walk(src, self, |span| {
            resident_pages(span, page)
                .map(|(n_in, _)| n_in)
                .map_err(|e| format!("mincore: {e}"))
        })
        .1?;
        let mut out: Vec<FileResidency> = Vec::new();
        for (c, n_in) in walked.chunks.iter().zip(counts) {
            let n = c.bytes / page;
            match out.last_mut() {
                Some(f) if f.file == c.file => {
                    f.resident += n_in;
                    f.pages += n;
                }
                _ => out.push(FileResidency {
                    file: c.file.clone(),
                    resident: n_in,
                    pages: n,
                }),
            }
        }
        Ok(out)
    }
}

impl HostSet {
    /// Whether every page of bytes `at` of `file`'s mapping is in the set,
    /// walked or known ([`HostSet::of_known`]).
    #[must_use]
    pub fn holds(&self, file: &HostFile, at: &Range<u64>) -> bool {
        if at.end <= at.start {
            return false;
        }
        let pages = at.start / self.page..at.end.div_ceil(self.page);
        let runs: &[Range<u64>] = match (file, &self.held) {
            (HostFile::Shard(s), None) => match self.shards.iter().find(|(x, _)| x == s) {
                Some((_, runs)) => runs,
                None => return false,
            },
            (HostFile::Shard(s), Some((shards, _))) => match shards.get(*s) {
                Some(runs) => runs,
                None => return false,
            },
            (HostFile::Sidecar(p), held) => match &self.side {
                Some((side, runs)) if side.path() == p.as_path() => {
                    held.as_ref().map_or(runs, |(_, known)| known)
                }
                _ => return false,
            },
        };
        let i = runs.partition_point(|r| r.end <= pages.start);
        runs.get(i)
            .is_some_and(|r| r.start <= pages.start && pages.end <= r.end)
    }

    /// Whether bytes `at` of `file`'s mapping in `src` are in the set and
    /// every page of them is in the page cache now (`mincore`): what the host
    /// reads there costs no fault. `src` must read the set's sidecar.
    pub fn serves(
        &self,
        src: R8Source<'_>,
        file: &HostFile,
        at: &Range<u64>,
    ) -> Result<bool, PlacementError> {
        if !self.holds(file, at) {
            return Ok(false);
        }
        let span = self.span(src, file, at)?;
        let (resident, pages) = resident_pages(span, self.page)
            .map_err(|e| PlacementError::Host(format!("mincore of {file} bytes {at:?}: {e}")))?;
        Ok(resident == pages)
    }

    /// Read bytes `at` of `file`'s mapping in `src` into the page cache and
    /// map them (`MADV_POPULATE_READ`), when the set holds them; `false`,
    /// touching nothing, when it does not.
    pub fn populate_run(
        &self,
        src: R8Source<'_>,
        file: &HostFile,
        at: &Range<u64>,
    ) -> Result<bool, PlacementError> {
        if !self.holds(file, at) {
            return Ok(false);
        }
        let span = self.span(src, file, at)?;
        populate_span(span, self.page, advise_populate)
            .map_err(|e| PlacementError::Host(format!("{file} bytes {at:?}: {e}")))?;
        Ok(true)
    }

    /// The whole pages inside bytes `at` of shard `shard` that the set does not walk
    /// ([`pages_outside`]): what a card upload may drop from the page cache
    /// ([`PageDrop::sparing`]). The runs the set only knows ([`HostSet::of_known`]) are no part of
    /// the walk, so they count as outside.
    #[must_use]
    pub fn outside(&self, shard: usize, at: &Range<u64>) -> Vec<Range<u64>> {
        let runs: &[Range<u64>] = self
            .shards
            .iter()
            .find(|(s, _)| *s == shard)
            .map_or(&[], |(_, runs)| runs);
        pages_outside(self.page, runs, at)
    }

    /// The whole pages over bytes `at` of `file`'s mapping in `src`.
    fn span<'a>(
        &self,
        src: R8Source<'a>,
        file: &HostFile,
        at: &Range<u64>,
    ) -> Result<&'a [u8], PlacementError> {
        let g = match file {
            HostFile::Shard(s) => shard_of(src.split(), *s)?,
            HostFile::Sidecar(_) => {
                let (side, _) = self.side.as_ref().ok_or_else(|| {
                    PlacementError::Host(format!("{file}: the set reads no sidecar"))
                })?;
                src.reads(side, "a host set's expert run")?;
                src.sidecar()
                    .map(|s| s.gguf())
                    .ok_or_else(|| PlacementError::Host(format!("{file}: the pair reads none")))?
            }
        };
        run_span(
            g,
            file,
            &(at.start / self.page..at.end.div_ceil(self.page)),
            self.page,
        )
    }
}

/// Where the host reads the experts of one routed stack ([`expert_runs`]),
/// the stack looked up once: a caller that asks for experts while a model runs
/// holds one, since a located stack's lookup copies and checks every expert's
/// place.
#[derive(Clone, Debug)]
pub struct ExpertRuns {
    /// The stack's name, which a refusal gives.
    stack: String,
    experts: u64,
    /// The bytes of one expert.
    per: u64,
    at: StackAt,
}

/// How [`ExpertRuns`] finds an expert's bytes.
#[derive(Clone, Debug)]
enum StackAt {
    /// One run an expert, at an equal stride from `base` of `file`.
    Even { file: HostFile, base: u64 },
    /// Where a checkpoint folder keeps each matrix.
    Located(StackRuns),
}

impl ExpertRuns {
    /// The experts of `t`, a routed stack of `experts`: in the sidecar when
    /// `src` reads one that holds `t` and `sidecar` asks for it, else in the
    /// stack's shard or, for a stack a checkpoint folder locates, the shards of
    /// its runs. Refused by name: a stack its experts do not cut evenly and one
    /// the split does not hold.
    pub fn of(
        src: R8Source<'_>,
        t: &ModelTensor,
        experts: u64,
        sidecar: bool,
    ) -> Result<ExpertRuns, PlacementError> {
        let (_, per) = super::per_expert(t, experts)?;
        let split = src.split();
        let (s, info) = split
            .find(&t.name)
            .ok_or_else(|| PlacementError::tensor(t, "is not in the split"))?;
        let held = src
            .sidecar()
            .filter(|_| sidecar)
            .and_then(|sc| sc.find(&t.name).map(|i| (sc, i)));
        let at = match held {
            Some((sc, i)) => StackAt::Even {
                file: HostFile::Sidecar(sc.path().to_path_buf()),
                base: sc.gguf().data_base() + i.offset,
            },
            None => match runs_of(split, t)? {
                // A stack the folder stores expert by expert: its matrix is where
                // the runs put it, not at an equal stride from the header's
                // offset; a planes matrix is two runs.
                Some(runs) => StackAt::Located(runs),
                None => StackAt::Even {
                    file: HostFile::Shard(s),
                    base: shard_of(split, s)?.data_base() + info.offset,
                },
            },
        };
        Ok(ExpertRuns {
            stack: t.name.clone(),
            experts,
            per,
            at,
        })
    }

    /// Expert `id`'s runs, each with its file: its one run and an empty second
    /// in the same file, or for a planes stack a checkpoint folder locates its
    /// codes run then its scales run, each where the folder keeps it, in its
    /// own shard. Refused by name past the stack's experts.
    pub fn runs(&self, id: u32) -> Result<[(HostFile, Range<u64>); 2], PlacementError> {
        let refuse = |detail: String| PlacementError::Tensor {
            name: self.stack.clone(),
            detail,
        };
        if u64::from(id) >= self.experts {
            return Err(refuse(format!(
                "expert {id} is not below the stack's {}",
                self.experts
            )));
        }
        match &self.at {
            StackAt::Even { file, base } => {
                let at = base + u64::from(id) * self.per;
                Ok([(file.clone(), at..at + self.per), (file.clone(), 0..0)])
            }
            StackAt::Located(runs) => Ok(runs
                .ranges(id as usize)
                .ok_or_else(|| refuse(format!("has no located run for expert {id}")))?
                .map(|(shard, at)| (HostFile::Shard(shard), at))),
        }
    }
}

/// Where the host reads expert `id` of `t`, a routed stack of `experts`
/// ([`ExpertRuns::of`], [`ExpertRuns::runs`]), for a caller that asks once.
pub fn expert_runs(
    src: R8Source<'_>,
    t: &ModelTensor,
    experts: u64,
    id: u32,
    sidecar: bool,
) -> Result<[(HostFile, Range<u64>); 2], PlacementError> {
    ExpertRuns::of(src, t, experts, sidecar)?.runs(id)
}

/// The page ranges of `bytes`, a span of whole experts (`per` bytes each,
/// counted from the stack's first) of a located stack, each with its shard:
/// expert `e`'s matrix is the runs `runs` puts it at, so a span of experts is
/// one range of pages a run, in expert order (a planes expert's codes then its
/// scales), not one range of the span's own length. A span that cuts an
/// expert, or names one past the runs, is the detail of a refusal.
fn located_pages(
    runs: &StackRuns,
    per: u64,
    bytes: &Range<u64>,
    page: u64,
) -> Result<Vec<(usize, Range<u64>)>, String> {
    let (first, end) = (bytes.start / per, bytes.end / per);
    if !bytes.start.is_multiple_of(per)
        || !bytes.end.is_multiple_of(per)
        || u64::try_from(runs.n_expert()).ok().is_none_or(|n| end > n)
    {
        return Err(format!(
            "the plan's bytes {bytes:?} are not whole experts of the {} located runs",
            runs.n_expert()
        ));
    }
    Ok((first as usize..end as usize)
        .flat_map(|e| runs.ranges(e).expect("an expert below the runs' count"))
        .filter(|(_, r)| !r.is_empty())
        .map(|(shard, r)| (shard, r.start / page..r.end.div_ceil(page)))
        .collect())
}

/// The runs `split` keeps for stack `t`, when its experts lie at offsets of
/// their own in its shards ([`stack_runs`]).
fn runs_of(split: &Split, t: &ModelTensor) -> Result<Option<StackRuns>, PlacementError> {
    stack_runs(split, &t.name).map_err(|e| PlacementError::tensor(t, e.to_string()))
}

/// Page ranges `[first, end)` of one mapping.
type Runs = Vec<Range<u64>>;

/// The whole pages of `page` bytes inside file bytes `at` that no range of `held` has, as file bytes
/// in order. `held` is page ranges `[first, end)` in order, none over another, each grown outward to
/// every page its bytes lie on; `at` is cut inward. So a page two tensors share stays while either
/// is held, and stays too where `at` has a part of it alone.
fn pages_outside(page: u64, held: &[Range<u64>], at: &Range<u64>) -> Vec<Range<u64>> {
    let (mut from, end) = (at.start.div_ceil(page), at.end / page);
    let mut out = Vec::new();
    for r in &held[held.partition_point(|r| r.end <= from)..] {
        if r.start >= end {
            break;
        }
        if from < r.start {
            out.push(from * page..r.start * page);
        }
        from = r.end;
    }
    if from < end {
        out.push(from * page..end * page);
    }
    out
}

/// One file of a set: its name, its mapping and its ranges.
type FileRuns<'a> = (HostFile, &'a Gguf, &'a [Range<u64>]);

/// The files of `set` in file order — each shard with ranges, then the
/// sidecar — with their mappings and ranges; a set built beside a sidecar is
/// walked only beside a pair that reads that open of it.
fn file_runs<'a>(src: R8Source<'a>, set: &'a HostSet) -> Result<Vec<FileRuns<'a>>, PlacementError> {
    let mut out = Vec::with_capacity(set.shards.len() + 1);
    for (s, runs) in &set.shards {
        out.push((
            HostFile::Shard(*s),
            shard_of(src.split(), *s)?,
            runs.as_slice(),
        ));
    }
    if let Some((side, runs)) = &set.side {
        src.reads(side, "a host set's walk")?;
        let file = HostFile::Sidecar(side.path().to_path_buf());
        out.push((file, side.gguf(), runs.as_slice()));
    }
    Ok(out)
}

/// One thread's part of a walk: a file, its mapping, and page ranges of it
/// in order.
struct Chunk<'a> {
    file: HostFile,
    g: &'a Gguf,
    runs: Runs,
}

/// `set`'s files cut into chunks, in file order and in page order within a
/// file: each file's pages into `⌈pages / per⌉` chunks ([`cut`]), `per`
/// being the set's pages over [`WALK_CHUNKS`]. The set alone fixes the cut.
fn chunks<'a>(src: R8Source<'a>, set: &'a HostSet) -> Result<Vec<Chunk<'a>>, PlacementError> {
    let per = set.pages().div_ceil(WALK_CHUNKS).max(1);
    let mut out = Vec::new();
    for (file, g, runs) in file_runs(src, set)? {
        let pages: u64 = runs.iter().map(|r| r.end - r.start).sum();
        for piece in cut(runs, pages.div_ceil(per)) {
            out.push(Chunk {
                file: file.clone(),
                g,
                runs: piece,
            });
        }
    }
    Ok(out)
}

/// `runs`, page ranges in order, cut into `n` pieces of equal pages — the
/// first `pages % n` a page more — in order: a run is cut at the page where
/// two pieces meet. `n` is taken between 1 and the pages; no pages, no
/// pieces.
fn cut(runs: &[Range<u64>], n: u64) -> Vec<Runs> {
    let pages: u64 = runs.iter().map(|r| r.end - r.start).sum();
    let n = n.clamp(1, pages.max(1));
    let mut sizes = (0..n).map(|c| pages / n + u64::from(c < pages % n));
    let mut want = sizes.next().unwrap_or(0);
    let mut out = Vec::new();
    let mut piece = Vec::new();
    for r in runs {
        let mut at = r.start;
        while at < r.end {
            let take = (r.end - at).min(want);
            piece.push(at..at + take);
            at += take;
            want -= take;
            if want == 0 {
                out.push(std::mem::take(&mut piece));
                want = sizes.next().unwrap_or(u64::MAX);
            }
        }
    }
    if !piece.is_empty() {
        out.push(piece);
    }
    out
}

/// The pages of a [`HostSet`], locked in the shards' mappings (and the
/// sidecar's) until this drops. Owned: it holds the spans' addresses, not a
/// borrow of the split, so the owner of the split can hold it too; it holds
/// the sidecar, whose mapping its drop unlocks.
///
/// The split's mappings must outlive the lock (drop the lock first). If they
/// go first, the unmapping has already released the pages and the drop's
/// `munlock` over the old addresses changes only residency — never memory
/// contents.
pub struct HostLock {
    /// `(address, length)` of every span locked.
    spans: Vec<(usize, usize)>,
    walk: Walk,
    /// Dropped after the spans are unlocked (fields drop after `drop`).
    _sidecar: Option<Arc<Sidecar>>,
}

impl HostLock {
    /// Lock every page of `set` in `src`'s mappings, one thread per chunk.
    /// A page not yet in the page cache is read first, so a set populated
    /// just before locks at page-table speed. A refusal — `RLIMIT_MEMLOCK`,
    /// most often — unlocks what was taken and names the limit.
    pub fn lock(src: R8Source<'_>, set: &HostSet) -> Result<HostLock, PlacementError> {
        let (spans, walked) = walk(src, set, |span| {
            // SAFETY: `span` is a live sub-slice of one of the set's mappings:
            // a shard's read-only file mapping, or the sidecar's, which is its
            // file's mapping or a resident anonymous copy. The lock faults its
            // pages in and pins them on either kind, and never writes them.
            match unsafe { os::lock_pages(span.as_ptr().cast(), span.len()) } {
                Ok(()) => Ok(0),
                Err(e) => Err(format!("{e} ({})", lock_limit())),
            }
        });
        let mut lock = HostLock {
            spans,
            walk: Walk {
                chunks: Vec::new(),
                wall: Duration::ZERO,
            },
            _sidecar: set.sidecar().cloned(),
        };
        // An error drops the partial lock, which unlocks what was taken.
        lock.walk = walked?.0;
        Ok(lock)
    }

    /// Bytes locked, whole pages, over every shard and the sidecar.
    #[must_use]
    pub fn bytes(&self) -> u64 {
        self.walk.bytes()
    }

    /// The part of [`HostLock::bytes`] in the sidecar's mapping.
    #[must_use]
    pub fn sidecar_bytes(&self) -> u64 {
        self.walk.sidecar_bytes()
    }

    /// Per chunk, in file order.
    #[must_use]
    pub fn chunks(&self) -> &[ChunkWalk] {
        self.walk.chunks()
    }

    /// Per file, in file order.
    #[must_use]
    pub fn files(&self) -> Vec<FileWalk> {
        self.walk.files()
    }

    /// The whole lock end to end, all chunks' threads.
    #[must_use]
    pub fn wall(&self) -> Duration {
        self.walk.wall()
    }
}

impl Drop for HostLock {
    fn drop(&mut self) {
        for &(addr, len) in &self.spans {
            // SAFETY: the unlock reads no memory through `addr`; it clears the
            // lock bit of the pages mapped there, which are this lock's spans:
            // a shard's while the split lives (the type's contract), the
            // sidecar's while `_sidecar` holds its mapping — that field drops
            // after this loop. A failure leaves them locked until the mapping
            // goes, and a drop has no one to report it to.
            let _ = unsafe { os::unlock_pages(addr as *const libc::c_void, len) };
        }
    }
}

/// The limit a refused lock ran into ([`os::lock_limit`]), and what raises it.
fn lock_limit() -> String {
    match os::lock_limit() {
        Ok(os::LockLimit::Rlimit { soft, hard }) => {
            let show =
                |v: Option<u64>| v.map_or_else(|| "unlimited".to_owned(), |b| format!("{b} B"));
            format!(
                "RLIMIT_MEMLOCK soft {} hard {}; raise `ulimit -l` or run with CAP_IPC_LOCK",
                show(soft),
                show(hard)
            )
        }
        Ok(os::LockLimit::WorkingSet { minimum, maximum }) => format!(
            "working set minimum {minimum} B, maximum {maximum} B; the lock raises the minimum by \
             each span, and the machine's free memory bounds the raise"
        ),
        Err(e) => format!("the lock limit is unreadable: {e}"),
    }
}

/// The host pages of the experts a plan keeps at load to yield to its K/V's growth
/// ([`HostGrow::yields`](super::HostGrow)), resolved once at load from the plan and the files
/// the host tier reads ([`YieldPages::of`]): per yield, each run of its layer's routed stacks
/// ([`expert_runs`]). [`YieldPages::release`] gives one yield's pages up at the growth step
/// that asks for it: unlocked first where the load locked them, then dropped from this
/// process's mapping and the page cache ([`drop_pages`]); a run of a resident sidecar copy is
/// unlocked only, its anonymous pages having no file to fall back to. Like [`HostLock`], it
/// holds the addresses of the split's and the sidecar's mappings, which must outlive it.
pub struct YieldPages {
    /// Per file a run names: its path, for the page cache's drop, and its descriptor, opened at
    /// the first release.
    files: Vec<(PathBuf, Option<File>)>,
    /// Per yield, its runs.
    runs: Vec<Vec<YieldRun>>,
    /// Sidecar kept alive while its mapping's addresses are held.
    _sidecar: Option<Arc<Sidecar>>,
}

/// A file's whole mapping, `(address, length)`.
type FileMap = Option<(usize, usize)>;

/// One run of a yield: the file (an index into [`YieldPages::files`]), its bytes there, and the
/// whole mapping of that file (`(address, length)`), absent for a resident copy.
struct YieldRun {
    file: usize,
    at: Range<u64>,
    map: Option<(usize, usize)>,
}

impl YieldPages {
    /// The runs of `yields`, each `(layer, id)` an expert of the routed stacks `plan` places on
    /// that layer, as `src` reads them. Refused by name: a layer with no routed stack, and a
    /// run [`expert_runs`] refuses.
    pub fn of(
        src: R8Source<'_>,
        plan: &Plan<'_>,
        yields: &[(usize, u32)],
    ) -> Result<YieldPages, PlacementError> {
        let split = src.split();
        let mut stacks: Vec<Vec<&ModelTensor>> = vec![Vec::new(); plan.model.layers];
        for row in &plan.rows {
            let Some(t) = plan.model.tensors.get(row.tensor) else {
                continue;
            };
            if let (super::Role::RoutedExperts, Some(l)) = (t.role, t.layer)
                && let Some(s) = stacks.get_mut(l)
            {
                s.push(t);
            }
        }
        let mut files: Vec<(HostFile, PathBuf, FileMap)> = Vec::new();
        let mut file_of = |f: &HostFile| -> Result<(usize, FileMap), PlacementError> {
            if let Some(i) = files.iter().position(|(h, _, _)| h == f) {
                return Ok((i, files[i].2));
            }
            let (path, map) = match f {
                HostFile::Shard(s) => {
                    let path = split.shard_path(*s).ok_or_else(|| {
                        PlacementError::Host(format!("shard {s} is not in the split"))
                    })?;
                    let FileMapping(map) = FileMapping::shard(split, *s)?;
                    (path.to_path_buf(), Some((map.as_ptr() as usize, map.len())))
                }
                HostFile::Sidecar(p) => {
                    let side = src.sidecar().ok_or(R8Error::PairReadsNone {
                        what: "a yield's sidecar run",
                    })?;
                    let map = side
                        .file_pages()
                        .map(|FileMapping(m)| (m.as_ptr() as usize, m.len()));
                    (p.clone(), map)
                }
            };
            files.push((f.clone(), path, map));
            Ok((files.len() - 1, map))
        };
        let mut runs = Vec::with_capacity(yields.len());
        for &(layer, id) in yields {
            let of_layer = stacks.get(layer).filter(|s| !s.is_empty()).ok_or_else(|| {
                PlacementError::Host(format!(
                    "a yield of layer {layer}, which holds no routed stack"
                ))
            })?;
            let mut held = Vec::new();
            for t in of_layer {
                for (f, at) in expert_runs(src, t, plan.model.experts_of(t), id, true)? {
                    if at.is_empty() {
                        continue;
                    }
                    let (file, map) = file_of(&f)?;
                    held.push(YieldRun { file, at, map });
                }
            }
            runs.push(held);
        }
        Ok(YieldPages {
            files: files.into_iter().map(|(_, p, _)| (p, None)).collect(),
            runs,
            _sidecar: src.sidecar().cloned(),
        })
    }

    /// The yields resolved.
    #[must_use]
    pub fn len(&self) -> usize {
        self.runs.len()
    }

    /// Whether no yield was resolved.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.runs.is_empty()
    }

    /// Yield `k`'s pages given up: the whole pages inside each run unlocked first when
    /// `unlock` (the load locked the host set), then dropped from the mapping and the page
    /// cache; the bytes dropped. Refused by name: a yield past the resolved ones, a file that
    /// does not open, and the syscalls' refusals.
    pub fn release(&mut self, k: usize, unlock: bool) -> Result<u64, PlacementError> {
        let runs = self
            .runs
            .get(k)
            .ok_or_else(|| PlacementError::Host(format!("yield {k} of {}", self.runs.len())))?;
        let page = page_bytes()?;
        let mut dropped = 0u64;
        for run in runs {
            let (path, file) = &mut self.files[run.file];
            let first = run.at.start.div_ceil(page) * page;
            let end = run.at.end / page * page;
            if let (true, Some((addr, len))) = (unlock && end > first, run.map) {
                let span = usize::try_from(first)
                    .ok()
                    .zip(usize::try_from(end).ok())
                    .filter(|&(_, b)| b <= len)
                    .ok_or_else(|| {
                        PlacementError::Host(format!(
                            "{} bytes {:?} run past its {len} bytes",
                            path.display(),
                            run.at
                        ))
                    })?;
                // SAFETY: the unlock reads no memory; `addr .. addr + len` is the file's mapping,
                // which outlives this owner (its contract, as `HostLock`'s), and the span lies
                // inside it (checked above).
                if let Err(e) = unsafe {
                    os::unlock_pages((addr + span.0) as *const libc::c_void, span.1 - span.0)
                } {
                    return Err(PlacementError::Host(format!(
                        "unlock of {} bytes {first}..{end}: {e}",
                        path.display()
                    )));
                }
            }
            let Some((addr, len)) = run.map else {
                continue;
            };
            if file.is_none() {
                *file = Some(File::open(&*path).map_err(|e| {
                    PlacementError::Host(format!("open {} to release pages: {e}", path.display()))
                })?);
            }
            let Some(f) = file.as_ref() else {
                continue;
            };
            // SAFETY: `addr .. addr + len` is the whole of the file's own read-only MAP_SHARED
            // mapping (a file-backed shard's, or a sidecar opened as its file's), which outlives
            // this owner.
            let map =
                unsafe { FileMapping::new(std::slice::from_raw_parts(addr as *const u8, len)) };
            dropped += drop_pages(&path.display(), f, Some(map), run.at.clone())?;
        }
        Ok(dropped)
    }
}

/// Releases file bytes of a split — and of the r8 sidecar its pair reads —
/// from this process's mappings and from the page cache: whole pages inside
/// each range only, so a page that also holds bytes outside it stays. For
/// bytes already on a card that no later reader takes from the file.
pub struct PageDrop<'s> {
    src: R8Source<'s>,
    /// The pages no release of a shard drops: a host set that holds experts of card segments.
    spare: Option<HostSet>,
    /// Each shard's descriptor, opened at its first release.
    files: Vec<Option<File>>,
    bytes: u64,
}

impl<'s> PageDrop<'s> {
    /// A release of `split`'s shards.
    #[must_use]
    pub fn new(split: &'s Split) -> PageDrop<'s> {
        PageDrop::of(R8Source::rows(split))
    }

    /// A release of `split`'s shards that leaves every page `set` walks where it is: a load whose
    /// host set holds experts of its card segments reads those pages for both, so a page dropped
    /// behind the upload would be read from the drive again by the set's walk.
    #[must_use]
    pub fn sparing(split: &'s Split, set: HostSet) -> PageDrop<'s> {
        PageDrop {
            spare: Some(set),
            ..PageDrop::new(split)
        }
    }

    /// A release of `src`'s shards and of the sidecar it reads
    /// ([`PageDrop::release_sidecar`]).
    #[must_use]
    pub fn of(src: R8Source<'s>) -> PageDrop<'s> {
        PageDrop {
            src,
            spare: None,
            files: (0..src.split().shard_count()).map(|_| None).collect(),
            bytes: 0,
        }
    }

    /// Release the whole pages inside bytes `at` of shard `shard`'s mapping
    /// (file offsets). `posix_fadvise(DONTNEED)` skips a folio that is still
    /// mapped, so this process's page-table entries go first
    /// (`MADV_DONTNEED`); a page another process maps stays cached, and so does
    /// a page of the set a [`PageDrop::sparing`] release leaves.
    pub fn release(&mut self, shard: usize, at: Range<u64>) -> Result<(), PlacementError> {
        let parts = match &self.spare {
            Some(set) => set.outside(shard, &at),
            None => vec![at],
        };
        let map = FileMapping::shard(self.src.split(), shard)?;
        let file = self.file(shard)?;
        let mut dropped = 0;
        for part in parts {
            dropped += drop_pages(&HostFile::Shard(shard), file, Some(map), part)?;
        }
        self.bytes += dropped;
        Ok(())
    }

    /// Release every whole page of the r8 sidecar the pair reads, as
    /// [`PageDrop::release`] does a shard's. Refused by name: a pair that
    /// reads none, and a resident sidecar, whose bytes are an anonymous copy,
    /// which `MADV_DONTNEED` would zero.
    pub fn release_sidecar(&mut self) -> Result<(), PlacementError> {
        let side = self.src.sidecar().ok_or(R8Error::PairReadsNone {
            what: "a sidecar page release",
        })?;
        let map = side.file_pages().ok_or_else(|| R8Error::ResidentCopy {
            path: side.path().to_path_buf(),
        })?;
        let name = HostFile::Sidecar(side.path().to_path_buf());
        let file = File::open(side.path())
            .map_err(|e| PlacementError::Host(format!("open {name} to release pages: {e}")))?;
        self.bytes += drop_pages(&name, &file, Some(map), 0..map.len())?;
        Ok(())
    }

    /// Bytes released so far, whole pages.
    #[must_use]
    pub fn bytes(&self) -> u64 {
        self.bytes
    }

    fn file(&mut self, shard: usize) -> Result<&File, PlacementError> {
        let path =
            self.src.split().shard_path(shard).ok_or_else(|| {
                PlacementError::Host(format!("shard {shard} is not in the split"))
            })?;
        let slot = self
            .files
            .get_mut(shard)
            .ok_or_else(|| PlacementError::Host(format!("shard {shard} is not in the split")))?;
        if slot.is_none() {
            let f = File::open(path).map_err(|e| {
                PlacementError::Host(format!("open {} to release pages: {e}", path.display()))
            })?;
            *slot = Some(f);
        }
        slot.as_ref()
            .ok_or_else(|| PlacementError::Host(format!("shard {shard}'s file did not open")))
    }
}

/// The least room [`card_pages`] leaves free past what it keeps. Derived, not measured: what a host
/// of 32 GB and up runs beside a server without the kernel looking for pages to take back.
const CARD_PAGE_MARGIN: u64 = 8 << 30;

/// The share of a load's host need [`card_pages`] leaves free where it is more than
/// [`CARD_PAGE_MARGIN`]: under pressure the kernel may take the host set's pages before the card's,
/// so the room for keeping these grows with what it would put at risk. Derived, not measured.
const CARD_PAGE_NEED_SHARE: u64 = 8;

/// The bytes the prompt cache may hold, as the plan's need stated them last ([`note_cache_budget`]).
static CACHE_BUDGET: AtomicU64 = AtomicU64::new(0);

/// States the prompt cache's budget (`--cache-ram`, or its default) of the load planned next, 0 for a
/// binary with none: said where the load's need is said, before the load, and read by the load's
/// [`card_pages`]. The cache fills while the server runs, so no reading of the host's room at the load
/// shows it.
pub fn note_cache_budget(bytes: u64) {
    CACHE_BUDGET.store(bytes, Ordering::Relaxed);
}

/// The budget [`note_cache_budget`] stated last; 0 before any.
#[must_use]
pub fn cache_budget() -> u64 {
    CACHE_BUDGET.load(Ordering::Relaxed)
}

/// The file bytes of every segment a plan puts on a card, whichever card: the stage's, an expert
/// tier's here or on a node, whose rows this process reads too (it hashes them or sends them). `rows`
/// is the plan's placement of `model`. A checkpoint folder's are its header's, in the types the load
/// makes: a tensor the folder stores wider and the load narrows (bf16 to 8 bits) counts at the narrow
/// size. Those reads reach the page cache only where the drive refuses direct ones.
///
/// # Errors
///
/// A row that names no tensor of `model`.
pub fn card_file_bytes(model: &ModelTensors, rows: &[Row]) -> Result<u64, PlacementError> {
    let mut sum = 0;
    for row in rows {
        let t = model.tensors.get(row.tensor).ok_or_else(|| {
            PlacementError::Host(format!("a placement row names tensor {}", row.tensor))
        })?;
        for seg in &row.segments {
            if !matches!(seg.device, Device::Card(_)) {
                continue;
            }
            sum += match &seg.experts {
                Some(ids) => t.file_bytes / model.experts_of(t) * ids.len(),
                None => t.file_bytes,
            };
        }
    }
    Ok(sum)
}

/// What a draft's load says of its file pages on its own `card_pages` line. It follows
/// `BLOOMERY_CARD_DONTNEED` alone (`drop`), as [`card_pages`] does not count its bytes: unset drops
/// them, whatever the load's cards do.
#[must_use]
pub fn draft_pages(drop: bool) -> &'static str {
    if drop {
        "dropped (a draft's pages stay under BLOOMERY_CARD_DONTNEED=0 alone)"
    } else {
        "kept (set)"
    }
}

/// The host's room as [`card_pages`] reads it, in bytes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CardPageRoom {
    /// What the host can give before the load reads a byte (`MemAvailable`, whose count holds the
    /// page cache).
    pub available: u64,
    /// What the load takes of it at its peak: the plan's host side and its reserves
    /// (`HostNeed::bytes`), on a unified machine the card's own bytes too.
    pub need: u64,
    /// What the prompt cache may take beside the load once the server runs ([`cache_budget`]).
    pub cache: u64,
    /// The file bytes of every card's segments the host set does not hold ([`card_file_bytes`]):
    /// what keeping them adds.
    pub card: u64,
}

impl CardPageRoom {
    /// What the host has past the load's need and the prompt cache's budget.
    fn left(&self) -> u64 {
        self.available
            .saturating_sub(self.need)
            .saturating_sub(self.cache)
    }
}

/// Whether a load keeps its card segments' file pages, and why ([`card_pages`]): one answer for every
/// card of the load, as its room counts them all.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CardPages {
    pub keep: bool,
    /// The room the answer was read from and the margin it left; `None` where the caller said.
    room: Option<(CardPageRoom, u64)>,
}

/// Whether a load keeps the file pages of the segments it puts on a card, so that the next start of
/// the same file finds them in memory, or drops each behind its upload, so that they push nothing of
/// the host's out. `asked` is a caller's own word (drop or not) and wins; without one the pages stay
/// where the room past the load's need and the prompt cache's budget covers them and a margin.
#[must_use]
pub fn card_pages(asked: Option<bool>, room: CardPageRoom) -> CardPages {
    if let Some(drop) = asked {
        return CardPages {
            keep: !drop,
            room: None,
        };
    }
    let margin = CARD_PAGE_MARGIN.max(room.need / CARD_PAGE_NEED_SHARE);
    CardPages {
        keep: room.left() >= room.card.saturating_add(margin),
        room: Some((room, margin)),
    }
}

impl fmt::Display for CardPages {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let word = if self.keep { "kept" } else { "dropped" };
        let Some((room, margin)) = self.room else {
            return write!(f, "{word} (set)");
        };
        write!(
            f,
            "{word} (the host has {} B past the load's need and a prompt cache of {} B, and {} B of \
             card segments with a margin of {margin} B ask {} B)",
            room.left(),
            room.cache,
            room.card,
            room.card.saturating_add(margin)
        )
    }
}

/// A file's own read-only `MAP_SHARED` mapping, file offset `o` at index `o`:
/// the one kind of mapping [`drop_pages`] drops page-table entries of, where
/// the next touch re-faults the same file bytes. Made by
/// [`FileMapping::shard`] (a split's shard) and `Sidecar::file_pages` (a
/// sidecar opened as its file's mapping); an anonymous copy never becomes
/// one, since `MADV_DONTNEED` would zero it under a live borrow.
#[derive(Clone, Copy)]
pub(crate) struct FileMapping<'a>(&'a [u8]);

impl<'a> FileMapping<'a> {
    /// # Safety
    ///
    /// `map` is the whole of a file's own read-only `MAP_SHARED` mapping,
    /// file offset `o` at index `o`, and no private or anonymous page lies
    /// in it.
    pub(crate) unsafe fn new(map: &'a [u8]) -> FileMapping<'a> {
        FileMapping(map)
    }

    /// Shard `s` of `split`'s mapping; a shard that is no file's mapping (a
    /// header alone, `Split::header_only`) is refused by name.
    pub(crate) fn shard(split: &'a Split, s: usize) -> Result<FileMapping<'a>, PlacementError> {
        let g = shard_of(split, s)?;
        if !g.file_backed() {
            return Err(PlacementError::Host(format!(
                "shard {s} is a header alone, no file's mapping: it holds no page of the file"
            )));
        }
        // SAFETY: a file-backed shard's mapping is the file's own read-only
        // mapping (`Gguf::file_backed`, `Split::open`'s `Gguf::open`).
        Ok(unsafe { FileMapping::new(g.mapping()) })
    }

    /// Its length in bytes.
    pub(crate) fn len(self) -> u64 {
        self.0.len() as u64
    }
}

/// Drop the whole pages inside bytes `at` (file offsets) of `name`'s file
/// `file`: from this process's page tables first when `map` is given, then
/// from the page cache, which skips a page still mapped; the bytes dropped.
/// `map` is the file's own mapping ([`FileMapping`]); `None` is a file this
/// process maps no page of there (a resident sidecar), and only the page
/// cache's copy goes. The one owner of page release: [`PageDrop`] and
/// `r8file::verify` call it, and [`release_file_pages`] for a file outside a
/// split.
pub(crate) fn drop_pages(
    name: &dyn fmt::Display,
    file: &File,
    map: Option<FileMapping<'_>>,
    at: Range<u64>,
) -> Result<u64, PlacementError> {
    let page = page_bytes()?;
    let first = at.start.div_ceil(page) * page;
    let end = at.end / page * page;
    if end <= first {
        return Ok(0);
    }
    if let Some(FileMapping(map)) = map {
        let span = usize::try_from(first)
            .ok()
            .zip(usize::try_from(end).ok())
            .and_then(|(a, b)| map.get(a..b))
            .ok_or_else(|| {
                PlacementError::Host(format!(
                    "{name} bytes {at:?} run past its {} bytes",
                    map.len()
                ))
            })?;
        // SAFETY: `span` is a live sub-slice of a read-only shared file
        // mapping (`FileMapping`'s one invariant). The drop takes this
        // process's page-table entries only; the next touch re-faults the same
        // file bytes, so no borrow of the mapping ever sees other contents.
        if let Err(e) = unsafe { os::drop_mapped_pages(span.as_ptr().cast(), span.len()) } {
            return Err(PlacementError::Host(format!(
                "drop of {name} bytes {first}..{end}: {e}"
            )));
        }
    }
    drop_cached_pages(file, first, end - first).map_err(|e| {
        PlacementError::Host(format!(
            "posix_fadvise(DONTNEED) of {name} bytes {first}..{end}: {e}"
        ))
    })?;
    Ok(end - first)
}

/// [`PageDrop::release`] for a file outside a split (a checkpoint folder's
/// shard): the whole pages inside bytes `at` of the file at `path`, whose
/// whole mapping is `map`, dropped from this process's page tables and then
/// from the page cache; the bytes dropped. For bytes a load has copied that
/// no later reader takes from the file.
///
/// # Safety
///
/// `map` is the whole of the file's own read-only `MAP_SHARED` mapping, file
/// offset `o` at index `o` ([`FileMapping::new`]'s contract).
pub unsafe fn release_file_pages(
    path: &std::path::Path,
    map: &[u8],
    at: Range<u64>,
) -> Result<u64, PlacementError> {
    let file = File::open(path)
        .map_err(|e| PlacementError::Host(format!("open {}: {e}", path.display())))?;
    // SAFETY: the caller's contract is `FileMapping::new`'s.
    let map = unsafe { FileMapping::new(map) };
    drop_pages(&path.display(), &file, Some(map), at)
}

/// The line a page drop prints once when the platform has no
/// `posix_fadvise(DONTNEED)`: the page cache keeps the pages the call would
/// have dropped.
const NO_FADVISE: &str = "host pages: this platform has no posix_fadvise(DONTNEED), so the page \
                          cache keeps the pages";

/// Whether the line has been printed already.
static SAID_FADVISE: AtomicBool = AtomicBool::new(false);

/// Drop the clean pages of `fd` over `at .. at + len` from the page cache,
/// where the platform has such a call. A platform without one keeps its
/// pages: the refusal is the platform saying so, the line says it once, and
/// the drop goes on. Any other error is the caller's to refuse.
pub(crate) fn drop_cached_pages(file: &File, at: u64, len: u64) -> Result<(), os::OsError> {
    match os::fadvise_dontneed(file, at, len) {
        Ok(()) => Ok(()),
        Err(os::OsError::Unsupported {
            call: "posix_fadvise",
        }) => {
            if !SAID_FADVISE.swap(true, Ordering::Relaxed) {
                eprintln!("{NO_FADVISE}");
            }
            Ok(())
        }
        Err(e) => Err(e),
    }
}

/// The line a populate prints once when the kernel has no
/// `MADV_POPULATE_READ`.
#[cfg(target_os = "linux")]
pub(crate) const NO_POPULATE_READ: &str = "host populate: madvise(MADV_POPULATE_READ) is not in this kernel \
                                (EINVAL; it came in Linux 5.14), so the load reads one byte a page \
                                instead";

/// The line a populate prints once when the platform has no
/// `MADV_POPULATE_READ`.
#[cfg(any(target_os = "macos", windows))]
pub(crate) const NO_POPULATE_READ: &str = "host populate: this platform has no madvise(MADV_POPULATE_READ), \
                                so the load reads one byte a page instead";

/// `madvise(MADV_POPULATE_READ)` over `span`, a live sub-slice of a set's
/// mappings: a shard's read-only file mapping, or the sidecar's, which is its
/// file's mapping or a resident anonymous copy.
pub(crate) fn advise_populate(span: &[u8]) -> Result<(), os::OsError> {
    // SAFETY: `span` is a live slice (the caller's contract above), so its
    // pages are inside one live mapping.
    unsafe { os::advise_populate(span.as_ptr().cast_mut().cast(), span.len()) }
}

/// Fault the pages of `span` in through `advise` (the madvise call,
/// [`advise_populate`]); a kernel that does not know the advice (EINVAL,
/// before Linux 5.14) or a platform without it ([`os::OsError::Unsupported`])
/// gets the same pages faulted by a read of one byte each `page` bytes
/// instead. Any other refusal is the walk's, by name. The error stays typed
/// through this seam: the fallback reads the variant and the errno.
pub(crate) fn populate_span(
    span: &[u8],
    page: u64,
    advise: impl Fn(&[u8]) -> Result<(), os::OsError>,
) -> Result<Populated, String> {
    // SAFETY: `span` is a live slice (the caller's contract above), so its
    // pages are inside one live mapping.
    unsafe {
        os::populate_span(span.as_ptr().cast_mut().cast(), span.len(), page, || {
            advise(span)
        })
    }
    .map_err(|e| format!("madvise(MADV_POPULATE_READ): {e}"))
}

/// What one chunk's thread hands back: every span its call succeeded on —
/// also when a later one failed, so that a lock's drop unlocks them — and
/// its record with the sum of `op`'s counts.
type ChunkResult = (
    Vec<(usize, usize)>,
    Result<(ChunkWalk, u64), PlacementError>,
);

/// A walk and each chunk's count, in chunk order.
type Walked = (Walk, Vec<u64>);

/// One walk thread: float off the spawner's cpu mask, then walk its chunk. A pinned caller (a
/// seat's dispatcher on one cpu, `PIN_MAIN`) would hand its one-cpu mask to every chunk thread and
/// run the whole walk on that cpu. The read-ahead helpers float the same way.
fn float_then_walk(
    c: &Chunk<'_>,
    page: u64,
    op: &(impl Fn(&[u8]) -> Result<u64, String> + Sync),
) -> ChunkResult {
    if let Err(e) = threads::helper::float_caller() {
        let e = PlacementError::Host(format!("{}: a walk thread could not float: {e}", c.file));
        return (Vec::new(), Err(e));
    }
    walk_chunk(c, page, op)
}

/// The threads a walk runs its chunks on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Readers {
    /// One a chunk.
    Chunks,
    /// One for them all, in file order ([`reads_in_order`]).
    InOrder,
}

/// [`walk_by`] with a thread a chunk.
fn walk(
    src: R8Source<'_>,
    set: &HostSet,
    op: impl Fn(&[u8]) -> Result<u64, String> + Sync,
) -> (Vec<(usize, usize)>, Result<Walked, PlacementError>) {
    walk_by(src, set, Readers::Chunks, op)
}

/// Run `op` over every page run of `set` in `src`'s mappings — the split's
/// and the sidecar's — on the threads `by` names over the set's chunks ([`chunks`]), a chunk's runs
/// in order. `op` returns a count each chunk sums (the resident pages of a residency
/// count; 0 for a populate or a lock). Returns the spans `op` succeeded on
/// and the walk, or the first refusal in chunk order.
fn walk_by(
    src: R8Source<'_>,
    set: &HostSet,
    by: Readers,
    op: impl Fn(&[u8]) -> Result<u64, String> + Sync,
) -> (Vec<(usize, usize)>, Result<Walked, PlacementError>) {
    let work = match chunks(src, set) {
        Ok(work) => work,
        Err(e) => return (Vec::new(), Err(e)),
    };
    let start = Instant::now();
    let op = &op;
    // The chunks of one thread, in order.
    let each = match by {
        Readers::Chunks => 1,
        Readers::InOrder => work.len().max(1),
    };
    let results: Vec<ChunkResult> = thread::scope(|scope| {
        let handles: Vec<_> = work
            .chunks(each)
            .map(|mine| {
                let walks = scope.spawn(move || -> Vec<ChunkResult> {
                    let mut walked = Vec::with_capacity(mine.len());
                    for c in mine {
                        let chunk = float_then_walk(c, set.page, op);
                        let refused = chunk.1.is_err();
                        walked.push(chunk);
                        // The walk's error already: the thread's later chunks would only be read.
                        if refused {
                            break;
                        }
                    }
                    walked
                });
                (mine, walks)
            })
            .collect();
        handles
            .into_iter()
            .flat_map(|(mine, h)| {
                h.join().unwrap_or_else(|_| {
                    let files: Vec<String> = mine.iter().map(|c| c.file.to_string()).collect();
                    let e = PlacementError::Host(format!(
                        "{}: a walk thread panicked",
                        files.join(", ")
                    ));
                    vec![(Vec::new(), Err(e))]
                })
            })
            .collect()
    });
    let wall = start.elapsed();
    let mut done = Vec::new();
    let mut walked = Vec::with_capacity(results.len());
    let mut counts = Vec::with_capacity(results.len());
    let mut refused = None;
    for (spans, chunk) in results {
        done.extend(spans);
        match chunk {
            Ok((c, n)) => {
                walked.push(c);
                counts.push(n);
            }
            Err(e) => refused = refused.or(Some(e)),
        }
    }
    match refused {
        Some(e) => (done, Err(e)),
        None => (
            done,
            Ok((
                Walk {
                    chunks: walked,
                    wall,
                },
                counts,
            )),
        ),
    }
}

/// `op` over chunk `c`'s runs, in order; a refusal names the file and the
/// run's bytes. A panic in `op` is caught here and is the chunk's refusal,
/// naming the file and the panic's message, with the spans `op` succeeded on
/// before it still handed back, so that a lock's drop unlocks them.
fn walk_chunk(
    c: &Chunk<'_>,
    page: u64,
    op: &(impl Fn(&[u8]) -> Result<u64, String> + Sync),
) -> ChunkResult {
    let mut done = Vec::with_capacity(c.runs.len());
    let walked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        walk_runs(c, page, op, &mut done)
    }));
    let result = walked.unwrap_or_else(|panic| {
        let why = panic
            .downcast_ref::<&str>()
            .map(|s| (*s).to_string())
            .or_else(|| panic.downcast_ref::<String>().cloned())
            .unwrap_or_else(|| "a payload that is not text".to_string());
        Err(PlacementError::Host(format!(
            "{}: a walk chunk panicked after {} spans: {why}",
            c.file,
            done.len()
        )))
    });
    (done, result)
}

/// [`walk_chunk`]'s loop: each span `op` succeeded on goes to `done` at once.
fn walk_runs(
    c: &Chunk<'_>,
    page: u64,
    op: &(impl Fn(&[u8]) -> Result<u64, String> + Sync),
    done: &mut Vec<(usize, usize)>,
) -> Result<(ChunkWalk, u64), PlacementError> {
    let start = Instant::now();
    let (mut bytes, mut count) = (0, 0);
    for r in &c.runs {
        let span = run_span(c.g, &c.file, r, page)?;
        match op(span) {
            Ok(n) => count += n,
            Err(e) => {
                let at = r.start * page;
                return Err(PlacementError::Host(format!(
                    "{} bytes {at}..{}: {e}",
                    c.file,
                    at + span.len() as u64
                )));
            }
        }
        done.push((span.as_ptr() as usize, span.len()));
        bytes += (r.end - r.start) * page;
    }
    let record = ChunkWalk {
        file: c.file.clone(),
        spans: c.runs.len(),
        bytes,
        wall: start.elapsed(),
    };
    Ok((record, count))
}

fn shard_of(split: &Split, s: usize) -> Result<&Gguf, PlacementError> {
    split
        .shard(s)
        .ok_or_else(|| PlacementError::Host(format!("shard {s} is not in the split")))
}

/// Pages `r` of `g`'s mapping as a slice, the last one clamped to the
/// mapping's end; `file` names the mapping in a refusal.
fn run_span<'g>(
    g: &'g Gguf,
    file: &HostFile,
    r: &Range<u64>,
    page: u64,
) -> Result<&'g [u8], PlacementError> {
    let map = g.mapping();
    let first = r.start * page;
    let end = (r.end * page).min(map.len() as u64);
    usize::try_from(first)
        .ok()
        .zip(usize::try_from(end).ok())
        .and_then(|(a, b)| map.get(a..b))
        .ok_or_else(|| {
            PlacementError::Host(format!(
                "{file} bytes {first}..{end} run past its {} bytes",
                map.len()
            ))
        })
}

/// Per shard, the page ranges `[first, end)` of the host segments `keep`
/// selects, sorted and merged where they overlap or touch; with a `sidecar`,
/// the ranges of the tensors it holds go to the second list, in its mapping.
fn host_pages(
    split: &Split,
    sidecar: Option<&Sidecar>,
    plan: &Plan<'_>,
    keep: impl Fn(&ModelTensor) -> bool,
    extra: &[(usize, ExpertList)],
    page: u64,
) -> Result<(Vec<Runs>, Runs), PlacementError> {
    let mut pages: Vec<Runs> = vec![Vec::new(); split.shard_count()];
    let mut side: Runs = Vec::new();
    let named = |tensor: usize, what: &str| {
        plan.model
            .tensors
            .get(tensor)
            .ok_or_else(|| PlacementError::Host(format!("{what} {tensor} names no tensor")))
    };
    let mut pool: Vec<(&ModelTensor, Segment)> = Vec::with_capacity(extra.len());
    for (tensor, list) in extra {
        let t = named(*tensor, "an extra host run's tensor")?;
        pool.push((
            t,
            Segment {
                device: Device::Host,
                format: Format::HostFile,
                experts: Some(list.clone()),
                resident_bytes: 0,
            },
        ));
    }
    let mut segments: Vec<(&ModelTensor, &Segment)> = Vec::new();
    for row in &plan.rows {
        let t = named(row.tensor, "plan row")?;
        if !keep(t) {
            continue;
        }
        segments.extend(
            row.segments
                .iter()
                .filter(|seg| seg.device == Device::Host && seg.format == Format::HostFile)
                .map(|seg| (t, seg)),
        );
    }
    segments.extend(pool.iter().map(|(t, seg)| (*t, seg)));
    for &(t, seg) in &segments {
        let located = split
            .find(&t.name)
            .and_then(|(s, info)| Some((s, info, split.shard(s)?)));
        let Some((s, info, g)) = located else {
            return Err(PlacementError::tensor(
                t,
                "is not in the split the host set maps",
            ));
        };
        let held = sidecar.and_then(|sc| sc.find(&t.name).map(|i| (sc.gguf(), i)));
        let runs = runs_of(split, t)?;
        for span in seg.spans(t, plan.model.experts)? {
            if s != t.shard || span.bytes.end > info.nbytes {
                return Err(PlacementError::tensor(
                    t,
                    format!(
                        "the plan's shard {} and bytes {:?} are not the split's shard {s} and {} bytes",
                        t.shard, span.bytes, info.nbytes
                    ),
                ));
            }
            if let Some(runs) = &runs {
                // The stack's experts lie where the folder stores them: each
                // expert of the span is its own run, not a share of one.
                if held.is_some() {
                    return Err(PlacementError::tensor(
                        t,
                        "is a located stack, which the r8 sidecar cannot hold",
                    ));
                }
                let (_, per) = super::per_expert(t, plan.model.experts_of(t))?;
                let runs = located_pages(runs, per, &span.bytes, page)
                    .map_err(|detail| PlacementError::tensor(t, detail))?;
                for (shard, run) in runs {
                    pages
                        .get_mut(shard)
                        .ok_or_else(|| {
                            PlacementError::tensor(t, format!("has a run in shard {shard}"))
                        })?
                        .push(run);
                }
                continue;
            }
            let (base, into) = match held {
                Some((sg, side_info)) => {
                    if span.bytes.end > side_info.nbytes {
                        return Err(PlacementError::tensor(
                            t,
                            format!(
                                "the plan's bytes {:?} run past the sidecar's {} bytes of it",
                                span.bytes, side_info.nbytes
                            ),
                        ));
                    }
                    (sg.data_base() + side_info.offset, &mut side)
                }
                None => (g.data_base() + info.offset, &mut pages[s]),
            };
            let (a, b) = (base + span.bytes.start, base + span.bytes.end);
            into.push(a / page..b.div_ceil(page));
        }
    }
    for spans in pages.iter_mut().chain(std::iter::once(&mut side)) {
        spans.sort_by_key(|r| r.start);
        let mut merged: Vec<Range<u64>> = Vec::with_capacity(spans.len());
        for r in spans.drain(..) {
            match merged.last_mut() {
                Some(last) if r.start <= last.end => last.end = last.end.max(r.end),
                _ => merged.push(r),
            }
        }
        *spans = merged;
    }
    Ok((pages, side))
}

/// `mincore` over `span`: its resident pages and all of them.
fn resident_pages(span: &[u8], page: u64) -> io::Result<(u64, u64)> {
    let n = (span.len() as u64).div_ceil(page);
    let mut vec = vec![0u8; usize::try_from(n).map_err(io::Error::other)?];
    // `span` starts on a page boundary inside one live mapping (a set run
    // starts at a page multiple of the mapping's page-aligned start), and
    // `vec` has one byte for each of its pages.
    // SAFETY: the caller's contract above.
    unsafe { os::mincore(span.as_ptr().cast_mut().cast(), span.len(), &mut vec) }
        .map_err(io::Error::from)?;
    Ok((vec.iter().filter(|&&b| b & 1 != 0).count() as u64, n))
}

#[cfg(test)]
mod tests {
    use super::{
        CARD_PAGE_MARGIN, CardPageRoom, HostSet, PageDrop, Populated, ReadOrder, Readers,
        card_file_bytes, card_pages, cut, located_pages, pages_outside, populate_span, walk,
        walk_by,
    };
    use crate::ops::{RowLayout, StackRuns};
    use crate::placement::load_progress::Tally;
    use crate::placement::{
        CardFormat, Device, ExpertList, Format, ModelTensor, ModelTensors, PlacementError, Role,
        Row, Segment,
    };
    use crate::r8file::{self, HostR8, R8Error, R8Source, Sidecar};
    use std::fs::File;
    use std::io::BufWriter;
    use std::ops::Range;
    use std::sync::Arc;

    use gguf::write::{Layout, TensorDecl, Writer};
    use gguf::{Split, Weights};

    /// A kernel without `MADV_POPULATE_READ` (EINVAL) or a platform without
    /// it (`Unsupported`) gets the span's pages read one byte each instead; an
    /// advice the kernel takes reads nothing more, and any other refusal is
    /// named. The madvise call is the seam: the error comes from the test, not
    /// from the running kernel.
    #[test]
    fn a_kernel_without_populate_read_reads_a_byte_a_page() {
        let page = 4096u64;
        let span: Vec<u8> = (0..3 * 4096 + 7).map(|i| (i % 251) as u8).collect();
        // The refusal that names the advice as unknown: EINVAL, or the
        // platform's invalid-parameter error.
        #[cfg(unix)]
        let invalid = || std::io::Error::from_raw_os_error(libc::EINVAL);
        #[cfg(windows)]
        let invalid = || std::io::Error::from(std::io::ErrorKind::InvalidInput);
        let einval = |_: &[u8]| Err(os::OsError::Io(invalid()));
        assert_eq!(populate_span(&span, page, einval), Ok(Populated::Touched));
        let absent = |_: &[u8]| {
            Err(os::OsError::Unsupported {
                call: "madvise(MADV_POPULATE_READ)",
            })
        };
        assert_eq!(populate_span(&span, page, absent), Ok(Populated::Touched));
        assert_eq!(
            populate_span(&span, page, |_: &[u8]| Ok(())),
            Ok(Populated::Advised)
        );
        let enomem = |_: &[u8]| {
            Err(os::OsError::Io(std::io::Error::from_raw_os_error(
                libc::ENOMEM,
            )))
        };
        let e = populate_span(&span, page, enomem).unwrap_err();
        assert!(e.starts_with("madvise(MADV_POPULATE_READ): "), "{e}");
        assert_eq!(
            populate_span(&[], page, einval),
            Ok(Populated::Touched),
            "an empty span reads nothing"
        );
    }

    /// A host set built beside one open of a sidecar walks only beside a pair
    /// that reads that open: a pair that reads none, or another open of the
    /// same file checked against the same split, is refused by name
    /// (`R8Error::OtherSidecar`) before a page is walked. One Q3_K stack of
    /// two experts of 8 rows of 256, its sidecar converted beside it.
    /// A known run is held and never walked: `holds` answers for a range
    /// whose pages lie in the known runs, across the page a walked run
    /// shares with them too, while the set's pages and runs, which every
    /// populate and lock walks, are the walked ones alone.
    #[test]
    fn a_known_run_is_held_and_not_walked() {
        let page = super::page_bytes().unwrap();
        let set = HostSet {
            page,
            shards: vec![(0, std::iter::once(0..2).collect())],
            side: None,
            held: Some((vec![std::iter::once(0..5).collect()], Vec::new())),
        };
        let shard = super::HostFile::Shard(0);
        assert!(set.holds(&shard, &(page..2 * page)));
        assert!(set.holds(&shard, &(page..4 * page)));
        assert!(set.holds(&shard, &(3 * page..5 * page)));
        assert!(!set.holds(&shard, &(4 * page..6 * page)));
        assert!(!set.holds(&super::HostFile::Shard(1), &(0..page)));
        assert_eq!(set.pages(), 2);
        assert_eq!(set.runs().len(), 1);
        assert_eq!(set.runs()[0].1.len(), 1);
        assert_eq!(set.runs()[0].1.first(), Some(&(0..2)));
    }

    #[test]
    fn a_set_walks_only_beside_its_own_sidecar() {
        let page = super::page_bytes().unwrap();
        let dir = std::env::temp_dir().join(format!("host-lock-pair-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("m.gguf");
        let nbytes = 2 * 8 * 110;
        let decl = TensorDecl {
            name: "s".to_string(),
            dims: vec![256, 8, 2],
            type_id: 11,
            nbytes,
        };
        let layout = Layout::new(&[], vec![decl]).unwrap();
        let mut w = Writer::new(BufWriter::new(File::create(&path).unwrap()), layout).unwrap();
        let bytes: Vec<u8> = (0..nbytes).map(|i| (i * 7 % 251) as u8).collect();
        w.tensor("s", &bytes).unwrap();
        w.finish().unwrap();
        let split = Split::open(&path).unwrap();
        let side_path = dir.join("m-r8.gguf");
        r8file::convert(&split, &["s".to_string()], &side_path, &mut |_| {}).unwrap();
        let open = || {
            let lazy = Weights::Mapped { populate: false };
            HostR8::On(Arc::new(Sidecar::open(&side_path, &split, lazy).unwrap()))
        };
        let (held, other) = (open(), open());
        let side = held.sidecar().unwrap();
        let set = HostSet {
            page,
            shards: Vec::new(),
            side: Some((Arc::clone(side), std::iter::once(0..1).collect())),
            held: None,
        };
        for (what, src) in [
            ("a pair that reads none", R8Source::rows(&split)),
            (
                "a pair that reads another open",
                R8Source::of(&split, &other).unwrap(),
            ),
        ] {
            match set.resident(src) {
                Err(PlacementError::R8(e @ R8Error::OtherSidecar { .. })) => {
                    println!("walk beside {what}: {e}");
                }
                other => panic!("walk beside {what} must be refused by name, got {other:?}"),
            }
        }
        let files = set.resident(R8Source::of(&split, &held).unwrap()).unwrap();
        assert_eq!(files.len(), 1, "the set's one file");
        assert_eq!(files[0].pages, 1, "the set's one page");
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// A populate counts the set's whole pages into the load's progress, expected before the walk and placed as
    /// the pieces go in, so the count ends at its total; after it every page of the set reads resident. Mutant: a
    /// piece placed at its length, not its whole pages, which stops short where a file ends inside a page.
    #[test]
    fn a_populate_counts_the_set_into_the_loads_progress() {
        let page = super::page_bytes().unwrap();
        let dir = std::env::temp_dir().join(format!("host-lock-told-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("told.gguf");
        let n = usize::try_from(3 * page + 7).unwrap();
        let decl = TensorDecl {
            name: "w".to_string(),
            dims: vec![n as u64],
            type_id: 24,
            nbytes: n as u64,
        };
        let layout = Layout::new(&[], vec![decl]).unwrap();
        let mut w = Writer::new(BufWriter::new(File::create(&path).unwrap()), layout).unwrap();
        w.tensor("w", &vec![1u8; n]).unwrap();
        w.finish().unwrap();
        let split = Split::open(&path).unwrap();
        let len = split.shard(0).unwrap().mapping().len() as u64;
        assert_ne!(len % page, 0, "the file ends inside a page");
        let pages = len.div_ceil(page);
        let set = HostSet {
            page,
            shards: vec![(0, std::iter::once(0..pages).collect())],
            side: None,
            held: None,
        };
        let tally = Tally::new();
        set.populate_told(R8Source::rows(&split), Readers::Chunks, &tally)
            .unwrap();
        let count = tally.count();
        assert_eq!((count.done, count.total), (pages * page, pages * page));
        assert_eq!(
            set.resident_total(R8Source::rows(&split)).unwrap(),
            Some((pages, pages))
        );
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// A walk started on a thread pinned to one cpu runs its chunks on threads that float: each
    /// chunk's `op` sees a mask wider than the spawner's one cpu (Linux, a machine of two cpus or
    /// more). Mutant: `walk` spawning `walk_chunk` directly, the chunk threads inheriting the pin.
    #[cfg(target_os = "linux")]
    #[test]
    fn a_walk_from_a_pinned_thread_floats_its_chunks() {
        if std::thread::available_parallelism().map_or(1, usize::from) < 2 {
            return;
        }
        let page = super::page_bytes().unwrap();
        let dir = std::env::temp_dir().join(format!("host-lock-float-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("one.gguf");
        let n = usize::try_from(66 * page / 4).unwrap();
        let decl = TensorDecl {
            name: "w".to_string(),
            dims: vec![n as u64],
            type_id: 0,
            nbytes: 4 * n as u64,
        };
        let layout = Layout::new(&[], vec![decl]).unwrap();
        let mut w = Writer::new(BufWriter::new(File::create(&path).unwrap()), layout).unwrap();
        w.tensor("w", &vec![0u8; 4 * n]).unwrap();
        w.finish().unwrap();
        let split = Split::open(&path).unwrap();
        let runs: Vec<Range<u64>> = (0..32).map(|i| 2 * i..2 * i + 1).collect();
        let set = HostSet {
            page,
            shards: vec![(0, runs)],
            side: None,
            held: None,
        };
        let narrow = std::thread::scope(|scope| {
            scope
                .spawn(|| {
                    os::set_mask(&[0]).unwrap();
                    assert_eq!(
                        threads::helper::mask().unwrap(),
                        vec![0],
                        "the spawner is pinned"
                    );
                    let (_, walked) = walk(R8Source::rows(&split), &set, |_| {
                        Ok(u64::from(threads::helper::mask().unwrap().len() < 2))
                    });
                    walked.unwrap().1.iter().sum::<u64>()
                })
                .join()
                .unwrap()
        });
        std::fs::remove_dir_all(&dir).unwrap();
        assert_eq!(
            narrow, 0,
            "runs walked on a one-cpu mask, inherited from the pinned spawner"
        );
        println!("walk: every chunk of a pinned spawner's walk floats");
    }

    /// A walk whose `op` panics in a chunk hands back the span that chunk
    /// took before the panic — so a lock's drop unlocks it — and refuses by
    /// name, saying the chunk panicked. One file, 32 single-page runs two
    /// pages apart: 16 chunks of two runs; `op` panics on chunk 0's second.
    #[test]
    fn a_panicking_walk_chunk_hands_back_its_spans() {
        let page = super::page_bytes().unwrap();
        let dir = std::env::temp_dir().join(format!("host-lock-panic-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("one.gguf");
        let n = usize::try_from(66 * page / 4).unwrap();
        let decl = TensorDecl {
            name: "w".to_string(),
            dims: vec![n as u64],
            type_id: 0,
            nbytes: 4 * n as u64,
        };
        let layout = Layout::new(&[], vec![decl]).unwrap();
        let mut w = Writer::new(BufWriter::new(File::create(&path).unwrap()), layout).unwrap();
        w.tensor("w", &vec![0u8; 4 * n]).unwrap();
        w.finish().unwrap();
        let split = Split::open(&path).unwrap();
        let runs: Vec<Range<u64>> = (0..32).map(|i| 2 * i..2 * i + 1).collect();
        let set = HostSet {
            page,
            shards: vec![(0, runs)],
            side: None,
            held: None,
        };
        let map = split.shard(0).unwrap().mapping().as_ptr() as usize;
        let page_len = usize::try_from(page).unwrap();
        let second = map + 2 * page_len;
        let (spans, walked) = walk(R8Source::rows(&split), &set, |span| {
            assert!(
                span.as_ptr() as usize != second,
                "the op refuses page 2 by panicking"
            );
            Ok(0)
        });
        let e = walked.map(|_| ()).unwrap_err().to_string();
        assert!(e.contains("panicked"), "the refusal names the panic: {e}");
        assert!(
            spans.contains(&(map, page_len)),
            "the panicking chunk's first span comes back for the unlock: {spans:?}"
        );
        assert_eq!(
            spans.len(),
            31,
            "every span but the panicked one comes back"
        );
        std::fs::remove_dir_all(&dir).unwrap();
        println!("walk: a chunk's panic is its named refusal, its taken span handed back ({e})");
    }

    /// A one-tensor file of `pages` pages of data at least, in a directory of its own named `tag`.
    fn paged_file(tag: &str, pages: u64) -> (std::path::PathBuf, Split) {
        let page = super::page_bytes().unwrap();
        let dir = std::env::temp_dir().join(format!("host-lock-{tag}-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("one.gguf");
        let n = usize::try_from(pages * page / 4).unwrap();
        let decl = TensorDecl {
            name: "w".to_string(),
            dims: vec![n as u64],
            type_id: 0,
            nbytes: 4 * n as u64,
        };
        let layout = Layout::new(&[], vec![decl]).unwrap();
        let mut w = Writer::new(BufWriter::new(File::create(&path).unwrap()), layout).unwrap();
        w.tensor("w", &vec![0u8; 4 * n]).unwrap();
        w.finish().unwrap();
        let split = Split::open(&path).unwrap();
        (dir, split)
    }

    /// A load keeps its card pages where the host has the room, by a table of machines: V4.1 on a host
    /// of 256 GB (its need takes nearly all of it) drops them, a 27B on a host of 64 GB and Hy4.1 on
    /// one of 256 GB keep them, and Hy4.1 on a unified machine of 128 GB, whose need holds the card's
    /// own bytes, drops them. The room asked is met to the byte: one byte short drops. A caller's word
    /// wins over the room both ways, and each answer says why. Every row has the default prompt cache
    /// (8 GiB). Mutants: the margin left out of the comparison; `asked` read after the room.
    #[test]
    fn card_pages_stay_where_the_host_has_the_room() {
        const GB: u64 = 1_000_000_000;
        let room = |available: u64, need: u64, card: u64| CardPageRoom {
            available: available * GB,
            need: need * GB,
            cache: 8 << 30,
            card: card * GB,
        };
        let table = [
            ("V4.1, 256 GB", room(249, 215, 9), false),
            ("V4.1 with a full pool, 256 GB", room(249, 221, 31), false),
            ("27B, 64 GB", room(58, 3, 17), true),
            ("27B, 32 GB", room(28, 3, 17), false),
            ("Hy4.1, 256 GB", room(249, 89, 5), true),
            ("Hy4.1, unified 128 GB", room(118, 95, 93), false),
        ];
        for (name, room, keep) in table {
            let got = card_pages(None, room);
            assert_eq!(got.keep, keep, "{name}: {got}");
            assert_eq!(card_pages(Some(true), room).to_string(), "dropped (set)");
            assert_eq!(card_pages(Some(false), room).to_string(), "kept (set)");
        }
        let need = 8 * CARD_PAGE_MARGIN;
        let edge = CardPageRoom {
            available: need + GB + CARD_PAGE_MARGIN,
            need,
            cache: 0,
            card: GB,
        };
        assert!(card_pages(None, edge).keep, "the room is met to the byte");
        let short = CardPageRoom {
            available: edge.available - 1,
            ..edge
        };
        let said = card_pages(None, short);
        assert!(!said.keep, "one byte short");
        assert_eq!(
            said.to_string(),
            format!(
                "dropped (the host has {} B past the load's need and a prompt cache of 0 B, and {GB} B \
                 of card segments with a margin of {CARD_PAGE_MARGIN} B ask {} B)",
                GB + CARD_PAGE_MARGIN - 1,
                GB + CARD_PAGE_MARGIN
            )
        );
    }

    /// The prompt cache's budget is need: a load whose room is met to the byte with no cache keeps its
    /// card pages, and drops them with a cache of one byte, as a model of 17 GB on a host of 40 GB does
    /// with the default of 8 GiB. Mutant: the cache left out of [`CardPageRoom::left`].
    #[test]
    fn a_prompt_cache_takes_the_room_of_card_pages() {
        const GB: u64 = 1_000_000_000;
        let bare = CardPageRoom {
            available: 3 * GB + 17 * GB + CARD_PAGE_MARGIN,
            need: 3 * GB,
            cache: 0,
            card: 17 * GB,
        };
        assert!(card_pages(None, bare).keep, "met to the byte with no cache");
        let cached = card_pages(None, CardPageRoom { cache: 1, ..bare });
        assert!(!cached.keep, "{cached}");
        let host = |cache| CardPageRoom {
            available: 35 * GB,
            cache,
            ..bare
        };
        assert!(card_pages(None, host(0)).keep);
        let said = card_pages(None, host(8 << 30));
        assert!(!said.keep, "{said}");
        assert!(said.to_string().contains("a prompt cache of 8589934592 B"));
    }

    /// Every card's file bytes are in the room's `card`: a dense tensor on the stage card, a routed
    /// stack of 4 experts cut over the stage card (1), a second card (2) and the host (1), and a stack
    /// on no card. Mutant: the segments of `Device::Card(0)` alone.
    #[test]
    fn a_second_cards_bytes_are_in_the_room_of_card_pages() {
        let tensor = |name: &str, role, dims: &[u64], file_bytes| ModelTensor {
            name: name.to_string(),
            shard: 0,
            layer: Some(0),
            role,
            ty: gguf::GgmlType::F32,
            dims: dims.to_vec(),
            file_bytes,
            gathered_rows: None,
        };
        let model = ModelTensors {
            tensors: vec![
                tensor("dense", Role::Attention, &[25, 10], 1_000),
                tensor("experts", Role::RoutedExperts, &[25, 25, 4], 10_000),
                tensor("host", Role::RoutedExperts, &[25, 25, 4], 10_000),
            ],
            layers: 1,
            experts: 4,
            experts_used: 1,
            bf16_words: |_| false,
            dense_slab: None,
        };
        let segment = |device, format, ids: Option<Vec<u32>>| Segment {
            device,
            format,
            experts: ids.map(|ids| ExpertList::new(ids, 4).unwrap()),
            // Not the file's: a card may hold a tensor in other words than its file.
            resident_bytes: 7,
        };
        let card = Format::Card(CardFormat::F32);
        let row = |tensor, segments| Row {
            tensor,
            segments,
            read_bytes: 0,
            stage: 0,
        };
        let rows = vec![
            row(0, vec![segment(Device::Card(0), card, None)]),
            row(
                1,
                vec![
                    segment(Device::Card(0), card, Some(vec![2])),
                    segment(Device::Card(1), card, Some(vec![0, 3])),
                    segment(Device::Host, Format::HostFile, Some(vec![1])),
                ],
            ),
            row(
                2,
                vec![segment(
                    Device::Host,
                    Format::HostFile,
                    Some(vec![0, 1, 2, 3]),
                )],
            ),
        ];
        assert_eq!(
            card_file_bytes(&model, &rows).unwrap(),
            1_000 + 2_500 + 5_000
        );
        let past = card_file_bytes(&model, &[row(3, Vec::new())]).unwrap_err();
        assert!(past.to_string().contains("names tensor 3"), "{past}");
    }

    /// A load reads in file order where one of its shards is on a disk that seeks, and says so; a disk
    /// that only says it seeks, a virtual one, is named and read by several readers. Mutant:
    /// [`ReadOrder::by`] taking the first disk it is given.
    #[test]
    fn a_read_order_names_the_disk_that_decides_it() {
        let disk = |name: &str, by: Option<&str>| os::SeekingDisk {
            name: name.to_string(),
            virtual_by: by.map(str::to_string),
        };
        let order = |disks: Vec<os::SeekingDisk>| ReadOrder::by(disks.into_iter());
        let none = order(Vec::new());
        assert!(!none.in_order());
        assert_eq!(none.to_string(), "by several readers");
        let virt = disk("sda", Some("Msft Virtual Disk"));
        let guest = order(vec![virt.clone()]);
        assert!(!guest.in_order());
        assert_eq!(
            guest.to_string(),
            "by several readers (sda says it seeks and is a virtual disk: Msft Virtual Disk)"
        );
        let both = order(vec![virt, disk("sdb", None)]);
        assert!(both.in_order(), "the disk that seeks decides");
        assert_eq!(
            both.to_string(),
            "by one reader in file order (sdb is one disk that seeks)"
        );
    }

    /// The pages a card segment gives up beside a host set that holds a part of the file, against a
    /// page-by-page reading of the rule: a page goes when the segment has all of it and no hosted
    /// tensor has a byte on it. Three tensors lie back to back from every offset of a page of 4 bytes,
    /// at every length from a part of a page to past two, so two and three of them share pages in every
    /// way; each is a card segment, hosted or not. Hosting one takes pages from the others only where
    /// they share one, and a segment with no hosted neighbour gives up all its whole pages. Mutants:
    /// `at.start / page` for the first page, which drops a page the tensor before it ends on; `from =
    /// r.end` left out, which drops the hosted pages themselves.
    #[test]
    fn a_page_goes_only_where_no_hosted_tensor_has_a_byte_on_it() {
        const PAGE: u64 = 4;
        let named = |held: &[Range<u64>], at: Range<u64>| -> Vec<(u64, u64)> {
            let out = pages_outside(PAGE, held, &at);
            out.into_iter().map(|r| (r.start, r.end)).collect()
        };
        // Two tensors on page 2, bytes 0..10 and 10..20: the second is hosted, then the first.
        assert_eq!(named(std::slice::from_ref(&(2..5)), 0..10), [(0, 8)]);
        assert_eq!(named(std::slice::from_ref(&(0..3)), 10..20), [(12, 20)]);
        // Neither is hosted: page 2 is in neither whole, and stays.
        assert_eq!(named(&[], 0..10), [(0, 8)]);
        assert_eq!(named(&[], 10..20), [(12, 20)]);
        // A hosted expert inside a card's stack splits it; the whole stack hosted leaves nothing.
        assert_eq!(
            named(std::slice::from_ref(&(2..4)), 0..24),
            [(0, 8), (16, 24)]
        );
        assert!(named(std::slice::from_ref(&(0..6)), 0..24).is_empty());
        for lens in 0..10u64.pow(3) {
            let lens = [lens / 100, lens / 10 % 10, lens % 10].map(|n| n + 1);
            for (first, hosted) in (0..PAGE).flat_map(|f| (0..8u32).map(move |h| (f, h))) {
                let mut at = first;
                let tensors = lens.map(|n| {
                    let t = at..at + n;
                    at += n;
                    t
                });
                let on = |p: u64| {
                    tensors.iter().enumerate().any(|(i, t)| {
                        (hosted >> i) & 1 == 1 && t.start < (p + 1) * PAGE && p * PAGE < t.end
                    })
                };
                // The set's runs, as it makes them: outward, merged.
                let mut held: Vec<Range<u64>> = Vec::new();
                for p in (0..at.div_ceil(PAGE)).filter(|&p| on(p)) {
                    match held.last_mut() {
                        Some(r) if r.end == p => r.end = p + 1,
                        _ => held.push(p..p + 1),
                    }
                }
                for t in &tensors {
                    let want: Vec<u64> = (0..at.div_ceil(PAGE))
                        .filter(|&p| t.start <= p * PAGE && (p + 1) * PAGE <= t.end && !on(p))
                        .collect();
                    let got: Vec<u64> = pages_outside(PAGE, &held, t)
                        .into_iter()
                        .flat_map(|r| r.start / PAGE..r.end / PAGE)
                        .collect();
                    assert_eq!(got, want, "{t:?} of {tensors:?}, hosted {hosted:03b}");
                }
            }
        }
    }

    /// A release beside a host set drops the whole pages the set does not walk and nothing else: over a
    /// file whose set walks pages 2, 3 and 6, the pages outside it are the three runs between, a range
    /// inside the set or of a page's part has none; released, those pages are what is counted, where a
    /// release with no set counts every page. Mutant: `PageDrop::sparing` dropping `set` (`spare:
    /// None`), which is a load that reads its churn pool from the drive twice.
    #[test]
    fn a_release_beside_a_host_set_spares_its_pages() {
        let page = super::page_bytes().unwrap();
        let (dir, split) = paged_file("spare", 10);
        let set = HostSet {
            page,
            shards: vec![(0, vec![2..4, 6..7])],
            side: None,
            held: None,
        };
        let outside = |shard: usize, at: Range<u64>| -> Vec<(u64, u64)> {
            let parts = set.outside(shard, &at);
            parts.into_iter().map(|r| (r.start, r.end)).collect()
        };
        assert_eq!(
            outside(0, 0..10 * page),
            [(0, 2 * page), (4 * page, 6 * page), (7 * page, 10 * page)]
        );
        assert!(outside(0, 2 * page + 5..4 * page).is_empty());
        assert!(outside(0, page / 2..page).is_empty(), "a page's part");
        assert!(outside(0, 5..page + 5).is_empty(), "two pages' parts");
        assert_eq!(outside(0, 3 * page..6 * page + 1), [(4 * page, 6 * page)]);
        assert_eq!(outside(1, 0..page), [(0, page)], "another shard");
        let mut whole = PageDrop::new(&split);
        whole.release(0, 0..10 * page).unwrap();
        assert_eq!(whole.bytes(), 10 * page);
        let mut spared = PageDrop::sparing(&split, set);
        spared.release(0, 0..10 * page).unwrap();
        assert_eq!(spared.bytes(), 7 * page, "three pages are the host set's");
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// A walk in order takes one thread through every run in file order, and stops at the first run
    /// refused; a walk by chunks takes the same runs on more threads than one. Mutant: `each` at 1 for
    /// both, which is sixteen readers on one disk's head.
    #[test]
    fn a_walk_in_order_is_one_thread_in_file_order() {
        let page = super::page_bytes().unwrap();
        let (dir, split) = paged_file("order", 66);
        let runs: Vec<Range<u64>> = (0..32).map(|i| 2 * i..2 * i + 1).collect();
        let set = HostSet {
            page,
            shards: vec![(0, runs)],
            side: None,
            held: None,
        };
        let map = split.shard(0).unwrap().mapping().as_ptr() as usize;
        let page_len = usize::try_from(page).unwrap();
        let seen = std::sync::Mutex::new(Vec::new());
        let note = |span: &[u8]| {
            let at = (span.as_ptr() as usize - map) / page_len;
            seen.lock().unwrap().push((std::thread::current().id(), at));
            at
        };
        let (_, walked) = walk_by(R8Source::rows(&split), &set, Readers::InOrder, |span| {
            note(span);
            Ok(1)
        });
        assert_eq!(walked.unwrap().1.iter().sum::<u64>(), 32);
        let took = std::mem::take(&mut *seen.lock().unwrap());
        assert!(took.iter().all(|(id, _)| *id == took[0].0), "one thread");
        let order: Vec<usize> = took.iter().map(|(_, at)| *at).collect();
        assert_eq!(order, (0..32).map(|i| 2 * i).collect::<Vec<_>>());
        let (_, walked) = walk_by(R8Source::rows(&split), &set, Readers::InOrder, |span| {
            if note(span) == 4 {
                return Err("EIO".to_string());
            }
            Ok(1)
        });
        assert!(walked.is_err());
        let took = std::mem::take(&mut *seen.lock().unwrap());
        assert_eq!(took.len(), 3, "nothing is read past a refused run");
        let (_, walked) = walk_by(R8Source::rows(&split), &set, Readers::Chunks, |span| {
            note(span);
            Ok(1)
        });
        assert_eq!(walked.unwrap().1.iter().sum::<u64>(), 32);
        let took = std::mem::take(&mut *seen.lock().unwrap());
        assert!(took.iter().any(|(id, _)| *id != took[0].0), "more than one");
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// A header alone (`Split::header_only`) is no file's mapping: a page release over it is
    /// refused by name before any advice, as its bytes are a heap copy `MADV_DONTNEED` would zero.
    #[test]
    fn a_header_alone_releases_no_page() {
        let decl = TensorDecl {
            name: "w".to_string(),
            dims: vec![4],
            type_id: 0,
            nbytes: 16,
        };
        let layout = Layout::new(&[], vec![decl]).unwrap();
        let split = Split::header_only(std::env::temp_dir().join("header-alone"), &layout).unwrap();
        let e = super::PageDrop::new(&split)
            .release(0, 0..16)
            .unwrap_err()
            .to_string();
        assert!(e.contains("a header alone"), "{e}");
    }

    /// A cut keeps every page once and in order, and its pieces differ by at
    /// most a page, into any count from one to the pages: over one run, runs
    /// shorter and longer than a piece (so cuts fall inside runs and on
    /// their edges), and a single page.
    #[test]
    fn a_cut_keeps_every_page_once_and_evens_its_pieces() {
        let shapes: [&[(u64, u64)]; 3] = [
            &[(0, 100)],
            &[(0, 3), (5, 9), (20, 21), (30, 60)],
            &[(7, 8)],
        ];
        for shape in shapes {
            let runs: Vec<Range<u64>> = shape.iter().map(|&(a, b)| a..b).collect();
            let runs = runs.as_slice();
            let want: Vec<u64> = runs.iter().flat_map(Clone::clone).collect();
            let pages = want.len() as u64;
            for n in 1..=pages {
                let pieces = cut(runs, n);
                assert_eq!(pieces.len() as u64, n, "{runs:?} into {n}");
                let sizes: Vec<u64> = pieces
                    .iter()
                    .map(|p| p.iter().map(|r| r.end - r.start).sum())
                    .collect();
                let (lo, hi) = (sizes.iter().min(), sizes.iter().max());
                assert!(
                    lo.zip(hi).is_some_and(|(lo, hi)| *lo >= 1 && hi - lo <= 1),
                    "{runs:?} into {n}: sizes {sizes:?}"
                );
                let got: Vec<u64> = pieces.iter().flatten().flat_map(Clone::clone).collect();
                assert_eq!(got, want, "{runs:?} into {n}");
            }
        }
        assert!(cut(&[], 3).is_empty(), "no pages, no pieces");
    }

    /// A located stack's host segment is a range of pages for each run of
    /// each of its experts — a planes expert's codes then its scales —
    /// wherever the folder stores them: experts 1 and 2 of a stack whose
    /// experts lie out of order lock exactly their own runs' pages, not the
    /// pages an equal-stride stack's experts 1 and 2 would, and an expert's
    /// scales are pages of their own where the folder keeps them a region
    /// away, in the shard that holds them. A span that cuts an expert, or
    /// names one past the runs, is refused by name.
    #[test]
    fn a_located_stacks_host_span_is_the_pages_of_its_experts_runs() {
        let page = 4096u64;
        let (cp, sp) = (2 * page + 512, page / 2 + 64);
        let per = cp + sp;
        let codes = vec![40, 10 * page + 24, 5 * page + 8, 20 * page];
        let region = 60 * page;
        let separated = vec![
            region + 3,
            region + 9 * page,
            region + 5 * page + 100,
            region + 7,
        ];
        let adjacent: Vec<u64> = codes.iter().map(|&c| c + cp).collect();
        for (what, scales, scales_in) in [
            ("separated", separated.clone(), 0),
            ("adjacent", adjacent, 0),
            ("in the next shard", separated, 1),
        ] {
            let runs = StackRuns::new(
                RowLayout::Planes,
                (vec![0; 4], codes.clone()),
                (vec![scales_in; 4], scales.clone()),
                cp,
                sp,
            )
            .unwrap();
            let pages = |a: u64, len: u64| a / page..(a + len).div_ceil(page);
            let expert = |e: usize| [(0, pages(codes[e], cp)), (scales_in, pages(scales[e], sp))];
            assert_eq!(
                located_pages(&runs, per, &(per..3 * per), page).unwrap(),
                [expert(1), expert(2)].concat(),
                "{what}: experts 1 and 2: the pages of the runs the offsets name, codes then scales"
            );
            let equal_stride = (codes[0] + per) / page..(codes[0] + 3 * per).div_ceil(page);
            assert!(
                !located_pages(&runs, per, &(per..3 * per), page)
                    .unwrap()
                    .contains(&(0, equal_stride)),
                "{what}: not the pages of one run from the first expert's offset"
            );
            assert_eq!(
                located_pages(&runs, per, &(0..4 * per), page).unwrap(),
                (0..4).flat_map(expert).collect::<Vec<_>>(),
                "{what}: the whole stack: every expert's runs"
            );
            let cut = located_pages(&runs, per, &(per + 1..2 * per), page).unwrap_err();
            assert!(
                cut.contains("not whole experts of the 4 located runs"),
                "{what}: {cut}"
            );
            assert!(located_pages(&runs, per, &(0..5 * per), page).is_err());
        }
        let rows = StackRuns::new(
            RowLayout::Rows,
            (vec![0; 4], codes.clone()),
            (Vec::new(), Vec::new()),
            per,
            0,
        )
        .unwrap();
        assert_eq!(
            located_pages(&rows, per, &(per..2 * per), page).unwrap(),
            vec![(0, codes[1] / page..(codes[1] + per).div_ceil(page))],
            "a rows stack is one run an expert"
        );
    }
}
