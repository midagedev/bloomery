//! engram — the NVMe-resident lookup table of DeepSeek-V4.1-Flash.
//!
//! **This crate is the IO path first.** It answers one question: can NVMe serve
//! 48 scattered row reads inside a decode step? Which rows a token wants is the
//! [`hash`] module's, built from the GGUF metadata's own constants; the two meet
//! at [`Site::rows_into`], whose only input is a slice of row ids. What
//! measures these reads — a uniform row draw, a DRAM row cache, a reuse
//! simulator and the `engram-rate` and `engram-reuse` bins — is the
//! `engram-lab` crate, built on this one; the engine uses none of it.
//!
//! The tables are the `engram_embd` weights of the blocks the metadata names
//! (blk.1 and blk.14 in V4.1-Flash), or each site's run of rows of the one
//! table llama.cpp's converter writes (`gguf::engram::EngramTables` places
//! them): ~384 M rows a site of 256 values each, in the
//! file's block type — one Q3_K block of **110 B a row** in the public
//! `Q3_K_M` file (84.6 GB together). They cannot live in RAM beside the
//! weights, and each site is mapped and read where it lies. A row's bytes are
//! the file's; decoding them is the
//! reader's, so the row type is carried ([`Site::type_id`]) and not
//! interpreted here.
//!
//! Four shapes the caller has to know about:
//!
//! * **Rows are borrowed from the mapping.** [`Site::row`] returns a slice into
//!   the mapped file; nothing is copied and nothing is allocated per row.
//! * **The mappings are `MADV_RANDOM`.** Without it the kernel reads 128 KiB
//!   around each fault until its miss heuristic gives up; with it every fault
//!   is one page from the first. `MADV_WILLNEED` is unaffected — that path does
//!   not consult the VMA flags — so [`Site::prefetch`] still works.
//! * **Prefetch is a cold-path lever and a warm-path tax.** It costs one
//!   syscall per distinct merged page run whether or not its pages are
//!   resident, so a caller that expects hits should not pay it.
//! * **Borrowing moves the faults onto whoever reads.** A consumer that reads
//!   through the mapping takes one minor fault per row no matter who advised
//!   the pages, and the engine's step is its calling thread's serial time. So
//!   [`Site::copy_rows`] and [`prefetch::Prefetcher`] exist: the helper thread
//!   advises, faults and copies, and the step thread gets one memcpy.
//!
//! The same row reads serve a row-gathered table another model's load maps
//! through its [`gguf::Split`] ([`rows::SplitTable`]: Qwen3.8's PLE table
//! when its plan leaves it on the NVMe tier, or a routed stack of experts,
//! each expert a row), and a [`prefetch::Prefetcher`] reads either
//! ([`RowTables`]).
//!
//! The header comes from [`gguf::inventory_of`], which parses headers only and
//! never populates a mapping, and this crate maps each shard itself so the
//! mapping can be `MADV_RANDOM`. The strict reader ([`gguf::Gguf`]) sizes
//! the same types; this crate does not go through it, since the header and
//! its own mapping are all it needs.

use std::fs::File;
use std::path::{Path, PathBuf};

use gguf::{Inventory, LoadError, RawTensorInfo, ggml_type_info, inventory_of};
use memmap2::Mmap;

pub mod direct;
pub mod hash;
pub mod prefetch;
pub mod rows;

pub use direct::DIRECT_ALIGN;
pub use direct::open_direct;
pub use hash::Hash;

/// Every `*.gguf` of a split set, in name order.
fn shards_in(dir: &Path) -> Result<Vec<PathBuf>, EngramError> {
    let mut shards: Vec<PathBuf> = std::fs::read_dir(dir)
        .map_err(|source| EngramError::ShardDir {
            path: dir.to_path_buf(),
            source,
        })?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().is_some_and(|e| e == "gguf"))
        .collect();
    shards.sort();
    Ok(shards)
}

#[derive(Debug, thiserror::Error)]
pub enum EngramError {
    /// An IO error with no file behind it: spawning the prefetch helper
    /// thread is the only producer. File and mapping errors carry their
    /// context in [`EngramError::SiteIo`] and [`EngramError::ShardDir`].
    #[error("io error: {0}")]
    Io(#[from] std::io::Error),
    #[error("{name} in {path}: {op}: {source}")]
    SiteIo {
        name: String,
        path: PathBuf,
        op: &'static str,
        source: std::io::Error,
    },
    #[error("listing shards in {path}: {source}")]
    ShardDir {
        path: PathBuf,
        source: std::io::Error,
    },
    #[error("gguf header: {0}")]
    Header(#[from] LoadError),
    #[error("no shard carries the engram metadata; looked for {0}")]
    NoHashMetadata(String),
    #[error("the metadata names an engram site at {name}, and no shard carries that tensor")]
    MissingSite { name: String },
    #[error("{0}")]
    Fact(#[from] gguf::facts::FactError),
    #[error("no engram facts are registered for the architecture {arch}")]
    NoFacts { arch: String },
    #[error("gguf metadata has no key {key}")]
    MissingKey { key: String },
    #[error("{key}: the file's value is not {want}")]
    KeyType { key: String, want: &'static str },
    #[error("{key}: expected {want} values, the file has {got}")]
    KeyLength {
        key: String,
        want: usize,
        got: usize,
    },
    #[error("{key}: entry {at} is not {what}")]
    KeyValue {
        key: String,
        at: usize,
        what: &'static str,
    },
    #[error("engram site {site} is past the {sites} the metadata names")]
    SiteOutOfRange { site: usize, sites: usize },
    #[error("the context window wants {want} mapped tokens, got {got}")]
    WindowSize { want: usize, got: usize },
    #[error("one site's row ids want a {want}-id buffer, got {got}")]
    RowBufferSize { want: usize, got: usize },
    #[error("{name}: ggml type {ty} has no block size in ggml's size table")]
    UnsizedType { name: String, ty: u32 },
    #[error("{name}: expected {want}, header says dims {dims:?}")]
    NotATable {
        name: String,
        dims: Vec<u64>,
        want: &'static str,
    },
    #[error("{path}: opening for direct reads: {source}")]
    OpenDirect {
        path: PathBuf,
        source: std::io::Error,
    },
    #[error(
        "{path}: the direct-read probe of its first block: {source}: the mount does not take \
         O_DIRECT reads"
    )]
    DirectProbe {
        path: PathBuf,
        source: std::io::Error,
    },
    #[error("{path}: a direct read of {len} B at {at}: {source}")]
    DirectRead {
        path: PathBuf,
        at: u64,
        len: usize,
        source: std::io::Error,
    },
    #[error(
        "{path}: a direct read of {len} B at {at}: the buffer, the offset and the length must \
         each be a multiple of {DIRECT_ALIGN}"
    )]
    DirectUnaligned { path: PathBuf, at: u64, len: usize },
    #[error("the anonymous mapping of {bytes} B: {source}")]
    AnonMap {
        bytes: usize,
        source: std::io::Error,
    },
    #[error("returning the anonymous mapping's {len} B at {at}: {source}")]
    AnonMapAdvise {
        at: usize,
        len: usize,
        source: std::io::Error,
    },
    #[error("{name}: a site of rows {base_row}..+{rows} is past the tensor's {tensor_rows} rows")]
    SiteRows {
        name: String,
        base_row: u64,
        rows: u64,
        tensor_rows: u64,
    },
    #[error("{name}: row length {ne0} is not a multiple of its type's block ({block})")]
    UnalignedRow { name: String, ne0: u64, block: u64 },
    #[error(
        "{name}: {rows} rows x {row_bytes} B = {product} B does not tile the {nbytes} B the header states"
    )]
    Untiled {
        name: String,
        rows: u64,
        row_bytes: u64,
        product: u64,
        nbytes: u64,
    },
    /// A table held as runs ([`rows::RunTable`]) of no rows, of empty rows, or of more rows
    /// than a `u32` row id names.
    #[error(
        "{name}: {rows} rows of {row_bytes} B: a run table holds 1 to 2^32 rows of at least one byte"
    )]
    RunRows {
        name: String,
        rows: u64,
        row_bytes: u64,
    },
    /// A table of two planes ([`rows::PlanarTable`]) whose rows are not MXFP8 blocks: values a
    /// whole number of 32-value blocks with one scale byte each, both planes the same rows.
    #[error(
        "{name}: {value_rows} rows of {value_bytes} value B beside {scale_rows} rows of \
         {scale_bytes} scale B are not MXFP8 rows of one scale byte a 32 values"
    )]
    PlanarRows {
        name: String,
        value_rows: u64,
        value_bytes: u64,
        scale_rows: u64,
        scale_bytes: u64,
    },
    #[error("{name}: data at {base}+{off} + {nbytes} B runs past the {len} B file {path}")]
    PastEndOfFile {
        name: String,
        path: PathBuf,
        base: u64,
        off: u64,
        nbytes: u64,
        len: u64,
    },
    #[error("{name}: copying {rows} rows wants a {want} B buffer, got {got} B")]
    OutBufferSize {
        name: String,
        rows: usize,
        want: usize,
        got: usize,
    },
    #[error("{name}: row {id} is past the {rows} rows the header states")]
    RowOutOfRange { name: String, id: u32, rows: u64 },
    #[error("no shard of the split carries the row-gathered table {name}")]
    MissingTable { name: String },
    #[error(
        "token {token} is past the {map} entries of the engram token map: not a token of this model"
    )]
    TokenPastMap { token: u32, map: usize },
    #[error(
        "the engram token map has {map} entries and the model's vocabulary {vocab} tokens; the map is indexed by token id, so the two must be equal"
    )]
    VocabMismatch { map: usize, vocab: usize },
    #[error("prefetcher: {0}")]
    Prefetch(&'static str),
}

/// One engram site's table: a row store mapped where it lies in its shard,
/// the site's rows of the tensor that holds them ([`gguf::engram::SiteTable`]:
/// a whole per-site tensor, or the site's run of a concatenated one).
pub struct Site {
    name: String,
    path: PathBuf,
    // Both are kept for the mapping's lifetime. `file` is also the handle the
    // page-cache advice (`posix_fadvise`) and any independent read need.
    file: File,
    map: Mmap,
    /// Byte offset of the site's row 0. The mapping starts at file offset 0,
    /// so this is the file offset too — which is what makes
    /// [`Site::file_offset`] usable by a reader that never maps the file.
    base: u64,
    /// The rows' ggml type id.
    type_id: u32,
    row_bytes: u64,
    rows: u64,
    /// `sysconf(_SC_PAGESIZE)`, read once: the unit `page_span` rounds to.
    page: u64,
}

impl Site {
    /// The rows `[base_row, base_row + rows)` of tensor `t` of the shard at
    /// `path`, whose data starts at `data_base` in a file of `file_len`
    /// bytes.
    fn open(
        path: &Path,
        (data_base, file_len): (u64, u64),
        t: &RawTensorInfo,
        (base_row, rows): (u64, u64),
    ) -> Result<Site, EngramError> {
        let Some((_, block, block_bytes)) = ggml_type_info(t.type_id) else {
            return Err(EngramError::UnsizedType {
                name: t.name.clone(),
                ty: t.type_id,
            });
        };
        let [ne0, ne1] = t.dims[..] else {
            return Err(EngramError::NotATable {
                name: t.name.clone(),
                dims: t.dims.clone(),
                want: "a 2-D table",
            });
        };
        if !ne0.is_multiple_of(block) {
            return Err(EngramError::UnalignedRow {
                name: t.name.clone(),
                ne0,
                block,
            });
        }
        let row_bytes = ne0 / block * block_bytes;
        // The header's own byte count must be exactly `rows` whole rows: this is
        // what says the row stride is the one the ids are multiplied by.
        let nbytes = t.nbytes.unwrap_or(0);
        let product = ne1 * row_bytes;
        if product != nbytes {
            return Err(EngramError::Untiled {
                name: t.name.clone(),
                rows: ne1,
                row_bytes,
                product,
                nbytes,
            });
        }
        let tensor_base = data_base
            .checked_add(t.offset)
            .filter(|b| b.checked_add(nbytes).is_some_and(|end| end <= file_len))
            .ok_or_else(|| EngramError::PastEndOfFile {
                name: t.name.clone(),
                path: path.to_path_buf(),
                base: data_base,
                off: t.offset,
                nbytes,
                len: file_len,
            })?;
        if base_row.checked_add(rows).is_none_or(|end| end > ne1) {
            return Err(EngramError::SiteRows {
                name: t.name.clone(),
                base_row,
                rows,
                tensor_rows: ne1,
            });
        }
        // Inside the tensor's bytes, which end inside the file (above).
        let base = tensor_base + base_row * row_bytes;

        let page = page_size() as u64;

        let io = |op: &'static str| {
            move |source| EngramError::SiteIo {
                name: t.name.clone(),
                path: path.to_path_buf(),
                op,
                source,
            }
        };
        let file = File::open(path).map_err(io("open"))?;
        // SAFETY: the file is opened read-only and nothing maps it writable; a
        // concurrent truncation would surface as SIGBUS, the same contract
        // `gguf::Gguf::open_backed` and ik_llama.cpp's own loader accept.
        let map = unsafe { memmap2::MmapOptions::new().map(&file) }.map_err(io("mmap"))?;
        // Random: `do_sync_mmap_readahead` returns early on VM_RAND_READ, so each
        // fault reads one page instead of 128 KiB around it. Every row of this
        // table is somewhere else; read-around would be 32x the bytes for nothing.
        // A platform with no read-pattern advice for a live mapping reads without it.
        // SAFETY: `map` is the whole of the read-only file mapping made above, live here.
        match unsafe {
            os::advise_mapped(
                map.as_ptr().cast_mut().cast(),
                map.len(),
                os::Advice::Random,
            )
        } {
            Ok(()) | Err(os::OsError::Unsupported { .. }) => {}
            Err(e) => return Err(io("madvise(RANDOM)")(e.into())),
        }

        Ok(Site {
            name: t.name.clone(),
            path: path.to_path_buf(),
            file,
            map,
            base,
            type_id: t.type_id,
            row_bytes,
            rows,
            page,
        })
    }

    /// The tensor's name, e.g. `blk.1.engram_embd.weight` or, for every site
    /// of a concatenated table, `per_layer_token_embd.weight`.
    pub fn name(&self) -> &str {
        &self.name
    }

    /// The shard this table lives in.
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Rows in the site's table.
    pub fn rows(&self) -> u64 {
        self.rows
    }

    /// The rows' ggml type id, as the header states it.
    pub fn type_id(&self) -> u32 {
        self.type_id
    }

    /// Bytes in one row: 110 for a 256-value Q3_K row, 272 for a Q8_0 one.
    pub fn row_bytes(&self) -> u64 {
        self.row_bytes
    }

    /// Offset of `id`'s first byte **in the shard file**, for a reader that
    /// wants the same bytes without the mapping. Not bounds-checked: this is
    /// arithmetic, [`Site::row`] is the checked accessor.
    pub fn file_offset(&self, id: u32) -> u64 {
        self.base + u64::from(id) * self.row_bytes
    }

    /// One row, borrowed from the mapping. No copy, no allocation, no lock.
    ///
    /// The bound is a compare and a branch; a wrong id must be an error rather
    /// than a slice into the next tensor.
    pub fn row(&self, id: u32) -> Result<&[u8], EngramError> {
        if u64::from(id) >= self.rows {
            return Err(EngramError::RowOutOfRange {
                name: self.name.clone(),
                id,
                rows: self.rows,
            });
        }
        let at = self.file_offset(id) as usize;
        Ok(&self.map[at..at + self.row_bytes as usize])
    }

    /// Every row of `ids`, in order, appended to a caller-owned vector.
    ///
    /// This is the seam the model side plugs into: it hands its row ids and
    /// gets back borrowed rows. `out` is cleared first and reused across calls,
    /// so a steady step allocates nothing.
    pub fn rows_into<'a>(
        &'a self,
        ids: &[u32],
        out: &mut Vec<&'a [u8]>,
    ) -> Result<(), EngramError> {
        out.clear();
        for &id in ids {
            out.push(self.row(id)?);
        }
        Ok(())
    }

    /// Start the reads for `ids` and return without waiting.
    ///
    /// One `madvise(WILLNEED)` per distinct page run. Repeated and neighbouring
    /// rows share advice; the later touch finds their reads in flight.
    pub fn prefetch(&self, ids: &[u32]) -> Result<(), EngramError> {
        self.view().prefetch(ids)
    }

    /// Fault `ids`' pages in and return only when they are resident.
    ///
    /// `MADV_POPULATE_READ` walks the range in the kernel, so the later touch
    /// takes no user-mode trap per page. It is **synchronous**: under
    /// `MADV_RANDOM` a cold page is one device round trip and this call waits
    /// for each of them in turn. The order that makes it cheap is
    /// [`Site::prefetch`] first — `WILLNEED` submits every row's read at once —
    /// and `populate` after, which then waits on reads already in flight.
    /// Calling it alone on cold rows pays the device latency once per row.
    pub fn populate(&self, ids: &[u32]) -> Result<(), EngramError> {
        self.view().populate(ids)
    }

    /// How many rows of `ids` have every page in the page cache right now
    /// (`mincore`, one call per row). A diagnostic: it answers "would this row
    /// have been a device read", and costs a syscall per row whether or not.
    ///
    /// `mincore` reports the page cache of a file mapping only to a caller that
    /// owns the file or could write it (root on the box does); anyone else
    /// sees only the pages this process has mapped, so a cached-but-unmapped
    /// row reads as not resident.
    pub fn resident_rows(&self, ids: &[u32]) -> Result<u64, EngramError> {
        self.view().resident_rows(ids)
    }

    /// Every row of `ids`, in order, **copied** into `out`.
    ///
    /// `out.len()` must be exactly `ids.len() * row_bytes()`. The reads go
    /// through the mapping, so the faults land on the calling thread — which is
    /// the point: [`prefetch::Prefetcher`] calls this on its helper so the step
    /// thread never touches the mapping.
    pub fn copy_rows(&self, ids: &[u32], out: &mut [u8]) -> Result<(), EngramError> {
        self.view().copy_rows(ids, out)
    }

    /// [`Site::copy_rows`] by reads of the file where the page cache holds
    /// every row; whether it did. `false` leaves `out` in part written, and no
    /// device read was started: [`Site::prefetch`] and [`Site::copy_rows`]
    /// then read the rows.
    ///
    /// A row read this way costs one call and maps nothing. A touch of the
    /// mapping maps a page, or the cached ones around it, under the process's
    /// one lock over its mappings, which many threads gathering rows wait for.
    pub fn read_cached(&self, ids: &[u32], out: &mut [u8]) -> Result<bool, EngramError> {
        self.view().check_out(ids, out)?;
        for (&id, slot) in ids
            .iter()
            .zip(out.chunks_exact_mut(self.row_bytes as usize))
        {
            if u64::from(id) >= self.rows {
                return Err(EngramError::RowOutOfRange {
                    name: self.name.clone(),
                    id,
                    rows: self.rows,
                });
            }
            let held = os::read_cached_at(&self.file, slot, self.file_offset(id))
                .map_err(|e| self.view().io("preadv2(RWF_NOWAIT)", e.into()))?;
            if !held {
                return Ok(false);
            }
        }
        Ok(true)
    }

    /// The table's rows in the mapping, as the row reads see them.
    fn view(&self) -> TableBytes<'_> {
        let at = self.base as usize;
        TableBytes {
            name: &self.name,
            path: &self.path,
            bytes: &self.map[at..at + (self.rows * self.row_bytes) as usize],
            row_bytes: self.row_bytes as usize,
            page: self.page as usize,
        }
    }

    /// Drop `ids`' pages from this process and from the page cache, so the next
    /// read of them is a real device read again: one eviction per run of
    /// adjacent rows (`adjacent_runs`), over the whole pages that hold it.
    /// An id past the table is refused by name before anything is dropped.
    ///
    /// Order is load-bearing: `posix_fadvise(DONTNEED)` skips a folio that is
    /// still mapped, so the mapping's page-table entries go first.
    pub fn evict_rows(&self, ids: &[u32]) -> Result<(), EngramError> {
        let runs = adjacent_runs(ids);
        let last = runs.last().map(|&(_, last)| last);
        if let Some(id) = last.filter(|&id| u64::from(id) >= self.rows) {
            return Err(EngramError::RowOutOfRange {
                name: self.name.clone(),
                id,
                rows: self.rows,
            });
        }
        for (first, last) in runs {
            self.evict_range(
                self.file_offset(first),
                (u64::from(last) - u64::from(first) + 1) * self.row_bytes,
            )?;
        }
        Ok(())
    }

    /// [`Site::evict_rows`] for the whole table. A full reset: the kernel walks
    /// the page cache over ~104 GB, so this takes as long as there is of this
    /// table cached.
    ///
    /// This drops the table's pages for **every** process reading that file, not
    /// only this one — it is the same class of act as dropping the whole page
    /// cache, narrowed to one file. Narrow it further with [`Site::evict_rows`]
    /// whenever the rows about to be read are known.
    pub fn evict(&self) -> Result<(), EngramError> {
        self.evict_range(self.base, self.rows * self.row_bytes)
    }

    /// `at..at + len` grown outward to whole pages, clamped to the mapping.
    ///
    /// `posix_fadvise(DONTNEED)` rounds its range **inward** — the start up to
    /// a page, the end down to one — so that it never drops a page the caller
    /// named only part of. A row of a few hundred bytes names no whole page,
    /// so the un-grown call invalidates nothing and the "cold" read that
    /// follows is a page-cache hit. Growing to whole pages is what makes eviction do anything,
    /// and every page in the range holds rows of this table and nothing else,
    /// so the whole page is the right unit. The advice paths round the same way
    /// for the same reason: a row that straddles names both its pages.
    fn page_span(&self, at: u64, len: u64) -> (usize, usize) {
        let first = at / self.page * self.page;
        let end = (at + len)
            .div_ceil(self.page)
            .min((self.map.len() as u64).div_ceil(self.page))
            * self.page;
        (first as usize, (end - first) as usize)
    }

    /// `source` from `op` on this table, with the table's name and file.
    fn io_err(&self, op: &'static str, source: std::io::Error) -> EngramError {
        EngramError::SiteIo {
            name: self.name.clone(),
            path: self.path.clone(),
            op,
            source,
        }
    }

    fn evict_range(&self, at: u64, len: u64) -> Result<(), EngramError> {
        let (first, span) = self.page_span(at, len);

        // SAFETY: `map` is a read-only shared view of a file, and `first .. first + span`
        // lies inside it. The drop takes the page-table entries only — the next touch
        // re-faults the same file bytes. It would zero an anonymous mapping instead;
        // this mapping is never anonymous.
        unsafe {
            os::advise_mapped(
                self.map.as_ptr().wrapping_add(first).cast_mut().cast(),
                span,
                os::Advice::DontNeed,
            )
            .map_err(|e| self.io_err("madvise(DONTNEED)", e.into()))?;
        }
        fadvise_dontneed(&self.file, first, span)
            .map_err(|e| self.io_err("posix_fadvise(DONTNEED)", e))
    }
}

/// `posix_fadvise(DONTNEED)` over `at .. at + len` of `file`: the page-cache
/// half of an eviction, after the mapping's own entries are dropped. A
/// platform with no such call (macOS, Windows) keeps its cache pages: the
/// refusal is the platform saying so, and the eviction is the mapping's half.
fn fadvise_dontneed(file: &File, at: usize, len: usize) -> Result<(), std::io::Error> {
    match os::fadvise_dontneed(file, at as u64, len as u64) {
        Err(os::OsError::Unsupported { .. }) => Ok(()),
        dropped => dropped.map_err(std::io::Error::from),
    }
}

/// `ids` as runs of adjacent rows, each `(first, last)` inclusive, sorted and
/// without repeats: `[8, 3, 0, 2]` is `(0, 0), (2, 3), (8, 8)`.
///
/// The unit an eviction drops. `posix_fadvise(DONTNEED)` drops only the
/// folios that lie whole inside its range, and a large folio can hold several
/// rows, so a call per row keeps every folio that crosses a row boundary. A
/// call per run keeps only a folio that crosses one of the run's two edges: a
/// page the run shares with a row or bytes outside it may stay, with the rest
/// of its folio.
fn adjacent_runs(ids: &[u32]) -> Vec<(u32, u32)> {
    let mut sorted = ids.to_vec();
    sorted.sort_unstable();
    sorted.dedup();
    let mut runs: Vec<(u32, u32)> = Vec::new();
    for id in sorted {
        match runs.last_mut() {
            Some((_, last)) if id - *last == 1 => *last = id,
            _ => runs.push((id, id)),
        }
    }
    runs
}

/// Pages one `mincore` call covers.
const MINCORE_PAGES: usize = 8;

/// The host's base page: the unit a row's pages round to.
fn page_size() -> usize {
    let page = os::page_bytes().unwrap_or_else(|e| panic!("the base page: {e}"));
    usize::try_from(page).expect("a base page fits usize")
}

/// One row-gathered table's bytes in a file mapping and the row reads over
/// them — the advice, the residency query and the copy — for a [`Site`]'s
/// own mapping and a [`rows::SplitTable`]'s split mapping alike. `bytes`
/// lies inside a mapping that starts on a page boundary (every `mmap`
/// does), so the whole pages a row's span rounds out to are the mapping's.
struct TableBytes<'a> {
    name: &'a str,
    /// The file the mapping reads, for the refusals.
    path: &'a Path,
    bytes: &'a [u8],
    row_bytes: usize,
    /// `sysconf(_SC_PAGESIZE)`: the unit a row's pages round to.
    page: usize,
}

impl TableBytes<'_> {
    /// Rows in the table.
    fn rows(&self) -> u64 {
        (self.bytes.len() / self.row_bytes) as u64
    }

    /// Row `id`'s bytes; refused by name past the table, so a wrong id never
    /// slices into the next tensor. The id is checked before its offset is
    /// computed, so a product that wraps cannot land on another row.
    fn row(&self, id: u32) -> Result<&[u8], EngramError> {
        if u64::from(id) >= self.rows() {
            return Err(EngramError::RowOutOfRange {
                name: self.name.to_owned(),
                id,
                rows: self.rows(),
            });
        }
        let at = id as usize * self.row_bytes;
        Ok(&self.bytes[at..at + self.row_bytes])
    }

    /// The whole pages that hold row `id`: the row's start rounded down to a
    /// page and its end up — a row that straddles a boundary names both.
    fn pages(&self, id: u32) -> Result<(usize, usize), EngramError> {
        self.run_pages(id, id)
    }

    /// The whole pages that hold rows `first ..= last`, rounded out as
    /// [`TableBytes::pages`] rounds one row.
    fn run_pages(&self, first: u32, last: u32) -> Result<(usize, usize), EngramError> {
        let start = self.row(first)?.as_ptr() as usize;
        let end = self.row(last)?.as_ptr() as usize + self.row_bytes;
        let first = start / self.page * self.page;
        let end = end.div_ceil(self.page) * self.page;
        Ok((first, end - first))
    }

    /// The distinct page runs of `ids`, sorted and joined at page boundaries.
    fn page_runs(&self, ids: &[u32]) -> Result<Vec<(usize, usize)>, EngramError> {
        let mut spans: Vec<(usize, usize)> = Vec::new();
        for (first, last) in adjacent_runs(ids) {
            let (at, len) = self.run_pages(first, last)?;
            match spans.last_mut() {
                Some((start, size)) if at <= *start + *size => {
                    *size = (*start + *size).max(at + len) - *start;
                }
                _ => spans.push((at, len)),
            }
        }
        Ok(spans)
    }

    /// One `madvise(advice)` per distinct page run, `op` naming a refusal.
    fn advise(&self, ids: &[u32], advice: os::Advice, op: &'static str) -> Result<(), EngramError> {
        for (first, len) in self.page_runs(ids)? {
            self.advise_pages(first, len, advice, op)?;
        }
        Ok(())
    }

    /// `madvise(advice)` over the whole pages that hold the table: once at a
    /// load ([`rows::SplitTable::open`]).
    fn advise_all(&self, advice: os::Advice, op: &'static str) -> Result<(), EngramError> {
        let start = self.bytes.as_ptr() as usize;
        let first = start / self.page * self.page;
        let end = (start + self.bytes.len()).div_ceil(self.page) * self.page;
        self.advise_pages(first, end - first, advice, op)
    }

    /// One `madvise(advice)` over `first .. first + len`, whole pages of the
    /// mapping `bytes` lies in.
    fn advise_pages(
        &self,
        first: usize,
        len: usize,
        advice: os::Advice,
        op: &'static str,
    ) -> Result<(), EngramError> {
        #[cfg(test)]
        use crate::tests::recording_madvise as madvise;
        #[cfg(not(test))]
        use os::advise_mapped as madvise;

        // SAFETY: every caller supplies whole pages inside the file mapping
        // `bytes` lies in; madvise reads and writes no memory of ours
        // through them. The one advice that can change what a read returns
        // is DONTNEED on an anonymous mapping, which zeroes the range; every
        // mapping this type covers is a read-only file mapping (a site's own,
        // and a split's, whose shards `gguf::Split::open` maps from their
        // files and nothing else), where it drops the page-table entries and
        // the next touch reads the file's bytes again. A run table's
        // (`rows::RunTable`) maps its files read-only too.
        match unsafe { madvise(first as *mut std::ffi::c_void, len, advice) } {
            Ok(()) => Ok(()),
            // An advice is a hint: a platform with none for it reads without it.
            Err(os::OsError::Unsupported { .. }) => Ok(()),
            Err(e) => Err(self.io(op, e.into())),
        }
    }

    /// [`Site::prefetch`]'s read: `WILLNEED` over the distinct page runs.
    fn prefetch(&self, ids: &[u32]) -> Result<(), EngramError> {
        self.advise(ids, os::Advice::WillNeed, "madvise(WILLNEED)")
    }

    /// [`Site::populate`]'s read: `POPULATE_READ` over the distinct page runs.
    fn populate(&self, ids: &[u32]) -> Result<(), EngramError> {
        let page = u64::try_from(self.page).expect("a page size fits a u64");
        for (first, len) in self.page_runs(ids)? {
            let addr = first as *mut std::ffi::c_void;
            // SAFETY: page_runs joins only overlapping or adjacent whole
            // pages inside the same file mapping.
            unsafe { os::populate_span(addr, len, page, || os::advise_populate(addr, len)) }
                .map_err(|e| self.io("madvise(POPULATE_READ)", e.into()))?;
        }
        Ok(())
    }

    /// [`Site::resident_rows`]' count: the rows of `ids` whose pages `mincore`
    /// reports all resident, a call per row of at most eight pages each.
    fn resident_rows(&self, ids: &[u32]) -> Result<u64, EngramError> {
        let mut resident = 0u64;
        for &id in ids {
            let (first, span) = self.pages(id)?;
            let mut all = true;
            let mut at = first;
            while all && at < first + span {
                let len = (first + span - at).min(MINCORE_PAGES * self.page);
                let vec = self.mincore_chunk(at, len)?;
                all = vec[..len.div_ceil(self.page)].iter().all(|b| b & 1 == 1);
                at += len;
            }
            resident += u64::from(all);
        }
        Ok(resident)
    }

    /// The pages `mincore` reports resident among those `ids`' rows span, and
    /// the pages they span: a row's whole pages, counted once for each row
    /// that names them, so two neighbours' shared page counts twice. The
    /// count a drop is checked against (nothing resident) and a read (every
    /// page).
    fn resident_pages(&self, ids: &[u32]) -> Result<(u64, u64), EngramError> {
        let (mut resident, mut total) = (0u64, 0u64);
        for &id in ids {
            let (first, span) = self.pages(id)?;
            let mut at = first;
            while at < first + span {
                let len = (first + span - at).min(MINCORE_PAGES * self.page);
                let vec = self.mincore_chunk(at, len)?;
                let pages = len.div_ceil(self.page);
                resident += vec[..pages].iter().filter(|b| *b & 1 == 1).count() as u64;
                total += pages as u64;
                at += len;
            }
        }
        Ok((resident, total))
    }

    /// `mincore` over `at .. at + len`, a page-aligned span of at most
    /// [`MINCORE_PAGES`] pages inside the mapping: one byte a page, bit 0 set
    /// when the page is in the page cache.
    fn mincore_chunk(&self, at: usize, len: usize) -> Result<[u8; MINCORE_PAGES], EngramError> {
        let mut vec = [0u8; MINCORE_PAGES];
        // `at .. at +len` is page-aligned and inside the mapping (`pages`
        // rounds a row out to the mapping's own pages), and `vec` holds one
        // byte for each of the at most `MINCORE_PAGES` pages of that range.
        // SAFETY: the caller's contract above.
        unsafe { os::mincore(at as *mut std::ffi::c_void, len, &mut vec) }
            .map_err(|e| self.io("mincore", e.into()))?;
        Ok(vec)
    }

    /// Refuse an `out` that is not exactly `ids.len()` rows.
    fn check_out(&self, ids: &[u32], out: &[u8]) -> Result<(), EngramError> {
        let want = ids.len() * self.row_bytes;
        if out.len() == want {
            return Ok(());
        }
        Err(EngramError::OutBufferSize {
            name: self.name.to_owned(),
            rows: ids.len(),
            want,
            got: out.len(),
        })
    }

    /// [`Site::copy_rows`]' copy: every row of `ids`, in order, into `out`
    /// of exactly `ids.len()` rows.
    fn copy_rows(&self, ids: &[u32], out: &mut [u8]) -> Result<(), EngramError> {
        self.check_out(ids, out)?;
        for (&id, slot) in ids.iter().zip(out.chunks_exact_mut(self.row_bytes)) {
            slot.copy_from_slice(self.row(id)?);
        }
        Ok(())
    }

    fn io(&self, op: &'static str, source: std::io::Error) -> EngramError {
        EngramError::SiteIo {
            name: self.name.to_owned(),
            path: self.path.to_path_buf(),
            op,
            source,
        }
    }
}

/// A row-gathered table a [`prefetch::Prefetcher`] reads: fixed-size rows by
/// id, advised, populated, classified and copied ([`Site`], an engram site
/// in its own mapping; [`rows::SplitTable`], a table in its load's split).
pub trait RowTable: Send + Sync {
    /// Bytes in one row.
    fn row_bytes(&self) -> u64;
    /// `WILLNEED` over `ids`' pages ([`Site::prefetch`]).
    fn prefetch(&self, ids: &[u32]) -> Result<(), EngramError>;
    /// `POPULATE_READ` over `ids`' pages ([`Site::populate`]).
    fn populate(&self, ids: &[u32]) -> Result<(), EngramError>;
    /// The rows of `ids` already resident ([`Site::resident_rows`]).
    fn resident_rows(&self, ids: &[u32]) -> Result<u64, EngramError>;
    /// `ids`' rows copied into `out` ([`Site::copy_rows`]).
    fn copy_rows(&self, ids: &[u32], out: &mut [u8]) -> Result<(), EngramError>;
    /// `ids`' rows read into `out` where the page cache holds them all, and
    /// whether it did ([`Site::read_cached`]). A table with no such read
    /// answers `false`.
    fn read_cached(&self, _ids: &[u32], _out: &mut [u8]) -> Result<bool, EngramError> {
        Ok(false)
    }
}

impl RowTable for Site {
    fn row_bytes(&self) -> u64 {
        self.row_bytes
    }

    fn prefetch(&self, ids: &[u32]) -> Result<(), EngramError> {
        self.view().prefetch(ids)
    }

    fn populate(&self, ids: &[u32]) -> Result<(), EngramError> {
        self.view().populate(ids)
    }

    fn resident_rows(&self, ids: &[u32]) -> Result<u64, EngramError> {
        self.view().resident_rows(ids)
    }

    fn copy_rows(&self, ids: &[u32], out: &mut [u8]) -> Result<(), EngramError> {
        self.view().copy_rows(ids, out)
    }

    fn read_cached(&self, ids: &[u32], out: &mut [u8]) -> Result<bool, EngramError> {
        Site::read_cached(self, ids, out)
    }
}

/// The tables one [`prefetch::Prefetcher`] reads, in the order its jobs
/// name them: an [`Engram`]'s sites, or one [`rows::SplitTable`].
pub trait RowTables: Send + Sync {
    /// How many tables a job names.
    fn count(&self) -> usize;
    /// Table `i`; `None` past [`RowTables::count`].
    fn table(&self, i: usize) -> Option<&dyn RowTable>;
}

impl<T: RowTable> RowTables for Vec<T> {
    fn count(&self) -> usize {
        self.len()
    }

    fn table(&self, i: usize) -> Option<&dyn RowTable> {
        self.get(i).map(|t| t as &dyn RowTable)
    }
}

impl RowTables for Engram {
    fn count(&self) -> usize {
        self.sites.len()
    }

    fn table(&self, i: usize) -> Option<&dyn RowTable> {
        self.sites.get(i).map(|s| s as &dyn RowTable)
    }
}

/// The engram table of one model: the hash and one [`Site`] per engram layer.
pub struct Engram {
    hash: Hash,
    sites: Vec<Site>,
}

impl Engram {
    /// Open every engram table the metadata names. Headers only — the tensor
    /// bytes are never touched, so a 444 GiB split opens in the time nine
    /// header parses take.
    ///
    /// The sites come back in `layer_ids` order, not in shard order, so
    /// `sites()[e]` and the hash's site `e` are the same site by construction.
    /// Every site the metadata names must be present: a set missing one is an
    /// error, because the caller's `e` would otherwise silently mean a
    /// different table.
    pub fn open<P: AsRef<Path>>(
        shards: impl IntoIterator<Item = P>,
    ) -> Result<Engram, EngramError> {
        let paths: Vec<PathBuf> = shards
            .into_iter()
            .map(|p| p.as_ref().to_path_buf())
            .collect();
        let mut invs: Vec<Inventory> = Vec::with_capacity(paths.len());
        for path in &paths {
            invs.push(inventory_of(path)?);
        }
        let hash = Hash::from_shards(&invs)?;
        let tables = hash::site_tables(&invs)?;
        let find = |name: &str| {
            paths
                .iter()
                .zip(&invs)
                .find_map(|(p, inv)| Some((p, inv, inv.tensors.iter().find(|t| t.name == name)?)))
        };
        let mut sites = Vec::with_capacity(tables.sites.len());
        for s in &tables.sites {
            let (path, inv, t) = find(&s.tensor).ok_or_else(|| EngramError::MissingSite {
                name: s.tensor.clone(),
            })?;
            sites.push(Site::open(
                path,
                (inv.data_base, inv.file_len),
                t,
                (s.base_row, s.rows),
            )?);
        }
        if sites.len() != hash.sites() {
            return Err(EngramError::SiteOutOfRange {
                site: sites.len(),
                sites: hash.sites(),
            });
        }
        Ok(Engram { hash, sites })
    }

    /// Open the engram tables of the split set in `dir` (every `*.gguf` in it,
    /// in name order).
    pub fn open_dir(dir: impl AsRef<Path>) -> Result<Engram, EngramError> {
        Engram::open(shards_in(dir.as_ref())?)
    }

    /// The tables, in `layer_ids` order.
    pub fn sites(&self) -> &[Site] {
        &self.sites
    }

    /// The row derivation, with this model's own constants.
    pub fn hash(&self) -> &Hash {
        &self.hash
    }

    /// The hash and the sites, for a reader that holds them apart.
    #[must_use]
    pub fn into_parts(self) -> (Hash, Vec<Site>) {
        (self.hash, self.sites)
    }
}

/// The page faults a process or a thread has taken, major and minor.
pub use os::FaultCounts as Faults;

/// Faults this process has taken, from `getrusage(RUSAGE_SELF)`.
///
/// One syscall, no allocation — cheap enough to sample around a batch.
///
/// Read the pair together, because a prefetched read is not a major fault: the
/// advise put the folio in the page cache with its read in flight, and the
/// later touch waits on it and is counted **minor**. Major faults alone would
/// say a prefetched arm did no IO at all.
///
/// Windows keeps one count with no major and minor split: it refuses the pair,
/// and that panics by name.
pub fn faults() -> Faults {
    faults_of(os::FaultScope::Process)
}

/// The **calling thread's** fault counts right now.
///
/// This is the counter a helper-thread design needs: the process total cannot
/// say which thread paid for a fault, and the whole claim of moving the read
/// off the step thread is that the step thread stops taking them. Sample it on
/// the thread it describes — a thread cannot ask for another's. Linux only: a
/// platform without a per-thread count (macOS, Windows) refuses it, and that
/// panics by name.
pub fn faults_thread() -> Faults {
    faults_of(os::FaultScope::Thread)
}

/// The calling thread's fault counts as [`faults_thread`] reads them, or
/// `None` on a platform that counts no thread's own (macOS, Windows). A
/// refusal by the kernel panics by name.
pub fn faults_thread_where_counted() -> Option<Faults> {
    let scope = os::FaultScope::Thread;
    match os::fault_counts(scope) {
        Ok(counts) => Some(Faults {
            major: counts.major,
            minor: counts.minor,
        }),
        Err(os::OsError::Unsupported { .. }) => None,
        Err(e) => panic!("the fault counts of {scope:?} are refused: {e}"),
    }
}

fn faults_of(scope: os::FaultScope) -> Faults {
    os::fault_counts(scope)
        .unwrap_or_else(|e| panic!("the fault counts of {scope:?} are refused: {e}"))
}

#[cfg(test)]
mod tests {
    use super::{EngramError, RawTensorInfo, Site, adjacent_runs};

    std::thread_local! {
        static MADVISE_CALLS: std::cell::RefCell<Vec<(usize, usize, os::Advice)>> =
            const { std::cell::RefCell::new(Vec::new()) };
    }

    /// The advices this thread's calls gave since the last take, in order.
    pub(super) fn take_advices() -> Vec<os::Advice> {
        MADVISE_CALLS.with_borrow_mut(|calls| calls.drain(..).map(|(_, _, a)| a).collect())
    }

    /// # Safety
    /// `addr` and `len` must name whole pages inside a read-only file mapping.
    pub(super) unsafe fn recording_madvise(
        addr: *mut std::ffi::c_void,
        len: usize,
        advice: os::Advice,
    ) -> Result<(), os::OsError> {
        // SAFETY: the caller supplies whole pages in a read-only file mapping.
        let rc = unsafe { os::advise_mapped(addr, len, advice) };
        if rc.is_ok() {
            MADVISE_CALLS.with_borrow_mut(|calls| calls.push((addr as usize, len, advice)));
        }
        rc
    }

    /// Rows read past the mapping are the mapping's own bytes, repeats and
    /// disorder included; the size and range refusals are [`Site::copy_rows`]'.
    #[test]
    fn a_cached_read_is_the_mapped_rows() {
        let (row, rows, base) = (24usize, 700usize, 5usize);
        // Beside the test's binary: a build tree's file system drops a file's pages, a temporary
        // directory may be memory.
        let exe = std::env::current_exe().unwrap();
        let path = exe.with_file_name(format!("engram-cached-{}", std::process::id()));
        let bytes: Vec<u8> = (0..base + row * rows)
            .map(|i| (i * 31 % 251) as u8)
            .collect();
        std::fs::write(&path, &bytes).unwrap();
        #[cfg(target_os = "linux")]
        {
            let file = std::fs::File::open(&path).unwrap();
            file.sync_all().unwrap();
            os::fadvise_dontneed(&file, 0, 0).unwrap();
        }
        let tensor = RawTensorInfo {
            name: "blk.1.engram_embd.weight".to_string(),
            dims: vec![(row / 4) as u64, rows as u64],
            type_id: 0,
            offset: 0,
            nbytes: Some((row * rows) as u64),
        };
        let at = (base as u64, bytes.len() as u64);
        let site = Site::open(&path, at, &tensor, (0, rows as u64)).unwrap();
        let ids = [699, 0, 170, 171, 0];
        let (mut read, mut copied) = (vec![0u8; ids.len() * row], vec![0u8; ids.len() * row]);
        assert!(
            !site.read_cached(&ids, &mut read).unwrap(),
            "no page of the rows is in the cache"
        );
        site.copy_rows(&ids, &mut copied).unwrap();
        for (&id, row) in ids.iter().zip(copied.chunks_exact(row)) {
            let at = base + id as usize * row.len();
            assert_eq!(row, &bytes[at..at + row.len()], "row {id}");
        }
        let held = site.read_cached(&ids, &mut read).unwrap();
        assert_eq!(held, cfg!(target_os = "linux"), "the copy read the pages");
        if held {
            assert_eq!(read, copied);
        }
        assert!(matches!(
            site.read_cached(&[700], &mut read[..row]),
            Err(super::EngramError::RowOutOfRange { id: 700, .. })
        ));
        assert!(matches!(
            site.read_cached(&ids, &mut read[1..]),
            Err(super::EngramError::OutBufferSize { .. })
        ));
        std::fs::remove_file(&path).unwrap();
    }

    // PIN(2026-10-23): this syscall test subsumes page_runs_advise_each_requested_page_once.
    #[test]
    fn prefetch_advises_the_requested_page_runs() {
        let page = super::page_size();
        let path = std::env::temp_dir().join(format!("engram-advice-{}", std::process::id()));
        for row_bytes in [12, page, page + 12] {
            for offset in [0, 3] {
                let base = page + offset;
                let len = base + row_bytes * 32 + page;
                std::fs::File::create(&path)
                    .unwrap()
                    .set_len(len as u64)
                    .unwrap();
                let tensor = RawTensorInfo {
                    name: "blk.1.engram_embd.weight".to_string(),
                    dims: vec![(row_bytes / 4) as u64, 32],
                    type_id: 0,
                    offset: offset as u64,
                    nbytes: Some((row_bytes * 32) as u64),
                };
                let site = Site::open(&path, (page as u64, len as u64), &tensor, (0, 32)).unwrap();
                let ids = [31, 15, 2, 0, 2, 1, 8, 9];
                let mut expected = std::collections::BTreeSet::new();
                for &id in &ids {
                    let start = site.map.as_ptr() as usize + base + id as usize * row_bytes;
                    expected.extend(start / page..=(start + row_bytes - 1) / page);
                }
                let expected: Vec<_> = expected.into_iter().collect();
                for prefetch in [Site::prefetch, <Site as super::RowTable>::prefetch] {
                    MADVISE_CALLS.with_borrow_mut(Vec::clear);
                    prefetch(&site, &ids).unwrap();
                    let calls = MADVISE_CALLS.with_borrow_mut(std::mem::take);
                    assert!(
                        !calls.is_empty(),
                        "prefetch must advise the requested pages"
                    );
                    assert!(
                        calls.iter().all(|&(at, len, advice)| {
                            at.is_multiple_of(page)
                                && len > 0
                                && len.is_multiple_of(page)
                                && advice == os::Advice::WillNeed
                        }),
                        "prefetch must use WILLNEED over whole pages"
                    );
                    let actual: Vec<_> = calls
                        .iter()
                        .flat_map(|&(at, len, _)| at / page..(at + len) / page)
                        .collect();
                    assert_eq!(
                        actual, expected,
                        "prefetch must advise exactly the row pages"
                    );
                    assert!(calls.windows(2).all(|w| w[0].0 + w[0].1 < w[1].0));
                    prefetch(&site, &[]).unwrap();
                    assert!(MADVISE_CALLS.with_borrow(Vec::is_empty));
                    assert!(matches!(
                        prefetch(&site, &[0, 32]),
                        Err(EngramError::RowOutOfRange { .. })
                    ));
                    assert!(MADVISE_CALLS.with_borrow(Vec::is_empty));
                }
            }
        }
        std::fs::remove_file(&path).unwrap();
    }

    /// An eviction drops the mapping's entries and, where the platform has
    /// the call, the page cache's pages, and goes on where it has none; the
    /// next read of an evicted row is the file's bytes. Mutant: the page-cache
    /// half's refusal returned as the eviction's error fails on macOS and
    /// Windows, where the platform has no such call.
    #[test]
    fn an_eviction_goes_on_where_the_platform_keeps_its_cache_pages() {
        let page = super::page_size();
        let rows = 8usize;
        let path = std::env::temp_dir().join(format!("engram-evict-{}", std::process::id()));
        let mut bytes = vec![0u8; page + rows * page];
        for (i, b) in bytes.iter_mut().enumerate() {
            *b = (i / page) as u8;
        }
        std::fs::write(&path, &bytes).unwrap();
        let tensor = RawTensorInfo {
            name: "blk.1.engram_embd.weight".to_string(),
            dims: vec![(page / 4) as u64, rows as u64],
            type_id: 0,
            offset: 0,
            nbytes: Some((rows * page) as u64),
        };
        let site = Site::open(&path, (page as u64, bytes.len() as u64), &tensor, (0, 8)).unwrap();
        site.evict_rows(&[1, 2, 5]).expect("the rows evict");
        site.evict().expect("the table evicts");
        for id in 0..rows as u32 {
            let row = site.row(id).expect("the row reads");
            assert!(row.iter().all(|&b| b == (id + 1) as u8), "row {id}");
        }
        std::fs::remove_file(&path).unwrap();
    }

    /// A site's rows end inside the tensor that holds them: a run of rows
    /// past its last row, or one whose end passes a u64, is refused by name
    /// before anything is mapped; the run that ends at its last row opens,
    /// its row 0 at its base row.
    #[test]
    fn a_site_past_its_tensors_rows_is_refused() {
        let path = std::env::temp_dir().join(format!("engram-site-{}", std::process::id()));
        std::fs::write(&path, [0u8; 64 + 16 * 6]).unwrap();
        let t = RawTensorInfo {
            name: "per_layer_token_embd.weight".to_string(),
            dims: vec![4, 6],
            type_id: 0,
            offset: 0,
            nbytes: Some(16 * 6),
        };
        for run in [(4, 3), (7, 0), (u64::MAX, 2)] {
            match Site::open(&path, (64, 64 + 16 * 6), &t, run) {
                Err(EngramError::SiteRows { tensor_rows: 6, .. }) => {}
                other => panic!("rows {run:?} must be refused, got {:?}", other.map(|_| ())),
            }
        }
        let site = Site::open(&path, (64, 64 + 16 * 6), &t, (4, 2)).unwrap();
        assert_eq!((site.rows(), site.file_offset(0)), (2, 64 + 16 * 4));
        std::fs::remove_file(&path).unwrap();
    }

    /// A table whose start or end passes u64 is past the end of its file, named
    /// with the data base and the header's offset: an F32 [4, 1] table in an
    /// 80-byte file whose data starts at 64, at an offset that wraps the start
    /// to the last header byte, and at one that wraps the end to 8.
    #[test]
    fn a_table_whose_range_passes_u64_is_past_the_end() {
        let (data_base, len) = (64, 80);
        let path = std::env::temp_dir().join(format!("engram-wrap-{}", std::process::id()));
        std::fs::write(&path, [0u8; 80]).unwrap();
        for offset in [u64::MAX, u64::MAX - data_base - 7] {
            let t = RawTensorInfo {
                name: "blk.1.engram_embd.weight".to_string(),
                dims: vec![4, 1],
                type_id: 0,
                offset,
                nbytes: Some(16),
            };
            match Site::open(&path, (data_base, len), &t, (0, 1)) {
                Err(EngramError::PastEndOfFile { base, off, .. }) => {
                    assert_eq!((base, off), (data_base, offset));
                }
                other => panic!(
                    "offset {offset} must be past the end, got {:?}",
                    other.map(|_| ())
                ),
            }
        }
        std::fs::remove_file(&path).unwrap();
    }

    /// Runs come out sorted, without repeats, adjacent ids joined, and the
    /// last id a `u32` holds joins its neighbour without an overflow.
    #[test]
    fn adjacent_runs_sorts_dedups_and_joins() {
        assert_eq!(adjacent_runs(&[]), []);
        assert_eq!(adjacent_runs(&[5, 5]), [(5, 5)]);
        assert_eq!(adjacent_runs(&[8, 3, 0, 2]), [(0, 0), (2, 3), (8, 8)]);
        assert_eq!(
            adjacent_runs(&[u32::MAX - 1, u32::MAX]),
            [(u32::MAX - 1, u32::MAX)]
        );
    }
}
