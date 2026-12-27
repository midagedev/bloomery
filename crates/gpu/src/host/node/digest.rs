//! The digest of a tier's rows, which holds a node to node 0's model file.
//!
//! What it protects: a node that loads its tier from its own copy of the file serves whatever that
//! copy holds. The plan's rows name each tensor by its shard, type, dims and length, and the headers'
//! digest ([`super::NodeRow::header`]) holds the metadata, so what is left is the bytes: a copy
//! cut short and padded, one of another conversion with the same shapes, one a disk or a copy
//! changed. Its experts would answer with other numbers and nothing else in the protocol would
//! say so. A tier in this process reads the file the plan was made from, so it has no digest.
//!
//! The rule: a row's bytes, its spans one after another in slot order (what the upload reads:
//! [`SegmentFile::of`]), are cut into chunks of [`CHUNK`] bytes, each hashed on its own, and the
//! row's digest is the SHA-256 of the chunks' digests in order. The threads that hash them do not
//! change it. Each end hashes its own file at the same time: the node beside its upload, from the
//! pages the upload reads ([`crate::weights::Weights::load_rows_released`]), and node 0 while it
//! waits for the open ([`of_rows`]). Node 0 compares ([`same_rows`]) before the open is a tier.

use std::sync::atomic::{AtomicBool, Ordering};

use gguf::Split;
use gguf::digest::{Sha256, hex};
use model::placement::host_lock::PageDrop;
use model::placement::read_ahead::{self, Ranges};
use model::placement::{ModelTensor, Segment};

use super::{NodeRow, WHAT};
use crate::GpuError;
use crate::weights::{SegmentFile, segment_ranges};

/// The bytes one digest of a chunk covers: a run is cut into chunks of this many bytes, each hashed
/// on its own, so both ends hash a row on several threads.
pub(super) const CHUNK: usize = 16 << 20;

/// Threads that hash a row's chunks: the calling thread's cpus, so a caller pinned to one floats
/// first.
pub(super) fn workers() -> usize {
    std::thread::available_parallelism()
        .map_or(4, std::num::NonZeroUsize::get)
        .clamp(2, 8)
}

/// The SHA-256 of each [`CHUNK`] of the run `spans` make one after another, hashed on `workers`
/// threads, in chunk order.
pub(super) fn chunks(spans: &[&[u8]], workers: usize) -> Vec<[u8; 32]> {
    chunks_of(CHUNK, spans, workers)
}

/// [`chunks`] of `size` bytes each.
fn chunks_of(size: usize, spans: &[&[u8]], workers: usize) -> Vec<[u8; 32]> {
    let mut cut: Vec<Vec<&[u8]>> = Vec::new();
    let mut room = 0;
    for span in spans {
        let mut rest = *span;
        while !rest.is_empty() {
            if room == 0 {
                cut.push(Vec::new());
                room = size;
            }
            let (head, tail) = rest.split_at(rest.len().min(room));
            if let Some(chunk) = cut.last_mut() {
                chunk.push(head);
            }
            room -= head.len();
            rest = tail;
        }
    }
    let mut out = vec![[0u8; 32]; cut.len()];
    let per = cut.len().div_ceil(workers.max(1)).max(1);
    std::thread::scope(|s| {
        for (part, digests) in cut.chunks(per).zip(out.chunks_mut(per)) {
            s.spawn(move || {
                for (chunk, digest) in part.iter().zip(digests) {
                    let mut sha = Sha256::new();
                    for piece in chunk {
                        sha.update(piece);
                    }
                    *digest = sha.finish();
                }
            });
        }
    });
    out
}

/// The digest of the row whose spans' bytes are `spans`, in hex.
pub(super) fn row(spans: &[&[u8]]) -> String {
    row_of(CHUNK, spans, workers())
}

/// [`row`] over chunks of `size` bytes on `workers` threads.
fn row_of(size: usize, spans: &[&[u8]], workers: usize) -> String {
    let mut sha = Sha256::new();
    for chunk in chunks_of(size, spans, workers) {
        sha.update(&chunk);
    }
    hex(&sha.finish())
}

/// The digest of each of `rows` in `file`, in their order, for a process that does not upload them:
/// the rows after the one being hashed are read ahead of it, and with `release` each one's whole
/// pages leave the page cache once it is hashed, so the pass holds a row there and not the tier.
/// `None` where `stop` was set before the last of them: nobody waits for the answer.
pub(super) fn of_rows(
    file: &Split,
    experts: u64,
    rows: &[(&ModelTensor, &Segment)],
    release: bool,
    stop: &AtomicBool,
) -> Result<Option<Vec<String>>, GpuError> {
    let steps: Vec<Ranges> = rows
        .iter()
        .map(|&(t, seg)| segment_ranges(file, experts, t, seg))
        .collect::<Result<_, _>>()?;
    let mut pages = release.then(|| PageDrop::new(file));
    let refuse = |e: String| GpuError::plan(WHAT, e);
    let (digests, _) = read_ahead::run(file, &steps, refuse, |ahead| {
        let mut digests = Vec::with_capacity(rows.len());
        for (i, &(t, seg)) in rows.iter().enumerate() {
            if stop.load(Ordering::Relaxed) {
                return Ok(None);
            }
            ahead.begin(i).map_err(refuse)?;
            let f = SegmentFile::of(file, experts, t, seg)?;
            digests.push(row(&f.bytes));
            // The reads of this row end before its pages are released, so none puts a page back.
            ahead.retire(i);
            if let Some(pages) = pages.as_mut() {
                for (shard, at) in &steps[i] {
                    pages
                        .release(*shard, at.clone())
                        .map_err(|e| GpuError::plan(WHAT, e))?;
                }
            }
        }
        Ok(Some(digests))
    })?;
    Ok(digests)
}

/// Refuse a node whose file holds other bytes than node 0's in one of `rows`, by the row's name:
/// `ours` are node 0's digests of them and `theirs` the node's, in their order.
pub(super) fn same_rows(
    rows: &[NodeRow],
    ours: &[String],
    theirs: &[String],
) -> Result<(), GpuError> {
    if ours.len() != rows.len() || theirs.len() != rows.len() {
        return Err(GpuError::shape(
            WHAT,
            format!(
                "an open of {} rows: node 0 hashed {} and the node {}",
                rows.len(),
                ours.len(),
                theirs.len()
            ),
        ));
    }
    for ((r, ours), theirs) in rows.iter().zip(ours).zip(theirs) {
        if ours.is_empty() || ours != theirs {
            return Err(GpuError::shape(
                WHAT,
                format!(
                    "{}: the experts {:?} hold other bytes in the node's file (sha256 {theirs}) than \
                     in node 0's ({ours}): the two processes read other files",
                    r.name, r.experts
                ),
            ));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{NodeRow, row, row_of, same_rows};

    /// The chunk the test cuts at.
    const SIZE: usize = 4096;

    /// A row's digest is of its bytes alone: whatever the threads and wherever its spans are cut, a
    /// span over a chunk's edge too, it is the same; one byte changed in any chunk, the short last one
    /// included, and a byte dropped at the end each give another. Mutants: `chunks` cutting at the
    /// spans (`room` set to 0 at each); the last, short chunk left out of the digest.
    #[test]
    fn a_rows_digest_is_of_its_bytes_alone() {
        let bytes: Vec<u8> = (0..2 * SIZE + 777).map(|i| (i % 251) as u8).collect();
        let of = |spans: &[&[u8]], workers| row_of(SIZE, spans, workers);
        let want = of(&[&bytes], 1);
        let (a, rest) = bytes.split_at(SIZE - 5);
        let (b, c) = rest.split_at(SIZE + 100);
        for workers in [1, 2, 3, 8] {
            assert_eq!(of(&[&bytes], workers), want, "{workers} workers");
            assert_eq!(of(&[a, b, &[], c], workers), want, "{workers} workers, cut");
        }
        for at in [0, SIZE - 1, SIZE, 2 * SIZE, bytes.len() - 1] {
            let mut other = bytes.clone();
            other[at] ^= 1;
            assert_ne!(of(&[&other], 8), want, "byte {at} changed");
        }
        assert_ne!(of(&[&bytes[..bytes.len() - 1]], 8), want, "a byte short");
        assert_ne!(of(&[], 8), want);
    }

    /// A node whose file differs in one row is refused by that row's name; the same digests pass; a
    /// reply of other rows than the open's, and a row node 0 did not hash, are refused. Mutant:
    /// `same_rows` returning `Ok(())` at its top, which serves a changed copy.
    #[test]
    fn a_changed_row_on_the_node_is_refused_by_name() {
        let named = |name: &str| NodeRow {
            name: name.into(),
            shard: 0,
            ty: "f32".into(),
            dims: vec![2, 2, 2],
            file_bytes: 32,
            format: "f32".into(),
            experts: Some(vec![1]),
            resident_bytes: 16,
            header: String::new(),
            sha256: String::new(),
        };
        let rows = [named("blk.0.up"), named("blk.1.up")];
        let digest = |fill: u8| row(&[&[fill; 32]]);
        let ours = [digest(1), digest(2)];
        assert!(same_rows(&rows, &ours, &ours).is_ok());
        let changed = [digest(1), digest(3)];
        let e = same_rows(&rows, &ours, &changed).unwrap_err().to_string();
        assert!(
            e.contains("blk.1.up") && e.contains("hold other bytes") && !e.contains("blk.0.up"),
            "{e}"
        );
        assert!(same_rows(&rows, &ours, &ours[..1]).is_err());
        assert!(same_rows(&rows, &ours[..1], &ours).is_err());
        let unhashed = [digest(1), String::new()];
        assert!(same_rows(&rows, &unhashed, &unhashed).is_err());
    }
}
