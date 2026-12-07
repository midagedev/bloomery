//! The cache file: one container, `NAME.bcache`, for the cache entries a server saves and loads by name.
//! Pure code: no engine, no HTTP, only files.
//!
//! Little-endian throughout, written in one pass:
//!
//! | bytes | field |
//! |---|---|
//! | 9 | `BLMCACHE\0` |
//! | 4 | [`CONTAINER_VERSION`] (u32) |
//! | 4 | flags (u32), 0 |
//! | per entry, 8 | the entry's length (u64) |
//! | per entry, n | the entry: a `BLMSLOT` v2 body (`slotfile`: the ids, the image spans, the engine's state) |
//! | m | the manifest, JSON (UTF-8) |
//! | 20 | the trailer: the manifest's length (u64), its crc32 (u32), `BLMCEND\0` |
//!
//! A reader that lists a file reads the trailer and the manifest and nothing else; the manifest names every
//! entry's offset and length and holds a crc32 for each [`CHUNK`] of its bytes. A reader that restores an entry
//! checks a chunk before it passes the chunk on ([`EntryReader`]), so a broken file stops at its first bad chunk
//! by name and byte offset, before the engine has read it. An old bare `BLMSLOT` file (what `/slots` saves) is
//! read as a file of one entry ([`Contents::Bare`]).
//!
//! The manifest's identity (`Identity`) is what a load compares with the server's before any entry is read: the
//! model, the vocabulary, the state format, the slot context for equality (the engine opens a saved state only
//! into a context of the same size), and, when any entry holds an image, the image encoder (the projector's
//! digest and the two token limits). Each entry carries its `name`, its `parent` (`{name, digest}`: the parent
//! entry's own `digest`), `pinned`, `messages` (the caller's JSON, kept as given), its image spans and its own
//! `digest`, which the writer makes from the entry's chunk checksums ([`entry_digest`]).
//!
//! A write goes to a partial file in the same folder and becomes the named file in one rename that refuses an
//! existing name (unless the caller asked to overwrite), after `sync_all`, then the folder is synced. A write
//! that fails leaves no final file and removes its partial; a crash leaves a partial that [`sweep_partials`]
//! removes when its process is gone. The file is of its owner alone (mode 0600 on Linux and macOS; on Windows
//! the file takes the access list its folder passes down, `os::open_private`): it holds the
//! conversation's ids and K/V.
//!
//! Every failure is one [`CacheError`], a variant per `error.code` of the cache design; the manifest is
//! read strictly (an unknown key is corruption at this version; a newer writer raises
//! [`CONTAINER_VERSION`], which a reader refuses by name).

use std::cmp::min;
use std::fmt;
use std::fs::{self, File};
use std::io::{self, ErrorKind, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use serde_json::{Map, Value, json};
use sha2::{Digest, Sha256};

use crate::engine::StateError;
use crate::media::{Held, ImageKey, MediaSpan};
use crate::slotfile;

/// The layout above. A file of another version is refused by name, never read.
pub const CONTAINER_VERSION: u32 = 1;
/// What a cache file's name ends in; the caller's name never carries it.
pub const SUFFIX: &str = ".bcache";
/// The bytes one checksum covers: an entry's bytes are cut into chunks of this size from its first byte.
pub const CHUNK: u64 = 4 << 20;
/// How many bytes of a write go to the drive before the next window starts: each window is written out and
/// its pages dropped from the page cache.
pub const SYNC_WINDOW: u64 = 64 << 20;

const CHUNK_BYTES: usize = 4 << 20;
const MAGIC: [u8; 9] = *b"BLMCACHE\0";
const END_MARK: [u8; 8] = *b"BLMCEND\0";
const HEADER_BYTES: usize = 9 + 4 + 4;
const HEADER_LEN: u64 = HEADER_BYTES as u64;
const TRAILER_BYTES: usize = 8 + 4 + 8;
const TRAILER_LEN: u64 = TRAILER_BYTES as u64;
/// The u64 before each entry that holds its length.
const FRAME_LEN: u64 = 8;
/// The room a save keeps beyond its estimate: the larger of this and a twentieth of the estimate.
const SLACK_MIN: u64 = 1 << 30;
/// A leftover write's name ends in this; `.bloomery-<kind>-<pid>-<n>` starts it.
const PARTIAL_END: &str = "..partial";
const PARTIAL_START: &str = ".bloomery-";
/// The most bytes a reader allocates for what a file's own words size: a manifest, a bare file's span table.
/// A manifest of this size lists the chunks of tens of terabytes.
const READ_MAX: u64 = 64 << 20;
/// How many names a save tries when the partial's name is taken.
const PARTIAL_TRIES: u32 = 16;

const _: () = assert!(CHUNK_BYTES as u64 == CHUNK);

fn len64(n: usize) -> u64 {
    u64::try_from(n).expect("a length fits u64")
}

/// Seconds since the Unix epoch now: the `created_unix` a caller passes to [`SaveOptions`].
#[must_use]
pub fn unix_now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
}

// ------------------------------------------------------------------ errors

/// Why a path was refused although its name was fine.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum Escape {
    /// A symbolic link, which a cache root never follows.
    #[error("is a symbolic link, which the cache folder does not follow")]
    Symlink,
    /// Not a regular file (a folder, a pipe, a device).
    #[error("is not a regular file")]
    NotRegular,
}

/// What is wrong with the bytes of a file ([`CacheError::Corrupt`]).
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum Defect {
    /// The file holds fewer bytes than a header and a trailer.
    #[error("the file is shorter than a cache file's header and trailer")]
    TooShort,
    /// Neither a cache file's nor a slot file's first bytes.
    #[error("not a cache file: its first bytes are neither BLMCACHE nor BLMSLOT")]
    Magic,
    /// The header's flags word is not 0.
    #[error("header flags {0:#x}; this reader knows none")]
    Flags(u32),
    /// The file ends in no trailer: it is cut, or it is no cache file.
    #[error("the trailer's end mark is missing: the file is cut short")]
    TrailerMark,
    /// The trailer names a manifest the file has no room for, or one past what a reader allocates.
    #[error("the trailer names a manifest of {len} bytes; at most {room} fit")]
    ManifestLength { len: u64, room: u64 },
    /// The manifest's bytes do not match the crc32 the trailer holds.
    #[error("manifest crc32 {computed:08x}; the trailer holds {stored:08x}")]
    ManifestCrc { stored: u32, computed: u32 },
    /// The manifest is not JSON of the layout, or it names what the file cannot hold.
    #[error("manifest: {0}")]
    Manifest(String),
    /// An entry's place does not follow from the ones before it, or its chunks do not fit its length.
    #[error("entry layout: {0}")]
    Frame(String),
    /// A chunk's bytes do not match the crc32 the manifest holds.
    #[error("chunk crc32 {computed:08x}; the manifest holds {stored:08x}")]
    ChunkCrc { stored: u32, computed: u32 },
    /// The file ends before the bytes its layout names.
    #[error("the file ends before the bytes its layout names")]
    Truncated,
    /// The entry's own header (ids, image spans) is not what the manifest says of it.
    #[error("entry header: {0}")]
    EntryHeader(String),
}

/// One field a file's model and this server's model disagree on.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Diff {
    pub field: &'static str,
    /// The file's value.
    pub file: String,
    /// The server's value.
    pub server: String,
}

/// Why a cache file could not be read or written: one variant per `error.code`, with what the caller needs to
/// name it.
#[derive(Debug, thiserror::Error)]
pub enum CacheError {
    /// `cache_invalid_name`: the name is no one plain path component.
    #[error("cache name {name:?} is refused: it {reason}")]
    InvalidName { name: String, reason: &'static str },
    /// `cache_path_escape`: the path is a link or no file.
    #[error("{}: {why}", .path.display())]
    PathEscape { path: PathBuf, why: Escape },
    /// `cache_not_found`: no such file (or entry).
    #[error("{what} not found")]
    NotFound { what: String },
    /// `cache_exists`: the name is taken and the save did not ask to overwrite.
    #[error("a cache file named {file_name:?} exists already")]
    Exists { file_name: String },
    /// `cache_version`: the file's container version is not this reader's.
    #[error("cache file version {file}; this server reads version {supported}")]
    Version { file: u32, supported: u32 },
    /// `cache_corrupt`: the bytes are not a cache file: where, which entry and chunk, and what.
    #[error("cache file corrupt at byte {offset}{}: {defect}", place(.entry, .chunk))]
    Corrupt {
        offset: u64,
        entry: Option<usize>,
        chunk: Option<u64>,
        defect: Defect,
    },
    /// `cache_disk_full`: the folder's drive has less room than the save needs.
    #[error("{}: {free} bytes free; this save needs {needed}", .dir.display())]
    DiskFull {
        dir: PathBuf,
        needed: u64,
        free: u64,
    },
    /// `cache_identity_mismatch`: the file's model is not the server's, in every field named.
    #[error("the file's model differs from this server's: {}", show_diffs(.differs))]
    IdentityMismatch { differs: Vec<Diff> },
    /// `cache_over_ctx`: the entry holds more positions than a slot's context.
    #[error("the entry holds {tokens} positions; a slot's context holds {slot_ctx}")]
    OverCtx { tokens: u64, slot_ctx: u64 },
    /// `cache_io`: the drive or the system refused a call (no code of the design: a call that is none of the
    /// above).
    #[error("{op} {}: {source}", .path.display())]
    Io {
        op: &'static str,
        path: PathBuf,
        #[source]
        source: io::Error,
    },
}

/// ` entry 2, chunk 5` for the entry and chunk a corruption names, else nothing.
fn place(entry: &Option<usize>, chunk: &Option<u64>) -> String {
    let mut s = String::new();
    if let Some(e) = entry {
        s.push_str(&format!(" (entry {e}"));
        if let Some(c) = chunk {
            s.push_str(&format!(", chunk {c}"));
        }
        s.push(')');
    }
    s
}

fn show_diffs(differs: &[Diff]) -> String {
    differs
        .iter()
        .map(|d| format!("{} (file {:?}, server {:?})", d.field, d.file, d.server))
        .collect::<Vec<_>>()
        .join(", ")
}

impl CacheError {
    /// The `error.code` a response names this error by.
    #[must_use]
    pub fn code(&self) -> &'static str {
        match self {
            CacheError::InvalidName { .. } => "cache_invalid_name",
            CacheError::PathEscape { .. } => "cache_path_escape",
            CacheError::NotFound { .. } => "cache_not_found",
            CacheError::Exists { .. } => "cache_exists",
            CacheError::Version { .. } => "cache_version",
            CacheError::Corrupt { .. } => "cache_corrupt",
            CacheError::DiskFull { .. } => "cache_disk_full",
            CacheError::IdentityMismatch { .. } => "cache_identity_mismatch",
            CacheError::OverCtx { .. } => "cache_over_ctx",
            CacheError::Io { .. } => "cache_io",
        }
    }

    /// The error an I/O error of a [`EntryReader`] or an [`EntryWriter`] carries, else the I/O error as
    /// [`CacheError::Io`] of `op` on `path`. A reader and a writer return their failures as `io::Error`s
    /// because the engine's calls take `Read` and `Write`; this gets the named error back out.
    #[must_use]
    pub fn from_io(op: &'static str, path: &Path, e: io::Error) -> CacheError {
        e.downcast::<CacheError>()
            .unwrap_or_else(|source| CacheError::Io {
                op,
                path: path.to_owned(),
                source,
            })
    }

    /// This error as an `io::Error` the engine's `Read` and `Write` calls can return and
    /// [`CacheError::from_io`] reads back.
    fn into_io(self) -> io::Error {
        let kind = match &self {
            CacheError::Io { source, .. } => source.kind(),
            CacheError::DiskFull { .. } => ErrorKind::StorageFull,
            CacheError::Corrupt { .. } | CacheError::Version { .. } => ErrorKind::InvalidData,
            _ => ErrorKind::Other,
        };
        io::Error::new(kind, self)
    }
}

fn io_err(op: &'static str, path: &Path) -> impl FnOnce(io::Error) -> CacheError {
    move |source| CacheError::Io {
        op,
        path: path.to_owned(),
        source,
    }
}

/// The platform's refusal as the `io::Error` the rest of the module carries.
fn os_to_io(e: os::OsError) -> io::Error {
    match e {
        os::OsError::Io(source) => source,
        unsupported @ os::OsError::Unsupported { .. } => {
            io::Error::new(ErrorKind::Unsupported, unsupported.to_string())
        }
    }
}

fn os_err(op: &'static str, path: &Path) -> impl FnOnce(os::OsError) -> CacheError {
    move |e| CacheError::Io {
        op,
        path: path.to_owned(),
        source: os_to_io(e),
    }
}

fn corrupt(offset: u64, entry: Option<usize>, chunk: Option<u64>, defect: Defect) -> CacheError {
    CacheError::Corrupt {
        offset,
        entry,
        chunk,
        defect,
    }
}

// --------------------------------------------------------------- identity

/// The image encoder an entry's image rows came from. A saved image is its key (a hash of the picture's
/// bytes) and the rows the encoder made of it: the key knows neither the encoder's weights nor the token limits
/// that sized the image's span, so a file that holds an image is only its writer's encoder's.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Encoder {
    /// [`model_digest`] of the vision projector's file.
    pub mmproj_digest: String,
    /// The fewest tokens an image takes (`--image-min-tokens`).
    pub image_min_tokens: u64,
    /// The most tokens an image takes (`--image-max-tokens`).
    pub image_max_tokens: u64,
}

impl Encoder {
    fn show(&self) -> String {
        format!(
            "{} ({}..{} tokens)",
            self.mmproj_digest, self.image_min_tokens, self.image_max_tokens
        )
    }
}

/// What a cache file belongs to, written in its manifest and compared with the server's before any entry is
/// read.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Identity {
    /// The model family (`qwen38`).
    pub family: String,
    /// The architecture's name.
    pub arch: String,
    /// The quantization of the file the weights came from.
    pub quant: String,
    /// The vocabulary the ids are of.
    pub n_vocab: u64,
    /// [`model_digest`] of the model file's shards. Paths and times are no part of an identity.
    pub digest: String,
    /// The bytes of each shard. Shown, not compared: the digest holds them.
    pub shards: Vec<u64>,
    /// The context of the server's slots (`--ctx-size`), compared for equality: the engine opens a saved state
    /// only into a context of the same size (`gpu` `checkpoint/saved.rs`), so a file of another context is
    /// refused, never fitted.
    pub ctx: u64,
    /// The image encoder. Required when an entry holds an image ([`Manifest::has_media`]); then it is
    /// compared in all three fields, else it is not compared. A server with no projector has none.
    pub encoder: Option<Encoder>,
    /// The engine's state byte format (a tag and a version): other bytes are no state of this engine.
    pub state_format: String,
}

const NONE: &str = "(none)";

impl Identity {
    /// The fields in which this file identity differs from `server`'s, in the order family, arch, quant,
    /// n_vocab, state_format, digest, ctx, then the encoder's; empty when they agree. `media` is whether any
    /// entry of the file holds an image: then the file must name its encoder ([`Encoder`]) and the server's
    /// must be the same in `mmproj`, `image_min_tokens` and `image_max_tokens` (a file that names none never
    /// loads: one `encoder` difference, whatever the server has), else the encoder is no part of the
    /// comparison. The writer's build is no identity, recorded only.
    #[must_use]
    pub fn differs(&self, server: &Identity, media: bool) -> Vec<Diff> {
        let mut diffs = Vec::new();
        let mut cmp = |field: &'static str, file: &str, server: &str| {
            if file != server {
                diffs.push(Diff {
                    field,
                    file: file.to_owned(),
                    server: server.to_owned(),
                });
            }
        };
        cmp("family", &self.family, &server.family);
        cmp("arch", &self.arch, &server.arch);
        cmp("quant", &self.quant, &server.quant);
        cmp(
            "n_vocab",
            &self.n_vocab.to_string(),
            &server.n_vocab.to_string(),
        );
        cmp("state_format", &self.state_format, &server.state_format);
        cmp("digest", &self.digest, &server.digest);
        cmp("ctx", &self.ctx.to_string(), &server.ctx.to_string());
        if media {
            match (&self.encoder, &server.encoder) {
                (Some(f), Some(s)) => {
                    cmp("mmproj", &f.mmproj_digest, &s.mmproj_digest);
                    cmp(
                        "image_min_tokens",
                        &f.image_min_tokens.to_string(),
                        &s.image_min_tokens.to_string(),
                    );
                    cmp(
                        "image_max_tokens",
                        &f.image_max_tokens.to_string(),
                        &s.image_max_tokens.to_string(),
                    );
                }
                (None, server) => diffs.push(no_encoder(server.as_ref())),
                (Some(file), None) => diffs.push(Diff {
                    field: "encoder",
                    file: file.show(),
                    server: NONE.to_owned(),
                }),
            }
        }
        diffs
    }
}

/// The difference of a file that holds an image and names no encoder, against `server`'s.
fn no_encoder(server: Option<&Encoder>) -> Diff {
    Diff {
        field: "encoder",
        file: format!("{NONE}, though an entry holds an image"),
        server: server.map_or_else(|| NONE.to_owned(), Encoder::show),
    }
}

/// Who wrote a file: recorded, never a ground to refuse it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Build {
    pub version: String,
    pub git: String,
}

/// What [`model_digest`] read: the digest and the shards' sizes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelDigest {
    /// `sha256:` and 64 hex digits.
    pub digest: String,
    pub shard_bytes: Vec<u64>,
}

const DIGEST_HEAD: u64 = 1 << 20;
const DIGEST_SAMPLES: u64 = 16;
const DIGEST_SAMPLE_BYTES: u64 = 64 << 10;

/// The digest of a model file's shards, a few MiB read: sha256 over a domain tag, the first shard's first
/// 1 MiB, 16 samples of 64 KiB spread evenly over the first shard (the first at its start, the last at its
/// end), the shard count and each shard's size. A model file is hundreds of GB, so it is sampled, not hashed
/// whole. A path and a time are not in it: a copy of the files has the same digest.
///
/// # Errors
/// A [`CacheError::Io`] for no shard, or a shard that cannot be read.
pub fn model_digest<P: AsRef<Path>>(shards: &[P]) -> Result<ModelDigest, CacheError> {
    let Some(first) = shards.first() else {
        return Err(CacheError::Io {
            op: "model digest",
            path: PathBuf::new(),
            source: io::Error::new(ErrorKind::InvalidInput, "a model has no shard"),
        });
    };
    let sizes = shards
        .iter()
        .map(|p| {
            let p = p.as_ref();
            fs::metadata(p)
                .map(|m| m.len())
                .map_err(io_err("stat shard", p))
        })
        .collect::<Result<Vec<_>, _>>()?;
    let first = first.as_ref();
    let len = sizes[0];
    let mut file = File::open(first).map_err(io_err("open shard", first))?;
    let mut sha = Sha256::new();
    sha.update(b"bloomery-model-digest-v1");
    let mut take = |at: u64, want: u64| -> Result<(), CacheError> {
        let n = usize::try_from(min(want, len.saturating_sub(at))).expect("a sample fits usize");
        let mut buf = vec![0u8; n];
        file.seek(SeekFrom::Start(at))
            .and_then(|_| file.read_exact(&mut buf))
            .map_err(io_err("read shard", first))?;
        sha.update(&buf);
        Ok(())
    };
    take(0, DIGEST_HEAD)?;
    for i in 0..DIGEST_SAMPLES {
        let span = len.saturating_sub(DIGEST_SAMPLE_BYTES);
        take(
            span / (DIGEST_SAMPLES - 1) * i
                + span % (DIGEST_SAMPLES - 1) * i / (DIGEST_SAMPLES - 1),
            DIGEST_SAMPLE_BYTES,
        )?;
    }
    sha.update(len64(sizes.len()).to_le_bytes());
    for s in &sizes {
        sha.update(s.to_le_bytes());
    }
    Ok(ModelDigest {
        digest: format!("sha256:{}", hex(&sha.finalize())),
        shard_bytes: sizes,
    })
}

const HEX: &[u8; 16] = b"0123456789abcdef";

fn hex(bytes: &[u8]) -> String {
    let mut s = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        s.push(char::from(HEX[usize::from(b >> 4)]));
        s.push(char::from(HEX[usize::from(b & 15)]));
    }
    s
}

fn unhex_key(s: &str) -> Option<[u8; 32]> {
    let digits = s
        .chars()
        .map(|c| c.to_digit(16).and_then(|d| u8::try_from(d).ok()))
        .collect::<Option<Vec<u8>>>()?;
    if digits.len() != 64 {
        return None;
    }
    let mut key = [0u8; 32];
    let (pairs, _) = digits.as_chunks::<2>();
    for (slot, [hi, lo]) in key.iter_mut().zip(pairs) {
        *slot = hi << 4 | lo;
    }
    Some(key)
}

// --------------------------------------------------------------- manifest

/// What an entry is: a slot's sequence (the slot's index) or a prompt-cache state.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EntryKind {
    Slot(u64),
    Prompt,
}

/// The entry another was forked from: its name, and the digest of its state, so a parent that was renamed
/// is still the one the child came from.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Parent {
    pub name: String,
    /// The parent entry's [`Entry::digest`], as the caller read it: opaque here, written and returned as given.
    pub digest: String,
}

/// What a caller says of an entry it writes. Everything but `kind` is written as given and never read by
/// this module.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EntrySpec {
    pub kind: EntryKind,
    /// The user's name for the entry.
    pub name: Option<String>,
    /// The entry this one was forked from.
    pub parent: Option<Parent>,
    /// Whether the entry is exempt from eviction and expiry where it is loaded.
    pub pinned: bool,
    /// The messages the entry's prompt was made from, as the caller's JSON: kept as it is, number for number
    /// and key for key, never interpreted.
    pub messages: Option<Value>,
}

impl EntrySpec {
    /// An entry of `kind` with no name, parent or messages, not pinned.
    #[must_use]
    pub fn new(kind: EntryKind) -> EntrySpec {
        EntrySpec {
            kind,
            name: None,
            parent: None,
            pinned: false,
            messages: None,
        }
    }
}

/// One entry as the manifest lists it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Entry {
    pub kind: EntryKind,
    /// The positions the entry holds (its ids).
    pub tokens: u64,
    /// The file offset of its first byte, past its length word.
    pub off: u64,
    /// Its bytes: the `BLMSLOT` v2 body.
    pub len: u64,
    /// The image spans among its ids.
    pub media: Vec<MediaSpan>,
    pub name: Option<String>,
    pub parent: Option<Parent>,
    pub pinned: bool,
    pub messages: Option<Value>,
    /// The crc32 of each [`CHUNK`] of its bytes, the last chunk the short one.
    pub chunk_crc32: Vec<u32>,
    /// The entry's own digest, made by the writer at the end of the entry ([`entry_digest`]) from what it
    /// already holds, so it costs no pass over the bytes. The same bytes under the same ids and image keys
    /// have the same digest in any file, at any offset and under any name; a child's [`Parent::digest`] is
    /// its parent's.
    pub digest: String,
}

/// The digest of an entry: `sha256:` and the hex of the sha256 over, in order, a domain tag, the entry's
/// positions (u64), its byte length (u64), the number of its chunks (u64) and each chunk's crc32 (u32), the
/// number of its image spans (u64) and each span's 32-byte key; all little-endian. The chunk checksums
/// stand for the bytes (the ids, the image spans and the engine's state), so a flipped byte changes it.
#[must_use]
pub fn entry_digest(tokens: u64, len: u64, chunk_crc32: &[u32], media: &[MediaSpan]) -> String {
    let mut sha = Sha256::new();
    sha.update(b"bloomery cache entry v1\0");
    sha.update(tokens.to_le_bytes());
    sha.update(len.to_le_bytes());
    sha.update(len64(chunk_crc32.len()).to_le_bytes());
    for crc in chunk_crc32 {
        sha.update(crc.to_le_bytes());
    }
    sha.update(len64(media.len()).to_le_bytes());
    for span in media {
        sha.update(span.key.0);
    }
    format!("sha256:{}", hex(&sha.finalize()))
}

impl Entry {
    /// `Ok` when the entry's positions fit a slot of `slot_ctx`, else [`CacheError::OverCtx`].
    ///
    /// # Errors
    /// [`CacheError::OverCtx`] when they do not.
    pub fn check_ctx(&self, slot_ctx: u64) -> Result<(), CacheError> {
        if self.tokens > slot_ctx {
            return Err(CacheError::OverCtx {
                tokens: self.tokens,
                slot_ctx,
            });
        }
        Ok(())
    }
}

/// The manifest of a container: everything a listing shows and every check a load makes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Manifest {
    pub created_unix: u64,
    pub build: Build,
    pub identity: Identity,
    pub entries: Vec<Entry>,
}

impl Manifest {
    /// Whether any entry holds an image, which the identity check then needs the encoder for.
    #[must_use]
    pub fn has_media(&self) -> bool {
        self.entries.iter().any(|e| !e.media.is_empty())
    }

    /// `Ok` when the file's model is `server`'s.
    ///
    /// # Errors
    /// [`CacheError::IdentityMismatch`] naming every field that differs ([`Identity::differs`]).
    pub fn check_identity(&self, server: &Identity) -> Result<(), CacheError> {
        let differs = self.identity.differs(server, self.has_media());
        if differs.is_empty() {
            Ok(())
        } else {
            Err(CacheError::IdentityMismatch { differs })
        }
    }

    fn to_json(&self) -> Value {
        let id = &self.identity;
        let mut model = json!({
            "family": id.family,
            "arch": id.arch,
            "quant": id.quant,
            "n_vocab": id.n_vocab,
            "digest": id.digest,
            "shards": id.shards,
        });
        if let Some(e) = &id.encoder {
            model["encoder"] = json!({
                "mmproj_digest": e.mmproj_digest,
                "image_min_tokens": e.image_min_tokens,
                "image_max_tokens": e.image_max_tokens,
            });
        }
        json!({
            "version": CONTAINER_VERSION,
            "created_unix": self.created_unix,
            "build": { "version": self.build.version, "git": self.build.git },
            "model": model,
            "server": { "ctx": id.ctx },
            "state_format": id.state_format,
            "entries": self.entries.iter().map(Entry::to_json).collect::<Vec<_>>(),
        })
    }
}

impl Entry {
    fn to_json(&self) -> Value {
        let (kind, slot) = match self.kind {
            EntryKind::Slot(i) => ("slot", json!(i)),
            EntryKind::Prompt => ("prompt", Value::Null),
        };
        let mut e = json!({
            "kind": kind,
            "slot": slot,
            "tokens": self.tokens,
            "off": self.off,
            "len": self.len,
            "media": self.media.iter().map(|s| json!({
                "at": s.at,
                "len": s.len,
                "key": hex(&s.key.0),
            })).collect::<Vec<_>>(),
            "chunk_crc32": self.chunk_crc32,
            "digest": self.digest,
        });
        e["pinned"] = json!(self.pinned);
        if let Some(n) = &self.name {
            e["name"] = json!(n);
        }
        if let Some(p) = &self.parent {
            e["parent"] = json!({ "name": p.name, "digest": p.digest });
        }
        if let Some(m) = &self.messages {
            e["messages"] = m.clone();
        }
        e
    }
}

/// A JSON object read key by key: what is taken is gone, and `done` refuses what is left.
struct Obj {
    map: Map<String, Value>,
    at: String,
}

impl Obj {
    fn new(v: Value, at: &str) -> Result<Obj, String> {
        match v {
            Value::Object(map) => Ok(Obj {
                map,
                at: at.to_owned(),
            }),
            _ => Err(match at.trim_end_matches('.') {
                "" => "the manifest: expected an object".to_owned(),
                at => format!("{at}: expected an object"),
            }),
        }
    }

    fn key(&self, k: &str) -> String {
        format!("{}{k}", self.at)
    }

    fn take(&mut self, k: &str) -> Result<Value, String> {
        self.map
            .remove(k)
            .ok_or_else(|| format!("{}: missing", self.key(k)))
    }

    fn u64(&mut self, k: &str) -> Result<u64, String> {
        let v = self.take(k)?;
        v.as_u64()
            .ok_or_else(|| format!("{}: expected an unsigned integer", self.key(k)))
    }

    fn string(&mut self, k: &str) -> Result<String, String> {
        match self.take(k)? {
            Value::String(s) => Ok(s),
            _ => Err(format!("{}: expected a string", self.key(k))),
        }
    }

    fn opt_string(&mut self, k: &str) -> Result<Option<String>, String> {
        match self.map.remove(k) {
            None => Ok(None),
            Some(Value::String(s)) => Ok(Some(s)),
            Some(_) => Err(format!("{}: expected a string", self.key(k))),
        }
    }

    fn opt_object(&mut self, k: &str) -> Result<Option<Obj>, String> {
        match self.map.remove(k) {
            None => Ok(None),
            Some(v) => Obj::new(v, &format!("{}.", self.key(k))).map(Some),
        }
    }

    fn boolean(&mut self, k: &str) -> Result<bool, String> {
        match self.take(k)? {
            Value::Bool(b) => Ok(b),
            _ => Err(format!("{}: expected true or false", self.key(k))),
        }
    }

    fn object(&mut self, k: &str) -> Result<Obj, String> {
        let v = self.take(k)?;
        Obj::new(v, &format!("{}.", self.key(k)))
    }

    fn array(&mut self, k: &str) -> Result<Vec<Value>, String> {
        match self.take(k)? {
            Value::Array(a) => Ok(a),
            _ => Err(format!("{}: expected an array", self.key(k))),
        }
    }

    fn done(self) -> Result<(), String> {
        match self.map.keys().next() {
            None => Ok(()),
            Some(k) => Err(format!(
                "{}: unknown key (a newer writer's keys come with a newer container version, \
                 which this reader refuses by name)",
                self.key(k)
            )),
        }
    }
}

/// Why a manifest's bytes are no manifest: another version, or a defect.
enum Unreadable {
    Version(u32),
    Bad(String),
}

impl From<String> for Unreadable {
    fn from(s: String) -> Unreadable {
        Unreadable::Bad(s)
    }
}

fn parse_manifest(bytes: &[u8]) -> Result<Manifest, Unreadable> {
    let value: Value = serde_json::from_slice(bytes).map_err(|e| Unreadable::Bad(e.to_string()))?;
    let mut o = Obj::new(value, "")?;
    let version = o.u64("version")?;
    if version != u64::from(CONTAINER_VERSION) {
        return Err(Unreadable::Version(u32::try_from(version).map_err(
            |_| Unreadable::Bad(format!("version {version} passes u32")),
        )?));
    }
    let created_unix = o.u64("created_unix")?;
    let mut b = o.object("build")?;
    let build = Build {
        version: b.string("version")?,
        git: b.string("git")?,
    };
    b.done()?;
    let mut m = o.object("model")?;
    let (family, arch, quant) = (m.string("family")?, m.string("arch")?, m.string("quant")?);
    let n_vocab = m.u64("n_vocab")?;
    let digest = m.string("digest")?;
    let shards = m
        .array("shards")?
        .iter()
        .map(|v| {
            v.as_u64()
                .ok_or_else(|| "model.shards: expected unsigned integers".to_owned())
        })
        .collect::<Result<Vec<_>, _>>()?;
    let encoder = match m.opt_object("encoder")? {
        None => None,
        Some(mut e) => {
            let encoder = Encoder {
                mmproj_digest: e.string("mmproj_digest")?,
                image_min_tokens: e.u64("image_min_tokens")?,
                image_max_tokens: e.u64("image_max_tokens")?,
            };
            e.done()?;
            Some(encoder)
        }
    };
    m.done()?;
    let mut s = o.object("server")?;
    let ctx = s.u64("ctx")?;
    s.done()?;
    let state_format = o.string("state_format")?;
    let entries = o
        .array("entries")?
        .into_iter()
        .enumerate()
        .map(|(i, v)| parse_entry(v, i))
        .collect::<Result<Vec<_>, _>>()?;
    o.done()?;
    Ok(Manifest {
        created_unix,
        build,
        identity: Identity {
            family,
            arch,
            quant,
            n_vocab,
            digest,
            shards,
            ctx,
            encoder,
            state_format,
        },
        entries,
    })
}

fn parse_entry(v: Value, i: usize) -> Result<Entry, String> {
    let mut o = Obj::new(v, &format!("entries[{i}]."))?;
    let kind = match o.string("kind")?.as_str() {
        "slot" => EntryKind::Slot(o.u64("slot")?),
        "prompt" => match o.take("slot")? {
            Value::Null => EntryKind::Prompt,
            _ => return Err(format!("{}: a prompt entry holds no slot", o.key("slot"))),
        },
        other => {
            return Err(format!(
                "{}: {other:?} is neither \"slot\" nor \"prompt\"",
                o.key("kind")
            ));
        }
    };
    let (tokens, off, len) = (o.u64("tokens")?, o.u64("off")?, o.u64("len")?);
    let mut media = Vec::new();
    for (j, s) in o.array("media")?.into_iter().enumerate() {
        let mut s = Obj::new(s, &format!("entries[{i}].media[{j}]."))?;
        let fit =
            |v: u64, key: String| usize::try_from(v).map_err(|_| format!("{key}: passes usize"));
        let (at, n) = (s.u64("at")?, s.u64("len")?);
        let key = s.string("key")?;
        let key =
            unhex_key(&key).ok_or_else(|| format!("{}: expected 64 hex digits", s.key("key")))?;
        media.push(MediaSpan {
            at: fit(at, s.key("at"))?,
            len: fit(n, s.key("len"))?,
            key: ImageKey(key),
        });
        s.done()?;
    }
    let chunk_crc32 = o
        .array("chunk_crc32")?
        .iter()
        .map(|c| {
            c.as_u64()
                .and_then(|c| u32::try_from(c).ok())
                .ok_or_else(|| format!("entries[{i}].chunk_crc32: expected 32-bit integers"))
        })
        .collect::<Result<Vec<_>, _>>()?;
    let digest = o.string("digest")?;
    let pinned = o.boolean("pinned")?;
    let name = o.opt_string("name")?;
    let parent = match o.opt_object("parent")? {
        None => None,
        Some(mut p) => {
            let parent = Parent {
                name: p.string("name")?,
                digest: p.string("digest")?,
            };
            p.done()?;
            Some(parent)
        }
    };
    let messages = o.map.remove("messages");
    o.done()?;
    Ok(Entry {
        kind,
        tokens,
        off,
        len,
        media,
        name,
        parent,
        pinned,
        messages,
        chunk_crc32,
        digest,
    })
}

/// The chunks of `len` bytes.
fn chunks_of(len: u64) -> u64 {
    len.div_ceil(CHUNK)
}

/// Checks that the entries follow the header and one another and end where the manifest starts, and that each
/// has one crc32 for each of its chunks.
fn check_layout(m: &Manifest, manifest_start: u64) -> Result<(), CacheError> {
    let mut at = HEADER_LEN;
    for (i, e) in m.entries.iter().enumerate() {
        let bad = |defect: String| corrupt(at, Some(i), None, Defect::Frame(defect));
        if e.off != at + FRAME_LEN {
            return Err(bad(format!(
                "starts at byte {}; the entry before it ends at {at}, and a length word comes first",
                e.off
            )));
        }
        let end = e
            .off
            .checked_add(e.len)
            .filter(|&end| end <= manifest_start)
            .ok_or_else(|| {
                bad(format!(
                    "{} bytes from byte {} pass the manifest at {manifest_start}",
                    e.len, e.off
                ))
            })?;
        if len64(e.chunk_crc32.len()) != chunks_of(e.len) {
            return Err(bad(format!(
                "{} bytes are {} chunks; the manifest holds {} checksums",
                e.len,
                chunks_of(e.len),
                e.chunk_crc32.len()
            )));
        }
        at = end;
    }
    if at != manifest_start {
        return Err(corrupt(
            at,
            None,
            None,
            Defect::Frame(format!(
                "{} bytes lie between the last entry and the manifest",
                manifest_start.saturating_sub(at)
            )),
        ));
    }
    Ok(())
}

// ---------------------------------------------------------------- listing

/// An old bare `BLMSLOT` file, as a listing shows it: one entry, no model's identity but its vocabulary, no
/// checksums.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Bare {
    /// The slot file's own version (1 or 2).
    pub slot_version: u32,
    pub n_vocab: u64,
    pub tokens: u64,
    pub media: Vec<MediaSpan>,
}

/// What a cache file holds.
#[derive(Debug, Clone, PartialEq, Eq)]
#[allow(
    clippy::large_enum_variant,
    reason = "a listing is held for the length of a request, one at a time; boxing the manifest buys nothing there"
)]
pub enum Contents {
    Container(Manifest),
    Bare(Bare),
}

/// What listing a file reads: its trailer and manifest (a bare slot file: its header).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Listing {
    pub file_len: u64,
    pub contents: Contents,
}

impl Listing {
    /// How many entries the file holds.
    #[must_use]
    pub fn entry_count(&self) -> usize {
        match &self.contents {
            Contents::Container(m) => m.entries.len(),
            Contents::Bare(_) => 1,
        }
    }

    /// The positions of each entry.
    #[must_use]
    pub fn tokens(&self) -> Vec<u64> {
        match &self.contents {
            Contents::Container(m) => m.entries.iter().map(|e| e.tokens).collect(),
            Contents::Bare(b) => vec![b.tokens],
        }
    }

    /// `Ok` when the file's model is `server`'s; a bare slot file knows its vocabulary alone, so that is all
    /// that is compared (the engine's own check of its state is the rest).
    ///
    /// # Errors
    /// [`CacheError::IdentityMismatch`].
    pub fn check_identity(&self, server: &Identity) -> Result<(), CacheError> {
        match &self.contents {
            Contents::Container(m) => m.check_identity(server),
            Contents::Bare(b) if b.n_vocab == server.n_vocab => Ok(()),
            Contents::Bare(b) => Err(CacheError::IdentityMismatch {
                differs: vec![Diff {
                    field: "n_vocab",
                    file: b.n_vocab.to_string(),
                    server: server.n_vocab.to_string(),
                }],
            }),
        }
    }
}

fn read_exact_at(file: &mut File, path: &Path, at: u64, buf: &mut [u8]) -> Result<(), CacheError> {
    file.seek(SeekFrom::Start(at))
        .map_err(io_err("seek", path))?;
    file.read_exact(buf).map_err(|e| {
        if e.kind() == ErrorKind::UnexpectedEof {
            corrupt(at, None, None, Defect::Truncated)
        } else {
            io_err("read", path)(e)
        }
    })
}

fn u32_at(b: &[u8], at: usize) -> u32 {
    u32::from_le_bytes(b[at..at + 4].try_into().expect("four bytes"))
}

fn u64_at(b: &[u8], at: usize) -> u64 {
    u64::from_le_bytes(b[at..at + 8].try_into().expect("eight bytes"))
}

fn read_listing(file: &mut File, path: &Path) -> Result<Listing, CacheError> {
    let len = file.metadata().map_err(io_err("stat", path))?.len();
    if len >= TRAILER_LEN {
        let mut t = [0u8; TRAILER_BYTES];
        read_exact_at(file, path, len - TRAILER_LEN, &mut t)?;
        if t[12..] == END_MARK {
            let m = read_manifest(file, path, len, &t)?;
            return Ok(Listing {
                file_len: len,
                contents: Contents::Container(m),
            });
        }
    }
    // No trailer: an old bare slot file, or a container cut short.
    let mut head = [0u8; MAGIC.len()];
    let n = usize::try_from(min(len, len64(head.len()))).expect("a head fits usize");
    read_exact_at(file, path, 0, &mut head[..n])?;
    if n >= slotfile::MAGIC.len() && head[..slotfile::MAGIC.len()] == slotfile::MAGIC {
        return Ok(Listing {
            file_len: len,
            contents: Contents::Bare(read_bare(file, path, len)?),
        });
    }
    Err(if n == MAGIC.len() && head == MAGIC {
        corrupt(
            len.saturating_sub(TRAILER_LEN),
            None,
            None,
            Defect::TrailerMark,
        )
    } else if len < HEADER_LEN + TRAILER_LEN {
        corrupt(len, None, None, Defect::TooShort)
    } else {
        corrupt(0, None, None, Defect::Magic)
    })
}

fn read_manifest(
    file: &mut File,
    path: &Path,
    len: u64,
    trailer: &[u8; TRAILER_BYTES],
) -> Result<Manifest, CacheError> {
    let at_trailer = len - TRAILER_LEN;
    let Some(room) = at_trailer.checked_sub(HEADER_LEN) else {
        return Err(corrupt(len, None, None, Defect::TooShort));
    };
    let (mlen, stored) = (u64_at(trailer, 0), u32_at(trailer, 8));
    let room = min(room, READ_MAX);
    if mlen > room {
        return Err(corrupt(
            at_trailer,
            None,
            None,
            Defect::ManifestLength { len: mlen, room },
        ));
    }
    let start = at_trailer - mlen;
    let mut bytes = vec![0u8; usize::try_from(mlen).expect("a manifest fits memory")];
    read_exact_at(file, path, start, &mut bytes)?;
    let computed = crc32fast::hash(&bytes);
    if computed != stored {
        return Err(corrupt(
            start,
            None,
            None,
            Defect::ManifestCrc { stored, computed },
        ));
    }
    let manifest = match parse_manifest(&bytes) {
        Ok(m) => m,
        Err(Unreadable::Version(file)) => {
            return Err(CacheError::Version {
                file,
                supported: CONTAINER_VERSION,
            });
        }
        Err(Unreadable::Bad(why)) => {
            return Err(corrupt(start, None, None, Defect::Manifest(why)));
        }
    };
    check_layout(&manifest, start)?;
    Ok(manifest)
}

fn read_bare(file: &mut File, path: &Path, len: u64) -> Result<Bare, CacheError> {
    let mut h = [0u8; 24];
    if len < len64(h.len()) {
        return Err(corrupt(len, None, None, Defect::Truncated));
    }
    read_exact_at(file, path, 0, &mut h)?;
    let version = u32_at(&h, 8);
    if version != slotfile::VERSION && version != slotfile::V1 {
        return Err(CacheError::Version {
            file: version,
            supported: slotfile::VERSION,
        });
    }
    let (n_vocab, tokens) = (u32_at(&h, 12), u64_at(&h, 16));
    let ids_end = tokens
        .checked_mul(4)
        .and_then(|b| b.checked_add(len64(h.len())))
        .filter(|&end| end <= len)
        .ok_or_else(|| corrupt(len, None, None, Defect::Truncated))?;
    let mut media = Vec::new();
    if version == slotfile::VERSION {
        let mut m = [0u8; 8];
        read_exact_at(file, path, ids_end, &mut m)?;
        let count = u64::from_le_bytes(m);
        let spans_end = count
            .checked_mul(48)
            .and_then(|b| b.checked_add(ids_end + 8))
            .filter(|&end| count <= tokens && end <= len && end - ids_end <= READ_MAX)
            .ok_or_else(|| corrupt(ids_end, None, None, Defect::Truncated))?;
        let mut raw =
            vec![0u8; usize::try_from(spans_end - ids_end - 8).expect("spans fit memory")];
        read_exact_at(file, path, ids_end + 8, &mut raw)?;
        for s in raw.as_chunks::<48>().0 {
            let fit = |v: u64| usize::try_from(v).unwrap_or(usize::MAX);
            media.push(MediaSpan {
                at: fit(u64_at(s, 0)),
                len: fit(u64_at(s, 8)),
                key: ImageKey(s[16..48].try_into().expect("32 bytes")),
            });
        }
    }
    Ok(Bare {
        slot_version: version,
        n_vocab: u64::from(n_vocab),
        tokens,
        media,
    })
}

// ----------------------------------------------------------------- reading

/// A cache file opened: its listing, and a reader for each entry.
#[derive(Debug)]
pub struct CacheFile {
    file: File,
    path: PathBuf,
    listing: Listing,
}

impl CacheFile {
    /// Opens the file at `path`, reads its trailer and manifest and checks the header and each entry's length
    /// word. `path` is taken as given: [`CacheRoot::open`] checks a name first.
    ///
    /// # Errors
    /// [`CacheError::NotFound`], [`CacheError::Version`], [`CacheError::Corrupt`] (with the byte offset),
    /// [`CacheError::Io`].
    pub fn open(path: &Path) -> Result<CacheFile, CacheError> {
        let mut file = File::open(path).map_err(|e| {
            if e.kind() == ErrorKind::NotFound {
                CacheError::NotFound {
                    what: format!("cache file {:?}", display_name(path)),
                }
            } else {
                io_err("open", path)(e)
            }
        })?;
        let listing = read_listing(&mut file, path)?;
        if let Contents::Container(m) = &listing.contents {
            let mut head = [0u8; HEADER_BYTES];
            read_exact_at(&mut file, path, 0, &mut head)?;
            if head[..9] != MAGIC {
                return Err(corrupt(0, None, None, Defect::Magic));
            }
            let version = u32_at(&head, 9);
            if version != CONTAINER_VERSION {
                return Err(CacheError::Version {
                    file: version,
                    supported: CONTAINER_VERSION,
                });
            }
            let flags = u32_at(&head, 13);
            if flags != 0 {
                return Err(corrupt(13, None, None, Defect::Flags(flags)));
            }
            for (i, e) in m.entries.iter().enumerate() {
                let mut w = [0u8; 8];
                read_exact_at(&mut file, path, e.off - FRAME_LEN, &mut w)?;
                if u64::from_le_bytes(w) != e.len {
                    return Err(corrupt(
                        e.off - FRAME_LEN,
                        Some(i),
                        None,
                        Defect::Frame(format!(
                            "its length word says {}; the manifest says {}",
                            u64::from_le_bytes(w),
                            e.len
                        )),
                    ));
                }
            }
        }
        Ok(CacheFile {
            file,
            path: path.to_owned(),
            listing,
        })
    }

    /// Reads the listing of the file at `path` and nothing else: the trailer and the manifest.
    ///
    /// # Errors
    /// As [`CacheFile::open`], except that the header and the length words are not read.
    pub fn list(path: &Path) -> Result<Listing, CacheError> {
        let mut file = File::open(path).map_err(|e| {
            if e.kind() == ErrorKind::NotFound {
                CacheError::NotFound {
                    what: format!("cache file {:?}", display_name(path)),
                }
            } else {
                io_err("open", path)(e)
            }
        })?;
        read_listing(&mut file, path)
    }

    /// What the file holds.
    #[must_use]
    pub fn listing(&self) -> &Listing {
        &self.listing
    }

    /// A reader of entry `index`: its bytes, each chunk checked before it is passed on.
    ///
    /// # Errors
    /// [`CacheError::NotFound`] for an index the file has no entry for.
    pub fn entry(&mut self, index: usize) -> Result<EntryReader<'_>, CacheError> {
        let CacheFile {
            file,
            path,
            listing,
        } = self;
        let path: &Path = path;
        let (start, len, tokens, media, n_vocab, crcs) = match &listing.contents {
            Contents::Container(m) => {
                let e = m.entries.get(index).ok_or_else(|| CacheError::NotFound {
                    what: format!("entry {index} of {:?}", display_name(path)),
                })?;
                (
                    e.off,
                    e.len,
                    e.tokens,
                    &e.media[..],
                    m.identity.n_vocab,
                    &e.chunk_crc32[..],
                )
            }
            Contents::Bare(b) if index == 0 => (
                0,
                listing.file_len,
                b.tokens,
                &b.media[..],
                b.n_vocab,
                &[][..],
            ),
            Contents::Bare(_) => {
                return Err(CacheError::NotFound {
                    what: format!("entry {index} of {:?}", display_name(path)),
                });
            }
        };
        Ok(EntryReader {
            file,
            path,
            index,
            start,
            len,
            tokens,
            media,
            n_vocab,
            crcs,
            loaded: 0,
            chunk: 0,
            buf: Vec::new(),
            at: 0,
            delivered: 0,
        })
    }
}

fn display_name(path: &Path) -> String {
    path.file_name().map_or_else(
        || path.display().to_string(),
        |n| n.to_string_lossy().into_owned(),
    )
}

/// The bytes of one entry, read a chunk at a time and each chunk's crc32 checked before any of its bytes is
/// returned: a file that is broken stops at its first bad chunk, before the engine has taken a byte of it.
/// Its errors come out of `read` as `io::Error`s that [`CacheError::from_io`] turns back into the named error.
/// A bare slot file's entry has no checksums and is read as it is.
#[derive(Debug)]
pub struct EntryReader<'f> {
    file: &'f mut File,
    path: &'f Path,
    index: usize,
    start: u64,
    len: u64,
    tokens: u64,
    media: &'f [MediaSpan],
    n_vocab: u64,
    crcs: &'f [u32],
    /// Bytes of the entry read from the file so far.
    loaded: u64,
    chunk: u64,
    buf: Vec<u8>,
    at: usize,
    delivered: u64,
}

impl EntryReader<'_> {
    /// The entry's bytes not yet returned.
    #[must_use]
    pub fn remaining(&self) -> u64 {
        self.len - self.delivered
    }

    /// Loads the next chunk and checks it; `false` at the entry's end. A chunk that fails leaves nothing in the
    /// buffer, so a read after the error fails again and never returns a byte that was not checked.
    fn refill(&mut self) -> Result<bool, CacheError> {
        if self.loaded == self.len {
            return Ok(false);
        }
        let loaded = self.load_chunk();
        if loaded.is_err() {
            self.buf.clear();
            self.at = 0;
        }
        loaded.map(|()| true)
    }

    fn load_chunk(&mut self) -> Result<(), CacheError> {
        let want = usize::try_from(min(CHUNK, self.len - self.loaded)).expect("a chunk fits usize");
        let at = self.start + self.loaded;
        self.buf.resize(want, 0);
        self.at = 0;
        read_exact_at(self.file, self.path, at, &mut self.buf).map_err(|e| match e {
            CacheError::Corrupt { offset, defect, .. } => {
                corrupt(offset, Some(self.index), Some(self.chunk), defect)
            }
            e => e,
        })?;
        let index = usize::try_from(self.chunk).expect("a chunk index fits usize");
        if let Some(&stored) = self.crcs.get(index) {
            let computed = crc32fast::hash(&self.buf);
            if computed != stored {
                return Err(corrupt(
                    at,
                    Some(self.index),
                    Some(self.chunk),
                    Defect::ChunkCrc { stored, computed },
                ));
            }
        }
        self.loaded += len64(want);
        self.chunk += 1;
        Ok(())
    }

    /// Reads the entry's own header (its ids and image spans, `slotfile::read_header`) and holds it to
    /// what the manifest says of the entry. Call it first: the entry's header is its first bytes.
    ///
    /// # Errors
    /// [`CacheError::OverCtx`] for more ids than `ctx_max`, [`CacheError::Corrupt`] (`EntryHeader`) for a
    /// header the slot file's rules refuse or one that disagrees with the manifest, and what reading the
    /// entry raises.
    ///
    /// # Panics
    /// If a byte of the entry was already read.
    pub fn read_held(&mut self, ctx_max: usize) -> Result<Held, CacheError> {
        assert!(
            self.delivered == 0,
            "an entry's header is read before any other byte of it"
        );
        let ctx = len64(ctx_max);
        if self.tokens > ctx {
            return Err(CacheError::OverCtx {
                tokens: self.tokens,
                slot_ctx: ctx,
            });
        }
        let n_vocab = usize::try_from(self.n_vocab).map_err(|_| {
            self.header_defect(format!("a vocabulary of {} passes usize", self.n_vocab))
        })?;
        let held = slotfile::read_header(&mut *self, n_vocab, ctx_max).map_err(|e| match e {
            StateError::Io(e) if e.get_ref().is_some_and(|i| i.is::<CacheError>()) => {
                CacheError::from_io("read", self.path, e)
            }
            StateError::Io(e) if e.kind() == ErrorKind::UnexpectedEof => {
                self.header_defect("the entry ends inside its header".to_owned())
            }
            e => self.header_defect(e.to_string()),
        })?;
        if len64(held.ids.len()) != self.tokens || held.media != self.media {
            return Err(self.header_defect(format!(
                "it holds {} ids and {} image spans; the manifest lists {} and {}",
                held.ids.len(),
                held.media.len(),
                self.tokens,
                self.media.len()
            )));
        }
        Ok(held)
    }

    fn header_defect(&self, why: String) -> CacheError {
        corrupt(self.start, Some(self.index), None, Defect::EntryHeader(why))
    }

    /// Reads and checks what the engine did not take of the entry; returns how many bytes that was (0 when
    /// the engine read the whole of it). A restore that ends without it leaves the entry's last chunks
    /// unchecked.
    ///
    /// # Errors
    /// What reading a chunk raises.
    pub fn drain(&mut self) -> Result<u64, CacheError> {
        let left = self.remaining();
        let mut scratch = [0u8; 64 << 10];
        loop {
            match self.read(&mut scratch) {
                Ok(0) => return Ok(left),
                Ok(_) => {}
                Err(e) => return Err(CacheError::from_io("read", self.path, e)),
            }
        }
    }
}

impl Read for EntryReader<'_> {
    fn read(&mut self, out: &mut [u8]) -> io::Result<usize> {
        if self.at == self.buf.len() && !self.refill().map_err(CacheError::into_io)? {
            return Ok(0);
        }
        let n = min(out.len(), self.buf.len() - self.at);
        out[..n].copy_from_slice(&self.buf[self.at..self.at + n]);
        self.at += n;
        self.delivered += len64(n);
        Ok(n)
    }
}

// ----------------------------------------------------------------- writing

/// What a save is told besides the model: how big it will be, whether it may replace, when it is.
#[derive(Debug, Clone)]
pub struct SaveOptions {
    /// What the caller expects the file to take: the states' bytes, 4 bytes an id and the manifest. The folder's
    /// drive must have this and the slack to spare, else the save is refused before its first byte.
    pub estimate_bytes: u64,
    /// The time the manifest records ([`unix_now`]); a parameter, so a test writes the same bytes twice.
    pub created_unix: u64,
    /// Replace a file of the name (`rename`) instead of refusing it (`rename_noreplace`).
    pub overwrite: bool,
    /// How many bytes go to the drive between two page-cache flushes ([`SYNC_WINDOW`]).
    pub sync_window: u64,
    /// The free bytes of a folder's drive; `os::free_bytes`, a test's own.
    pub free_probe: FreeProbe,
}

/// How a save asks for the free bytes of a folder's drive.
pub type FreeProbe = fn(&Path) -> Result<u64, os::OsError>;

impl SaveOptions {
    /// A save of about `estimate_bytes`, now, refusing an existing name.
    #[must_use]
    pub fn new(estimate_bytes: u64) -> SaveOptions {
        SaveOptions {
            estimate_bytes,
            created_unix: unix_now(),
            overwrite: false,
            sync_window: SYNC_WINDOW,
            free_probe: os::free_bytes,
        }
    }

    /// The free bytes the save needs before its first byte: the estimate and the larger of 1 GiB and a
    /// twentieth of it.
    #[must_use]
    pub fn needed_bytes(&self) -> u64 {
        self.estimate_bytes
            .saturating_add(SLACK_MIN.max(self.estimate_bytes / 20))
    }
}

/// The part of a writer that holds the file: the partial, the chunk being filled, the flush cursor.
struct Sink {
    file: File,
    partial: PathBuf,
    target: PathBuf,
    dir: PathBuf,
    file_name: String,
    overwrite: bool,
    committed: bool,
    /// Bytes written so far: the offset of the next one.
    pos: u64,
    /// Bytes before this offset have been written out and dropped from the page cache.
    synced: u64,
    sync_window: u64,
    windows: u32,
    needed: u64,
    free_probe: FreeProbe,
    chunk: Vec<u8>,
    /// What the first failed write was: later writes fail with it.
    failed: Option<(ErrorKind, String)>,
}

impl Drop for Sink {
    fn drop(&mut self) {
        if !self.committed {
            // The write's error is the answer; the partial is no file anyone reads.
            let _ = fs::remove_file(&self.partial);
        }
    }
}

fn partial_name() -> String {
    static SAVES: AtomicU64 = AtomicU64::new(0);
    format!(
        "{PARTIAL_START}cache-{}-{}{PARTIAL_END}",
        std::process::id(),
        SAVES.fetch_add(1, Ordering::Relaxed)
    )
}

impl Sink {
    fn open(root: &CacheRoot, file_name: &str, opts: &SaveOptions) -> Result<Sink, CacheError> {
        let target = root.dir.join(file_name);
        match fs::symlink_metadata(&target) {
            Ok(m) if m.file_type().is_symlink() => {
                return Err(CacheError::PathEscape {
                    path: target,
                    why: Escape::Symlink,
                });
            }
            Ok(m) if !m.is_file() => {
                return Err(CacheError::PathEscape {
                    path: target,
                    why: Escape::NotRegular,
                });
            }
            Ok(_) if !opts.overwrite => {
                return Err(CacheError::Exists {
                    file_name: file_name.to_owned(),
                });
            }
            Ok(_) => {}
            Err(e) if e.kind() == ErrorKind::NotFound => {}
            Err(e) => return Err(io_err("stat", &target)(e)),
        }
        let needed = opts.needed_bytes();
        let free = (opts.free_probe)(&root.dir).map_err(os_err("free bytes", &root.dir))?;
        if free < needed {
            return Err(CacheError::DiskFull {
                dir: root.dir.clone(),
                needed,
                free,
            });
        }
        let mut tries = 0;
        let (partial, file) = loop {
            let partial = root.dir.join(partial_name());
            match os::open_private(&partial, true) {
                Ok(file) => break (partial, file),
                // A stale partial of an earlier process with this id: the next count is free.
                Err(os::OsError::Io(e))
                    if e.kind() == ErrorKind::AlreadyExists && tries < PARTIAL_TRIES =>
                {
                    tries += 1;
                }
                Err(e) => return Err(os_err("create partial", &partial)(e)),
            }
        };
        let mut sink = Sink {
            file,
            partial,
            target,
            dir: root.dir.clone(),
            file_name: file_name.to_owned(),
            overwrite: opts.overwrite,
            committed: false,
            pos: 0,
            synced: 0,
            sync_window: opts.sync_window.max(1),
            windows: 0,
            needed,
            free_probe: opts.free_probe,
            chunk: Vec::with_capacity(CHUNK_BYTES),
            failed: None,
        };
        let mut head = Vec::with_capacity(HEADER_BYTES);
        head.extend_from_slice(&MAGIC);
        head.extend_from_slice(&CONTAINER_VERSION.to_le_bytes());
        head.extend_from_slice(&0u32.to_le_bytes());
        sink.write_direct(&head)
            .map_err(|e| CacheError::from_io("write", &sink.partial, e))?;
        Ok(sink)
    }

    /// The error of a failed write, kept for the writes after it.
    fn fail(&mut self, e: io::Error) -> io::Error {
        let kind = e.kind();
        let error = if kind == ErrorKind::StorageFull {
            CacheError::DiskFull {
                dir: self.dir.clone(),
                needed: self.needed,
                free: (self.free_probe)(&self.dir).unwrap_or(0),
            }
        } else {
            CacheError::Io {
                op: "write",
                path: self.partial.clone(),
                source: e,
            }
        };
        self.failed = Some((kind, error.to_string()));
        error.into_io()
    }

    fn check_failed(&self) -> io::Result<()> {
        match &self.failed {
            None => Ok(()),
            Some((kind, why)) => Err(CacheError::Io {
                op: "write (an earlier write failed)",
                path: self.partial.clone(),
                source: io::Error::new(*kind, why.clone()),
            }
            .into_io()),
        }
    }

    /// Bytes to the file at once, outside any chunk (the header, a length word, the manifest, the trailer).
    fn write_direct(&mut self, bytes: &[u8]) -> io::Result<()> {
        self.check_failed()?;
        self.file.write_all(bytes).map_err(|e| self.fail(e))?;
        self.pos += len64(bytes.len());
        Ok(())
    }

    /// Writes the chunk being filled and returns its crc32; writes the window out when one is full.
    fn put_chunk(&mut self) -> io::Result<u32> {
        self.check_failed()?;
        let crc = crc32fast::hash(&self.chunk);
        self.file.write_all(&self.chunk).map_err(|e| self.fail(e))?;
        self.pos += len64(self.chunk.len());
        self.chunk.clear();
        if self.pos - self.synced >= self.sync_window {
            let (at, len) = (self.synced, self.pos - self.synced);
            if let Err(e) = os::sync_range(&self.file, at, len) {
                return Err(self.fail(os_to_io(e)));
            }
            // Advice: pages kept in the cache cost memory, nothing else.
            let _ = os::fadvise_dontneed(&self.file, at, len);
            self.synced = self.pos;
            self.windows += 1;
        }
        Ok(crc)
    }

    /// Rewrites the 8 bytes at `at` and returns to the end.
    fn patch(&mut self, at: u64, bytes: [u8; 8]) -> io::Result<()> {
        self.check_failed()?;
        self.file
            .seek(SeekFrom::Start(at))
            .and_then(|_| self.file.write_all(&bytes))
            .and_then(|()| self.file.seek(SeekFrom::Start(self.pos)).map(|_| ()))
            .map_err(|e| self.fail(e))
    }
}

/// One cache file being written: a partial in the cache folder that becomes the named file in
/// [`CacheWriter::finish`]. Dropped before that, it removes the partial. Entries go in one at a time:
/// [`CacheWriter::begin_entry`] gives the [`EntryWriter`] that takes an entry's bytes and
/// [`EntryWriter::finish`] gives the writer back.
pub struct CacheWriter {
    sink: Sink,
    identity: Identity,
    build: Build,
    created_unix: u64,
    entries: Vec<Entry>,
}

/// What a finished save wrote.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Saved {
    /// The file's name in the folder, with [`SUFFIX`].
    pub file_name: String,
    /// The file's bytes.
    pub bytes: u64,
    /// How many windows were written out and dropped from the page cache while writing.
    pub synced_windows: u32,
    /// The manifest as written: each entry's positions, bytes and chunk count.
    pub manifest: Manifest,
}

impl CacheWriter {
    /// Starts an entry: writes its length word and its `BLMSLOT` v2 header (`held`'s ids and image spans,
    /// under the identity's vocabulary), and returns the writer the engine's state goes to. The state is
    /// written to it as a `Write`, in any pieces; the entry is whole at [`EntryWriter::finish`].
    ///
    /// # Errors
    /// [`CacheError::IdentityMismatch`] (`encoder`) when `held` has an image and the file's identity has no
    /// [`Encoder`], before a byte of the entry is written; [`CacheError::DiskFull`] and [`CacheError::Io`]
    /// from the write, [`CacheError::Io`] for a vocabulary or an image span the slot file's layout refuses
    /// (the writer is dropped and its partial removed).
    pub fn begin_entry(mut self, spec: EntrySpec, held: &Held) -> Result<EntryWriter, CacheError> {
        if !held.media.is_empty() && self.identity.encoder.is_none() {
            return Err(CacheError::IdentityMismatch {
                differs: vec![no_encoder(None)],
            });
        }
        let n_vocab = usize::try_from(self.identity.n_vocab).map_err(|_| CacheError::Io {
            op: "entry header",
            path: self.sink.partial.clone(),
            source: io::Error::new(ErrorKind::InvalidInput, "the vocabulary passes usize"),
        })?;
        let frame_at = self.sink.pos;
        self.sink
            .write_direct(&0u64.to_le_bytes())
            .map_err(|e| CacheError::from_io("write", &self.sink.partial, e))?;
        let partial = self.sink.partial.clone();
        let mut w = EntryWriter {
            w: self,
            spec,
            frame_at,
            len: 0,
            tokens: len64(held.ids.len()),
            media: held.media.clone(),
            crcs: Vec::new(),
        };
        slotfile::write_header(&mut w, n_vocab, held).map_err(|e| match e {
            StateError::Io(e) => CacheError::from_io("write", &partial, e),
            e => CacheError::Io {
                op: "entry header",
                path: partial,
                source: io::Error::new(ErrorKind::InvalidInput, e.to_string()),
            },
        })?;
        Ok(w)
    }

    /// Writes the manifest and the trailer, syncs the file, renames it to its name (refusing a name taken
    /// since [`CacheRoot::create`] unless the save overwrites) and syncs the folder.
    ///
    /// # Errors
    /// [`CacheError::Exists`], [`CacheError::DiskFull`], [`CacheError::Io`]. Any of them removes the partial.
    pub fn finish(self) -> Result<Saved, CacheError> {
        let CacheWriter {
            mut sink,
            identity,
            build,
            created_unix,
            entries,
        } = self;
        let manifest = Manifest {
            created_unix,
            build,
            identity,
            entries,
        };
        let json = serde_json::to_vec(&manifest.to_json()).map_err(|e| CacheError::Io {
            op: "manifest",
            path: sink.partial.clone(),
            source: io::Error::other(e),
        })?;
        let mut trailer = [0u8; TRAILER_BYTES];
        trailer[..8].copy_from_slice(&len64(json.len()).to_le_bytes());
        trailer[8..12].copy_from_slice(&crc32fast::hash(&json).to_le_bytes());
        trailer[12..].copy_from_slice(&END_MARK);
        for part in [&json[..], &trailer[..]] {
            sink.write_direct(part)
                .map_err(|e| CacheError::from_io("write", &sink.partial, e))?;
        }
        sink.file
            .sync_all()
            .map_err(io_err("sync", &sink.partial))?;
        let renamed = if sink.overwrite {
            fs::rename(&sink.partial, &sink.target)
        } else {
            os::rename_noreplace(&sink.partial, &sink.target).map_err(os_to_io)
        };
        renamed.map_err(|e| {
            if e.kind() == ErrorKind::AlreadyExists {
                CacheError::Exists {
                    file_name: sink.file_name.clone(),
                }
            } else {
                io_err("rename", &sink.target)(e)
            }
        })?;
        sink.committed = true;
        os::sync_dir(&sink.dir).map_err(os_err("sync folder", &sink.dir))?;
        Ok(Saved {
            file_name: sink.file_name.clone(),
            bytes: sink.pos,
            synced_windows: sink.windows,
            manifest,
        })
    }
}

/// One entry being written: the engine's state goes to it as a `Write`, cut into [`CHUNK`]s whose crc32 is
/// kept, never held whole. Its errors are `io::Error`s that [`CacheError::from_io`] turns into the named
/// error ([`CacheError::DiskFull`] for a full drive). `flush` does nothing: the last chunk is written at
/// [`EntryWriter::finish`].
pub struct EntryWriter {
    w: CacheWriter,
    spec: EntrySpec,
    frame_at: u64,
    /// The entry's bytes so far, its header included.
    len: u64,
    tokens: u64,
    media: Vec<MediaSpan>,
    crcs: Vec<u32>,
}

impl EntryWriter {
    /// The entry's bytes so far, its `BLMSLOT` header included: what the engine's own byte count is held to.
    #[must_use]
    pub fn written(&self) -> u64 {
        self.len
    }

    /// Ends the entry: writes the last chunk, the entry's length word, and returns the file's writer.
    ///
    /// # Errors
    /// [`CacheError::DiskFull`], [`CacheError::Io`]; the writer is dropped and its partial removed.
    pub fn finish(mut self) -> Result<CacheWriter, CacheError> {
        let partial = self.w.sink.partial.clone();
        let from_io = |e| CacheError::from_io("write", &partial, e);
        if !self.w.sink.chunk.is_empty() {
            let crc = self.w.sink.put_chunk().map_err(from_io)?;
            self.crcs.push(crc);
        }
        self.w
            .sink
            .patch(self.frame_at, self.len.to_le_bytes())
            .map_err(from_io)?;
        let EntryWriter {
            mut w,
            spec,
            frame_at,
            len,
            tokens,
            media,
            crcs,
        } = self;
        let digest = entry_digest(tokens, len, &crcs, &media);
        w.entries.push(Entry {
            kind: spec.kind,
            tokens,
            off: frame_at + FRAME_LEN,
            len,
            media,
            name: spec.name,
            parent: spec.parent,
            pinned: spec.pinned,
            messages: spec.messages,
            chunk_crc32: crcs,
            digest,
        });
        Ok(w)
    }
}

impl Write for EntryWriter {
    fn write(&mut self, mut buf: &[u8]) -> io::Result<usize> {
        let n = buf.len();
        self.w.sink.check_failed()?;
        while !buf.is_empty() {
            let take = min(CHUNK_BYTES - self.w.sink.chunk.len(), buf.len());
            self.w.sink.chunk.extend_from_slice(&buf[..take]);
            buf = &buf[take..];
            if self.w.sink.chunk.len() == CHUNK_BYTES {
                let crc = self.w.sink.put_chunk()?;
                self.crcs.push(crc);
            }
        }
        self.len += len64(n);
        Ok(n)
    }

    fn flush(&mut self) -> io::Result<()> {
        self.w.sink.check_failed()
    }
}

// ------------------------------------------------------------------- names

/// The names Windows may open as a device whatever folder they are in, each with or without an extension
/// (`NUL.bcache` is `NUL`), in any letter case. The list of `slotfile`'s `valid_filename`, which holds it for
/// Windows only: a cache file travels between machines, so a name that is a device anywhere is no name here.
const WINDOWS_DEVICE_NAMES: &[&str] = &[
    "CON",
    "PRN",
    "AUX",
    "NUL",
    "COM0",
    "COM1",
    "COM2",
    "COM3",
    "COM4",
    "COM5",
    "COM6",
    "COM7",
    "COM8",
    "COM9",
    "COM\u{B9}",
    "COM\u{B2}",
    "COM\u{B3}",
    "LPT0",
    "LPT1",
    "LPT2",
    "LPT3",
    "LPT4",
    "LPT5",
    "LPT6",
    "LPT7",
    "LPT8",
    "LPT9",
    "LPT\u{B9}",
    "LPT\u{B2}",
    "LPT\u{B3}",
];

fn is_windows_device_name(name: &str) -> bool {
    let stem = name.split('.').next().unwrap_or(name);
    WINDOWS_DEVICE_NAMES
        .iter()
        .any(|device| stem.eq_ignore_ascii_case(device))
}

/// Why `name` is no one plain file name, or `None` when it is.
fn why_not_a_name(name: &str) -> Option<&'static str> {
    if name.is_empty() {
        Some("is empty")
    } else if name.contains(['/', '\\']) {
        Some("holds a path separator; a cache name is one path component")
    } else if name == "." || name.contains("..") {
        Some("holds `.` or `..`")
    } else if is_windows_device_name(name) {
        Some("is a Windows device name, which no file can have there")
    } else if !slotfile::valid_filename(name) {
        Some(
            "is no plain file name (a control or reserved character, a leading or trailing space or dot, \
             or over 255 bytes)",
        )
    } else {
        None
    }
}

fn refuse_name(name: &str) -> Result<(), CacheError> {
    match why_not_a_name(name) {
        None => Ok(()),
        Some(reason) => Err(CacheError::InvalidName {
            name: name.to_owned(),
            reason,
        }),
    }
}

/// The file a cache name is saved as: the name and [`SUFFIX`], once the name is one plain path component
/// (the slot file's rule, and no Windows device name anywhere).
///
/// # Errors
/// [`CacheError::InvalidName`].
pub fn file_name_of(name: &str) -> Result<String, CacheError> {
    if name.ends_with(SUFFIX) {
        return Err(CacheError::InvalidName {
            name: name.to_owned(),
            reason: "ends in `.bcache`, which a name is saved with and never given",
        });
    }
    refuse_name(name)?;
    let file_name = format!("{name}{SUFFIX}");
    refuse_name(&file_name).map_err(|_| CacheError::InvalidName {
        name: name.to_owned(),
        reason: "is too long once `.bcache` follows it",
    })?;
    Ok(file_name)
}

/// A listed file: what a folder holds that is a cache file or an old slot file.
#[derive(Debug)]
pub struct Listed {
    pub file_name: String,
    /// The file's modification time, seconds since the epoch.
    pub modified_unix: Option<u64>,
    /// What it holds, or why it could not be listed.
    pub listing: Result<Listing, CacheError>,
}

/// The cache folder: canonicalised once, every name checked against it.
#[derive(Debug, Clone)]
pub struct CacheRoot {
    dir: PathBuf,
}

impl CacheRoot {
    /// The folder `dir` names, resolved (a link in the root's own path is the operator's to make).
    ///
    /// # Errors
    /// [`CacheError::Io`] for a folder that is not there or is no folder.
    pub fn new(dir: &Path) -> Result<CacheRoot, CacheError> {
        let dir = fs::canonicalize(dir).map_err(io_err("resolve folder", dir))?;
        if !dir.is_dir() {
            return Err(CacheError::Io {
                op: "resolve folder",
                path: dir,
                source: io::Error::new(ErrorKind::NotADirectory, "not a folder"),
            });
        }
        Ok(CacheRoot { dir })
    }

    /// The resolved folder.
    #[must_use]
    pub fn dir(&self) -> &Path {
        &self.dir
    }

    /// The path of `file_name` in the folder once it is one plain path component that is no link and no
    /// other kind of file than a regular one, and whether a file is there; a name with no file yet is fine.
    fn resolve(&self, file_name: &str) -> Result<(PathBuf, bool), CacheError> {
        refuse_name(file_name)?;
        let path = self.dir.join(file_name);
        match fs::symlink_metadata(&path) {
            Ok(m) if m.file_type().is_symlink() => Err(CacheError::PathEscape {
                path,
                why: Escape::Symlink,
            }),
            Ok(m) if !m.is_file() => Err(CacheError::PathEscape {
                path,
                why: Escape::NotRegular,
            }),
            Ok(_) => Ok((path, true)),
            Err(e) if e.kind() == ErrorKind::NotFound => Ok((path, false)),
            Err(e) => Err(io_err("stat", &path)(e)),
        }
    }

    /// Starts saving a cache file named `name` (without [`SUFFIX`]). Refuses before it writes a byte: a bad
    /// name, a link or other non-file under the name, a name taken (unless the save overwrites), a drive with
    /// less than [`SaveOptions::needed_bytes`] free.
    ///
    /// # Errors
    /// [`CacheError::InvalidName`], [`CacheError::PathEscape`], [`CacheError::Exists`],
    /// [`CacheError::DiskFull`], [`CacheError::Io`].
    pub fn create(
        &self,
        name: &str,
        opts: &SaveOptions,
        identity: Identity,
        build: Build,
    ) -> Result<CacheWriter, CacheError> {
        let file_name = file_name_of(name)?;
        Ok(CacheWriter {
            sink: Sink::open(self, &file_name, opts)?,
            identity,
            build,
            created_unix: opts.created_unix,
            entries: Vec::new(),
        })
    }

    /// Opens the file `file_name` (a listed name: a `.bcache` file or an old slot file).
    ///
    /// # Errors
    /// [`CacheError::InvalidName`], [`CacheError::PathEscape`], [`CacheError::NotFound`] and what
    /// [`CacheFile::open`] raises.
    pub fn open(&self, file_name: &str) -> Result<CacheFile, CacheError> {
        let (path, exists) = self.resolve(file_name)?;
        if !exists {
            return Err(CacheError::NotFound {
                what: format!("cache file {file_name:?}"),
            });
        }
        CacheFile::open(&path)
    }

    /// Deletes the file `file_name`, a `.bcache` file or an old slot file and no other.
    ///
    /// # Errors
    /// [`CacheError::InvalidName`], [`CacheError::PathEscape`], [`CacheError::NotFound`],
    /// [`CacheError::Io`]; a file that is neither kind is [`CacheError::InvalidName`].
    pub fn remove(&self, file_name: &str) -> Result<(), CacheError> {
        let (path, exists) = self.resolve(file_name)?;
        if !exists {
            return Err(CacheError::NotFound {
                what: format!("cache file {file_name:?}"),
            });
        }
        if !file_name.ends_with(SUFFIX) && !has_slot_magic(&path) {
            return Err(CacheError::InvalidName {
                name: file_name.to_owned(),
                reason: "is neither a cache file nor a slot file",
            });
        }
        fs::remove_file(&path).map_err(io_err("remove", &path))
    }

    /// What the folder holds that is a cache file (a name ending in [`SUFFIX`]) or an old slot file (a file
    /// that starts with the slot magic), by name; each is read for its trailer and manifest alone. A file
    /// that cannot be listed is listed with its error. Partial files, folders and other files are skipped.
    ///
    /// # Errors
    /// [`CacheError::Io`] for a folder that cannot be read.
    pub fn list(&self) -> Result<Vec<Listed>, CacheError> {
        let rd = fs::read_dir(&self.dir).map_err(io_err("read folder", &self.dir))?;
        let mut out = Vec::new();
        for item in rd {
            let item = item.map_err(io_err("read folder", &self.dir))?;
            let Some(file_name) = item.file_name().to_str().map(str::to_owned) else {
                continue;
            };
            let path = item.path();
            // An entry that vanished between the read and the stat is not there.
            let Ok(meta) = fs::symlink_metadata(&path) else {
                continue;
            };
            let is_cache = file_name.ends_with(SUFFIX);
            let listing = if file_name.ends_with(PARTIAL_END) {
                continue;
            } else if meta.file_type().is_symlink() {
                if !is_cache {
                    continue;
                }
                Err(CacheError::PathEscape {
                    path: path.clone(),
                    why: Escape::Symlink,
                })
            } else if !meta.is_file() || !(is_cache || has_slot_magic(&path)) {
                continue;
            } else {
                CacheFile::list(&path)
            };
            out.push(Listed {
                file_name,
                modified_unix: meta
                    .modified()
                    .ok()
                    .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
                    .map(|d| d.as_secs()),
                listing,
            });
        }
        out.sort_by(|a, b| a.file_name.cmp(&b.file_name));
        Ok(out)
    }

    /// [`sweep_partials`] of this folder.
    ///
    /// # Errors
    /// As [`sweep_partials`].
    pub fn sweep_partials(&self) -> Result<Sweep, CacheError> {
        sweep_partials(&self.dir)
    }
}

fn has_slot_magic(path: &Path) -> bool {
    let mut head = [0u8; 8];
    File::open(path)
        .and_then(|mut f| f.read_exact(&mut head))
        .is_ok()
        && head == slotfile::MAGIC
}

// ------------------------------------------------------------------ sweep

/// What [`sweep_partials`] did.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Sweep {
    /// The partial files it removed.
    pub removed: Vec<String>,
    /// The partial files it left: their process is alive, or not known to be gone.
    pub kept: Vec<String>,
}

/// The process id in a partial's name, `.bloomery-<kind>-<pid>-<n>..partial` (a cache save's, a slot save's);
/// `None` for any other name.
fn partial_pid(name: &str) -> Option<u32> {
    let core = name
        .strip_prefix(PARTIAL_START)?
        .strip_suffix(PARTIAL_END)?;
    let mut parts = core.split('-');
    let (kind, pid, n) = (parts.next()?, parts.next()?, parts.next()?);
    if parts.next().is_some()
        || kind.is_empty()
        || !kind.bytes().all(|b| b.is_ascii_lowercase())
        || n.parse::<u64>().is_err()
    {
        return None;
    }
    pid.parse().ok()
}

/// Whether process `pid` exists; `None` when this platform cannot say (Windows: no call of
/// `bloomery_os` asks, so a partial is left there).
#[cfg(unix)]
fn pid_alive(pid: u32) -> Option<bool> {
    let pid = libc::pid_t::try_from(pid).ok().filter(|&p| p > 0)?;
    // SAFETY: signal 0 delivers nothing; the call only reports whether the process exists and may be signalled.
    let rc = unsafe { libc::kill(pid, 0) };
    if rc == 0 {
        return Some(true);
    }
    match io::Error::last_os_error().raw_os_error() {
        Some(libc::ESRCH) => Some(false),
        Some(libc::EPERM) => Some(true),
        _ => None,
    }
}

#[cfg(not(unix))]
fn pid_alive(_pid: u32) -> Option<bool> {
    None
}

/// Removes the partial files of `dir` (`.bloomery-<kind>-<pid>-<n>..partial`: a cache save's and a slot
/// save's) whose process is gone, which a crash leaves. A partial whose process is alive or not known to be
/// gone, and every other file, stay. On Windows no process is known to be gone, so none is removed.
///
/// # Errors
/// [`CacheError::Io`] for a folder that cannot be read or a partial that cannot be removed.
pub fn sweep_partials(dir: &Path) -> Result<Sweep, CacheError> {
    let mut sweep = Sweep::default();
    for item in fs::read_dir(dir).map_err(io_err("read folder", dir))? {
        let item = item.map_err(io_err("read folder", dir))?;
        let Some(name) = item.file_name().to_str().map(str::to_owned) else {
            continue;
        };
        let Some(pid) = partial_pid(&name) else {
            continue;
        };
        let path = item.path();
        if !fs::symlink_metadata(&path).is_ok_and(|m| m.is_file()) {
            continue;
        }
        if pid_alive(pid) == Some(false) {
            fs::remove_file(&path).map_err(io_err("remove partial", &path))?;
            sweep.removed.push(name);
        } else {
            sweep.kept.push(name);
        }
    }
    sweep.removed.sort();
    sweep.kept.sort();
    Ok(sweep)
}

impl fmt::Display for Sweep {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "removed {} leftover partial file(s), kept {}",
            self.removed.len(),
            self.kept.len()
        )
    }
}

#[cfg(test)]
mod tests;
