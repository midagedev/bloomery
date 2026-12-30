//! What one request's JSON may ask of the server: the one owner of the bounds
//! on how deep a walk over a client's schema goes, how long it takes, and how
//! wide the program it compiles is.
//!
//! - Depth. A request body, and the `arguments` string of a call, is parsed by
//!   `serde_json`, which reads 127 levels of arrays and objects and refuses the
//!   128th, so a walk that follows a parsed value alone (its clone, its drop, a
//!   template's `tojson`) is bounded by the parser. Two things are not. A
//!   `$ref`: a flat schema may chain any number of them, so every walk that
//!   follows one and recurses holds itself to [`DEPTH_MAX`] before it goes
//!   down, and `valid::schema`, which has to read a schema of any shape, keeps
//!   its own stack on the heap. And a string that holds JSON, parsed again
//!   inside the walk that found it: [`REREAD_MAX`].
//! - Width. A walk of the program ([`super::program::Walk`]) runs on the engine
//!   thread, one token of one request at a time, so what a token costs there
//!   every other client waits for. [`ENUM_MAX`], [`BRANCHES_MAX`],
//!   [`PLACES_MAX`] and [`OPEN_MAX`] are held when the program is built.
//!
//! A schema past one of them is refused by name before it runs.

/// The stack, in bytes, of the smallest thread that reads a client's JSON: the
/// standard library's default for a spawned thread, which the connection, the
/// background-response and the engine threads take (none names a
/// `stack_size`).
pub(super) const THREAD_STACK: usize = 2 << 20;

/// The levels a recursive walk over a client's schema goes down. The nesting
/// of a schema whose `$ref`s are written out is held to the 127 levels the
/// JSON parser reads back, and the `$ref`s open on the way to one node are
/// counted apart, to this many, so writing a schema out goes down at most
/// twice this.
pub(crate) const DEPTH_MAX: usize = 128;

/// The levels a walk that parses the JSON it finds in a string goes down inside
/// that string before it parses another: the JSON itself, each array and object
/// in it, and the JSON of the strings it parsed there. A string further down
/// stays a string.
pub(crate) const REREAD_MAX: usize = 64;

/// The stack one level is allowed, in bytes. The deepest frames of the walk
/// that writes `$ref`s out were read off an aarch64 release binary at 848 B a
/// `$ref` and about 2,690 B a property that holds one; x86-64's and a debug
/// build's are not measured, and the tests run both limits on a thread of
/// [`THREAD_STACK`].
const LEVEL_STACK: usize = 4096;

const _: () = assert!(
    2 * DEPTH_MAX * LEVEL_STACK <= THREAD_STACK / 2,
    "a walk at both of its limits leaves half the stack to its callers"
);

/// The steps one request's tools may take to read which of their parameters
/// are strings: a schema visited, a byte of a `$ref`, an entry of a `type` or
/// `enum` list scanned. Each parameter follows its `$ref`s afresh, so many
/// parameters over one large definition cost their product. At 10 to 50 ns a
/// step this is 0.04 to 0.2 s [derived].
pub(crate) const READ_STEPS_MAX: usize = 1 << 22;

/// The options one `enum` may list. A choice's trie keeps the ids that leave a
/// node sorted, so `n` options that part at once move `n * n / 2` entries of
/// 16 B: 134 MB at this many, some 20 ms on the connection's thread [derived].
pub(super) const ENUM_MAX: usize = 4096;

/// The optional properties one object, the schemas one `anyOf` and the tools one
/// request's constraint may hold. A required property is one place of the
/// program whatever stands beside it, and is not counted.
pub(super) const BRANCHES_MAX: usize = 1024;

/// The places of its program one walk may stand in at once: an object of
/// [`BRANCHES_MAX`] optional properties and half as many again. A watched call's
/// object stands in one a property too, whatever the order they may come in.
///
/// What a token costs on the engine's thread grows with them. At this many, all
/// [derived], from operations counted in the code at 1 to 50 ns each:
///
/// - Entering a fork and dropping the places a token rules out: 5 ms. A place is
///   found among the others by its hash, and its frames, up to 250 in the
///   deepest schema, are copied; the ids it has to take are not.
/// - A decision between texts: 10 ms. Each place looks up every prefix of its
///   text up to the longest piece (128 bytes), 128 lookups at 50 ns.
/// - The ids that end the strings open there, read once at their start: 9 ms
///   where every place begins with the string's close (1,500 ids begin with a
///   quote, 4 ns each a place), and 6 ms for each level of the schema one token
///   can close (4 us a place), six at most (a token `"}}}}}`). The strings open
///   together read the places after them once.
/// - The vocabulary, once for each open string another does not cover
///   ([`OPEN_MAX`]): 32 ms.
///
/// No token pays for all of them; their sum, 92 ms, is under the 100 ms one
/// client may hold the others for.
pub(super) const PLACES_MAX: usize = BRANCHES_MAX + BRANCHES_MAX / 2;

/// The free strings and numbers one walk may stand in at once: the options of
/// an `anyOf` that begin alike up to one. They stay open for as long as the
/// string runs. A token inside them reads the vocabulary once for all that take
/// the same ids ([`super::program::Walk`]'s `covered`): 150,000 ids at about
/// 3 ns, 0.5 ms [derived], as one string alone does. Strings each longer than
/// the one before it read it each, 32 ms.
pub(super) const OPEN_MAX: usize = 64;
