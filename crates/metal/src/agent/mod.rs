//! The agent start of `bloomery-serve-metal`: the contract `bloomery-serve` gives an agent
//! (`docs/agents.md`), on a Mac. A model by name with a best pick (`--model NAME`), what this Mac
//! serves (`--recommend --json`), a start that stops before any download (`--dry-run`), the
//! events of a start (`pick`, `bound`, `ready`, `error`), the phases of `/health` while it loads
//! and the exit classes of `serve::exit`. The words are the CUDA server's (`hf::catalog`,
//! `serve::event`); what differs is the machine (one pool of unified memory, no placement) and the
//! rows (`rows`).
//!
//! The pieces: [`rows`] the models and files this server starts by name, [`pick`] the rule that
//! chooses a row for this Mac's memory, [`fit`] a file's plan from its header, [`flags`] the
//! command line, [`refuse`] how a start ends in a named refusal, [`cacheid`] what a cache file
//! belongs to, [`props`] what `/props` says of the model, [`cacheram`] the prompt cache's budget
//! when no flag gives one and [`drive`] the start itself.

pub mod cacheid;
pub mod cacheram;
pub mod drive;
pub mod fit;
pub mod flags;
pub mod local;
pub mod pick;
pub mod progress;
pub mod props;
pub mod refuse;
mod rows;

pub use refuse::NAME;
