//! What a fetch has written of a set or checkpoint, as `/health` reports it while the start is in
//! its fetch phase: the figures the `loading` answer carries (`bytes_done`, `bytes_total`).

use hf::fetch::Event;

/// What a fetch has written: the bytes the files hold, the bytes of the files passed and the size
/// of the one in flight.
#[derive(Debug, Default)]
pub struct Tally {
    total: u64,
    passed: u64,
    current: u64,
}

impl Tally {
    /// The `(written, total)` bytes after `e`, `None` where `e` says nothing of them. A file
    /// beyond the set grows the total.
    pub fn on(&mut self, e: &Event<'_>) -> Option<(u64, u64)> {
        let done = match e {
            Event::Set { set, .. } => {
                *self = Tally {
                    total: set.bytes(),
                    ..Tally::default()
                };
                0
            }
            Event::Checkpoint { bytes, .. } => {
                *self = Tally {
                    total: *bytes,
                    ..Tally::default()
                };
                0
            }
            Event::File { bytes, from, .. } => {
                self.passed += self.current;
                self.current = *bytes;
                self.passed + from
            }
            Event::Progress { have, .. } => self.passed + have,
            Event::Done { .. } => self.passed + self.current,
            Event::Offline { .. } | Event::DraftSkip { .. } => return None,
        };
        self.total = self.total.max(self.passed + self.current);
        Some((done, self.total))
    }
}

#[cfg(test)]
mod tests {
    use hf::fetch::State;

    use super::*;

    fn file(path: &str, size: u64) -> hf::Entry {
        hf::Entry {
            path: path.to_owned(),
            size,
            check: hf::Check::Sha256,
            digest: String::new(),
        }
    }

    /// A fetch's bytes as `/health` reports them: the set's size is the total, a file in flight
    /// adds the bytes written so far to the files passed, a cached file counts whole when the
    /// next one begins, and a file beyond the set grows the total. Mutant: a tally that forgets
    /// the files passed.
    #[test]
    fn a_fetch_reports_its_bytes_against_the_sets_total() {
        let set = hf::GgufSet {
            name: "m".to_owned(),
            tag: String::new(),
            files: vec![file("m-1.gguf", 100), file("m-2.gguf", 50)],
            count: 2,
        };
        let mut tally = Tally::default();
        let mut at = |e: Event<'_>| tally.on(&e);
        assert_eq!(
            at(Event::Set {
                repo: "o/n",
                set: &set
            }),
            Some((0, 150))
        );
        assert_eq!(
            at(Event::File {
                file: "m-1.gguf",
                bytes: 100,
                state: State::Resume,
                from: 20
            }),
            Some((20, 150))
        );
        assert_eq!(
            at(Event::Progress {
                file: "m-1.gguf",
                have: 70,
                of: 100
            }),
            Some((70, 150))
        );
        assert_eq!(
            at(Event::File {
                file: "m-2.gguf",
                bytes: 50,
                state: State::Cached,
                from: 50
            }),
            Some((150, 150)),
            "a cached file is whole"
        );
        assert_eq!(
            at(Event::File {
                file: "extra.gguf",
                bytes: 30,
                state: State::Fetch,
                from: 0
            }),
            Some((150, 180)),
            "a file beyond the set grows the total"
        );
        assert_eq!(
            at(Event::Offline {
                repo: "o/n",
                why: "x"
            }),
            None
        );
    }
}
