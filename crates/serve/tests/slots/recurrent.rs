//! Gate: a target with a recurrent state served through [`TargetEngine`]. Its
//! state holds no earlier position, so a cut back into the sequence keeps only
//! what a point holds, and the points are the ledger's
//! ([`runtime::seqstate::Ledger`]) at each prompt call's start and end and at
//! the marks the server hands it: where a user message opens
//! ([`Tokenizer::user_start`]). A request that shares a conversation's
//! messages up to a mark starts from that mark; one that leaves it between two
//! marks starts from the earlier one; one that leaves it before the first
//! starts from 0; and each gives the ids a fresh server gives it.

use std::io;
use std::sync::Arc;

use runtime::seqstate::{self, Cut, Kept, Ledger, Take};
use runtime::{Out, Target, Want};
use serde_json::{Value, json};
use serve::{EngineProps, MockTokenizer, TargetEngine, Tokenizer};

use super::yields::Marked;
use crate::common::{post, start_with};

/// The spacing of the target's inner points: past every prompt here, so a
/// call's points are its start, its end and the server's marks.
const EVERY: u32 = 4096;
/// The ledger's slots: a prompt's two marks, its end and the next call's start.
const POINTS: usize = 4;

/// The job's shared prefix: its system prompt and its tools.
const PREFIX: &str = "you are the job; tools: search, open, write; rules: cite";
/// The user message's opening ([`Marked`]'s mark, one id).
const USER: &str = "<｜User｜>";

/// A target whose state is a running mix of every id it ran: each pick reads
/// the whole history, so a restore of a wrong state picks other ids. Its
/// points sit in a ledger of [`POINTS`] slots, each slot holding the state at
/// its position.
struct Rolling {
    pos: u32,
    state: u64,
    ledger: Ledger,
    slots: Vec<Option<(u32, u64)>>,
    row: Vec<f32>,
}

impl Rolling {
    fn new() -> Rolling {
        Rolling {
            pos: 0,
            state: 0,
            ledger: Ledger::new(POINTS, EVERY).expect("a ledger"),
            slots: vec![None; POINTS],
            row: vec![0.0; MockTokenizer.n_vocab()],
        }
    }

    /// The state after `id`.
    fn run(&mut self, id: u32) {
        let mut z = (self.state ^ u64::from(id)).wrapping_add(0x9e37_79b9_7f4a_7c15);
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        self.state = z ^ (z >> 31);
        self.pos += 1;
    }

    /// The pick of the state: a lowercase letter, never the end of sequence.
    fn pick(&self) -> u32 {
        MockTokenizer.encode("a")[0] + (self.state % 26) as u32
    }

    /// A point at the position the target stands at.
    fn take(&mut self) -> Result<(), io::Error> {
        match self.ledger.take(self.pos).map_err(io::Error::other)? {
            Take::Copy { slot, .. } => self.slots[slot] = Some((self.pos, self.state)),
            Take::Empty | Take::Held => {}
        }
        Ok(())
    }

    fn out(&mut self, want: Want) -> Out<'_> {
        let pick = self.pick();
        match want {
            Want::Argmax => Out::Argmax(pick),
            Want::Logits => {
                self.row.fill(0.0);
                self.row[pick as usize] = 1.0;
                Out::Logits {
                    argmax: pick,
                    row: &self.row,
                }
            }
        }
    }
}

impl Target for Rolling {
    type Error = io::Error;

    fn pos(&self) -> u32 {
        self.pos
    }

    fn ctx(&self) -> u32 {
        4096
    }

    fn prompt(&mut self, ids: &[u32], want: Want) -> Result<Out<'_>, io::Error> {
        self.prompt_marked(ids, &[], want)
    }

    /// One call: a point at the ledger's marks of the call and at each of
    /// `marks`, as a seat that keeps a position inside a call takes them.
    fn prompt_marked(
        &mut self,
        ids: &[u32],
        marks: &[u32],
        want: Want,
    ) -> Result<Out<'_>, io::Error> {
        if ids.is_empty() {
            return Err(io::Error::other("a prompt of no ids"));
        }
        let to = self.pos + ids.len() as u32;
        let mut points = seqstate::marks(self.pos, to, EVERY);
        points.extend_from_slice(marks);
        points.sort_unstable();
        points.dedup();
        if points.first() == Some(&self.pos) {
            self.take()?;
        }
        for &id in ids {
            self.run(id);
            if points.contains(&self.pos) {
                self.take()?;
            }
        }
        Ok(self.out(want))
    }

    fn step(&mut self, id: u32, want: Want) -> Result<Out<'_>, io::Error> {
        self.run(id);
        Ok(self.out(want))
    }

    fn keepable(&self, n: u32) -> u32 {
        self.kept(n).at
    }

    fn kept(&self, n: u32) -> Kept {
        self.ledger.keep(n, self.pos)
    }

    fn cut(&mut self, n: u32) -> Result<(), io::Error> {
        match self.ledger.cut(n, self.pos).map_err(io::Error::other)? {
            Cut::Stay => {}
            Cut::Empty => self.state = 0,
            Cut::Restore { slot, at } => {
                let (held, state) = self.slots[slot]
                    .ok_or_else(|| io::Error::other(format!("slot {slot} holds no point")))?;
                assert_eq!(held, at, "slot {slot} holds {held}, the ledger says {at}");
                self.state = state;
            }
        }
        self.ledger.applied();
        self.pos = n;
        Ok(())
    }

    fn reset(&mut self) -> Result<(), io::Error> {
        self.pos = 0;
        self.state = 0;
        self.ledger.clear();
        Ok(())
    }
}

/// A server of one slot over a fresh [`Rolling`].
fn start() -> std::net::SocketAddr {
    let vocab: Arc<dyn Tokenizer> = Arc::new(Marked);
    let engine = TargetEngine::new(
        Rolling::new(),
        MockTokenizer.n_vocab(),
        vocab,
        "rolling".to_owned(),
        EngineProps::default(),
    )
    .expect("an engine");
    start_with(Box::new(engine))
}

fn completion(prompt: &str) -> Value {
    json!({"prompt": prompt, "n_predict": 6, "temperature": 0, "return_tokens": true})
}

/// The prompt's ids.
fn ids(prompt: &str) -> usize {
    Marked.encode(prompt).len()
}

/// After a conversation of two user messages, a request that shares it to the
/// second message's opening starts there, one that leaves it inside the second
/// message's first part starts at the first opening, one that leaves it inside
/// the prefix starts at 0, and one that shares the prefix alone starts at the
/// first opening; each request's ids are a fresh server's. Mutant: a
/// `TargetEngine::prefill_marked` that hands the target no mark (the call's
/// end is its only point, so each request reads 0).
#[test]
#[ignore = "gate: just gate-serve"]
fn hw_a_request_sharing_a_recurrent_conversation_starts_from_its_mark() {
    let first = format!("{PREFIX}{USER}row one: find the price of tea");
    let u1 = ids(PREFIX);
    let u2 = ids(&format!("{first} and coffee"));
    let held = format!("{first} and coffee{USER}now the second row");
    let cases = [
        // Shares the second opening and leaves inside the message after it.
        (format!("{first} and coffee{USER}now the third row"), u2),
        // Leaves between the two openings.
        (format!("{first} and milk{USER}now the second row"), u1),
        // Leaves inside the prefix.
        (format!("you are the jab{USER}row one"), 0),
        // Another row of the job: the prefix and the user's opening shared.
        (format!("{PREFIX}{USER}row two: find the price of rice"), u1),
    ];
    for (prompt, mark) in cases {
        let fresh = post(start(), "/completion", &completion(&prompt)).json();
        assert_eq!(fresh["timings"]["cache_n"], 0, "{fresh}");

        let addr = start();
        let a = post(addr, "/completion", &completion(&held)).json();
        assert_eq!(a["timings"]["cache_n"], 0, "{a}");
        let warm = post(addr, "/completion", &completion(&prompt)).json();
        assert_eq!(warm["timings"]["cache_n"], mark, "{prompt}: {warm}");
        assert_eq!(
            warm["timings"]["prompt_n"],
            ids(&prompt) - mark,
            "{prompt}: {warm}"
        );
        assert_eq!(
            warm["tokens"], fresh["tokens"],
            "{prompt}: warm {warm}\nfresh {fresh}"
        );
    }
}
