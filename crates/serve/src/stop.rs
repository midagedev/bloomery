//! Stop strings over streamed text. llama-server's rule: the stop word is not part
//! of the content, and text that could still grow into a stop word is held back
//! from the stream until it either completes one or stops matching.

/// One stop word, and how much of it the text ends in.
struct Word {
    word: String,
    /// `fall[n - 1]`: of the word's first `n` bytes, the longest shorter start of the word they end in
    /// (the Knuth-Morris-Pratt table).
    fall: Vec<usize>,
    /// The bytes of the word's longest start the text ends in: less than the word, which cuts the text.
    held: usize,
}

impl Word {
    /// `word`, not empty, over no text.
    fn new(word: String) -> Self {
        let bytes = word.as_bytes();
        let mut fall = vec![0; bytes.len()];
        let mut n = 0;
        for i in 1..bytes.len() {
            while n > 0 && bytes[i] != bytes[n] {
                n = fall[n - 1];
            }
            if bytes[i] == bytes[n] {
                n += 1;
            }
            fall[i] = n;
        }
        Word {
            word,
            fall,
            held: 0,
        }
    }

    /// Takes the text's next byte: whether the text now ends in the whole word. Each byte adds at most
    /// one to `held` and each fall takes at least one off, so a text costs a word at most three compares
    /// a byte, whatever the word's length.
    fn take(&mut self, byte: u8) -> bool {
        let word = self.word.as_bytes();
        while self.held > 0 && word[self.held] != byte {
            self.held = self.fall[self.held - 1];
        }
        if word[self.held] == byte {
            self.held += 1;
        }
        self.held == word.len()
    }
}

/// Accumulates generated text and decides what may be sent.
pub(crate) struct StopScan {
    words: Vec<Word>,
    text: String,
    sent: usize,
}

/// What one push produced.
pub(crate) struct Pushed {
    /// Text now safe to send (may be empty).
    pub send: String,
    /// The stop word that matched, if the generation must end here.
    pub stopped: Option<String>,
}

impl StopScan {
    pub(crate) fn new(stops: Vec<String>) -> Self {
        StopScan {
            words: stops
                .into_iter()
                .filter(|s| !s.is_empty())
                .map(Word::new)
                .collect(),
            text: String::new(),
            sent: 0,
        }
    }

    /// Appends `piece`. On a match the text is cut before the stop word: of the words `piece` completes,
    /// the one that starts first, and of two that start together the one named first.
    pub(crate) fn push(&mut self, piece: &str) -> Pushed {
        let before = self.text.len();
        self.text.push_str(piece);
        let mut hit: Option<(usize, usize)> = None;
        for (i, w) in self.words.iter_mut().enumerate() {
            if let Some(last) = piece.bytes().position(|byte| w.take(byte)) {
                let at = before + last + 1 - w.word.len();
                if hit.is_none_or(|(first, _)| at < first) {
                    hit = Some((at, i));
                }
            }
        }
        if let Some((at, i)) = hit {
            let word = self.words[i].word.clone();
            self.text.truncate(at);
            self.hold_again();
            let send = self.text.get(self.sent..).unwrap_or("").to_owned();
            self.sent = self.text.len();
            return Pushed {
                send,
                stopped: Some(word),
            };
        }
        // The text may still grow into a word it ends in the start of. That start begins a character of
        // the word, so the text is cut between two of its own.
        let hold = self.words.iter().map(|w| w.held).max().unwrap_or(0);
        let upto = self.text.len() - hold;
        let send = self.text[self.sent.min(upto)..upto].to_owned();
        self.sent = self.sent.max(upto);
        Pushed {
            send,
            stopped: None,
        }
    }

    /// Releases the held-back tail at the end of a generation.
    pub(crate) fn finish(&mut self) -> String {
        let send = self.text.get(self.sent..).unwrap_or("").to_owned();
        self.sent = self.text.len();
        send
    }

    /// The bytes of the text sent so far.
    pub(crate) fn sent(&self) -> usize {
        self.sent
    }

    /// The whole content so far (stop word excluded).
    pub(crate) fn text(&self) -> &str {
        &self.text
    }

    /// Reads what each word holds off the text's end again, after a cut: one byte less than the word,
    /// which cannot complete it.
    fn hold_again(&mut self) {
        for w in &mut self.words {
            w.held = 0;
            let from = self.text.len().saturating_sub(w.word.len() - 1);
            for &byte in &self.text.as_bytes()[from..] {
                w.take(byte);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The rule spelled as a search of the whole text at every push: what [`StopScan`] must answer.
    struct Plain {
        stops: Vec<String>,
        text: String,
        sent: usize,
    }

    impl Plain {
        fn push(&mut self, piece: &str) -> Pushed {
            self.text.push_str(piece);
            let hit = self
                .stops
                .iter()
                .filter_map(|s| self.text.find(s.as_str()).map(|at| (at, s.clone())))
                .min_by_key(|(at, _)| *at);
            let (upto, stopped) = match hit {
                Some((at, word)) => {
                    self.text.truncate(at);
                    (at, Some(word))
                }
                None => {
                    let held = self
                        .text
                        .char_indices()
                        .map(|(at, _)| at)
                        .find(|&at| self.stops.iter().any(|s| s.starts_with(&self.text[at..])));
                    (held.unwrap_or(self.text.len()), None)
                }
            };
            let send = self.text.get(self.sent..upto).unwrap_or("").to_owned();
            self.sent = self.sent.max(upto).min(self.text.len());
            Pushed { send, stopped }
        }
    }

    /// Texts of a few characters, one of two bytes, cut at random into pieces, against words that share
    /// starts and ends, hold one another and repeat: every push answers as the search of the whole text
    /// does, a push after a match included. Mutants: the first match by its end instead of its start
    /// (`at < first` on `last`); a fall to 0 instead of to `fall[held - 1]`; `hold_again` left out of a
    /// cut.
    #[test]
    fn every_push_answers_as_a_search_of_the_whole_text() {
        let sets: [&[&str]; 7] = [
            &["aab"],
            &["abcab", "b"],
            &["bc", "abcd", "c"],
            &["aaaa", "aab", "ab"],
            &["\u{e9}a", "a\u{e9}\u{e9}a", "b\u{e9}"],
            &["abab", "abab", ""],
            &["abacabad", "cabac", "dab"],
        ];
        let letters = ['a', 'b', 'c', 'd', '\u{e9}'];
        let mut z = 1u32;
        let mut draw = |n: usize| {
            z = z.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (z >> 16) as usize % n
        };
        let (mut matches, mut held) = (0, 0);
        for round in 0..4000 {
            let stops: Vec<String> = sets[round % sets.len()]
                .iter()
                .map(|s| (*s).to_owned())
                .collect();
            // A set's texts use its own few letters, so that they meet its words often.
            let among = 2 + draw(letters.len() - 1);
            let mut plain = Plain {
                stops: stops.iter().filter(|s| !s.is_empty()).cloned().collect(),
                text: String::new(),
                sent: 0,
            };
            let mut scan = StopScan::new(stops.clone());
            for _ in 0..12 {
                let piece: String = (0..draw(5)).map(|_| letters[draw(among)]).collect();
                let (want, got) = (plain.push(&piece), scan.push(&piece));
                let at = format!("{stops:?} over {:?} + {piece:?}", plain.text);
                assert_eq!(
                    (&got.send, &got.stopped),
                    (&want.send, &want.stopped),
                    "{at}"
                );
                assert_eq!(
                    (scan.text(), scan.sent()),
                    (&*plain.text, plain.sent),
                    "{at}"
                );
                matches += usize::from(got.stopped.is_some());
                held += usize::from(scan.sent() < scan.text().len());
            }
        }
        assert!(
            matches > 1000 && held > 1000,
            "{matches} matches, {held} held"
        );
    }

    #[test]
    fn holds_partial_and_cuts_match() {
        let mut s = StopScan::new(vec!["END".into()]);
        assert_eq!(s.push("abc E").send, "abc ");
        assert_eq!(s.push("N").send, "");
        let p = s.push("Dxyz");
        assert_eq!(p.send, "");
        assert_eq!(p.stopped.as_deref(), Some("END"));
        assert_eq!(s.text(), "abc ");
    }

    #[test]
    fn releases_a_false_start() {
        let mut s = StopScan::new(vec!["END".into()]);
        assert_eq!(s.push("E").send, "");
        assert_eq!(s.push("x").send, "Ex");
        assert_eq!(s.push("EN").send, "");
        assert_eq!(s.finish(), "EN");
        assert_eq!(s.text(), "ExEN");
    }
}
