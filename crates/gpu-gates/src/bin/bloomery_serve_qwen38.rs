//! `bloomery-serve-qwen38` — the llama-server-compatible HTTP API on the
//! Qwen3.8-Flash-Next (qwen4exp) engine: [`qwen38`]'s seat, whose module doc
//! holds the contract (the flags, the records, the keep rule and the exit
//! codes). `bloomery-serve --model qwen38` serves the same seat. llama-server's placement flags,
//! their `LLAMA_ARG_*` variables and `--list-devices` are read as `bloomery-serve` reads them
//! (`bloomery_gpu_gates::llama_launch`), and its events and exit codes are `bloomery-serve`'s
//! (`bloomery_gpu_gates::seat_bin`).

#[cfg(feature = "gpu")]
const NAME: &str = "bloomery-serve-qwen38";

#[cfg(feature = "gpu")]
fn main() -> std::process::ExitCode {
    // Before any x86-64-v3 code: `seat_bin::main` is not inlined, so `main` holds nothing but the
    // two calls.
    #[cfg(target_arch = "x86_64")]
    serve::preflight::cpu_gate(NAME);
    bloomery_gpu_gates::seat_bin::main(&bloomery_gpu_gates::seat_bin::Seat {
        name: NAME,
        word: "qwen38",
        check: |args, read_levers, from_repo| qwen38::check(args, read_levers, from_repo).map(drop),
        run: qwen38::run,
    })
}

#[cfg(feature = "gpu")]
#[path = "shared/serve_seats/qwen38.rs"]
mod qwen38;

// The expert stream's rule the seat runs, its sibling as in `bloomery-serve`.
#[cfg(feature = "gpu")]
#[path = "shared/xstream_rule.rs"]
mod xstream_rule;

// The elastic expert tenant's record lines, printed by the seat's settle.
#[path = "shared/elastic.rs"]
mod elastic;

// The seats' one owner of a checkpoint folder's open, a sibling of the seat as in `bloomery-serve`.
#[cfg(feature = "gpu")]
#[path = "shared/serve_seats/folder.rs"]
#[allow(
    dead_code,
    reason = "this binary opens a Qwen3.8 folder alone: the checked open is what it reads"
)]
mod folder;

// A Qwen3.8 checkpoint folder, which the seat opens, a sibling of the seat as in `bloomery-serve`.
#[cfg(feature = "gpu")]
#[path = "shared/serve_seats/qwen38_folder.rs"]
mod qwen38_folder;

// The seats' MTP drafts, one a resident slot, a sibling of the seat as in
// `bloomery-serve`.
#[cfg(feature = "gpu")]
#[path = "shared/serve_seats/drafted.rs"]
mod drafted;

// The owner of the DFlash2/DSpark draft (`super::served`), a sibling of the
// seat as in `bloomery-serve`.
#[cfg(feature = "gpu")]
#[path = "shared/serve_seats/served.rs"]
#[allow(dead_code, reason = "only ServedSpark is read by this seat")]
mod served;

#[cfg(feature = "gpu")]
#[path = "shared/ds41_dspark.rs"]
#[allow(dead_code, reason = "ds41_draft.rs imports crate::dspark")]
mod dspark;

#[cfg(feature = "gpu")]
#[path = "shared/ds41_draft.rs"]
#[allow(dead_code, reason = "served.rs imports crate::draft::Draft")]
mod draft;

// The seats' one owner of a round run as passes, a sibling of the seat as
// in `bloomery-serve`: this seat's drafted rounds run through it
// (`step_round`), and so do its plain rounds on a load that drafts nothing
// or drafts with the MTP draft; the qwen3 seat's plain ones on every load.
#[cfg(feature = "gpu")]
#[path = "shared/serve_seats/rounds.rs"]
pub mod rounds;

// The seat's refusal and cut rules, pure functions of its feed (the seat's module
// doc holds the contract). They are
// tested here, in the per-model binary's root: a test inside the seat would also
// build in `bloomery-serve`, which includes it.
#[cfg(all(test, feature = "gpu"))]
mod tests {
    use bloomery_gpu::arch::qwen3moe::Prompt38;
    use bloomery_gpu::kv_format::{KvChoice, KvFrom, KvQ8};
    use bloomery_gpu_gates::GateError;
    use bloomery_levers::{Draft38Off, DraftWord};
    use model::placement::workstation::{A6000, RTX_3090};

    use super::qwen38::{
        ACTS_ON, Feed38, Kind38, Place38, folder_draft_for, kv_format_set, kv_spill38, prompt_cuts,
        refuse_feed, refuse_lookup_feed, refuse_media_feed, setup38,
    };

    const STEPS: Feed38 = Feed38 {
        prompt: Prompt38::Step,
        traced: false,
    };
    const TRACED: Feed38 = Feed38 {
        prompt: Prompt38::Step,
        traced: true,
    };
    const BATCH_TRACED: Feed38 = Feed38 {
        prompt: Prompt38::Auto,
        traced: true,
    };
    const BATCH: Feed38 = Feed38 {
        prompt: Prompt38::Auto,
        traced: false,
    };

    /// The refusal `refuse_feed` gives, or a panic naming the call that
    /// passed.
    fn refused(feed: Feed38, run: (usize, bool), residency: Option<&str>) -> String {
        match refuse_feed(feed, run, residency) {
            Err(e) => e.to_string(),
            Ok(()) => panic!("refused nothing: slots {}, draft {}", run.0, run.1),
        }
    }

    /// The seat reads `--place` as the shared grammar with the one tier card
    /// its body serves. The words it took before (`a`, `gate`, `bp`) parse to
    /// the same placement and kind; a card list of this workstation's cards
    /// spelled as an alias is that alias, and a list of other cards or of
    /// ordinals now parses, its kind read by structure (a tier card is `bp`,
    /// the word `gate` the gate card, any other single card `a` on that
    /// card's own bytes). What the body cannot serve (`tp`, more than one tier card, a word no card or
    /// ordinal spells) is refused by name at parse.
    #[test]
    fn the_place_word_is_the_shared_grammar_with_the_qwen38_tier_count() {
        for (word, kind, cards) in [
            ("a", Kind38::A, vec![A6000.name]),
            ("gate", Kind38::Gate, vec![RTX_3090.name]),
            ("bp", Kind38::Bp, vec![A6000.name, RTX_3090.name]),
        ] {
            let p = Place38::parse(word).unwrap_or_else(|e| panic!("{word}: {e}"));
            assert_eq!(
                (p.kind, p.name(), p.cards.cards()),
                (kind, word, cards),
                "{word}"
            );
            assert_eq!(p.tiered(), kind == Kind38::Bp, "{word}");
            assert_eq!(p.stage_a(), kind != Kind38::Gate, "{word}");
        }
        for (spelled, alias) in [("a6000", "a"), ("3090", "gate"), ("a6000+3090", "bp")] {
            let p = Place38::parse(spelled).unwrap_or_else(|e| panic!("{spelled}: {e}"));
            let q = Place38::parse(alias).expect(alias);
            assert_eq!((p.kind, p.name()), (q.kind, q.name()), "{spelled}");
        }
        for (word, kind, cards) in [
            ("cuda1", Kind38::A, vec!["cuda1"]),
            ("cuda0", Kind38::A, vec!["cuda0"]),
            ("cuda1+cuda0", Kind38::Bp, vec!["cuda1", "cuda0"]),
            ("0+1", Kind38::Bp, vec!["cuda0", "cuda1"]),
            ("3090+a6000", Kind38::Bp, vec![RTX_3090.name, A6000.name]),
        ] {
            let p = Place38::parse(word).unwrap_or_else(|e| panic!("{word}: {e}"));
            assert_eq!(
                (p.kind, p.name(), p.cards.cards()),
                (kind, word, cards),
                "{word}"
            );
            assert_eq!(p.tiered(), kind == Kind38::Bp, "{word}");
            assert_eq!(p.stage_a(), kind != Kind38::Gate, "{word}");
        }
        for (word, why) in [
            ("tp", "--place tp: a tensor-parallel run"),
            (
                "cuda0+cuda1+cuda2",
                "--place cuda0+cuda1+cuda2: 2 expert tier cards, and the qwen4exp body serves 1 at most",
            ),
            ("b2", "--place is a, gate, bp"),
        ] {
            let e = Place38::parse(word).expect_err(word).to_string();
            assert!(e.starts_with(why), "{word}: {e}");
        }
    }

    #[test]
    fn a_route_trace_takes_only_the_step_feed() {
        let why = refused(BATCH_TRACED, (1, false), None);
        assert!(why.contains("set BLOOMERY_PREFILL=steps"), "{why}");
        refuse_feed(TRACED, (1, false), None).expect("a trace on the step feed of one plain slot");
    }

    #[test]
    fn a_route_trace_takes_no_mtp_draft() {
        let why = refused(TRACED, (1, true), None);
        assert!(why.contains("refused beside BLOOMERY_DRAFT=mtp"), "{why}");
    }

    #[test]
    fn a_route_trace_takes_one_slot() {
        let why = refused(TRACED, (2, false), None);
        assert!(
            why.contains("--parallel 2 puts another sequence's steps"),
            "{why}"
        );
    }

    #[test]
    fn a_route_trace_takes_no_residency_word_but_off() {
        let why = refused(TRACED, (1, false), Some("mid-p40-s1"));
        assert!(
            why.contains("BLOOMERY_RESIDENCY=mid-p40-s1 moves the slot map"),
            "{why}"
        );
    }

    #[test]
    fn the_lookup_draft_takes_only_the_batched_feed_untraced() {
        for feed in [STEPS, TRACED, BATCH_TRACED] {
            let why = refuse_lookup_feed(feed)
                .expect_err("the lookup beside a one-row feed")
                .to_string();
            assert!(why.contains("BLOOMERY_DRAFT=lookup verifies"), "{why}");
        }
        refuse_lookup_feed(BATCH).expect("the lookup on the batched feed");
    }

    #[test]
    fn the_step_feed_takes_no_mtp_draft() {
        let why = refused(STEPS, (1, true), None);
        assert!(
            why.contains("BLOOMERY_PREFILL=steps feeds a prompt one step an id"),
            "{why}"
        );
        assert!(why.contains("set BLOOMERY_DRAFT=off"), "{why}");
    }

    #[test]
    fn the_step_feed_takes_no_residency_word_but_off() {
        let why = refused(STEPS, (1, false), Some("mid-p40-s1"));
        assert!(
            why.contains("BLOOMERY_RESIDENCY=mid-p40-s1 beside BLOOMERY_PREFILL=steps"),
            "{why}"
        );
    }

    #[test]
    fn a_step_fed_prompt_is_never_cut() {
        let marks = [10, 40];
        assert_eq!(prompt_cuts(Prompt38::Auto, 0, 60, &marks), marks);
        assert!(prompt_cuts(Prompt38::Step, 0, 60, &marks).is_empty());
    }

    /// An image load enters a span's rows only through the ubatch walk's media call, so the step
    /// feed is refused beside `--mmproj`, by name and with its way out.
    #[test]
    fn a_media_load_takes_no_step_feed() {
        let why = refuse_media_feed(STEPS)
            .expect_err("the step feed beside --mmproj")
            .to_string();
        assert!(
            why.contains("--mmproj with BLOOMERY_PREFILL=steps"),
            "{why}"
        );
        assert!(why.contains("set BLOOMERY_PREFILL=batch"), "{why}");
        refuse_media_feed(BATCH).expect("the ubatch walk takes a media call");
    }

    // PIN(2026-10-30): the two cases that held a media load refusing a set `mtp` draft and turning
    // an unset one off are gone with that rule: an image load drafts by the text load's rule, its
    // draft walks reading each sequence's rotation table and a span's rows (`Mtp38::store_rows`).

    /// A checkpoint folder's own MTP layer drafts when the draft's reader takes it. A folder
    /// without one, a layer its preparation refuses, and a prepared layer the reader refuses
    /// each refuse a set `mtp` naming the refusal, turn an unset draft off with the refusal as
    /// its reason (the target served), and keep a set `off` as set. Mutant: the reader's refusal
    /// dropped (the prepared layer drafts) or propagated (the load refused).
    #[test]
    fn a_folder_load_refuses_a_set_mtp_draft_and_turns_an_unset_one_off() {
        let layout = gguf::write::Layout::new(&[], Vec::new()).unwrap();
        let header = || gguf::Split::header_only("mtp".into(), &layout).unwrap();
        let ask = |layer: &Result<Option<gguf::Split>, String>,
                   reader: Result<(), &str>,
                   word: Option<DraftWord>,
                   run: (bool, Option<Draft38Off>)| {
            folder_draft_for(layer, |_| reader.map_err(GateError::from), word, run)
        };
        let (f32, missing) = (
            "mtp.fc_embedding.weight is stored F32",
            "blk.48.attn_q.weight is not in the draft file",
        );
        for (layer, reader, why) in [
            (Ok(None), Ok(()), Draft38Off::Folder),
            (
                Err(f32.to_string()),
                Ok(()),
                Draft38Off::FolderMtp { why: f32.into() },
            ),
            (
                Ok(Some(header())),
                Err(missing),
                Draft38Off::FolderMtp {
                    why: missing.into(),
                },
            ),
        ] {
            let e = ask(&layer, reader, Some(DraftWord::Mtp), (true, None))
                .expect_err("BLOOMERY_DRAFT=mtp without a folder MTP layer the draft reads")
                .to_string();
            assert!(
                e.contains("BLOOMERY_DRAFT=mtp with a checkpoint folder"),
                "{e}"
            );
            if let Draft38Off::FolderMtp { why } = &why {
                assert!(e.contains(why.as_str()), "{e}");
            }
            let off = ask(&layer, reader, None, (true, None)).unwrap();
            assert_eq!(off, (false, Some(why)));
            let set = ask(
                &layer,
                reader,
                Some(DraftWord::Off),
                (false, Some(Draft38Off::Set)),
            )
            .unwrap();
            assert_eq!(set, (false, Some(Draft38Off::Set)));
        }
        let layer = Ok(Some(header()));
        for word in [None, Some(DraftWord::Mtp)] {
            assert_eq!(
                ask(&layer, Ok(()), word, (true, None)).unwrap(),
                (true, None)
            );
        }
    }

    /// The `setup` line names the context's rule, the cache's format with what chose it, and a
    /// draft a rule turned off with its reason: the yield's card bytes and the positions a slot
    /// gets either way.
    #[test]
    fn setup_names_the_context_rule_and_why_the_draft_is_off() {
        use bloomery_levers::{Reserve, RungCost};
        use model::placement::ctx_ask::{Rule, Short, Side};
        let fitted = Rule::Fitted {
            from: 262_144,
            short: Short {
                on: Side::Card,
                need: 9,
                room: 8,
            },
        };
        let y = RungCost::of(Reserve::Draft, 4096, 69_632, 2_842_413_228).expect("a yield");
        let off = Draft38Off::Yield(y);
        let change = "--parallel N sets the slots, --ctx-size N their context and \
                      --cache-type-k/-ctk and --cache-type-v/-ctv the KV cache";
        assert_eq!(
            setup38(
                (false, false, false, false),
                Some(&off),
                (1, 69_632, fitted),
                KvChoice {
                    kv: KvQ8::F16,
                    from: KvFrom::Default
                }
            )
            .line(),
            format!(
                "setup draft=off slots=1 ctx=69632 ctx_rule=fitted cache=f16 \
                 cache_from=default (the draft is off, unset: the draft's 2842413228 B on the \
                 card leave a slot 4096 positions; without the draft a slot takes 69632; \
                 BLOOMERY_DRAFT=mtp drafts with the MTP layer; {change})"
            )
        );
        assert_eq!(
            setup38(
                (true, false, false, true),
                None,
                (1, 262_144, Rule::Target),
                KvChoice {
                    kv: KvQ8::Q8,
                    from: KvFrom::Flag
                }
            )
            .line(),
            format!(
                "setup draft=mtp draft_from=folder slots=1 ctx=262144 ctx_rule=target cache=q8_0 \
                 cache_from=flag (BLOOMERY_DRAFT=off serves without the draft, \
                 BLOOMERY_MTP_DRAFT=FILE drafts from a draft file; {change})"
            )
        );
        // The DSpark draft is named as the draft in force, as its `load draft=dflash2` record does,
        // whatever reason the MTP draft's rule gave for its own.
        assert_eq!(
            setup38(
                (false, false, true, false),
                Some(&off),
                (1, 262_144, Rule::Target),
                KvChoice {
                    kv: KvQ8::F16,
                    from: KvFrom::Default
                }
            )
            .line(),
            format!(
                "setup draft=dspark draft_from=file slots=1 ctx=262144 ctx_rule=target cache=f16 \
                 cache_from=default (BLOOMERY_DRAFT=off serves without the draft, \
                 BLOOMERY_DRAFT=mtp drafts with the MTP layer; {change})"
            )
        );
    }

    /// The `kv spill` hint is the default format's alone: no flag and no lever is still the f16
    /// cache from the default, and a flag or the lever, whichever word it holds, is the user's
    /// own choice, which gets no hint.
    ///
    /// Mutant: `kv_format_set` always false reds the second half.
    #[test]
    fn the_kv_hint_is_asked_of_the_default_cache_only() {
        let default = KvChoice::choose(None, None).expect("no flag and no lever is the default");
        assert_eq!(
            (default.kv, default.from),
            (KvQ8::F16, KvFrom::Default),
            "the default cache is still f16"
        );
        assert!(!kv_format_set(default));
        for (flag, lever) in [
            (Some("q8_0"), None),
            (Some("f16"), None),
            (None, Some("q8_0")),
            (None, Some("f16")),
        ] {
            let set = KvChoice::choose(flag, lever).expect("a cache format");
            assert!(kv_format_set(set), "flag {flag:?}, lever {lever:?}");
        }
    }

    /// The `kv spill` line is the hint's numbers and a sentence made of them: the card's free
    /// bytes it read and the draft's growth, where f16 stops on the card, the host bytes at the
    /// context, and q8_0 either holding the slot whole or stopping at its own position; the
    /// sentence names those positions and no other number but the formats' own names. A load with
    /// the card copy a prompt reads host K/V from says what the card holds beside it.
    ///
    /// FAIL-first: a line that leaves the copy out prints the first reading's host bytes.
    #[test]
    fn the_kv_spill_line_says_the_hints_positions() {
        use model::placement::slots::{KvOnCard, KvSpill};

        let spill = |q8: KvOnCard| KvSpill {
            ctx: 262_144,
            f16: KvOnCard {
                positions: 167_936,
                host_bytes: 1_927_168_000,
            },
            q8,
        };
        let beside = KvOnCard {
            positions: 141_722,
            host_bytes: 2_464_038_912,
        };
        let cost = "on the card, at a small cost in shallow prompt speed and with output that \
                    differs from f16's)";
        let whole = kv_spill38(
            &spill(KvOnCard {
                positions: 262_144,
                host_bytes: 0,
            }),
            Some(&beside),
            (6_028_328_960, 0),
            None,
        )
        .line();
        assert_eq!(
            whole,
            format!(
                "kv spill cache=f16 slot_ctx=262144 card_free=6028328960 draft_grow=0 \
                 on_card_positions=167936 host_bytes_at_ctx=2464038912 q8_0=fits (past about \
                 167936 positions of a slot K/V pages go to the host: the decode reads them there \
                 and a long prompt through a card copy, beside which the card holds about 141722 \
                 positions; --cache-type-k q8_0 keeps all 262144 positions of a slot {cost}"
            )
        );
        let short = kv_spill38(
            &spill(KvOnCard {
                positions: 229_376,
                host_bytes: 1_000_000,
            }),
            None,
            (6_028_328_960, 0),
            Some(2_264_924_160),
        )
        .line();
        assert_eq!(
            short,
            format!(
                "kv spill cache=f16 slot_ctx=262144 card_free=6028328960 draft_grow=0 \
                 experts_give=2264924160 on_card_positions=167936 host_bytes_at_ctx=1927168000 \
                 q8_0=spills at 229376 \
                 (past about 167936 positions of a slot K/V pages go to the host: the prompt and \
                 the decode read them there; --cache-type-k q8_0 keeps 229376 positions of a slot \
                 {cost}"
            )
        );
        for line in [&whole, &short] {
            let sentence = line.split_once(" (").expect("a sentence").1;
            let words = sentence.replace("f16", "").replace("q8_0", "");
            let numbers: Vec<&str> = words
                .split(|c: char| !c.is_ascii_digit())
                .filter(|n| !n.is_empty())
                .collect();
            assert!(
                numbers
                    .iter()
                    .all(|n| ["167936", "141722", "262144", "229376"].contains(n)),
                "a number the plan did not give: {numbers:?} in {line}"
            );
        }
    }

    // PIN(2026-10-29): the unset draft drafts on any slot count (a sampled request's window
    // rides the round's one pass), so the slot rule `draft_for_slots`, its `Draft38Off::Slots`
    // and their test are gone; gate_qwen38_serve's `draft_unset_drafts_on_two_slots` holds the
    // two-slot load.

    #[test]
    fn the_batch_feed_without_a_trace_refuses_nothing() {
        refuse_feed(BATCH, (2, true), Some("mid-p40-s1"))
            .expect("the seat's own feed beside every other lever");
    }

    // PIN(2026-10-23): no round falls back to keep slot 0's refresh (a pass without slot 0
    // walks into its first slot's own rows, `Body38::enqueue_slots`), so the arena model of
    // that rule is gone; gate_qwen4exp_mtp's (z) plain rounds pin slot 0's draft on the card.

    /// Every accessor the seat calls on `Levers`, with the levers it reads.
    const READS: &[(&str, &[&str])] = &[
        ("autotune", &[bloomery_levers::AUTOTUNE]),
        ("bulk_prompt", &[bloomery_levers::BULK_PROMPT]),
        ("bulk_route", &[bloomery_levers::BULK_ROUTE]),
        ("bulk_walk", &[bloomery_levers::BULK_WALK]),
        ("draft", &[bloomery_levers::DRAFT]),
        ("draft_word", &[bloomery_levers::DRAFT]),
        ("draft_store_cap", &[bloomery_levers::DRAFT_STORE_CAP]),
        ("elastic", &[bloomery_levers::ELASTIC]),
        (
            "host",
            &[
                bloomery_levers::HOST_POPULATE,
                bloomery_levers::HOST_LOCK,
                bloomery_levers::CARD_DONTNEED,
                bloomery_levers::R8,
            ],
        ),
        ("host_lanes", &[bloomery_levers::HOST_LANES]),
        ("kv_host_set", &[bloomery_levers::KV_HOST]),
        ("mtp_draft", &[bloomery_levers::MTP_DRAFT]),
        ("mtp_head_rows", &[bloomery_levers::MTP_HEAD_ROWS]),
        ("mtp_width", &[bloomery_levers::MTP_WIDTH]),
        ("pass_weights", &[bloomery_levers::PASS_WEIGHTS]),
        ("pin_main", &[bloomery_levers::PIN_MAIN]),
        ("prefill", &[bloomery_levers::PREFILL]),
        ("prompt_yield", &[bloomery_levers::PROMPT_YIELD]),
        ("qwen38_hc_q8", &[bloomery_levers::QWEN38_HC]),
        ("qwen38_narrow_bf16", &[bloomery_levers::QWEN38_NARROW]),
        ("qwen38_experts", &[bloomery_levers::QWEN38_EXPERTS]),
        ("qwen3_kv_set", &[bloomery_levers::QWEN3_KV]),
        ("residency", &[bloomery_levers::RESIDENCY]),
        ("route_trace", &[bloomery_levers::ROUTE_TRACE]),
        ("schema_jump", &[bloomery_levers::SCHEMAJUMP]),
        ("screen", &[bloomery_levers::SCREEN]),
        ("step_stats", &[bloomery_levers::STEP_STATS]),
        ("xstream", &[bloomery_levers::XSTREAM]),
    ];

    /// The levers `PlanLevers::from_levers_with` reads for the seat's plans.
    const PLAN_READS: &[&str] = &[
        bloomery_levers::CARD_BUDGET,
        bloomery_levers::CARD_EXPERTS_CAP,
        bloomery_levers::KV_FLOOR,
    ];

    /// Each helper the seat calls that reads levers through the seat's
    /// `Levers` itself, with the levers it reads: the seat's own text names
    /// the call, not the accessor.
    const HELPER_READS: &[(&str, &[&str])] = &[
        ("qwen38_levers::kv_default_at(", &[bloomery_levers::KV_HOST]),
        (
            "RouteDials::from_levers(",
            &[bloomery_levers::ROUTE_RESIDENT_BONUS],
        ),
    ];

    /// Each call of the seat that reads a Direct lever in place, with the lever.
    const DIRECT_READS: &[(&str, &str)] = &[(
        "ubatch_rule(a.",
        bloomery_gpu::arch::qwen3moe::ubatch::UBATCH_ENV,
    )];

    #[test]
    fn the_levers_list_is_the_levers_the_seat_reads() {
        let src = include_str!("shared/serve_seats/qwen38.rs");
        let mut called = std::collections::BTreeSet::new();
        for (at, _) in src.match_indices("levers.") {
            let own = src[..at]
                .chars()
                .next_back()
                .is_none_or(|c| !(c.is_ascii_alphanumeric() || c == '_'));
            let rest = &src[at + "levers.".len()..];
            let name: String = rest
                .chars()
                .take_while(|c| c.is_ascii_alphanumeric() || *c == '_')
                .collect();
            if own && rest[name.len()..].starts_with('(') {
                called.insert(name);
            }
        }
        let mut read = std::collections::BTreeSet::new();
        for name in &called {
            let Some((_, levers)) = READS.iter().find(|(a, _)| a == name) else {
                panic!("the seat calls levers.{name}(): add its levers to READS and to ACTS_ON");
            };
            read.extend(levers.iter().copied());
        }
        for (accessor, _) in READS {
            assert!(
                called.contains(*accessor),
                "READS names levers.{accessor}(), which the seat no longer calls"
            );
        }
        read.extend(PLAN_READS.iter().copied());
        for (call, levers) in HELPER_READS {
            assert!(
                src.contains(call),
                "the seat no longer calls {call}: drop its levers from HELPER_READS"
            );
            read.extend(levers.iter().copied());
        }
        for (call, lever) in DIRECT_READS {
            assert!(
                src.contains(call),
                "the seat no longer calls {call}: drop {lever}"
            );
            read.insert(*lever);
        }
        for lever in &read {
            assert!(
                ACTS_ON.contains(lever),
                "{lever} is read by the seat but not in ACTS_ON"
            );
        }
        for lever in ACTS_ON {
            assert!(
                read.contains(lever),
                "{lever} is in ACTS_ON but the seat reads no such lever"
            );
        }
    }
}
