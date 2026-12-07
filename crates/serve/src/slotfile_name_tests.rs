//! The name rule's clauses added with the second review: each has its own error, its own message, a
//! case that only it refuses and a mutant it fails.

use super::{
    DECOMPOSED_CHARS, FORMAT_CHARS, INVISIBLE_CHARS, NameError, is_format_char,
    is_windows_device_name, valid_cache_name,
};

/// `name` made of `c` between two letters.
fn inside(c: char) -> String {
    format!("a{c}b")
}

fn chars_of(ranges: &[(u32, u32)]) -> impl Iterator<Item = char> + '_ {
    ranges
        .iter()
        .flat_map(|&(a, b)| (a..=b).filter_map(char::from_u32))
}

/// A name is composed: a combining mark (U+0300 to U+036F) and a conjoining jamo (the three blocks) are
/// refused as `Decomposed`, every code point of each block but the two the invisible clause names first
/// (U+034F, U+115F and U+1160); the composed `é` and `한` pass, so does the character just outside each
/// block. Mutants: a block dropped; a block's last code point off by one; the clause left out; the
/// clause after the invisible one (U+034F would say `Decomposed`).
#[test]
fn a_name_is_composed_no_combining_mark_and_no_conjoining_jamo() {
    for c in chars_of(&DECOMPOSED_CHARS) {
        if chars_of(&INVISIBLE_CHARS).any(|i| i == c) {
            continue;
        }
        assert_eq!(
            valid_cache_name(&inside(c)),
            Err(NameError::Decomposed),
            "U+{:04X}",
            u32::from(c)
        );
    }
    // The blocks' ends as the rule names them, not read back from the table.
    for end in [0x300, 0x36F, 0x1100, 0x11FF, 0xA960, 0xA97F, 0xD7B0, 0xD7FF] {
        let c = char::from_u32(end).expect("a scalar");
        assert_eq!(
            valid_cache_name(&inside(c)),
            Err(NameError::Decomposed),
            "U+{end:04X}"
        );
    }
    for decomposed in [
        "e\u{301}",
        "cafe\u{301}",
        "\u{1112}\u{1161}\u{11AB}",
        "\u{1112}\u{1161}\u{11AB}\u{AD6C}",
        "a\u{A960}",
        "a\u{D7B0}",
        "a\u{D7FF}",
    ] {
        assert_eq!(
            valid_cache_name(decomposed),
            Err(NameError::Decomposed),
            "{decomposed:?}"
        );
    }
    for composed in [
        "\u{E9}",
        "caf\u{E9}",
        "\u{D55C}",
        "\u{D55C}\u{AD6D}\u{C5B4}",
    ] {
        assert_eq!(valid_cache_name(composed), Ok(()), "{composed:?}");
    }
    for outside in [
        '\u{2FF}', '\u{370}', '\u{10FF}', '\u{1200}', '\u{A95F}', '\u{A980}', '\u{D7AF}',
    ] {
        assert_ne!(
            valid_cache_name(&inside(outside)),
            Err(NameError::Decomposed),
            "U+{:04X}",
            u32::from(outside)
        );
    }
    assert_eq!(
        valid_cache_name(&inside('\u{34F}')),
        Err(NameError::Invisible)
    );
    assert_eq!(
        valid_cache_name(&inside('\u{115F}')),
        Err(NameError::Invisible)
    );
    assert_eq!(
        valid_cache_name(&inside('\u{1160}')),
        Err(NameError::Invisible)
    );
}

/// Inside a name the only white space is U+0020: a no-break space, U+1680, U+2000 to U+200A, U+2028,
/// U+2029, U+202F, U+205F and U+3000 are refused as `InnerSpace` (at either end they stay `Space`, a
/// control character stays `Filename`); a space, two spaces and a space beside a dot pass. Mutants:
/// `is_whitespace` read as `is_ascii_whitespace`; U+0020 refused with the rest; the clause left out;
/// one of the listed code points missing from it.
#[test]
fn inside_a_name_the_only_white_space_is_the_space() {
    let listed = [0xA0, 0x1680, 0x2028, 0x2029, 0x202F, 0x205F, 0x3000]
        .into_iter()
        .chain(0x2000..=0x200A);
    for u in listed {
        let c = char::from_u32(u).expect("a scalar");
        assert_eq!(
            valid_cache_name(&inside(c)),
            Err(NameError::InnerSpace),
            "U+{u:04X}"
        );
        assert_eq!(
            valid_cache_name(&format!("{c}a")),
            Err(NameError::Space),
            "U+{u:04X} at an end stays the end rule's"
        );
    }
    for ok in [
        "a b",
        "a  b",
        "my cache v2",
        "a. b",
        "a .b",
        "\u{D55C} \u{AD6D}",
    ] {
        assert_eq!(valid_cache_name(ok), Ok(()), "{ok:?}");
    }
    for c in ['\t', '\n', '\u{0B}', '\u{0C}', '\r', '\u{85}'] {
        assert_eq!(
            valid_cache_name(&inside(c)),
            Err(NameError::Filename),
            "U+{:04X}: a control character is the file-name rule's",
            u32::from(c)
        );
    }
}

/// An invisible character that is not Cf is refused as `Invisible`, every code point of each range
/// (U+034F, U+115F to U+1160, U+17B4 to U+17B5, U+180B to U+180D, U+180F, U+2800, U+3164, U+FE00 to
/// U+FE0F, U+FFA0, U+E0100 to U+E01EF); the visible neighbour of each range passes the clause. Mutants:
/// a range dropped or its end off by one; the clause left out; U+FE0F (the emoji selector) allowed.
#[test]
fn an_invisible_character_that_is_not_format_is_refused() {
    let mut n = 0;
    for c in chars_of(&INVISIBLE_CHARS) {
        n += 1;
        assert_eq!(
            valid_cache_name(&inside(c)),
            Err(NameError::Invisible),
            "U+{:04X}",
            u32::from(c)
        );
    }
    assert_eq!(
        n,
        1 + 2 + 2 + 3 + 1 + 1 + 1 + 16 + 1 + 240,
        "the invisible table's size"
    );
    // The ranges' ends as the rule names them, not read back from the table.
    for end in [
        0x34F, 0x115F, 0x1160, 0x17B4, 0x17B5, 0x180B, 0x180D, 0x180F, 0x2800, 0x3164, 0xFE00,
        0xFE0F, 0xFFA0, 0xE0100, 0xE01EF,
    ] {
        let c = char::from_u32(end).expect("a scalar");
        assert_eq!(
            valid_cache_name(&inside(c)),
            Err(NameError::Invisible),
            "U+{end:04X}"
        );
    }
    for visible in [
        '\u{17B3}', '\u{17B6}', '\u{180A}', '\u{1810}', '\u{27FF}', '\u{2801}', '\u{3163}',
        '\u{3165}', '\u{FFA1}', '\u{FE10}', '\u{FDFF}',
    ] {
        assert_ne!(
            valid_cache_name(&inside(visible)),
            Err(NameError::Invisible),
            "U+{:04X}",
            u32::from(visible)
        );
    }
    for ok in ["\u{2801}", "\u{3163}\u{3165}", "\u{1F600}"] {
        assert_eq!(valid_cache_name(ok), Ok(()), "{ok:?}");
    }
}

/// The console devices are device names, and a device name is the part before the FIRST dot: `NUL.tar.gz`
/// is `NUL`. Mutants: the stem read up to the last dot (`nul.tar.gz` passes); `CONIN$` or `CONOUT$`
/// missing from the list; the compare case-sensitive.
#[test]
fn the_console_devices_and_a_stem_before_the_first_dot_are_device_names() {
    for device in [
        "CONIN$",
        "conin$",
        "CONOUT$",
        "ConOut$",
        "CONIN$.txt",
        "conout$.log",
        "nul.tar.gz",
        "NUL.tar.gz",
        "aux.a.b.c",
        "com1.x.y",
        "LPT\u{B9}.a.b",
    ] {
        assert!(is_windows_device_name(device), "{device:?}");
        assert_eq!(
            valid_cache_name(device),
            Err(NameError::Filename),
            "{device:?}"
        );
    }
    for ok in [
        "CONIN",
        "CONIN$x",
        "xCONOUT$",
        "a.nul.tar",
        "a.nul",
        "x.conin$",
        "console.log",
    ] {
        assert!(!is_windows_device_name(ok), "{ok:?}");
        assert_eq!(valid_cache_name(ok), Ok(()), "{ok:?}");
    }
}

/// Every Cf range stays refused, the joiners included: a zero-width joiner or non-joiner (U+200C,
/// U+200D) joining an emoji sequence or a Persian word is no name. The table is the 21 ranges of the 170
/// code points of Unicode 16.0's category Cf, pinned by the sum, and each range by its first and last
/// code point and by the code point just outside it (so a range dropped, shrunk or grown is red).
/// Mutants: a range of the table deleted (the review's M1: `(0x2060, 0x2064)`); a range's end moved by
/// one; the 21 entries reordered into overlap.
#[test]
fn the_format_table_is_the_170_code_points_of_cf_range_by_range() {
    assert_eq!(FORMAT_CHARS.len(), 21);
    let total: u32 = FORMAT_CHARS.iter().map(|&(a, b)| b - a + 1).sum();
    assert_eq!(total, 170, "Unicode 16.0 has 170 characters of category Cf");
    let sorted = FORMAT_CHARS.windows(2).all(|w| w[0].1 < w[1].0);
    assert!(sorted, "the ranges are in order and apart");
    for (i, &(a, b)) in FORMAT_CHARS.iter().enumerate() {
        for (what, u) in [("first", a), ("last", b)] {
            let c = char::from_u32(u).expect("a scalar");
            assert!(is_format_char(c), "range {i}: its {what} U+{u:04X}");
            assert_eq!(
                valid_cache_name(&inside(c)),
                Err(NameError::Format),
                "range {i}: its {what} U+{u:04X}"
            );
        }
        for u in [a - 1, b + 1] {
            let inside_another = FORMAT_CHARS.iter().any(|&(x, y)| (x..=y).contains(&u));
            let c = char::from_u32(u).expect("a scalar");
            assert_eq!(
                is_format_char(c),
                inside_another,
                "range {i}: U+{u:04X} beside it is not of category Cf"
            );
        }
    }
    for joined in [
        "\u{1F468}\u{200D}\u{1F469}\u{200D}\u{1F467}",
        "\u{1F3F3}\u{FE0F}\u{200D}\u{1F308}",
        "\u{645}\u{200C}\u{6CC}",
    ] {
        let e = valid_cache_name(joined).expect_err("a joined sequence is no name");
        assert!(
            matches!(e, NameError::Format | NameError::Invisible),
            "{joined:?}: {e:?}"
        );
    }
    for zw in ['\u{200C}', '\u{200D}'] {
        assert_eq!(valid_cache_name(&inside(zw)), Err(NameError::Format));
    }
}

/// Each new clause tells the client what to send.
#[test]
fn the_new_clauses_say_what_to_do() {
    for (e, parts) in [
        (NameError::Decomposed, &["composed", "NFC", "U+0300"][..]),
        (NameError::InnerSpace, &["white space", "U+0020"][..]),
        (
            NameError::Invisible,
            &["invisible", "variation selector"][..],
        ),
    ] {
        for part in parts {
            assert!(e.to_string().contains(part), "{e:?} lacks {part:?}: {e}");
        }
    }
}
