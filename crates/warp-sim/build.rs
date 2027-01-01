//! Copies of `crates/gpu/src/route_pick.rs` with one defect planted in each, for `tests/route_pick.rs`: a module a
//! defect, and the list of them as the macro `planted!`. A defect whose place is no longer in the source gets no module
//! and stands in `NO_PLACE`, which a test holds empty.

use std::fmt::Write;
use std::path::Path;

const SOURCE: &str = "../gpu/src/route_pick.rs";

/// A defect: its name, what of the source it replaces by what, each text once in it, and what the first case it turns red
/// says.
struct Defect {
    name: &'static str,
    edits: &'static [(&'static str, &'static str)],
    red: &'static [&'static str],
}

const DEFECTS: &[Defect] = &[
    Defect {
        name: "the write-back ahead of the barrier",
        edits: &[
            (
                "    warp::sync_mask(u32::MAX);\n    // Warp-uniform: `listed`",
                "    // Warp-uniform: `listed`",
            ),
            (
                "        return false;\n    }\n",
                "        return false;\n    }\n    warp::sync_mask(u32::MAX);\n",
            ),
        ],
        red: &["128 experts, random, 32 by list, schedule 3: ids"],
    },
    Defect {
        name: "equal entries in no order",
        edits: &[("a.0 + u32::from(a.1 < b.1) > b.0", "a.0 > b.0")],
        red: &["tied, 1 by list", "entry 0 of an output is lane 0's"],
    },
    Defect {
        name: "no write-back ahead of the rounds",
        edits: &[(
            "unsafe { *words.add(lane as usize + 32 * j) = v[j] };",
            "let _ = v[j];",
        )],
        red: &["random, 32 by list, schedule 0: ids"],
    },
    Defect {
        name: "a small exp not told",
        edits: &[(
            "small |= (e[j] != 0.0) & (e[j] < QUOTIENT_FLOOR);",
            "small |= false;",
        )],
        red: &["denormal", "probabilities"],
    },
    Defect {
        name: "the winner's key left",
        edits: &[("{ 0 } else { v[j] }", "{ v[j] } else { v[j] }")],
        red: &["8 of 16 selected, signed, schedule 0: ids"],
    },
    Defect {
        name: "no one added to a probability's bits",
        edits: &[(".to_bits() + 1;", ".to_bits();")],
        red: &["random, 2 by rounds, schedule 0: weights"],
    },
    Defect {
        name: "a negative value's key not turned",
        edits: &[("0x8000_0000 - size", "size")],
        red: &["8 of 16 selected, masked, schedule 0: ids"],
    },
    Defect {
        name: "-inf a key under the smaller id",
        edits: &[("(!LARGER_ID & (v == f32::NEG_INFINITY))", "false")],
        red: &["10 of 512 selected, masked, schedule 0: ids"],
    },
    Defect {
        name: "a NaN a key",
        edits: &[("v.is_nan() |", "false |")],
        red: &["8 of 16 selected, some NaN, schedule 0: ids"],
    },
    Defect {
        name: "the lowest hit under the larger id",
        edits: &[("(31 - hit.leading_zeros())", "hit.trailing_zeros()")],
        red: &["6 of 128 selected, tied, schedule 0: ids"],
    },
    Defect {
        name: "the highest hit under the smaller id",
        edits: &[(
            "lane + 32 * hit.trailing_zeros()",
            "lane + 32 * (31 - hit.leading_zeros())",
        )],
        red: &["10 of 512 selected, tied, schedule 0: ids"],
    },
    Defect {
        name: "an empty round's id kept",
        edits: &[("if top != 0 { e } else { 0 }", "e")],
        red: &["8 of 16 selected, two, schedule 0: ids"],
    },
    Defect {
        name: "a value that is not finite not refused",
        edits: &[("warp::any(!finite)", "false")],
        red: &["8 of 16 selected, some NaN, schedule 0: weights"],
    },
    Defect {
        name: "an entry past the experts read",
        edits: &[("|| e < E", "|| true")],
        red: &["8 of 16 selected, signed, schedule 0: ids"],
    },
];

fn main() {
    println!("cargo::rerun-if-changed=build.rs");
    println!("cargo::rerun-if-changed={SOURCE}");
    let source = std::fs::read_to_string(SOURCE).expect("route_pick.rs");
    // A Windows checkout may hold CRLF.
    let source = source.replace("\r\n", "\n");
    // Its host tests are the unplanted file's.
    let source = source.split("\n#[cfg(test)]").next().expect("a first part");
    let out = std::env::var("OUT_DIR").expect("cargo sets OUT_DIR");
    let (mut modules, mut list, mut no_place) = (String::new(), String::new(), Vec::new());
    for (i, d) in DEFECTS.iter().enumerate() {
        let mut text = source.to_owned();
        if d.edits
            .iter()
            .any(|(old, _)| source.matches(old).count() != 1)
        {
            no_place.push(d.name);
            continue;
        }
        for (old, new) in d.edits {
            text = text.replace(old, new);
        }
        let file = Path::new(&out).join(format!("planted{i}.rs"));
        std::fs::write(&file, text).expect("a planted copy");
        writeln!(
            modules,
            "#[path = {file:?}]\n#[allow(warnings, clippy::all)]\nmod planted{i};"
        )
        .expect("a module");
        writeln!(list, "$run!(planted{i}, {:?}, {:?});", d.name, d.red).expect("a row");
    }
    let text = format!(
        "{modules}\n/// `$run!(module, name, first red case)` for every planted defect.\n\
         macro_rules! planted {{ ($run:ident) => {{ {list} }}; }}\n\
         /// The defects whose place is not in the source.\nconst NO_PLACE: &[&str] = &{no_place:?};\n"
    );
    std::fs::write(Path::new(&out).join("planted.rs"), text)
        .expect("the list of the planted copies");
}
