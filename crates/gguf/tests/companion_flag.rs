//! The command line's one Engram table file ([`name_companion`]) is a setting of the whole process,
//! which every later [`gguf::Split::open`] reads: its test has a process of its own, and no other test
//! may stand beside it here.

use gguf::engram::{COMPANION_FLAG, name_companion};

#[test]
fn the_flag_names_one_file_a_process() {
    let d = std::env::temp_dir().join(format!("engram-flag-{}", std::process::id()));
    std::fs::create_dir_all(&d).unwrap();
    let (a, b) = (&d.join("a.gguf"), &d.join("b.gguf"));
    // A path that is no file is refused where it is given, and is not the process's.
    let e = name_companion(a).unwrap_err().to_string();
    assert!(e.contains("is not a file") && e.contains("a.gguf"), "{e}");
    for p in [a, b] {
        std::fs::write(p, b"GGUF").unwrap();
    }
    name_companion(a).unwrap();
    name_companion(a).unwrap();
    let e = name_companion(b).unwrap_err().to_string();
    std::fs::remove_dir_all(&d).unwrap();
    assert!(e.contains("a.gguf") && e.contains("b.gguf"), "{e}");
    assert!(e.contains(COMPANION_FLAG), "{e}");
}
