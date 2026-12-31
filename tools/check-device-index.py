#!/usr/bin/env python3
"""A plain function that reads the thread's index: `thread::index_1d` (2d, 3d) is a host stub outside a `#[kernel]` or
`#[device]` function, which only the device compiler refuses, on a box and minutes into a build. This reads the source
instead, in well under a second. A call in a `macro_rules!` body is left to the function that expands it.

    check-device-index.py [ROOT]      every crates/**/*.rs under ROOT (the repo)
    check-device-index.py --self-test
"""
import pathlib
import re
import sys

CALL = re.compile(r"\bthread::index_[123]d\b")
OWNER = re.compile(r"^\s*(?:pub(?:\([^)]*\))?\s+)?(?:const\s+)?(?:unsafe\s+)?(?:extern\s+\"C\"\s+)?fn\s+(\w+)|^\s*macro_rules!")
DEVICE = re.compile(r"#\[(?:\w+::)*(?:kernel|device)\b")


def bare(text):
    """(line, function) of every index read in a function that is no device function."""
    lines = text.split("\n")
    found = []
    for i, line in enumerate(lines):
        if line.lstrip().startswith("//") or not CALL.search(line.split("//")[0]):
            continue
        j = i
        while j >= 0 and not OWNER.match(lines[j]):
            j -= 1
        if j < 0 or lines[j].lstrip().startswith("macro_rules!"):
            continue
        k = j - 1
        # The item's attributes and docs: up to the blank line or the end of the item before it.
        while k >= 0 and lines[k].strip() and lines[k].strip() not in ("}", "};", "$("):
            k -= 1
        if not DEVICE.search("\n".join(l for l in lines[k + 1 : j] if not l.lstrip().startswith("//"))):
            found.append((i + 1, OWNER.match(lines[j]).group(1)))
    return found


def self_test():
    kernel = "#[kernel]\n#[launch_bounds(256)]\npub fn k(w: &[u32]) {\n    let t = thread::index_1d().get();\n}\n"
    plain = "/// Not a `#[device]` function.\n#[inline(always)]\nunsafe fn body(w: &[u32]) {\n    let t = thread::index_1d().get();\n}\n"
    cases = [
        (kernel, []),
        (plain, [(4, "body")]),
        (plain.replace("#[inline(always)]", "#[device]"), []),
        (kernel + "\n" + plain, [(10, "body")]),
        (kernel + plain, [(9, "body")]),
        ("macro_rules! at {\n    () => { thread::index_1d().get() };\n}\n", []),
        (plain.replace("let t", "// let t"), []),
    ]
    bad = [(n, bare(src), want) for n, (src, want) in enumerate(cases) if bare(src) != want]
    for n, got, want in bad:
        print(f"self-test case {n}: {got}, expected {want}")
    print(f"check-device-index self-test: {len(cases) - len(bad)} of {len(cases)}")
    return not bad


def main(argv):
    if argv == ["--self-test"]:
        return 0 if self_test() else 1
    root = pathlib.Path(argv[0]) if argv else pathlib.Path(__file__).resolve().parent.parent
    red = 0
    for path in sorted(root.glob("crates/*/src/**/*.rs")):
        text = path.read_text()
        if "thread::index_" not in text:
            continue
        for line, name in bare(text):
            red += 1
            print(f"{path.relative_to(root)}:{line}: `{name}` is no #[kernel] or #[device] function: the device compiler refuses its thread index; read it in the entry and pass it")
    return 1 if red else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
