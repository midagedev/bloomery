#!/usr/bin/env bash
# What docs/guarantees.md names is there: every row's files, tests, contracts, model properties and recipes. A guard that
# is renamed or deleted turns this red before its row can go on saying something nobody checks. It runs nothing of them;
# check-recipes.sh calls it, so it stays under 0.2 s. `--self-test` runs it on rows and sources with one thing wrong.
#
#   `FILE#name`      a test of a .rs file (with its #[test], and no #[ignore] unless a command of the row runs ignored
#                    tests too), which a `cargo test` of its crate in the row lets run; a function with a contract in a
#                    lib.rt.in; or a property of a .tla that tools/model-check.sh checks
#   `FILE#name()`    any function of the file
#   `just RECIPE ..` a recipe of the justfile; `cargo test -p CRATE ..` a crate; any other command or path has a file of
#                    the tree in it
#
# What a lib.rt.in takes from the code (`// item`, `// body`) is asked of tools/prove.py, without its prover: a function
# that is renamed, or has another signature, is one it cannot prove, and so is a place its `broken` no longer finds.
exec python3 -I - "$(cd "$(dirname "$0")/.." && pwd)" "${1:-}" <<'PY'
import functools, glob, importlib.util, os, re, sys

sys.dont_write_bytecode = True

ROOT, MODE = sys.argv[1:3]
DOC, CI, MODELS = "docs/guarantees.md", ".github/workflows/guards.yml", "tools/model-check.sh"


@functools.cache
def stored(path):
    try:
        with open(os.path.join(ROOT, path), encoding="utf-8") as file:
            return file.read()
    except (FileNotFoundError, IsADirectoryError):
        return None


@functools.cache
def packages():
    return glob.glob("crates/*/Cargo.toml", root_dir=ROOT)


def missing(target, read):
    """What is wrong with one `code` of a row, or None."""
    words = target.split()
    if words[0] == "just":
        name = words[1] if len(words) > 1 else ""
        found = re.search(rf"^{re.escape(name)}(?:[ :][^=\n]*)?:(?!=)", read("justfile"), re.M)
        return None if name and found else f"the justfile has no recipe {name}"
    if words[0] == "cargo":
        package = words[words.index("-p") + 1]
        held = any(f'name = "{package}"' in read(it) for it in packages())
        return None if held else f"no crate is called {package}"
    path = next((w for w in words if "/" in w), words[0])
    path, _, name = path.partition("#")
    text = read(path)
    if text is None:
        return None if not name and os.path.isdir(os.path.join(ROOT, path)) else f"{path} is not there"
    if not name:
        return None
    if path.endswith(".tla"):
        checked = re.search(rf"^{name} ==", text, re.M) and re.search(rf"^\w+='.*\b{name}\b.*'$", read(MODELS), re.M)
        return None if checked else f"{path} has no {name}, or {MODELS} does not check it"
    called = name.endswith("()")
    found = re.search(rf"^([ \t]*#\[.*\]\n)*[ \t]*(pub(\([a-z]+\))? )?(const )?fn {name.removesuffix('()')}\b.*(\n[ \t]+(requires|ensures)\b.*)*", text, re.M)
    if not found:
        return f"{path} has no fn {name}"
    if path.endswith(".rt.in"):
        return None if " ensures " in found[0] else f"{path}: {name} has no contract"
    return None if called or "#[test]" in found[0] else f"{path}: {name} is no #[test]"


def recipe(name, read):
    found = re.search(rf"^{re.escape(name)}(?:[ :][^=\n]*)?:(?!=).*\n((?:[ \t]+.*\n)*)", read("justfile"), re.M)
    return found[1] if found else ""


def idle(targets, read):
    """The row's tests that its own commands leave out."""
    words = [it.split() for it in targets]
    just = " ".join(recipe(it[1], read) for it in words if it[0] == "just" and len(it) > 1)
    cargo = [it for it in words if it[0] == "cargo"]
    takes_ignored = re.search(r"--(include-)?ignored\b", just + " ".join(" ".join(it) for it in cargo))
    for target in targets:
        found = re.fullmatch(r"(crates/[^/]+)/src/(\S+?)(?:/mod)?\.rs#(\w+)", target)
        if not found:
            continue
        folder, module, name = found.groups()
        attributes = re.search(rf"((?:^[ \t]*#\[.*\]\n)+)[ \t]*fn {name}\b", read(f"{folder}/src/{module}.rs") or "", re.M)
        if attributes and re.search(r"#\[ignore\b", attributes[1]) and not takes_ignored:
            yield f"{target} is ignored, and no command of the row runs ignored tests"
        package = re.search(r'^name = "(.*)"', read(f"{folder}/Cargo.toml") or "", re.M)
        path = module.replace("/", "::") + "::tests::" + name
        for it in cargo:
            if package and package[1] == it[it.index("-p") + 1]:
                asked = [w for w in it[it.index("-p") + 2 :] if not w.startswith("-")]
                if asked and not any(w in path for w in asked):
                    yield f"`{' '.join(it)}` does not run {name}"


@functools.cache
def prover():
    spec = importlib.util.spec_from_file_location("prove", os.path.join(ROOT, "tools/prove.py"))
    prove = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(prove)
    return prove


def not_taken(crate, read):
    """Why tools/prove.py cannot take the code for a crate of proof/, whole or with a planted defect, or None."""
    prove = prover()

    def stands(path):
        text = read(os.path.relpath(path, ROOT))
        return prove.fail(f"{os.path.relpath(path, ROOT)} is not there") if text is None else text

    prove.read = stands
    try:
        for breaks in [(), *([it] for it in prove.broken(crate))]:
            prove.source(crate, breaks)
    except SystemExit as why:
        return str(why)


def check(read):
    wrong, named = [], ""
    rows = [line for line in read(DOC).splitlines() if re.match(r"\| \*\*", line)]
    if not rows:
        return [f"{DOC} has no rows"]
    for row in rows:
        cells = [it.strip() for it in re.split(r"(?<!\\)\|", row)[1:-1]]
        claim = cells[0].split("**")[1]
        if len(cells) != 6 or not all(cells):
            wrong.append(f"`{claim}`: {len(cells)} cells, of 6 that all say something")
            continue
        targets = re.findall(r"`([^`]+)`", cells[3])
        named += cells[3]
        if not any("#" in it or it.startswith("just ") or "--self-test" in it for it in targets):
            wrong.append(f"`{claim}` names no test, contract, property or recipe")
        lost = [why for it in targets if (why := missing(it, read))]
        wrong += [f"`{claim}`: {why}" for why in lost or idle(targets, read)]
    ci = read(CI) or ""
    for path in sorted(glob.glob("proof/*/lib.rt.in", root_dir=ROOT) + glob.glob("proof/tla/*.tla", root_dir=ROOT)):
        if path not in named:
            wrong.append(f"{DOC} has no row for {path}")
        if path.endswith(".rt.in") and (why := not_taken(path.split("/")[1], read)):
            wrong.append(f"{path}: {why}")
        for file in re.findall(r"^\s*// (?:item|body) (\S+)", read(path), re.M):
            if f'"crates/{file}"' not in ci:
                wrong.append(f"{CI} does not run for crates/{file}, which {path} proves")
    return wrong


def self_test():
    """Each change of one file has to be seen."""
    rs = "crates/runtime/src/loan.rs"
    test = "every_short_sequence_of_calls_keeps_the_models_invariants"
    changes = [
        ("a renamed test", rs, f"fn {test}", f"fn {test}_2"),
        ("a test that lost its attribute", rs, f"#[test]\n    fn {test}", f"fn {test}"),
        ("a test that is ignored", rs, f"#[test]\n    fn {test}", f'#[test]\n    #[ignore = "slow"]\n    fn {test}'),
        ("a test the row's command leaves out", DOC, "--lib -- loan:: bulk::", "--lib loan::"),
        ("a proved function that was renamed", "crates/gpu/src/arch/qwen3moe/wide38.rs", "const fn lens(", "const fn lengths("),
        ("a proved function with another signature", "crates/gpu/src/arch/qwen3moe/body35.rs", "pos0: u32, n: u32) -> Result<u32,", "pos0: u32, n: u32) -> Result<u64,"),
        ("a proved constant that is gone", "crates/gpu/src/arch/qwen3moe/body35.rs", "const TWIN_ALL_TO:", "const TWIN_TO:"),
        ("a planted defect whose place is gone", "crates/gpu/src/arch/qwen3moe/wide38.rs", ".div_ceil(2)", ".next_multiple_of(2) / 2"),
        ("a renamed contract", "proof/room/lib.rt.in", "fn fill_slots", "fn fill"),
        ("a property the runner no longer checks", MODELS, " CardDrains'", "'"),
        ("a renamed recipe", "justfile", "\ngate-gpu-hc-gated:", "\ngate-gpu-hc:"),
        ("a row of nothing", DOC, "| **", "| **Nothing** | a | b | c | d | e |\n| **"),
        ("a proof without a row", DOC, "proof/loan/lib.rt.in", "proof/room/lib.rt.in"),
        ("a proved file CI does not watch", CI, '"crates/placement/src/slots.rs"', '"crates/placement/src/lib.rs"'),
    ]
    red = 0
    for what, file, old, new in changes:
        assert old in stored(file), (what, old)
        changed = stored(file).replace(old, new)
        if not check(lambda path: changed if path == file else stored(path)):
            print(f"check-guarantees: self-test: {what} is not seen", file=sys.stderr)
            red = 1
    return red


wrong = check(stored)
for it in wrong:
    print(f"check-guarantees: {it}", file=sys.stderr)
if wrong:
    sys.exit(1)
if MODE == "--self-test" and self_test():
    sys.exit(1)
print("check-guarantees: ok")
PY
