#!/usr/bin/env python3
"""prove.py [CRATE]...: proves what is in proof/ about the code in crates/ (all of it, or the crates that are named).
prove.py --broken [CRATE]...: breaks each proved function as proof/CRATE/broken says and expects its proof to fail.

A folder of proof/ is a crate for Rattle's prover. Its lib.rt.in has the contracts, and takes the code from crates/, so
that no proof is of an old copy:

  // item FILE NAME    that constant, struct or enum, without its attributes; MODULE::NAME for one in a module
  // body FILE         after a function's signature and contract, the body of the function with that signature

FILE is below crates/. The rest is Rattle's: specs/ says what the contracts mean, and proofs/ has the proofs.

What the standard library's contracts say is assumed, not proved, as docs/guarantees.md explains.

RATTLE is the compiler for Apple silicon (default: ~/.cache/rattle/bin/rattle, or `rattle` on the PATH), of a release
of github.com/punnerud/rattle-macos. PROVE (default: target/prove) keeps what was checked, and a sparse checkout of the
compiler's repository with the logic: 2.5 GB in all. THREADS is 4, and JOBS, 3, is how many runs --broken does at a time.
A step that takes more than LIMIT GB, 6, is killed.
"""
import functools
import hashlib
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROOF = os.path.join(HERE, "proof")
AT = os.path.abspath(os.environ.get("PROVE", os.path.join(HERE, "target", "prove")))
LIMIT = float(os.environ.get("LIMIT", "6"))
THREADS = os.environ.get("THREADS", "4")
REPOSITORY = "https://github.com/punnerud/rattle-macos"
COMMIT = "e55aea5994e86983059ef7f77f05e139abdb7888"
PARTS = """/rattle/antt/ /rattle/bazel/ /rattle/library/ /rattle/logic/ /rattle/third_party/ /rattle/tools/prove/
/rattle/compiler/backend/runtime/ /antt/lib/ /antt/port/ /antt/third_party/ /x86-model/""".split()
LIBRARY = "core global heap alloc os access std"


def fail(why):
    sys.exit(f"prove.py: {why}")


def write(path, text):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as file:
        file.write(text)


def read(path):
    with open(path) as file:
        return file.read()


# ---- The compiler and the logic


def compiler():
    home = os.path.expanduser("~/.cache/rattle/bin/rattle")
    found = os.environ.get("RATTLE") or (home if os.path.exists(home) else shutil.which("rattle"))
    return found or fail("no compiler: set RATTLE, see docs/guarantees.md")


def logic():
    source = os.path.join(AT, "source")
    whole = os.path.join(source, ".whole")
    if not os.path.exists(whole):
        shutil.rmtree(source, ignore_errors=True)
        git = ["git", "-C", source]
        for words in (
            ["git", "init", "-q", source],
            [*git, "remote", "add", "origin", REPOSITORY],
            [*git, "sparse-checkout", "set", "--no-cone", *PARTS],
            [*git, "fetch", "-q", "--depth", "1", "--filter=blob:none", "origin", COMMIT],
            [*git, "checkout", "-q", "FETCH_HEAD"],
        ):
            subprocess.run(words, check=True)
        write(whole, "")
    return source


def assuming(rattle):
    """Stands for the compiler, but takes the library's own proofs for granted."""
    with open(rattle, "rb") as file:
        # Its hash, since the prover's cache goes by this script's text.
        digest = hashlib.sha256(file.read()).hexdigest()
    path = os.path.join(AT, "rattle-assuming")
    write(
        path,
        f"""#!/bin/bash
# {digest}
case " {LIBRARY} " in *" $3 "*) case $1 in theorem | typing)
  while [ "$1" != --output ]; do shift; done
  : > "$2"; exit ;;
esac ;; esac
exec "{rattle}" "$@"
""",
    )
    os.chmod(path, 0o755)
    return path


def watch(peak):
    """Kills a step that takes too much memory, which then counts as failed."""
    while True:
        time.sleep(1)
        listed = subprocess.run(["ps", "-axo", "rss=,pid=,args="], capture_output=True, text=True).stdout
        for line in listed.splitlines():
            size, pid, args = line.split(None, 2)
            if AT + "/" in args and re.match(r"\S*/rattle ", args):
                gigabytes = int(size) / (1 << 20)
                peak[0] = max(peak[0], gigabytes)
                if gigabytes > LIMIT:
                    print(f"prove.py: a step took more than {LIMIT} GB", file=sys.stderr)
                    subprocess.run(["kill", "-9", pid])


# ---- The crate to prove


def signature_of(text):
    """The same for two signatures that differ in `pub`, in where their lines break, and in bounds that only Rattle has."""
    text = re.sub(r"(\w): Drop\b(?! *\+)|(\w): Drop \+", lambda it: it.group(1) or it.group(2) + ":", text)
    text = re.sub(r" \+ (Unconditional|Drop)\b", "", text)
    text = re.sub(r"^\s*pub(\([a-z]+\))?\s+", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return re.sub(r",? ?([)>\]])", r"\1", re.sub(r"([(<\[]) ", r"\1", text))


def matching(text, at):
    """Where the block that opens at `at` ends. Braces in strings, characters and comments don't count."""
    depth = 0
    for found in re.compile(r"""//[^\n]*|"(?:\\.|[^"\\])*"|b?'(?:\\.[^']*|[^'\\])'|[{}]""", re.S).finditer(text, at):
        depth += {"{": 1, "}": -1}.get(found.group(), 0)
        if depth == 0:
            return found.end()
    fail("a block without an end")


FUNCTION = re.compile(r"^[ \t]*(?:pub(?:\([a-z]+\))? )?(?:const )?fn (\w+)", re.M)


@functools.cache
def functions(text):
    """Where the bodies open of the functions with each signature."""
    places = {}
    for signature, opens in each_function(text):
        places.setdefault(signature, []).append(opens)
    return places


def each_function(text):
    for found in FUNCTION.finditer(text):
        opens = re.compile(r"[{;]").search(text, found.end())
        # An array type has a `;` too.
        while opens and text[opens.start()] == ";" and text.count("[", found.end(), opens.start()) > text.count(
            "]", found.end(), opens.start()
        ):
            opens = re.compile(r"[{;]").search(text, opens.end())
        if opens and text[opens.start()] == "{":
            yield signature_of(text[found.start() : opens.start()]), opens.start()


@functools.cache
def item(text, file, path):
    *modules, name = path.split("::")
    for module in modules:
        opens = re.search(rf"^[ \t]*(?:pub(?:\([a-z: ]+\))? )?mod {module} \{{", text, re.M)
        if not opens:
            fail(f"{file} has no module {module}")
        text = text[opens.end() : matching(text, opens.end() - 1) - 1]
    found = re.findall(
        rf"""^[ \t]*((?:pub(?:\([a-z: ]+\))? )?(?:const {name}\b(?:"(?:\\.|[^"\\])*"|\[[^\]]*\]|[^;\["])*;|(?:struct|enum) {name}\b[^;{{]*[;{{]))""", text, re.M
    )
    if len(found) != 1:
        fail(f"{file} has {len(found)} items called {name}")
    if found[0].endswith("{"):
        start = text.index(found[0])
        whole = text[start : matching(text, start + len(found[0]) - 1)]
        found = [re.sub(r"""^[ \t]*#\[(?:"(?:\\.|[^"\\])*"|[^"\]])*\]\n""", "", whole, flags=re.M)]
    # Here the crate is one file, and has nothing above it.
    return re.sub(r"\bpub\((?:super|in [a-z:]+)\)", "pub", found[0])


def source(name, breaks=()):
    """The crate's lib.rt, with (function, from, to) of `breaks` replaced in the code."""
    out, asked, left = [], None, {it[0]: it for it in breaks}
    lines = read(os.path.join(PROOF, name, "lib.rt.in")).splitlines()
    for number, line in enumerate(lines):
        words = line.split()
        if words[:2] == ["//", "item"]:
            out.append(item(read(os.path.join(HERE, "crates", words[2])), words[2], words[3]))
        elif words[:2] == ["//", "body"]:
            text = read(os.path.join(HERE, "crates", words[2]))
            bodies = [text[it : matching(text, it)] for it in functions(text).get(signature_of(asked), [])]
            if len(bodies) != 1:
                fail(f"{words[2]} has {len(bodies)} functions with the signature {signature_of(asked)}")
            body, called = bodies[0], re.search(r"fn (\w+)", asked).group(1)
            if called in left:
                _, before, after = left.pop(called)
                if body.count(before) != 1:
                    fail(f"{called} has {before!r} {body.count(before)} times")
                body = body.replace(before, after)
            out.append(body)
        else:
            if FUNCTION.match(line):
                asked = line
                # Up to the contract: a signature may take several lines.
                for more in lines[number + 1 :]:
                    if re.match(r"\s*(requires|ensures|panics_only_if|//|\{)", more):
                        break
                    asked += "\n" + more
            out.append(line)
    if left:
        fail(f"nothing in {name} is called {', '.join(left)}")
    return "\n".join(out) + "\n"


def crate(name, breaks=(), within="crates"):
    folder = os.path.join(AT, within, name)
    shutil.rmtree(folder, ignore_errors=True)
    shutil.copytree(os.path.join(PROOF, name, "proofs"), os.path.join(folder, "proofs"))
    shutil.copytree(os.path.join(PROOF, name, "specs"), os.path.join(folder, "specs"))
    write(os.path.join(folder, "src", "lib.rt"), source(name, breaks))
    return folder


def prove(name, folder, tools):
    rattle, logic_at = tools
    words = [
        os.path.join(logic_at, "rattle/tools/prove/rattle-prove"),
        *("--source", os.path.join(logic_at, "rattle"), "--rattle", rattle, "--cache", os.path.join(AT, "assuming")),
        *("--threads", THREADS, "--work", folder + ".work", "--prove-only", f"{name}={folder},std"),
    ]
    done = subprocess.run(words, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    return done.returncode == 0, done.stdout


def proved_functions(name):
    """Those whose body comes from the code, with their contracts. Any other in lib.rt.in is a stand-in."""
    lines = read(os.path.join(PROOF, name, "lib.rt.in"))
    found = list(FUNCTION.finditer(lines))
    ends = [it.start() for it in found[1:]] + [len(lines)]
    parts = {it.group(1): lines[it.end() : end] for it, end in zip(found, ends)}
    return {it: text for it, text in parts.items() if "// body " in text}


# ---- What has to fail


def broken(name):
    """(function, from, to) of each line of the crate's `broken`: FUNCTION: FROM @@ TO"""
    for line in read(os.path.join(PROOF, name, "broken")).splitlines():
        if line and not line.startswith("#"):
            found = re.fullmatch(r"(\w+): (.*?) @@ ?(.*)", line)
            yield found.groups() if found else fail(f"{name}/broken: {line}")


def refused(name, output, folder):
    """The functions whose proof failed, by the errors' texts and by the places in proofs/ that they name."""
    found = set()
    for error in re.split(r"^(?=error: )", output, flags=re.M)[1:]:
        # A proof that no longer finds a name says nothing about the code.
        if re.search(r"has no field|not in scope\b(?!:)|has no .* that can be named", error.split("\n", 1)[0]):
            continue
        found |= set(re.findall(r"^error: `(?:[\w-]+-)?(\w+)` has goals", error))
        for file, line in re.findall(r"--> \S*/proofs/(\S+?\.antt):(\d+):", error)[:1]:
            above = read(os.path.join(folder, "proofs", file)).splitlines()[: int(line)]
            named = [it.group(1) for it in map(re.compile(r"(?:pub )?(\S+ \{𝓁\} : .*)").match, above) if it]
            if named:
                # The first that the lemma's name has: what follows it may be named after what it calls.
                places = [(re.search(rf"(^|[ -]){it}[- ]", named[-1]), it) for it in proved_functions(name)]
                found |= {min((at.start(), it) for at, it in places if at)[1]} if any(at for at, _ in places) else set()
    return found


def check_round(name, number, now, tools):
    folder = crate(name, now, f"broken-{number}")
    passed, output = prove(name, folder, tools)
    failed = refused(name, output, folder)
    kept = [it for it in now if it[0] not in failed]
    extra = failed - {it[0] for it in now}
    # The code has to compile, and only the proofs fail.
    if passed or kept or extra or f"the theorem step of {name} failed" not in output:
        write(folder + ".log", output)
        for it in kept:
            print(f"not refused: {it[0]} with {it[2]!r} for {it[1]!r}")
        for it in extra:
            print(f"refused, though not broken: {it}")
        print(f"{name}: its output is in {folder}.log")
        return False
    for it in now:
        print(f"refused: {it[0]} with {it[2]!r} for {it[1]!r}", flush=True)
    return True


def check_broken(name, tools):
    """No function's proof sees another's body, so one run can have a broken place in each function."""
    waiting, rounds = list(broken(name)), []
    count = len(waiting)
    missing = {it for it, text in proved_functions(name).items() if "ensures" in text} - {it[0] for it in waiting}
    if missing:
        fail(f"{name}/broken has nothing for {', '.join(sorted(missing))}")
    while waiting:
        rounds.append(list({it[0]: it for it in reversed(waiting)}.values()))
        waiting = [it for it in waiting if it not in rounds[-1]]
    with ThreadPoolExecutor(int(os.environ.get("JOBS", "3"))) as pool:
        done = list(pool.map(lambda it: check_round(name, it[0], it[1], tools), enumerate(rounds)))
    if not all(done):
        fail(f"{name}: a broken function wasn't refused as it should be")
    print(f"{name}: {count} broken places refused", flush=True)


def main():
    names = sys.argv[1:]
    breaking = "--broken" in names
    names = [it for it in names if it != "--broken"]
    if any(it.startswith("-") for it in names):
        fail(__doc__)
    names = names or sorted(it for it in os.listdir(PROOF) if os.path.exists(os.path.join(PROOF, it, "lib.rt.in")))
    names or fail("nothing to prove in proof/")
    os.makedirs(AT, exist_ok=True)
    tools = assuming(compiler()), logic()
    peak = [0.0]
    threading.Thread(target=watch, args=(peak,), daemon=True).start()
    for name in names:
        started = time.time()
        if breaking:
            check_broken(name, tools)
        else:
            passed, output = prove(name, crate(name), tools)
            if not passed:
                print(output)
                fail(f"{name}: not proved")
            print(f"{name}: proved, given the library's contracts: {' '.join(proved_functions(name))}")
        print(f"{name}: {time.time() - started:.0f} s, at most {peak[0]:.1f} GB in a step", flush=True)


# tools/check-guarantees.sh asks `source` what the code still has.
if __name__ == "__main__":
    main()
