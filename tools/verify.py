#!/usr/bin/env python3
"""Lightweight verification helper for bloomery.

Replaces the slow recipes.py / gate-batch / rotation / narrowing stack with a
<0.1s workspace + git-diff resolver.

Subcommands:
  pure-crates [--names]          list crates testable natively on any OS
  host-nightly [--excluded]      list Linux host-nightly units (name<TAB>cmd)
  box-command RECIPE             extract the single tools/box.sh command from justfile
  changed [BASE] [--fallback REF] [--pure] [--clippy-scope]
                                 map git diff to touched workspace crates
  --self-test                    the clippy scope and the base's refusals, on crafted
                                 file lists and a git repository of its own

A BASE that is no commit of this clone is a named error (exit 1), never an empty list.
`--fallback REF` names the base to use then instead, and says so on stderr.
"""

import argparse
import contextlib
import io
import os
import re
import subprocess
import sys
import tempfile
import tomllib

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Crates that require CUDA / x86_64-Linux-only / macOS-Metal runtime or device codegen.
DEVICE_CRATES = {
    "bloomery-gpu",
    "bloomery-gpu-deepseek41",
    "bloomery-gpu-mistrallarge4",
    "bloomery-gpu-glmloop",
    "bloomery-gpu-ling33",
    "bloomery-gpu-mistral5",
    "bloomery-gpu-hy4",
    "bloomery-gpu-ernie55",
    "bloomery-gpu-glm5next",
    "bloomery-gpu-mimo2",
    "bloomery-gpu-solar2",
    "bloomery-gpu-minimaxm3",
    "bloomery-gpu-flint",
    "bloomery-gpu-ergo",
    "bloomery-gpu-glimmer",
    "bloomery-gpu-gemma-embedding2",
    "bloomery-gpu-nemotron-decision",
    "bloomery-gpu-gemma4a",
    "bloomery-gpu-vision",
    "bloomery-gpu-gates",
    "bloomery-app",
}

HOST_ONLY_CRATES = {
    "bloomery-chain",
    "bloomery-engram-lab",
    "bloomery-model",
    "bloomery-model-hf",
    "bloomery-threads",
}

METAL_ONLY_CRATES = {
    "bloomery-metal",
}

# Files outside a crate directory that a crate's tests read: a change to one runs that crate's tests.
FILE_TO_PKG = {
    "docs/support.tsv": ("bloomery-placement",),  # support::tests::the_committed_table_is_the_registry
    # support::tests::every_model_the_docs_name_has_a_row
    "README.md": ("bloomery-placement",),
    "docs/models.md": ("bloomery-placement",),
    "crates/metal/src/agent/rows.rs": ("bloomery-placement",),
    "tools/catalog.tsv": ("bloomery-placement", "bloomery-hf"),
    # tests/route_pick.rs compiles the kernels' pick from its own file and runs it on a host warp
    "crates/gpu/src/route_pick.rs": ("bloomery-warp-sim",),
    "crates/gpu/src/route_core.rs": ("bloomery-warp-sim",),
}

GLOBAL_CARGO_FILES = {
    "Cargo.toml",
    "Cargo.lock",
    "rust-toolchain.toml",
    ".cargo/config.toml",
}


def load_workspace():
    """Return (dir_to_pkg, pkg_to_dir) for all workspace members."""
    with open(os.path.join(ROOT, "Cargo.toml"), "rb") as f:
        root_toml = tomllib.load(f)
    members = root_toml.get("workspace", {}).get("members", [])
    dir_to_pkg = {}
    pkg_to_dir = {}
    for rel in members:
        manifest = os.path.join(ROOT, rel, "Cargo.toml")
        if not os.path.exists(manifest):
            continue
        with open(manifest, "rb") as f:
            pkg = tomllib.load(f).get("package", {}).get("name")
        if pkg:
            dir_to_pkg[rel.rstrip("/")] = pkg
            pkg_to_dir[pkg] = rel.rstrip("/")
    return dir_to_pkg, pkg_to_dir


def pure_crates(pkg_to_dir):
    excluded = DEVICE_CRATES | HOST_ONLY_CRATES | METAL_ONLY_CRATES
    return sorted(p for p in pkg_to_dir if p not in excluded)


def cmd_pure_crates(args):
    _, pkg_to_dir = load_workspace()
    pure = pure_crates(pkg_to_dir)
    if args.names:
        print(" ".join(pure))
        return 0
    for p in pure:
        print(f"pure {p}")
    for p in sorted(pkg_to_dir):
        if p in DEVICE_CRATES:
            print(f"rejected {p} reaches the device root")
        elif p in HOST_ONLY_CRATES:
            print(f"rejected {p} host-only Linux crate")
        elif p in METAL_ONLY_CRATES:
            print(f"rejected {p} macOS Metal crate")
    return 0


def cmd_host_nightly(args):
    _, pkg_to_dir = load_workspace()
    if args.excluded:
        for p in sorted(DEVICE_CRATES | METAL_ONLY_CRATES):
            if p in pkg_to_dir:
                print(f"{p}\tdevice or platform-specific crate")
        return 0
    print("fmt\tcargo fmt --all -- --check")
    print("check-recipes\tbash tools/check-recipes.sh")
    host_pkgs = sorted(set(pure_crates(pkg_to_dir)) | (HOST_ONLY_CRATES & set(pkg_to_dir)))
    for p in host_pkgs:
        print(f"test-{p}\tbash tools/gate.sh --release --locked -p {p}")
    return 0


def cmd_box_command(args):
    jf = open(os.path.join(ROOT, "justfile"), encoding="utf-8").read().splitlines()
    target = args.recipe
    found = False
    cmds = []
    header_re = re.compile(rf"^{re.escape(target)}(?:\s+[^:]*)?:(?!=)")
    for ln in jf:
        if not found:
            if header_re.match(ln):
                found = True
            continue
        if ln and not ln[0].isspace():
            break
        m = re.search(r"tools/box\.sh\s+'([^']+)'", ln)
        if m:
            cmds.append(m.group(1))
    if not found:
        sys.exit(f"verify.py: recipe {target!r} not found in justfile")
    if len(cmds) != 1:
        sys.exit(f"verify.py: recipe {target!r} has {len(cmds)} box.sh commands (expected 1)")
    print(cmds[0])
    return 0


def run_git(root, *git_args):
    env = os.environ.copy()
    env.setdefault("GIT_CONFIG_GLOBAL", "/dev/null")
    r = subprocess.run(["git", *git_args], cwd=root, capture_output=True, text=True, env=env)
    return r.returncode, r.stdout, r.stderr.strip()


def git_lines(root, *git_args):
    """The output lines of a git command that must succeed; a failure is a named error."""
    rc, out, err = run_git(root, *git_args)
    if rc != 0:
        sys.exit(f"verify.py: git {' '.join(git_args)} failed (rc {rc}): {err}")
    return [ln.strip() for ln in out.splitlines() if ln.strip()]


def resolve_base(root, base, fallback=None):
    """BASE when it is a commit of this clone, else the fallback the caller named, else a named error."""

    def missing(ref):
        rc, _, err = run_git(root, "rev-parse", "--verify", "--quiet", f"{ref}^{{commit}}")
        return None if rc == 0 else f"base {ref!r} is not a commit of this clone{f' ({err})' if err else ''}"

    why = missing(base)
    if why is None:
        return base
    if fallback is not None:
        print(f"verify.py: {why}: comparing with the fallback {fallback!r}", file=sys.stderr)
        why = missing(fallback)
        if why is None:
            return fallback
    sys.exit(f"verify.py: {why}: fetch it or name another base; nothing was compared")


def git_changed_files(base, fallback=None, root=ROOT):
    if ".." in base:
        return sorted(set(git_lines(root, "diff", "--name-only", base)))

    ref = resolve_base(root, base, fallback)
    # The merge base, so commits BASE gained since are not counted; with no common history, BASE itself.
    rc, mb, _ = run_git(root, "merge-base", ref, "HEAD")
    if rc == 0 and mb.strip():
        ref = mb.strip()
    files = set(git_lines(root, "diff", "--name-only", ref))
    files.update(git_lines(root, "ls-files", "--others", "--exclude-standard"))
    return sorted(files)


def touched(files, dir_to_pkg):
    """(packages a changed file lies in, whether a workspace-wide Cargo or toolchain file changed)."""
    pkgs = set()
    for f in files:
        for d, pkg in dir_to_pkg.items():
            if f == d or f.startswith(d + "/"):
                pkgs.add(pkg)
                break
    return pkgs, any(f in GLOBAL_CARGO_FILES for f in files)


def pure_tests(files, dir_to_pkg, pure_set):
    """The pure crates to test: the touched ones and those whose tests read a changed file (`FILE_TO_PKG`), or all of
    them when a workspace-wide Cargo or toolchain file changed."""
    pkgs, global_cargo = touched(files, dir_to_pkg)
    if global_cargo:
        return sorted(pure_set)
    for f in files:
        pkgs.update(FILE_TO_PKG.get(f, ()))
    return sorted(pkgs & pure_set)


def clippy_scope(files, dir_to_pkg, pure_set):
    """The CI lint's scope, `mode<TAB>crates<TAB>host crates` (.github/workflows/pr.yml reads it).

    The crates are the touched ones and, when a workspace-wide Cargo or toolchain file changed, every
    pure crate as well. A device crate among them makes the mode `gpu` (the job then fetches the CUDA
    headers); the last field names the crates of the scope that are not device crates. The Metal crate is
    empty on Linux and is left out.
    """
    pkgs, global_cargo = touched(files, dir_to_pkg)
    if not global_cargo and not any(f.endswith((".rs", "Cargo.toml")) for f in files):
        return "none"
    scope = pkgs - METAL_ONLY_CRATES
    if global_cargo:
        scope |= pure_set
    if not scope:
        return "none"
    host = scope - DEVICE_CRATES
    mode = "gpu" if scope & DEVICE_CRATES else "pure" if scope == pure_set else "host"
    return "\t".join((mode, " ".join(sorted(scope)), " ".join(sorted(host)))).rstrip("\t")


def cmd_changed(args):
    dir_to_pkg, pkg_to_dir = load_workspace()
    pure_set = set(pure_crates(pkg_to_dir))
    files = git_changed_files(args.base, args.fallback)
    pure_hit = pure_tests(files, dir_to_pkg, pure_set)

    if args.pure:
        print(" ".join(pure_hit))
        return 0

    if args.clippy_scope:
        print(clippy_scope(files, dir_to_pkg, pure_set))
        return 0

    # Human summary (`just affected`)
    touched_pkgs, global_cargo = touched(files, dir_to_pkg)
    print(f"changed files ({len(files)}) vs {args.base}:")
    if global_cargo:
        print("  workspace Cargo/toolchain files changed")
    if touched_pkgs:
        print("  crates: " + ", ".join(sorted(touched_pkgs)))
    else:
        print("  crates: none (docs/scripts only)")
    gpu_hit = sorted(touched_pkgs & DEVICE_CRATES)
    if pure_hit:
        flags = " ".join(f"-p {c}" for c in pure_hit)
        print(f"  fast test: cargo test {flags}")
    if gpu_hit:
        print("  gpu smoke: just smoke   (or run the single gate-* you changed)")
    return 0


def self_test():
    fails = []

    def expect(name, got, want):
        if got != want:
            fails.append(f"{name}: got {got!r}, expected {want!r}")

    dirs = {
        "crates/gguf": "bloomery-gguf",
        "crates/serve": "bloomery-serve",
        "crates/model": "bloomery-model",
        "crates/app": "bloomery-app",
        "crates/gpu": "bloomery-gpu",
        "crates/metal": "bloomery-metal",
    }
    pure = {"bloomery-gguf", "bloomery-serve"}

    def scope(*files):
        return clippy_scope(list(files), dirs, pure)

    both = "bloomery-gguf bloomery-serve"
    expect("docs only", scope("docs/BUILD.md"), "none")
    expect("a crate's data file only", scope("crates/gguf/README.md"), "none")
    expect("the lock alone", scope("Cargo.lock"), f"pure\t{both}\t{both}")
    # The union: a workspace-wide file adds the pure crates and takes no touched crate away.
    expect("the lock and a device crate", scope("Cargo.lock", "crates/app/src/lib.rs"),
           f"gpu\tbloomery-app {both}\t{both}")
    expect("the manifest and a host-only crate", scope("Cargo.toml", "crates/model/src/lib.rs"),
           f"host\t{both.replace(' ', ' bloomery-model ')}\t{both.replace(' ', ' bloomery-model ')}")
    expect("the lock and the Metal crate", scope("Cargo.lock", "crates/metal/src/lib.rs"), f"pure\t{both}\t{both}")
    expect("a device crate alone", scope("crates/gpu/src/lib.rs"), "gpu\tbloomery-gpu")
    expect("a device and a host crate", scope("crates/gpu/src/lib.rs", "crates/serve/src/api.rs"),
           "gpu\tbloomery-gpu bloomery-serve\tbloomery-serve")
    expect("a host crate alone", scope("crates/serve/src/api.rs"), "host\tbloomery-serve\tbloomery-serve")
    expect("the Metal crate alone", scope("crates/metal/src/lib.rs"), "none")
    expect("a source another crate's test reads", scope("crates/metal/src/agent/rows.rs"), "none")

    # A renamed file, a renamed crate or an entry written as a bare string would select nothing.
    real_dirs, real_pkgs = load_workspace()
    real_pure = set(pure_crates(real_pkgs))
    for f, pkgs in FILE_TO_PKG.items():
        expect(f"FILE_TO_PKG's {f} is a file", os.path.isfile(os.path.join(ROOT, f)), True)
        expect(f"FILE_TO_PKG's crates of {f} are pure crates", sorted(set(pkgs) - real_pure), [])
        expect(f"a change to {f} runs its readers' tests", pure_tests(["docs/BUILD.md", f], real_dirs, real_pure),
               sorted(pkgs))

    # A git hook's GIT_DIR would send the commits below to the caller's repository.
    for k in [k for k in os.environ if k.startswith("GIT_")]:
        del os.environ[k]
    with tempfile.TemporaryDirectory(prefix="verify-self-test.") as d:
        said = io.StringIO()

        def commit(name):
            with open(os.path.join(d, name), "w", encoding="utf-8") as f:
                f.write(name)
            git_lines(d, "add", name)
            git_lines(d, "-c", "user.name=t", "-c", "user.email=t@localhost", "-c", "commit.gpgsign=false",
                      "commit", "-q", "-m", name)
            return git_lines(d, "rev-parse", "HEAD")[0]

        def changed(*args):
            """The changed files, or the refusal's text."""
            try:
                with contextlib.redirect_stderr(said):
                    return git_changed_files(*args, root=d)
            except SystemExit as e:
                return str(e.code)

        git_lines(d, "init", "-q")
        first = commit("a")
        commit("b")
        commit("c")
        expect("a push of two commits", changed(first), ["b", "c"])
        expect("the fallback is not used when the base is there", changed(first, "HEAD~1"), ["b", "c"])
        expect("nothing is said about a base that is there", said.getvalue(), "")
        zero = "0" * 40
        for base in ("no-such-ref", zero, ""):
            got = changed(base)
            expect(f"a missing base {base!r} is refused by name",
                   isinstance(got, str) and f"base {base!r} is not a commit" in got, True)
        expect("a new branch's zero base takes the fallback", changed(zero, "HEAD~1"), ["c"])
        expect("the fallback is named", f"base {zero!r} is not a commit" in said.getvalue()
               and "comparing with the fallback 'HEAD~1'" in said.getvalue(), True)
        for fallback in ("no-such-fallback", "no-such-ref"):
            got = changed("no-such-ref", fallback)
            expect(f"a missing fallback {fallback!r} is refused by name",
                   isinstance(got, str) and f"base {fallback!r} is not a commit" in got, True)
        got = changed("no-such-ref..HEAD")
        expect("a range with a missing end is refused", isinstance(got, str) and "no-such-ref..HEAD failed" in got, True)

    # The caller that runs without `set -e`: a refused base must end it, not read as "no pure crate changed".
    r = subprocess.run(["bash", os.path.join(ROOT, "tools", "contrib-check.sh"), "--base", "no-such-ref", "--only", "^$"],
                       capture_output=True, text=True)
    expect("contrib-check.sh ends on a refused base",
           (r.returncode, "base 'no-such-ref' is not a commit" in r.stderr, r.stdout), (1, True, ""))

    for f in fails:
        print(f"verify.py: self-test: {f}", file=sys.stderr)
    print(f"verify.py: self-test {'ok' if not fails else 'FAIL'} ({len(fails)} failed)")
    return 1 if fails else 0


def main():
    if sys.argv[1:] == ["--self-test"]:
        sys.exit(self_test())

    p = argparse.ArgumentParser(description="Lightweight bloomery verification helper")
    sub = p.add_subparsers(dest="cmd", required=True)

    sp = sub.add_parser("pure-crates")
    sp.add_argument("--names", action="store_true")
    sp.set_defaults(func=cmd_pure_crates)

    sp = sub.add_parser("host-nightly")
    sp.add_argument("--excluded", action="store_true")
    sp.set_defaults(func=cmd_host_nightly)

    sp = sub.add_parser("box-command")
    sp.add_argument("recipe")
    sp.set_defaults(func=cmd_box_command)

    sp = sub.add_parser("changed")
    sp.add_argument("base", nargs="?", default="origin/main")
    sp.add_argument("--fallback", metavar="REF", help="the base when BASE is not a commit of this clone")
    sp.add_argument("--pure", action="store_true")
    sp.add_argument("--clippy-scope", action="store_true")
    sp.set_defaults(func=cmd_changed)

    args = p.parse_args()
    sys.exit(args.func(args))


if __name__ == "__main__":
    main()
