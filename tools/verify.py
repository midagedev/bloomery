#!/usr/bin/env python3
"""Lightweight verification helper for bloomery.

Replaces the slow recipes.py / gate-batch / rotation / narrowing stack with a
<0.1s workspace + git-diff resolver.

Subcommands:
  pure-crates [--names]          list crates testable natively on any OS
  host-nightly [--excluded]      list Linux host-nightly units (name<TAB>cmd)
  box-command RECIPE             extract the single tools/box.sh command from justfile
  changed [BASE] [--pure] [--clippy-scope]
                                 map git diff to touched workspace crates
"""

import argparse
import os
import re
import subprocess
import sys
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
    "docs/support.tsv": "bloomery-placement",  # support::tests::the_committed_table_is_the_registry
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


def git_changed_files(base):
    env = os.environ.copy()
    env.setdefault("GIT_CONFIG_GLOBAL", "/dev/null")

    def run_git(*git_args):
        r = subprocess.run(
            ["git", *git_args],
            cwd=ROOT,
            capture_output=True,
            text=True,
            env=env,
        )
        return r.returncode, r.stdout

    files = set()
    if ".." in base:
        rc, out = run_git("diff", "--name-only", base)
        if rc != 0:
            sys.exit(f"verify.py: git diff {base} failed")
        files.update(l.strip() for l in out.splitlines() if l.strip())
        return sorted(files)

    # Resolve merge-base if base exists, else fall back to HEAD~1 or working tree.
    rc, mb = run_git("merge-base", base, "HEAD")
    ref = mb.strip() if rc == 0 and mb.strip() else base
    rc, out = run_git("diff", "--name-only", ref)
    if rc == 0:
        files.update(l.strip() for l in out.splitlines() if l.strip())
    rc2, untracked = run_git("ls-files", "--others", "--exclude-standard")
    if rc2 == 0:
        files.update(l.strip() for l in untracked.splitlines() if l.strip())
    return sorted(files)


def cmd_changed(args):
    dir_to_pkg, pkg_to_dir = load_workspace()
    pure_set = set(pure_crates(pkg_to_dir))
    files = git_changed_files(args.base)

    global_cargo = any(f in GLOBAL_CARGO_FILES for f in files)
    touched_pkgs = set()
    rust_touched = global_cargo
    for f in files:
        if f.endswith(".rs") or f.endswith("Cargo.toml"):
            rust_touched = True
        for d, pkg in dir_to_pkg.items():
            if f == d or f.startswith(d + "/"):
                touched_pkgs.add(pkg)
                break
        if f in FILE_TO_PKG:
            touched_pkgs.add(FILE_TO_PKG[f])

    if args.pure:
        if global_cargo:
            print(" ".join(sorted(pure_set)))
        else:
            print(" ".join(sorted(touched_pkgs & pure_set)))
        return 0

    if args.clippy_scope:
        if not rust_touched:
            print("none")
            return 0
        if global_cargo:
            # Workspace manifest/lock changed: check pure crates fast, leave full GPU to box.
            print("pure\t" + " ".join(sorted(pure_set)))
            return 0
        gpu_touched = sorted(touched_pkgs & DEVICE_CRATES)
        metal_touched = sorted(touched_pkgs & METAL_ONLY_CRATES)
        host_touched = sorted(touched_pkgs - DEVICE_CRATES - METAL_ONLY_CRATES)
        if gpu_touched:
            # Include both touched GPU crates and any touched host crates.
            print("gpu\t" + " ".join(sorted(set(gpu_touched) | set(host_touched))))
        elif host_touched:
            print("host\t" + " ".join(host_touched))
        elif metal_touched:
            print("none")
        else:
            print("none")
        return 0

    # Human summary (`just affected`)
    print(f"changed files ({len(files)}) vs {args.base}:")
    if global_cargo:
        print("  workspace Cargo/toolchain files changed")
    if touched_pkgs:
        print("  crates: " + ", ".join(sorted(touched_pkgs)))
    else:
        print("  crates: none (docs/scripts only)")
    pure_hit = sorted(pure_set if global_cargo else (touched_pkgs & pure_set))
    gpu_hit = sorted(touched_pkgs & DEVICE_CRATES)
    if pure_hit:
        flags = " ".join(f"-p {c}" for c in pure_hit)
        print(f"  fast test: cargo test {flags}")
    if gpu_hit:
        print("  gpu smoke: just smoke   (or run the single gate-* you changed)")
    return 0


def main():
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
    sp.add_argument("--pure", action="store_true")
    sp.add_argument("--clippy-scope", action="store_true")
    sp.set_defaults(func=cmd_changed)

    args = p.parse_args()
    sys.exit(args.func(args))


if __name__ == "__main__":
    main()
