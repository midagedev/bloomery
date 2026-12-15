#!/usr/bin/env python3
"""Stitch a Single Drop-In Layer-Mixed / 3-Tier Sensitivity Pyramid GGUF from:
  - Base Q3_K_M-engram-Q8_0 split shards (unchanged shards incl. 209 GB Engram are symlinked!)
  - IQ2_XXS routed-expert GGUF (/data/stage/ds41-1214-host-iq2xxs.gguf)

Default 3-Tier Pyramid (--tier1 10 --tier2 24):
  - L00..L09: Q3_K gate/up + Q4_K down (unchanged; protects Korean/KMMLU -11%p band)
  - L10..L23: IQ2_XXS gate/up + Q4_K down (protects down_proj at Q4_K!)
  - L24..L39: IQ2_XXS gate/up/down (insensitive band; max card capacity + speed)
"""
import argparse, glob, math, os, re, struct, sys, time

# (block_size, type_size_bytes) per GGML type id
GGML_TYPES = {
    0: (1, 4),      # F32
    1: (1, 2),      # F16
    2: (32, 18),    # Q4_0
    3: (32, 20),    # Q4_1
    6: (32, 22),    # Q5_0
    7: (32, 24),    # Q5_1
    8: (32, 34),    # Q8_0
    9: (32, 36),    # Q8_1
    10: (256, 84),  # Q2_K
    11: (256, 110), # Q3_K
    12: (256, 144), # Q4_K
    13: (256, 176), # Q5_K
    14: (256, 210), # Q6_K
    15: (256, 292), # Q8_K
    16: (256, 66),  # IQ2_XXS
    17: (256, 74),  # IQ2_XS
    18: (256, 98),  # IQ3_XXS
    19: (256, 50),  # IQ1_S
    20: (32, 18),   # IQ4_NL
    21: (256, 110), # IQ3_S
    22: (256, 82),  # IQ2_S
    23: (256, 136), # IQ4_XS
    29: (256, 56),  # IQ1_M
    30: (1, 2),     # BF16
    39: (32, 17),   # MXFP4
}

def align_up(x, a):
    return (x + a - 1) // a * a

def tensor_nbytes(tt, dims):
    if tt not in GGML_TYPES:
        raise ValueError(f"Unknown ggml_type {tt}")
    blck, tsz = GGML_TYPES[tt]
    ne0 = dims[0]
    assert ne0 % blck == 0, f"ne0={ne0} not div by blck={blck}"
    rows = 1
    for d in dims[1:]:
        rows *= d
    return rows * (ne0 // blck) * tsz

def parse_gguf(path):
    fsize = os.path.getsize(path)
    with open(path, "rb") as f:
        magic = f.read(4)
        assert magic == b"GGUF", f"{path}: bad magic {magic!r}"
        ver, nt, nkv = struct.unpack("<IQQ", f.read(20))
        alignment = 32
        def rstr():
            n, = struct.unpack("<Q", f.read(8))
            return f.read(n).decode("utf-8")
        def skip_val(t):
            sz = {0:1,1:1,2:2,3:2,4:4,5:4,6:4,7:1,10:8,11:8,12:8}
            if t == 8: return rstr()
            elif t == 9:
                et, cnt = struct.unpack("<IQ", f.read(12))
                if et in sz: f.seek(sz[et]*cnt, 1)
                else:
                    for _ in range(cnt): skip_val(et)
                return None
            else:
                raw = f.read(sz[t])
                if t == 4: return struct.unpack("<I", raw)[0]
                return None
        for _ in range(nkv):
            k = rstr()
            vt, = struct.unpack("<I", f.read(4))
            v = skip_val(vt)
            if k == "general.alignment" and v is not None:
                alignment = v
        kv_end = f.tell()
        tensors = []
        for idx_t in range(nt):
            name = rstr()
            nd, = struct.unpack("<I", f.read(4))
            dims = struct.unpack(f"<{nd}Q", f.read(8*nd))
            tt, off = struct.unpack("<IQ", f.read(12))
            tensors.append({"idx": idx_t, "name": name, "dims": dims, "tt": tt, "off": off})
        data_base = align_up(f.tell(), alignment)
        by_off = sorted(tensors, key=lambda x: x["off"])
        for i, t in enumerate(by_off):
            if i + 1 < len(by_off):
                span = by_off[i + 1]["off"] - t["off"]
            else:
                span = fsize - (data_base + t["off"])
            assert span > 0, f"{path}: bad span {span} for {t['name']}"
            if t["tt"] in GGML_TYPES:
                exact = tensor_nbytes(t["tt"], t["dims"])
                assert align_up(exact, alignment) <= span and span - exact < max(alignment, 64), (
                    f"{path}: {t['name']} exact={exact} span={span}"
                )
                t["nbytes"] = exact
            else:
                t["nbytes"] = span
        return {
            "path": path,
            "ver": ver,
            "nt": nt,
            "nkv": nkv,
            "alignment": alignment,
            "kv_end": kv_end,
            "data_base": data_base,
            "tensors": tensors,
        }

def copy_span(src_f, src_off, dst_f, nbytes, bufsize=16*1024*1024):
    src_f.seek(src_off)
    rem = nbytes
    while rem > 0:
        chunk = src_f.read(min(rem, bufsize))
        if not chunk:
            raise EOFError("short read")
        dst_f.write(chunk)
        rem -= len(chunk)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-dir", required=True)
    ap.add_argument("--iq2-gguf", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--prefix", required=True)
    ap.add_argument("--tier1", type=int, default=10, help="layers < tier1 stay Q3_K/Q4_K")
    ap.add_argument("--tier2", type=int, default=24, help="tier1 <= L < tier2: IQ2_XXS gate/up + Q4_K down; L >= tier2: all IQ2_XXS")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    iq2 = parse_gguf(args.iq2_gguf)
    iq2_map = {t["name"]: t for t in iq2["tensors"]}
    print(f"Loaded IQ2 source: {len(iq2_map)} tensors (align={iq2['alignment']})")

    pat = re.compile(r"^blk\.(\d+)\.ffn_(gate|up|down)_exps\.weight$")
    def should_replace(name):
        m = pat.match(name)
        if not m: return False
        l = int(m.group(1))
        kind = m.group(2)
        if l < args.tier1:
            return False
        if l < args.tier2:
            return kind in ("gate", "up")
        return True

    shards = sorted(glob.glob(os.path.join(args.base_dir, "*-of-*.gguf")))
    assert shards, f"No shards in {args.base_dir}"
    total_replaced = 0
    total_out_bytes = 0
    t0 = time.time()

    with open(args.iq2_gguf, "rb") as f_iq2:
        for idx, sp in enumerate(shards, 1):
            suffix = re.search(r"-\d{5}-of-\d{5}\.gguf$", sp).group(0)
            out_path = os.path.join(args.out_dir, args.prefix + suffix)
            info = parse_gguf(sp)
            reps = [t for t in info["tensors"] if should_replace(t["name"])]
            if not reps:
                if os.path.lexists(out_path):
                    os.unlink(out_path)
                os.symlink(sp, out_path)
                sz = os.path.getsize(sp)
                total_out_bytes += sz
                print(f"  shard {idx:2d}/{len(shards)}: SYMLINK ({sz/1e9:.2f} GB) -> {os.path.basename(out_path)}", flush=True)
                continue

            align = info["alignment"]
            # Build new tensor table
            new_tensors = []
            cur_off = 0
            for t in info["tensors"]:
                if should_replace(t["name"]):
                    it = iq2_map[t["name"]]
                    assert it["dims"] == t["dims"], f"dim mismatch for {t['name']}"
                    nt_entry = {
                        "name": t["name"],
                        "dims": it["dims"],
                        "tt": it["tt"],
                        "off": cur_off,
                        "nbytes": it["nbytes"],
                        "src": "iq2",
                        "src_abs": iq2["data_base"] + it["off"],
                    }
                    total_replaced += 1
                else:
                    nt_entry = {
                        "name": t["name"],
                        "dims": t["dims"],
                        "tt": t["tt"],
                        "off": cur_off,
                        "nbytes": t["nbytes"],
                        "src": "base",
                        "src_abs": info["data_base"] + t["off"],
                    }
                new_tensors.append(nt_entry)
                cur_off = align_up(cur_off + nt_entry["nbytes"], align)

            tmp_path = out_path + ".partial"
            with open(sp, "rb") as f_base, open(tmp_path, "wb") as f_out:
                # 1. Copy verbatim header + KVs
                f_base.seek(0)
                f_out.write(f_base.read(info["kv_end"]))
                # 2. Write new tensor info table
                for nt_entry in new_tensors:
                    nb_name = nt_entry["name"].encode("utf-8")
                    f_out.write(struct.pack("<Q", len(nb_name)))
                    f_out.write(nb_name)
                    f_out.write(struct.pack("<I", len(nt_entry["dims"])))
                    for d in nt_entry["dims"]:
                        f_out.write(struct.pack("<Q", d))
                    f_out.write(struct.pack("<IQ", nt_entry["tt"], nt_entry["off"]))
                # 3. Pad to data_base
                pos = f_out.tell()
                data_base = align_up(pos, align)
                if data_base > pos:
                    f_out.write(b"\x00" * (data_base - pos))
                # 4. Stream tensor payloads
                for nt_entry in new_tensors:
                    want_pos = data_base + nt_entry["off"]
                    cur = f_out.tell()
                    if want_pos > cur:
                        f_out.write(b"\x00" * (want_pos - cur))
                    src_f = f_iq2 if nt_entry["src"] == "iq2" else f_base
                    copy_span(src_f, nt_entry["src_abs"], f_out, nt_entry["nbytes"])
                # Final trailing alignment pad
                end_pos = f_out.tell()
                end_aligned = align_up(end_pos, align)
                if end_aligned > end_pos:
                    f_out.write(b"\x00" * (end_aligned - end_pos))
            os.replace(tmp_path, out_path)
            sz = os.path.getsize(out_path)
            total_out_bytes += sz
            print(f"  shard {idx:2d}/{len(shards)}: WROTE ({sz/1e9:.2f} GB, replaced {len(reps)}/{len(info['tensors'])}) in {time.time()-t0:.1f}s -> {os.path.basename(out_path)}", flush=True)

    print(f"DONE: replaced {total_replaced} tensors, total set size = {total_out_bytes/1e9:.2f} GB in {time.time()-t0:.1f}s")

if __name__ == "__main__":
    main()
