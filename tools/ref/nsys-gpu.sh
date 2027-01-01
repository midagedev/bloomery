#!/usr/bin/env bash
# 커널 타임라인: 스텝의 시간이 어느 커널에 가는가를 Nsight Systems에 묻는다 (박스에서 실행).
#
#   BLOOMERY_NSYS_DEPTHS="6 4096" bash tools/ref/nsys-gpu.sh
#
# 러너 형제 넷의 자리: depth-gpu.sh가 "얼마나 걸리는가"(기록), generate --ab의 프로브 팔이
# "그 일이 얼마나 비싼가", 이 러너가 "어느 커널이 그 시간을 먹는가", ncu-gpu.sh가 "그 커널은 왜
# 비싼가"다. ncu는 커널을 직렬화하고 클럭을 고정하므로 시간 분포를 묻는 계기가 아니다 — 그 질문은
# 여기서 답한다. nsys는 실제 실행을 그대로 두고 커널 시작·끝만 찍는다(그래프 노드 단위).
#
# **스텝 경계는 재생 횟수로 자른다.** generate는 프롬프트 P토큰을 `step(&tokens)` 하나로 먹이지만
# 그 안에서 토큰마다 그래프를 한 번씩 재생한다(model.rs `step`의 토큰 루프). 그러니 프로파일 안의
# 재생은 P + (n-1)개이고, 마지막 재생이 깊이 P + n - 2의 디코드 스텝이다. "몇 개를 건너뛴다"를
# 런치 수로 세면 틀린다 — 2026-09-22 실측: ncu가 54런치(= 스텝 하나라고 믿은 값)를 건너뛰고 잡은
# "깊이 4096"은 깊이 2였고, 그리드(그때는 캐시 높이에서 나왔다)는 깊이 0부터 528이라 증거가 못 됐다.
# 이 러너는 재생마다 정확히 한 번 나오는 커널을 찾아 그것으로 경계를 긋고, 그 경계가 P + n - 1개인지
# 스스로 확인한다. 아니면 표를 내지 않는다.
#
# **여기서 나온 µs는 커널 시간이지 스텝 시간이 아니다.** 창 안 커널 합과 창의 벽시계(첫 시작~끝)를
# 같이 찍는다 — 둘의 차가 런치 사이 빈틈이고, 창 벽시계가 depth-gpu.sh의 스텝 ms와 맞아야 이 표를
# 그 기록 옆에 놓을 수 있다.
#
# qwen3moe and qwen35moe (BLOOMERY_MODEL=qwen3moe, `just nsys-gpu-qwen3moe 6 1024 4096`; BLOOMERY_MODEL=qwen35moe,
# `just nsys-gpu-qwen35moe 6 4096`): generate_qwen3moe opens either file by its header, and prefills a prompt eight
# positions per eager pass, so the prompt form above would put ⌈D/8⌉ multi-row passes into the trace. These
# profiles run the binary's seed form instead:
# `--seed-depth D -n N --ctx C --mode M --time`. The caches are filled by host copies (no kernel),
# then one eager one-row prefill pass feeds id 0 at position D - 1 and yields token 0, and N - 1
# graph replays follow: N windows, window r at depth D - 1 + r, windows 1 .. N - 1 being `time step
# 1 .. N - 1` of the same run. The boundary is named, not searched for: the embedding gather of layer 0,
# one launch per pass and per replay (arch/qwen3moe/dispatch.rs `layer`, embed = slot 0); its count must be N or
# no table. The entry follows the file's `token_embd.weight` type, as the plan's launch does (dispatch.rs
# `embed_rows`): Q4_K `embed_rows_q4k`, Q3_K `embed_rows_q3k`, Q5_K `embed_rows_q5k`, Q6_K `embed_rows_q6k`, Q8_0
# `embed_rows_q8_0`, IQ4_XS `embed_rows_iq4xs`, IQ3_S `embed_rows_iq3s`, IQ2_S `embed_rows_iq2s`, IQ1_M `embed_rows_iq1m`. Any other type is refused by name (exit 65); BLOOMERY_NSYS_MARKER names the entry by hand and
# wins over the file. `bash tools/ref/nsys-gpu.sh --marker <file>` prints the entry for a file.
# C defaults to depth-qwen3moe.sh's height for the same D (D + BLOOMERY_DECODE_N rounded up to 256;
# BLOOMERY_GEN_CTX fixes it), so the table is of the load that runner times; the flash grid does not
# depend on C (flash_gqa::SEGMENTS segments a row).
# The seeded cache is a pattern, so routing differs from a real prompt's; the kernel shapes do not.
# N >= 3, so that the control window is a replay. Each profile runs under BLOOMERY_ARM_BOUND
# (seconds, default 900).
#
# A depth entry is `D` or `D@model=<absolute path>`, the depth runner's arm item of that name: the entry's profile
# opens that file as BLOOMERY_REF_MODEL and resolves its own boundary entry from it; an entry without the item opens
# the profile's MODEL (BLOOMERY_REF_MODEL moves it). One lease profiles several files:
# `BLOOMERY_NSYS_DEPTHS="6 4096 6@model=/models/a.gguf 4096@model=/models/a.gguf"`. With --analyze the file is
# the profile's MODEL, so set BLOOMERY_REF_MODEL for a table of another file.
#
#
# qwen3moe prefill (BLOOMERY_NSYS_FORM=prefill, `just nsys-gpu-qwen3moe-prefill 4096`; a qwen35moe file takes the
# form by the same rule, and the count below is the check): the timed prompt
# of depth-qwen3moe.sh's `<P>` arm instead of a decode step. Each entry of BLOOMERY_NSYS_DEPTHS is a
# prompt length P >= 9 (a GEMM ubatch runs); the profiled command is that arm's,
# `generate_qwen3moe --tokens <lcg_prompt P> -n N --ctx C --mode M --time`, C as in the seed form. The
# prompt runs as the plan's K units (at the default ubatch size 4096 and P <= 4096, one ubatch: K = 1),
# each opening with one boundary launch (the file's embedding gather, above), then the head; the N - 1
# feedback steps are graph replays, each opening with one. So the boundary count is K + N - 1, K read from the run's own `time
# prompt ... passes=K` row, or no table; the prefill window runs from the first boundary to the
# (K+1)-th — the prompt's launches and its head. Its table is per kernel over that window (launches,
# total ms, share of the window's kernel sum), with the grouped GEMM entries summed, beside the
# window's wall and the binary's `time prompt ms=` (that wall also holds the host work before the first
# launch and the token's readback). N >= 2, so that a replay closes the window.
#
# qwen4exp (BLOOMERY_MODEL=qwen4exp): generate_qwen3moe refuses --seed-depth on it (no synthetic depth for its delta
# states), so its decode steps follow a real prompt. Unset BLOOMERY_NSYS_FORM is the decode form: each entry is a
# depth D, the profiled command is the prefill form's at P = D, and the boundary count is the same K + N - 1. The
# table has one row for the prompt (its K units and the head) and one for each replay i = 1 .. N - 1, at depth
# D + i - 1 and the run's `time step i`, then the kernel tables of the last two replays. N >= 3, as in the seed form.
# BLOOMERY_NSYS_FORM=prefill takes the prefill form above. Both run the plain path (BLOOMERY_DRAFT=off): a draft's
# passes launch the embedding gather too, so a drafted run would not keep the count. The boundary is the file's
# token_embd gather, as above: embed_rows_q8_0 on the Q8_0 table the qwen4exp program reads.
#
# NSYS defaults to the profiler of the toolkit CUDA_TOOLKIT_PATH names, $CUDA_TOOLKIT_PATH/bin/nsys (as
# tools/ptx-scan.sh takes its ptxas), else /usr/local/cuda/bin/nsys.
#
#   bash tools/ref/nsys-gpu.sh --analyze <out>.sqlite <depth> <n> [<out>.txt]   # tables again, no profile
#   bash tools/ref/nsys-gpu.sh --marker <file>                                  # the boundary entry of a file
#   BLOOMERY_DRY=1 ...                                                          # command lines, no lease
set -uo pipefail
# The bounded child's owner (bounded): --analyze and --marker run before the lease is sourced.
# shellcheck source=tools/gate-bound.sh
source "${BASH_SOURCE[0]%/*}/../gate-bound.sh" || exit 70
# 데이터 디렉터리 기본값(BLOOMERY_DATA 오버라이드는 그대로 받는다)은 빌드 스크립트와 같은 파일이 소유한다.
# 모델은 generate가 BLOOMERY_REF_MODEL에서 직접 연다 — tools/box.sh가 ref-paths.sh의 MODEL을 그 이름으로
# export한다(generate 자신에게는 기본값이 없다).
HERE=${BASH_SOURCE[0]%/*}
# shellcheck source=tools/ref/ref-paths.sh
source "$HERE/ref-paths.sh"
# The profiles generate_qwen3moe opens: the seed, decode and prefill forms are its, the prompt form is `generate`'s.
case $MODEL_NAME in qwen3moe | qwen35moe | qwen4exp) GEN_QWEN3MOE=1 ;; *) GEN_QWEN3MOE= ;; esac
FORM=prompt
[ -z "$GEN_QWEN3MOE" ] || FORM=seed
[ "$MODEL_NAME" != qwen4exp ] || FORM=decode
case ${BLOOMERY_NSYS_FORM:-} in
  '') ;;
  prefill)
    [ -n "$GEN_QWEN3MOE" ] || { echo "nsys-gpu.sh: BLOOMERY_NSYS_FORM=prefill profiles generate_qwen3moe (BLOOMERY_MODEL=qwen3moe, qwen35moe or qwen4exp); the profile is '$MODEL_NAME'" >&2; exit 64; }
    FORM=prefill
    ;;
  *) echo "nsys-gpu.sh: BLOOMERY_NSYS_FORM is prefill or unset, got '$BLOOMERY_NSYS_FORM'" >&2; exit 64 ;;
esac
if [ "$MODEL_NAME" = qwen4exp ]; then
  case ${BLOOMERY_DRAFT:-off} in
    off) export BLOOMERY_DRAFT=off ;;
    *) echo "nsys-gpu.sh: BLOOMERY_DRAFT=$BLOOMERY_DRAFT: a qwen4exp profile runs the plain path (its boundary count is the plain decode's)" >&2; exit 64 ;;
  esac
fi
if [ "$FORM" != prompt ]; then BIN=${BLOOMERY_GEN_BIN:-target/release/generate_qwen3moe}; else BIN=${BLOOMERY_GEN_BIN:-target/release/generate}; fi
BOUND=${BLOOMERY_ARM_BOUND:-900}
DEPTH_N=${BLOOMERY_DECODE_N:-96}
GEN_CTX=${BLOOMERY_GEN_CTX:-}
DRY=${BLOOMERY_DRY:-}
NSYS=${NSYS:-${CUDA_TOOLKIT_PATH:-/usr/local/cuda}/bin/nsys}
if [ "$FORM" = prefill ]; then DEPTHS=${BLOOMERY_NSYS_DEPTHS:-4096}; else DEPTHS=${BLOOMERY_NSYS_DEPTHS:-6 4096}; fi
MODE=${BLOOMERY_NSYS_MODE:-graph}
# 디코드 스텝 수. 마지막 재생을 표로 내고, 그 앞 재생을 대조로 낸다.
NGEN=${BLOOMERY_NSYS_N:-4}
OUTDIR=${BLOOMERY_NSYS_OUT:-$BLOOMERY_DATA/nsys}
TOP=${BLOOMERY_NSYS_TOP:-24}

# The tables: sqlite, depth, n, top, form, the run's own output, the seed form's marker.
analyze() {
  local runner=(bounded "${BLOOMERY_ARM_BOUND:-900}")
  if declare -F lease_bounded > /dev/null; then runner=(lease_bounded "$BOUND"); fi
  "${runner[@]}" python3 - "$@" <<'PY'
import re, sqlite3, sys
db, depth, ngen, top = sqlite3.connect(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
form, runlog = sys.argv[5], sys.argv[6]
names = dict(db.execute("SELECT id, value FROM StringIds"))
rows = db.execute("SELECT start, end, shortName, gridX, gridY, gridZ FROM CUPTI_ACTIVITY_KIND_KERNEL ORDER BY start").fetchall()
ks = [(s, e, names.get(n, str(n)).split("(")[0], (gx, gy, gz)) for s, e, n, gx, gy, gz in rows]
print(f"    커널 런치 전체 {len(ks)}개")
from collections import Counter
cnt = Counter(k[2] for k in ks)
if form in ("seed", "prefill", "decode"):
    # The run's own lines: `time step i` is replay i's time, `time prompt` the prompt's (not in the seed form);
    # those and the load lines are echoed with the tables.
    units = p_n = p_ms = None
    timed, echo = {}, []
    keep = ("load ", "capture ", "step 0 ") + (("seed ", "SMOKE ") if form == "seed" else ())
    try:
        for line in open(runlog):
            st = re.match(r"time step (\d+)( warm)? ms=([0-9.]+)", line)
            m = form != "seed" and re.match(r"time prompt n=(\d+) ms=([0-9.]+) tok/s=\S+ passes=(\d+) kind=(\w+)", line)
            if st:
                timed[int(st.group(1))] = float(st.group(3))
            elif m:
                p_n, p_ms, units = int(m.group(1)), float(m.group(2)), int(m.group(3))
                echo.append(line.rstrip())
            elif line.startswith(keep):
                echo.append(line.rstrip())
    except OSError:
        pass
if form in ("prefill", "decode"):
    # The prompt's K units (ubatches, a tail pass), each opening with one marker launch, then n - 1
    # graph replays, each opening with one. K is the run's own `time prompt ... passes=K`.
    marker = sys.argv[7]
    for line in echo:
        print("    " + line)
    if units is None:
        print(f"[boundary] no `time prompt n= ms= tok/s= passes= kind=` row in {runlog}: the unit count is unknown, no table")
        raise SystemExit(3)
    if p_n != depth:
        print(f"[boundary] the run's prompt is n={p_n}, the profile asked for P={depth}: no table")
        raise SystemExit(3)
    replays = units + ngen - 1
    bounds = [i for i, k in enumerate(ks) if k[2] == marker]
    print(f"[boundary] kernel {marker}: {len(bounds)} launches, expected {units} prompt unit(s) + n - 1 replays = {replays} "
          f"-> {'OK' if len(bounds) == replays else 'MISMATCH'}")
    if len(bounds) != replays:
        print("    most frequent names:")
        for n, c in cnt.most_common(12):
            print(f"      {c:7d}  {n}")
        raise SystemExit(3)
elif form == "seed":
    # One eager prefill pass for the seeded prompt's single id, then n - 1 graph replays.
    replays = ngen
    marker = sys.argv[7]
    bounds = [i for i, k in enumerate(ks) if k[2] == marker]
    cands = sorted(n for n, c in cnt.items() if c == replays)
    print(f"[boundary] kernel {marker}: {len(bounds)} launches, expected 1 prefill pass + n - 1 replays = {replays} "
          f"-> {'OK' if len(bounds) == replays else 'MISMATCH'}; once-per-pass candidates: {', '.join(cands) or 'none'}")
    if len(bounds) != replays:
        print("    most frequent names:")
        for n, c in cnt.most_common(12):
            print(f"      {c:7d}  {n}")
        raise SystemExit(3)
else:
    replays = depth + ngen - 1
    # 재생마다 정확히 한 번 나오는 커널이 경계다. 여럿이면 가장 먼저 나오는 것.
    cands = [n for n, c in cnt.items() if c == replays]
    if not cands:
        print(f"    경계 없음: 재생 {replays}회에 맞는 커널이 없다. 이름별 횟수 상위:")
        for n, c in cnt.most_common(12):
            print(f"      {c:7d}  {n}")
        raise SystemExit(3)
    first_idx = {n: next(i for i, k in enumerate(ks) if k[2] == n) for n in cands}
    marker = min(cands, key=first_idx.get)
    bounds = [i for i, k in enumerate(ks) if k[2] == marker]
    print(f"    경계 커널 {marker} (재생당 1회, {len(bounds)}회 — 기대 {replays}) 후보 {len(cands)}개")
bounds.append(len(ks))
def window(r):
    # 마지막 재생 뒤에는 헤드(argmax)가 붙는다 — 그래프 밖이지만 스텝의 일부이므로 같이 센다.
    return ks[bounds[r]:bounds[r + 1]]
def period(r):
    # 이 재생 시작에서 다음 재생 시작까지. 디코드 스텝이면 호스트 턴어라운드(sync·복사)까지 든
    # 값이라 depth-gpu.sh의 스텝 ms와 맞아야 하는 쪽은 이것이다. 마지막 재생에는 다음이 없다.
    return (ks[bounds[r + 1]][0] - ks[bounds[r]][0]) / 1e3 if bounds[r + 1] < len(ks) else float("nan")
def report(label, w, per):
    wall = (w[-1][1] - w[0][0]) / 1e3
    tot = sum(e - s for s, e, _, _ in w) / 1e3
    print(f"  [{label}] 커널 {len(w)}개  다음 재생까지 {per:9.1f} µs  첫~끝 {wall:9.1f} µs  커널 합 {tot:9.1f} µs  빈틈 {wall - tot:8.1f} µs")
    by = {}
    for s, e, n, g in w:
        d_ = by.setdefault(n, [0.0, 0, set()])
        d_[0] += (e - s) / 1e3; d_[1] += 1; d_[2].add(g)
    print(f"    {'커널':40s} {'런치':>5s} {'합 µs':>10s} {'몫':>7s} {'평균 µs':>9s}  그리드")
    for n, (s, c, g) in sorted(by.items(), key=lambda x: -x[1][0])[:top]:
        gs = " ".join("x".join(map(str, t)) for t in sorted(g)[:3])
        print(f"    {n[:40]:40s} {c:5d} {s:10.1f} {100 * s / (tot or 1):6.1f}% {s / c:9.2f}  {gs}")
if form == "prefill":
    w = ks[bounds[0]:bounds[units]]
    wall = (w[-1][1] - w[0][0]) / 1e6
    tot = sum(e - s for s, e, _, _ in w) / 1e6
    print(f"  [prefill window: P = {depth}, {units} unit(s) and the head] kernels {len(w)}  first-to-last {wall:.3f} ms  "
          f"kernel sum {tot:.3f} ms  gaps {wall - tot:.3f} ms  time prompt ms={p_ms:.3f} (outside the window {p_ms - wall:.3f} ms)")
    by = {}
    for s, e, n, g in w:
        d_ = by.setdefault(n, [0.0, 0, set()])
        d_[0] += (e - s) / 1e6; d_[1] += 1; d_[2].add(g)
    gemm = sum(v[0] for n, v in by.items() if re.fullmatch(r"gemm_q\dk", n))
    print(f"    grouped GEMM (gemm_q*k) {gemm:.3f} ms: {100 * gemm / (tot or 1):.1f} % of the kernel sum, "
          f"{100 * gemm / (wall or 1):.1f} % of the window, {100 * gemm / p_ms:.1f} % of time prompt")
    print(f"    {'kernel':40s} {'launches':>8s} {'total ms':>10s} {'% sum':>7s} {'mean ms':>9s}  grids")
    for n, (s, c, g) in sorted(by.items(), key=lambda x: -x[1][0])[:top]:
        gs = " ".join("x".join(map(str, t)) for t in sorted(g)[:3])
        print(f"    {n[:40]:40s} {c:8d} {s:10.3f} {100 * s / (tot or 1):6.1f}% {s / c:9.4f}  {gs}")
    r = replays - 1
    last = window(r)
    print(f"  [control: replay {r - units + 1} of {ngen - 1}, the last decode step] kernels {len(last)}  "
          f"first-to-last {(last[-1][1] - last[0][0]) / 1e3:.1f} µs  kernel sum {sum(e - s for s, e, _, _ in last) / 1e3:.1f} µs")
elif form == "decode":
    # The prompt as one row (its units and the head), then replay i at depth P + i - 1, `time step i` of the run.
    print(f"  {'window':>6s} {'depth':>6s} {'kind':>8s} {'time ms':>12s} {'period µs':>10s} {'wall µs':>10s} {'kern sum':>10s} {'gap':>8s} {'kernels':>7s}")
    rows = [("prompt", f"0-{depth - 1}", "prefill", f"{p_ms:.4f}", ks[bounds[0]:bounds[units]],
             (ks[bounds[units]][0] - ks[bounds[0]][0]) / 1e3)]
    for i in range(1, ngen):
        r = units + i - 1
        rows.append((str(i), str(depth + i - 1), "replay", f"{timed[i]:.4f}" if i in timed else "-", window(r), period(r)))
    for label, at, kind, ts, w, per in rows:
        wall = (w[-1][1] - w[0][0]) / 1e3
        tot = sum(e - s for s, e, _, _ in w) / 1e3
        print(f"  {label:>6s} {at:>6s} {kind:>8s} {ts:>12s} {per:10.1f} {wall:10.1f} {tot:10.1f} {wall - tot:8.1f} {len(w):7d}")
    report(f"replay {ngen - 2} = depth {depth + ngen - 3} (replay)", window(replays - 2), period(replays - 2))
    report(f"replay {ngen - 1} = depth {depth + ngen - 2} (last decode replay)", window(replays - 1), period(replays - 1))
elif form == "seed":
    # `time step i` is window i; window 0 is the prefill pass.
    for line in echo:
        print("    " + line)
    print(f"  {'window':>6s} {'depth':>6s} {'kind':>8s} {'time step ms':>12s} {'period µs':>10s} {'wall µs':>10s} {'kern sum':>10s} {'gap':>8s} {'kernels':>7s}")
    for r in range(replays):
        w = window(r)
        wall = (w[-1][1] - w[0][0]) / 1e3
        tot = sum(e - s for s, e, _, _ in w) / 1e3
        ts = f"{timed[r]:.4f}" if r in timed else ("-" if r else "token 0")
        print(f"  {r:6d} {depth - 1 + r:6d} {'prefill' if r == 0 else 'replay':>8s} {ts:>12s} {period(r):10.1f} {wall:10.1f} {tot:10.1f} {wall - tot:8.1f} {len(w):7d}")
    report(f"window 0 = depth {depth - 1} (the seeded prompt's one id, eager prefill pass)", window(0), period(0))
    report(f"window {replays - 2} = depth {depth + replays - 3} (replay)", window(replays - 2), period(replays - 2))
    report(f"window {replays - 1} = depth {depth + replays - 2} (last decode replay)", window(replays - 1), period(replays - 1))
else:
    # 프롬프트 첫 재생(깊이 0), 마지막 앞 재생, 마지막 재생. 처음과 끝의 차가 깊이 비용이다.
    report(f"재생 0 = 깊이 0 (프롬프트 첫 토큰)", window(0), period(0))
    report(f"재생 {replays - 2} = 깊이 {depth + ngen - 3}", window(replays - 2), period(replays - 2))
    report(f"재생 {replays - 1} = 깊이 {depth + ngen - 2} (마지막 디코드)", window(replays - 1), period(replays - 1))
PY
}

# embed_marker <file>: the entry that gathers the embedding rows of <file>'s token_embd.weight, the launch
# the seed, decode and prefill forms cut the trace at, into MARKER and its type name into EMBD_TYPE. It follows the
# type, as the plan's launch does (arch/qwen3moe/dispatch.rs `embed_rows`: Q8_0 planes run q38's gather,
# K-quant rows ElemKernels::enqueue_embed_rows_kquant). tools/ref/gguf-ranges.py reads the header of <file> and of
# every shard its split.count names, since a split set may hold the table in any shard. A file the reader refuses
# keeps its code (2 unreadable, 65 malformed); a type with no gather is 65.
# BLOOMERY_NSYS_MARKER wins over the file.
embed_marker() {
  local out tmp rc=0
  if [ -n "${BLOOMERY_NSYS_MARKER:-}" ]; then
    MARKER=$BLOOMERY_NSYS_MARKER EMBD_TYPE=by-hand
    return 0
  fi
  tmp=$(mktemp "${TMPDIR:-/tmp}/nsys-marker.XXXXXX") || return 70
  bounded "$BOUND" python3 -I - "$HERE/gguf-ranges.py" "$1" > "$tmp" <<'PY' || rc=$?
import importlib.util, sys
spec = importlib.util.spec_from_file_location("gguf_ranges", sys.argv[1])
g = importlib.util.module_from_spec(spec)
spec.loader.exec_module(g)
# GGML type id -> (type name, kernel entry): the types dispatch.rs `embed_rows` has a gather for.
GATHER = {8: ("Q8_0", "embed_rows_q8_0"), 11: ("Q3_K", "embed_rows_q3k"), 12: ("Q4_K", "embed_rows_q4k"),
          13: ("Q5_K", "embed_rows_q5k"), 14: ("Q6_K", "embed_rows_q6k"), 21: ("IQ3_S", "embed_rows_iq3s"),
          22: ("IQ2_S", "embed_rows_iq2s"), 23: ("IQ4_XS", "embed_rows_iq4xs"), 29: ("IQ1_M", "embed_rows_iq1m")}
NAMES = {0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 6: "Q5_0", 7: "Q5_1", 10: "Q2_K", 15: "Q8_K", 30: "BF16"}
path = sys.argv[2]
try:
    shards = g.shard_paths(path, g.header(path)[0])
    ids = [t[1] for p in shards for t in g.header(p)[1] if t[0] == "token_embd.weight"]
    if not ids:
        raise g.Refusal(65, f"{path}: no token_embd.weight in the header of any of its {len(shards)} shard(s)")
    if ids[0] not in GATHER:
        raise g.Refusal(65, f"{path}: token_embd.weight is {NAMES.get(ids[0], 'type id %d' % ids[0])} (GGML type id "
                            f"{ids[0]}), which has no embedding gather ({', '.join(n for n, _ in GATHER.values())} do); "
                            "BLOOMERY_NSYS_MARKER names the entry by hand")
except g.Refusal as e:
    print(f"nsys-gpu.sh: {e}", file=sys.stderr)
    sys.exit(e.code)
name, entry = GATHER[ids[0]]
print(entry, name)
PY
  out=$(< "$tmp")
  rm -f "$tmp"
  [ "$rc" = 0 ] || return "$rc"
  MARKER=${out%% *} EMBD_TYPE=${out#* }
}

if [ "${1:-}" = --marker ]; then
  [ $# -eq 2 ] || { echo "usage: nsys-gpu.sh --marker <gguf file>" >&2; exit 64; }
  embed_marker "$2" || exit $?
  echo "$MARKER ($EMBD_TYPE)"
  exit 0
fi
if [ "${1:-}" = --analyze ]; then
  [ $# -ge 4 ] || { echo "usage: nsys-gpu.sh --analyze <sqlite> <depth> <n> [<run log>]" >&2; exit 64; }
  MARKER=
  [ "$FORM" = prompt ] || embed_marker "$MODEL" || exit $?
  analyze "$2" "$3" "$4" "$TOP" "$FORM" "${5:-/dev/null}" "$MARKER"
  exit $?
fi
# The entries of BLOOMERY_NSYS_DEPTHS: `D`, or `D@model=<absolute path>` (the header has the item). DEPTH_LIST holds
# the depths, DEPTH_FILE the item's path or '' for the profile's MODEL.
DEPTH_LIST=() DEPTH_FILE=()
for item in $DEPTHS; do
  d=${item%%@*} f=''
  if [ "$d" != "$item" ]; then
    case ${item#*@} in
      model=/*) f=${item#*@model=} ;;
      model=*) echo "nsys-gpu.sh: depth entry '$item': the path of model= is absolute" >&2; exit 64 ;;
      *) echo "nsys-gpu.sh: depth entry '$item': the one item after '@' is model=<absolute path>" >&2; exit 64 ;;
    esac
  fi
  DEPTH_LIST+=("$d") DEPTH_FILE+=("$f")
done
[ "${#DEPTH_LIST[@]}" -gt 0 ] || { echo "nsys-gpu.sh: BLOOMERY_NSYS_DEPTHS names no depth" >&2; exit 64; }
if [ "$FORM" = seed ] || [ "$FORM" = decode ]; then
  for d in "${DEPTH_LIST[@]}"; do
    case $d in
      '' | *[!0-9]* | 0) echo "nsys-gpu.sh: depth '$d' is a positive integer in the $FORM form" >&2; exit 64 ;;
    esac
  done
  case $NGEN in
    '' | *[!0-9]* | [012]) echo "nsys-gpu.sh: BLOOMERY_NSYS_N is at least 3 in the $FORM form, got '$NGEN'" >&2; exit 64 ;;
  esac
  case $GEN_CTX in
    *[!0-9]* | 0) echo "nsys-gpu.sh: BLOOMERY_GEN_CTX is a positive integer, got '$GEN_CTX'" >&2; exit 64 ;;
  esac
fi
if [ "$FORM" = prefill ]; then
  for d in "${DEPTH_LIST[@]}"; do
    case $d in
      '' | *[!0-9]* | [0-8]) echo "nsys-gpu.sh: prompt length '$d' is an integer >= 9 in the prefill form (a GEMM ubatch runs)" >&2; exit 64 ;;
    esac
  done
  case $NGEN in
    '' | *[!0-9]* | [01]) echo "nsys-gpu.sh: BLOOMERY_NSYS_N is at least 2 in the prefill form (a replay closes the window), got '$NGEN'" >&2; exit 64 ;;
  esac
  case $GEN_CTX in
    *[!0-9]* | 0) echo "nsys-gpu.sh: BLOOMERY_GEN_CTX is a positive integer, got '$GEN_CTX'" >&2; exit 64 ;;
  esac
fi
# Each entry's file and, in the seed, decode and prefill forms, its boundary entry and the type behind it, before the
# lease and the card. A file an entry names must be there; the profile's own is read by embed_marker.
DEPTH_MARKER=() DEPTH_TYPE=()
for i in "${!DEPTH_LIST[@]}"; do
  [ -z "${DEPTH_FILE[i]}" ] || [ -f "${DEPTH_FILE[i]}" ] || {
    echo "nsys-gpu.sh: depth entry '${DEPTH_LIST[i]}': no model file at ${DEPTH_FILE[i]}" >&2
    exit 2
  }
  MARKER='' EMBD_TYPE=''
  [ "$FORM" = prompt ] || embed_marker "${DEPTH_FILE[i]:-$MODEL}" || exit $?
  DEPTH_MARKER+=("$MARKER") DEPTH_TYPE+=("$EMBD_TYPE")
done
# The profiled command for depth $1 (the prompt, decode and prefill forms' ids: $2) over the model file $3, into CMD and CTX.
profile_cmd() {
  local d=$1 ids=${2:-} f=${3:-$MODEL}
  if [ "$FORM" = seed ]; then
    CTX=${GEN_CTX:-$(((d + DEPTH_N + 255) / 256 * 256))}
    CMD=(env "BLOOMERY_REF_MODEL=$f" timeout --kill-after=10 "$BOUND" "$NSYS" profile -t cuda --cuda-graph-trace=node --cuda-event-trace=false
         --sample=none --cpuctxsw=none -o "$out" --force-overwrite true
         "$BIN" --seed-depth "$d" -n "$NGEN" --ctx "$CTX" --mode "$MODE" --time)
  elif [ "$FORM" = prefill ] || [ "$FORM" = decode ]; then
    CTX=${GEN_CTX:-$(((d + DEPTH_N + 255) / 256 * 256))}
    CMD=(env "BLOOMERY_REF_MODEL=$f" timeout --kill-after=10 "$BOUND" "$NSYS" profile -t cuda --cuda-graph-trace=node --cuda-event-trace=false
         --sample=none --cpuctxsw=none -o "$out" --force-overwrite true
         "$BIN" --tokens "$ids" -n "$NGEN" --ctx "$CTX" --mode "$MODE" --time)
  else
    CTX=$((d + 128))
    CMD=(env "BLOOMERY_REF_MODEL=$f" timeout --kill-after=10 "$BOUND" "$NSYS" profile -t cuda --cuda-graph-trace=node --cuda-event-trace=false
         --sample=none --cpuctxsw=none -o "$out" --force-overwrite true
         "$BIN" --tokens "$ids" -n "$NGEN" --ctx "$CTX" --mode "$MODE")
  fi
}
# The shared owner pins the local card and checks the journal around every profile.
TIMING_LOCAL_RUNNER=1
# shellcheck source=tools/ref/timing-card.sh
source "${BASH_SOURCE[0]%/*}/timing-card.sh"
timing_cards_mode || exit $?
# The lease and the witness fields.
# shellcheck source=tools/ref/lease.sh
source "${BASH_SOURCE[0]%/*}/lease.sh"

if [ -n "$DRY" ]; then
  echo "[dry] form=$FORM model=$MODEL bin=$BIN mode=$MODE n=$NGEN depths='$DEPTHS' out=$OUTDIR timing_gpu=$TIMING_GPU CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"
  for i in "${!DEPTH_LIST[@]}"; do
    d=${DEPTH_LIST[i]} f=${DEPTH_FILE[i]:-$MODEL} MARKER=${DEPTH_MARKER[i]}
    out="$OUTDIR/<name>"
    profile_cmd "$d" "<lcg_prompt $d>" "$f"
    if [ "$FORM" = seed ]; then
      echo "[dry] depth $d: file $f, token_embd ${DEPTH_TYPE[i]}"
      echo "[dry] depth $d: ctx $CTX, windows expected $NGEN (1 prefill pass + $((NGEN - 1)) replays), boundary $MARKER"
      echo "[dry] depth $d: ${CMD[*]}"
    elif [ "$FORM" = prefill ] || [ "$FORM" = decode ]; then
      at=prompt draft='' replays=''
      [ "$FORM" = prefill ] || at=depth draft=", BLOOMERY_DRAFT=$BLOOMERY_DRAFT" replays=", then replays at depth $d to $((d + NGEN - 2))"
      echo "[dry] $at $d: file $f, token_embd ${DEPTH_TYPE[i]}$draft"
      echo "[dry] $at $d: ctx $CTX, boundaries expected K + $((NGEN - 1)) (K = the run's time prompt passes=$replays), boundary $MARKER"
      echo "[dry] $at $d: ${CMD[*]}"
    else
      echo "[dry] depth $d: file $f"
      echo "[dry] depth $d: ctx $CTX, replays expected $((d + NGEN - 1))"
      echo "[dry] depth $d: ${CMD[*]}"
    fi
  done
  exit 0
fi

assert_fresh_binary "$BIN" || exit $?
[ -x "$NSYS" ] || { echo "no nsys at $NSYS" >&2; exit 2; }
mkdir -p "$OUTDIR"

WITNESS=(head-open indent card model)

timing_cards_before_lease
lease_take
timing_cards_start
echo "[config] nsys=$($NSYS --version) mode=$MODE n=$NGEN depths='$DEPTHS' out=$OUTDIR"
if [ "$FORM" != prompt ]; then
  at=D
  [ "$FORM" != prefill ] || at=P
  echo "[config] form=$FORM bin=$BIN boundary=${BLOOMERY_NSYS_MARKER:-by token_embd type} ctx=${GEN_CTX:-$at+$DEPTH_N rounded up to 256} bound=${BOUND}s timing_gpu=$TIMING_GPU other_gpu=$OTHER_GPU"
fi
witness pre

rc_all=0
for i in "${!DEPTH_LIST[@]}"; do
  d=${DEPTH_LIST[i]} f=${DEPTH_FILE[i]:-$MODEL} MARKER=${DEPTH_MARKER[i]}
  # An entry that names its file puts the file's stem in the output name, so one lease's traces of two files differ by name.
  tag=''
  [ -z "${DEPTH_FILE[i]}" ] || { tag=${f##*/}; tag=-${tag%.gguf}; }
  if [ "$FORM" = seed ]; then
    out="$OUTDIR/nsys-${MODEL_NAME}${tag}-d${d}-n${NGEN}-${MODE}-$(date -u +%H%M%S)"
    profile_cmd "$d" "" "$f"
    echo
    echo "=== depth $d (ctx $CTX, mode $MODE, 1 prefill pass + $((NGEN - 1)) replays expected) file $f, token_embd ${DEPTH_TYPE[i]}, boundary $MARKER -> $out.nsys-rep"
    guard_other
  elif [ "$FORM" = prefill ] || [ "$FORM" = decode ]; then
    at=prompt short=pp
    [ "$FORM" = prefill ] || at=depth short=d
    out="$OUTDIR/nsys-${MODEL_NAME}${tag}-${short}${d}-n${NGEN}-${MODE}-$(date -u +%H%M%S)"
    profile_cmd "$d" "$(lcg_prompt "$d")" "$f"
    echo
    echo "=== $at $d (ctx $CTX, mode $MODE, the prompt's units + $((NGEN - 1)) replays expected) file $f, token_embd ${DEPTH_TYPE[i]}, boundary $MARKER -> $out.nsys-rep"
    guard_other
  else
    out="$OUTDIR/nsys${tag}-d${d}-${MODE}-$(date -u +%H%M%S)"
    profile_cmd "$d" "$(lcg_prompt "$d")" "$f"
    echo
    echo "=== 깊이 $d (ctx $CTX, mode $MODE, 재생 $((d + NGEN - 1))개 기대) → $out.nsys-rep"
  fi
  witness "pre d=$d"
  if ! timing_cards_arm '' none; then
    echo "nsys-gpu.sh: invalid witness before depth $d: $TWOCARD_WHY" >&2
    exit 1
  fi
  lease_bounded "$BOUND" "${CMD[@]:0:2}" "${CMD[@]:5}" > "$out.txt" 2>&1
  rc=$?
  witness "post d=$d"
  if ! timing_cards_arm '' none; then
    echo "nsys-gpu.sh: invalid witness after depth $d: $TWOCARD_WHY" >&2
    exit 1
  fi
  echo "[rc] $rc"
  [ $rc -eq 0 ] || { rc_all=$rc; echo "--- 마지막 20줄"; tail -n 20 "$out.txt"; continue; }
  lease_bounded "$BOUND" "$NSYS" export --type sqlite --force-overwrite true -o "$out.sqlite" "$out.nsys-rep" > "$out.export.txt" 2>&1 \
    || { rc_all=$?; echo "[export] 실패"; tail -n 10 "$out.export.txt"; continue; }
  analyze "$out.sqlite" "$d" "$NGEN" "$TOP" "$FORM" "$out.txt" "$MARKER" || rc_all=$?
  echo "--- 원본: $out.nsys-rep, $out.sqlite"
done

witness post
echo "[lease] released at $(now)"
exit $rc_all
