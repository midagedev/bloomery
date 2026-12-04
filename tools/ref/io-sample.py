#!/usr/bin/env python3
"""The drive reads of one server request, split at the prompt's end: what a paged or memory-capped
placement reads from the drive per prompt and per decode token (tools/ref/depth-serve.sh's io column).

  io-sample.py watch <pid> <file> <out> [--cg] [--ms MS]
  io-sample.py span <out> <t0> <prompt_ms> <pred_ms> <n_pred>

watch  samples, every MS milliseconds (default 20) until SIGTERM, one tab-separated line a sample into
       <out>: the wall clock, then the process's read_bytes (/proc/<pid>/io), its major faults
       (/proc/<pid>/stat), the block device that holds <file> (/sys/dev/block/<maj>:<min>/stat: reads,
       sectors, read ticks in ms, I/O ticks in ms), the read_bytes of the process's threads whose name
       starts `hint-` (the page hints', crates/gpu/src/host/page_hint.rs) and their CPU time (utime +
       stime of /proc/<pid>/task/<tid>/stat, clock ticks), and, with --cg, the
       process's cgroup v2 memory: memory.stat's pgscan, pgsteal, workingset_refault_file, file and
       anon, and memory.pressure's some and full totals (µs). Its first line is a `#` header naming
       the device and the cgroup. A counter it cannot read is refused by name before the first sample
       (exit 2): a row whose io column would read 0 for a missing file is never written.
span   reads <out> and prints the request's two spans: the prompt from <t0> (the epoch seconds the
       runner read just before it sent the request) to <t0> + prompt_ms, the decode from there to the
       end of predicted_ms, each counter taken at those instants by linear interpolation between its
       samples. Line 1 `COL <prompt MB> <decode MB/token>` (the process's read_bytes; the decode's over
       its n_pred - 1 steps, the steps the server's tg counts), line 2 `IO ...` every counter of both
       spans. A window the samples do not cover is refused (exit 1).
"""
import os
import signal
import sys
import time

FIELDS = ['t', 'proc_read', 'majflt', 'dev_reads', 'dev_sectors', 'dev_rticks', 'dev_ioticks', 'hint_read',
          'hint_cpu']
CG_FIELDS = ['pgscan', 'pgsteal', 'refault', 'cg_file', 'cg_anon', 'psi_some', 'psi_full']


def die(rc, msg):
    print(f'io-sample.py: {msg}', file=sys.stderr)
    sys.exit(rc)


def read_proc_io(path):
    with open(path) as f:
        for line in f:
            if line.startswith('read_bytes:'):
                return int(line.split()[1])
    raise ValueError(f'{path} has no read_bytes line')


def read_majflt(pid):
    with open(f'/proc/{pid}/stat') as f:
        s = f.read()
    # The command may hold spaces and parentheses: fields after the last ')'.
    rest = s[s.rindex(')') + 2:].split()
    return int(rest[9])  # field 12 of stat, the 10th after state


def dev_stat_path(file):
    st = os.stat(file)
    return f'/sys/dev/block/{os.major(st.st_dev)}:{os.minor(st.st_dev)}/stat'


def read_dev(path):
    with open(path) as f:
        v = f.read().split()
    return int(v[0]), int(v[2]), int(v[3]), int(v[9])


def cg_dir(pid):
    with open(f'/proc/{pid}/cgroup') as f:
        for line in f:
            if line.startswith('0::'):
                return '/sys/fs/cgroup' + line[3:].strip()
    raise ValueError(f'/proc/{pid}/cgroup holds no cgroup v2 line')


def read_cg(d):
    stat = {}
    with open(f'{d}/memory.stat') as f:
        for line in f:
            k, v = line.split()
            stat[k] = int(v)
    psi = {}
    with open(f'{d}/memory.pressure') as f:
        for line in f:
            kind, *kv = line.split()
            psi[kind] = int(dict(x.split('=') for x in kv)['total'])
    return [stat['pgscan'], stat['pgsteal'], stat['workingset_refault_file'], stat['file'], stat['anon'],
            psi['some'], psi['full']]


def read_task_cpu(path):
    """utime + stime (clock ticks) of a task's stat file."""
    with open(path) as f:
        s = f.read()
    rest = s[s.rindex(')') + 2:].split()
    return int(rest[11]) + int(rest[12])  # fields 14 and 15 of stat


def hint_tids(pid):
    out = []
    for tid in os.listdir(f'/proc/{pid}/task'):
        try:
            with open(f'/proc/{pid}/task/{tid}/comm') as f:
                if f.read().startswith('hint-'):
                    out.append(tid)
        except OSError:
            pass
    return out


def watch(args):
    cg = '--cg' in args
    ms = 20
    if '--ms' in args:
        ms = int(args[args.index('--ms') + 1])
    pid, file, out = args[0], args[1], args[2]
    dev = dev_stat_path(file)
    cgd = cg_dir(pid) if cg else None
    tids = hint_tids(pid)

    def sample():
        row = [time.time(), read_proc_io(f'/proc/{pid}/io'), read_majflt(pid), *read_dev(dev)]
        h = cpu = 0
        for tid in tids:
            try:
                h += read_proc_io(f'/proc/{pid}/task/{tid}/io')
                cpu += read_task_cpu(f'/proc/{pid}/task/{tid}/stat')
            except OSError:
                pass
        row += [h, cpu]
        if cgd:
            row += read_cg(cgd)
        return row

    try:
        first = sample()
    except (OSError, ValueError, KeyError, IndexError) as e:
        die(2, f'pid {pid}: a counter is not readable: {e}')
    stop = []
    signal.signal(signal.SIGTERM, lambda *_: stop.append(1))
    with open(out, 'w') as f:
        print(f'# dev={dev} cgroup={cgd or "-"} hint_threads={len(tids)} ' + ' '.join(FIELDS + (CG_FIELDS if cg else [])),
              file=f)
        print('\t'.join(str(x) for x in first), file=f, flush=True)
        while not stop:
            time.sleep(ms / 1000)
            try:
                row = sample()
            except (OSError, ValueError):
                break  # the server is gone: the samples so far stand
            print('\t'.join(str(x) for x in row), file=f, flush=True)


def at(rows, col, t):
    """Column `col` at time t, linear between the samples around it."""
    for a, b in zip(rows, rows[1:]):
        if a[0] <= t <= b[0]:
            if b[0] == a[0]:
                return b[col]
            return a[col] + (b[col] - a[col]) * (t - a[0]) / (b[0] - a[0])
    raise ValueError(f'{t:.3f} is outside the samples {rows[0][0]:.3f}..{rows[-1][0]:.3f}')


def span(args):
    out, t0, pms, dms, n = args[0], float(args[1]), float(args[2]), float(args[3]), int(args[4])
    with open(out) as f:
        head = f.readline()
        names = head.split()[4:] if head.startswith('#') else FIELDS
        rows = [[float(x) for x in line.split('\t')] for line in f if line.strip()]
    if len(rows) < 2:
        die(1, f'{out}: {len(rows)} sample(s), not a window')
    tp, te = t0 + pms / 1000, t0 + (pms + dms) / 1000
    try:
        v = {k: [at(rows, i, t) for t in (t0, tp, te)] for i, k in enumerate(names) if i > 0}
    except ValueError as e:
        die(1, f'{out}: the request window is not covered: {e}')
    d = {k: (x[1] - x[0], x[2] - x[1]) for k, x in v.items()}
    steps = max(n - 1, 1)
    p_mb, t_mb = d['proc_read'][0] / 1e6, d['proc_read'][1] / steps / 1e6
    print(f'COL {p_mb:.0f} {t_mb:.2f}')

    def dev(i, ms, per):
        reads, sect, rt, iot = (d[k][i] for k in ('dev_reads', 'dev_sectors', 'dev_rticks', 'dev_ioticks'))
        kb = sect * 512 / 1024 / reads if reads else 0.0
        aw = rt / reads if reads else 0.0
        return (f'dev {sect * 512 / 1e6 / per:.2f} MB, {reads / per:.1f} reads, {kb:.0f} KB/read, r_await {aw:.3f} ms, '
                f'aqu {rt / ms if ms else 0:.2f}, util {100 * iot / ms if ms else 0:.0f} %')

    line = (f'IO prompt {pms:.0f} ms: proc {p_mb:.1f} MB, majflt {d["majflt"][0]:.0f}, hint {d["hint_read"][0] / 1e6:.1f} MB, '
            f'{dev(0, pms, 1)} | decode {dms:.0f} ms, per token of {steps}: proc {t_mb:.2f} MB, '
            f'majflt {d["majflt"][1] / steps:.1f}, hint {d["hint_read"][1] / steps / 1e6:.2f} MB, {dev(1, dms, steps)}')
    if 'hint_cpu' in d:
        cpu_ms = d['hint_cpu'][1] * 1000 / os.sysconf('SC_CLK_TCK')
        line += f' | hint thread cpu {cpu_ms / steps:.2f} ms/token ({100 * cpu_ms / dms if dms else 0:.0f} % of a core)'
    if 'pgscan' in d:
        line += (f' | memcg per token: pgscan {d["pgscan"][1] / steps:.0f}, pgsteal {d["pgsteal"][1] / steps:.0f}, '
                 f'refault {d["refault"][1] / steps:.0f}, psi some {d["psi_some"][1] / steps / 1000:.2f} ms, '
                 f'full {d["psi_full"][1] / steps / 1000:.2f} ms; prompt: pgscan {d["pgscan"][0]:.0f}, '
                 f'refault {d["refault"][0]:.0f}, psi some {d["psi_some"][0] / 1000:.0f} ms, full {d["psi_full"][0] / 1000:.0f} ms; '
                 f'at start file {v["cg_file"][0] / 2**30:.2f} GiB, anon {v["cg_anon"][0] / 2**30:.2f} GiB')
    print(line)


if __name__ == '__main__':
    if len(sys.argv) < 2 or sys.argv[1] not in ('watch', 'span'):
        die(64, 'usage: io-sample.py watch <pid> <file> <out> [--cg] [--ms MS] | span <out> <t0> <prompt_ms> <pred_ms> <n_pred>')
    if sys.argv[1] == 'watch':
        if len(sys.argv) < 5:
            die(64, 'watch <pid> <file> <out> [--cg] [--ms MS]')
        watch(sys.argv[2:])
    else:
        if len(sys.argv) != 7:
            die(64, 'span <out> <t0> <prompt_ms> <pred_ms> <n_pred>')
        span(sys.argv[2:])
