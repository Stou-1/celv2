r"""detsweep: one md5 per setting group over axes that must not change the bytes (design
docs/superpowers/specs/2026-11-26-checkasm-determinism-design.md, section 6).

usage: python -I detsweep.py light --exe <celv2enc.exe> --out <dir> [--runs 2] [--jobs 3]
  light: md (--tune animation) and yo cut to 1280x720, 17 frames; q130 --refs 7 --workers 1;
         --cpu-threads 1/2/4/8/<this machine's> x --runs each. One md5 per clip, else the first
         difference: IVF frame (coded order), byte and OBU type; then avmdec --recon of both:
         display frame, plane, first sample (x, y), its 128x128 superblock and 8x8 block, samples that differ.
       python -I detsweep.py heavy --exe <celv2enc.exe> --out <dir> [--runs 3] [--jobs 3] [--shares 0,8,head]
                             [--par acslp] [--baseline]
  heavy: the parallel chain's G3 (docs/superpowers/specs/2026-11-27-parallel-chain-design.md, section 9).
         md (--tune animation) and yo, 1080p, 33 frames; q130 --refs 7 --workers 1, CELV2_SIMD=avx2.
         Groups (one md5 each): (clip, preset {default, fast}). In a group: --cpu-threads 1/2/4/8/<this
         machine's> x CELV2_RD_SHARE --shares x CELV2_PAR=--par x --runs, plus one run at CELV2_PAR=-,
         share 8, T <this machine's> (today's behaviour). Each encode's `celv2: settings: rd share X, par Y`
         line must say the share and par letters asked for, else the group cannot be judged (2); an exe
         without that line is refused. One stream a group (T max, share 8, run 0) also writes --recon and
         is decoded by avmdec and dav2d-upstream; both must equal the recon.
         --baseline: for exes older than the settings line: shares 0 and 8 only, no CELV2_PAR, no check.
  selftest: assert-based check of the grouping, the verdict and the settings-line parsing on fake rows.
Exit: 0 every group one md5, 1 a group with several (located) or a decoder unlike the recon, 2 could not
judge (an encode failed, settings not as asked, a file or decoder missing, rows missing); heavy: 1 if any
group is 1, else 2 if any is 2. Resumable: an encode whose .exit holds 0 and whose .ivf exists
is not run again. Children run on CPUs 2-47 (affinity FFFFFFFFFFFC; --affinity <hex> another mask), at most --jobs at once, each
started with 60 GB of RAM free. Output: <out>\det_sweep.csv (one row per encode) and <out>\det_sweep.txt.
"""
import argparse
import csv
import ctypes
import hashlib
import os
import re
import subprocess
import tempfile
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))  # the repo's parent
AVMDEC = os.environ.get('CELV2_AVMDEC') or os.path.join(ROOT, 'avm', '_build', 'Release', 'avmdec.exe')
DAV2D = os.environ.get('CELV2_DAV2D') or os.path.join(ROOT, 'dav2d-upstream', 'build_main', 'tools', 'dav2d.exe')  # upstream dav2d
SETTINGS = re.compile(r'^celv2: settings: rd share (\S+), par ([^,\s]+)(?:, near-opfl \S+)?\s*$', re.M)
SRCDIR = os.path.join((os.environ.get('CELV2_BENCH') or os.path.join(ROOT, 'celv2-bench')), 'sources')
AFF, MEM_GB = 0xFFFFFFFFFFFC, 60
OBU_NAMES = {1: 'sequence header', 2: 'temporal delimiter', 3: 'multi-frame header', 4: 'closed-loop key', 5: 'open-loop key',
             6: 'leading tile group', 7: 'regular tile group', 8: 'metadata', 11: 'leading SEF', 12: 'regular SEF',
             13: 'leading TIP', 14: 'regular TIP', 23: 'film grain model', 24: 'content interpretation', 25: 'padding'}
k32 = ctypes.windll.kernel32
start_lock = threading.Lock()


class Unjudged(Exception):
    """A run that could not be judged: exit code 2."""


def md5(p):
    h = hashlib.md5()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 22), b''):
            h.update(b)
    return h.hexdigest()


class MEMSTAT(ctypes.Structure):
    _fields_ = [('len', ctypes.c_ulong), ('load', ctypes.c_ulong)] + [(n, ctypes.c_ulonglong) for n in
                ('tot', 'avail', 'totpf', 'availpf', 'totv', 'availv', 'ext')]


def free_gb():
    m = MEMSTAT()
    m.len = ctypes.sizeof(m)
    k32.GlobalMemoryStatusEx(ctypes.byref(m))
    return m.avail / 2**30


def run(cmd, base, env=None):
    """One encode on CPUs 2-47: stderr, exit code and times kept beside `base`; skipped if already done."""
    if os.path.exists(base + '.exit') and open(base + '.exit').read().strip() == '0' and os.path.exists(base + '.ivf'):
        return
    with start_lock:
        while free_gb() < MEM_GB:
            time.sleep(30)
        t0 = time.time()
        with open(base + '.err', 'wb') as err:
            p = subprocess.Popen(cmd, stderr=err, stdout=subprocess.DEVNULL, env=env)
        h = ctypes.c_void_p(int(p._handle))
        k32.SetProcessAffinityMask(h, ctypes.c_size_t(AFF))
        pm, sm = ctypes.c_size_t(), ctypes.c_size_t()
        k32.GetProcessAffinityMask(h, ctypes.byref(pm), ctypes.byref(sm))
        if pm.value != AFF:
            p.kill()
            raise Unjudged(f'affinity {pm.value:X}, not {AFF:X}')
        time.sleep(2)
    p.wait()
    ft = [ctypes.c_ulonglong() for _ in range(4)]
    k32.GetProcessTimes(h, *[ctypes.byref(x) for x in ft])
    with open(base + '.exit', 'w') as f:
        f.write(f'{p.returncode}\n')
    with open(base + '.time', 'w') as f:
        f.write(f'wall {time.time() - t0:.1f} cpu {(ft[2].value + ft[3].value) / 1e7:.1f}\n')
    if p.returncode:
        raise Unjudged(f'{os.path.basename(base)}: exit {p.returncode:#x}, stderr in {base}.err')


def pool(fn, todo, jobs):
    """fn(j) for each j, `jobs` at once; the failures' messages."""
    fails = []
    with ThreadPoolExecutor(jobs) as ex:
        for j, fu in [(j, ex.submit(fn, j)) for j in todo]:
            try:
                fu.result()
            except Exception as e:  # noqa: BLE001 - every failure is reported, the rest go on
                fails.append(f'{j}: {e}')
    return fails


def crop_clip(src, dst, w, h, frames):
    """The source's top-left w x h, its first frames (8-bit 4:2:0 y4m), as c22d\\batch.py does."""
    if os.path.exists(dst):
        return
    if not os.path.exists(src):
        raise Unjudged(f'no source {src}')
    with open(src, 'rb') as f:
        head = f.readline().decode().split()
        sw, sh = next(int(x[1:]) for x in head if x[0] == 'W'), next(int(x[1:]) for x in head if x[0] == 'H')
        out = [f'YUV4MPEG2 W{w} H{h} F30:1 Ip C420jpeg\n'.encode()]
        for _ in range(frames):
            f.readline()
            y = f.read(sw * sh)
            u, v = f.read(sw * sh // 4), f.read(sw * sh // 4)
            out.append(b'FRAME\n' + b''.join(y[r * sw:r * sw + w] for r in range(h))
                       + b''.join(p[r * (sw // 2):r * (sw // 2) + w // 2] for p in (u, v) for r in range(h // 2)))
    with open(dst + '.tmp', 'wb') as f:
        f.write(b''.join(out))
    os.replace(dst + '.tmp', dst)


def ivf_frames(p):
    b = open(p, 'rb').read()
    if b[:4] != b'DKIF':
        raise Unjudged(f'{p}: not an IVF')
    at, out = int.from_bytes(b[6:8], 'little'), []
    while at + 12 <= len(b):
        n = int.from_bytes(b[at:at + 4], 'little')
        out.append(b[at + 12:at + 12 + n])
        at += 12 + n
    return out


def obu_at(tu, off):
    """(OBU type, its start) of the OBU holding byte `off` of a temporal unit ([uleb128 size][header] ...)."""
    at = 0
    while at < len(tu):
        size, shift, i = 0, 0, at
        while True:
            c = tu[i]
            size |= (c & 0x7f) << shift
            shift, i = shift + 7, i + 1
            if not c & 0x80:
                break
        if off < i + size:
            return (tu[i] >> 2) & 0x1f, at
        at = i + size
    return None, at


def stage1(a, b):
    """First coded frame and byte that differ between two IVFs."""
    fa, fb = ivf_frames(a), ivf_frames(b)
    for i in range(max(len(fa), len(fb))):
        x, y = (fa[i] if i < len(fa) else b''), (fb[i] if i < len(fb) else b'')
        if x != y:
            off = next((k for k in range(min(len(x), len(y))) if x[k] != y[k]), min(len(x), len(y)))
            t, start = obu_at(x, off) if off < len(x) else (None, len(x))
            name = OBU_NAMES.get(t, f'type {t}') if t is not None else 'past the end'
            return f'coded frame {i} byte {off} ({name} OBU at byte {start}; sizes {len(x)} / {len(y)})'
    return None


def stage2(a, b, w, h, nf, out):
    """avmdec --rawvideo of both; the first display frame, plane and sample that differ."""
    if not os.path.exists(AVMDEC):
        raise Unjudged(f'no avmdec at {AVMDEC}')
    yuv = []
    for p in (a, b):
        o = os.path.join(out, os.path.basename(p)[:-4] + '_avm.yuv')
        run([AVMDEC, '--rawvideo', '-o', o, p], o[:-4])  # pinned like the encodes; a failure is Unjudged
        if not os.path.exists(o):
            raise Unjudged(f'avmdec wrote no {o}')
        yuv.append(open(o, 'rb').read())
    if len(yuv[0]) != len(yuv[1]):
        return f'decoded sizes differ: {len(yuv[0])} / {len(yuv[1])} bytes'
    bps = len(yuv[0]) // (nf * w * h * 3 // 2)  # 1 or 2 bytes a sample
    fsz = w * h * 3 // 2 * bps
    if bps not in (1, 2) or len(yuv[0]) != nf * fsz:
        raise Unjudged(f'avmdec output of {len(yuv[0])} bytes is not {nf} frames of {w}x{h}')
    planes = [('Y', 0, w, h, 0), ('U', w * h * bps, w // 2, h // 2, 1), ('V', w * h * bps * 5 // 4, w // 2, h // 2, 1)]
    for f in range(nf):
        fa, fb = yuv[0][f * fsz:(f + 1) * fsz], yuv[1][f * fsz:(f + 1) * fsz]
        if fa == fb:
            continue
        for name, base, pw, ph, sub in planes:
            pa, pb = fa[base:base + pw * ph * bps], fb[base:base + pw * ph * bps]
            if pa == pb:
                continue
            diff = [k for k in range(0, len(pa), bps) if pa[k:k + bps] != pb[k:k + bps]]
            x, y = (diff[0] // bps) % pw, (diff[0] // bps) // pw
            lx, ly = x << sub, y << sub  # luma position, for the superblock
            return (f'display frame {f} plane {name} first sample (x={x},y={y}) SB({lx >> 7},{ly >> 7}) '
                    f'8x8({x >> 3},{y >> 3}) samples differing {len(diff)} (of {nf} frames)')
    return 'reconstructions equal: only the entropy coding or headers differ'


def light(a):
    os.makedirs(a.out, exist_ok=True)
    if not os.path.exists(a.exe):
        raise Unjudged(f'no exe {a.exe}')
    w, h, nf = 1280, 720, 17
    clips = {'md': True, 'yo': False}
    for c in clips:
        crop_clip(os.path.join(SRCDIR, f'g_{c}.y4m'), os.path.join(a.out, f'{c}720.y4m'), w, h, nf)
    ts = sorted({1, 2, 4, 8, os.cpu_count() or 1})
    jobs = [(c, t, r) for c in clips for t in ts for r in range(a.runs)]
    base = lambda c, t, r: os.path.join(a.out, f'{c}_t{t}_{r}')  # noqa: E731

    def one(j):
        c, t, r = j
        run([a.exe, '-i', os.path.join(a.out, f'{c}720.y4m'), '-o', base(c, t, r) + '.ivf', '--qindex', '130', '--refs', '7',
             '--workers', '1', '--cpu-threads', str(t)] + (['--tune', 'animation'] if clips[c] else []), base(c, t, r))

    env = {n: v for n, v in os.environ.items() if not n.startswith(('X_', 'CELV2_'))}  # the default settings
    os.environ.clear()
    os.environ.update(env)
    fails = pool(one, jobs, a.jobs)
    rows = []
    for c, t, r in jobs:
        b = base(c, t, r)
        ex = open(b + '.exit').read().strip() if os.path.exists(b + '.exit') else 'none'
        rows.append({'clip': c, 'cpu_threads': t, 'run': r, 'exit': ex, 'md5': md5(b + '.ivf') if ex == '0' and os.path.exists(b + '.ivf') else '',
                     'time': open(b + '.time').read().strip() if os.path.exists(b + '.time') else ''})
    with open(os.path.join(a.out, 'det_sweep.csv'), 'w', newline='') as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    lines, verdict = [f'exe {a.exe} md5 {md5(a.exe)}'], 0
    if fails or len(rows) != len(jobs) or any(r['exit'] != '0' or not r['md5'] for r in rows):
        lines += [f'UNJUDGED {x}' for x in fails] or ['UNJUDGED rows missing or encodes failed']
        verdict = 2
    else:
        for c in clips:
            got = [r for r in rows if r['clip'] == c]
            u = sorted({r['md5'] for r in got})
            if len(u) == 1:
                lines.append(f'{c}: one md5 over {len(got)} runs (T {"/".join(map(str, ts))} x {a.runs}): {u[0]}')
                continue
            verdict = 1
            # the reference: the T=1 first run; the first run that differs from it is located
            ref = got[0]
            odd = next(r for r in got if r['md5'] != ref['md5'])
            pa, pb = base(c, ref['cpu_threads'], ref['run']) + '.ivf', base(c, odd['cpu_threads'], odd['run']) + '.ivf'
            lines.append(f'{c}: DIFFER {len(u)} md5: ' + ' '.join(f"T{r['cpu_threads']}/{r['run']}:{r['md5'][:12]}" for r in got))
            lines.append(f'  T={ref["cpu_threads"]} vs T={odd["cpu_threads"]}: {stage1(pa, pb)}')
            lines.append(f'  T={ref["cpu_threads"]} vs T={odd["cpu_threads"]}: {stage2(pa, pb, w, h, nf, a.out)}')
    lines.append(f'detsweep light: exit {verdict}')
    with open(os.path.join(a.out, 'det_sweep.txt'), 'w') as f:
        f.write('\n'.join(lines) + '\n')
    print('\n'.join(lines), flush=True)
    return verdict


HEAVY_CLIPS = {'md': True, 'yo': False}  # clip: --tune animation
PRESETS = ('default', 'fast')


def heavy_jobs(ts, shares, par, runs, baseline):
    """(clip, preset, T, share, par, run) of every encode; par None: CELV2_PAR not set. In each group the T=1
    share-first run 0 comes first (the reference of a mismatch), today's-behaviour run (par '-') last."""
    if baseline:
        shares, par = ['0', '8'], None
    out = []
    for c in HEAVY_CLIPS:
        for p in PRESETS:
            out += [(c, p, t, s, par, r) for t in ts for s in shares for r in range(runs)]
            if not baseline:
                out.append((c, p, max(ts), '8', '-', 0))
    return out


def parse_settings(text):
    """(share, par) from an encode's `celv2: settings: rd share X, par Y` line; None if there is none."""
    m = SETTINGS.search(text)
    return m.groups() if m else None


def judge(rows, check):
    """One group: (verdict, reason, ref, odd). 2: a row failed or (check) its settings line is not what was asked;
    1: several md5 (ref the first row, odd the first that differs from it); 0: one md5."""
    for r in rows:
        if r['exit'] != '0' or not r['md5']:
            return 2, f"{r['name']}: exit {r['exit']}, md5 '{r['md5']}'", None, None
        # par letters are shown in a fixed order (CELV2_PAR=asc prints `par acs`): compare as sets
        if check and (r['got_share'] != r['share'] or sorted(r['got_par']) != sorted(r['par'])):
            return 2, (f"{r['name']}: asked rd share {r['share']}, par {r['par']}; the exe says "
                       + (f"rd share {r['got_share']}, par {r['got_par']}" if r['got_share'] else 'no settings line')), None, None
    u = {r['md5'] for r in rows}
    if len(u) == 1:
        return 0, f'one md5 over {len(rows)} runs: {rows[0]["md5"]}', None, None
    odd = next(r for r in rows if r['md5'] != rows[0]['md5'])
    return 1, f'DIFFER {len(u)} md5', rows[0], odd


def decoders(ivf, rec):
    """avmdec and dav2d-upstream of `ivf` against the encoder's recon: ['avmdec =', 'dav2d DIFFERENT', ...]."""
    want, out = md5(rec), []
    for name, exe in (('avmdec', AVMDEC), ('dav2d', DAV2D)):
        if not os.path.exists(exe):
            raise Unjudged(f'no {name} at {exe}')
        y = f'{ivf[:-4]}_{name}.yuv'
        try:
            run([exe, '--rawvideo', '-o', y, ivf] if name == 'avmdec' else [exe, '-q', '-i', ivf, '-o', y, '--muxer', 'yuv'],
                f'{ivf[:-4]}_{name}')
            out.append(f'{name} ' + ('=' if md5(y) == want else 'DIFFERENT'))
        except Unjudged as e:  # the decoder failed on our stream: a defect, not an unjudged run
            out.append(f'{name} CRASH ({e})')
        if os.path.exists(y):
            os.remove(y)
    return out


def heavy(a):
    os.makedirs(a.out, exist_ok=True)
    if not os.path.exists(a.exe):
        raise Unjudged(f'no exe {a.exe}')
    check = not a.baseline
    # main.cpp prints "celv2: settings: %s" with "rd share ..." built apart, so only the prefix is a literal
    if check and b'celv2: settings: ' not in open(a.exe, 'rb').read():
        raise Unjudged('this exe prints no settings line: CELV2_PAR and share head cannot be checked (--baseline runs share 0/8)')
    w, h, nf = 1920, 1080, 33
    srcs = {c: os.path.join(SRCDIR, f'g_{c}.y4m') for c in HEAVY_CLIPS}
    for s in srcs.values():
        if not os.path.exists(s):
            raise Unjudged(f'no source {s}')
    ts = sorted({1, 2, 4, 8, os.cpu_count() or 1})
    jobs = heavy_jobs(ts, a.shares.split(','), a.par, a.runs, a.baseline)
    name = lambda c, p, t, s, par, r: f'{c}_{p}_t{t}_s{s}_p{"none" if par is None else "off" if par == "-" else par}_{r}'  # noqa: E731
    base = lambda j: os.path.join(a.out, name(*j))  # noqa: E731
    dec_job = {(c, p): (c, p, max(ts), '8', None if a.baseline else a.par, 0) for c in HEAVY_CLIPS for p in PRESETS}
    env0 = {n: v for n, v in os.environ.items() if not n.startswith(('X_', 'CELV2_'))}  # the default settings

    def one(j):
        c, p, t, s, par, r = j
        b = base(j)
        env = dict(env0, CELV2_SIMD='avx2', CELV2_RD_SHARE=s, **({} if par is None else {'CELV2_PAR': par}))
        run([a.exe, '-i', srcs[c], '-o', b + '.ivf', '--frames', str(nf), '--qindex', '130', '--refs', '7', '--workers', '1',
             '--cpu-threads', str(t)] + (['--tune', 'animation'] if HEAVY_CLIPS[c] else []) + (['--preset', 'fast'] if p == 'fast' else [])
            + (['--recon', b + '_rec.yuv'] if dec_job[(c, p)] == j else []), b, env)

    t0 = time.time()
    fails = pool(one, jobs, a.jobs)
    rows = []
    for j in jobs:
        c, p, t, s, par, r = j
        b = base(j)
        ex = open(b + '.exit').read().strip() if os.path.exists(b + '.exit') else 'none'
        got = parse_settings(open(b + '.err', errors='replace').read()) if os.path.exists(b + '.err') else None
        rows.append({'name': name(*j), 'clip': c, 'preset': p, 'cpu_threads': t, 'share': s, 'par': '' if par is None else par, 'run': r,
                     'exit': ex, 'md5': md5(b + '.ivf') if ex == '0' and os.path.exists(b + '.ivf') else '',
                     'got_share': got[0] if got else '', 'got_par': got[1] if got else '',
                     'time': open(b + '.time').read().strip() if os.path.exists(b + '.time') else ''})
    with open(os.path.join(a.out, 'det_sweep.csv'), 'w', newline='') as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    lines = [f'exe {a.exe} md5 {md5(a.exe)}', f'{"baseline: shares 0/8, no CELV2_PAR, no settings check" if a.baseline else f"shares {a.shares}, par {a.par}"}; '
             f'T {"/".join(map(str, ts))} x {a.runs}; {len(jobs)} encodes'] + [f'UNJUDGED {x}' for x in fails]
    verdicts = []
    for c in HEAVY_CLIPS:
        for p in PRESETS:
            got = [r for r in rows if r['clip'] == c and r['preset'] == p]
            v, why, ref, odd = judge(got, check)
            lines.append(f'{c} {p}: {why}')
            if v == 1:
                lines.append('  ' + ' '.join(f"T{r['cpu_threads']}/s{r['share']}/p{r['par'] or 'none'}/{r['run']}:{r['md5'][:12]}" for r in got))
                pa, pb = os.path.join(a.out, ref['name'] + '.ivf'), os.path.join(a.out, odd['name'] + '.ivf')
                lines.append(f"  {ref['name']} vs {odd['name']}: {stage1(pa, pb)}")
                lines.append(f"  {ref['name']} vs {odd['name']}: {stage2(pa, pb, w, h, nf, a.out)}")
            if v != 2:
                b = base(dec_job[(c, p)])
                if not os.path.exists(b + '_rec.yuv'):
                    raise Unjudged(f'no recon {b}_rec.yuv')
                dec = decoders(b + '.ivf', b + '_rec.yuv')
                lines.append(f"  decoders vs recon ({os.path.basename(b)}): {', '.join(dec)}")
                if any(not d.endswith(' =') for d in dec):
                    v = 1
            verdicts.append(v)
    verdict = 1 if 1 in verdicts else 2 if fails or 2 in verdicts else 0
    lines += [f'this invocation {time.time() - t0:.0f} s (encodes skipped as done are not in it)', f'detsweep heavy: exit {verdict}']
    with open(os.path.join(a.out, 'det_sweep.txt'), 'w') as f:
        f.write('\n'.join(lines) + '\n')
    print('\n'.join(lines), flush=True)
    return verdict


def selftest():
    """Grouping, verdict and settings-line parsing on fake rows; stage1's location on two fake IVFs."""
    ts = [1, 2, 4, 8, 48]
    full = heavy_jobs(ts, ['0', '8', 'head'], 'as', 3, False)
    assert len(full) == 4 * 46, len(full)
    assert full[0] == ('md', 'default', 1, '0', 'as', 0) and full[45] == ('md', 'default', 48, '8', '-', 0)
    base = heavy_jobs(ts, ['0', '8', 'head'], 'as', 3, True)
    assert len(base) == 4 * 30 and {j[3] for j in base} == {'0', '8'} and {j[4] for j in base} == {None}
    assert parse_settings('celv2: vulkan\ncelv2: settings: rd share head, par as\nframe 1\n') == ('head', 'as')
    assert parse_settings('celv2: settings: rd share 8, par -\r\n') == ('8', '-')
    assert parse_settings('celv2: settings: rd share yield, par acs, near-opfl on\r\n') == ('yield', 'acs')
    assert parse_settings('celv2: vulkan\n') is None

    def row(n, md, share='8', par='as', got=('8', 'sa'), ex='0'):
        return {'name': n, 'exit': ex, 'md5': md, 'share': share, 'par': par, 'got_share': got[0] if got else '', 'got_par': got[1] if got else ''}
    assert judge([row('a', 'x'), row('b', 'x'), row('c', 'x', '0', '-', ('0', '-'))], True)[0] == 0
    v, _, ref, odd = judge([row('a', 'x'), row('b', 'x'), row('c', 'y')], True)
    assert v == 1 and ref['name'] == 'a' and odd['name'] == 'c'
    assert judge([row('a', 'x'), row('b', 'x', 'head', 'as', ('0', 'as'))], True)[0] == 2  # an old exe: head read as 0
    assert judge([row('a', 'x'), row('b', 'x', '8', 'as', ('8', 's'))], True)[0] == 2  # letter a not in effect
    assert judge([row('a', 'x'), row('b', 'x', got=None)], True)[0] == 2  # no settings line
    assert judge([row('a', 'x', got=None), row('b', 'x', got=None)], False)[0] == 0  # --baseline: no check
    assert judge([row('a', 'x'), row('b', '', ex='0xc0000005')], True)[0] == 2

    def ivf(frames):
        return b'DKIF' + bytes(2) + (32).to_bytes(2, 'little') + bytes(24) + b''.join(
            len(f).to_bytes(4, 'little') + bytes(8) + f for f in frames)
    tg = lambda last: bytes([4, 7 << 2, 0xaa, 0xbb, last])  # noqa: E731 - one regular tile group OBU of 4 bytes
    with tempfile.TemporaryDirectory() as d:
        pa, pb = os.path.join(d, 'a.ivf'), os.path.join(d, 'b.ivf')
        open(pa, 'wb').write(ivf([tg(1), tg(2)]))
        open(pb, 'wb').write(ivf([tg(1), tg(3)]))
        loc = stage1(pa, pb)
        assert loc == 'coded frame 1 byte 4 (regular tile group OBU at byte 0; sizes 5 / 5)', loc
        assert stage1(pa, pa) is None
    print('detsweep selftest: ok', flush=True)
    return 0


def main():
    global AFF
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('mode', choices=['light', 'heavy', 'selftest'])
    ap.add_argument('--exe')
    ap.add_argument('--out')
    ap.add_argument('--runs', type=int, help='runs per setting (light 2, heavy 3)')
    ap.add_argument('--jobs', type=int, default=3)
    ap.add_argument('--shares', default='0,8,head', help='heavy: CELV2_RD_SHARE values (spec default 0,8,head)')
    ap.add_argument('--par', default='acslp', help='heavy: CELV2_PAR letters (spec default: all parts, a s c p l)')
    ap.add_argument('--baseline', action='store_true', help='heavy: shares 0/8 only, no CELV2_PAR, no settings-line check')
    ap.add_argument('--affinity', default=f'{AFF:X}', help='children\'s CPU mask, hex (default FFFFFFFFFFFC: CPUs 2-47)')
    a = ap.parse_args()
    AFF = int(a.affinity, 16)
    if a.mode == 'selftest':
        return selftest()
    if not a.exe or not a.out:
        ap.error('--exe and --out are required')
    a.runs = a.runs or (2 if a.mode == 'light' else 3)
    try:
        return (light if a.mode == 'light' else heavy)(a)
    except Unjudged as e:
        print(f'UNJUDGED {e}\ndetsweep {a.mode}: exit 2', flush=True)
        return 2


if __name__ == '__main__':
    sys.exit(main())
