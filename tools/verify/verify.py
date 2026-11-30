r"""Tiered verification of a celv2enc build against a base build (design: verify-tiers-design.md, stage 0).
usage: python -I tools\verify\verify.py clips                        make the stage-0 clips (sources\s0\<clip>.y4m)
       python -I tools\verify\verify.py s0 --exe <new> --base <base>  stage 0, then the 1080p 33f md5 check if SAME
       python -I tools\verify\verify.py selftest                      assert checks of the verdict and the cache key
       [--config <verify.toml>] (default: next to this script)
s0 exit: 0 SAME (stage 0 and 1080p), 10 DIFF-OK (go to stage 1), 1 FAIL, 2 cannot judge (missing exe/file/row).
Results are cached in <cache>\<k[:2]>\<k>.json (encode: exe + DLLs, args, CELV2_*/X_* env, input sha256; decode: + the
decoder's sha256). Children run at low priority on the config's CPUs, one start at a time with >= mem_gb GB free."""
import argparse
import csv
import ctypes
import hashlib
import json
import os
import shutil
import subprocess
import sys
import threading
import time
import tomllib
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
PRIO = {'below_normal': 0x4000, 'idle': 0x40, 'normal': 0x20}
k32 = ctypes.windll.kernel32
k32.GetCurrentProcess.restype = ctypes.c_void_p
start_lock, cache_lock = threading.Lock(), threading.Lock()
C = {}  # the config


def log(s):
    print(s, flush=True)


def hfile(p, algo='md5', h=None):
    h = h or hashlib.new(algo)
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 22), b''):
            h.update(b)
    return h


def cpu_mask(spec):  # "24-47" or "24-35,40-47" -> mask; CPUs 0 and 1 stay Windows'
    m = 0
    for part in spec.split(','):
        a, _, b = part.partition('-')
        for c in range(int(a), int(b or a) + 1):
            m |= 1 << c
    if m & 3 or not m:
        sys.exit(f'cpus "{spec}": CPUs 0 and 1 must stay free, and the set must not be empty')
    return m


class MEMSTAT(ctypes.Structure):
    _fields_ = [('len', ctypes.c_ulong), ('load', ctypes.c_ulong)] + [(n, ctypes.c_ulonglong) for n in
                ('tot', 'avail', 'totpf', 'availpf', 'totv', 'availv', 'ext')]


def free_gb():
    m = MEMSTAT()
    m.len = ctypes.sizeof(m)
    k32.GlobalMemoryStatusEx(ctypes.byref(m))
    return m.avail / 2**30


def run(cmd, base):  # one child (as c22d\batch.py): memory gate, priority, affinity checked, stderr kept
    aff = C['mask']
    with start_lock:  # shortcut: no wait for the last start to grow; fine for 33f 1080p, add one for longer clips
        while free_gb() < C['mem_gb']:
            time.sleep(10)
        t0 = time.time()
        with open(base + '.err', 'wb') as err:
            p = subprocess.Popen(cmd, stderr=err, stdout=subprocess.DEVNULL, creationflags=C['prio'])
        h = ctypes.c_void_p(int(p._handle))
        k32.SetProcessAffinityMask(h, ctypes.c_size_t(aff))  # already inherited from this process; set to be sure
        pm, sm = ctypes.c_size_t(), ctypes.c_size_t()
        k32.GetProcessAffinityMask(h, ctypes.byref(pm), ctypes.byref(sm))
        if pm.value != aff:
            p.kill()
            raise RuntimeError(f'affinity {pm.value:X}, not {aff:X}')
    p.wait()
    ft = [ctypes.c_ulonglong() for _ in range(4)]
    k32.GetProcessTimes(h, *[ctypes.byref(x) for x in ft])
    return p.returncode, round(time.time() - t0, 2), round((ft[2].value + ft[3].value) / 1e7, 2)


# ---- cache -------------------------------------------------------------------------------------------------------

def cpath(k, ext='.json'):
    return os.path.join(C['cache'], k[:2], k + ext)


def cget(k):
    p = cpath(k)
    return json.load(open(p)) if os.path.exists(p) else None


def cput(k, v):
    p = cpath(k)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p + '.tmp', 'w') as f:
        json.dump(v, f, indent=1)
    os.replace(p + '.tmp', p)


def enc_key(exe_hash, opts, env, input_sha):
    e = sorted((n, v) for n, v in env.items() if n.upper().startswith(('CELV2_', 'X_')))
    return hashlib.sha256(json.dumps(['enc1', exe_hash, opts, e, input_sha]).encode()).hexdigest()


def dec_key(ekey, dec_sha):
    return hashlib.sha256(json.dumps(['dec1', ekey, dec_sha]).encode()).hexdigest()


def exe_hash(exe):  # the exe's bytes and every DLL beside it
    h = hfile(exe, 'sha256')
    d = os.path.dirname(exe)
    for n in sorted(x for x in os.listdir(d) if x.lower().endswith('.dll')):
        h.update(n.lower().encode())
        hfile(os.path.join(d, n), h=h)
    return h.hexdigest()


def input_shas(paths):  # sha256 memo keyed by (path, size, mtime)
    p = os.path.join(C['cache'], 'inputs.json')
    memo = json.load(open(p)) if os.path.exists(p) else {}
    out = {}
    for x in paths:
        st = os.stat(x)
        m = memo.get(x)
        if not m or m['size'] != st.st_size or m['mtime_ns'] != st.st_mtime_ns:
            log(f'sha256 {x}')
            m = memo[x] = {'size': st.st_size, 'mtime_ns': st.st_mtime_ns, 'sha256': hfile(x, 'sha256').hexdigest()}
        out[x] = m['sha256']
    os.makedirs(C['cache'], exist_ok=True)
    with open(p + '.tmp', 'w') as f:
        json.dump(memo, f, indent=1)
    os.replace(p + '.tmp', p)
    return out


def probe(exe, eh):  # which options this exe knows; parse errors come before the -i/-o check
    k = 'probe_' + eh
    r = cget(k)
    if r is None:
        def knows(*a):
            p = subprocess.run([exe, *a], capture_output=True, text=True, creationflags=C['prio'])
            return '-i and -o are required' in p.stderr
        r = {'cpu_threads': knows('--cpu-threads', '3'), 'preset_fast': knows('--preset', 'fast')}
        cput(k, r)
    return r


# ---- jobs --------------------------------------------------------------------------------------------------------

def make_jobs(tier, exes, clips, frames, settings, inputs):
    """One job per (clip, setting, which); jobs with the same cache key share one encode."""
    jobs = []
    for which, (exe, eh, pr) in exes.items():
        for clip, inp in clips.items():
            for s in settings(clip):
                j = {'tier': tier, 'clip': clip, 'setting': s, 'which': which, 'exe': exe, 'input': inp}
                if s == 'fast' and not pr['preset_fast']:
                    j['status'] = 'unsupported'  # this exe has no --preset fast: no result, never a pass
                    jobs.append(j)
                    continue
                opts = ['--frames', str(frames), '--qindex', str(C['qindex']), '--refs', str(C['refs']),
                        '--workers', 'auto', '--recon'] + (['--tune', 'animation'] if clip in C['anime'] else []) \
                    + list(C['settings'][s]) + (['--cpu-threads', str(C['threads'])] if pr['cpu_threads'] else [])
                j.update(opts=opts, key=enc_key(eh, opts, os.environ, inputs[inp]))
                jobs.append(j)
    return jobs


def encode(j, work, keep_ivf):
    """The job's encode result (cache, else run). Returns (result, cache_hit); a failure is never cached."""
    r = cget(j['key'])
    if r is not None:
        return r, True
    b = os.path.join(work, j['key'][:16])
    cmd = [j['exe'], '-i', j['input'], '-o', b + '.ivf']
    for o in j['opts']:
        cmd += [o, b + '_rec.yuv'] if o == '--recon' else [o]
    code, wall, cpu = run(cmd, b)
    r = {'exit': code, 'wall': wall, 'cpu': cpu, 'exe': j['exe'], 'args': j['opts'], 'input': j['input']}
    if code == 0 and os.path.exists(b + '.ivf') and os.path.exists(b + '_rec.yuv'):
        r.update(stream_md5=hfile(b + '.ivf').hexdigest(), bytes=os.path.getsize(b + '.ivf'),
                 recon_md5=hfile(b + '_rec.yuv').hexdigest())
        os.remove(b + '_rec.yuv')
        if keep_ivf:
            os.makedirs(os.path.dirname(cpath(j['key'])), exist_ok=True)
            shutil.copyfile(b + '.ivf', cpath(j['key'], '.ivf'))
        cput(j['key'], r)
    else:
        r['exit'] = code or -1
        r['stderr'] = open(b + '.err', errors='replace').read()[-2000:]
    return r, False


def decode(j, er, work, decs):
    """Both decoders vs the encoder's recon md5: '=' / 'DIFFERENT' / 'CRASH n' per decoder (cached per decoder)."""
    out = {}
    for name, (exe, sha) in decs.items():
        k = dec_key(j['key'], sha)
        r = cget(k)
        if r is None:
            b = os.path.join(work, j['key'][:16])
            ivf = b + '.ivf' if os.path.exists(b + '.ivf') else cpath(j['key'], '.ivf')
            if not os.path.exists(ivf):  # a cached 1080p encode keeps no ivf: encode again, it must give the same md5
                cmd = [j['exe'], '-i', j['input'], '-o', b + '.ivf'] + [x for o in j['opts'] for x in
                                                                     ([o, b + '_rec.yuv'] if o == '--recon' else [o])]
                code = run(cmd, b)[0]
                if os.path.exists(b + '_rec.yuv'):
                    os.remove(b + '_rec.yuv')
                if code or hfile(b + '.ivf').hexdigest() != er['stream_md5']:
                    raise RuntimeError(f'{j["clip"]} {j["setting"]}: re-encode for decoding gave exit {code} / another md5')
                ivf = b + '.ivf'
            y = f'{b}_{name}.yuv'
            cmd = ([exe, '--rawvideo', '-o', y, ivf] if name == 'avmdec' else
                   [exe, '-q', '-i', ivf, '-o', y, '--muxer', 'yuv'])
            code, wall, cpu = run(cmd, f'{b}_{name}')
            got = hfile(y).hexdigest() if code == 0 and os.path.exists(y) else ''
            r = {'exit': code, 'md5': got, 'wall': wall, 'cpu': cpu,
                 'result': f'CRASH {code}' if code else ('=' if got == er['recon_md5'] else 'DIFFERENT')}
            if os.path.exists(y):
                os.remove(y)
            if not code:
                cput(k, r)
        out[name] = r['result']
    return out


def pool(fn, items):
    errs = []
    with ThreadPoolExecutor(C['jobs']) as ex:
        for it, fu in [(it, ex.submit(fn, it)) for it in items]:
            try:
                fu.result()
            except Exception as e:  # noqa: BLE001 - the row stays without a result, so the verdict is 2 or FAIL
                errs.append(f'{it}: {e}')
                log(f'ERROR {it}: {e}')
    return errs


def run_tier(jobs, work, keep_ivf, decs, decode_all):
    """Encode every unique key, then decode the new rows (all of them, or only where the md5 differs from base)."""
    t0 = time.time()
    by_key, res = {}, {}
    for j in jobs:
        if 'key' in j:
            by_key.setdefault(j['key'], j)

    def do_enc(k):
        res[k] = encode(by_key[k], work, keep_ivf)
        log(f'{by_key[k]["tier"]} {by_key[k]["clip"]} {by_key[k]["setting"]}: exit {res[k][0]["exit"]}'
            + (' (cache)' if res[k][1] else f' wall {res[k][0]["wall"]}s'))

    errs = pool(do_enc, list(by_key))
    base_md5 = {(j['clip'], j['setting']): res[j['key']][0].get('stream_md5') for j in jobs
                if j['which'] == 'base' and j.get('key') in res}
    dec_res, todo = {}, set()
    for j in jobs:
        er = res.get(j.get('key'), ({},))[0]
        if j['which'] == 'new' and er.get('stream_md5') and (
                decode_all or er['stream_md5'] != base_md5.get((j['clip'], j['setting']))):
            todo.add(j['key'])

    def do_dec(k):
        dec_res[k] = decode(by_key[k], res[k][0], work, decs)

    errs += pool(do_dec, sorted(todo))
    rows = []
    for j in jobs:
        er, hit = res.get(j.get('key'), ({}, False))
        d = dec_res.get(j.get('key'), {})
        status = j.get('status') or ('missing' if not er else 'ok' if er['exit'] == 0 else 'encode-fail')
        rows.append({'tier': j['tier'], 'clip': j['clip'], 'setting': j['setting'], 'which': j['which'],
                     'exe': j['exe'], 'status': status, 'stream_md5': er.get('stream_md5', ''),
                     'bytes': er.get('bytes', ''), 'recon_md5': er.get('recon_md5', ''),
                     'avmdec': d.get('avmdec', ''), 'dav2d': d.get('dav2d', ''), 'exit': er.get('exit', ''),
                     'cache_hit': int(hit), 'wall': er.get('wall', ''), 'cpu': er.get('cpu', ''),
                     'key': j.get('key', '')})
    return rows, errs, time.time() - t0


def verdict(rows, pairs, decode_all):
    """(exit code, notes). FAIL 1 > cannot judge 2 > DIFF-OK 10 > SAME 0. A missing result is never a pass."""
    by = {(r['clip'], r['setting'], r['which']): r for r in rows}
    fail, cant, diff = [], [], []
    for c, s in pairs:
        n, b = by.get((c, s, 'new')), by.get((c, s, 'base'))
        if n is None or b is None:
            cant.append(f'{c} {s}: no {"new" if n is None else "base"} row')
            continue
        if 'encode-fail' in (n['status'], b['status']):
            fail.append(f'{c} {s}: encode failed (new exit {n["exit"]}, base exit {b["exit"]})')
            continue
        if n['status'] != 'ok' or b['status'] != 'ok':
            cant.append(f'{c} {s}: new {n["status"]}, base {b["status"]}')
            continue
        decs = (n['avmdec'], n['dav2d'])
        if any(d not in ('', '=') for d in decs):
            fail.append(f'{c} {s}: decoder vs recon: avmdec {n["avmdec"]}, dav2d {n["dav2d"]}')
            continue
        same = n['stream_md5'] == b['stream_md5']
        if (decode_all or not same) and '' in decs:
            cant.append(f'{c} {s}: not decoded')
            continue
        if not same:
            diff.append(f'{c} {s}: md5 new {n["stream_md5"][:12]} base {b["stream_md5"][:12]}, '
                        f'bytes {n["bytes"]} vs {b["bytes"]}, both decoders = recon')
    return (1 if fail else 2 if cant else 10 if diff else 0), fail + cant + diff


NAMES = {0: 'SAME', 10: 'DIFF-OK', 1: 'FAIL', 2: 'CANNOT JUDGE'}


# ---- commands ----------------------------------------------------------------------------------------------------

def crop_y4m(src, dst, w, h, frames):  # centre w x h of an 8-bit 4:2:0 y4m, its first frames; header kept but W/H
    with open(src, 'rb') as f:
        head = f.readline().decode().split()
        sw, sh = (int(next(x for x in head if x[0] == t)[1:]) for t in 'WH')
        cs = next((x for x in head if x[0] == 'C'), 'C420')
        if not cs.startswith('C420') or cs.startswith('C420p1') or sw < w or sh < h:
            raise ValueError(f'{src}: {cs} {sw}x{sh}, need 8-bit 4:2:0 at least {w}x{h}')
        x0, y0 = (sw - w) // 2 & ~1, (sh - h) // 2 & ~1
        head = [f'W{w}' if x[0] == 'W' else f'H{h}' if x[0] == 'H' else x for x in head]
        out = [(' '.join(head) + '\n').encode()]
        for i in range(frames):
            if not f.readline().startswith(b'FRAME'):
                raise ValueError(f'{src}: frame {i} missing')
            fr = f.read(sw * sh * 3 // 2)
            y, u, v = fr[:sw * sh], fr[sw * sh:sw * sh * 5 // 4], fr[sw * sh * 5 // 4:]
            out.append(b'FRAME\n' + b''.join(y[(y0 + r) * sw + x0:(y0 + r) * sw + x0 + w] for r in range(h))
                       + b''.join(p[(y0 // 2 + r) * (sw // 2) + x0 // 2:(y0 // 2 + r) * (sw // 2) + x0 // 2 + w // 2]
                                  for p in (u, v) for r in range(h // 2)))
    with open(dst + '.tmp', 'wb') as f:
        f.write(b''.join(out))
    os.replace(dst + '.tmp', dst)


def s0_clip(c):
    return os.path.join(C['sources'], 's0', f'{c}.y4m')


def cmd_clips():
    s = C['s0']
    os.makedirs(os.path.join(C['sources'], 's0'), exist_ok=True)
    for c in s['clips']:
        dst = s0_clip(c)
        if os.path.exists(dst):
            log(f'{dst} exists')
            continue
        crop_y4m(os.path.join(C['sources'], f'g_{c}.y4m'), dst, s['width'], s['height'], s['frames'])
        log(f'{dst} written')
    return 0


def cmd_s0(a):
    if os.path.exists(C['speedrun_lock']):
        log(f'a speed run is on ({C["speedrun_lock"]} exists): not starting')
        return 2
    need = [a.exe, a.base, C['avmdec'], C['dav2d']] + [s0_clip(c) for c in C['s0']['clips']] \
        + [os.path.join(C['sources'], f'g_{c}.y4m') for c in C['p33']['clips']]
    miss = [p for p in need if not os.path.isfile(p)]
    if miss:
        log('missing: ' + ', '.join(miss) + ('  (stage-0 clips: run "verify.py clips")' if any('\\s0\\' in m for m in miss) else ''))
        return 2
    # this process and so every child: low priority, the config's CPUs
    k32.SetPriorityClass(ctypes.c_void_p(k32.GetCurrentProcess()), C['prio'])
    if not k32.SetProcessAffinityMask(ctypes.c_void_p(k32.GetCurrentProcess()), ctypes.c_size_t(C['mask'])):
        log('could not set this process\'s affinity')
        return 2
    t_all = time.time()
    exes = {}
    for which, exe in (('new', os.path.abspath(a.exe)), ('base', os.path.abspath(a.base))):
        eh = exe_hash(exe)
        exes[which] = (exe, eh, probe(exe, eh))
    decs = {n: (C[n], hfile(C[n], 'sha256').hexdigest()) for n in ('avmdec', 'dav2d')}
    rd = os.path.join(C['out'], time.strftime('%Y%m%d-%H%M%S'))
    work = os.path.join(rd, 'work')
    os.makedirs(work)
    s0c = {c: s0_clip(c) for c in C['s0']['clips']}
    inputs = input_shas(list(s0c.values()))
    jobs = make_jobs('s0', exes, s0c, C['s0']['frames'], lambda c: C['s0']['settings'], inputs)
    rows, errs, t_s0 = run_tier(jobs, work, True, decs, True)
    code, notes = verdict(rows, [(c, s) for c in s0c for s in C['s0']['settings']], True)
    lines = [f'stage 0: {NAMES[code]} ({len(jobs)} rows, wall {t_s0:.1f} s)'] + [f'  {x}' for x in notes]
    t_p = None
    if code == 0:  # stage-0 clips miss tiles, 1080p-only paths, frames past 17, scene cuts: 1080p 33f must match too
        pc = C['p33']
        p33c = {c: os.path.join(C['sources'], f'g_{c}.y4m') for c in pc['clips']}
        inputs = input_shas(list(p33c.values()))
        settings = lambda c: ['default'] + (['fast'] if c in pc['fast_clips'] else [])  # noqa: E731
        jobs = make_jobs('p33', exes, p33c, pc['frames'], settings, inputs)
        prow, perr, t_p = run_tier(jobs, work, False, decs, False)
        rows += prow
        errs += perr
        code, notes = verdict(prow, [(c, s) for c in p33c for s in settings(c)], False)
        lines += [f'1080p {pc["frames"]}f: {NAMES[code]} ({len(jobs)} rows, wall {t_p:.1f} s)'] + [f'  {x}' for x in notes]
    shutil.rmtree(work, ignore_errors=True)
    with open(os.path.join(rd, 'rows.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    lines = [f'verdict: {NAMES[code]} (exit {code})', f'new  {exes["new"][0]} sha256 {exes["new"][1][:16]} {exes["new"][2]}',
             f'base {exes["base"][0]} sha256 {exes["base"][1][:16]} {exes["base"][2]}'] + lines \
        + [f'errors: {e}' for e in errs] + [f'total wall {time.time() - t_all:.1f} s, '
                                            f'{sum(r["cache_hit"] for r in rows)}/{len(rows)} rows from the cache']
    with open(os.path.join(rd, 'summary.txt'), 'w') as f:
        f.write('\n'.join(lines) + '\n')
    log('\n'.join(lines) + f'\n{rd}')
    return code


def cmd_selftest():
    def row(c, s, which, md5='a', status='ok', avm='=', dav='='):
        return {'clip': c, 'setting': s, 'which': which, 'status': status, 'stream_md5': md5, 'bytes': 1,
                'avmdec': avm if which == 'new' else '', 'dav2d': dav if which == 'new' else '',
                'exit': 0 if status == 'ok' else 3}
    pairs = [('md', 'default'), ('yo', 'fast')]
    same = [row('md', 'default', 'new'), row('md', 'default', 'base'), row('yo', 'fast', 'new'), row('yo', 'fast', 'base')]
    assert verdict(same, pairs, True)[0] == 0
    diff = same[:2] + [row('yo', 'fast', 'new', md5='b'), row('yo', 'fast', 'base')]
    assert verdict(diff, pairs, True)[0] == 10
    assert verdict(same[:2] + [row('yo', 'fast', 'new', md5='b', dav='DIFFERENT'), same[3]], pairs, True)[0] == 1
    assert verdict(same[:2] + [row('yo', 'fast', 'new', avm='CRASH 1'), same[3]], pairs, True)[0] == 1
    assert verdict(same[:2] + [row('yo', 'fast', 'new', status='encode-fail'), same[3]], pairs, True)[0] == 1
    assert verdict(same[:3], pairs, True)[0] == 2  # a missing row
    assert verdict(same[:2] + [row('yo', 'fast', 'new', status='unsupported'), same[3]], pairs, True)[0] == 2
    assert verdict(same[:2] + [row('yo', 'fast', 'new', md5='b', avm='', dav=''), same[3]], pairs, False)[0] == 2
    p1 = [row('md', 'default', 'new', avm='', dav=''), row('md', 'default', 'base')]
    assert verdict(p1, pairs[:1], False)[0] == 0 and verdict(p1, pairs[:1], True)[0] == 2
    k = enc_key('e', ['--qindex', '130'], {'PATH': 'x', 'X_FOO': '1'}, 'i')
    assert k == enc_key('e', ['--qindex', '130'], {'PATH': 'y', 'X_FOO': '1'}, 'i')
    assert k != enc_key('e', ['--qindex', '130'], {'PATH': 'x', 'X_FOO': '2'}, 'i')
    assert k != enc_key('e', ['--qindex', '130'], {'PATH': 'x'}, 'i')
    assert k != enc_key('e', ['--qindex', '131'], {'PATH': 'x', 'X_FOO': '1'}, 'i')
    assert k != enc_key('f', ['--qindex', '130'], {'PATH': 'x', 'X_FOO': '1'}, 'i')
    assert k != enc_key('e', ['--qindex', '130'], {'PATH': 'x', 'X_FOO': '1'}, 'j')
    assert dec_key(k, 'd1') != dec_key(k, 'd2')
    assert cpu_mask('24-47') == 0xFFFFFF000000
    log('selftest: all checks passed')
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('cmd', choices=['clips', 's0', 'selftest', 'speed', 's1', 's2'])
    ap.add_argument('--exe')
    ap.add_argument('--base')
    ap.add_argument('--config', default=os.path.join(HERE, 'verify.toml'))
    a = ap.parse_args()
    if a.cmd in ('speed', 's1', 's2'):
        log(f'{a.cmd}: not implemented yet')
        return 2
    if a.cmd == 'selftest':
        return cmd_selftest()
    with open(a.config, 'rb') as f:
        C.update(tomllib.load(f))
    root = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))  # the repo's parent
    for k in ('sources', 'cache', 'out', 'speedrun_lock', 'avmdec', 'dav2d'):
        C[k] = os.path.join(root, os.path.expandvars(C[k]))  # an absolute value is kept
    C['mask'], C['prio'] = cpu_mask(C['cpus']), PRIO[C['priority']]
    if a.cmd == 'clips':
        return cmd_clips()
    if not (a.exe and a.base):
        ap.error('s0 needs --exe and --base')
    return cmd_s0(a)


if __name__ == '__main__':
    sys.exit(main())
