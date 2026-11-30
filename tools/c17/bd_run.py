"""C17 step 1's BD-rate: two celv2enc builds on the 8 sources, q100-190, global-MSE PSNR-Y from --recon.

usage: python -I tools/c17/bd_run.py <old.exe> <new.exe> <sources dir> <work dir> [frames]
NEW_ENV=K=V[,K=V]: environment for the new build's runs only (the same exe twice for a switch). ARGS / NEW_ARGS: options
for both builds' runs / the new build's only.
Writes <work dir>/bd.csv (src, build, q, bytes, psnr_y, psnr_u, psnr_v, ssim2) and prints each source's BD-rate (new against
old) and the mean; then the same on YUV PSNR (6 Y : 1 U : 1 V, each plane's global PSNR).
SSIMULACRA2 (a pass condition, mean BD-rate <= 0%): ss2_m4_reference.py's method on every 4th frame of each --recon,
in a pool beside the encodes, as bd.csv's ssim2 column and a third block with the verdict. SS2=0 skips it.
"""
import csv
import math
import os
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'scripts'))
from bdrate import bd_rate  # noqa: E402

SOURCES = [('air', 'g_air.y4m', True), ('md', 'g_md.y4m', True), ('am', 'g_am30.y4m', True), ('ck', 'g_ck.y4m', True),
           ('ab', 'g_ab.y4m', True), ('yo', 'g_yo.y4m', False), ('cr', 'g_cr.y4m', False), ('pa', 'g_pa.y4m', False)]
QS = [100, 130, 160, 190]
if os.environ.get('BD_SOURCES'):  # e.g. BD_SOURCES=s1:mxam600.y4m:1,s2air:s2_air600.y4m:1 (name:file:anime)
    SOURCES = [(n, f, a == '1') for n, f, a in (x.split(':') for x in os.environ['BD_SOURCES'].split(','))]
if os.environ.get('BD_ONLY'):  # e.g. BD_ONLY=air,ab: those sources only
    SOURCES = [s for s in SOURCES if s[0] in os.environ['BD_ONLY'].split(',')]
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))  # the repo's parent
SSIM2 = os.environ.get('CELV2_SSIM2') or os.path.join((os.environ.get('CELV2_BENCH') or os.path.join(ROOT, 'celv2-bench')), 'tools', 'ssimulacra2.exe')
# celv2-bench/tools/ss2_m4_reference.py's: BT.709 tv-range 10-bit to full-range 16-bit RGB, every 4th frame
VF = ("select='not(mod(n\\,4))',setparams=range=tv:colorspace=bt709:color_primaries=bt709:color_trc=bt709,format=yuv420p10le,"
      "scale=in_range=tv:in_color_matrix=bt709:out_range=pc,format=rgb48be")


def pngs(inp, d, extra=()):
    os.makedirs(d, exist_ok=True)
    subprocess.run(['ffmpeg', '-hide_banner', '-loglevel', 'error', '-y', *extra, '-i', inp, '-vf', VF,
                    '-fps_mode', 'passthrough', '-start_number', '0', os.path.join(d, '%03d.png')], check=True)


def ref_pngs(src, d, frames):
    """The source's first frames as 10-bit (an 8-bit one widened exactly x4) PNGs in d, made once per work dir.
    Returns (d, w, h, frame count)."""
    with open(src, 'rb') as f:
        hdr = f.readline().split()
        w, h = (int(next(t[1:] for t in hdr if t.startswith(c))) for c in (b'W', b'H'))
        ten, fps = any(t.startswith(b'C420p10') for t in hdr), next(t for t in hdr if t.startswith(b'F'))
        size = w * h + 2 * ((w + 1) // 2) * ((h + 1) // 2)
        p, n = d + '.y4m', 0
        with open(p, 'wb') as o:
            o.write(b'YUV4MPEG2 W%d H%d %s Ip C420p10\n' % (w, h, fps))
            while n < frames and f.readline():
                a = np.frombuffer(f.read(size * (2 if ten else 1)), dtype='<u2' if ten else 'u1')
                o.write(b'FRAME\n' + (a if ten else a.astype('<u2') << 2).tobytes())
                n += 1
    if not os.path.isdir(d):
        pngs(p, d + '.tmp')
        os.replace(d + '.tmp', d)
    os.remove(p)
    return d, w, h, n


def ss2_score(ref, rec):
    """Mean SSIMULACRA2 of a raw --recon's every 4th frame against ref_pngs'; deletes the recon and its PNGs."""
    d0, w, h, n = ref
    wide = os.path.getsize(rec) == n * w * h * 3  # global_psnr's rule: 16-bit samples, peak 1023
    d = rec + '_png'
    pngs(rec, d, ['-f', 'rawvideo', '-pix_fmt', 'yuv420p10le' if wide else 'yuv420p', '-s', f'{w}x{h}'])
    ss = [float(subprocess.run([SSIM2, os.path.join(d0, x), os.path.join(d, x)], check=True, capture_output=True,
                               text=True).stdout.split()[-1]) for x in sorted(os.listdir(d))]
    assert len(ss) == (n + 3) // 4 == len(os.listdir(d0)), (rec, len(ss))
    shutil.rmtree(d)
    os.remove(rec)
    return sum(ss) / len(ss)


def y4m_frames(path, n):
    with open(path, 'rb') as f:
        head = f.readline().decode().split()
        w = int(next(t[1:] for t in head if t.startswith('W')))
        h = int(next(t[1:] for t in head if t.startswith('H')))
        size = w * h * 3 // 2
        for _ in range(n):
            if not f.readline():
                return
            yield w, h, np.frombuffer(f.read(size), np.uint8)


def global_psnr(src, recon, n):
    """Each plane's (Y, U, V) over every frame at once (one MSE), at the coded depth: an 8-bit source codes at 10 bits,
    its recon 16-bit samples (the source x4, peak 1023), as the encoder's own --psnr."""
    se, count = [0.0] * 3, [0] * 3
    frames = list(y4m_frames(src, n))
    w, h = frames[0][0], frames[0][1]
    wide = os.path.getsize(recon) == len(frames) * w * h * 3
    with open(recon, 'rb') as r:
        for w, h, yuv in frames:
            rec = np.frombuffer(r.read(w * h * 3), np.uint16) if wide else np.frombuffer(r.read(w * h * 3 // 2), np.uint8)
            o = 0
            for p, size in enumerate((w * h, w * h // 4, w * h // 4)):
                d = yuv[o:o + size].astype(np.int64) * (4 if wide else 1) - rec[o:o + size].astype(np.int64)
                se[p] += float(np.dot(d, d))
                count[p] += size
                o += size
    peak = 1023 if wide else 255
    return [99.0 if e == 0 else 10 * math.log10(peak * peak / (e / c)) for e, c in zip(se, count)]


def main():
    old, new, src_dir, work = sys.argv[1:5]
    frames = int(sys.argv[5]) if len(sys.argv) > 5 else 120
    ss2 = os.environ.get('SS2', '1') != '0'
    new_env = os.environ['NEW_ENV'].split(',') if os.environ.get('NEW_ENV') else []
    if any('=' not in kv for kv in new_env):
        sys.exit(f'NEW_ENV: every element must be K=V: {os.environ["NEW_ENV"]!r}')
    os.makedirs(work, exist_ok=True)
    # The resume key (src, build, q) does not see these, so a rerun with other options must not reuse old rows.
    opts = {'old': os.path.abspath(old), 'new': os.path.abspath(new), 'frames': str(frames),
            'NEW_ARGS': os.environ.get('NEW_ARGS', ''), 'NEW_ENV': os.environ.get('NEW_ENV', '')}
    if os.environ.get('ARGS'):  # only when set: work dirs from before it stay resumable
        opts['ARGS'] = os.environ['ARGS']
    opts_path = os.path.join(work, 'opts.txt')
    if os.path.exists(opts_path):
        with open(opts_path) as f:
            prev = dict(line.rstrip('\n').split('=', 1) for line in f if '=' in line)
        diff = [f'{k}: {prev.get(k)!r} then, {v!r} now' for k, v in opts.items() if prev.get(k) != v]
        if diff:
            sys.exit(f'{work} was run with other options ({"; ".join(diff)}): use another work dir')
    else:
        with open(opts_path, 'w') as f:
            f.writelines(f'{k}={v}\n' for k, v in opts.items())
    out = os.path.join(work, 'bd.csv')
    done, fresh = set(), not os.path.exists(out)
    if not fresh:
        with open(out) as f:
            done = {(r['src'], r['build'], int(r['q'])) for r in csv.DictReader(f)}
    has_col = fresh
    if not fresh:
        with open(out) as f:
            has_col = 'ssim2' in csv.DictReader(f).fieldnames
        if ss2 and not has_col:
            sys.exit(f'{out} has no ssim2 column: SS2=0, or another work dir')
    refs, pending = {}, []
    with open(out, 'a', newline='') as f, ThreadPoolExecutor(os.cpu_count()) as pool:
        wr = csv.writer(f)
        if fresh:  # not "no rows": a rerun after a first encode failed would write the header twice
            wr.writerow(['src', 'build', 'q', 'bytes', 'psnr_y', 'psnr_u', 'psnr_v', 'ssim2'])

        def drain(wait):  # rows in encode order, each once its score is in
            while pending and (wait or pending[0][1].done()):
                row, fut = pending.pop(0)
                wr.writerow(row + [f'{fut.result():.4f}'])
                f.flush()
        if ss2:
            refs = {name: pool.submit(ref_pngs, os.path.join(src_dir, file), os.path.join(work, f'{name}_refpng'), frames)
                    for name, file, _ in SOURCES}
            refs = {k: v.result() for k, v in refs.items()}
        for name, file, anime in SOURCES:
            src = os.path.join(src_dir, file)
            for q in QS:
                for build, exe in (('old', old), ('new', new)):
                    if (name, build, q) in done:
                        continue
                    ivf, rec = os.path.join(work, f'{name}_{build}_{q}.ivf'), os.path.join(work, f'{name}_{build}_{q}_recon.yuv')
                    cmd = [exe, '-i', src, '-o', ivf, '--frames', str(frames), '--qindex', str(q), '--refs', '7',
                           '--workers', 'auto', '--recon', rec] + (['--tune', 'animation'] if anime else [])
                    cmd += os.environ.get('ARGS', '').split()  # e.g. ARGS="--intra64-alt 2": both builds' runs
                    if build == 'new' and os.environ.get('NEW_ARGS'):  # e.g. NEW_ARGS="--real-trellis 1": the new runs only
                        cmd += os.environ['NEW_ARGS'].split()
                    env = dict(os.environ)
                    if build == 'new':  # e.g. NEW_ENV=X_DBREF=1: the new runs only
                        env.update(kv.split('=', 1) for kv in new_env)
                    subprocess.run(cmd, check=True, stderr=subprocess.DEVNULL, env=env)
                    row = [name, build, q, os.path.getsize(ivf)] + [f'{v:.4f}' for v in global_psnr(src, rec, frames)]
                    if ss2:
                        pending.append((row, pool.submit(ss2_score, refs[name], rec)))
                    else:
                        wr.writerow(row + [''] * has_col)
                        f.flush()
                        os.remove(rec)
                    drain(False)
        drain(True)
    rows = {}
    with open(out) as f:
        for r in csv.DictReader(f):
            yuv = (6 * float(r['psnr_y']) + float(r['psnr_u']) + float(r['psnr_v'])) / 8 if r.get('psnr_u') else None
            ss = float(r['ssim2']) if r.get('ssim2') else None
            rows.setdefault(r['src'], {}).setdefault(r['build'], []).append((int(r['q']), int(r['bytes']), float(r['psnr_y']), yuv, ss))
    for k, label in ((2, 'global PSNR-Y'), (3, 'global PSNR-YUV 6:1:1'), (4, 'SSIMULACRA2')):
        if k == 4 and not ss2:
            break
        if k >= 3 and any(t[k] is None for name, _, _ in SOURCES for b in rows[name].values() for t in b):
            if k == 4:
                print('SSIMULACRA2: rows without a score (made with SS2=0) in bd.csv: no BD-rate, no verdict')
            break  # rows from before the chroma (or ssim2) columns
        bds = []
        for name, _, _ in SOURCES:
            o, n_ = sorted(rows[name]['old']), sorted(rows[name]['new'])
            bd = bd_rate([t[1] for t in o], [t[k] for t in o], [t[1] for t in n_], [t[k] for t in n_])
            bds.append(bd)
            print(f'{name}: BD-rate new against old, {label} {bd:+.3f}%')
        mean = sum(bds) / len(bds)
        print(f'mean {mean:+.3f}%, worst {max(bds):+.3f}%')
        if k == 4:
            print(f'SSIMULACRA2 bar (mean <= 0%): {"pass" if mean <= 0 else "FAIL"}')
            over = [f'{name} {bd:+.3f}%' for (name, _, _), bd in zip(SOURCES, bds) if not bd <= 1]  # NaN counts as over
            print(f'sources over +1%: {", ".join(over) or "none"}')


if __name__ == '__main__':
    main()
