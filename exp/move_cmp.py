"""Replay one button sequence in ViZDoom and in move_ref; report where positions part.  move_cmp.py [tics] [seed]"""
import sys; sys.path.insert(0, '.'); sys.path.insert(0, 'exp')
import numpy as np
from wad import Wad
from world import Level
from truth25 import MapLines
import move_ref as mr
from move_probe import run, WAD

def buttons(n, seed):
    """Random held buttons, each kept for a while (like a player): forward mostly, some strafing and turning."""
    rng = np.random.default_rng(seed); out = []; cur = (1, 0, 0)
    for t in range(n):
        if t % 12 == 0:
            cur = (rng.choice([1, 1, 1, 0, -1]), rng.choice([0, 0, 0, 1, -1]), rng.choice([0, 0, 1, -1]))
        out.append(cur)
    return out

def vz_seq(bt):
    f, s, t = bt
    return (int(f == 1), int(f == -1), int(s == 1), int(s == -1), int(t == -1), int(t == 1), 0)

if __name__ == '__main__':
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 300; seed = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    mp = Wad(WAD).map('E1M1'); lv = Level(WAD); m = mr.Map(mp, MapLines(mp))
    if __import__('os').environ.get('BMAP', '1') == '1': m.blockmap(Wad(WAD)); m.cellbox = __import__('os').environ.get('CELLBOX') == '1'
    mr.ITERS = int(__import__('os').environ.get('ITERS', 2)); bts = buttons(n, seed); TOL = float(sys.argv[3]) if len(sys.argv) > 3 else 0.5
    real = run([(0,) * 7] * 7 + [vz_seq(b) for b in bts])[7:]
    st = mr.start(m, lv, real[0, 0], real[0, 1], np.deg2rad(real[0, 3])); ours = [st]
    for b in bts: st = mr.tic(m, lv, st, *b); ours.append(st)
    # teacher-forced: each tic from the real state, so a one-off difference shows instead of drifting chaos
    th = 0; forced = []
    for t, b in enumerate(bts):
        th = th + 1 if b[2] else 0
        s0 = dict(x=real[t, 0], y=real[t, 1], z=real[t, 2], ang=np.deg2rad(real[t, 3]), mx=real[t, 4], my=real[t, 5],
                  mz=real[t, 6], th=th - 1 if b[2] else 0)
        _, s0['floorz'], s0['ceilz'] = mr.check(m, lv, s0['x'], s0['y'], 1e9)
        forced.append(mr.tic(m, lv, s0, *b))
    fe = np.array([np.hypot(f['x'] - real[t + 1, 0], f['y'] - real[t + 1, 1]) for t, f in enumerate(forced)])
    fz = np.array([abs(f['z'] - real[t + 1, 2]) for t, f in enumerate(forced)])
    print(f'one tic from the real state: median xy error {np.median(fe):.5f}, 99% {np.percentile(fe, 99):.4f}, max {fe.max():.4f} '
          f'at tic {fe.argmax()}; z wrong on {(fz > 0.01).sum()} tics', [int(t) for t in np.where((fe > 0.05) | (fz > 0.01))[0][:12]])
    for t in [int(t) for t in np.where(fe > 0.05)[0][:int(sys.argv[4]) if len(sys.argv) > 4 else 0]]:
        f = forced[t]
        print('  tic', t, bts[t], 'from', np.round(real[t, [0, 1, 2, 3, 4, 5]], 4), '-> real', np.round(real[t + 1, [0, 1, 4, 5]], 4),
              'ours', np.round([f['x'], f['y'], f['mx'], f['my']], 4))
    o = np.array([[s['x'], s['y'], s['z'], np.rad2deg(s['ang']) % 360] for s in ours])
    err = np.hypot(*(o[:, :2] - real[:, :2]).T); dz = np.abs(o[:, 2] - real[:, 2])
    first = np.argmax((err > TOL) | (dz > 0.01)) if ((err > TOL) | (dz > 0.01)).any() else None
    print(f'{n} tics: max xy error {err.max():.4f}, max z error {dz.max():.3f}, first divergence at tic {first}')
    if first is not None:
        for t in range(max(0, first - 2), min(n + 1, first + 4)):
            print(t, bts[t - 1] if t else None, 'real', np.round(real[t, [0, 1, 2, 3, 4, 5]], 4), 'ours', np.round(o[t], 4),
                  np.round([ours[t]['mx'], ours[t]['my']], 4))
