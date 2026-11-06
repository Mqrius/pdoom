"""The shot against Doom's hitscan with autoaim: the player stands at random places facing a monster, with random
draws (prnd). Doom's P_BulletSlope (P_AimLineAttack along the view, else 5.625 degrees left, else right: a window of
slopes +-100/160 from shootz = feet + 36, narrowed by each two-sided line crossed, the first shootable thing meeting it
is the target, aimed at the middle of the overlap) gives the slope; P_LineAttack at that slope gives, per ray (7 pellet
spreads and the accurate centre), the first thing hit (0: a line stops the bullet first). Things are crossed at their
box diagonal (PIT_AddThingIntercepts). The network gives each ray's hit (the shot token) and the slope (the first shot
ray token). Disagreements within 2 units of a deciding edge or height are reported apart; slopes that differ by more
than 1e-3 are listed (the network measures a thing's distance to its centre).
hitscan_test.py W H K [poses]   -> DONE with a verdict"""
import sys, numpy as np, torch
sys.path.insert(0, '.'); sys.path.insert(0, 'exp')
import attn_full as af, thinker as th, control as ct
from compiler import B as BALL

NP_ = int(sys.argv[4]) if len(sys.argv) > 4 else 60
rng = np.random.default_rng(1)
c = af.compile_vis(tex=True, control=True); lay = af.layout(c); pl = lay['player']; npix = af.HT * af.W
ch = lambda k: c.inputs[k]
mp, ml, S = af.mp, af.ml, af.mp['S']
spr = af.tex_data()[3]
D_ = mp['D']
A, B = ml.A.astype(float), ml.B.astype(float)
secR = [S[D_[L[5]]['sec']] for L in ml.LD]; secL = [S[D_[L[6]]['sec']] if L[6] != -1 else None for L in ml.LD]
things = []                                                   # (sprite index, x, y, floor, radius, height)
for j, o in enumerate(spr):
    t = th.MOBJ.get(o.get('mon')) if 'mon' in o else None
    if t and o['mon'] != th.BALL: things.append((j, o['x'], o['y'], float(S[o['sec']]['f']), t['radius'], t['height']))
    elif o['t'] == 2035: things.append((j, o['x'], o['y'], float(S[o['sec']]['f']), 10.0, 42.0))
RND = th._rnd_rows()['v']

def crossings(P, ang, rng):
    """Doom's intercepts along the trace from P (P_PathTraverse): (distance, 'line', k, margin) and (distance, 'thing',
    index, margin), nearest first; a thing by its box diagonal (PIT_AddThingIntercepts), the one facing the trace."""
    d = np.array([np.cos(ang), np.sin(ang)]) * rng; out = []
    for k in range(len(A)):
        e = B[k] - A[k]; den = d[0] * e[1] - d[1] * e[0]
        if abs(den) < 1e-12: continue
        w = A[k] - P; f = (w[0] * e[1] - w[1] * e[0]) / den; u = (w[0] * d[1] - w[1] * d[0]) / den
        if f < 0 or f > 1 or u < 0 or u > 1: continue
        out.append((f * rng, 'line', k, min(u, 1 - u) * np.hypot(*e)))
    for i, (j, x, y, fz, r, h) in enumerate(things):
        if (d[0] > 0) == (d[1] > 0): p1, p2 = np.array([x - r, y + r]), np.array([x + r, y - r])
        else: p1, p2 = np.array([x - r, y - r]), np.array([x + r, y + r])
        e = p2 - p1; den = d[0] * e[1] - d[1] * e[0]
        if abs(den) < 1e-12: continue
        w = p1 - P; f = (w[0] * e[1] - w[1] * e[0]) / den; u = (w[0] * d[1] - w[1] * d[0]) / den
        if f < 0 or f > 1 or u < 0 or u > 1: continue
        out.append((f * rng, 'thing', i, min(u, 1 - u) * np.hypot(*e)))
    return sorted(out, key=lambda t: t[0])


def opening(k):
    f, b = secR[k], secL[k]
    return None if b is None else (max(f['f'], b['f']), min(f['c'], b['c']), f['f'] != b['f'], f['c'] != b['c'])


def aim(P, ang, shootz):
    """P_AimLineAttack (range 1024): (slope or None, margin in map units)."""
    top, bot, margin = 100.0 / 160.0, -100.0 / 160.0, 1e9
    for dist, kind, k, m in crossings(P, ang, 1024.0):
        margin = min(margin, m); dist = max(dist, 1e-6)
        if kind == 'line':
            o = opening(k)
            if o is None or o[0] >= o[1]: return None, margin
            ob, ot, fd, cd = o
            if fd: sl = (ob - shootz) / dist; margin = min(margin, abs(sl - bot) * dist); bot = max(bot, sl)
            if cd: sl = (ot - shootz) / dist; margin = min(margin, abs(sl - top) * dist); top = min(top, sl)
            if top <= bot: return None, margin
        else:
            j, x, y, fz, r, h = things[k]
            tt, tb = (fz + h - shootz) / dist, (fz - shootz) / dist
            margin = min(margin, abs(tt - bot) * dist, abs(tb - top) * dist)
            if tt < bot or tb > top: continue
            return 0.5 * (min(tt, top) + max(tb, bot)), margin
    return None, margin


def bullet_slope(P, ang, shootz):
    """P_BulletSlope: along the view, else 5.625 degrees left, else right; 0 if none."""
    margin = 1e9
    for da in (0.0, np.pi / 32, -np.pi / 32):
        sl, m = aim(P, ang + da, shootz); margin = min(margin, m)
        if sl is not None: return sl, margin
    return 0.0, margin


def trace(P, ang, shootz, slope):
    """P_LineAttack (range 2048) at slope: (sprite id or 0, margin to the nearest deciding edge)."""
    margin = 1e9
    for dist, kind, k, m in crossings(P, ang, 2048.0):
        margin = min(margin, m); dist = max(dist, 1e-6); zb = shootz + slope * dist
        if kind == 'line':
            o = opening(k)
            if o is None: return 0, margin
            ob, ot, fd, cd = o
            if fd: margin = min(margin, abs(ob - zb))
            if cd: margin = min(margin, abs(ot - zb))
            if (fd and ob > zb) or (cd and ot < zb): return 0, margin
        else:
            j, x, y, fz, r, h = things[k]
            margin = min(margin, abs(zb - fz), abs(zb - fz - h))
            if fz <= zb <= fz + h: return af.NL + j + 1, margin
    return 0, margin

# one plan: poses are written into the player token like play_live's feedback
P0 = np.array([-416., 256.]); x, _, _ = af.embed(c, P0, af.lv.floor_under(*P0) + 41, 0.0); x = x.cuda()
fb = af.Feedback(c, x, 4)
OC = [0] + [next(iter(c.outputs[k])) for k in ('r', 'g', 'b')] + fb.OC + \
     [next(iter(c.outputs['shid%d' % r])) for r in range(8)] + [next(iter(c.outputs['shd%d' % r])) for r in range(8)] + \
     [next(iter(c.outputs['aimsl']))]
eng = af.planned(c, x, [(list(range(lay['pix'], lay['pix'] + npix)), OC[:4])] + fb.plan_outs() + [([lay['shot']], OC[-17:-1]), ([lay['rays'] + 3], [0, OC[-1]])])
eng.capture(x); DIRTY = fb.dirty.cuda()
mons = [t for t in things if spr[t[0]].get('mon') is not None]
n_ok = n_edge = n_bad = n_hits = n_aim = n_lift = 0
for p_ in range(NP_):
    j, mx, my, fz, r, h = mons[rng.integers(len(mons))]
    for _ in range(50):                                        # a free spot 80-500 units away, roughly facing it
        dist = rng.uniform(80, 500); a = rng.uniform(0, 2 * np.pi)
        P = np.array([mx, my]) + dist * np.array([np.cos(a), np.sin(a)])
        if af.lv.leaf_at(*P) is not None: break
    ang = np.arctan2(my - P[1], mx - P[0]) + rng.normal(0, 0.05); fl = af.lv.floor_under(*P); prnd = int(rng.integers(256))
    for k, v in dict(px=P[0] / af.SC, py=P[1] / af.SC, e=(fl + 41) / af.SC, ca=np.cos(ang), sa=np.sin(ang), pz=fl,
                     prnd=float(prnd)).items():
        x[pl, ch(k)] = v
    o = eng(x, OC, dirty=DIRTY); o = o * (BALL / o[:, :1])
    got = o[lay['shot'], -17:-9].cpu().numpy()
    slope, am = bullet_slope(P, ang, fl + 36.0); gs = float(o[lay['rays'] + 3, -1]); n_aim += slope != 0.0
    if abs(gs - slope) > 1e-3 and am >= 2.0:
        print(f'pose {p_}: slope network {gs:.4f}, Doom {slope:.4f} (margin {am:.1f}) at {P.round(1)} z {fl} angle {np.degrees(ang):.1f}', flush=True)
    for ray in range(8):
        s_ = RND[(prnd + 3 * ray + 1) % 256] - RND[(prnd + 3 * ray + 2) % 256] if ray < 7 else 0
        want, margin = trace(P, ang + s_ * (2 * np.pi / 16384.0), fl + 36.0, slope); margin = min(margin, am)
        n_lift += want != trace(P, ang + s_ * (2 * np.pi / 16384.0), fl + 36.0, 0.0)[0]
        g_ = int(round(float(got[ray])))
        n_hits += want != 0
        if g_ == want: n_ok += 1
        elif margin < 2.0: n_edge += 1
        else:
            n_bad += 1
            print(f'pose {p_} ray {ray}: network {g_}, Doom {want} (margin {margin:.1f}) at {P.round(1)} angle {np.degrees(ang):.1f}', flush=True)
print(f'{NP_} poses x 8 rays: {n_ok} agree ({n_hits} hits in the reference; {n_aim} poses autoaimed, {n_lift} rays '
      f'that the slope changes), {n_edge} within 2 units of an edge, {n_bad} wrong')
ok = n_bad == 0 and n_hits >= NP_ and n_lift >= 5          # (not vacuous: hits, and some decided by the slope)
print('hitscan vs Doom:', 'all match' if ok else ('too few hits tested' if n_bad == 0 else f'{n_bad} wrong'))
print('DONE')
