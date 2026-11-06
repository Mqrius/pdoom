"""The shot's rays against Doom's hitscan (P_LineAttack / PTR_ShootTraverse at slope 0, no autoaim): the player stands at
random places facing a monster, with random draws (prnd); per pose the network gives, for each of its 8 rays (7 pellet
spreads and the accurate centre), the nearest shootable thing it hits (0: a wall stops it first) and its depth. The
reference traces the same ray through the map: a line blocks where it is one-sided, or its floors differ and the
opening's bottom is above shootz (feet + 36), or its ceilings differ and the top is below; a thing is hit where the ray
crosses its box (Doom's diagonal: |offset| <= r (|dx| + |dy|)), shootz is within its height, it is alive and within
2048, and it is nearer than the first blocking line. Disagreements within 2 units of a deciding edge are reported apart.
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

def trace(P, ang, shootz):
    """Doom's verdict: (sprite id or 0, depth along the view, margin to the nearest deciding edge)."""
    d = np.array([np.cos(ang), np.sin(ang)])
    best_w, margin = 1e9, 1e9
    for k in range(len(A)):
        e = B[k] - A[k]; den = d[0] * e[1] - d[1] * e[0]
        if abs(den) < 1e-12: continue
        w = A[k] - P; t = (w[0] * e[1] - w[1] * e[0]) / den; u = (w[0] * d[1] - w[1] * d[0]) / den
        if t <= 0 or u < 0 or u > 1: continue
        f, b = secR[k], secL[k]
        if b is None: blocks = True
        else:
            ob, ot = max(f['f'], b['f']), min(f['c'], b['c'])
            blocks = (f['f'] != b['f'] and ob > shootz) or (f['c'] != b['c'] and ot < shootz)
        if blocks and t < best_w:
            best_w = t; margin = min(margin, min(u, 1 - u) * np.hypot(*e))
    hit, hd = 0, 1e9
    for j, x, y, fz, r, h in things:
        rel = np.array([x, y]) - P; along = rel @ d; off = rel[0] * d[1] - rel[1] * d[0]
        reff = r * (abs(d[0]) + abs(d[1]))
        if along <= 0 or along > 2048: continue
        if not (fz <= shootz <= fz + h): continue
        margin = min(margin, abs(abs(off) - reff))
        if abs(off) > reff: continue
        if along < hd: hd, hit = along, j
    if hit and hd > best_w: margin = min(margin, abs(hd - best_w)); hit = 0
    return (af.NL + hit + 1 if hit else 0), margin

# one plan: poses are written into the player token like play_live's feedback
P0 = np.array([-416., 256.]); x, _, _ = af.embed(c, P0, af.lv.floor_under(*P0) + 41, 0.0); x = x.cuda()
fb = af.Feedback(c, x, 4)
OC = [0] + [next(iter(c.outputs[k])) for k in ('r', 'g', 'b')] + fb.OC + \
     [next(iter(c.outputs['shid%d' % r])) for r in range(8)] + [next(iter(c.outputs['shd%d' % r])) for r in range(8)]
eng = af.planned(c, x, [(list(range(lay['pix'], lay['pix'] + npix)), OC[:4])] + fb.plan_outs() + [([lay['shot']], OC[-16:])])
eng.capture(x); DIRTY = fb.dirty.cuda()
mons = [t for t in things if spr[t[0]].get('mon') is not None]
n_ok = n_edge = n_bad = n_hits = 0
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
    got = o[lay['shot'], -16:-8].cpu().numpy()
    for ray in range(8):
        s_ = RND[(prnd + 3 * ray + 1) % 256] - RND[(prnd + 3 * ray + 2) % 256] if ray < 7 else 0
        want, margin = trace(P, ang + s_ * (2 * np.pi / 16384.0), fl + 36.0)
        g_ = int(round(float(got[ray])))
        n_hits += want != 0
        if g_ == want: n_ok += 1
        elif margin < 2.0: n_edge += 1
        else:
            n_bad += 1
            print(f'pose {p_} ray {ray}: network {g_}, Doom {want} (margin {margin:.1f}) at {P.round(1)} angle {np.degrees(ang):.1f}', flush=True)
print(f'{NP_} poses x 8 rays: {n_ok} agree ({n_hits} hits in the reference), {n_edge} within 2 units of an edge, {n_bad} wrong')
ok = n_bad == 0 and n_hits >= NP_                           # (not vacuous: at least one hit per pose on average)
print('hitscan vs Doom:', 'all match' if ok else ('too few hits tested' if n_bad == 0 else f'{n_bad} wrong'))
print('DONE')
