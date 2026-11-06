"""Lights and the shot's effects against Doom's rules, tic by tic. An imp stands in front of the start; the player holds
fire with the pistol: the first shots spawn blood (P_SpawnBlood), and once the imp is dead the bullets stop at the wall
behind it and spawn puffs (P_SpawnPuff). Each tic the host copies back only the network's outputs.
- Lights: every lit sector's level and count against T_LightFlash / T_StrobeFlash (world_data's levels, the same
  per-sector random offsets), from the network's own last tic.
- Effects: pellet 0's spawn record (debug outputs) and every effect sprite's last state go through a Python copy of
  fx_stage's rules (Doom's: puff A-D 4 tics, rising 1; blood C-B-A 8 tics, falling to its floor; the first think in
  the spawn tic); its next state against the network's. And where they appear: a puff within 6 units of some line,
  blood within 40 of the imp (where it is now).
Not vacuous: at least 3 puffs, 1 blood and 10 light toggles.   fx_test.py W H K [tics]   -> exp/fx_test.png"""
import sys, numpy as np, torch
sys.path.insert(0, '.'); sys.path.insert(0, 'exp')
import attn_full as af, thinker as th, texdata as td
from compiler import B as BALL
from PIL import Image

n = int(sys.argv[4]) if len(sys.argv) > 4 else 160
spr = af.tex_data()[3]; S = af.lv.m['S']
i = next(j for j, o in enumerate(spr) if o.get('mon') == 3001)   # (the first imp, moved in front of the start)
x0, y0 = -300.0, 256.0
sec = af.lv.sector_at(x0, y0); spr[i]['x'], spr[i]['y'] = x0, y0
spr[i]['sec'] = next(j for j, S_ in enumerate(S) if S_ is sec)
c = af.compile_vis(tex=True, control=True)
lay = af.layout(c); npix = af.HT * af.W; NM = sum('mon' in o for o in spr)
P = np.array([-416., 256.]); x, _, _ = af.embed(c, P, af.lv.floor_under(*P) + 41, 0.0); x = x.cuda()
ch = lambda k: c.inputs[k]
pl, sh = lay['player'], lay['shot']
x[pl, ch('bfire')] = 1.0
fb = af.Feedback(c, x, 4)
REC = ['a', 'b', 'x', 'y', 'z', 'fl', 't', 'dmg', 'mel']
LOG = ['dbg_fx0' + k for k in REC] + ['nfxset']
OC = [0] + [next(iter(c.outputs[k])) for k in ('r', 'g', 'b')] + fb.OC + [next(iter(c.outputs[k])) for k in LOG]
col = dict(fb.col, **{k: 4 + len(fb.OC) + j for j, k in enumerate(LOG)})
eng = af.planned(c, x, [(list(range(lay['pix'], lay['pix'] + npix)), OC[:4]), (fb.rows, OC)])
W_ = af.world_data()['sec']; lit_ = np.nonzero(W_['llt'])[0]; RT = th.RNDTABLE
sec0 = lay['sec']; fxd = [lay['fxd'] + k for k in range(td.NFX)]
fxs = torch.nonzero(x[:, ch('isfx')] > 0.5).flatten().tolist()
mrow = int(torch.nonzero(x[:, ch('ismon')] > 0.5).flatten()[sum('mon' in o for o in spr[:i])])   # the imp's token
base = af.spr_base(); BP, BB = base[td.PUFF], base[td.BLOOD]
A_, B_ = af.ml.A.astype(float), af.ml.B.astype(float)
def line_dist(q):
    e = B_ - A_; t = np.clip(((q - A_) * e).sum(1) / np.maximum((e * e).sum(1), 1e-9), 0, 1)
    return float(np.min(np.hypot(*(A_ + t[:, None] * e - q).T)))

def think(st):
    """fx_stage's one think (Doom's P_MobjThinker for MT_PUFF / MT_BLOOD)."""
    X, Y, Z, VZ, FL, KD, FR, T = st
    if KD == 0: return st
    if KD == 1: Z += 1.0
    else:
        Z += VZ
        if Z <= FL + 0.5: Z, VZ = FL, 0.0
        else: VZ = -2.0 if VZ == 0 else VZ - 1.0
    T -= 1
    if T == 0:
        FR += 1 if KD == 1 else -1; T = 4 if KD == 1 else 8
        if (KD == 1 and FR > 3) or (KD == 2 and FR < 0): KD = 0
    return (X, Y, Z, VZ, FL, KD, FR, T)

bad = n_puff = n_blood = n_tog = 0; imgs = []
for t in range(n):
    prnd = float(x[pl, ch('prnd')]); wis = float(x[pl, ch('wis')])
    lev0 = {s_: float(x[sec0 + s_, ch('slev')]) for s_ in lit_}; lc0 = {s_: float(x[sec0 + s_, ch('slc')]) for s_ in lit_}
    old = {k: tuple(float(x[r_, ch(f_)]) for f_ in ('ax', 'ay', 'fz', 'fvz', 'ffl', 'fxkd', 'fxfr', 'fxt')) for k, r_ in enumerate(fxs)}
    fset = float(x[pl, ch('fxset')]); imp = np.array([float(x[mrow, ch('ax')]), float(x[mrow, ch('ay')])]) * af.SC
    o = eng(x, OC); o = o * (BALL / o[:, :1])
    if t % 6 == 0: imgs.append(np.nan_to_num(o[lay['pix']:lay['pix'] + npix, 1:4].cpu().numpy()).reshape(af.HT, af.W, 3).clip(0, 1))
    O = lambda r_, k: float(o[r_, col[k]])
    # ---- lights
    for s_ in lit_:
        lv, lc = lev0[s_], lc0[s_]; mx, mn = W_['lmx'][s_], W_['lmn'][s_]
        if wis < 0.5:
            if lc == 1:
                n_tog += 1; r_ = RT[int(prnd + W_['lro'][s_]) % 256]
                if W_['llt'][s_] == 1: nl, nc = (mn, (r_ & 7) + 1) if lv == mx else (mx, (r_ & 64) + 1)
                else: nl, nc = (mn, W_['ldk'][s_]) if lv == mx else (mx, 5)
            else: nl, nc = lv, lc - 1
        else: nl, nc = lv, lc
        got = (round(O(lay['sdec'] + s_, 'nslev')), round(O(lay['sdec'] + s_, 'nslc')))
        if got != (nl, nc):
            bad += 1; print(f'tic {t} sector {s_}: network level {got[0]} count {got[1]}, Doom {nl} {nc}', flush=True)
    # ---- effects
    R = {k: O(sh, 'dbg_fx0' + k) for k in REC}
    act = R['a'] > 0.5
    if act:
        q = np.array([R['x'], R['y']]) * af.SC
        if R['b'] > 0.5:
            n_blood += 1; dd = float(np.hypot(*(q - imp)))
            if dd > 40: bad += 1; print(f'tic {t}: blood {dd:.1f} from the imp', flush=True)
        else:
            n_puff += 1; dd = line_dist(q)
            if dd > 6: bad += 1; print(f'tic {t}: puff at {q.round(1)}, {dd:.1f} from the nearest line', flush=True)
    for k, r_ in enumerate(fxs):
        st = old[k]
        if act and k % 7 == 0 and k // 7 == round(fset):     # (pellet 0's slot in the shot's set)
            puff = R['b'] < 0.5; mel = R['mel'] > 0.5; tr = round(R['t']); dmg = round(R['dmg'])
            if puff: fr, tc = (2, 4) if mel else (0, 4 - tr)
            else: fr, tc = (2, 8 - tr) if dmg >= 13 else ((1, 8) if dmg >= 9 else (0, 8))
            st = (R['x'], R['y'], R['z'], 1.0 if puff else 2.0, R['fl'], 1.0 if puff else 2.0, float(fr), float(tc))
        want = think(st)
        d = fxd[k]
        got = tuple(O(d, k_) for k_ in ('nfxx', 'nfxy', 'nfxz', 'nfxvz', 'nfxfl', 'nfxkd', 'nfxfr', 'nfxt'))
        tol = [1e-3, 1e-3, 0.05, 0.01, 0.05, 0.01, 0.01, 0.01]
        live = want[5] > 0 or round(got[5]) > 0
        if live and any(abs(g_ - w_) > tl for g_, w_, tl in zip(got, want, tol)):
            bad += 1; print(f'tic {t} effect {k}: network {np.round(got, 3).tolist()}, Doom {np.round(want, 3).tolist()}', flush=True)
        row = (BP if round(want[5]) == 1 else BB) + 8 * want[6] if want[5] > 0 else BP + 32
        if live and abs(O(d, 'nfxr') - row) > 0.01: bad += 1; print(f'tic {t} effect {k}: picture row {O(d, "nfxr"):.2f}, want {row}', flush=True)
    fb.apply(x, o)
Image.fromarray((np.concatenate([np.concatenate(imgs[r:r + 5], 1) for r in range(0, len(imgs) - 4, 5)], 0) * 255).astype(np.uint8)).save('exp/fx_test.png')
print(f'{n} tics: {n_puff} puffs, {n_blood} blood, {n_tog} light toggles; {bad} wrong')
ok = bad == 0 and n_puff >= 3 and n_blood >= 1 and n_tog >= 10
print('effects and lights vs Doom:', 'all match' if ok else ('too few cases' if bad == 0 else f'{bad} wrong'))
print('-> exp/fx_test.png')
