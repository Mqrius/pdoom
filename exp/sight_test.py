"""Monster sight against Doom's P_CheckSight: the player stands at random free places; per pose the network gives each
monster's sight of the player (nmsee, on its decision token). The reference crosses the segment from the monster's eye
(z + 42) to the player with every line: a one-sided or closed line blocks; otherwise Doom narrows one window, from
the player's feet to the top of its head (56): where floors differ the opening's bottom raises the window's bottom
slope ((bottom - eye) / f, f the crossing's fraction of the way), where ceilings differ its top lowers the top slope;
the player is out of sight once the top slope is at or below the bottom one. Cases decided within 2 units (of a line's
end, or between the slopes at the player's distance) are reported apart; so are cases where two different lines shut
the window together (the network tests each line alone). Not vacuous: some sights blocked by heights alone (the old
rule's failure: a gunner below a ledge) must be among the cases.   sight_test.py W H K [poses]   -> DONE"""
import sys, numpy as np, torch
sys.path.insert(0, '.'); sys.path.insert(0, 'exp')
import attn_full as af, thinker as th
from compiler import B as BALL

NP_ = int(sys.argv[4]) if len(sys.argv) > 4 else 60
rng = np.random.default_rng(2)
c = af.compile_vis(tex=True, control=True); lay = af.layout(c); pl = lay['player']; npix = af.HT * af.W
ch = lambda k: c.inputs[k]
mp, ml, S = af.mp, af.ml, af.mp['S']
D_ = mp['D']
A, B = ml.A.astype(float), ml.B.astype(float)
secR = [S[D_[L[5]]['sec']] for L in ml.LD]; secL = [S[D_[L[6]]['sec']] if L[6] != -1 else None for L in ml.LD]


def sight(M, mz, P, pz, heights=True):
    """Doom's verdict (True: in sight), its margin, and whether only lines together shut it (no single line)."""
    zs = mz + 42.0; top, bot = pz + 56.0 - zs, pz - zs; d = P - M
    margin, alone, crossed = 1e9, False, []
    for k in range(len(A)):
        e = B[k] - A[k]; den = d[0] * e[1] - d[1] * e[0]
        if abs(den) < 1e-12: continue
        w = A[k] - M; f = (w[0] * e[1] - w[1] * e[0]) / den; u = (w[0] * d[1] - w[1] * d[0]) / den
        if f <= 0 or f >= 1 or u < 0 or u > 1: continue
        margin = min(margin, min(u, 1 - u) * np.hypot(*e))
        F, Bk = secR[k], secL[k]
        if Bk is None: return False, margin, False
        ob, ot = max(F['f'], Bk['f']), min(F['c'], Bk['c'])
        if ob >= ot: return False, margin, False
        if not heights: continue
        lo = (ob - zs) / f if F['f'] != Bk['f'] else -1e9; hi = (ot - zs) / f if F['c'] != Bk['c'] else 1e9
        crossed.append((lo, hi))
    for lo, hi in crossed:
        bot, top = max(bot, lo), min(top, hi)
        if lo >= pz + 56.0 - zs or hi <= pz - zs: alone = True
    margin = min(margin, abs(top - bot))
    seen = top > bot
    return seen, margin, (not seen) and not alone


# one plan: poses are written into the player token like play_live's feedback
P0 = np.array([-416., 256.]); x, _, _ = af.embed(c, P0, af.lv.floor_under(*P0) + 41, 0.0); x = x.cuda()
fb = af.Feedback(c, x, 4)
mov = torch.nonzero(x[:, ch('ismon')] > 0.5).flatten().cpu().numpy()
imps = [(m, r) for m, r in enumerate(mov) if x[r, ch('mhp')] > 0 and x[r, ch('isbd')] < 0.5] if 'isbd' in c.inputs else \
       [(m, r) for m, r in enumerate(mov) if x[r, ch('mhp')] > 0]
SEE = next(iter(c.outputs['nmsee']))
OC = [0] + [next(iter(c.outputs[k])) for k in ('r', 'g', 'b')] + fb.OC + [SEE]
dec = [lay['mdec'] + m for m, _ in imps]
eng = af.planned(c, x, [(list(range(lay['pix'], lay['pix'] + npix)), OC[:4])] + fb.plan_outs() + [(dec, [0, SEE])])
eng.capture(x); DIRTY = fb.dirty.cuda()
Ms = [(np.array([float(x[r, ch('ax')]), float(x[r, ch('ay')])]) * af.SC, float(x[r, ch('mz')])) for _, r in imps]
print(f'{len(imps)} monsters, e.g. at {Ms[0][0].round(1)} z {Ms[0][1]}')
lo_, hi_ = np.minimum(A.min(0), B.min(0)), np.maximum(A.max(0), B.max(0))
n_ok = n_edge = n_two = n_bad = n_seen = n_height = 0
for p_ in range(NP_):
    for _ in range(200):
        P = rng.uniform(lo_, hi_)
        if af.lv.leaf_at(*P) is not None: break
    ang = rng.uniform(0, 2 * np.pi); fl = af.lv.floor_under(*P)
    for k, v in dict(px=P[0] / af.SC, py=P[1] / af.SC, e=(fl + 41) / af.SC, ca=np.cos(ang), sa=np.sin(ang), pz=fl).items():
        x[pl, ch(k)] = v
    o = eng(x, OC, dirty=DIRTY); o = o * (BALL / o[:, :1])
    got = o[dec, -1].cpu().numpy()
    for i, (M, mz) in enumerate(Ms):
        want, margin, two = sight(M, mz, P, fl)
        flat, _, _ = sight(M, mz, P, fl, heights=False)                    # (heights out of the way: walls alone)
        g_ = bool(got[i] > 0.5); n_seen += want; n_height += flat and not want
        if g_ == want: n_ok += 1
        elif margin < 2.0: n_edge += 1
        elif two: n_two += 1
        else:
            n_bad += 1
            print(f'pose {p_} monster {i}: network {g_} ({got[i]:.2f}), Doom {want} (margin {margin:.1f}) player {P.round(1)} '
                  f'z {fl}, monster {M.round(1)} z {mz}', flush=True)
n = NP_ * len(Ms)
print(f'{NP_} poses x {len(Ms)} monsters: {n_ok} agree ({n_seen} in sight, {n_height} blocked by heights alone), '
      f'{n_edge} within 2 units, {n_two} shut by two lines together, {n_bad} wrong')
ok = n_bad == 0 and n_seen >= NP_ // 4 and n_height >= 5
print('sight vs Doom:', 'all match' if ok else ('too few cases' if n_bad == 0 else f'{n_bad} wrong'))
print('DONE')
