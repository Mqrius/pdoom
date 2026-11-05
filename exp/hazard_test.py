"""Special sectors (P_PlayerInSpecialSector): standing in a nukage sector (special 7) hurts 5 every 32 tics (when
leveltime & 31 == 0); standing in a secret sector (special 9) counts it once (secretcount, the sector's flag set).
As play_live runs it. hazard_test.py W H K   -> per case a verdict; DONE"""
import sys, numpy as np, torch
sys.path.insert(0, '.'); sys.path.insert(0, 'exp')
import attn_full as af, control as ct
from compiler import B as BALL
c = af.compile_vis(tex=True, control=True); lay = af.layout(c); npix = af.HT * af.W; pl = lay['player']
S_ = af.lv.m['S']; mpS = af.mp['S']


def spot(special):
    """A point well inside a sector with this special (on a grid; the sector found by Doom's own point lookup)."""
    for sid, s in enumerate(mpS):
        if s.get('special') != special: continue
        V = af.ml.A[[j for j, L in enumerate(af.ml.LD) if af.mp['D'][L[5]]['sec'] == sid]]
        for gx in np.linspace(V[:, 0].min(), V[:, 0].max(), 9)[1:-1]:
            for gy in np.linspace(V[:, 1].min(), V[:, 1].max(), 9)[1:-1]:
                sec = af.lv.sector_at(gx, gy)
                if (sec is not None and next(i for i, s2 in enumerate(S_) if s2 is sec) == sid
                        and af.lv.floor_under(gx, gy) == s['f']): return np.array([gx, gy]), sid   # (standing on its floor)
    raise SystemExit(f'no sector with special {special}')


bad = 0
for special in (7, 9):
    P, sid = spot(special)
    x, _, _ = af.embed(c, P, af.lv.floor_under(*P) + ct.VIEW, 0.0); x = x.cuda()
    ch = lambda k: c.inputs[k]
    import thinker as thk
    imps = torch.nonzero((x[:, ch('ismon')] > 0.5) & (x[:, ch('isball')] < 0.5)).flatten()   # the imps lie dead
    x[imps, ch('mst')] = float(thk.SID['TROO_DIE5']); x[imps, ch('mtics')] = -1.0; x[imps, ch('mhp')] = 0.0
    fb = af.Feedback(c, x, 4)
    OC = [0] + [next(iter(c.outputs[k])) for k in ('r', 'g', 'b')] + fb.OC
    eng = af.planned(c, x, [(list(range(lay['pix'], lay['pix'] + npix)), OC[:4])] + fb.plan_outs())
    x[pl, ch('ap')], x[pl, ch('at')] = 50.0, 1.0
    eng.capture(x); DIRTY = fb.dirty.cuda()
    hp, hits, scnt = [], [], []
    for t in range(70):
        for k, v in ct.button_inputs(0, 0, 0).items(): x[pl, ch(k)] = v
        h0 = float(x[pl, ch('hp')])
        o = eng(x, OC, dirty=DIRTY); o = o * (BALL / o[:, :1]); fb.apply(x, o)
        if float(x[pl, ch('hp')]) < h0: hits.append((t, h0 - float(x[pl, ch('hp')]), float(x[pl, ch('ap')]), float(x[pl, ch('pf')])))
        scnt.append(float(x[pl, ch('scnt')]))
    if special == 7:
        # 5 damage, green armour takes 5 // 3 = 1: health -4, armour -1, at tics 0, 32, 64 (leveltime 0, 32, 64)
        ok = [h[0] for h in hits] == [0, 32, 64] and all(abs(h[1] - 4) < 1e-3 for h in hits) and hits[-1][2] == 47.0
        print(f'nukage (sector {sid} at {P.round()}): hurt at tics {[h[0] for h in hits]} by {[h[1] for h in hits]}, '
              f'armour then {[h[2] for h in hits]}, red f {[round(h[3], 3) for h in hits]}  (Doom: tics 0, 32, 64; 4 each; '
              f'armour 49, 48, 47) ' + ('right' if ok else '<- differs'), flush=True)
    else:
        found = float(x[lay['sec'] + sid, ch('sfound')])
        ok = scnt[0] == 1.0 and scnt[-1] == 1.0 and found == 1.0 and not hits
        print(f'secret (sector {sid} at {P.round()}): count after the first tic {scnt[0]:.0f}, after 70 {scnt[-1]:.0f}, '
              f'sector flag {found:.0f}  (Doom: 1, 1, 1) ' + ('right' if ok else '<- differs'), flush=True)
    bad += not ok
print('special sectors vs Doom:', 'all match' if not bad else f'{bad} differ')
print('DONE')
