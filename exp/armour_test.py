"""Armour (P_DamageMobj): an awake imp next to the player (as attack_test) hurts it; each tic the host copies back only
the network's outputs. Per run the player starts with some armour; every tic health, armour and armour type are
checked against Doom's rule applied to the tic's raw damage (dbg_pdmg: the network's sum of hits, before armour):
saved = damage / 3 (green, type 1) or / 2 (blue, type 2), at most the armour left (then the type goes); health -=
damage - saved. Also the red palette (damagecount) against ST_doPaletteStuff.
armour_test.py W H K [tics]   -> per run a verdict; DONE"""
import sys, numpy as np, torch
sys.path.insert(0, '.'); sys.path.insert(0, 'exp')
n = int(sys.argv[4]) if len(sys.argv) > 4 else 160; sys.argv = sys.argv[:4]
import attn_full as af, thinker as th
from compiler import B as BALL

spr = af.tex_data()[3]; S = af.lv.m['S']; x0, y0 = -360.0, 256.0                  # melee range: scratches every attack
i = next(j for j, o in enumerate(spr) if o.get('mon') == 3001)
b = next(j for j, o in enumerate(spr) if o.get('mon') == th.BALL)
sec = af.lv.sector_at(x0, y0)
for j in (i, b): spr[j]['x'], spr[j]['y'] = x0, y0; spr[j]['sec'] = next(k for k, S_ in enumerate(S) if S_ is sec)
c = af.compile_vis(tex=True, control=True)
lay = af.layout(c); npix = af.HT * af.W
P = np.array([-416., 256.]); x, _, _ = af.embed(c, P, af.lv.floor_under(*P) + 41, 0.0); x = x.cuda()
ch = lambda k: c.inputs[k]
mrows = torch.nonzero(x[:, ch('ismon')] > 0.5).flatten(); row = int(mrows[sum('mon' in o for o in spr[:i])])   # (the imp's mover row: movers are in sprite order)
fb = af.Feedback(c, x, 4)
OC = [0] + [next(iter(c.outputs[k])) for k in ('r', 'g', 'b')] + fb.OC + [next(iter(c.outputs['dbg_pdmg']))]
eng = af.planned(c, x, [(list(range(lay['pix'], lay['pix'] + npix)), OC[:4]), (fb.rows + mrows.tolist(), OC)])   # (pixels: colour only)
eng.capture(x); DIRTY = fb.dirty.cuda()
pl, pe = lay['player'], lay['pend']; dcol = 4 + len(fb.OC)
x_init = x.clone()
pal = af.pal_rows()
bad = 0
for ap0, at0 in ((100.0, 1.0), (200.0, 2.0), (4.0, 1.0), (0.0, 0.0)):
    x.copy_(x_init)
    x[row, ch('mst')], x[row, ch('mtics')] = th.SID['TROO_RUN1'], 0.0          # awake
    x[pl, ch('hp')], x[pl, ch('ap')], x[pl, ch('at')], x[pl, ch('dcnt')] = 200.0, ap0, at0, 0.0
    R = dict(hp=200.0, ap=ap0, at=at0, dc=0.0); hits, diffs, dead = 0, 0, False
    for t in range(n):
        o = eng(x, OC, dirty=DIRTY); o = o * (BALL / o[:, :1])
        d = int(round(float(o[pe, dcol])))
        fb.apply(x, o)
        if d: hits += 1
        sv = 0
        if R['at']:
            sv = d // 3 if R['at'] == 1 else d // 2
            if R['ap'] <= sv: sv = R['ap']; R['at'] = 0.0
            R['ap'] -= sv
        R['hp'] = max(R['hp'] - (d - sv), 0.0); R['dc'] = min(max(R['dc'] - 1, 0) + d - sv, 100)
        p_ = (min((int(R['dc']) + 7) >> 3, 7) + 1) if R['dc'] > 0 else 0
        G = {k: float(x[pl, ch(k)]) for k in ('hp', 'ap', 'at', 'dcnt', 'pf')}
        ok = (abs(G['hp'] - R['hp']) < 1e-3 and abs(G['ap'] - R['ap']) < 1e-3 and abs(G['at'] - R['at']) < 1e-3
              and abs(G['dcnt'] - R['dc']) < 1e-3 and abs(G['pf'] - pal['f'][p_]) < 1e-3)
        if d or not ok:
            print(f'  tic {t:3d}: damage {d:2d} -> hp {G["hp"]:5.0f} ap {G["ap"]:4.0f} type {G["at"]:.0f} red f {G["pf"]:.3f}'
                  f'   (Doom {R["hp"]:5.0f} {R["ap"]:4.0f} {R["at"]:.0f} {pal["f"][p_]:.3f})' + ('' if ok else '  <- differs'), flush=True)
        diffs += not ok
    bad += diffs + (hits == 0)
    print(f'armour {ap0:.0f} type {at0:.0f}: {hits} hits, ' + ('all tics match' if not diffs else f'{diffs} tics differ')
          + ('' if hits else ' (NO hits: nothing tested)'), flush=True)
print('armour vs reference:', 'all match' if not bad else f'{bad} problems')
print('DONE')
