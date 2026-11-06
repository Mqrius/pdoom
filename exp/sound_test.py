"""The network's sound ids (exp/sound.py plays them), headless (SDL's dummy audio): an imp in front of the start, the
player holds fire for 120 tics, then walks forward. Against the state's own changes: a pistol sound on every tic the
gun enters its firing row, the imp's sight sound when it wakes (its state leaves the stand rows for the run rows),
its pain sound on each entry of its pain row, its death sound when it dies.
sound_test.py W H K   -> DONE with a verdict"""
import os, sys, numpy as np, torch
os.environ['SDL_AUDIODRIVER'] = 'dummy'
sys.path.insert(0, '.'); sys.path.insert(0, 'exp')
import attn_full as af, control as ct, thinker as th, sound
from compiler import B as BALL
spr = af.tex_data()[3]; S = af.lv.m['S']
i = next(j for j, o in enumerate(spr) if o.get('mon') == 3001)
x0, y0 = -300.0, 256.0; sec = af.lv.sector_at(x0, y0); spr[i]['x'], spr[i]['y'] = x0, y0
spr[i]['sec'] = next(j for j, S_ in enumerate(S) if S_ is sec)
c = af.compile_vis(tex=True, control=True); lay = af.layout(c); npix = af.HT * af.W; pl = lay['player']
P = np.array([-416., 256.]); x, _, _ = af.embed(c, P, af.lv.floor_under(*P) + ct.VIEW, 0.0); x = x.cuda()
fb = af.Feedback(c, x, 4)
snd = sound.Sound(c, lay, x)
OC = [0] + [next(iter(c.outputs[k])) for k in ('r', 'g', 'b')] + fb.OC; SC0 = len(OC); OC += snd.OC
eng = af.planned(c, x, [(list(range(lay['pix'], lay['pix'] + npix)), OC[:4])] + fb.plan_outs() + snd.plan_outs())
ch = lambda k: c.inputs[k]
mrow = int(torch.nonzero(x[:, ch('ismon')] > 0.5).flatten()[sum('mon' in o for o in spr[:i])])
NAME = {v: k for k, v in th.SID.items()}; ACT = th._state_rows()['act']
exp = []                                                       # (tic, sound) the state's changes call for
for t in range(160):
    for k, v in ct.button_inputs(1 if t >= 120 else 0, 0, 0).items(): x[pl, ch(k)] = v
    x[pl, ch('bfire')] = 1.0 if t < 120 else 0.0
    w0, m0 = int(round(float(x[pl, ch('wst')]))), int(round(float(x[mrow, ch('mst')])))
    o = eng(x, OC); o = o * (BALL / o[:, :1]); snd.tic(o, SC0, x); fb.apply(x, o)
    w1, m1 = int(round(float(x[pl, ch('wst')]))), int(round(float(x[mrow, ch('mst')])))
    if w1 != w0 and th.ACTIONS[int(ACT[w1])] == 'firepistol': exp.append((t + 1, 'pistol'))
    if m1 != m0:
        a0, a1 = NAME.get(m0, ''), NAME.get(m1, '')
        if 'STND' in a0 and 'RUN' in a1: exp.append((t + 1, 'bgsit'))
        if a1 == 'TROO_PAIN': exp.append((t + 1, 'popain'))
        if a1 == 'TROO_DIE1': exp.append((t + 1, 'bgdth'))
got = [(t, n) for t, n in snd.log if n in ('pistol', 'bgsit', 'popain', 'bgdth')]
print('network:', ' '.join(f'{t}:{n}' for t, n in got))
print('state:  ', ' '.join(f'{t}:{n}' for t, n in exp))
n_ = lambda L, k: sum(1 for _, n in L if n == k)
ok = sorted(got) == sorted(exp) and n_(exp, 'pistol') >= 3 and n_(exp, 'bgdth') == 1
print('other sounds:', sorted({n for _, n in snd.log} - {'pistol', 'bgsit', 'popain', 'bgdth'}))
print('sounds vs the state changes:', 'all match' if ok else 'differ')
print('DONE')
