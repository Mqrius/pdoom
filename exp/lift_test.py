"""World state: a lift. The player walks over a walk-over lift line (88; line 593 by default, tag 1: sector 98) and
stops; the host copies back only the network's outputs. From the tic the lift starts (mode 6), its floor is checked
against Doom's lift (T_PlatRaise: down 4 a tic to the lowest surrounding floor, 105 tics there, up 4 a tic home).
lift_test.py W H K [line]   -> per tic the lift's state; DONE with a verdict; exp/lift_test.png"""
import sys, numpy as np, torch
sys.path.insert(0, '.'); sys.path.insert(0, 'exp')
LINE = int(sys.argv[4]) if len(sys.argv) > 4 else 593; sys.argv = sys.argv[:4]
import attn_full as af, control as ct
from compiler import B as BALL
from PIL import Image
c = af.compile_vis(tex=True, control=True); lay = af.layout(c); npix = af.HT * af.W; pl = lay['player']
A, Bv = af.ml.A[LINE], af.ml.B[LINE]; E_ = Bv - A; n_ = np.array([E_[1], -E_[0]]) / np.hypot(*E_)
P = (A + Bv) / 2 + 24.0 * n_; ang = float(np.arctan2(-n_[1], -n_[0]))
x, _, _ = af.embed(c, P, af.lv.floor_under(*P) + ct.VIEW, ang); x = x.cuda()
ch = lambda k: c.inputs[k]
tag = af.ml.LD[LINE][4]; lsec = next(i for i, s_ in enumerate(af.mp['S']) if s_['tag'] == tag); srow = lay['sec'] + lsec
fb = af.Feedback(c, x, 4)
OC = [0] + [next(iter(c.outputs[k])) for k in ('r', 'g', 'b')] + fb.OC
eng = af.planned(c, x, [(list(range(lay['pix'], lay['pix'] + npix)), OC[:4])] + fb.plan_outs())
W_ = af.world_data(); low = float(W_['sec']['slow'][lsec]); home = float(af.mp['S'][lsec]['f'])
print(f'lift line {LINE}: tag {tag}, sector {lsec}, floor {home:.0f}, lowers to {low:.0f}; player at ({P[0]:.0f}, {P[1]:.0f})', flush=True)
ref, t0, bad, imgs = None, None, 0, []
for t in range(320):
    b = ct.button_inputs(1 if t < 6 else 0, 0, 0)
    for k, v in b.items(): x[pl, ch(k)] = v
    o = eng(x, OC); o = o * (BALL / o[:, :1])
    if t % 16 == 0: imgs.append(np.nan_to_num(o[lay['pix']:lay['pix'] + npix, 1:4].cpu().numpy()).reshape(af.HT, af.W, 3).clip(0, 1))
    fb.apply(x, o)
    got = (float(x[srow, ch('sf')]), int(round(float(x[srow, ch('smode')]))), int(round(float(x[srow, ch('stimer')]))))
    if ref is None and got[1] == 6: t0, ref = t, dict(f=home, m=6, t=0); print(f'tic {t}: the lift starts', flush=True); continue
    if ref is None: continue
    r = ref
    if r['m'] == 6:
        r['f'] = max(r['f'] - 4, low)
        if r['f'] <= low: r['m'], r['t'] = 7, 105
    elif r['m'] == 7:
        r['t'] -= 1
        if r['t'] <= 0: r['m'] = 8
    elif r['m'] == 8:
        r['f'] = min(r['f'] + 4, home)
        if r['f'] >= home: r['m'] = 0
    ok = abs(got[0] - r['f']) < 1e-3 and got[1] == r['m'] and (r['m'] != 7 or got[2] == r['t'])
    bad += not ok
    if not ok or (t - t0) % 20 == 0:
        print(f'tic {t:3d}: floor {got[0]:6.1f} mode {got[1]} timer {got[2]:3d}   (ref {r["f"]:6.1f} {r["m"]} {r["t"]:3d})'
              + ('' if ok else '  <- differs'), flush=True)
done = ref is not None and ref['m'] == 0
print('lift vs reference:', 'never started' if ref is None else ('all tics match' if not bad else f'{bad} tics differ') +
      ('' if done else ' (not back home yet)'))
sheet = np.concatenate(imgs[:12], 1)
Image.fromarray((sheet * 255).astype('uint8')).resize((sheet.shape[1] * 2, int(sheet.shape[0] * 2 * 1.2)), 0).save('exp/lift_test.png')
print('DONE')
