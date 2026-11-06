"""A level on the GPU: MAP=E1Mn map_frame.py W H K [tics] [walk]: plans the level's network, then runs tics from player
1's start with no buttons (walk: forward, turning a little every 12 tics; each tic the player must stand on or above
Doom's floor there and be in Doom's sector) (the host copies back the network's outputs) and saves the first and last frames side by side
(exp/map_frame_<MAP>.png). Prints the player's state per few tics: a quick look for what breaks on a new level.
-> exp/map_frame_<MAP>.png"""
import sys, numpy as np, torch
sys.path.insert(0, '.'); sys.path.insert(0, 'exp')
import attn_full as af, control as ct
from compiler import B as BALL
from PIL import Image
n = int(sys.argv[4]) if len(sys.argv) > 4 else 12
c = af.compile_vis(tex=True, control=True); lay = af.layout(c); npix = af.HT * af.W; pl = lay['player']
st = next(t for t in af.mp['T'] if int(t[3]) == 1)
P = np.array([float(st[0]), float(st[1])]); x, _, _ = af.embed(c, P, af.lv.floor_under(*P) + ct.VIEW, np.radians(float(st[2]))); x = x.cuda()
fb = af.Feedback(c, x, 4)
OC = [0] + [next(iter(c.outputs[k])) for k in ('r', 'g', 'b')] + fb.OC
eng = af.planned(c, x, [(list(range(lay['pix'], lay['pix'] + npix)), OC[:4])] + fb.plan_outs())
ch = lambda k: c.inputs[k]
imgs = []; WALK = 'walk' in sys.argv[5:]; bad = 0
sid = lambda p_: next(i for i, s_ in enumerate(af.lv.m['S']) if s_ is af.lv.sector_at(*p_))
for t in range(n):
    if WALK:
        for k, v in ct.button_inputs(1, 0, 1 if (t // 12) % 3 == 2 else 0).items(): x[pl, ch(k)] = v
    o = eng(x, OC); o = o * (BALL / o[:, :1])
    if t in (0, n - 1): imgs.append(np.nan_to_num(o[lay['pix']:lay['pix'] + npix, 1:4].cpu().numpy()).reshape(af.HT, af.W, 3).clip(0, 1))
    fb.apply(x, o)
    if WALK:
        q = np.array([float(x[pl, ch('px')]), float(x[pl, ch('py')])]) * af.SC; z = float(x[pl, ch('pz')])
        fz, ws, gs = af.lv.floor_under(*q), sid(q), int(round(float(x[pl, ch('psid')])))
        if z < fz - 0.5 or ws != gs:
            bad += 1; print(f'tic {t}: at {q.round(1)} z {z} (Doom floor {fz}), sector {gs} (Doom {ws})', flush=True)
    if t % 4 == 0 or t == n - 1:
        g = {k: round(float(x[pl, ch(k)]) * (af.SC if k in ('px', 'py') else 1.0), 1) for k in ('px', 'py', 'pz', 'hp', 'psid', 'am', 'wpn', 'wam', 'dcnt')}
        print(f'tic {t}: {g}; nan in frame: {bool(torch.isnan(o).any())}', flush=True)
Image.fromarray((np.concatenate(imgs, 1) * 255).astype(np.uint8)).resize((af.W * 4, af.HT * 2), Image.NEAREST).save(f'exp/map_frame_{af.MAP}.png')
if WALK: print(f'walk: {n} tics, {bad} wrong')
print(f'-> exp/map_frame_{af.MAP}.png')
