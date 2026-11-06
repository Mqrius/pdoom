"""A/B exactness for engine changes: plays T tics as play_live does (walking forward, turning, firing), and saves every
tic's outputs (pixels and the game's feedback channels) to exp/ab_<name>.npz, or compares them bit for bit with a
saved run.   exact_ab.py W H K save|cmp name [T]   -> DONE"""
import sys, numpy as np, torch
sys.path.insert(0, '.'); sys.path.insert(0, 'exp')
import attn_full as af, control as ct
from compiler import B as BALL
mode, name = sys.argv[4], sys.argv[5]; T = int(sys.argv[6]) if len(sys.argv) > 6 else 12
c = af.compile_vis(tex=True, control=True); lay = af.layout(c); npix = af.HT * af.W; pl = lay['player']
st1 = next(t for t in af.mp['T'] if int(t[3]) == 1)          # player 1's start (MAP=E1Mn: any level)
P = np.array([float(st1[0]), float(st1[1])]); x, _, _ = af.embed(c, P, af.lv.floor_under(*P) + 41, np.radians(float(st1[2]))); x = x.cuda()
fb = af.Feedback(c, x, 4)
OC = [0] + [next(iter(c.outputs[k])) for k in ('r', 'g', 'b')] + fb.OC
eng = af.planned(c, x, [(list(range(lay['pix'], lay['pix'] + npix)), OC[:4])] + fb.plan_outs()); eng.capture(x)
DIRTY = fb.dirty.cuda(); outs = []
for t in range(T):
    for k, v in ct.button_inputs(1, 0, 1 if t % 4 < 2 else 0).items(): x[pl, c.inputs[k]] = v
    x[pl, c.inputs['bfire']] = 1.0 if t % 3 == 0 else 0.0
    o = eng(x, OC, dirty=DIRTY); outs.append(o.cpu().numpy().copy()); o = o * (BALL / o[:, :1]); fb.apply(x, o)
outs = np.stack(outs); path = f'exp/ab_{name}.npz'
if mode == 'save': np.savez_compressed(path, o=outs); print('saved', outs.shape, '->', path)
else:
    ref = np.load(path)['o']; same = np.array_equal(ref, outs, equal_nan=True)
    d = np.abs(np.nan_to_num(ref) - np.nan_to_num(outs))
    print(f'bit-identical: {same}; differing entries {int((d > 0).sum())} of {d.size}, max diff {d.max():.3g}; '
          f'per tic {[int((d[i] > 0).sum()) for i in range(len(d))]}')
print('DONE')
