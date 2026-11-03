"""Render one chosen camera with the 2.5D attention network: view25d.py W H K x y angle_deg out.png"""
import sys, time, numpy as np, torch
args = sys.argv[1:]; sys.argv = ['x', args[0], args[1], args[2], 'float32']
sys.path.insert(0, 'exp'); sys.path.insert(0, '.')
import attn25d as a
px, py, ang = float(args[3]), float(args[4]), np.deg2rad(float(args[5]))
eye = a.lv.leaf_at(px, py)['sec']['f'] + 41
mod = a.build(); x, tid, tpart, _ = a.frame(px, py, eye, ang); o = a.run(mod, x)
op = o[a.NL + a.W:]; sc = a.BALL / op[:, a.c0('ball')]
pid = (np.rint(op[:, a.c0('out'):a.c0('out') + 3] * sc[:, None]) @ np.array([256, 16, 1])).astype(int) - 1
ppart = np.where(op[:, a.c0('out') + 3] * sc > 0.5, 1, np.where(op[:, a.c0('out') + 4] * sc > 0.5, 2, 0))
np.savez('exp/view.npz', pid=pid.reshape(a.HT, a.W), ppart=ppart.reshape(a.HT, a.W), tid=tid, tpart=tpart)
print('wall differs %.2f%%, part differs %.2f%%' % (100 * (pid != tid.ravel()).mean(), 100 * (ppart != tpart.ravel()).mean()))
