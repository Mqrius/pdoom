"""Snapshot files (as play_live's Tab) for chosen poses, to trace and compare with real Doom without playing there.
pose_snap.py W H K name x y angle_deg [name x y angle ...]  -> exp/snaps/snap_<name>.npz (no marks)"""
import sys, numpy as np, torch
args = sys.argv[4:]; sys.argv = sys.argv[:4]
sys.path.insert(0, '.'); sys.path.insert(0, 'exp')
import attn_full as af
c = af.compile_vis(tex=True, control=True); lay = af.layout(c); pl = lay['player']
for i in range(0, len(args), 4):
    name, x, y, a = args[i], float(args[i + 1]), float(args[i + 2]), float(args[i + 3])
    P = np.array([x, y]); xx, _, _ = af.embed(c, P, af.lv.floor_under(*P) + 41, np.radians(a))
    mrows = torch.nonzero(xx[:, c.inputs['ismon']] > 0.5).flatten()
    np.savez(f'exp/snaps/snap_{name}.npz', img=np.zeros((af.HT, af.W, 3), np.uint8), marks=np.zeros((0, 2), int),
             note=f'pose {x} {y} {a}', W=af.W, H=af.HT, K=af.K, imp=False, pl=pl, prow=xx[pl].numpy(),
             mrows=mrows.numpy(), mvals=xx[mrows].numpy(), frame=0)
    print('-> exp/snaps/snap_%s.npz' % name)
