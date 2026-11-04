"""Which tokens and channels break the constant norm (engine.plan: "prefix: its norm differs")? Runs the probe frame
of the game circuit at the start view and lists the tokens whose sum of squares differs most from the ballast's, with
their largest channels (by the circuit's op names). norm_diag.py W H K"""
import sys, numpy as np, torch
sys.path.insert(0, '.'); sys.path.insert(0, 'exp')
import attn_full as af
c = af.compile_vis(tex=True, control=True); lay = af.layout(c)
P = np.array([-416., 256.]); x, _, _ = af.embed(c, P, af.lv.floor_under(*P) + 41, 0.0); x = x.cuda()
eng = af.engine(c)
eng.groups = None; eng.roles = None; eng._sc = None; eng._rec = {}
out = eng(x, list(range(c.H)))                     # every channel at every token
eng._rec = None
ss, ss0 = eng._ss, eng._ss0
dev = ((ss - ss.min()) / ss.max()).cpu().numpy(); dev0 = ((ss0 - ss0.min()) / ss0.max()).cpu().numpy()
print('start: worst', dev0.max(), 'tokens over 1e-12:', int((dev0 > 1e-12).sum()))
print('end:   worst', dev.max(), 'tokens over 1e-12:', int((dev > 1e-12).sum()))
names = {v: k for k, v in lay.items() if isinstance(v, int)}
for r in np.argsort(-dev)[:8]:
    grp = max((v, k) for k, v in lay.items() if isinstance(v, int) and v <= r and k not in ('n', 'N', 'P'))
    o = out[r].double().cpu().numpy(); o[0] = 0; o[c.n:c.n + c.NBAL - 1] = 0
    top = np.argsort(-np.abs(o))[:4]
    print(f'token {r} ({grp[1]} +{r - grp[0]}): dev {dev[r]:.2e}  ' +
          ', '.join(f'ch {ch} {o[ch]:.3g} [{c.op.get(ch, ("?",))[0][:40]}]' for ch in top))
import os; sys.stdout.flush(); os._exit(0)
