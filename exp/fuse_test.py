"""The fused MLP kernels against the torch path, on one planned frame: max difference of the outputs, pixels that
differ, and frame times (eager and as graphs). fuse_test.py W H K  -> exp/fuse_test.png (torch | fused | diff x10)"""
import sys, time, numpy as np, torch
sys.path.insert(0, '.'); sys.path.insert(0, 'exp')
import attn_full as af
from PIL import Image
from compiler import B as BALL

c = af.compile_vis(tex=True, control=True); eng = af.engine(c); lay = af.layout(c); npix = af.HT * af.W
SOUT = ['npx', 'npy', 'nca', 'nsa', 'npz']
OC = [0] + [next(iter(c.outputs[k])) for k in ('r', 'g', 'b')] + [next(iter(c.outputs[k])) for k in SOUT]
P = np.array([-416., 256.]); x, _, _ = af.embed(c, P, af.lv.floor_under(*P) + 41, 0.0); x = x.cuda()
rows = list(range(lay['pix'], lay['pix'] + npix)) + [lay['final']]
eng.plan(x, rows, OC); fm, fh = eng._fmlp, eng._fhead
print('fused MLP layers', len(fm or {}), 'fused heads', len(fh), 'of', sum(len(r[0]) > 0 for r in eng.roles.values()), flush=True)

def run(n=5):
    eng(x, OC); torch.cuda.synchronize(); t = time.perf_counter()
    for _ in range(n): o = eng(x, OC)
    torch.cuda.synchronize(); return o[:, 1:] * (BALL / o[:, :1]), 1000 * (time.perf_counter() - t) / n

def img(o): return np.nan_to_num(o[lay['pix']:lay['pix'] + npix, :3].cpu().numpy().reshape(af.HT, af.W, 3)).clip(0, 1)

of, tf = run(); eng._fmlp, eng._fhead = None, {}; ou, tu = run(); eng._fmlp, eng._fhead = fm, fh
d = (img(of) - img(ou)); px = (np.abs(d).max(-1) > 1 / 255).mean()
st = (of[lay['final'], 3:] - ou[lay['final'], 3:]).abs().max()
print(f'eager: torch {tu:.0f} ms, fused {tf:.0f} ms; pixels differing > 1/255: {100 * px:.2f}%, state max |diff| {float(st):.3g}')
for name, f_, h_ in (('torch', None, {}), ('fused', fm, fh)):
    eng._fmlp, eng._fhead = f_, h_; eng.capture(x); _, tg = run(10); print(f'graphs: {name} {tg:.0f} ms', flush=True)
eng._fmlp, eng._fhead = fm, fh
# persistent input: frames that undo their writes and copy only changed rows (none here) instead of all of x
ref = eng(x, OC).clone(); rr = torch.tensor(rows, device='cuda')
o1 = eng(x, OC, dirty=[]); o2 = eng(x, OC, dirty=[]).clone()
print(f'dirty-row frames vs full copy: max |diff| {float((o2[rr] - ref[rr]).abs().max()):.3g}')
torch.cuda.synchronize(); t = time.perf_counter()
for _ in range(10): eng(x, OC, dirty=[])
torch.cuda.synchronize(); print(f'graphs, dirty rows only: {100 * (time.perf_counter() - t):.0f} ms', flush=True)
sheet = np.concatenate([img(ou), img(of), np.abs(d).clip(0, 0.1) * 10], 1)
Image.fromarray((sheet * 255).astype('uint8')).resize((sheet.shape[1] * 3, int(sheet.shape[0] * 3 * 1.2)), 0).save('exp/fuse_test.png')
print('-> exp/fuse_test.png')

# a different view on the same plan (what play does): turned and moved, fused against torch
P2 = P + np.array([40., 24.]); x.copy_(af.embed(c, P2, af.lv.floor_under(*P2) + 41, 2.2)[0].cuda())
eng._graph = None; of, _ = run(1); eng._fmlp, eng._fhead = None, {}; ou, _ = run(1); eng._fmlp, eng._fhead = fm, fh
d = img(of) - img(ou)
print(f'turned view: pixels differing > 1/255: {100 * (np.abs(d).max(-1) > 1 / 255).mean():.2f}%, state max |diff| '
      f'{float((of[lay["final"], 3:] - ou[lay["final"], 3:]).abs().max()):.3g}')
sheet = np.concatenate([img(ou), img(of), np.abs(d).clip(0, 0.1) * 10], 1)
Image.fromarray((sheet * 255).astype('uint8')).resize((sheet.shape[1] * 3, int(sheet.shape[0] * 3 * 1.2)), 0).save('exp/fuse_test2.png')
