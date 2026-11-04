"""Textured frames from the map-as-tokens network, through the fast engine.  tex_test.py W H K [views]"""
import sys, time, numpy as np, torch
sys.path.insert(0, '.'); sys.path.insert(0, 'exp')
import attn_full as af
from engine import Engine
from compiler import B as BALL
from PIL import Image

t0 = time.time(); c = af.compile_vis(tex=True)
print('compiled', round(time.time() - t0, 1), 's', c.stats(), 'attention layers', len(c.attns), flush=True)
t0 = time.time(); model = af.build_attn(c, lazy='cuda'); eng = Engine(model); del model; torch.cuda.empty_cache()
print('built', round(time.time() - t0, 1), 's', flush=True)
lay = af.layout(c); print('tokens', lay)
OC = [0] + [next(iter(c.outputs[k])) for k in ('d0', 'd1', 'd2', 'floor', 'ceil', 'r', 'g', 'b')]
pts = [(x, y) for (x, y, a, t, f) in af.mp['T'] if af.lv.leaf_at(x, y) is not None]
rng = np.random.default_rng(0)
views = [((-416., 256.), 0.0)] + [(pts[i], rng.uniform(0, 2 * np.pi)) for i in rng.choice(len(pts), int(sys.argv[4]) if len(sys.argv) > 4 else 3, replace=False)]
imgs = []
for vi, (P, ang) in enumerate(views):
    P = np.array(P, float); eye = af.lv.floor_under(*P) + 41
    x, u, v = af.embed(c, P, eye, ang); x = x.cuda()
    if vi == 0 and 'noplan' not in sys.argv: print('plan groups:', eng.plan(x, list(range(lay['pix'], lay['n'])), OC), flush=True)
    eng(x, OC); torch.cuda.synchronize(); t = time.time(); o = eng(x, OC); torch.cuda.synchronize(); dt = time.time() - t
    o = o[lay['pix']:].cpu().numpy(); sc = BALL / o[:, 0]
    pid = (np.rint(o[:, 1:4] * sc[:, None]) @ np.array([256, 16, 1])).astype(int) - 1
    tid, tpart, _ = af.ml.truth(P, eye, ang, u, v)
    img = (o[:, 6:9] * sc[:, None]).reshape(af.HT, af.W, 3)
    imgs.append(Image.fromarray((np.nan_to_num(img).clip(0, 1) * 255).astype('uint8')).resize((af.W * 3, int(af.HT * 3 * 1.2)), 0))
    print(f'view {vi}: wall differs {100 * (pid != tid.ravel()).mean():.2f}%, {1000 * dt:.0f} ms', flush=True)
w_, h_ = imgs[0].size
grid = Image.new('RGB', (w_ * 2 + 6, h_ * ((len(imgs) + 1) // 2) + 6), 'white')
for i, im in enumerate(imgs): grid.paste(im, ((i % 2) * (w_ + 6), (i // 2) * (h_ + 6)))
grid.save('exp/tex_grid.png')
