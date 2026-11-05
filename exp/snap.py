"""Before/after check for big changes: render a few fixed views (textured, with movement) through the engine and save
them, or compare against the saved ones.
snap.py W H K save [name]   -> exp/snap_<name>.npz and .png (name defaults to 'before')
snap.py W H K cmp [name]    -> pixels that differ by more than 8/255 per view, and exp/snap_cmp.png (saved | now | diff)"""
import os, sys, time, numpy as np, torch
sys.path.insert(0, '.'); sys.path.insert(0, 'exp')
import attn_full as af
from engine import Engine
from compiler import B as BALL
from PIL import Image

mode = sys.argv[4]; name = sys.argv[5] if len(sys.argv) > 5 else 'before'
t0 = time.time(); c = af.compile_vis(tex=True, control=True)
eng = af.engine(c)
print('compiled and built', round(time.time() - t0, 1), 's', c.stats(), flush=True)
lay = af.layout(c); npix = af.HT * af.W
OC = [0] + [next(iter(c.outputs[k])) for k in ('r', 'g', 'b')]
pts = [(x, y) for (x, y, a, t, f) in af.mp['T'] if af.lv.leaf_at(x, y) is not None]
rng = np.random.default_rng(0)                                 # the start, turned, and tex_test's first random view
VIEWS = [((-416., 256.), 0.0), ((-416., 256.), 2.2), (pts[rng.choice(len(pts), 3, replace=False)[0]], rng.uniform(0, 2 * np.pi))]
imgs = []
for vi, (P, ang) in enumerate(VIEWS):
    P = np.array(P); eye = af.lv.floor_under(*P) + 41
    x, _, _ = af.embed(c, P, eye, ang); x = x.cuda()
    if vi == 0:
        eng.plan(x, list(range(lay['pix'], lay['pix'] + npix)), OC)
        if os.environ.get('GRAPH'): eng.capture(x)             # GRAPH=1: replay the planned frame as GPU graphs
    o = eng(x, OC)[lay['pix']:lay['pix'] + npix].cpu().numpy()
    imgs.append(np.nan_to_num(o[:, 1:4] * (BALL / o[:, :1])).reshape(af.HT, af.W, 3).clip(0, 1))
imgs = np.stack(imgs)
big = lambda a: Image.fromarray((a * 255).astype('uint8')).resize((af.W * 3, int(af.HT * 3 * 1.2)), 0)
if mode == 'save':
    np.savez(f'exp/snap_{name}.npz', imgs=imgs)
    row = Image.new('RGB', (af.W * 3 * len(imgs) + 6 * (len(imgs) - 1), int(af.HT * 3 * 1.2)), 'white')
    for i, a in enumerate(imgs): row.paste(big(a), (i * (af.W * 3 + 6), 0))
    row.save(f'exp/snap_{name}.png'); print('saved', f'exp/snap_{name}.npz')
else:
    old = np.load(f'exp/snap_{name}.npz')['imgs']
    bad = np.abs(imgs - old).max(-1) > 8 / 255
    for vi in range(len(imgs)):
        print(f'view {vi}: {bad[vi].sum()} of {npix} pixels differ')
        if 0 < bad[vi].sum() <= 20:                            # a few: where, and what (saved -> now, 0..255)
            for y_, x_ in zip(*np.nonzero(bad[vi])):
                print(f'   (x {x_}, y {y_}): {(old[vi, y_, x_] * 255).astype(int).tolist()} -> {(imgs[vi, y_, x_] * 255).astype(int).tolist()}')
    h = int(af.HT * 3 * 1.2); sheet = Image.new('RGB', (af.W * 9 + 12, len(imgs) * (h + 6)), 'white')
    for vi in range(len(imgs)):
        for j, a in enumerate((old[vi], imgs[vi], np.repeat(bad[vi][..., None], 3, -1) * 1.0)):
            sheet.paste(big(a), (j * (af.W * 3 + 6), vi * (h + 6)))
    sheet.save('exp/snap_cmp.png')
