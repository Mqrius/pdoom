"""See-through stacking: sprites moved into a row behind a grate (E1M1's line 832, x = -192), seen through it. With the old 2
see-through layers the farther sprites vanished; with posts every one should show where nothing opaque is in front.
stack_test.py W H K [x,y,deg ...]   -> exp/stack_test.png (the views side by side)"""
import sys, numpy as np, torch
sys.path.insert(0, '.'); sys.path.insert(0, 'exp')
import attn_full as af
from engine import Engine
from compiler import B as BALL
from PIL import Image

cams = [[float(a) for a in v.split(',')] for v in sys.argv[4:]] or [[352.0, 1690.0, 90.0]]
spr = af.tex_data()[3]
S = af.lv.m['S']
MOVED = [4, 8, 2]                                              # a tree, another tree, a lamp column
for i, (x, y) in zip(MOVED, [(-330.0, 248.0), (-290.0, 268.0), (-250.0, 240.0)]):   # in a row in front of the start
    sec = af.lv.sector_at(x, y); spr[i]['x'], spr[i]['y'] = x, y
    spr[i]['sec'] = next(j for j, S_ in enumerate(S) if S_ is sec)
c = af.compile_vis(tex=True, control=True)
eng = Engine(af.build_attn(c, lazy='cuda'))
lay = af.layout(c); npix = af.HT * af.W
OC = [0] + [next(iter(c.outputs[k])) for k in ('r', 'g', 'b')]
imgs = []
for cam in cams:
    P = np.array(cam[:2]); eye = af.lv.floor_under(*P) + 41
    x, _, _ = af.embed(c, P, eye, np.radians(cam[2])); x = x.cuda()
    o = eng(x, OC)[lay['pix']:lay['pix'] + npix].cpu().numpy()
    imgs.append(np.nan_to_num(o[:, 1:4] * (BALL / o[:, :1])).reshape(af.HT, af.W, 3).clip(0, 1))
img = np.concatenate(imgs, 1)
Image.fromarray((img * 255).astype('uint8')).resize((img.shape[1] * 3, int(af.HT * 3 * 1.2)), 0).save('exp/stack_test.png')
print('moved', [(spr[i]['x'], spr[i]['y'], spr[i]['t']) for i in MOVED], '-> exp/stack_test.png')
