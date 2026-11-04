"""Monster state tokens: an imp moved in front of the start, seen facing 8 ways (the network picks Doom's rotation
image: front, then turning clockwise as seen from the camera) and in its 4 walk frames, plus a tic loop where only
the network's own next-state output (nmtic) is copied back. imp_test.py W H K  -> exp/imp_test.png"""
import sys, numpy as np, torch
sys.path.insert(0, '.'); sys.path.insert(0, 'exp')
import attn_full as af
from engine import Engine
from compiler import B as BALL
from PIL import Image

spr = af.tex_data()[3]; S = af.lv.m['S']
i = next(j for j, o in enumerate(spr) if 'mon' in o)
x0, y0 = -300.0, 256.0
sec = af.lv.sector_at(x0, y0); spr[i]['x'], spr[i]['y'] = x0, y0
spr[i]['sec'] = next(j for j, S_ in enumerate(S) if S_ is sec)
c = af.compile_vis(tex=True, control=True); print(c.stats(), flush=True)
eng = Engine(af.build_attn(c, lazy='cuda')); lay = af.layout(c); npix = af.HT * af.W
OC = [0] + [next(iter(c.outputs[k])) for k in ('r', 'g', 'b', 'nmtic')]
P = np.array([-416., 256.]); x, _, _ = af.embed(c, P, af.lv.floor_under(*P) + 41, 0.0); x = x.cuda()
row = lay['walls'] + af.NL + i
ch = {k: c.inputs[k] for k in ('mca', 'msa', 'mtic')}
eng.plan(x, list(range(lay['pix'], lay['pix'] + npix)) + [row], OC)

def frame():
    o = eng(x, OC); o = o[:, 1:] * (BALL / o[:, :1])
    img = o[lay['pix']:lay['pix'] + npix, :3].cpu().numpy().reshape(af.HT, af.W, 3)
    return np.nan_to_num(img).clip(0, 1), float(o[row, 3])

imgs = []
for k in range(8):                                   # facing the camera, then turned by 45 degrees at a time
    a = np.radians(180.0 + 45.0 * k); x[row, ch['mca']], x[row, ch['msa']], x[row, ch['mtic']] = np.cos(a), np.sin(a), 0.0
    imgs.append(frame()[0])
x[row, ch['mca']], x[row, ch['msa']] = -1.0, 0.0
nxt = []
for t in range(24):                                  # the walk cycle: only nmtic, the network's output, is copied back
    img, n_ = frame(); nxt.append(n_)
    if t % 6 == 0: imgs.append(img)
    x[row, ch['mtic']] = n_
print('mtic sequence', [round(v, 3) for v in nxt])
crop = lambda im: im[:, af.W // 4:3 * af.W // 4]
top = np.concatenate([crop(im) for im in imgs[:8]], 1); bot = np.concatenate([crop(im) for im in imgs[8:]], 1)
bot = np.concatenate([bot, np.zeros((bot.shape[0], top.shape[1] - bot.shape[1], 3))], 1)
sheet = np.concatenate([top, bot], 0)
Image.fromarray((sheet * 255).astype('uint8')).resize((sheet.shape[1] * 2, int(sheet.shape[0] * 2 * 1.2)), 0).save('exp/imp_test.png')
print('-> exp/imp_test.png')
