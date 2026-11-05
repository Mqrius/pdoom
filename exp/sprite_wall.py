"""An imp standing against a wall, seen along the wall: does the wall cut into its picture? (Doom never clips a sprite
by a wall whose line has the sprite's centre on the viewer's side.) sprite_wall.py W H K [x y  cx cy deg ...]
STATE=name: the imp's state (default TROO_ATK2, arms out)   -> exp/sprite_wall.png (one picture per view)"""
import sys, numpy as np, torch
sys.path.insert(0, '.'); sys.path.insert(0, 'exp')
args = [float(a) for a in sys.argv[4:]] or [-300.0, 427.0, -480.0, 400.0, 8.0, -480.0, 430.0, 0.0]
import os
STATE = os.environ.get('STATE', 'TROO_ATK2')
import attn_full as af, control as ct, thinker as th
from compiler import B as BALL
from PIL import Image
spr = af.tex_data()[3]; S = af.lv.m['S']
i = next(j for j, o in enumerate(spr) if o.get('mon') == 3001)
spr[i]['x'], spr[i]['y'] = args[0], args[1]; sec = af.lv.sector_at(args[0], args[1])
spr[i]['sec'] = next(k for k, S_ in enumerate(S) if S_ is sec)
c = af.compile_vis(tex=True, control=True); eng = af.engine(c)
lay = af.layout(c); npix = af.HT * af.W
OC = [0] + [next(iter(c.outputs[k])) for k in ('r', 'g', 'b')]
imgs = []
for vi in range((len(args) - 2) // 3):
    cx, cy, deg = args[2 + 3 * vi:5 + 3 * vi]; P = np.array([cx, cy])
    x, _, _ = af.embed(c, P, af.lv.floor_under(*P) + ct.VIEW, np.radians(deg)); x = x.cuda()
    mr_ = int(torch.nonzero(x[:, c.inputs['ismon']] > 0.5)[0])     # the imp: mid-attack (its widest frames), facing us
    x[mr_, c.inputs['mst']], x[mr_, c.inputs['mtics']] = th.SID[STATE], -1.0
    d_ = np.array([cx - args[0], cy - args[1]]); d_ /= np.linalg.norm(d_)
    x[mr_, c.inputs['mca']], x[mr_, c.inputs['msa']] = float(d_[0]), float(d_[1])
    if vi == 0: eng.plan(x, list(range(lay['pix'], lay['pix'] + npix)), OC)
    o = eng(x, OC)[lay['pix']:lay['pix'] + npix]
    imgs.append(np.nan_to_num((o[:, 1:4] * (BALL / o[:, :1])).cpu().numpy()).reshape(af.HT, af.W, 3).clip(0, 1))
sheet = np.concatenate([np.pad(a, ((0, 0), (0, 2), (0, 0)), constant_values=1) for a in imgs], 1)
Image.fromarray((sheet * 255).astype('uint8')).resize((sheet.shape[1] * 3, int(sheet.shape[0] * 3 * 1.2)), 0).save(os.environ.get('OUT', 'exp/sprite_wall.png'))
print('-> exp/sprite_wall.png')
