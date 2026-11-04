"""World state as tokens: render a view, then the same view with sector tokens edited (a raw edit of the input tokens,
nothing else changes). edit_demo.py W H K   -> exp/edit_demo.png (as is | edited)"""
import sys, numpy as np, torch
sys.path.insert(0, '.'); sys.path.insert(0, 'exp')
import attn_full as af
from engine import Engine
from compiler import B as BALL
from PIL import Image

c = af.compile_vis(tex=True, control=True)
model = af.build_attn(c, lazy='cuda'); eng = Engine(model); del model; torch.cuda.empty_cache()
lay = af.layout(c); npix = af.HT * af.W
OC = [0] + [next(iter(c.outputs[k])) for k in ('r', 'g', 'b')]
P, ang = np.array([-416., 256.]), 0.0; eye = af.lv.floor_under(*P) + 41
x, _, _ = af.embed(c, P, eye, ang); x = x.cuda()
eng.plan(x, list(range(lay['pix'], lay['pix'] + npix)), OC)

S = af.lv.m['S']
sid = lambda px, py: next(i for i, s in enumerate(S) if s is af.lv.sector_at(px, py))
edits = [(sid(-160, 256), 'sf', 40.0),                 # the room ahead: floor up (flooded)
         (sid(-160, 256), 'slev', 4.0),                # ... and darker
         (sid(-416, 256), 'sc', -40.0),                # the start room's ceiling comes down
         (sid(-416, 256), 'sf', -40.0)]                # the start room's floor drops down
imgs = []
for ed in ([], edits):
    xe = x.clone()
    for i, ch, val in ed:
        if ch != 'slev': val = S[i][{'sf': 'f', 'sc': 'c'}[ch]] + val
        xe[lay['sec'] + i, c.inputs[ch]] = val
        print('sector', i, ch, '->', val)
    o = eng(xe, OC)[lay['pix']:lay['pix'] + npix].cpu().numpy()
    imgs.append(np.nan_to_num(o[:, 1:4] * (BALL / o[:, :1])).reshape(af.HT, af.W, 3).clip(0, 1))
big = lambda a: Image.fromarray((a * 255).astype('uint8')).resize((af.W * 3, int(af.HT * 3 * 1.2)), 0)
sheet = Image.new('RGB', (af.W * 6 + 6, int(af.HT * 3 * 1.2)), 'white')
for i, a in enumerate(imgs): sheet.paste(big(a), (i * (af.W * 3 + 6), 0))
sheet.save('exp/edit_demo.png')
