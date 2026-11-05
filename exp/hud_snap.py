"""The status bar with pickups' state: keys, the small ammo table, armour, and a palette flash. One frame at the start
with the given player state, saved whole and the bar enlarged.
hud_snap.py W H K [state=value ...]   e.g. kb=1 kr=1 sh=37 rk=2 ce=120 ap=55 dcnt=20   -> exp/hud_snap.png"""
import sys, numpy as np, torch
sys.path.insert(0, '.'); sys.path.insert(0, 'exp')
SET = dict(a.split('=') for a in sys.argv[4:]); sys.argv = sys.argv[:4]
import attn_full as af, control as ct
from compiler import B as BALL
from PIL import Image
c = af.compile_vis(tex=True, control=True); lay = af.layout(c); npix = af.HT * af.W; pl = lay['player']
P0 = np.array([-416.0, 256.0]); x, _, _ = af.embed(c, P0, af.lv.floor_under(*P0) + ct.VIEW, 0.0); x = x.cuda()
fb = af.Feedback(c, x, 4)
OC = [0] + [next(iter(c.outputs[k])) for k in ('r', 'g', 'b')] + fb.OC
eng = af.planned(c, x, [(list(range(lay['pix'], lay['pix'] + npix)), OC[:4])] + fb.plan_outs())
for k, v in SET.items(): x[pl, c.inputs[k]] = float(v)
for t in range(2):                                    # tic 0 turns dcnt / bcnt into the palette, tic 1 shows it
    o = eng(x, OC); o = o * (BALL / o[:, :1])
    if t == 0: fb.apply(x, o)
    for k, v in SET.items():
        if k not in ('dcnt', 'bcnt'): x[pl, c.inputs[k]] = float(v)
print({k: round(float(x[pl, c.inputs[k]]), 3) for k in ('hp', 'ap', 'am', 'sh', 'rk', 'ce', 'kb', 'ky', 'kr', 'pf', 'ptr')})
img = np.nan_to_num(o[lay['pix']:lay['pix'] + npix, 1:4].cpu().numpy()).reshape(af.HT, af.W, 3).clip(0, 1)
im = Image.fromarray((img * 255).astype('uint8'))
bar = im.crop((0, int(af.HT * 168 / 200), af.W, af.HT)).resize((af.W * 4, int(af.HT * 32 / 200) * 4), 0)
whole = im.resize((af.W * 2, int(af.HT * 2 * 1.2)), 0)
out = Image.new('RGB', (max(whole.width, bar.width), whole.height + bar.height)); out.paste(whole, (0, 0)); out.paste(bar, (0, whole.height))
out.save('exp/hud_snap.png'); print('-> exp/hud_snap.png')
