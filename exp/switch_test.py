"""Switch textures (P_ChangeSwitchTexture, P_StartButton): the player uses E1M1's first lift switch (E1M1: the floor switch, special 23, S1;
an SR one would show SW2 for 34 frames: BUTTONTIME 35, counted down the tic it is pressed, then SW1 again); the frames are compared: the switch's look changes, then comes back exactly. As play_live runs it.
switch_test.py W H K   -> per tic a line; DONE with a verdict; exp/switch_test.png (before, pressed, after)"""
import sys, numpy as np, torch
sys.path.insert(0, '.'); sys.path.insert(0, 'exp')
import attn_full as af, control as ct
from compiler import B as BALL
from PIL import Image
c = af.compile_vis(tex=True, control=True); lay = af.layout(c); npix = af.HT * af.W; pl = lay['player']
SW = af.tex_data()[7]['switch']
LINE = next(j for j in SW if af.ml.LD[j][3] != 11)   # (not the exit: the tally would start)
import texdata as td; REP = af.ml.LD[LINE][3] in td.SWITCH_REPEAT
A, Bv = af.ml.A[LINE], af.ml.B[LINE]; E_ = Bv - A; n_ = np.array([E_[1], -E_[0]]) / np.hypot(*E_)
P = (A + Bv) / 2 + 32.0 * n_; ang = float(np.arctan2(-n_[1], -n_[0]))
x, _, _ = af.embed(c, P, af.lv.floor_under(*P) + ct.VIEW, ang); x = x.cuda()
ch = lambda k: c.inputs[k]
fb = af.Feedback(c, x, 4)
OC = [0] + [next(iter(c.outputs[k])) for k in ('r', 'g', 'b')] + fb.OC
eng = af.planned(c, x, [(list(range(lay['pix'], lay['pix'] + npix)), OC[:4])] + fb.plan_outs())
eng.capture(x); DIRTY = fb.dirty.cuda()
wr = lay['walls'] + LINE
print(f'switch line {LINE}: fields {SW[LINE][0]}, texture id + {SW[LINE][1]:.0f}', flush=True)
frames, on, bad = [], [], 0
for t in range(45):
    for k, v in ct.button_inputs(0, 0, 0).items(): x[pl, ch(k)] = v
    x[pl, ch('buse')] = 1.0 if t == 0 else 0.0
    o = eng(x, OC, dirty=DIRTY); o = o * (BALL / o[:, :1])
    frames.append(np.nan_to_num(o[lay['pix']:lay['pix'] + npix, 1:4].cpu().numpy()).reshape(af.HT, af.W, 3).clip(0, 1))
    fb.apply(x, o); on.append(float(x[wr, ch('swon')]))
want = [1.0] * 34 + [0.0] * 11 if REP else [1.0] * 45   # SR: back after BUTTONTIME; S1: stays
ok_t = on == want
d_on = np.abs(frames[5] - frames[0]).max(-1) > 1e-3; d_back = np.abs(frames[40] - frames[0]).max(-1) > 1e-3
print(f'switch on after tics: {[t for t, v in enumerate(on) if v > 0.5][:1]}..{[t for t, v in enumerate(on) if v > 0.5][-1:]} '
      f'({int(sum(on))} frames; Doom {34 if REP else 45}) ' + ('right' if ok_t else '<- differs'))
print(f'pixels changed while pressed: {int(d_on.sum())}; still changed after: {int(d_back.sum())}')
bad = (not ok_t) + (d_on.sum() == 0) + (REP and d_back.sum() > 0)
print('switch vs Doom:', 'all match' if not bad else f'{bad} problems')
sheet = np.concatenate([frames[0], frames[5], frames[40]], 1)
Image.fromarray((sheet * 255).astype('uint8')).resize((sheet.shape[1] * 3, int(sheet.shape[0] * 3 * 1.2)), 0).save('exp/switch_test.png')
print('DONE')
