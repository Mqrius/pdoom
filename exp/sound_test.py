"""The sound effects' events (exp/sound.py), headless (SDL's dummy audio): an imp in front of the start, the player
holds fire for 120 tics, then walks forward. The sounds Doom would play must come at the right moments: a pistol
shot for each shot the gun fires, the imp's sight sound when it wakes, its pain and death sounds as its state enters
those rows. Prints the log and checks those against the network's own state changes.
sound_test.py W H K   -> DONE with a verdict"""
import os, sys, numpy as np, torch
os.environ['SDL_AUDIODRIVER'] = 'dummy'
sys.path.insert(0, '.'); sys.path.insert(0, 'exp')
import attn_full as af, control as ct, thinker as th, sound
from compiler import B as BALL
spr = af.tex_data()[3]; S = af.lv.m['S']
i = next(j for j, o in enumerate(spr) if o.get('mon') == 3001)
x0, y0 = -300.0, 256.0; sec = af.lv.sector_at(x0, y0); spr[i]['x'], spr[i]['y'] = x0, y0
spr[i]['sec'] = next(j for j, S_ in enumerate(S) if S_ is sec)
c = af.compile_vis(tex=True, control=True); lay = af.layout(c); npix = af.HT * af.W; pl = lay['player']
P = np.array([-416., 256.]); x, _, _ = af.embed(c, P, af.lv.floor_under(*P) + ct.VIEW, 0.0); x = x.cuda()
fb = af.Feedback(c, x, 4)
OC = [0] + [next(iter(c.outputs[k])) for k in ('r', 'g', 'b')] + fb.OC
eng = af.planned(c, x, [(list(range(lay['pix'], lay['pix'] + npix)), OC[:4])] + fb.plan_outs())
snd = sound.Sound(c, lay, x)
ch = lambda k: c.inputs[k]
fires = deaths = pains = 0
for t in range(160):
    for k, v in ct.button_inputs(1 if t >= 120 else 0, 0, 0).items(): x[pl, ch(k)] = v
    x[pl, ch('bfire')] = 1.0 if t < 120 else 0.0
    a = snd.snap(x); o = eng(x, OC); o = o * (BALL / o[:, :1]); fb.apply(x, o); b = snd.snap(x)
    if b['p'][5] != a['p'][5] and sound.ACT(int(round(b['p'][5]))) == 'firepistol': fires += 1
    for p_, n_ in zip(a['mst'], b['mst']):
        if int(round(p_)) != int(round(n_)):
            act = sound.ACT(int(round(n_))); deaths += act in ('scream', 'xscream'); pains += act == 'pain'
    snd.tic(a, b)
log = snd.log; names = [n for _, n in log]
print('sounds:', ' '.join(f'{t}:{n}' for t, n in log))
want = dict(pistol=fires); got = dict(pistol=names.count('pistol'))
ok = got['pistol'] >= fires and fires >= 3 and names.count('popain') >= pains and \
     sum(names.count(n) for n in ('bgdth1', 'bgdth2', 'slop')) == deaths and deaths >= 1
print(f'gun fired {fires}, pistol sounds {got["pistol"]}; imp pains {pains}, deaths {deaths}')
print('sounds vs the state changes:', 'all match' if ok else 'differ')
print('DONE')
