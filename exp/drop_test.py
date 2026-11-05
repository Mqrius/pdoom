"""Drops (P_KillMobj, MF_DROPPED): a zombieman stands 150 units in front of the player (the rest dead) and is shot
with the pistol until it dies; its clip must appear only then, at its body, and walking onto it gives 5 bullets (half
a clip: dropped). Then the same with a shotgun guy: its shotgun gives the weapon (and 4 shells), and becomes the
pending weapon. As play_live runs it.   drop_test.py W H K   -> DONE with a verdict; exp/drop_test.png"""
import sys, numpy as np, torch
sys.path.insert(0, '.'); sys.path.insert(0, 'exp')
import attn_full as af, thinker as th, control as ct
from compiler import B as BALL
from PIL import Image

spr = af.tex_data()[3]; S = af.lv.m['S']
PLACE = {3004: (-266.0, 256.0), 9: (-266.0, 256.0)}
c = af.compile_vis(tex=True, control=True)
lay = af.layout(c); npix = af.HT * af.W; pl = lay['player']; w0 = lay['walls']
ch = lambda k: c.inputs[k]
bad, imgs = 0, []
for t_ in (3004, 9):
    P = np.array([-416., 256.]); x, _, _ = af.embed(c, P, af.lv.floor_under(*P) + 41, 0.0); x = x.cuda()
    mrows = torch.nonzero(x[:, ch('ismon')] > 0.5).flatten(); NI = af.nmovers('imp')
    i = next(j for j, o in enumerate(spr) if o.get('mon') == t_); MI = sum('mon' in o for o in spr[:i])
    dj = next(j for j, o in enumerate(spr) if o.get('dropper') == MI); drow = w0 + af.NL + dj
    for m in range(NI):
        if m != MI: x[mrows[m], ch('mst')], x[mrows[m], ch('mtics')], x[mrows[m], ch('mhp')] = float(th.SID['TROO_DIE5']), -1.0, 0.0
    r = int(mrows[MI]); X0, Y0 = PLACE[t_]
    for k, v in (('ax', X0), ('bx', X0), ('ay', Y0), ('by', Y0), ('cwx', -X0), ('cwy', -Y0)): x[r, ch(k)] = v / af.SC
    x[r, ch('mst')], x[r, ch('mtics')] = float(th.SID[th.MOBJ[t_]['spawn']]), -1.0          # standing, never waking
    fb = af.Feedback(c, x, 4)
    OC = [0] + [next(iter(c.outputs[k])) for k in ('r', 'g', 'b')] + fb.OC
    eng = af.planned(c, x, [(list(range(lay['pix'], lay['pix'] + npix)), OC[:4])] + fb.plan_outs())
    eng.capture(x); DIRTY = fb.dirty.cuda()
    G = lambda rr, k: float(x[rr, ch(k)])
    died, seen_early, img_dead = None, False, None
    for t in range(200):
        for k, v in ct.button_inputs(0, 0, 0).items(): x[pl, ch(k)] = v
        x[pl, ch('bfire')] = 1.0 if died is None else 0.0
        o = eng(x, OC, dirty=DIRTY); o = o * (BALL / o[:, :1]); fb.apply(x, o)
        if died is None and G(r, 'mhp') <= 0: died = t
        if died is None and G(drow, 'dhp') <= 0: seen_early = True
        if died is not None and t == died + 40:
            img_dead = np.nan_to_num(o[lay['pix']:lay['pix'] + npix, 1:4].cpu().numpy()).reshape(af.HT, af.W, 3).clip(0, 1); break
    at = (G(drow, 'ax') * af.SC, G(drow, 'ay') * af.SC); body = (G(r, 'ax') * af.SC, G(r, 'ay') * af.SC)
    am0, sh0, wsg0 = G(pl, 'am'), G(pl, 'sh'), G(pl, 'wsg')
    for t in range(40):                                                        # walk onto it
        for k, v in ct.button_inputs(1, 0, 0).items(): x[pl, ch(k)] = v
        x[pl, ch('bfire')] = 0.0
        o = eng(x, OC, dirty=DIRTY); o = o * (BALL / o[:, :1]); fb.apply(x, o)
        if G(drow, 'gone') > 0.5: break
    taken = G(drow, 'gone') > 0.5
    if t_ == 3004:
        ok = died is not None and not seen_early and taken and G(pl, 'am') - am0 == 5.0 and at == body
        print(f'zombieman: died at tic {died}; clip at {at} (body {body}), shown before: {seen_early}; taken {taken}, '
              f'bullets +{G(pl, "am") - am0:.0f} (Doom: +5) ' + ('right' if ok else '<- wrong'), flush=True)
    else:
        ok = died is not None and not seen_early and taken and G(pl, 'sh') - sh0 == 4.0 and wsg0 == 0 and G(pl, 'wsg') == 1 and G(pl, 'wpend') == 2.0
        print(f'shotgun guy: died at tic {died}; shotgun at {at} (body {body}); taken {taken}, shells +{G(pl, "sh") - sh0:.0f} '
              f'(Doom: +4), owned {G(pl, "wsg"):.0f}, pending {G(pl, "wpend"):.0f} (Doom: 2) ' + ('right' if ok else '<- wrong'), flush=True)
    bad += not ok
    if img_dead is not None: imgs.append(img_dead)
    del eng; torch.cuda.empty_cache()
print('drops vs Doom:', 'all match' if not bad else f'{bad} wrong')
if imgs:
    sheet = np.concatenate(imgs, 1)
    Image.fromarray((sheet * 255).astype('uint8')).resize((sheet.shape[1] * 3, int(sheet.shape[0] * 3 * 1.2)), 0).save('exp/drop_test.png')
print('DONE')
