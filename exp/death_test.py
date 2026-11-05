"""Dying (P_DeathThink, P_KillMobj, A_Lower, PST_REBORN). An awake imp scratches a player with little health, who
holds forward and faces away; every tic the host copies back only the network's outputs (af.Feedback, as play_live:
graphs, dirty rows). After death every tic is checked against Doom's rules:
  * no thrust (the player's buttons do nothing); the view height sinks 1 a tic to 6;
  * the player turns 5 degrees a tic towards the killer (kilx, kily), and within 5 degrees faces it exactly;
  * damagecount (the red palette) counts down only while facing the killer; no more damage is taken;
  * the gun drops 6 a tic to 96 below its top; the imp goes back to standing (A_Chase: no target);
then use restarts the level (the host's start frame comes back).
death_test.py W H K   -> per tic a line after death; DONE with a verdict; exp/death_test.png"""
import sys, numpy as np, torch
sys.path.insert(0, '.'); sys.path.insert(0, 'exp')
import attn_full as af, thinker as th, control as ct
from compiler import B as BALL
from PIL import Image

spr = af.tex_data()[3]; S = af.lv.m['S']; x0, y0 = -360.0, 256.0
i = next(j for j, o in enumerate(spr) if o.get('mon') == 3001)
b = next(j for j, o in enumerate(spr) if o.get('mon') == th.BALL)
sec = af.lv.sector_at(x0, y0)
for j in (i, b): spr[j]['x'], spr[j]['y'] = x0, y0; spr[j]['sec'] = next(k for k, S_ in enumerate(S) if S_ is sec)
c = af.compile_vis(tex=True, control=True)
lay = af.layout(c); npix = af.HT * af.W
P = np.array([-416., 256.]); x, _, _ = af.embed(c, P, af.lv.floor_under(*P) + 41, np.pi); x = x.cuda()   # facing away
ch = lambda k: c.inputs[k]
mrows = torch.nonzero(x[:, ch('ismon')] > 0.5).flatten(); row = int(mrows[sum('mon' in o for o in spr[:i])])   # (the imp's mover row: movers are in sprite order)
fb = af.Feedback(c, x, 4)
OC = [0] + [next(iter(c.outputs[k])) for k in ('r', 'g', 'b')] + fb.OC + [next(iter(c.outputs['dbg_pdmg']))]
eng = af.planned(c, x, [(list(range(lay['pix'], lay['pix'] + npix)), OC[:4])] + fb.plan_outs() + [([lay['pend']], [0, OC[-1]])])
pl, pe = lay['player'], lay['pend']; dcol = 4 + len(fb.OC)
x[row, ch('mst')], x[row, ch('mtics')] = th.SID['TROO_RUN1'], 0.0          # awake
x[pl, ch('hp')] = 8.0
eng.capture(x); DIRTY = fb.dirty.cuda()
G = lambda k: float(x[pl, ch(k)])
bad, dead_at, imgs, prev = 0, None, [], None
for t in range(400):
    use = dead_at is not None and t == dead_at + 60
    for k, v in ct.button_inputs(1, 0, 0).items(): x[pl, ch(k)] = v
    x[pl, ch('buse')] = 1.0 if use else 0.0
    before = {k: G(k) for k in ('px', 'py', 'ca', 'sa', 'kilx', 'kily', 'pvh', 'dcnt', 'wdy', 'hp', 'mvx', 'mvy')}
    o = eng(x, OC, dirty=DIRTY); o = o * (BALL / o[:, :1])
    d = float(o[pe, dcol])
    restarted = fb.apply(x, o)
    if t % 6 == 0 and len(imgs) < 24: imgs.append(np.nan_to_num(o[lay['pix']:lay['pix'] + npix, 1:4].cpu().numpy()).reshape(af.HT, af.W, 3).clip(0, 1))
    if dead_at is None:
        if G('hp') <= 0: dead_at = t; print(f'tic {t}: dead (the killer at {G("kilx"):.0f}, {G("kily"):.0f})', flush=True)
        continue
    if use:
        ok = restarted and G('hp') == 8.0 and G('pvh') == 41.0 and abs(G('px') * af.SC - P[0]) < 1e-3
        print(f'tic {t}: use -> ' + ('the level restarted (the start frame: health 8 as this test set it, standing at the start)' if ok else
              f'NOT restarted (restarted={restarted}, hp {G("hp")}, view {G("pvh")})'), flush=True)
        bad += not ok; break
    B = before; X, Y = B['px'] * af.SC, B['py'] * af.SC
    kdx, kdy = B['kilx'] - X, B['kily'] - Y
    crs = B['ca'] * kdy - B['sa'] * kdx; dot = B['ca'] * kdx + B['sa'] * kdy
    near = dot > 0 and abs(crs) < np.tan(np.radians(5)) * dot
    if near: ang = np.arctan2(kdy, kdx)
    else: ang = np.arctan2(B['sa'], B['ca']) + np.radians(5.0) * (1 if crs >= 0 else -1)
    want = dict(pvh=max(B['pvh'] - 1, 6.0), dcnt=max(B['dcnt'] - (1 if near else 0), 0.0), wdy=min(B['wdy'] + 6, 96.0), hp=0.0)
    tie5 = abs(abs(np.degrees(np.arctan2(crs, dot))) - 5.0) < 0.01   # exactly 5 degrees off: Doom's strict delta < ANG5
    if tie5: want['dcnt'] = G('dcnt') if G('dcnt') in (B['dcnt'], max(B['dcnt'] - 1, 0.0)) else want['dcnt']   # (either way)
    ok = all(abs(G(k) - v) < 1e-3 for k, v in want.items()) and d == 0.0
    aerr = abs(np.degrees(np.angle(np.exp(1j * (np.arctan2(G('sa'), G('ca')) - ang)))))
    if not near and dot < 0 and abs(crs) < 1e-3 * abs(dot):    # exactly behind: Doom's ANG180 tie, either way is fine
        aerr = min([aerr] + [abs(np.degrees(np.angle(np.exp(1j * (np.arctan2(G('sa'), G('ca')) - ang + np.radians(dd)))))) for dd in (10.0, -10.0)])
    ok = ok and aerr < 0.05 and abs(G('mvx') - B['mvx'] * 0.90625) < 1e-2 and abs(G('mvy') - B['mvy'] * 0.90625) < 1e-2
    st = th.STATES[int(round(float(x[row, ch('mst')])))][0]
    if t - dead_at > 40 and not st.startswith('TROO_STND'): ok = False
    bad += not ok
    if not ok or (t - dead_at) % 5 == 0:
        print(f'tic {t}: view {G("pvh"):4.0f} angle {np.degrees(np.arctan2(G("sa"), G("ca"))):7.2f} (Doom {np.degrees(ang):7.2f}) '
              f'red count {G("dcnt"):3.0f} (Doom {want["dcnt"]:3.0f}) gun {G("wdy"):3.0f} damage {d:.0f} imp {st}'
              + ('' if ok else '  <- differs'), flush=True)
if dead_at is None: print('the player never died: nothing tested'); bad += 1
print('death vs Doom:', 'all match' if not bad else f'{bad} tics differ')
sheet = np.concatenate([np.concatenate(imgs[r:r + 6], 1) for r in range(0, len(imgs) - len(imgs) % 6, 6)], 0)
Image.fromarray((sheet * 255).astype('uint8')).resize((sheet.shape[1] * 2, int(sheet.shape[0] * 2 * 1.2)), 0).save('exp/death_test.png')
print('DONE')
