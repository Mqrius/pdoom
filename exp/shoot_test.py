"""Shooting an imp (gameplay primitives step 2): an imp stands in front of the start, the player holds fire. Each tic
the host copies back only the network's own outputs (the weapon's state, ammo and random index from the shot token;
each imp's state, tics and health from its decision token, and its position and facing). The weapon rows, the hit
(the crosshair pixel), the damage and pain/death rolls are checked against a Python reference of the same rules
(the reference takes the network's hit flag: what the crosshair shows is the renderer's business).
shoot_test.py W H K [tics]   -> exp/shoot_test.png (every 4th tic)"""
import sys, numpy as np, torch
sys.path.insert(0, '.'); sys.path.insert(0, 'exp')
import attn_full as af, thinker as th
from compiler import B as BALL
from PIL import Image

n = int(sys.argv[4]) if len(sys.argv) > 4 else 120
spr = af.tex_data()[3]; S = af.lv.m['S']
i = next(j for j, o in enumerate(spr) if 'mon' in o)
x0, y0 = -300.0, 256.0
sec = af.lv.sector_at(x0, y0); spr[i]['x'], spr[i]['y'] = x0, y0
spr[i]['sec'] = next(j for j, S_ in enumerate(S) if S_ is sec)
c = af.compile_vis(tex=True, control=True); print(c.stats(), flush=True)
lay = af.layout(c); npix = af.HT * af.W; NM = sum('mon' in o for o in spr)
OUT = ['r', 'g', 'b', 'nwst', 'nwtics', 'nam', 'nprnd', 'nfst', 'nftics', 'nwtid', 'nxlight', 'nflook', 'nfcnt', 'nfrage',
       'nftid', 'nfu0', 'nfv0', 'dbg_fire', 'dbg_shid', 'nmst', 'nmtics', 'nmhp', 'dbg_dsum',
       'nmx', 'nmy', 'nmca', 'nmsa']
col = {k: j for j, k in enumerate(OUT)}
OC = [0] + [next(iter(c.outputs[k])) for k in OUT]
P = np.array([-416., 256.]); x, _, _ = af.embed(c, P, af.lv.floor_under(*P) + 41, 0.0); x = x.cuda()
ch = lambda k: c.inputs[k]
pl, sh = lay['player'], lay['shot']
mrows = torch.nonzero(x[:, ch('ismon')] > 0.5).flatten(); drows = torch.arange(lay['mdec'], lay['mdec'] + NM, device='cuda')
row, dec = int(mrows[0]), int(drows[0])
x[row, ch('mst')], x[row, ch('mtics')] = th.SID['TROO_RUN1'], 0.0          # this imp is awake
x[pl, ch('bfire')] = 1.0                                                  # fire held throughout
eng = af.planned(c, x, list(range(lay['pix'], lay['pix'] + npix)) + [sh] + mrows.tolist() + drows.tolist(), OC)

R = th._state_rows(); RND = th.RNDTABLE; info = th.MOBJ[3001]
def ref_step(st, tics, jump=None):
    act = 0
    if tics == 1: st = int(R['nxt'][st]); tics = int(R['tic'][st]); act = int(R['act'][st])
    elif tics == 0: tics = int(R['tic'][st]); act = int(R['act'][st])
    elif tics >= 2: tics -= 1
    return st, tics, th.ACTIONS[act]

g = dict(wst=th.SID['PISTOL'], wtics=1, am=50, prnd=0)                    # the reference's copy of the state
imgs, bad, log = [], 0, []
for t in range(n):
    o = eng(x, OC); o = o[:, 1:] * (BALL / o[:, :1])
    if t % 4 == 0: imgs.append(np.nan_to_num(o[lay['pix']:lay['pix'] + npix, :3].cpu().numpy()).reshape(af.HT, af.W, 3).clip(0, 1))
    O = lambda r_, k: float(o[r_, col[k]])
    # ---- reference: the weapon
    st, tics, act = ref_step(g['wst'], g['wtics'])
    if act in ('weaponready', 'refire') and g['am'] >= 1: st, tics = th.SID['PISTOL1'], 0
    fire = act == 'firepistol'
    want_w = (st, tics, g['am'] - fire, (g['prnd'] + 1) % 256)
    got_w = tuple(int(round(O(sh, k))) for k in ('nwst', 'nwtics', 'nam', 'nprnd'))
    hitnet = O(sh, 'dbg_shid') > 0.5 and int(round(O(sh, 'dbg_shid'))) == af.NL + i + 1
    # ---- reference: the imp's damage (its walk is imp_walk's business: its state comes from the network's own row)
    hp = float(x[row, ch('mhp')]); dmg = 5 * (RND[g['prnd']] % 3 + 1) if fire and hitnet and hp > 0 else 0
    want_hp = hp - dmg
    jump = None
    if dmg and want_hp <= 0: jump = th.SID[info['death']]
    elif dmg and RND[(g['prnd'] + 1) % 256] < info['painchance']: jump = th.SID[info['pain']]
    got_m = (int(round(O(dec, 'nmst'))), int(round(O(dec, 'nmtics'))), round(O(dec, 'nmhp'), 3))
    ok = got_w == want_w and abs(got_m[2] - want_hp) < 1e-3 and (jump is None or got_m[:2] == (jump, 0))
    bad += not ok
    log.append(f"tic {t:3d}: gun {th.STATES[got_w[0]][0]:8s} {got_w[1]} ammo {got_w[2]:2d} fire {O(sh, 'dbg_fire'):.0f} "
               f"flash {th.STATES[int(round(O(sh, 'nfst')))][0][:6]} {O(sh, 'nftics'):2.0f} tid {O(sh, 'nwtid'):5.1f} "
               f"face {O(sh, 'nflook'):.0f} {O(sh, 'nfcnt'):2.0f} {O(sh, 'nfrage'):2.0f} ({O(sh, 'nftid'):.0f} {O(sh, 'nfu0'):.0f},{O(sh, 'nfv0'):.0f}) "
               f"aim {O(sh, 'dbg_shid'):6.2f} dmg {O(dec, 'dbg_dsum'):7.3f} | imp {th.STATES[got_m[0]][0]:10s} {got_m[1]:2d} hp {got_m[2]:6.2f}"
               + ('' if ok else f'   <-- ref gun {want_w} hp {want_hp} jump {jump}'))
    print(log[-1], flush=True)
    # ---- copy back (the network's outputs only)
    g = dict(wst=got_w[0], wtics=got_w[1], am=got_w[2], prnd=got_w[3])
    for k, v in (('wst', 'nwst'), ('wtics', 'nwtics'), ('am', 'nam'), ('prnd', 'nprnd'), ('fst', 'nfst'), ('ftics', 'nftics'),
                 ('wtid', 'nwtid'), ('xlight', 'nxlight'), ('flook', 'nflook'), ('fcnt', 'nfcnt'), ('frage', 'nfrage'),
                 ('ftid', 'nftid'), ('fu0', 'nfu0'), ('fv0', 'nfv0')): x[pl, ch(k)] = round(O(sh, v))
    d = o[drows]
    for k, v in (('mst', 'nmst'), ('mtics', 'nmtics'), ('mhp', 'nmhp')): x[mrows, ch(k)] = torch.round(d[:, col[v]]).to(x.dtype)
    nx_, ny_ = d[:, col['nmx']], d[:, col['nmy']]
    for k, v in (('ax', nx_), ('bx', nx_), ('ay', ny_), ('by', ny_), ('cwx', -nx_), ('cwy', -ny_), ('mca', d[:, col['nmca']]),
                 ('msa', d[:, col['nmsa']])): x[mrows, ch(k)] = v.to(x.dtype)
print('shooting vs reference:', f'all {n} tics match' if not bad else f'{bad} tics differ')
sheet = np.concatenate([np.concatenate(imgs[r:r + 10], 1) for r in range(0, len(imgs) - len(imgs) % 10, 10)], 0)
Image.fromarray((sheet * 255).astype('uint8')).resize((sheet.shape[1] * 2, int(sheet.shape[0] * 2 * 1.2)), 0).save('exp/shoot_test.png')
print('-> exp/shoot_test.png')
import os; sys.stdout.flush(); os._exit(0)                     # (the GPU teardown can hang on exit)
