"""The other E1M1 monsters: a zombieman (one bullet), a shotgun guy (three pellets) and a demon (a bite), awake in the
start room with the player standing; every other monster lies dead. Each tic, from that tic's inputs (state, tics,
movecount, last tic's sight, positions, the random index), every one of the three is checked against Doom's rules:
the thinker's next row and tics (A_Chase: melee in range and sight; else with the movecount out, in sight and
P_Random() >= min(200, distance - 64, - 128 more without a melee attack): the missile row), and the damage the
player takes against A_PosAttack / A_SPosAttack (spread (P_Random() - P_Random()) << 20, a hit when within the
player's radius, (P_Random() % 5 + 1) * 3 each) and A_SargAttack (in melee range: (P_Random() % 10 + 1) * 4), with
the same draws the network makes. As play_live runs it.  monster_test.py W H K [tics]   -> per tic a line; DONE"""
import sys, numpy as np, torch
sys.path.insert(0, '.'); sys.path.insert(0, 'exp')
N = int(sys.argv[4]) if len(sys.argv) > 4 else 160; sys.argv = sys.argv[:4]
import attn_full as af, thinker as th, control as ct
from compiler import B as BALL
from PIL import Image

spr = af.tex_data()[3]; S = af.lv.m['S']
PLACE = {3004: (-250.0, 320.0), 9: (-250.0, 192.0), 3002: (-300.0, 256.0)}
idx = {}
for t_, (x0, y0) in PLACE.items():
    i = next(j for j, o in enumerate(spr) if o.get('mon') == t_); idx[t_] = i
    sec = af.lv.sector_at(x0, y0); spr[i]['x'], spr[i]['y'] = x0, y0
    spr[i]['sec'] = next(k for k, S_ in enumerate(S) if S_ is sec)
c = af.compile_vis(tex=True, control=True)
lay = af.layout(c); npix = af.HT * af.W; pl, pe = lay['player'], lay['pend']
P = np.array([-416., 256.]); x, _, _ = af.embed(c, P, af.lv.floor_under(*P) + 41, 0.0); x = x.cuda()
ch = lambda k: c.inputs[k]
mrows = torch.nonzero(x[:, ch('ismon')] > 0.5).flatten(); MT = af.mover_types(); NI = af.nmovers('imp')
mi = {t_: sum('mon' in o for o in spr[:i]) for t_, i in idx.items()}           # mover index (the draws' offset)
for m in range(NI):                                                            # the rest lie dead
    if m in mi.values(): x[mrows[m], ch('mst')], x[mrows[m], ch('mtics')] = float(th.SID[th.MOBJ[MT[m]]['see']]), 0.0
    else: x[mrows[m], ch('mst')], x[mrows[m], ch('mtics')], x[mrows[m], ch('mhp')] = float(th.SID['TROO_DIE5']), -1.0, 0.0
x[mrows[[m for m in range(NI) if m not in mi.values()]], ch('msb')] = 0.0      # (shown as imp corpses)
x[pl, ch('hp')] = 200.0; x[pl, ch('ap')] = 0.0
fb = af.Feedback(c, x, 4)
OC = [0] + [next(iter(c.outputs[k])) for k in ('r', 'g', 'b')] + fb.OC + [next(iter(c.outputs['dbg_pdmg']))]
eng = af.planned(c, x, [(list(range(lay['pix'], lay['pix'] + npix)), OC[:4])] + fb.plan_outs() + [([pe], [0, OC[-1]])])
eng.capture(x); DIRTY = fb.dirty.cuda()
R = th._state_rows(); RND = th.RNDTABLE; A = th.ACTIONS
G = lambda r, k: float(x[r, ch(k)])
bad, imgs, nev = 0, [], {'atk': 0, 'hit': 0}
for t in range(N):
    for k, v in ct.button_inputs(0, 0, 0).items(): x[pl, ch(k)] = v
    PX, PY, prnd = G(pl, 'px') * af.SC, G(pl, 'py') * af.SC, int(round(G(pl, 'prnd')))
    want_d, want = 0.0, {}
    for t_, m in mi.items():
        r = int(mrows[m]); info = th.MOBJ[t_]
        st, tics, mcnt, msee = int(round(G(r, 'mst'))), int(round(G(r, 'mtics'))), int(round(G(r, 'mcnt'))), G(r, 'msee') > 0.5
        ax, ay = G(r, 'ax') * af.SC, G(r, 'ay') * af.SC
        dx, dy = abs(PX - ax), abs(PY - ay); dist = dx + dy - min(dx, dy) / 2.0     # P_AproxDistance
        act = 0
        if tics == 1: st = int(R['nxt'][st]); tics = int(R['tic'][st]); act = int(R['act'][st])
        elif tics == 0: tics = int(R['tic'][st]); act = int(R['act'][st])
        elif tics >= 2: tics -= 1
        roll = lambda off: RND[(prnd + off + m) % 256]
        if act == A.index('chase'):
            mel = info['melee'] is not None and dist < af.MELEE and msee
            dd = min(200.0, max(0.0, dist - (64.0 if info['melee'] else 192.0)))
            mis = info['missile'] is not None and mcnt == 0 and msee and RND[(prnd + 20 + m) % 256] >= dd
            if mel: st, tics = th.SID[info['melee']], 0
            elif mis: st, tics = th.SID[info['missile']], 0
        if act in (A.index('posattack'), A.index('sposattack')):
            nev['atk'] += 1
            for j, (o1, o2, o3) in enumerate(((50, 70, 90), (160, 180, 200), (210, 230, 250))[:1 if act == A.index('posattack') else 3]):
                if msee and abs(roll(o1) - roll(o2)) * dist < 16 * 4096 / (2 * np.pi):
                    want_d += (roll(o3) % 5 + 1) * 3; nev['hit'] += 1
        if act == A.index('sargattack'):
            nev['atk'] += 1
            if dist < af.MELEE: want_d += (roll(30) % 10 + 1) * 4; nev['hit'] += 1
        want[t_] = (st, tics)
    o = eng(x, OC, dirty=DIRTY); o = o * (BALL / o[:, :1])
    d = float(o[pe, -1]); fb.apply(x, o)
    if t % 8 == 0 and len(imgs) < 18: imgs.append(np.nan_to_num(o[lay['pix']:lay['pix'] + npix, 1:4].cpu().numpy()).reshape(af.HT, af.W, 3).clip(0, 1))
    got = {t_: (int(round(G(int(mrows[m]), 'mst'))), int(round(G(int(mrows[m]), 'mtics')))) for t_, m in mi.items()}
    ok = got == want and abs(d - want_d) < 1e-3
    bad += not ok
    if not ok or want_d or t % 20 == 0:
        print(f'tic {t:3d}: ' + ', '.join(f'{th.STATES[got[t_][0]][0]:10s} {got[t_][1]:2d}' for t_ in mi) +
              f'  damage {d:4.0f}   (Doom: ' + ', '.join(f'{th.STATES[want[t_][0]][0]} {want[t_][1]}' for t_ in mi) +
              f', {want_d:.0f})' + ('' if ok else '  <- differs'), flush=True)
print(f'{nev["atk"]} attacks, {nev["hit"]} hits')
print('monsters vs Doom:', 'all match' if not bad and nev['atk'] else f'{bad} tics differ' + ('' if nev['atk'] else ' (no attacks: nothing tested)'))
sheet = np.concatenate([np.concatenate(imgs[r:r + 6], 1) for r in range(0, len(imgs) - len(imgs) % 6, 6)], 0)
Image.fromarray((sheet * 255).astype('uint8')).resize((sheet.shape[1] * 2, int(sheet.shape[0] * 2 * 1.2)), 0).save('exp/monster_test.png')
print('DONE')
