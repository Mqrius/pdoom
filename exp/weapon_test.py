"""Weapons (p_pspr.c): switching, the shotgun's pellets, the chainsaw. An imp stands awake 76 units in front of the
player (the rest dead); a script presses keys and fire. Every tic the weapon thinker's row, tics, height (wdy), ready
and pending weapon, ammo and refire count are checked against a Python copy of Doom's A_WeaponReady / A_Lower /
A_Raise / A_ReFire / P_CheckAmmo; every shot's damage to the imp against Doom's draws, the pellet's column read from
the frame itself (the shootable sprite each crosshair-row pixel shows: the renderer is the other tests' business).
Script: pistol; 3 (no shotgun: nothing); given the shotgun and 20 shells, 3: lower, swap, raise; fire 30 tics;
given the chainsaw, 1: switch; fire 30 tics. As play_live runs it.   weapon_test.py W H K   -> DONE with a verdict"""
import sys, numpy as np, torch
sys.path.insert(0, '.'); sys.path.insert(0, 'exp')
import attn_full as af, thinker as th, control as ct
from compiler import B as BALL

spr = af.tex_data()[3]; S = af.lv.m['S']; x0, y0 = -340.0, 256.0
i = next(j for j, o in enumerate(spr) if o.get('mon') == 3001)
sec = af.lv.sector_at(x0, y0); spr[i]['x'], spr[i]['y'] = x0, y0; spr[i]['sec'] = next(k for k, S_ in enumerate(S) if S_ is sec)
c = af.compile_vis(tex=True, control=True)
lay = af.layout(c); npix = af.HT * af.W; pl = lay['player']
P = np.array([-416., 256.]); x, _, _ = af.embed(c, P, af.lv.floor_under(*P) + 41, 0.0); x = x.cuda()
ch = lambda k: c.inputs[k]
mrows = torch.nonzero(x[:, ch('ismon')] > 0.5).flatten(); NI = af.nmovers('imp'); MI = sum('mon' in o for o in spr[:i])
for m in range(NI):
    if m != MI: x[mrows[m], ch('mst')], x[mrows[m], ch('mtics')], x[mrows[m], ch('mhp')] = float(th.SID['TROO_DIE5']), -1.0, 0.0
x[mrows[MI], ch('mst')], x[mrows[MI], ch('mtics')] = float(th.SID['TROO_STND']), -1.0   # standing still (never wakes)
x[mrows[MI], ch('mhp')] = 1000.0                                                        # (it takes many hits)
x[pl, ch('hp')] = 200.0
fb = af.Feedback(c, x, 4)
CROW = int(84 * af.HT / 200); crow = [lay['pix'] + CROW * af.W + k for k in range(af.W)]
OC = [0] + [next(iter(c.outputs[k])) for k in ('r', 'g', 'b')] + fb.OC + [next(iter(c.outputs['shid%d' % r])) for r in range(8)] + [next(iter(c.outputs['shd%d' % r])) for r in range(8)]
eng = af.planned(c, x, [(list(range(lay['pix'], lay['pix'] + npix)), OC[:4])] + fb.plan_outs() + [([lay['shot']], OC[-16:])])
eng.capture(x); DIRTY = fb.dirty.cuda()
G = lambda k: float(x[pl, ch(k)]); R = th._state_rows(); RND = th.RNDTABLE; A = th.ACTIONS; WP = th.WEAPONS
IMPID = af.NL + i + 1
ref = dict(wst=th.SID['PISTOL'], wtics=1, wdy=0, wpn=1, wpend=th.NOWPN, refire=0, am=50, sh=0)
plan = {5: 'k3', 10: 'give_sg', 12: 'k3'} | {t: 'fire' for t in range(60, 90)} | {95: 'give_cs', 97: 'k1'} | {t: 'fire' for t in range(140, 170)}
bad, shots = 0, 0
for t in range(190):
    act_ = plan.get(t)
    for k, v in ct.button_inputs(0, 0, 0).items(): x[pl, ch(k)] = v
    for k in ('bw1', 'bw2', 'bw3', 'bfire'): x[pl, ch(k)] = 0.0
    if act_ == 'give_sg': x[pl, ch('wsg')] = 1.0; x[pl, ch('sh')] = 20.0; ref['sh'] = 20
    if act_ == 'give_cs': x[pl, ch('wcs')] = 1.0
    if act_ == 'k3': x[pl, ch('bw3')] = 1.0
    if act_ == 'k1': x[pl, ch('bw1')] = 1.0
    fire = act_ == 'fire'; x[pl, ch('bfire')] = float(fire)
    prnd = int(round(G('prnd'))); hp0 = float(x[mrows[MI], ch('mhp')])
    o = eng(x, OC, dirty=DIRTY); o = o * (BALL / o[:, :1])
    shid = o[lay['shot'], -16:-8].cpu().numpy(); shd = o[lay['shot'], -8:].cpu().numpy()   # per ray (7: the accurate centre)
    fb.apply(x, o)
    # ---- Doom's psprites (the reference)
    r = ref; owns = [1, 1, G('wsg') > 0.5, G('wcs') > 0.5]
    kw = 3 if act_ == 'k1' and owns[3] else 0 if act_ == 'k1' else 2 if act_ == 'k3' else None
    if kw is not None and owns[kw] and kw != r['wpn']: r['wpend'] = kw
    st, tics = r['wst'], r['wtics']; a = 0
    if tics == 1: st = int(R['nxt'][st]); tics = int(R['tic'][st]); a = int(R['act'][st])
    elif tics == 0: tics = int(R['tic'][st]); a = int(R['act'][st])
    elif tics >= 2: tics -= 1
    a = A[a]; have = [1, r['am'] > 0, r['sh'] > 0, 1][r['wpn']]
    dmg = 0.0
    if a == 'weaponready':
        if r['wpend'] != th.NOWPN: st, tics = th.SID[WP[r['wpn']]['down']], 0
        elif fire and have: st, tics = th.SID[WP[r['wpn']]['atk']], 0
    elif a == 'refire':
        if fire and have and r['wpend'] == th.NOWPN: r['refire'] += 1; st, tics = th.SID[WP[r['wpn']]['atk']], 0
        else: r['refire'] = 0
    elif a == 'lower':
        r['wdy'] = min(r['wdy'] + 6, 96)
        if r['wdy'] >= 96: r['wpn'], r['wpend'] = r['wpend'], th.NOWPN; st, tics = th.SID[WP[r['wpn']]['up']], 0
    elif a == 'raise':
        r['wdy'] = max(r['wdy'] - 6, 0)
        if r['wdy'] <= 0: st, tics = th.SID[WP[r['wpn']]['ready']], 0
    elif a in ('firepistol', 'fireshotgun', 'punch', 'saw'):
        shots += 1
        if a == 'firepistol': r['am'] -= 1
        if a == 'fireshotgun': r['sh'] -= 1
        for j in range(7 if a == 'fireshotgun' else 1):
            s_ = RND[(prnd + 3 * j + 1) % 256] - RND[(prnd + 3 * j + 2) % 256]
            if a == 'firepistol' and r['refire'] == 0: s_ = 0
            col = 7 if (j == 0 and a == 'firepistol' and r['refire'] == 0) else j   # (the shot's ray)
            if int(round(shid[col])) != IMPID: continue
            if a in ('punch', 'saw') and shd[col] * af.SC >= 84.0: continue
            rd = RND[(prnd + 3 * j + 3) % 256]
            dmg += 5 * (rd % 3 + 1) if a in ('firepistol', 'fireshotgun') else 2 * (rd % 10 + 1)
    r['wst'], r['wtics'] = st, tics
    got = dict(wst=int(round(G('wst'))), wtics=int(round(G('wtics'))), wdy=int(round(G('wdy'))), wpn=int(round(G('wpn'))),
               wpend=int(round(G('wpend'))), refire=int(round(G('refire'))), am=int(round(G('am'))), sh=int(round(G('sh'))))
    hp1 = float(x[mrows[MI], ch('mhp')])
    ok = got == {k: r[k] for k in got} and abs((hp0 - hp1) - dmg) < 1e-3
    bad += not ok
    if not ok or t % 10 == 0 or dmg:
        print(f'tic {t:3d}: {th.STATES[got["wst"]][0]:10s} {got["wtics"]} up {96 - got["wdy"]:2d} wpn {got["wpn"]} pend {got["wpend"]} '
              f'refire {got["refire"]} am {got["am"]} sh {got["sh"]}  imp -{hp0 - hp1:.0f}   (Doom: {th.STATES[r["wst"]][0]} {r["wtics"]} '
              f'up {96 - r["wdy"]} wpn {r["wpn"]} pend {r["wpend"]} -{dmg:.0f})' + ('' if ok else '  <- differs'), flush=True)
print(f'{shots} shots')
print('weapons vs Doom:', 'all match' if not bad and shots else f'{bad} tics differ' + ('' if shots else ' (no shots)'))
print('DONE')
