"""Doors, lifts and floors of every kind (attn_full.LINE_KINDS) on a level: MAP=E1Mn special_test.py W H K [tics]. Per
special the level has (doors, lifts, floors), its first line is triggered like a player would (a switch or manual
door: facing it 40 units away, use; a walk-over line: crossing it), and its sectors (manual: the line's back sector;
else the tagged ones) are followed for [tics] (250) against a copy of Doom's movers from the tic the network starts
them (its convention is the E1M1 tests'): a door to its lowest neighbouring ceiling - 4 at 2 (blazing 8), waiting
150 then closing unless it stays; a lift to the lowest floor at 4 (blazing 8), 105 tics, back; a floor to the
lowest neighbouring floor at 1, or the highest (+ 8 at 4: turbo; a target above: at once). Keys are given.
-> DONE with a verdict"""
import sys, numpy as np, torch
sys.path.insert(0, '.'); sys.path.insert(0, 'exp')
import attn_full as af, control as ct
from compiler import B as BALL
T = int(sys.argv[4]) if len(sys.argv) > 4 else 250
ONLY = {int(a) for a in sys.argv[5:]}                          # (optional: only these specials)
K = af.LINE_KINDS; W_ = af.world_data()['sec']
c = af.compile_vis(tex=True, control=True); lay = af.layout(c); pl = lay['player']; npix = af.HT * af.W
ch = lambda k: c.inputs[k]
S_, D_, LD = af.mp['S'], af.mp['D'], af.ml.LD
sp = [int(L[3]) for L in LD]
cases = []
for s_ in sorted({v for k in ('door_manual', 'door_switch', 'door_walk', 'lift_switch', 'lift_walk', 'floor_switch', 'floor_walk') for v in K[k]}):
    if s_ in sp and (not ONLY or s_ in ONLY): cases.append(s_)
print(f'{af.MAP}: specials {cases}')
P0 = np.array([0.0, 0.0])
x0, _, _ = af.embed(c, np.array([float(t[0]) for t in af.mp['T'] if int(t[3]) == 1][:1] + [float(t[1]) for t in af.mp['T'] if int(t[3]) == 1][:1]), 41.0, 0.0)
x0 = x0.cuda(); fb = af.Feedback(c, x0, 4)
OC = [0] + [next(iter(c.outputs[k])) for k in ('r', 'g', 'b')] + fb.OC
eng = af.planned(c, x0, [(list(range(lay['pix'], lay['pix'] + npix)), OC[:4])] + fb.plan_outs())
X0 = x0.clone(); sec0 = lay['sec']
bad = n_ok = 0
for s_ in cases:
    k = sp.index(s_); L = LD[k]
    A, B = af.ml.A[k].astype(float), af.ml.B[k].astype(float); M = (A + B) / 2; e = (B - A) / np.hypot(*(B - A)); nf = np.array([e[1], -e[0]])
    walk = s_ in K['walk']
    tgt = [D_[L[6]]['sec']] if s_ in K['door_manual'] else [i for i, ss in enumerate(S_) if ss['tag'] == L[4] and L[4] > 0]
    if not tgt: print(f'  {s_}: no target sector'); continue
    kind = 'door' if s_ in K['door_manual'] | K['door_switch'] | K['door_walk'] else 'lift' if s_ in K['lift_switch'] | K['lift_walk'] else 'floor'
    fast = s_ in K['fast']; stay = s_ in K['door_stay']; hi = s_ in K['floor_high']; turbo = s_ in K['floor_turbo']
    for side in ((1.0, -1.0) if walk else (1.0,)):            # (a walk-over line: from the back if the front is blocked)
        P = M + nf * side * (20.0 if walk else 40.0); ang = np.arctan2(-nf[1] * side, -nf[0] * side)
        if af.lv.leaf_at(*P) is None: continue
        sid = next(i for i, ss in enumerate(af.lv.m['S']) if ss is af.lv.sector_at(*P)); fl = af.lv.floor_under(*P)
        x0.copy_(X0); fb.x0 = None
        cam = dict(px=P[0] / af.SC, py=P[1] / af.SC, e=(fl + ct.VIEW) / af.SC, ca=np.cos(ang), sa=np.sin(ang), pz=fl, pfz=fl,
                   psid=float(sid), psf=float(S_[sid]['f']), psc=float(S_[sid]['c']), opx=P[0] / af.SC, opy=P[1] / af.SC, kb=1.0, ky=1.0, kr=1.0)
        for k_, v in cam.items():
            if k_ in c.inputs: x0[pl, ch(k_)] = v
        traj = {i: [] for i in tgt}; modes = {i: [] for i in tgt}
        for t in range(T):
            if walk: x0[pl, ch('mvx')], x0[pl, ch('mvy')] = (-nf[0] * side * 12.0, -nf[1] * side * 12.0) if t < 2 else (0.0, 0.0)
            else: x0[pl, ch('buse')] = 1.0 if t == 0 else 0.0
            o = eng(x0, OC); o = o * (BALL / o[:, :1]); fb.apply(x0, o)
            for i in tgt:
                traj[i].append((float(x0[sec0 + i, ch('sf')]), float(x0[sec0 + i, ch('sc')]))); modes[i].append(float(x0[sec0 + i, ch('smode')]))
        if any(m > 0.5 for i in tgt for m in modes[i]): break
    else:
        if not walk and af.lv.leaf_at(*(M + nf * 40.0)) is None: print(f'  {s_}: no room in front of line {k}'); continue
    for i in tgt:
        f0, c0 = float(S_[i]['f']), float(S_[i]['c'])
        st = next((t for t, m in enumerate(modes[i]) if m > 0.5), None)
        if st is None:
            bad += 1; q = np.array([float(x0[pl, ch('px')]), float(x0[pl, ch('py')])]) * af.SC
            print(f'  {s_} sector {i}: never started (line {k}, two-sided {L[6] != -1}; player {P.round(1)} -> {q.round(1)})'); continue
        # the reference from the start tic (the network's first moving tic is st + 1)
        ref = [(f0, c0)] * (st + 1); f, cc = f0, c0
        if kind == 'door':
            top = W_['sdtop'][i]; v = 8.0 if fast else 2.0; ph, w = 'up', 0
            for t in range(st + 1, T):
                if ph == 'up':
                    cc = min(cc + v, top)
                    if cc >= top: ph, w = ('done' if stay else 'wait'), 150
                elif ph == 'wait':
                    w -= 1
                    if w <= 0: ph = 'down'
                elif ph == 'down':
                    cc = max(cc - v, f)
                    if cc <= f: ph = 'done'
                ref.append((f, cc))
        elif kind == 'lift':
            low = W_['slow'][i]; v = 8.0 if fast else 4.0; ph, w = 'down', 0
            for t in range(st + 1, T):
                if ph == 'down':
                    f = max(f - v, low)
                    if f <= low: ph, w = 'wait', 105
                elif ph == 'wait':
                    w -= 1
                    if w <= 0: ph = 'up'
                elif ph == 'up':
                    f = min(f + v, f0)
                    if f >= f0: ph = 'done'
                ref.append((f, cc))
        else:
            dest = (W_['shigh'][i] + (8.0 if turbo else 0.0)) if hi else W_['slow'][i]; v = 4.0 if turbo else 1.0
            for t in range(st + 1, T):
                if f > dest: f = max(f - v, dest)
                else: f = dest
                ref.append((f, cc))
        diff = [t for t in range(T) if abs(traj[i][t][0] - ref[t][0]) > 0.01 or abs(traj[i][t][1] - ref[t][1]) > 0.01]
        if diff:
            bad += 1; t = diff[0]
            print(f'  {s_} ({kind}{" fast" if fast else ""}{" stay" if stay else ""}) sector {i}: {len(diff)} tics differ, first {t}: '
                  f'network {traj[i][t]}, Doom {ref[t]} (started {st})', flush=True)
        else: n_ok += 1; print(f'  {s_} ({kind}) sector {i}: all {T} tics match (started {st})', flush=True)
print(f'{af.MAP}: {n_ok} sectors match, {bad} differ')
print('specials vs Doom:', 'all match' if bad == 0 and n_ok > 0 else ('nothing tested' if n_ok == 0 else f'{bad} differ'))
print('DONE')
