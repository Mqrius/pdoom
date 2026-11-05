"""Do imps ever end a move where Doom would not let them stand? Every imp awake, chasing the player (who stands at the
start, or walks a loop with 'walk'), for T tics; the host copies back only the network's outputs (af.Feedback).
After each tic every imp that moved is checked in Python against the map, Doom's monster rules (P_CheckPosition,
P_TryMove) for its 40x40 box at the new position:
  wall  - the box touches a one-sided, blocking or monster-blocking line
  cross - the centre's step crosses a one-sided line (passing through a wall)
  open  - a touched two-sided line's opening is under 56, or its floor is more than 24 above the imp's
  thing - the box overlaps a solid thing's box      imp - it overlaps another imp's box
  floor - its floorz (mz, copied back) is not Doom's for where it stood (the highest touched opening bottom, or the
          centre's sector floor)
imp_phase.py W H K [tics] [walk]   -> a summary per kind, and the first few of each"""
import sys, collections, numpy as np, torch
sys.path.insert(0, '.'); sys.path.insert(0, 'exp')
WALK = 'walk' in sys.argv; sys.argv = [a for a in sys.argv if a != 'walk']
import attn_full as af, control as ct, thinker as th, move_ref as mr
from compiler import B as BALL

T = int(sys.argv[4]) if len(sys.argv) > 4 else 300
c = af.compile_vis(tex=True, control=True); lay = af.layout(c); pl = lay['player']
P = np.array([-416., 256.]); x, _, _ = af.embed(c, P, af.lv.floor_under(*P) + ct.VIEW, 0.0); x = x.cuda()
ch = lambda k: c.inputs[k]
mrows = torch.nonzero(x[:, ch('ismon')] > 0.5).flatten(); NI = af.nmovers('imp'); irows = mrows[:NI]
fb = af.Feedback(c, x, 0)
OC = [0] + fb.OC
eng = af.planned(c, x, fb.plan_outs()); eng.capture(x)
for r in irows.tolist(): x[r, ch('mst')], x[r, ch('mtics')] = th.SID['TROO_RUN1'], 0.0     # everyone awake
m = mr.Map(af.mp, af.ml); top, bot = mr.opening(m)
spr = af.tex_data()[3]; solid = np.array([(o['x'], o['y'], mr.SOLID.get(o['t'], 0)) for o in spr if 'mon' not in o
                                           and mr.SOLID.get(o['t'], 0) > 0], float).reshape(-1, 3)


def touching(x_, y_, r_):
    """mr.touching for a box of half-size r_."""
    save = mr.R; mr.R = r_
    try: return mr.touching(m, x_, y_)
    finally: mr.R = save


def crosses(x0, y0, x1, y1):
    """One-sided lines the segment (x0, y0) -> (x1, y1) crosses (strictly)."""
    E, A = m.E, m.A
    s0 = E[:, 0] * (y0 - A[:, 1]) - E[:, 1] * (x0 - A[:, 0]); s1 = E[:, 0] * (y1 - A[:, 1]) - E[:, 1] * (x1 - A[:, 0])
    d = np.array([x1 - x0, y1 - y0]); Bp = m.B
    t0 = d[0] * (A[:, 1] - y0) - d[1] * (A[:, 0] - x0); t1 = d[0] * (Bp[:, 1] - y0) - d[1] * (Bp[:, 0] - x0)
    return (s0 * s1 < 0) & (t0 * t1 < 0) & ~m.twosided


RAD = np.array([th.MOBJ[t_]['radius'] for t_ in af.mover_types()[:NI]])   # each monster's radius (its type)
bad = collections.defaultdict(list); moves = 0; off_spawn = 0
spawn_f = x[irows, ch('mz')].cpu().numpy().copy()
pos = lambda: torch.stack([x[irows, ch('ax')], x[irows, ch('ay')]], 1).cpu().numpy() * af.SC
walk = [(1, 0, 0)] * 40 + [(0, 0, 1)] * 20 + [(1, 0, 0)] * 30 + [(0, 0, -1)] * 20
bn = list(ct.button_inputs(0, 0, 0))
for t in range(T):
    if WALK:
        b = ct.button_inputs(*walk[t % len(walk)])
        for k in bn: x[pl, ch(k)] = b[k]
    before = pos(); zs = x[irows, ch('mz')].cpu().numpy().tolist()          # (its floorz: the step rule's z)
    o = eng(x, OC); o = o[:, 1:] * (BALL / o[:, :1]); fb.apply(x, o)
    after = pos(); mzs = x[irows, ch('mz')].cpu().numpy(); px, py = float(x[pl, ch('px')]) * af.SC, float(x[pl, ch('py')]) * af.SC
    for i in range(NI):
        (x0, y0), (x1, y1) = before[i], after[i]
        R_ = RAD[i]
        tl0 = touching(x0, y0, R_) & m.twosided                 # Doom's floorz where it stood this tic
        fz = max([float(af.lv.sector_at(x0, y0)['f'])] + bot[tl0].tolist())
        off_spawn += abs(fz - spawn_f[i]) > 0.5
        if abs(mzs[i] - fz) > 0.5: bad['floor'].append((t, i, (round(x0, 1), round(y0, 1)), float(mzs[i]), fz))
        if abs(x1 - x0) + abs(y1 - y0) < 1e-6: continue
        moves += 1; tl = touching(x1, y1, R_); z = zs[i]
        why = []
        wl = tl & (~m.twosided | ((m.flags & 3) > 0))
        if wl.any(): why.append(('wall', np.nonzero(wl)[0][:3].tolist()))
        cr = crosses(x0, y0, x1, y1)
        if cr.any(): why.append(('cross', np.nonzero(cr)[0][:3].tolist()))
        op = tl & m.twosided & ((top - bot < af.MHT) | (bot - z > 24.0))
        if op.any(): why.append(('open', np.nonzero(op)[0][:3].tolist()))
        if len(solid) and ((np.abs(solid[:, 0] - x1) < solid[:, 2] + R_) & (np.abs(solid[:, 1] - y1) < solid[:, 2] + R_)).any():
            why.append(('thing', None))
        oth = np.delete(after, i, 0); ro = np.delete(RAD, i)
        if ((np.abs(oth[:, 0] - x1) < R_ + ro) & (np.abs(oth[:, 1] - y1) < R_ + ro)).any(): why.append(('imp', None))
        for k, info in why: bad[k].append((t, i, (round(x0, 1), round(y0, 1)), (round(x1, 1), round(y1, 1)), info))
    if t % 50 == 0: print(f'tic {t}: {moves} moves so far; ' + ', '.join(f'{k} {len(v)}' for k, v in bad.items()), flush=True)
print(f'{T} tics, {NI} imps, {moves} moves checked; {off_spawn} floor checks off the spawn floor (the floor check needs some)')
for k in ('wall', 'cross', 'open', 'thing', 'imp', 'floor'):
    print(f'{k:6s}: {len(bad[k])}' + ''.join(f'\n   tic {t} imp {i} {a} -> {b_} lines {inf}' for t, i, a, b_, inf in bad[k][:5]))
print('DONE')
