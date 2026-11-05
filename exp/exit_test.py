"""The exit switch and the tally (G_ExitLevel, WI_updateStats). The player stands at E1M1's exit switch (line special
11) with set counters (kills, items, secrets, level time) and presses use; every tic the tally's state (stage,
pause, the counts shown) is checked against a Python copy of Doom's WI_updateStats, then use again mid-count jumps to
the end (acceleratestage), and use at the end restarts the level. As play_live runs it (graphs, dirty rows).
exit_test.py W H K [accelerate tic]   -> per tic a line; DONE with a verdict; exp/exit_test.png (the tally)"""
import sys, numpy as np, torch
sys.path.insert(0, '.'); sys.path.insert(0, 'exp')
ACC = int(sys.argv[4]) if len(sys.argv) > 4 else 150; sys.argv = sys.argv[:4]
import attn_full as af, control as ct, texdata as td
from compiler import B as BALL
from PIL import Image
c = af.compile_vis(tex=True, control=True); lay = af.layout(c); npix = af.HT * af.W; pl = lay['player']
LINE = next(j for j, L in enumerate(af.ml.LD) if L[3] == 11)
A, Bv = af.ml.A[LINE], af.ml.B[LINE]; E_ = Bv - A; n_ = np.array([E_[1], -E_[0]]) / np.hypot(*E_)
P = (A + Bv) / 2 + 32.0 * n_; ang = float(np.arctan2(-n_[1], -n_[0]))
x, _, _ = af.embed(c, P, af.lv.floor_under(*P) + ct.VIEW, ang); x = x.cuda()
ch = lambda k: c.inputs[k]
fb = af.Feedback(c, x, 4)
OC = [0] + [next(iter(c.outputs[k])) for k in ('r', 'g', 'b')] + fb.OC
eng = af.planned(c, x, [(list(range(lay['pix'], lay['pix'] + npix)), OC[:4])] + fb.plan_outs())
SET = dict(kcnt=3.0, icnt=20.0, scnt=1.0, lsec=75.0)
for k, v in SET.items(): x[pl, ch(k)] = v
eng.capture(x); DIRTY = fb.dirty.cuda()
G = lambda k: float(x[pl, ch(k)])
MK, MI, MS = af.nmovers('imp'), sum('pick' in o and 'cnt' in td.PICKUPS[o['pick']][2] for o in af.tex_data()[3]), int(af.world_data()['sec']['ssec'].sum())
T = [int(SET['kcnt'] * 100 // MK), int(SET['icnt'] * 100 // MI), int(SET['scnt'] * 100 // MS), int(SET['lsec']), td.PAR]
print(f'exit line {LINE}; targets: kills {T[0]}% items {T[1]}% secrets {T[2]}% time {T[3]} s par {T[4]} s', flush=True)
R = None; bad, imgs, end = 0, [], None
NAMES = ('wck', 'wci', 'wcx', 'wct', 'wcp')
for t in range(400):
    use = t == 0 or t == ACC or (end is not None and t == end + 20)
    for k, v in ct.button_inputs(0, 0, 0).items(): x[pl, ch(k)] = v
    x[pl, ch('buse')] = 1.0 if use else 0.0
    prev_use = G('pbu')
    o = eng(x, OC, dirty=DIRTY); o = o * (BALL / o[:, :1])
    restarted = fb.apply(x, o)
    if t in (1, 60, 120, 200) or (end is not None and t == end + 5): imgs.append(np.nan_to_num(o[lay['pix']:lay['pix'] + npix, 1:4].cpu().numpy()).reshape(af.HT, af.W, 3).clip(0, 1))
    # ---- Doom's WI_updateStats (state after this tic)
    if t == 0: R = dict(s=1, p=35, c=[-1] * 5)
    else:
        acc = use and not prev_use
        if R['s'] == 10:
            if acc:
                ok = restarted and G('wis') == 0.0 and abs(G('px') * af.SC - P[0]) < 1e-3
                print(f'tic {t}: use at the end -> ' + ('the level restarted' if ok else f'NOT restarted (wis {G("wis")})')); bad += not ok; break
        elif acc: R['c'] = list(T); R['s'] = 10
        elif R['s'] in (2, 4, 6):
            j = (R['s'] - 2) // 2; R['c'][j] += 2
            if R['c'][j] >= T[j]: R['c'][j] = T[j]; R['s'] += 1
        elif R['s'] == 8:
            R['c'][3] = min(R['c'][3] + 3, T[3]); R['c'][4] += 3
            if R['c'][4] >= T[4]:
                R['c'][4] = T[4]
                if R['c'][3] >= T[3]: R['s'] += 1
        elif R['s'] & 1:
            R['p'] -= 1
            if R['p'] == 0: R['s'] += 1; R['p'] = 35
    if R['s'] == 10 and end is None: end = t
    got = [int(round(G(k))) for k in NAMES]; gs = int(round(G('wis'))); gp = int(round(G('wip')))
    ok = got == R['c'] and gs == R['s'] and (gp == R['p'] or not R['s'] & 1)
    shown = [int(round(G('wn%d' % i))) for i in range(7)]
    def sm(v): return [v % 60, v // 60 if v >= 60 else -1] if v >= 0 else [-1, -1]
    want_shown = R['c'][:3] + sm(R['c'][3]) + sm(R['c'][4])
    ok = ok and shown == want_shown
    bad += not ok
    if not ok or t % 10 == 0 or use:
        print(f'tic {t:3d}: stage {gs:2d} pause {gp:2d} counts {got} shown {shown}   (Doom {R["s"]:2d} {R["p"]:2d} {R["c"]})'
              + ('  use' if use else '') + ('' if ok else '  <- differs'), flush=True)
else:
    print('never reached the end of the tally'); bad += 1
print('tally vs Doom:', 'all match' if not bad else f'{bad} tics differ')
sheet = np.concatenate(imgs, 1)
Image.fromarray((sheet * 255).astype('uint8')).resize((sheet.shape[1] * 2, int(sheet.shape[0] * 2 * 1.2)), 0).save('exp/exit_test.png')
print('DONE')
