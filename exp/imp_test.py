"""Monster state tokens: an imp moved in front of the start, seen facing 8 ways (the network picks Doom's rotation
image: front, then turning clockwise as seen from the camera), then its thinker run tic by tic from its spawn state,
only the network's own next state and tics copied back (it wakes: the player is near), checked against a Python
reference of the same rules (exp/thinker.py). imp_test.py W H K  -> exp/imp_test.png (8 facings, then every 3rd tic)"""
import sys, numpy as np, torch
sys.path.insert(0, '.'); sys.path.insert(0, 'exp')
import attn_full as af, thinker as th
from engine import Engine
from compiler import B as BALL
from PIL import Image

spr = af.tex_data()[3]; S = af.lv.m['S']
i = next(j for j, o in enumerate(spr) if o.get('mon') == 3001)   # (the first imp)
x0, y0 = -300.0, 256.0
sec = af.lv.sector_at(x0, y0); spr[i]['x'], spr[i]['y'] = x0, y0
spr[i]['sec'] = next(j for j, S_ in enumerate(S) if S_ is sec)
c = af.compile_vis(tex=True, control=True); print(c.stats(), flush=True)
eng = af.engine(c); lay = af.layout(c); npix = af.HT * af.W
OC = [0] + [next(iter(c.outputs[k])) for k in ('r', 'g', 'b', 'nmst', 'nmtics')]
P = np.array([-416., 256.]); x, _, _ = af.embed(c, P, af.lv.floor_under(*P) + 41, 0.0); x = x.cuda()
row = lay['walls'] + af.NL + i
MI = sum('mon' in o for o in spr[:i])                         # its mover index (the random draw's offset)
ch = {k: c.inputs[k] for k in ('mca', 'msa', 'mst', 'mtics')}
dec = lay['mdec'] + sum('mon' in o for o in spr[:i])           # its decision token (it outputs the next state)
eng.plan(x, list(range(lay['pix'], lay['pix'] + npix)) + [row, dec], OC)

def frame():
    o = eng(x, OC); o = o[:, 1:] * (BALL / o[:, :1])
    img = o[lay['pix']:lay['pix'] + npix, :3].cpu().numpy().reshape(af.HT, af.W, 3)
    return np.nan_to_num(img).clip(0, 1), (float(o[dec, 3]), float(o[dec, 4]))

imgs = []
for k in range(8):                                   # facing the camera, then turned by 45 degrees at a time
    a = np.radians(180.0 + 45.0 * k); x[row, ch['mca']], x[row, ch['msa']] = np.cos(a), np.sin(a)
    x[row, ch['mst']], x[row, ch['mtics']] = th.SID['TROO_RUN1'], 3.0     # frame A, mid-row: no transition
    imgs.append(frame()[0])
x[row, ch['mca']], x[row, ch['msa']] = -1.0, 0.0
R = th._state_rows(); SEE = th.SID[th.MOBJ[3001]['see']]; LOOK = th.ACTIONS.index('look')
CHASE, ATK = th.ACTIONS.index('chase'), th.SID['TROO_ATK1']
def ref(st, tics, near=True):
    """The thinker's rules in Python: (next state, next tics)."""
    act = 0
    if tics == 1: st = int(R['nxt'][st]); tics = int(R['tic'][st]); act = int(R['act'][st])
    elif tics == 0: tics = int(R['tic'][st]); act = int(R['act'][st])
    elif tics >= 2: tics -= 1
    if act == LOOK and near: st, tics = SEE, 0
    # A_Chase with its movecount out (never copied back here: always 0) attacks when P_Random() >= min(200, distance
    # - 64): the random index stays 0 here (no shot token copied back), the draw is RNDTABLE[0 + 20 + its mover index]
    dist = 116.0                                     # the imp at (-300, 256), the player at (-416, 256)
    if act == CHASE and (dist < 60 or th.RNDTABLE[(20 + MI) % 256] >= min(200.0, max(0.0, dist - 64))): st, tics = ATK, 0
    return st, tics
st, tics = th.SID['TROO_STND'], 3; x[row, ch['mst']], x[row, ch['mtics']] = st, tics
x[row, c.inputs['msee']] = 1.0                       # it sees the player (the same room; the sight test is attack_test's)
bad = 0
for t in range(48):                                  # spawn, wake, walk: only nmst and nmtics are copied back
    img, (ns, nt) = frame()
    want = ref(st, tics); got = (int(round(ns)), int(round(nt)))
    bad += got != want or abs(ns - got[0]) > 1e-3 or abs(nt - got[1]) > 1e-3
    print(f'tic {t:2d}: {th.STATES[st][0]:11s} {tics:2d} -> {th.STATES[got[0]][0]:11s} {got[1]:2d}  (ref {th.STATES[want[0]][0]} {want[1]}; raw {ns:.4f} {nt:.4f})')
    if t >= 24 and t % 3 == 0: imgs.append(img)
    st, tics = got; x[row, ch['mst']], x[row, ch['mtics']] = st, tics
print('thinker vs reference:', 'all 48 tics match' if not bad else f'{bad} tics differ')
crop = lambda im: im[:, af.W // 4:3 * af.W // 4]
top = np.concatenate([crop(im) for im in imgs[:8]], 1); bot = np.concatenate([crop(im) for im in imgs[8:]], 1)
bot = np.concatenate([bot, np.zeros((bot.shape[0], top.shape[1] - bot.shape[1], 3))], 1)
sheet = np.concatenate([top, bot], 0)
Image.fromarray((sheet * 255).astype('uint8')).resize((sheet.shape[1] * 2, int(sheet.shape[0] * 2 * 1.2)), 0).save('exp/imp_test.png')
print('-> exp/imp_test.png')
