"""Pickups and keys. For a series of E1M1's items, the player is put 64 units away facing it (with a given health,
armour, ammo) and walks onto it; every tic the host copies back only the network's outputs (af.Feedback). Each tic's
player state and the item's 'gone' are checked against a Python reference of Doom's P_TouchSpecialThing (written
from Doom's code, not from texdata.PICKUPS: same touch rule on the network's own positions, Doom's give rules one item
at a time), and the palette (bonuscount) against ST_doPaletteStuff. Then the blue-key door (special 26): used without
the key it stays shut; with the key it opens.
pickup_test.py W H K   -> per case a line; DONE with a verdict; exp/pickup_test.png (the view after each case)"""
import sys, numpy as np, torch
sys.path.insert(0, '.'); sys.path.insert(0, 'exp')
import attn_full as af, control as ct, texdata as td
from compiler import B as BALL
from PIL import Image
# (E1M1's one ammo box is in an alcove the test's straight walks cannot reach; it is a clip with 50: the clip cases at
# 50, 195 (capped at 200) and 200 (left) cover its rule)
c = af.compile_vis(tex=True, control=True); lay = af.layout(c); npix = af.HT * af.W; pl = lay['player']
spr = af.tex_data()[3]; w0 = lay['walls']
P0 = np.array([-416.0, 256.0]); x, _, _ = af.embed(c, P0, af.lv.floor_under(*P0) + ct.VIEW, 0.0); x = x.cuda()
ch = lambda k: c.inputs[k]
import thinker as thk
imps = torch.nonzero((x[:, ch('ismon')] > 0.5) & (x[:, ch('isball')] < 0.5)).flatten()   # the imps lie dead (no damage
x[imps, ch('mst')] = float(thk.SID['TROO_DIE5']); x[imps, ch('mtics')] = -1.0; x[imps, ch('mhp')] = 0.0   # to the reference)
fb = af.Feedback(c, x, 4)
OC = [0] + [next(iter(c.outputs[k])) for k in ('r', 'g', 'b')] + fb.OC
eng = af.planned(c, x, [(list(range(lay['pix'], lay['pix'] + npix)), OC[:4])] + fb.plan_outs())
eng.capture(x); DIRTY = fb.dirty.cuda()                        # as play_live runs it: graphs, only the written rows copied
run = lambda: eng(x, OC, dirty=DIRTY)
ST = ['hp', 'ap', 'at', 'am', 'sh', 'rk', 'ce', 'kb', 'ky', 'kr', 'wcs', 'bcnt']
get = lambda: {k: float(x[pl, ch(k)]) for k in ST}
MOVE = ['px', 'py', 'e', 'ca', 'sa', 'mvx', 'mvy', 'pz', 'pvz', 'pfz', 'psf', 'psc', 'pth', 'psid', 'opx', 'opy']


def place(P, ang):
    """The player at P facing ang, standing (its movement state as embed makes it)."""
    x2, _, _ = af.embed(c, P, af.lv.floor_under(*P) + ct.VIEW, ang); x2 = x2.cuda()
    for k in MOVE: x[pl, ch(k)] = x2[pl, ch(k)]


LD_, D_, S_ = af.ml.LD, af.mp['D'], af.mp['S']
# every closed door open (two items lie behind doors): a sector whose ceiling sits on its floor, raised to its open height
TOPS = af.world_data()['sec']['sdtop']
CEIL = {i: (float(TOPS[i]) if S['c'] == S['f'] else S['c']) for i, S in enumerate(S_)}
for i, cz in CEIL.items(): x[lay['sec'] + i, ch('sc')] = cz
def stops(j, fz):
    """Line j stops a walk at floor fz: one-sided, blocking, or a floor that differs / too little headroom."""
    L = LD_[j]
    if L[6] == -1 or L[2] & 1: return True
    f_ = [S_[D_[L[k]]['sec']]['f'] for k in (5, 6)]; c_ = [CEIL[D_[L[k]]['sec']] for k in (5, 6)]
    return max(f_) - fz > 24 or min(c_) - max(f_) < 56 or min(f_) < fz - 24   # a step up over 24, too low, a drop


def blocked(P, Q, fz):
    """Would the walk from P to within reach of Q hit something: a stopping line within the player's radius (+1), or a
    solid thing?"""
    import move_ref as mr
    d = (Q - P) / np.linalg.norm(Q - P); R_ = Q - 20.0 * d                # (within reach: the boxes overlap there)
    def segd(a_, b_, p_):                                    # distance from p_ to segment a_ b_
        e_ = b_ - a_; t = np.clip(((p_ - a_) * e_).sum(-1) / np.maximum((e_ * e_).sum(-1), 1e-9), 0, 1)
        return np.linalg.norm(a_ + t[..., None] * e_ - p_, axis=-1)
    A, B_ = af.ml.A, af.ml.B
    for j in range(af.NL):
        if not stops(j, fz): continue
        sm_ = np.linspace(0, 1, 24)[:, None]; pts = P + sm_ * (R_ - P)
        if segd(np.repeat(A[j:j + 1], 24, 0), np.repeat(B_[j:j + 1], 24, 0), pts).min() < ct.R + 1: return True
    for o in spr:
        r_ = mr.SOLID.get(o['t'], 0)
        if r_ and segd(P[None], R_[None], np.array([[o['x'], o['y']]]))[0] < r_ + ct.R + 1: return True
    return False


def give(S, t):
    """Doom's P_TouchSpecialThing for type t on state S (one item); returns False when not taken."""
    if t in (2011, 2012):                                       # P_GiveBody
        if S['hp'] >= 100: return False
        S['hp'] = min(S['hp'] + (10 if t == 2011 else 25), 100)
    elif t == 2014: S['hp'] = min(S['hp'] + 1, 200)
    elif t == 2013: S['hp'] = min(S['hp'] + 100, 200)
    elif t == 2023:                                              # berserk: P_GivePower(pw_strength) -> P_GiveBody(100)
        if S['hp'] < 100: S['hp'] = 100
        S['pstr'] = 1
    elif t == 2015:
        S['ap'] = min(S['ap'] + 1, 200)
        if not S['at']: S['at'] = 1
    elif t in (2018, 2019):                                      # P_GiveArmor
        pts = 100 * (1 if t == 2018 else 2)
        if S['ap'] >= pts: return False
        S['at'], S['ap'] = (1 if t == 2018 else 2), pts
    elif t in (2007, 2048, 2008, 2049, 2010, 2046, 2047, 17):    # P_GiveAmmo: clipammo = 10, 4, 20, 1 (x5 for boxes)
        k, n, mx = {2007: ('am', 10, 200), 2048: ('am', 50, 200), 2008: ('sh', 4, 50), 2049: ('sh', 20, 50),
                    2010: ('rk', 1, 50), 2046: ('rk', 5, 50), 2047: ('ce', 20, 300), 17: ('ce', 100, 300)}[t]
        if S[k] >= mx: return False
        S[k] = min(S[k] + n, mx)
    elif t in (5, 40): S['kb'] = 1
    elif t in (6, 39): S['ky'] = 1
    elif t in (13, 38): S['kr'] = 1
    elif t == 2005:
        if S['wcs']: return False
        S['wcs'] = 1
    S['bcnt'] += 6
    return True


bad, imgs, lines = 0, [], []
CASES = [(2014, dict(hp=100)), (2012, dict(hp=100)), (2012, dict(hp=50)), (2011, dict(hp=95)), (2015, dict(ap=0, at=0)),
         (2018, dict(ap=1, at=1)), (2018, dict(ap=100, at=1)), (2007, dict(am=50)), (2007, dict(am=195)), (2007, dict(am=200)), (2008, dict(sh=0)),
         (2049, dict(sh=40)), (2010, dict()), (2047, dict()), (2023, dict(hp=30)), (2005, dict()), (5, dict())]
PK = [(j, w0 + af.NL + j, o) for j, o in enumerate(spr) if 'pick' in o]
used = set()
for t_, init in CASES:
    # the first item of this type not yet used, with a clear straight walk onto it from 64 units in some direction
    for j, o in enumerate(spr):
        if o.get('pick') != t_: continue
        Q = np.array([o['x'], o['y']], float); fz = af.mp['S'][o['sec']]['f']
        start = None
        for a, dd in [(a_, d_) for d_ in (64.0, 40.0, 24.0) for a_ in np.radians(np.arange(0, 360, 22.5))]:
            P = Q - dd * np.array([np.cos(a), np.sin(a)])
            sec = af.lv.sector_at(*P)
            if sec is None or not 0 <= fz - sec['f'] <= 24 or CEIL[next(i for i, s2 in enumerate(af.lv.m['S']) if s2 is sec)] - sec['f'] < 64 or blocked(P, Q, sec['f']): continue
            start = (P, a); break
        if start: break
    else:
        print(f'type {t_}: no item with a clear approach'); bad += 1; continue
    row = w0 + af.NL + j
    for _, r_, _ in PK: x[r_, ch('gone')] = 0.0                     # every item back
    for k in ST: x[pl, ch(k)] = 0.0
    for k, v in dict(hp=100.0, am=50.0).items(): x[pl, ch(k)] = v
    for k, v in init.items(): x[pl, ch(k)] = float(v)
    x[pl, ch('dcnt')] = 0.0; x[pl, ch('pf')] = 0.0; x[pl, ch('pstr')] = 0.0   # (no berserk from an earlier case)
    for k in ('ptr', 'ptg', 'ptb'): x[pl, ch(k)] = 0.0
    place(*start)
    S = get(); S['pstr'] = 0; took_ref = took = False; diffs = 0; gone_ref = set(); closest = 1e9; flash = 0
    for tic in range(28):
        b = ct.button_inputs(1 if tic < 20 else 0, 0, 0)
        for k, v in b.items(): x[pl, ch(k)] = v
        PX, PY = float(x[pl, ch('px')]) * af.SC, float(x[pl, ch('py')]) * af.SC
        OX, OY = float(x[pl, ch('opx')]) * af.SC, float(x[pl, ch('opy')]) * af.SC
        PZ = float(x[pl, ch('pz')]); closest = min(closest, max(abs(Q[0] - PX), abs(Q[1] - PY)))
        o_ = run(); o_ = o_ * (BALL / o_[:, :1])
        fb.apply(x, o_)
        # the reference: P_PlayerThink counts bonuscount down, then the move's touch (at the position it reached)
        S['bcnt'] = max(S['bcnt'] - 1, 0)
        if S['pstr'] > 0: S['pstr'] = min(S['pstr'] + 1, 1023)              # (pw_strength counts up)
        for j2, r2, o2 in PK:                                     # every item (Doom: one at a time)
            f2 = S_[o2['sec']]['f']
            if (j2 not in gone_ref and abs(o2['x'] - PX) < 36 and abs(o2['y'] - PY) < 36 and -8 <= f2 - PZ <= 56
                    and (PX, PY) != (OX, OY) and S['hp'] > 0 and give(S, o2['pick'])):
                gone_ref.add(j2); took_ref = took_ref or j2 == j
        G = get(); took = took or float(x[row, ch('gone')]) > 0.5
        gnet = {j2 for j2, r2, _ in PK if float(x[r2, ch('gone')]) > 0.5}
        bc = S['bcnt']; pal = 9 + min((int(bc) + 7) >> 3, 3) if bc > 0 else 0
        rc = max(0, 12 - (S['pstr'] >> 6)) if S['pstr'] > 0 else 0      # berserk's red outranks the gold
        if rc > 0: pal = min((rc + 7) >> 3, 7) + 1
        fref = af.pal_rows()['f'][pal]; fgot = float(x[pl, ch('pf')]); flash = max(flash, fgot)
        ok = all(abs(G[k] - S[k]) < 1e-3 for k in ST) and took == took_ref and gnet == gone_ref and abs(fgot - fref) < 1e-3
        if not ok:
            diffs += 1
            if diffs <= 3: print(f'   tic {tic}: net {G} gone {sorted(gnet)} f {fgot:.3f}\n           ref {S} gone {sorted(gone_ref)} f {fref:.3f}', flush=True)
    bad += (diffs > 0)
    lines.append(f'type {t_:5d} {str(init):24s}: {"taken" if took else "left "} (Doom: {"taken" if took_ref else "left"}), '
                 f'state {"matches" if not diffs else f"differs on {diffs} tics"} (items taken {len(gone_ref)}, flash up to {flash:.3f}; '
                 f'came within {closest:.0f})')
    print(lines[-1], flush=True)
    imgs.append(np.nan_to_num(o_[lay['pix']:lay['pix'] + npix, 1:4].cpu().numpy()).reshape(af.HT, af.W, 3).clip(0, 1))

# ---- the blue-key door: no key, then the key
D = [j for j, L in enumerate(af.ml.LD) if L[3] == 26]
LINE = D[0]; A, Bv = af.ml.A[LINE], af.ml.B[LINE]; E_ = Bv - A; n_ = np.array([E_[1], -E_[0]]) / np.hypot(*E_)
P = (A + Bv) / 2 + 40.0 * n_; dsec = af.mp['D'][af.ml.LD[LINE][6]]['sec']; srow = lay['sec'] + dsec
x[srow, ch('sc')] = float(S_[dsec]['c'])                        # (shut again: the item walks opened every door)
res = []
for key in (0.0, 1.0):
    x[pl, ch('kb')] = key; place(P, float(np.arctan2(-n_[1], -n_[0])))
    c0 = float(x[srow, ch('sc')])
    for tic in range(12):
        for k, v in ct.button_inputs(0, 0, 0).items(): x[pl, ch(k)] = v
        x[pl, ch('buse')] = 1.0 if tic == 0 else 0.0
        o_ = run(); o_ = o_ * (BALL / o_[:, :1]); fb.apply(x, o_)
    res.append(float(x[srow, ch('sc')]) - c0)
imgs.append(np.nan_to_num(o_[lay['pix']:lay['pix'] + npix, 1:4].cpu().numpy()).reshape(af.HT, af.W, 3).clip(0, 1))
okd = res[0] == 0.0 and res[1] > 0.0
bad += not okd
print(f'blue door (line {LINE}, sector {dsec}): without the key it moved {res[0]:.0f}, with it {res[1]:.0f} '
      + ('(right)' if okd else '<- wrong'))
print('pickups vs reference:', 'all match' if not bad else f'{bad} checks differ')
sheet = np.concatenate([np.concatenate(imgs[i:i + 6] + [np.zeros_like(imgs[0])] * (6 - len(imgs[i:i + 6])), 1)
                        for i in range(0, len(imgs), 6)], 0)
Image.fromarray((sheet * 255).astype('uint8')).resize((sheet.shape[1] * 2, int(sheet.shape[0] * 2 * 1.2)), 0).save('exp/pickup_test.png')
print('DONE')
