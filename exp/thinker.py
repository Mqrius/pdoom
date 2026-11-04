"""Thinkers: Doom's per-tic state machines, with their tables as tokens.

Doom runs everything that acts over time (monsters, missiles, the weapon, doors, lights) as a row in a state table:
(sprite frame, tics, action, next state). Each tic a thing counts its tics down; at the end it enters the next row,
and the row's action runs once, on entry (A_Chase on the imp's walk rows: one step of 8 units every 3 tics).

Tables are static data: one token per row in the cached prefix, after the textures. A row is found by its number
with the period tokens' trick (score 2 i k - k^2 + .5 = i^2 + .5 - (i - k)^2: highest at k = i, one apart per step),
so the index needs no digits or one-hot: any integer the network holds.
    read(c, tab, idx, who)     -> {field: value} of row idx (who: the tokens asking, a 0/1 flag)
    step(c, who, st, tics)     -> next state, next tics, the action entered this tic, the frame shown
Every counter is a whole number and every test sits between whole numbers, so nothing can tie (qwenTPU's rule)."""
import numpy as np
from compiler import lit, E

# ---- Doom's state table (info.c), the rows for what we have. (name, frame letter index, tics, action, next)
# tics -1: forever (the corpse). Frames: A = 0.
ACTIONS = ['none', 'look', 'chase', 'facetarget', 'troopattack', 'pain', 'scream', 'fall', 'xscream',
           'weaponready', 'firepistol', 'refire', 'light1']
STATES = [
    ('PISTOL', 0, 1, 'weaponready', 'PISTOL'), ('PISTOL1', 0, 4, 'none', 'PISTOL2'),
    ('PISTOL2', 1, 6, 'firepistol', 'PISTOL3'), ('PISTOL3', 2, 4, 'none', 'PISTOL4'),
    ('PISTOL4', 1, 5, 'refire', 'PISTOL'),
    ('PISTOLFLASH', 0, 7, 'light1', 'LIGHTDONE'), ('LIGHTDONE', 0, -1, 'none', 'LIGHTDONE'),   # the flash (2nd psprite)
    ('TROO_STND', 0, 10, 'look', 'TROO_STND2'), ('TROO_STND2', 1, 10, 'look', 'TROO_STND'),
    ('TROO_RUN1', 0, 3, 'chase', 'TROO_RUN2'), ('TROO_RUN2', 0, 3, 'chase', 'TROO_RUN3'),
    ('TROO_RUN3', 1, 3, 'chase', 'TROO_RUN4'), ('TROO_RUN4', 1, 3, 'chase', 'TROO_RUN5'),
    ('TROO_RUN5', 2, 3, 'chase', 'TROO_RUN6'), ('TROO_RUN6', 2, 3, 'chase', 'TROO_RUN7'),
    ('TROO_RUN7', 3, 3, 'chase', 'TROO_RUN8'), ('TROO_RUN8', 3, 3, 'chase', 'TROO_RUN1'),
    ('TROO_ATK1', 4, 8, 'facetarget', 'TROO_ATK2'), ('TROO_ATK2', 5, 8, 'facetarget', 'TROO_ATK3'),
    ('TROO_ATK3', 6, 6, 'troopattack', 'TROO_RUN1'),
    ('TROO_PAIN', 7, 2, 'none', 'TROO_PAIN2'), ('TROO_PAIN2', 7, 2, 'pain', 'TROO_RUN1'),
    ('TROO_DIE1', 8, 8, 'none', 'TROO_DIE2'), ('TROO_DIE2', 9, 8, 'scream', 'TROO_DIE3'),
    ('TROO_DIE3', 10, 6, 'none', 'TROO_DIE4'), ('TROO_DIE4', 11, 6, 'fall', 'TROO_DIE5'),
    ('TROO_DIE5', 12, -1, 'none', 'TROO_DIE5'),
    ('TROO_XDIE1', 13, 5, 'none', 'TROO_XDIE2'), ('TROO_XDIE2', 14, 5, 'xscream', 'TROO_XDIE3'),
    ('TROO_XDIE3', 15, 5, 'none', 'TROO_XDIE4'), ('TROO_XDIE4', 16, 5, 'fall', 'TROO_XDIE5'),
    ('TROO_XDIE5', 17, 5, 'none', 'TROO_XDIE6'), ('TROO_XDIE6', 18, 5, 'none', 'TROO_XDIE7'),
    ('TROO_XDIE7', 19, 5, 'none', 'TROO_XDIE8'), ('TROO_XDIE8', 20, -1, 'none', 'TROO_XDIE8'),
    # the imp's fireball (MT_TROOPSHOT, fullbright): flying A B, exploding C D E, then gone (frame 5: no picture)
    ('BAL1', 0, 4, 'none', 'BAL2'), ('BAL2', 1, 4, 'none', 'BAL1'),
    ('BAL1X1', 2, 6, 'none', 'BAL1X2'), ('BAL1X2', 3, 6, 'none', 'BAL1X3'), ('BAL1X3', 4, 6, 'none', 'BALNULL'),
    ('BALNULL', 5, -1, 'none', 'BALNULL'),
]
SID = {s[0]: i for i, s in enumerate(STATES)}
# per thing type (mobjinfo). BALL: the imp's fireball (a pseudo type: one per imp, its own slot)
BALL = -1
MOBJ = {3001: dict(spawn='TROO_STND', see='TROO_RUN1', pain='TROO_PAIN', death='TROO_DIE1', xdeath='TROO_XDIE1',
                   missile='TROO_ATK1', health=60, painchance=200, radius=20.0, height=56.0, speed=8.0),
        BALL: dict(spawn='BALNULL', fly='BAL1', death='BAL1X1', radius=6.0, height=8.0, speed=10.0)}
RNDTABLE = [                                        # Doom's random numbers (m_random.c), drawn per thing and tic
    0, 8, 109, 220, 222, 241, 149, 107, 75, 248, 254, 140, 16, 66, 74, 21,
    211, 47, 80, 242, 154, 27, 205, 128, 161, 89, 77, 36, 95, 110, 85, 48,
    212, 140, 211, 249, 22, 79, 200, 50, 28, 188, 52, 140, 202, 120, 68, 145,
    62, 70, 184, 190, 91, 197, 152, 224, 149, 104, 25, 178, 252, 182, 202, 182,
    141, 197, 4, 81, 181, 242, 145, 42, 39, 227, 156, 198, 225, 193, 219, 93,
    122, 175, 249, 0, 175, 143, 70, 239, 46, 246, 163, 53, 163, 109, 168, 135,
    2, 235, 25, 92, 20, 145, 138, 77, 69, 166, 78, 176, 173, 212, 166, 113,
    94, 161, 41, 50, 239, 49, 111, 164, 70, 60, 2, 37, 171, 75, 136, 156,
    11, 56, 42, 146, 138, 229, 73, 146, 77, 61, 98, 196, 135, 106, 63, 197,
    195, 86, 96, 203, 113, 101, 170, 247, 181, 113, 80, 250, 108, 7, 255, 237,
    129, 226, 79, 107, 112, 166, 103, 241, 24, 223, 239, 120, 198, 58, 60, 82,
    128, 3, 184, 66, 143, 224, 145, 224, 81, 206, 163, 45, 63, 90, 168, 114,
    59, 33, 159, 95, 28, 139, 123, 98, 125, 196, 15, 70, 194, 253, 54, 14,
    109, 226, 71, 17, 161, 93, 186, 87, 244, 138, 20, 52, 123, 251, 26, 36,
    17, 46, 52, 231, 232, 76, 31, 221, 84, 37, 216, 165, 212, 106, 197, 242,
    98, 43, 39, 175, 254, 145, 190, 84, 118, 222, 187, 136, 120, 163, 236, 249,
]


def _state_rows():
    """Per row its own fields and its next row's (so one read covers both "stay" and "move on")."""
    nx = np.array([SID[s[4]] for s in STATES])
    frm = np.array([s[1] for s in STATES], float); tic = np.array([s[2] for s in STATES], float)
    act = np.array([ACTIONS.index(s[3]) for s in STATES], float)
    return dict(nxt=nx.astype(float), frm=frm, tic=tic, act=act, nfrm=frm[nx], ntic=tic[nx], nact=act[nx])


def _rnd_rows():
    r = np.array(RNDTABLE, float)
    return dict(v=r, v2=r % 2, v3=r % 3, v8=r % 8, v15=r % 16)  # (v3: the pistol's damage; v8: the imp's; v15: movecount)


TABLES = {'st': _state_rows, 'rnd': _rnd_rows}       # name -> fields per row (row number = index); attn_full adds 'spr'
QC = 100.0                                           # a constant query part keeps |q| steady (as the period tokens)


def rows(tab):
    f = TABLES[tab](); return len(next(iter(f.values()))), f


def in_circuit(c, tab):
    return tab + 'k1' in c.inputs


def prefix_puts(c, start):
    """The tables' tokens for the prefix, from row start: [(rows, channel name, values)], and the next free row."""
    out = []
    for tab in TABLES:
        if not in_circuit(c, tab): continue
        n, f = rows(tab); r = start + np.arange(n); start += n; k = np.arange(n, dtype=float)
        # + 0.5: the winner scores i^2 + 0.5 > 0, above every other token; and no key is 0 in a dimension (row 1 was,
        # with 1 - k^2: the engine drops keys that are 0 wherever the planning frame's queries are non-zero)
        k1, k2 = 2.0 * k, 0.5 - k ** 2
        n2 = k1 ** 2 + k2 ** 2
        out += [(r, tab + 'k1', k1), (r, tab + 'k2', k2), (r, tab + 'kpad', np.sqrt(n2.max() * 1.0001 - n2))]
        out += [(r, tab + '_' + nm, v) for nm, v in f.items()]
    return out, start


def ntokens(c):
    return sum(rows(t)[0] for t in TABLES if in_circuit(c, t))


def read(c, tab, idx, who, fields=None):
    """Row idx of table tab (idx: a whole number), its fields, on the tokens where who is 1."""
    n, f = rows(tab)
    k = np.arange(n, dtype=float); n2 = 4 * k ** 2 + (0.5 - k ** 2) ** 2
    rng = dict(k1=(0.0, 2.0 * n), k2=(0.5 - n ** 2, 0.5), kpad=(0.0, float(np.sqrt(n2.max() * 1.0001))))
    rng.update({'_' + nm: (float(v.min()), float(v.max())) for nm, v in f.items()})
    I = lambda nm: E({c.inputs[tab + nm]: 1.0}) if tab + nm in c.inputs else c.input(tab + nm, rng[nm])
    k1, k2, kp = I('k1'), I('k2'), I('kpad')
    fields = fields or list(f)
    vals = [I('_' + nm) for nm in fields]
    # neighbouring rows score 1 apart before the query's length (<= sqrt(n^2 + 1 + QC^2)) divides: 1000 logits apart
    beta = 1e3 * float(np.sqrt((n - 1) ** 2 + 1.0 + QC ** 2))
    got = c.attend([lit(idx), lit(1.0), lit(QC), lit(0.0)], [k1, k2, lit(0.0), kp], vals, who * 50.0 - 25.0, beta=beta)
    return dict(zip(fields, got))


def step(c, who, st, tics, jumps=None):
    """One tic of a thinker (P_MobjThinker + P_SetMobjState). st: its row, tics: tics left in it (-1: forever; 0: a
    jump was asked for last tic, enter st now). jumps: the step's dict -> [(flag, row)], an action's state change
    (A_Look seeing the player: the see state), taken next tic (tics 0), so an action never chains into another in the
    same tic.
    Returns dict(st, tics: the next values, copied back by the host; act: the action entered this tic (0: none);
    frm: the frame to show; enter: 1 when a row was entered)."""
    st, tics = lit(st), lit(tics)
    r = read(c, 'st', st, who)
    is_ = lambda a, k: c.cstep(a - k + 0.5, S=100) - c.cstep(a - k - 0.5, S=100)    # a == k (whole numbers)
    nxt_, now_ = is_(tics, 1.0), is_(tics, 0.0)                                     # run out, or a jump pending
    dec = c.cstep(tics - 1.5, S=100)                                                # tics >= 2: count down
    nst = st + c.sel(nxt_, r['nxt'] - st)
    ntics = c.sel(nxt_, r['ntic']) + c.sel(now_, r['tic']) + c.sel(dec, tics - 1.0) + (1.0 - nxt_ - now_ - dec) * -1.0
    act = c.sel(nxt_, r['nact']) + c.sel(now_, r['act'])
    frm = r['frm'] + c.sel(nxt_, r['nfrm'] - r['frm'])
    T = dict(st=nst, tics=ntics, act=act, frm=frm, enter=nxt_ + now_)
    for flag, row in (jumps(T) if jumps else []):                                   # (at most one fires)
        T['st'] = T['st'] + c.sel(flag, row - T['st']); T['tics'] = T['tics'] + c.sel(flag, -T['tics'])
    return T


def action(c, act, name):
    """1 on the tic the named action runs."""
    k = float(ACTIONS.index(name))
    return c.cstep(act - k + 0.5, S=100) - c.cstep(act - k - 0.5, S=100)


NSRC = 16                                            # at most this many sources onto one target per tic


def sum_read(c, query, keys, val, src):
    """Many sources onto one target, summed (damage: every bullet, pellet, fireball and blast that hit it this tic).
    query: the target's one-hot (exactly 1 on its own token); keys: per target channel, 1 on a source aimed at that
    target (0 elsewhere); val: the amount (or a list of amounts: each summed), on source tokens only (0 elsewhere);
    src: the source tokens' flag.
    Attention averages, so the target also sees its own key, with the same score as every source: the read gives
    sum / (n + 1) and, in a second channel (1 on the target only), 1 / (n + 1). The count n is a whole number, read
    off the second by steps between 1/(k+1) and 1/(k+2); then sum = first * (n + 1). Equal scores make it exact
    whatever the norms do (an anchor weighted 2^20 x heavier came out 1.2% off: the ratio of two weights is only as
    exact as the scores). The best score is 50, below 104: the engine never hard-picks it (that would keep one
    answer), and every other token scores exactly 0 (e^-50 each)."""
    key = [c.on(src, k) + q for k, q in zip(keys, query)]
    tgt = sum(query[1:], query[0])
    vals = val if isinstance(val, list) else [val]
    got = c.attend(query, key, vals + [tgt], tgt * 50.0 - 25.0, beta=50.0, keyon=[src] + list(query)); b = got[-1]
    n1 = 1.0 + sum((c.cstep(0.5 / k + 0.5 / (k + 1) - b, S=1e4) for k in range(1, NSRC + 1)), lit(0.0))   # n + 1
    out = [c.mul(a, n1) for a in got[:-1]]
    return out if isinstance(val, list) else out[0]
