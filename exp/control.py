"""Player movement in the same weights: one game tic of ZDoom's rules (exp/move_ref.py, ITERS = 1, cell boxes).

Tokens, after everything else:
  lines (the map's wall tokens):  round A: each tests the full move, y-only and x-only at its own line (box touches me? do I
                                  block? does the centre cross me?), and traces P_SlideMove's three corner rays against itself
  A queries (7):                  one per question; each attends to the line answering it (max floor, crossed line, nearest hit)
  line copies (NL):               read the slide hit, test the slide candidates: up to the wall, along it, and the two stairsteps
  B queries (8):                  the same questions for round B
  final (1):                      reads all 15 answers (equal weights, private channels), picks ZDoom's outcome, writes the next
                                  state. The host copies it into the next frame's state channels; it computes nothing.
All lengths here are map units; px, py, e stay in the renderer's units (/4096)."""
import numpy as np
from compiler import lit, E

SC = 4096.0
R, HT_, STEP, FRIC, STOP = 16.0, 56.0, 24.0, 0.90625, 1 / 16
SH = 16                                                     # sector ids' high digit's values (attn_full sets it per level)
FWD, SIDE = 25 * 2048 / 65536, 24 * 2048 / 65536
TURN = 640 / 65536 * 2 * np.pi
FUDGE = 1 / 32
EH = 0.01                         # heights (floors, ceilings, z) are whole numbers
EPS = 1e-4                        # strict tests (fp32 holds map coordinates to ~6e-5 near the origin, 2e-4 at 3000)
VIEW = 41.0

STATE = ['mvx', 'mvy', 'pz', 'pvz', 'pfz', 'psf', 'psc', 'pth']       # besides px, py, e, ca, sa
BUTTONS = ['bfw', 'bbk', 'bsr', 'bsl', 'btl', 'btr', 'bmc', 'bms']   # bmc, bms: the mouse's turn this tic (cos, sin)
LINE = ['lax', 'lay', 'lbx', 'lby', 'ldx', 'ldy', 'lr', 'lx0', 'lx1', 'ly0', 'ly1', 'lcx0', 'lcx1', 'lcy0', 'lcy1',
        'l2s', 'lblk', 'ltop', 'lbot', 'lff', 'lfc', 'lbf', 'lbc', 'lhor', 'lver', 'lw', 'ltb', 'lcopy', 'rdhit',
        'lthing', 'ltr']                # solid things: position in lax, lay; ltr = radius + 16
NA, NB = 7, 8                     # query tokens per round


FLAG = [0.0, 1.0]
MAP, HGT = (-4096.0, 4096.0), (-1024.0, 1024.0)  # map coordinates, heights (map units)
RANGES = dict(px=(-1.0, 1.0), py=(-1.0, 1.0), e=(-0.25, 0.26), ca=(-1.0, 1.0), sa=(-1.0, 1.0), mvx=(-32.0, 32.0),
              mvy=(-32.0, 32.0), pz=HGT, pvz=(-64.0, 0.0), pfz=HGT, psf=HGT, psc=HGT, pth=(0.0, 1e4),
              lax=MAP, lay=MAP, lbx=MAP, lby=MAP, ldx=(-1.0, 1.0), ldy=(-1.0, 1.0), lr=(16.0, 22.7), llen=(0.0, 4096.0), lx0=MAP, lx1=MAP,
              ly0=MAP, ly1=MAP, lcx0=MAP, lcx1=MAP, lcy0=MAP, lcy1=MAP, ltop=HGT, lbot=HGT, lff=HGT, lfc=HGT, lbf=HGT,
              lbc=HGT, ltb=(0.0, 7.0), ltr=(16.0, 64.0), bmc=(-1.0, 1.0), bms=(-1.0, 1.0),
              mhp=(-200.0, 200.0), mz=HGT, mcf=HGT, msid=(0.0, 1023.0), psid=(0.0, 1023.0), mcnt=(0.0, 15.0), msb=(0.0, 1024.0), mdir=(0.0, 8.0),
              am=(0.0, 200.0), hp=(0.0, 200.0), ap=(0.0, 200.0), pcap=(0.0, 300.0),
              shigh=HGT, sdest=HGT, ltx=(-8192.0, 8192.0), lty=(-8192.0, 8192.0), ltz=HGT, ltc=HGT, ltsid=(0.0, 1023.0),
              ltca=(-1.0, 1.0), ltsa=(-1.0, 1.0), slc=(0.0, 66.0), llt=(0.0, 2.0), lmx=(0.0, 15.0), lmn=(0.0, 15.0), ldk=(0.0, 35.0), lro=(0.0, 256.0),   # lights
              fxr=(0.0, 1024.0), fz=HGT, fvz=(-64.0, 2.0), ffl=HGT, fxkd=(0.0, 2.0), fxfr=(0.0, 4.0), fxt=(0.0, 8.0),   # effects
              **{"pg_" + b: (0.0, 200.0) for b in ("h100", "h200", "a100", "a200", "am", "sh", "rk", "ce")})   # every other input is a flag (ranges.py)


def inp(c, name):
    """An input, or what the circuit has in its place (c.shared: the player token's values, read by every token)."""
    if name in getattr(c, 'shared', {}): return c.shared[name]
    return E({c.inputs[name]: 1.0}) if name in c.inputs else c.input(name, RANGES.get(name, FLAG))


def recip_(c, a, lo, hi, n=48):
    """1 / a for a in [lo, hi]: ramps relu(k - a) that switch off above their knot, so no term is ever much larger
    than the result (the usual sum of relu(a - k) cancels huge terms when the range is wide), then two Newton steps."""
    a = c.pwl(a, [lo, hi], [lo, hi])
    kn = np.geomspace(lo, hi, n); fv = 1 / kn; sl = np.diff(fv) / np.diff(kn)       # segment slopes (negative)
    r = lit(fv[-1])
    nxt = 0.0
    for i in range(n - 1, 0, -1):                  # on [k_{i-1}, k_i] the slope is sl[i-1]
        r = r + c.relu(kn[i] - a) * float(nxt - sl[i - 1]); nxt = sl[i - 1]
    r = c.assume(r, 1 / hi, 1.02 / lo)              # the chords lie above 1/a by under 2%
    for _ in range(2):                               # r on the gate side: a large up factor would cancel (K b)
        r = c.assume(c.mul(r, 2.0 - c.assume(c.mul(r, a), 0.98, 1.02)), 0.98 / hi, 1.02 / lo)
    return r


def control_stage(c):
    I = lambda n: inp(c, n)
    # sharp tests that stay exact in fp32: amplify 100x, clamp to [-1, 1], then a step with gates below ~1e3
    # (a step of S = 1e5 on values near 1 is off by up to 0.8%: silu(g + 7) - silu(g + 6) rounds at g ~ 1e5)
    gt = lambda a, eps=EPS: c.step(c.clamp1((a - eps) * 100.0), S=1e3)   # a > 0
    ge = lambda a, eps=EPS: c.step(c.clamp1((a + eps) * 100.0), S=1e3)   # a >= 0
    AND = lambda *f: c.cstep(sum(f[1:], f[0]) - (len(f) - 0.5), S=100)
    OR = lambda *f: c.cstep(sum(f[1:], f[0]) - 0.5, S=100)
    recip = lambda a, lo, hi, n=48: recip_(c, a, lo, hi, n)

    def pmul(u, b):                                                    # u (any size, any sign) * b, exact to fp32
        return c.mul(c.relu(u), b) - c.mul(c.relu(-u), b)

    X, Y = I('px') * SC, I('py') * SC
    ca, sa = I('ca'), I('sa')
    st = {k: I(k) for k in STATE}; bt = {k: I(k) for k in BUTTONS}
    # the game (status bar, health): a dead player's buttons do nothing (P_DeathThink instead of P_MovePlayer)
    GAME_ = 'hp' in getattr(c, 'shared', {})
    if GAME_:
        alive = c.cstep(I('hp') - 0.5, S=100)
        live = c.cstep(alive - c.cstep(I('wis') - 0.5, S=100) - 0.5, S=100)   # (the tally: the level stands still)
        for k in ('bfw', 'bbk', 'bsr', 'bsl', 'btl', 'btr'): bt[k] = c.sel(live, bt[k])
        bt['bmc'] = 1.0 + c.sel(live, bt['bmc'] - 1.0); bt['bms'] = c.sel(live, bt['bms'])
    # with sector tokens (world state that changes: doors, lifts) the player's sector is tracked by id and its floor
    # and ceiling read live every tic; without them (the stage alone) the remembered heights stand in
    SECT = 'zh0' in c.inputs
    if SECT:
        st['psid'] = I('psid')
        sid_of = lambda pf: sum((float(16 * i) * I('%sh%d' % (pf, i)) for i in range(1, SH)), lit(0.0)) +                             sum((float(i) * I('%sl%d' % (pf, i)) for i in range(1, 16)), lit(0.0))
    L = {k: I(k) for k in LINE}
    qa = [I('qa%d' % i) for i in range(NA)]; qb = [I('qb%d' % i) for i in range(NB)]; qcs = I('qcs')
    pz = st['pz']

    # ---- turn (5 slow tics, then full speed), thrust with the new angle on the ground
    th1 = c.sel(bt['btl'] + bt['btr'], st['pth'] + 1.0)
    slow = c.step(5.5 - th1, S=100)
    ls, rs = AND(bt['btl'], slow), AND(bt['btr'], slow)
    lf, rf = bt['btl'] - ls, bt['btr'] - rs
    sind = np.sin(TURN / 2) * (ls - rs) + np.sin(TURN) * (lf - rf)
    cosd = 1.0 - (1 - np.cos(TURN / 2)) * (ls + rs) - (1 - np.cos(TURN)) * (lf + rf)
    # the mouse turns by any angle (ZDoom adds it to the same angle); compose it with the buttons' turn
    cosd, sind = c.mul(cosd, bt['bmc']) - c.mul(sind, bt['bms']), c.mul(sind, bt['bmc']) + c.mul(cosd, bt['bms'])
    ca1 = c.mul(cosd, ca) - c.mul(sind, sa); sa1 = c.mul(cosd, sa) + c.mul(sind, ca)
    n2 = c.mul(ca1, ca1) + c.mul(sa1, sa1)
    ca2, sa2 = c.mul(1.5 - 0.5 * n2, ca1), c.mul(1.5 - 0.5 * n2, sa1)  # keep unit length
    fw, sd = bt['bfw'] - bt['bbk'], bt['bsr'] - bt['bsl']
    ground = ge(st['pfz'] - pz, EH)
    tx = FWD * (c.sel(bt['bfw'], ca2) - c.sel(bt['bbk'], ca2)) + SIDE * (c.sel(bt['bsr'], sa2) - c.sel(bt['bsl'], sa2))
    ty = FWD * (c.sel(bt['bfw'], sa2) - c.sel(bt['bbk'], sa2)) - SIDE * (c.sel(bt['bsr'], ca2) - c.sel(bt['bsl'], ca2))
    mx = st['mvx'] + c.sel(ground, tx); my = st['mvy'] + c.sel(ground, ty)

    # ---- per line, shared by all tests: signed distance of the centre (>= 0: back side, as P_PointOnLineSide)
    dx, dy = L['ldx'], L['ldy']
    sP = pmul(Y - L['lay'], dx) - pmul(X - L['lax'], dy)
    bkP = ge(sP)
    top, bot = L['ltop'], L['lbot']
    # a two-sided line blocks if flagged, or its opening is too low, or the head or a step does not fit
    cond2 = OR(L['lblk'], gt(HT_ - (top - bot), EH), gt(HT_ - (top - pz), EH), gt(bot - pz - STEP, EH))
    blk_line = OR(1.0 - L['l2s'], cond2)

    def test(ddx, ddy):
        """The centre moved by (ddx, ddy) from P: (keys, values) for 'max floor' (F) and 'crossed line' (X)."""
        qx, qy = X + ddx, Y + ddy
        sQ = sP + c.mul(dx, ddy) - c.mul(dy, ddx)
        bb = [gt(qx + R - L['lx0']), gt(L['lx1'] - qx + R), gt(qy + R - L['ly0']), gt(L['ly1'] - qy + R)]
        tch = AND(*bb, ge(sQ + L['lr']), gt(L['lr'] - sQ), L['lw'])
        blk = AND(tch, blk_line)
        # a solid thing blocks when the boxes overlap; things are checked first, so they outrank blocking lines
        tT = L['ltr']
        hitT = AND(gt(tT - (qx - L['lax'])), gt(tT + (qx - L['lax'])), gt(tT - (qy - L['lay'])), gt(tT + (qy - L['lay'])),
                   L['lthing'])
        kF = c.sel(tch, 2.0 + bot / 8192.0) + 2.0 * blk + 5.0 * hitT
        vF = [c.sel(tch, bot), blk + hitT, tch + hitT, hitT]
        bkQ = ge(sQ)
        sA = ge(pmul(L['lay'] - Y, ddx) - pmul(L['lax'] - X, ddy))  # line ends on either side of the path
        sB = ge(pmul(L['lby'] - Y, ddx) - pmul(L['lbx'] - X, ddy))
        crossed = AND(OR(AND(bkP, 1.0 - bkQ), AND(bkQ, 1.0 - bkP)), OR(AND(sA, 1.0 - sB), AND(sB, 1.0 - sA)), L['lw'])
        # a step can cross several lines (through a vertex where sectors meet): the centre ends in the sector beyond
        # the last one crossed, the one crossed furthest along the step: f = |sP| / (|sP| + |sQ|) (an arbitrary pick
        # there once left the player in a neighbouring sector, falling to its floor)
        aP_, aQ_ = c.relu(sP) + c.relu(-sP), c.relu(sQ) + c.relu(-sQ)
        fX = c.mul(aP_, recip_(c, aP_ + aQ_ + 1e-4, 1e-4, 64.0))
        kX = c.sel(crossed, 2.0 + 0.5 * c.clamp1(fX) + L['ltb'] * 1e-5)
        vX = [L['lff'] + c.sel(bkQ, L['lbf'] - L['lff']), L['lfc'] + c.sel(bkQ, L['lbc'] - L['lfc']), crossed]
        if SECT: vX.append(sid_of('qr') + c.sel(bkQ, sid_of('ql') - sid_of('qr')))   # the sector it crosses into
        return kF, vF, kX, vX

    # ---- round A: full move, y only, x only
    keysA, valsA = [], []
    for ddx, ddy in ((mx, my), (lit(0.0), my), (mx, lit(0.0))):
        kF, vF, kX, vX = test(ddx, ddy)
        keysA += [kF, kX]; valsA += [vF, vX]
    # P_SlideMove's traces from the three leading corners: short traces count a line in their blockmap cells when they
    # cross its infinite line; the line blocks if one-sided and seen from the front, or (two-sided) as above
    fx, fy = gt(mx, 1e-6), gt(my, 1e-6)                                 # lead = +radius when moving that way
    nm = c.mul(dx, my) - c.mul(dy, mx)                                  # change of signed distance along the trace
    anm = c.relu(nm) + c.relu(-nm)
    inv = recip(anm, 1e-3, 64.0)
    def incell(px_, py_):
        return AND(ge(px_ - L['lcx0']), gt(L['lcx1'] - px_), ge(py_ - L['lcy0']), gt(L['lcy1'] - py_))
    # all four box corners, computed without sign flags (a flag is 1 only to ~1e-5, and times 16 that is too coarse);
    # the trailing corner on both axes is not traced, so it is masked out of the minimum instead
    fr = []; crs = []
    for ox, oy in ((1, 1), (-1, 1), (1, -1), (-1, -1)):
        sC = sP + R * (oy * dx - ox * dy)
        cx_, cy_ = X + R * ox, Y + R * oy
        near = OR(incell(cx_, cy_), incell(cx_ + mx, cy_ + my))
        b0, b1 = ge(sC), ge(sC + nm)
        trail = AND(fx if ox < 0 else 1.0 - fx, fy if oy < 0 else 1.0 - fy)
        cr = AND(OR(AND(b0, 1.0 - b1), AND(b1, 1.0 - b0)), near, 1.0 - trail)
        # min(x, 2) as 2 - relu(2 - x): x reaches ~1e7 for a far corner on a near-parallel line, where a pwl's two
        # huge gates round to garbage (ranges.py); silu's far negative side is exactly 0 instead
        # |sC| capped at 128 first (inv >= 1/64, so a capped corner still reads frac >= 2): uncapped, a standing player
        # (inv at its 1000 cap) put ~1e7 on line tokens, which swamped the ballast and opened their attention gates
        asC = c.relu(sC) + c.relu(-sC); asC = asC - c.relu(asC - 128.0)
        frac = 2.0 - c.relu(2.0 - c.mul(asC, inv))
        # frac = |sC| / |nm|: fp32 holds both to ~2e-4 absolute, so a crossing (|sC| < |nm|) is good to ~2e-4 / |nm|:
        # 0.05 once the move closes on the line by 4e-3 a tic; a closer-to-parallel graze can be off more (taken on
        # trust here; intervals cannot pair a small |nm| with a small |sC|)
        frac = c.assume(frac, 0.0, 2.0, err=0.05)
        fr.append(frac + 2.0 * (1.0 - cr)); crs.append(cr)
    mn = lambda a, b: c.assume(a - c.relu(a - b), 0.0, 4.0)                # fr in [0, 4]
    m01 = mn(fr[0], fr[1]); m23 = mn(fr[2], fr[3]); fmin = mn(m01, m23)
    c._lines_dbg = dict(inv=inv, anm=anm, fr0=fr[0], fr1=fr[1], fr2=fr[2], fr3=fr[3], fmin=fmin, sP=sP)
    tblk = OR(AND(1.0 - L['l2s'], 1.0 - bkP), AND(L['l2s'], cond2))
    hit = AND(tblk, OR(*crs), L['lw'])
    c._lines_dbg['hit'] = hit
    keysA.append(c.sel(hit, 3.0 - fmin + L['ltb'] * 1e-5))
    valsA.append([c.sel(L['lw'], fmin), dx, dy, L['lhor'], L['lver'], hit])
    flatA = [v for vs in valsA for v in vs]
    keysA = [c.on(L['lw'] + L['lthing'], k) for k in keysA]           # exactly 0 on every other token
    outA = c.attend(qa, [k + q for k, q in zip(keysA, qa)], flatA, (qa[0] + sum(qa[1:], lit(0.0))) * 50.0 - 25.0, beta=3e6)

    # ---- the slide (copies and the final token read the hit; the same expressions serve both)
    hv = outA[-6:]
    rd = c.attend([L['rdhit']], [qa[6]], hv, L['rdhit'] * 50.0 - 25.0, beta=1e3)
    hf, hdx, hdy, hhor, hver, hhit = rd
    f1p = c.relu(hf - FUDGE)
    d1x, d1y = c.mul(f1p, mx), c.mul(f1p, my)                           # up to the wall
    rem = c.pwl(1.0 - hf, [0.0, 1.0], [0.0, 1.0])
    trx, try_ = c.mul(rem, mx), c.mul(rem, my)
    p = c.mul(hdx, trx) + c.mul(hdy, try_)
    gen = 1.0 - hhor - hver
    stx = c.sel(hhor, trx) + c.sel(gen, c.mul(hdx, p)); sty = c.sel(hver, try_) + c.sel(gen, c.mul(hdy, p))
    keysB, valsB = [], []
    for ddx, ddy in ((d1x, d1y), (d1x + stx, d1y + sty), (d1x, d1y + sty), (d1x + stx, d1y)):
        kF, vF, kX, vX = test(ddx, ddy)
        keysB += [c.on(L['lcopy'], kF), c.on(L['lcopy'], kX)]; valsB += [vF, vX]
    flatB = [v for vs in valsB for v in vs]
    outB = c.attend(qb, [k + q for k, q in zip(keysB, qb)], flatB, (qb[0] + sum(qb[1:], lit(0.0))) * 50.0 - 25.0, beta=3e6)

    # ---- final: every query token copies its own answer into private channels; one equal-weight read collects them
    priv = []
    def split(out, vals):
        res, k = [], 0
        for vs in vals: res.append(out[k:k + len(vs)]); k += len(vs)
        return res
    oA = split(outA, valsA)
    for i, o in enumerate(oA): priv += [c.sel(qa[i], v) for v in o]
    oB = split(outB, valsB)
    for i, o in enumerate(oB): priv += [c.sel(qb[i], v) for v in o]
    isq = qa[0] + sum(qa[1:] + qb, lit(0.0))
    got = c.attend([qcs], [isq], priv, qcs * 50.0 - 25.0, beta=1e3, share=float(NA + NB))
    got = [g * float(NA + NB) for g in got]
    ans, k = [], 0
    for o in oA + oB: ans.append(got[k:k + len(o)]); k += len(o)
    hit_ = ans[6]
    if SECT:                                                            # the player's sector now: its live heights
        hd = [lit(1.0)] + [c.cstep(st['psid'] - 16 * k + 0.5, S=100) for k in range(1, SH)] + [lit(0.0)]
        hi_d = sum(hd[1:SH], lit(0.0)); lo_v = st['psid'] - hi_d * 16.0
        ld = [lit(1.0)] + [c.cstep(lo_v - k + 0.5, S=100) for k in range(1, 16)] + [lit(0.0)]
        dq = [hd[k] - hd[k + 1] for k in range(SH)] + [ld[k] - ld[k + 1] for k in range(16)]
        zk = [I('zh%d' % i) for i in range(SH)] + [I('zl%d' % i) for i in range(16)]
        st['psf'], st['psc'] = c.attend(dq, zk, [I('sf'), I('sc')], qcs * 50.0 - 25.0, beta=1e3)

    def outcome(F, X_):
        """Is the move allowed, its floor and the centre's sector (P_CheckPosition + P_TryMove's height rules)."""
        bot_, blk_, tch_, _ = F; fl_, cl_, cr_ = X_[:3]
        # flags read back through the averaging attention are 1 only to ~3e-5; sharpen them before they scale a height
        # (times 128 that was ~0.004 a tic, and the kept heights carried it from tic to tic)
        cr_, tch_ = c.cstep(cr_ - 0.5, S=100), c.cstep(tch_ - 0.5, S=100)
        sf = c.assume(st['psf'] + c.sel(cr_, fl_ - st['psf']), *HGT); sc = c.assume(st['psc'] + c.sel(cr_, cl_ - st['psc']), *HGT)
        flo = c.assume(sf + c.sel(tch_, c.relu(bot_ - sf)), *HGT)
        ok = AND(1.0 - blk_, ge(sc - flo - HT_, EH), ge(sc - pz - HT_, EH), ge(STEP - (flo - pz), EH))
        if SECT: return ok, flo, sf, sc, st['psid'] + c.sel(cr_, X_[3] - st['psid'])
        return ok, flo, sf, sc
    cands = [outcome(ans[2 * i], ans[2 * i + 1]) for i in range(3)] + \
            [outcome(ans[7 + 2 * i], ans[7 + 2 * i + 1]) for i in range(4)]
    (okF, *_), (okY, *_), (okX, *_), (okQ1, *_), (okS, *_), (okSy, *_), (okSx, *_) = cands
    moved = gt(hf - FUDGE)                                              # the approach move was made (and tested)
    q1ok = OR(1.0 - moved, okQ1)
    rpos = gt(1.0 - hf)
    byT = ans[0][3]                                                     # the full move was stopped by a thing
    wall = AND(1.0 - okF, 1.0 - byT)
    stair = AND(wall, OR(1.0 - hhit, 1.0 - q1ok))
    slide = AND(wall, hhit, q1ok)
    w = {}                                                              # outcome weights (exactly one is 1)
    w['F'] = okF
    # ZDoom against an actor: y alone (x speed dropped), else x alone (y speed dropped), else stop
    actor = AND(1.0 - okF, byT)
    w['TY'] = AND(actor, okY); w['TX'] = AND(actor, 1.0 - okY, okX); w['TP'] = AND(actor, 1.0 - okY, 1.0 - okX)
    w['Y'] = AND(stair, okY); w['X'] = AND(stair, 1.0 - okY, okX); w['P'] = AND(stair, 1.0 - okY, 1.0 - okX)
    s_on = AND(slide, rpos)
    w['Q1'] = AND(slide, 1.0 - rpos)
    w['S'] = AND(s_on, okS); w['Sy'] = AND(s_on, 1.0 - okS, okSy); w['Sx'] = AND(s_on, 1.0 - okS, 1.0 - okSy, okSx)
    w['Q1t'] = AND(s_on, 1.0 - okS, 1.0 - okSy, 1.0 - okSx)
    delta = {'F': (mx, my), 'Y': (lit(0.0), my), 'X': (mx, lit(0.0)), 'P': (lit(0.0), lit(0.0)),
             'Q1': (d1x, d1y), 'S': (d1x + stx, d1y + sty), 'Sy': (d1x, d1y + sty), 'Sx': (d1x + stx, d1y),
             'Q1t': (d1x, d1y), 'TY': (lit(0.0), my), 'TX': (mx, lit(0.0)), 'TP': (lit(0.0), lit(0.0))}
    # floor and sector where it ends up: staying put keeps the old ones; Q1 counts as moved only if the approach ran
    stay = (st['pfz'], st['psf'], st['psc']) + ((st['psid'],) if SECT else ())
    q1F = [c.sel(moved, a - b) + b for a, b in zip(cands[3][1:], stay)]
    where = {'F': cands[0][1:], 'Y': cands[1][1:], 'X': cands[2][1:], 'P': stay,
             'Q1': q1F, 'Q1t': q1F, 'S': cands[4][1:], 'Sy': cands[5][1:], 'Sx': cands[6][1:], 'TY': cands[1][1:],
             'TX': cands[2][1:], 'TP': stay}
    # the outcome weights are one-hot: each sum below is one of its terms (ranges.py cannot see that)
    nx_ = X + c.assume(sum((c.sel(w[k], delta[k][0]) for k in w), lit(0.0)), -64.0, 64.0)
    ny_ = Y + c.assume(sum((c.sel(w[k], delta[k][1]) for k in w), lit(0.0)), -64.0, 64.0)
    nfz, nsf, nsc = [c.assume(sum((c.sel(w[k], where[k][i]) for k in w), lit(0.0)), *HGT) for i in range(3)]
    if SECT: nsid = sum((c.sel(w[k], where[k][3]) for k in w), lit(0.0))
    # momentum: the slide keeps only the part along the wall (unless nothing was left to slide)
    t_on = AND(slide, rpos)
    nmx = mx + c.sel(t_on, stx - mx); nmy = my + c.sel(t_on, sty - my)
    nmx = c.sel(1.0 - OR(w['TY'], w['TP']), nmx); nmy = c.sel(1.0 - OR(w['TX'], w['TP']), nmy)
    # friction on the ground (after the move: old z against the new floor), or a stop when slow and no move pressed
    g2 = ge(nfz - pz, EH)
    still = AND(gt(STOP - nmx), gt(STOP + nmx), gt(STOP - nmy), gt(STOP + nmy), 1.0 - bt['bfw'], 1.0 - bt['bbk'],
                1.0 - bt['bsr'], 1.0 - bt['bsl'])
    keep = c.sel(g2, FRIC - 1.0) + 1.0                                  # 0.90625 on the ground, 1 in the air
    nmx = c.sel(1.0 - AND(g2, still), c.mul(keep, nmx)); nmy = c.sel(1.0 - AND(g2, still), c.mul(keep, nmy))
    # P_ZMovement: fall 2 the first tic off a ledge, then 1 more each tic; land on the floor
    z1 = pz + st['pvz']
    land = ge(nfz - z1, EH)
    nz = z1 + c.sel(land, nfz - z1)
    nvz = c.sel(1.0 - land, st['pvz'] - 1.0 - c.sel(gt(st['pvz'] + 0.5), lit(1.0)))
    vh = lit(VIEW)
    if GAME_:
        # P_DeathThink: the view sinks 1 a tic to 6 over the floor; the player turns 5 degrees a tic towards the killer
        # (kilx, kily), and when within 5 degrees faces it exactly (then the red fades: kface, read by the last token)
        dead = 1.0 - alive
        vh = c.sel(alive, lit(VIEW)) + c.sel(dead, c.relu(I('pvh') - 7.0) + 6.0)
        kdx, kdy = I('kilx') - X, I('kily') - Y
        crs = c.mul(ca, kdy) - c.mul(sa, kdx); dot = c.mul(ca, kdx) + c.mul(sa, kdy)
        ab_ = lambda a: c.relu(a) + c.relu(-a)
        adx, ady = ab_(kdx), ab_(kdy)
        inv = recip_(c, adx + ady - 0.5 * (adx - c.relu(adx - ady)) + 1.0, 1.0, 8192.0)   # 1 / P_AproxDistance, then
        ux, uy = c.mul(inv, kdx), c.mul(inv, kdy)                                        # two Newton steps to length 1
        for _ in range(2):
            k_ = 1.5 - 0.5 * (c.mul(ux, ux) + c.mul(uy, uy)); ux, uy = c.mul(k_, ux), c.mul(k_, uy)
        T5 = np.tan(np.radians(5.0))
        near5 = AND(gt(dot), gt(T5 * dot - ab_(crs)))
        left = ge(crs)
        c5, s5 = np.cos(np.radians(5.0)), np.sin(np.radians(5.0))
        sg = 2.0 * left - 1.0
        rca = c5 * ca - s5 * c.mul(sg, sa); rsa = c5 * sa + s5 * c.mul(sg, ca)
        dca = c.sel(near5, ux) + c.sel(1.0 - near5, rca); dsa = c.sel(near5, uy) + c.sel(1.0 - near5, rsa)
        ca2 = c.sel(alive, ca2) + c.sel(dead, dca); sa2 = c.sel(alive, sa2) + c.sel(dead, dsa)
        c.output('dbg_kface', c.on(qcs, near5))
        c.output('npvh', vh)
    # a teleport (P_Teleport): the move that crossed one goes to its destination instead: there, on its floor, facing
    # its way, momentum 0 (no reaction time here: Doom freezes the player 18 tics); fog not drawn; its sound
    # (found as the world's walk-over lines are: last tic's step O -> P crossed it from its front, so the player arrives a
    # tic after Doom's; read the way the sector decisions read their walked lines, which works where reading it with
    # this tic's crossed line came out 0)
    OX_, OY_ = I('opx') * SC, I('opy') * SC
    sO_ = pmul(OY_ - L['lay'], L['ldx']) - pmul(OX_ - L['lax'], L['ldy']); sP_ = pmul(Y - L['lay'], L['ldx']) - pmul(X - L['lax'], L['ldy'])
    eA = ge(pmul(L['lay'] - OY_, X - OX_) - pmul(L['lax'] - OX_, Y - OY_)); eB = ge(pmul(L['lby'] - OY_, X - OX_) - pmul(L['lbx'] - OX_, Y - OY_))
    wt = AND(1.0 - ge(sO_), ge(sP_), OR(AND(eA, 1.0 - eB), AND(eB, 1.0 - eA)), I('ltel'), 1.0 - I('ptel'), L['lcopy'])
    tv = c.attend([lit(1.0)], [c.on(L['lcopy'], wt) * 2.0 + qcs], [c.on(L['lcopy'], wt)] + [c.on(L['lcopy'], c.sel(wt, I(k)))
                  for k in ('ltx', 'lty', 'ltz', 'ltc', 'ltsid', 'ltca', 'ltsa')], qcs * 50.0 - 25.0, beta=1e3)
    tel = c.cstep(tv[0] - 0.5, S=100); TX_, TY_, TZ_, TC_, TS_, TCA, TSA = tv[1:]
    nx_ = nx_ + c.sel(tel, TX_ - nx_); ny_ = ny_ + c.sel(tel, TY_ - ny_)
    nz = nz + c.sel(tel, TZ_ - nz); nvz = c.sel(1.0 - tel, nvz); nfz = nfz + c.sel(tel, TZ_ - nfz)
    nsf = nsf + c.sel(tel, TZ_ - nsf); nsc = nsc + c.sel(tel, TC_ - nsc)
    if SECT: nsid = nsid + c.sel(tel, TS_ - nsid)
    nmx, nmy = c.sel(1.0 - tel, nmx), c.sel(1.0 - tel, nmy)
    ca2 = ca2 + c.sel(tel, TCA - ca2); sa2 = sa2 + c.sel(tel, TSA - sa2)
    c.output('ntel', tel)                                               # (next tic: no walk-over test across the jump)
    c.output('dbg_telF', tv[0]); c.output('dbg_tv0', tv[1]); c.output('dbg_crF', tv[2])
    import thinker as thk_
    c.output('ntsnd', c.sel(tel, lit(thk_.SND['telept'])))
    outs = dict(npx=nx_ / SC, npy=ny_ / SC, ne=(nz + vh) / SC, nca=ca2, nsa=sa2, nmvx=nmx, nmvy=nmy, npz=nz, npvz=nvz,
                npfz=nfz, npsf=nsf, npsc=nsc, npth=th1)
    if SECT: outs['npsid'] = nsid
    for k, v in outs.items(): c.output(k, v)
    dbg = dict(hf=hf, hhit=hhit, hdx=hdx, hdy=hdy, okF=okF, okY=okY, okX=okX, okQ1=okQ1, okS=okS, okSy=okSy, okSx=okSx,
               moved=moved, rpos=rpos, stx=stx, sty=sty)
    for k, v in dbg.items(): c.output('dbg_' + k, v)
    return outs


# ------------------------------------------------------------------ data
def line_data(mp, ml, bmap_w=None, mapname='E1M1'):
    """Static per-line inputs (map units)."""
    import move_ref as mr
    m = mr.Map(mp, ml)
    if bmap_w is not None: m.blockmap(bmap_w, mapname)
    ln = np.hypot(*m.E.T); d = m.E / ln[:, None]
    top, bot = mr.opening(m)
    two = m.twosided
    v = dict(lax=m.A[:, 0], lay=m.A[:, 1], lbx=m.B[:, 0], lby=m.B[:, 1], ldx=d[:, 0], ldy=d[:, 1],
             lr=R * (np.abs(d[:, 0]) + np.abs(d[:, 1])), lx0=m.lo[:, 0], lx1=m.hi[:, 0], ly0=m.lo[:, 1], ly1=m.hi[:, 1],
             lcx0=m.c0[:, 0], lcx1=m.c1[:, 0], lcy0=m.c0[:, 1], lcy1=m.c1[:, 1], l2s=two * 1.0,
             lblk=(m.flags & 1) * 1.0, lbm=((m.flags & 2) > 0) * 1.0, ltop=np.where(two, top, 0.0), lbot=np.where(two, bot, 0.0),
             lff=m.ff, lfc=m.fc, lbf=np.where(two, m.bf, m.ff), lbc=np.where(two, m.bc, m.fc),
             llen=ln, lhor=(m.E[:, 1] == 0) * 1.0, lver=(m.E[:, 0] == 0) * 1.0, lw=np.ones(m.NL), ltb=np.arange(m.NL) % 8 * 1.0)
    return v


def thing_data(things):
    """Static inputs for solid things: rows of (x, y, radius)."""
    t = np.asarray(things, float).reshape(-1, 3)
    return dict(lax=t[:, 0], lay=t[:, 1], lthing=np.ones(len(t)), ltr=t[:, 2] + R)


def state_inputs(s):
    """Reference state (move_ref dict) -> this stage's state channels."""
    return dict(px=s['x'] / SC, py=s['y'] / SC, e=(s['z'] + VIEW) / SC, ca=np.cos(s['ang']), sa=np.sin(s['ang']),
                mvx=s['mx'], mvy=s['my'], pz=s['z'], pvz=s['mz'], pfz=s['floorz'], psf=s['sf'], psc=s['sc'], pth=s['th'])


def button_inputs(fwd, side, turn, mouse=0.0):
    """mouse: the turn from the mouse this tic, radians (left positive)."""
    return dict(bfw=float(fwd == 1), bbk=float(fwd == -1), bsr=float(side == 1), bsl=float(side == -1),
                btl=float(turn == 1), btr=float(turn == -1), bmc=float(np.cos(mouse)), bms=float(np.sin(mouse)))
