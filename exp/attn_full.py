"""2.5D visibility as one compiled program in a stock Qwen3_5TextModel; the map is tokens, nothing is precomputed.

Inputs per token: the camera (every token), plus
  wall:   its endpoints, unit normal, heights, one-sided flag, id (one-hot and base-16 digits)  -- the "map prompt"
  column: its thermometer code and its u                                                      -- like a position
  pixel:  its column one-hot and its v                                                        -- like a position
Program:
  walls:   per frame, which columns the segment covers and the score 1 + inverse depth / 64 in each of them,
           the side the camera is on, and the height thresholds as coefficients of u.
  columns: K peels; each attends to the nearest crossed wall not yet on the checklist, then evaluates thresholds.
  pixels:  read their column's list, test each slot, take the first slot that stops the ray.
"""
import sys, os, time, numpy as np, torch
sys.path.insert(0, '.'); sys.path.insert(0, 'exp')
from compiler import Circuit, lit, E, B as BALL
from stock import build_attn
from wad import Wad
from world import Level
from scene import camera_inputs
from truth25 import MapLines, BIG
from texdata import NF, MAXP, TS                           # TS: stored texture size (texels a side)
import control as ct
import thinker as thk

SC = 4096.0
# Texture coordinates are sampled half a texel on: round to the nearest texel instead of Doom's floor. Doom's geometry is
# whole numbers, so hits land exactly on texel edges all the time, and every texel decision (the 64 wrap's seam, the
# 8-row block, the row) has its boundary there: with this shift those values sit mid-texel, half a texel from any
# boundary (fp32 errors are ~0.02). The cost: textures shift by half a texel. (It was + 1/100: within fp32's error,
# so seam ties still fetched a column from mid-texture: "panel gaps".)
from texdata import HALF                                    # (posts are built with the same shift)
W, HT, K = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
KS = int(__import__("os").environ.get("KS", 8))                    # sprite list entries per column
KG = int(__import__("os").environ.get("KG", 4))                    # grate list entries per column (see-through middles)
WG = int(__import__("os").environ.get("WG", 1))                    # wall-list groups, peeled side by side (WG=6: see NOTES)
KP = -(-K // WG)                                                    # entries per group: K slots in all, rounded up
NSPAN = WG * (2 * KP + 1)                                           # span tokens per column: per group, each entry from below
                                                                    # and from above, and the run nothing stops
NPOST = (KS + KG) * MAXP + 1                                        # post tokens per column (see-through runs) and one 'nothing'
RB = int(__import__("os").environ.get("RB", 8))                    # texel rows per texture token (a block of a column)
NBLK = TS // RB
LAM = 20.0
wad = 'wad_in/freedoom-0.13.0/freedoom1.wad'
MAP = os.environ.get('MAP', 'E1M1')                            # the level (MAP=E1M2 ...: not yet playable, see NOTES)
mp = Wad(wad).map(MAP); lv = Level(wad, MAP); ml = MapLines(mp); NL = ml.NL
# sector ids are two digits, id // 16 (SH values: 16, more on a level with over 256 sectors: E1M2 380, E1M7 699) and
# id % 16, each a one-hot (the sector tokens' keys zh/zl; walls' qrh/qrl, qlh/qll; the sector decisions' dzh/dzl)
SH = max(16, -(-len(mp['S']) // 16)); ct.SH = SH
ucol = [float(z) for z in camera_inputs(0, 0, 0, 0.0, W, 1)['u']]


def _compile_vis(tex=False, control=False):
    c = Circuit()
    I = c.input
    # Doom's colormaps: level = startmap - distance term, clamped to 0..31; level l is about 1 - l/32 as bright
    # (times 0.95: ViZDoom's ZDoom renderer reads ~5% darker than this in matching views)
    doom_light = lambda sm, dl: 0.95 - (c.relu(sm - dl) - c.relu(sm - dl - 31.0)) * (0.95 / 32.0)
    # ---- the player token holds the camera (and movement's state and buttons); every later token reads it once
    isply = I('isply')
    hud = tex and control                                      # the game: status bar and weapon
    names = ['px', 'py', 'e', 'ca', 'sa'] + (ct.STATE + ct.BUTTONS if control else []) + (HUD + list(GAME) if hud else [])
    if control and tex: names += ['psid', 'opx', 'opy', 'buse']           # (world state: doors and lifts)
    for n, r_ in (GAME.items() if hud else []): c.input(n, r_)
    raw = [ct.inp(c, n) for n in names]
    # (rdply: the tokens that use it; texture, period and sector tokens skip the read)
    c.shared = dict(zip(names, c.attend([lit(1.0)], [isply], raw, I('rdply') * 50.0 - 25.0, beta=1e3)))
    px, py, e, ca, sa = (c.shared[n] for n in ('px', 'py', 'e', 'ca', 'sa'))
    iscol, ispix = I('iscol'), I('ispix')
    # ---- wall data (the map, as a prompt)
    ax, ay, bx, by, nx, ny, cw = I('ax'), I('ay'), I('bx'), I('by'), I('nx'), I('ny'), I('cw')
    os = I('os')
    if tex:
        # ---- sector tokens (world state, before the player): floor, ceiling, light level (Doom's light >> 4), floor
        # and ceiling flats. Walls, sprites and movement's line copies read their two sectors by id (two base-16 digits)
        # and compute every height-, light- and flat-dependent field from them, so editing a sector token changes the
        # world: renderer and collision alike.
        zkey = [I('zh%d' % i) for i in range(SH)] + [I('zl%d' % i) for i in range(16)]
        svals = [I('sf'), I('sc'), I('slev'), I('sft'), I('sct')]
        issq = I('issq')
        rdsec = lambda pf: c.attend([I('%sh%d' % (pf, i)) for i in range(SH)] + [I('%sl%d' % (pf, i)) for i in range(16)],
                                    zkey, svals, issq * 50.0 - 25.0, beta=1e3)
        SR, SL = rdsec('qr'), rdsec('ql')                      # right (front) and left sector, map units
        mf = SR[0] + c.relu(SL[0] - SR[0]); mc = SR[1] - c.relu(SR[1] - SL[1])   # the opening: max floor, min ceiling
        fR, cR, fL, cL = SR[0] / SC, SR[1] / SC, SL[0] / SC, SL[1] / SC
        lo, hi = c.on(1.0 - os, mf / SC), c.on(1.0 - os, mc / SC)
        if control: c.shared.update(lff=SR[0], lfc=SR[1], lbf=SL[0], lbc=SL[1], ltop=mc, lbot=mf)
    else:
        lo, hi, fR, cR, fL, cL = I('lo'), I('hi'), I('fR'), I('cR'), I('fL'), I('cL')
    NW = nwalls(tex)                                           # walls, then sprites (walls that face the camera)
    dig = [I('dig%d' % i) for i in range(3)]
    tb = I('tb')                                               # tiny per-wall tie-breaker
    if tex:
        ex, ey = I('ex'), I('ey')                              # unit direction A -> B
        sR = [I('sR%d' % i) for i in range(NF)]; sL = [I('sL%d' % i) for i in range(NF)]   # texture alignment per side
        SKY = float(tex_data()[6])
        # ---- monsters (state tokens): Doom's rotation image (from the angle between the monster's facing and the line
        # from the camera) and the walk frame (from its tic counter) pick the sprite image; its texture id, size,
        # offsets and mirroring come from texdata's table. Monster tokens carry zeros where these go, so the image
        # fields below are added on; every other token's are exactly 0 (gated by ismon).
        ismon, mca, msa = I('ismon'), I('mca'), I('msa')
        MON = tex_data()[9]; mon_f, mon_dep, mon_off = {}, {}, (lit(0.0), lit(0.0))
        if MON:
            # ---- the movers' thinkers (exp/thinker.py; monsters and their fireballs): Doom's state table row and
            # tics left, one tic on; the state picks the frame shown. Imps: A_Look (entering a stand row) wakes it
            # when the player is within MWAKE on both axes (a stand-in for sight and sound); A_Chase (entering a walk
            # row) steps (monster_stage) or, when its movecount is out and it sees the player, attacks (Doom's A_Chase +
            # P_CheckMissileRange): within melee range always, else when P_Random() >= min(200, distance - 64). Waking
            # (A_Look): it sees the player in its front half (or within melee range), or hears a shot within MWAKE on
            # both axes. Sight comes from last tic's line test (monster_stage, msee); A_TroopAttack
            # scratches or throws a fireball (monster_stage). A fireball flies while in its flying rows.
            mst, mtics = c.input('mst', (0.0, float(len(thk.STATES) - 1))), c.input('mtics', (-1.0, 10.0))
            isball = ct.inp(c, 'isball'); isimp = ismon - isball
            mone = [ct.inp(c, 'mone%d' % m) for m in range(nmovers())]
            dxp, dyp = (px - ax) * SC, (py - ay) * SC
            near = c.cstep(sum((c.step(c.clamp1((MWAKE - d) * 0.01), S=1e3) for d in (dxp, -dxp, dyp, -dyp)), lit(0.0)) - 3.5, S=100)
            adx, ady = c.relu(dxp) + c.relu(-dxp), c.relu(dyp) + c.relu(-dyp)
            dist = adx + ady - 0.5 * (adx - c.relu(adx - ady))         # P_AproxDistance
            melee = c.cstep(MELEE - dist, S=100)
            mi = sum((mone[m] * float(m) for m in range(1, len(mone))), lit(0.0))
            ri = ct.inp(c, 'prnd') + 20.0 + mi; ri = ri - 256.0 * c.cstep(ri - 255.5, S=100)
            rr = thk.read(c, 'rnd', ri, ismon, ['v', 'v15'])
            # per mover its type's constants (mobjinfo), as sums of its one-hot: exact, no work
            MT = mover_types()
            per = lambda f: sum((mone[m] * float(f(thk.MOBJ[MT[m]])) for m in range(len(MT)) if MT[m] != thk.BALL), lit(0.0))
            sid = lambda k: (lambda i: thk.SID[i[k]] if i[k] else 0.0)
            # P_CheckMissileRange: distance - 64, and 128 more for a type without a melee attack (it fires from further)
            dd = c.relu(dist - per(lambda i: 64.0 if i['melee'] else 192.0)); dd = dd - c.relu(dd - 200.0)
            mcnt = ct.inp(c, 'mcnt'); out_ = c.cstep(0.5 - mcnt, S=100)       # movecount ran out
            A_ = {}
            # last tic's sight of the player (monster_stage's line copies; copied back as msee)
            msee = ct.inp(c, 'msee')
            front = c.cstep(c.mul(mca, dxp) + c.mul(msa, dyp), S=100)   # in its front half (A_Look's 180 degrees)
            heard = c.cstep(near + ct.inp(c, 'xlight') - 1.5, S=100)    # a shot nearby (P_NoiseAlert, roughly)
            heard = c.cstep(heard - ct.inp(c, 'mdeaf') + msee - 0.5, S=100)   # (an ambush monster: only with sight)
            wakes = c.cstep(c.cstep(msee + c.cstep(front + melee - 0.5, S=100) - 1.5, S=100) + heard - 0.5, S=100)
            # a dead player is no target: A_Look (P_LookForPlayers) skips it, A_Chase goes back to the spawn state
            palive = c.cstep(c.shared['hp'] - 0.5, S=100) if 'hp' in c.shared else lit(1.0)
            def jumps(T):
                ch_ = thk.action(c, T['act'], 'chase')
                A_['chase'] = c.cstep(ch_ + palive - 1.5, S=100)
                # A_Chase: a melee attack whenever in range and in sight; else a missile (or hitscan) attack when the
                # movecount is out, in sight, and P_Random() >= the distance term
                mel = c.cstep(A_['chase'] + per(lambda i: i['melee'] is not None) + melee + msee - 3.5, S=100)
                mis = c.cstep(A_['chase'] + per(lambda i: i['missile'] is not None) + out_ + msee +
                              c.cstep(rr['v'] - dd + 1e-3, S=100) - 4.5, S=100)
                A_['att'] = c.cstep(mel + mis - 0.5, S=100)
                arow = c.sel(mel, per(sid('melee'))) + c.sel(c.cstep(mis - mel - 0.5, S=100), per(sid('missile')))
                A_['wake'] = c.cstep(thk.action(c, T['act'], 'look') + wakes + isimp + palive - 3.5, S=100)
                return [(A_['wake'], per(sid('see'))),
                        (A_['att'], arow),
                        (c.cstep(ch_ + isimp - palive - 1.5, S=100), per(sid('spawn')))]
            T = thk.step(c, ismon, mst, mtics, jumps)
            if not control: c.output('nmst', T['st']); c.output('nmtics', T['tics'])   # (else: damage first, monster_stage)
            chase = c.cstep(A_['chase'] - A_['att'] - 0.5, S=100)    # a step (not an attack)
            # aim (A_FaceTarget, A_TroopAttack): the unit vector to the player: divided by Doom's approximate distance
            # (within 8%; control.recip_: ramps that never cancel big terms), then two Newton steps to length 1
            inv = ct.recip_(c, dist, 16.0, 4096.0)
            ux, uy = c.mul(inv, dxp), c.mul(inv, dyp)
            for _ in range(2):
                k_ = 1.5 - 0.5 * (c.mul(ux, ux) + c.mul(uy, uy)); ux, uy = c.mul(k_, ux), c.mul(k_, uy)
            fly = sum((c.cstep(mst - thk.SID[n_] + 0.5, S=100) - c.cstep(mst - thk.SID[n_] - 0.5, S=100) for n_ in ('BAL1', 'BAL2')), lit(0.0))
            ac_ = {n_: thk.action(c, T['act'], n_) for n_ in ('troopattack', 'posattack', 'sposattack', 'sargattack')}
            c.mon = dict(chase=chase, st=T['st'], tics=T['tics'], troop=ac_['troopattack'], pos=ac_['posattack'],
                         spos=ac_['sposattack'], sarg=ac_['sargattack'], atk=sum(ac_.values(), lit(0.0)),
                         face=c.cstep(thk.action(c, T['act'], 'facetarget') + sum(ac_.values(), lit(0.0)) - 0.5, S=100),
                         melee=melee, ux=ux, uy=uy, fly=fly, isball=isball, mone=mone, wake=A_['wake'])
            dx, dy = ax - px, ay - py                          # camera -> monster (a sprite's position is its ax, ay)
            wx = c.mul(dx, mca) + c.mul(dy, msa); wy = c.mul(dy, mca) - c.mul(dx, msa)   # in the monster's frame
            # Doom: rotation = (angle - facing + 202.5 deg) / 45, rounded down, mod 8 (0: facing the camera). Turn by
            # 202.5 deg (constants) and read the octant from three signs: y >= 0, x >= 0, |y| >= |x|.
            cr, sr_ = np.cos(np.radians(202.5)), np.sin(np.radians(202.5))
            X, Y = cr * wx - sr_ * wy, sr_ * wx + cr * wy
            bA, bB = c.cstep(Y), c.cstep(X)
            bC = c.cstep(c.relu(Y) + c.relu(-Y) - c.relu(X) - c.relu(-X))
            octs = [(1, 1, 0), (1, 1, 1), (1, 0, 1), (1, 0, 0), (0, 0, 0), (0, 0, 1), (0, 1, 1), (0, 1, 0)]
            ro = [c.cstep(sum((b if want else 1.0 - b) for b, want in zip((bA, bB, bC), o)) - 2.5, S=100) for o in octs]
            # the image: row frame * 8 + rotation of the sprite table (spr_rows: texture id, size, offsets, mirroring
            # as the fields below need them), the frame from the state (A = 0)
            rot = sum((ro[k] * float(k) for k in range(1, 8)), lit(0.0))
            g = thk.read(c, 'spr', ct.inp(c, 'msb') + T['frm'] * 8.0 + rot, ismon)   # msb: the type's first row
            g = {k: c.on(ismon, v_) for k, v_ in g.items()}         # exactly 0 on every other token
            mon_f = {17: g['tid'], 20: g['sw'], 21: g['sh'], 8: g['fl8'], 9: g['fl9'], 22: g['pres'],
                     13: c.on(isimp, c.cstep(ct.inp(c, 'mhp') - 0.5, S=100))}   # shootable (Doom's MF_SHOOTABLE): a live imp
            mon_dep = {'k18': g['k18'] + c.on(ismon, ct.inp(c, 'mz')), 'k19': g['k19']}   # (its bottom: mz, its own)
            mon_off = (g['aoff'], g['boff'])                   # sprite ends
            if control and hud:                                # the shot's effects (fx_stage): picture row fxr, bottom fz
                isfx = ct.inp(c, 'isfx')
                gx = {k: c.on(isfx, v_) for k, v_ in thk.read(c, 'spr', ct.inp(c, 'fxr'), isfx).items()}
                for f_, k in ((17, 'tid'), (20, 'sw'), (21, 'sh'), (8, 'fl8'), (9, 'fl9'), (22, 'pres')): mon_f[f_] = mon_f[f_] + gx[k]
                mon_dep['k18'] = mon_dep['k18'] + gx['k18'] + c.on(isfx, ct.inp(c, 'fz')); mon_dep['k19'] = mon_dep['k19'] + gx['k19']
                mon_off = (mon_off[0] + gx['aoff'], mon_off[1] + gx['boff'])

        if control:                                            # a drop: drawn at its monster's floor, once it is dead
            isdrop = ct.inp(c, 'isdrop')
            mon_dep['k18'] = mon_dep.get('k18', 0.0) + c.on(isdrop, ct.inp(c, 'mz'))
            dalive = c.on(isdrop, c.cstep(ct.inp(c, 'dhp') - 0.5, S=100))
        def from_sectors(own, bk, pf):
            """The side's sector-dependent fields (texdata's dep: constants and 0/1 coefficients)."""
            D = lambda k: I(pf + k) + mon_dep.get(k, 0.0); on = c.on
            f_, c_, lev, ft, ct_ = own; bf, bc = bk
            out = {1: D('k1') + on(D('a1'), f_) + on(D('b1'), c_) + on(D('d1'), bf),      # texture pegging
                   5: D('k5') + on(D('a5'), f_) + on(D('b5'), c_) + on(D('e5'), bc), 10: ft, 11: ct_}
            if hud: lev = lev + c.shared['xlight']                                   # the muzzle flash lights the world
            n = lev + D('fake'); n = n - c.relu(n - 15.0) + c.relu(-n)                  # Doom: startmap = (15 - n) * 4
            out[12] = on(D('g12'), (15.0 - n) * 4.0); out[13] = on(D('g13'), (15.0 - lev) * 4.0)
            sky = c.cstep(ct_ - SKY + 0.5, S=100) - c.cstep(ct_ - SKY - 0.5, S=100)
            out[14] = c.sel(1.0 - sky, out[13])                                          # sky ceilings: fullbright
            out[15] = (f_ + on(D('m15'), mf - f_)) / SC; out[16] = (c_ + on(D('m16'), mc - c_)) / SC
            t18 = D('k18') + on(D('af18'), f_) + on(D('ac18'), c_) + on(D('amf18'), mf) + on(D('amc18'), mc)
            out[18], out[19] = t18 / SC, (t18 + D('k19')) / SC                          # see-through middle: top, bottom
            return out
        for i, v_ in from_sectors(SR, SL[:2], 'dR').items(): sR[i] = v_
        for i, v_ in from_sectors(SL, SR[:2], 'dL').items(): sL[i] = v_
        for i, v_ in mon_f.items(): sR[i] = sR[i] + v_; sL[i] = sL[i] + v_
        if control:                                            # a used switch shows its SW2 texture (front side)
            ct.inp(c, 'isswitch')                              # (the switches' wall tokens: the host writes swon)
            swon = ct.inp(c, 'swon'); sR[0] = sR[0] + c.on(swon, I('swd0')); sR[4] = sR[4] + c.on(swon, I('swd4'))
        if hud:                                                # a sprite's field 13 (a wall's light): shootable
            shoot = I('shoot'); sR[13] = sR[13] + shoot; sL[13] = sL[13] + shoot
            gone = ct.inp(c, 'gone'); sR[22] = sR[22] - gone; sL[22] = sL[22] - gone   # a pickup taken: not drawn
            if control: sR[22] = sR[22] - dalive; sL[22] = sL[22] - dalive              # (a drop: not before its monster dies)
        # A sprite turns with the camera: its ends are T + offset * (screen right), screen right = (sin, -cos), and
        # its normal points back at the camera. Walls have all of these coefficients zero.
        spr, aoff, boff, cwx, cwy = I('spr'), I('aoff') + mon_off[0], I('boff') + mon_off[1], I('cwx'), I('cwy')
        ax, ay = ax + c.mul(sa, aoff), ay - c.mul(ca, aoff); bx, by = bx + c.mul(sa, boff), by - c.mul(ca, boff)
        nx, ny = nx - c.mul(ca, spr), ny - c.mul(sa, spr)
        cw = cw + c.mul(ca, cwx) + c.mul(sa, cwy)
        ex, ey = ex + c.mul(sa, spr), ey - c.mul(ca, spr)
    else:
        colR = [I('cR%d' % i) for i in range(12)]; colL = [I('cL%d' % i) for i in range(12)]  # lower, upper, floor, ceiling
    wone = [I('w%d' % j) for j in range(NW)]
    # ---- column and pixel positions
    therm = [I('t%d' % i) for i in range(2 * W)]
    # the peels' query: this column as a one-hot (differences of its thermometer: t_d = [d <= x]) and a constant 1. The
    # keys hold each column's score directly, so the score is one product per key, not a sum over ~W thermometer ones
    # (the fused kernel loops over the query's non-zeros: the peels cost ~0.25 ms a step that way)
    colq = [therm[d] - therm[d + 1] for d in range(W - 1)] + [therm[W - 1], lit(1.0)] + [lit(0.0)] * (W - 1)
    u = I('u'); v = I('v')
    # which column a pixel is in: its index, matched by the table trick (score 2 i k - k^2: thinker.read), 4 channels
    # instead of W one-hots (the column tokens hold the keys)
    pxi = I('pxi', (0.0, float(W - 1)))
    cxd = [I('cxh%d' % i) for i in range((W + 15) // 16)] + [I('cxl%d' % i) for i in range(16)] if tex else []   # column digits
    ck = [I('ck1', (0.0, 2.0 * W)), I('ck2', (0.5 - W ** 2, 0.5)), I('ckpad', (0.0, 2.0 * W * W))]
    check = [I('chk%d' % j) for j in range(NL)]                 # starts at zero; peels tick walls off
    checkS = [I('chks%d' % j) for j in range(NW - NL)]          # the same for the sprite list
    if tex:
        sd_ = tex_data()[1]; SEEL = [j for j in range(NL) if sd_[0][j, 22] > 0 or sd_[1][j, 22] > 0]
        checkG = [I('chkg%d' % j) for j in range(len(SEEL))]      # ... and the grate list

    # ================= wall program (per frame)
    c.pool('walls')                                            # (channel reuse within this stage: compiler.pool)
    rAx, rAy, rBx, rBy = ax - px, ay - py, bx - px, by - py
    pA = c.mul(rAx, sa) - c.mul(rAy, ca); qA = c.mul(rAx, ca) + c.mul(rAy, sa)   # cross(A - P, d_u) = pA + u qA
    pB = c.mul(rBx, sa) - c.mul(rBy, ca); qB = c.mul(rBx, ca) + c.mul(rBy, sa)
    nf = c.mul(nx, ca) + c.mul(ny, sa); nl = c.mul(ny, ca) - c.mul(nx, sa)
    dist = cw - c.mul(nx, px) - c.mul(ny, py)                  # signed distance from the camera to the wall's line
    left = c.step(dist)                                        # camera on the line's left side
    ccw = left        # = B counter-clockwise from A seen from the camera: cross(A-P, B-P) = |AB| * dist, but dist
                      # stays well clear of the step's soft zone even for short walls, where the cross product does not
    ad = c.relu(dist) + c.relu(-dist)
    # A line through the eye (a step's edge the player stands on: |dist| ~ 0) is seen edge-on and draws nothing, as in
    # Doom; here its side test is a coin flip and its 1/dist garbage, so it claimed columns as the nearest wall (black
    # bands, warped textures beside them). Lines within 1 map unit cover no column.
    if tex:
        # ... but only beside the segment: within 1 unit of its line *and* between its ends. The line's distance alone
        # also dropped far walls seen nearly edge-on (their line passes close to the eye); a margin past the ends (it was
        # 8) dropped a pillar's other face when standing against its corner.
        a0 = c.mul(ex, px - ax) + c.mul(ey, py - ay)           # camera along the wall from A (scaled units)
        wlen = I('wlen') + boff - aoff                         # its length (sprites: their width, per rotation frame)
        beside = c.step(a0) - c.step(a0 - wlen)
        seen = 1.0 - c.sel(1.0 - c.step(ad - 1.0 / SC), beside)
    else: seen = c.step(ad - 1.0 / SC)
    # Back faces: a one-sided line seen from its left (its missing side: Doom's front is the right) is never drawn, as in
    # Doom. Behind the walls in front of it this did not matter, except in the column through a corner where it meets
    # a front-facing wall at the same depth: it could win there and draw its missing side (a full-height dotted column).
    seen = seen - c.sel(left, os)
    kn = np.geomspace(1 / SC, 2.0, 48); r = c.pwl(ad, kn, 1 / kn)
    for _ in range(2): r = c.mul(r, 2.0 - c.mul(ad, r))        # Newton steps for 1 / |dist|
    sr = c.mul(2.0 * left - 1.0, r)
    ia, ib = c.mul(nf, sr), c.mul(nl, sr)                      # inverse depth along column u: ia + u ib
    fx = []
    # Rays hitting a segment lie between its ends, seen counter-clockwise from the camera. Half-open, as in Doom and
    # GPU rasterisers: a wall owns the ray through its first end but not through its last, so walls meeting at a
    # corner never both claim (or both miss) the column through it.
    S_COV, EDGE = 1e6, 2e-6
    # A thing standing on a wall line ties with the wall exactly (seen square-on), and an exact tie blends the two list
    # entries into garbage. Sprites count as a hair nearer (2e-5 of score: ~0.002 map units up close), decisively.
    # Likewise a solid (one-sided) wall counts as a hair nearer than a two-sided line at the same depth (1e-5: still
    # behind a sprite on it): where they meet at a corner and the column runs through it, the corner's depth comes out
    # a hair different through each wall, and a two-sided line listed first let a sliver of the floor behind it show
    # below the corner (a thin line down the floor). Solid first, the column stops there.
    sbias = spr * 2e-5 + os * 1e-5 if tex else 0.0
    for x in range(W):
        cA, cB = pA + ucol[x] * qA, pB + ucol[x] * qB
        cov = c.cstep(c.cstep(cA + EDGE, S_COV) + c.cstep(-cB - EDGE, S_COV) + ccw + seen - 3.5, S=100) + \
              c.cstep(c.cstep(cB + EDGE, S_COV) + c.cstep(-cA - EDGE, S_COV) + (1.0 - ccw) + seen - 3.5, S=100)
        # the score is capped below the "taken" penalty LAM = 20 (inverse depth 1152: closer than ~3.6 map units all score
        # the same): a step edge 2 units away scored ~31, was picked again after it was taken (one wall twice in a list,
        # and the list ran out early: a far black spot). Dropping such close lines instead hid walls you stand next to.
        inv_x = ia + ucol[x] * ib
        fx.append(c.sel(cov, 1.0 + (inv_x - c.relu(inv_x - 1152.0)) / 64.0 + sbias))
    kx = fx                                                    # (column x's score; the tie-breaker: the constant dim)
    # exactly 0 on every other token (the engine skips only exact-zero keys; with the camera read through attention,
    # non-walls' keys came out ~1e-20 and every token became a peel candidate: 4 -> 45 ms a peel). Walls and sprites
    # are peeled into two lists, side by side in parallel heads: sprites no longer crowd walls out of theirs.
    isw = I('isw'); onlyw = isw - spr if tex else isw
    if tex: onlyw = onlyw - I('nopeel')                       # lines that draw nothing take no slot (invisible_lines)
    if hud and control:
        # ---- the shot's rays (Doom's P_LineAttack / PTR_ShootTraverse at the autoaim slope, below), off the renderer.
        # Each pellet's direction is a screen coordinate u (its spread, (P_Random() - P_Random()) << 18, from the same
        # random draws the shot token makes: the player token reads them, every wall and sprite reads them from it);
        # ray 7 is the accurate centre. Along each ray, a wall is a candidate where it blocks the bullet's height
        # (one-sided; or floors differ and the opening's bottom is above shootz = feet + 36; or ceilings differ and its
        # top is below), a thing where the ray crosses its box (radius across the ray), shootz is within its height,
        # it is shootable and within range (2048). The shot token takes the nearest candidate per ray (one hard pick
        # each): a thing is hit, a wall stops the bullet.
        cI = lambda n: ct.inp(c, n)
        RWp = thk.read(c, 'rndw', cI('prnd'), isply)
        dl_ = [(RWp['v_%d' % (3 * j + 1)] - RWp['v_%d' % (3 * j + 2)]) * (2.0 * np.pi / 16384.0) for j in range(7)]
        us_ = [d_ + c.mul(c.mul(d_, d_), d_) * (1.0 / 3.0) for d_ in dl_]   # u = tan(angle) to within 2 a^5 / 15 (< 1e-6)
        uw = c.attend([lit(1.0)], [isply], us_, isw * 50.0 - 25.0, beta=1e3)
        rays = list(uw) + [lit(0.0)]                          # (ray 7: u = 0)
        shootz = cI('pz') + 36.0
        fdiff = c.cstep(c.relu(SR[0] - SL[0]) + c.relu(SL[0] - SR[0]) - 0.5, S=100)
        cdiff = c.cstep(c.relu(SR[1] - SL[1]) + c.relu(SL[1] - SR[1]) - 0.5, S=100)
        # things: centre (the sprite token's own position), box, bottom (a monster's mz, else its sector floor), height
        tax, tay = E({c.inputs['ax']: 1.0}), E({c.inputs['ay']: 1.0})
        rx_, ry_ = tax - px, tay - py
        pT = c.mul(rx_, sa) - c.mul(ry_, ca); dT = c.mul(rx_, ca) + c.mul(ry_, sa)   # across and along the view
        reff = c.mul(c.relu(ca) + c.relu(-ca) + c.relu(sa) + c.relu(-sa), cI('thr') * (1.0 / SC))
        tz = SR[0] + c.on(ismon, cI('mz') - SR[0])
        inr = c.cstep(c.cstep(dT * SC - 1.0, S=100) + c.cstep(2048.0 - dT * SC, S=100) - 1.5, S=100)
        invT = ct.recip_(c, dT, 1.0 / SC, 4096.0 / SC)
        cap = lambda z: (z - c.relu(z - 1152.0)) / 64.0
        AND_ = lambda *f: c.cstep(sum(f[1:], f[0]) - (len(f) - 0.5), S=100)
        sgt = lambda a, S0=1e5: c.cstep(c.clamp1(a * S0), S=1e3)          # a > 0 (slopes, fine)

        def covr(r_):                                           # the ray at screen coordinate u = r_ crosses this wall
            mu = (lambda q_: r_ * q_) if isinstance(r_, float) else (lambda q_: c.mul(r_, q_))
            cA, cB = pA + mu(qA), pB + mu(qB)
            return c.cstep(c.cstep(cA + EDGE, S_COV) + c.cstep(-cB - EDGE, S_COV) + ccw + seen - 3.5, S=100) + \
                   c.cstep(c.cstep(cB + EDGE, S_COV) + c.cstep(-cA - EDGE, S_COV) + (1.0 - ccw) + seen - 3.5, S=100)
        tsh = c.cstep(spr + c.cstep(sR[13] - 0.5, S=100) - 1.5, S=100)   # a shootable thing
        def _ray_tokens():                                 # (its own scope: the wall program after it uses u, lo, hi)
            # ---- the ray tokens (after the walls: attention looks back only, so the walls cannot learn the slope, nor the
            # player token read the walls). NR = 12 tokens, one ray each: 0-2 Doom's autoaim tries (P_BulletSlope: along the
            # view, 5.625 degrees left, right), 3-9 the pellets, 10 the accurate centre, 11 pellet 0 again at slope 0 (melee).
            # Each wall and thing scores per ray where it can matter there: a wall the ray crosses that is one-sided or whose
            # floors or ceilings differ, a shootable thing whose box the ray crosses (Doom's diagonal: |offset| <= r (|dx| +
            # |dy|)); nearer scores higher (1 + inverse depth, capped below the taken penalty). Each ray token peels its KR
            # nearest such intercepts, as the columns peel walls, and walks them in order (below).
            AND_ = lambda *f: c.cstep(sum(f[1:], f[0]) - (len(f) - 0.5), S=100)
            NR, KR = 12, int(__import__('os').environ.get('RAYK', 12))
            TA = float(np.tan(np.pi / 32))
            ur = [lit(0.0), lit(TA), lit(-TA)] + list(uw) + [lit(0.0), uw[0]]
            matters = c.cstep(os + fdiff + cdiff - 0.5, S=100)
            keyR = []
            for r in range(NR):
                r_ = ur[r]; cv = {0: 0.0, 1: TA, 2: -TA, 10: 0.0}.get(r)
                mu = (lambda q_, v=cv: v * q_) if cv is not None else (lambda q_, r_=r_: c.mul(r_, q_))
                cA, cB = pA + mu(qA), pB + mu(qB)
                cov = c.cstep(c.cstep(cA + EDGE, S_COV) + c.cstep(-cB - EDGE, S_COV) + ccw + seen - 3.5, S=100) + \
                      c.cstep(c.cstep(cB + EDGE, S_COV) + c.cstep(-cA - EDGE, S_COV) + (1.0 - ccw) + seen - 3.5, S=100)
                relw = AND_(cov, onlyw, matters)
                xT = pT + mu(dT)                                   # the ray's offset from the thing's centre (x depth)
                box = c.cstep(c.cstep(reff - xT, S=1e4) + c.cstep(reff + xT, S=1e4) - 1.5, S=100)
                relt = AND_(tsh, box, inr)
                keyR.append(c.on(isw, c.sel(relw, 1.0 + cap(ia + mu(ib))) + c.sel(relt, 1.0 + cap(invT) + 2e-5)) + 0.5 * isply)
            keyR += [w * -LAM for w in wone]
            stop = c.cstep(os + c.cstep(mf - mc + 0.5, S=100) - 0.5, S=100)   # one-sided or closed
            payR = [c.on(isw, v_) for v_ in (lit(1.0), tsh, c.on(tsh, dig[0] * 256.0 + dig[1] * 16.0 + dig[2]), c.on(tsh, invT),
                                              c.on(tsh, dT), ia, ib, stop, fdiff, cdiff, mf, mc, c.on(tsh, tz), c.on(tsh, cI('thh')),
                                              c.on(tsh, ismon))]
            c.pool('rays')
            isray = I('isray'); rq = [I('rq%d' % r) for r in range(NR)]
            # their own 'taken' channels (NW of them): with the columns' (other tokens, the same channels) the compiler
            # orders every write to them, and the renderer's peels wait for the rays' (160x100: 74 -> 86 layers)
            # (on the walls' id channels: a ray's 'taken' mark for wall j lives on the ray tokens, wall j's id on the
            # walls; only the ray peels see both kinds. Saves NW channels: other levels have 2-4x the walls)
            chkR = [I('chkr%d' % j, alias='w%d' % j) for j in range(NW)]
            ents = []
            for k in range(KR):
                out = c.attend(rq + chkR, keyR, list(wone) + payR, isray * 50.0 - 25.0, beta=3e6 * np.sqrt(2.0),
                               into=chkR + [None] * len(payR))
                ents.append(out[len(wone):])
            # this token's ray: u (the pellets' from the player token's draws), shootz, distance factor sqrt(1 + u^2)
            upl = c.attend([lit(1.0)], [isply], list(us_), isray * 50.0 - 25.0, beta=1e3)
            u = rq[1] * TA - rq[2] * TA + sum((c.on(rq[3 + j], upl[j]) for j in range(7)), lit(0.0)) + c.on(rq[11], upl[0])
            sq = 1.0 + 0.5 * c.mul(u, u)
            szR = cI('pz') + 36.0
            slope_ = lambda inv_, h_: c.clamp1(c.mul(inv_, h_ - szR) * (1.0 / SC))   # (h - shootz) / view depth (x sq below)
            E_ = []
            for p_ in ents:
                pres, isth, tid, ivT, dTk, iak, ibk, stp, fd, cd, mfk, mck, tzk, thk_, imk = p_
                iw = c.relu(iak + c.mul(u, ibk))                   # a wall's inverse depth on this ray
                inv_ = c.sel(isth, ivT) + c.sel(1.0 - isth, iw)
                E_.append(dict(pres=c.cstep(pres - 0.5, S=100), th=c.cstep(isth - 0.5, S=100), tid=tid, d=dTk, inv=inv_, tz=tzk, im=imk,
                               stop=stp, fd=fd, cd=cd, lo=slope_(iw, mfk), hi=slope_(iw, mck), top=slope_(ivT, tzk + thk_), bot=slope_(ivT, tzk)))
            isq = 1.0 - 0.5 * c.mul(u, u)                         # 1 / sqrt(1 + u^2), |u| <= 0.1
            sl = lambda v_: c.mul(isq, v_)
            # ---- aim rays: Doom's window (+-100/160) narrowed by every line before the thing, in order; the first thing whose
            # [bottom, top] meets it, within 1024, is the target: slope = the middle of the overlap
            B_, T_ = lit(-0.625), lit(0.625); oks, sls = [], []
            for e_ in E_:
                wall = AND_(e_['pres'], 1.0 - e_['th'])
                lo = c.sel(wall, c.sel(e_['stop'], lit(2.0)) + c.sel(1.0 - e_['stop'], c.sel(e_['fd'], sl(e_['lo']) + 1.0) - 1.0) + 1.0) - 1.0
                hi = 1.0 - c.sel(wall, c.sel(e_['cd'], 1.0 - sl(e_['hi'])))
                top, bot = sl(e_['top']), sl(e_['bot'])
                near = c.cstep(e_['inv'] - 4.0 * 1.0, S=100)       # within 1024 (view depth: x sq ~ 1.005 at 5.6 degrees)
                ok = AND_(e_['pres'], e_['th'], near, c.cstep(c.clamp1((T_ - B_) * 1e5), S=1e3),
                          c.cstep(c.clamp1((top - B_) * 1e5 + 1e-2), S=1e3), c.cstep(c.clamp1((T_ - bot) * 1e5 + 1e-2), S=1e3))
                oks.append(ok); sls.append(0.5 * ((top - c.relu(top - T_)) + (bot + c.relu(B_ - bot))))
                B_ = B_ + c.relu(lo - B_); T_ = T_ - c.relu(T_ - hi)
            first = [oks[0]] + [AND_(*([1.0 - o for o in oks[:k]] + [oks[k]])) for k in range(1, KR)]
            fnd = c.cstep(sum(oks, lit(0.0)) - 0.5, S=100)
            aimR = sum((c.sel(f_, v_) for f_, v_ in zip(first, sls)), lit(0.0))
            # the shot rays read the three tries (earlier tokens) and take the first that found a target
            shotq = (isray - rq[0] - rq[1] - rq[2]) * 50.0 - 25.0   # (the shot rays: tokens 3-11, after the tries)
            tries = [c.attend([lit(1.0)], [rq[r]], [c.on(rq[r], fnd), c.on(rq[r], aimR)], shotq, beta=1e3, keyon=[rq[r]])
                     for r in range(3)]
            pk = [c.cstep(tries[0][0] - 0.5, S=100)]
            pk.append(AND_(1.0 - pk[0], c.cstep(tries[1][0] - 0.5, S=100)))
            pk.append(AND_(1.0 - pk[0], 1.0 - pk[1], c.cstep(tries[2][0] - 0.5, S=100)))
            sR_ = sum((c.sel(f_, t_[1]) for f_, t_ in zip(pk, tries)), lit(0.0))
            sR_ = sR_ - c.on(rq[11], sR_)                          # (the melee ray: slope 0)
            c.output('aimsl', c.on(isray, sR_))
            # ---- shot rays (P_LineAttack at that slope): the first intercept that takes the bullet: a one-sided line, or
            # (floors differ) an opening's bottom above the bullet, or (ceilings differ) its top below; a thing whose
            # [bottom, top] holds the slope. Its id (0: a wall) and depth.
            hits = []
            for e_ in E_:
                wall = AND_(e_['pres'], 1.0 - e_['th'])
                wb = c.cstep(e_['stop'] + c.sel(e_['fd'], c.cstep(c.clamp1((sl(e_['lo']) - sR_) * 1e5), S=1e3))
                             + c.sel(e_['cd'], c.cstep(c.clamp1((sR_ - sl(e_['hi'])) * 1e5), S=1e3)) - 0.5, S=100)
                tb = AND_(e_['pres'], e_['th'], c.cstep(c.clamp1((sl(e_['top']) - sR_) * 1e5 + 1e-2), S=1e3),
                          c.cstep(c.clamp1((sR_ - sl(e_['bot'])) * 1e5 + 1e-2), S=1e3))
                hits.append((c.cstep(AND_(wall, wb) + tb - 0.5, S=100), tb, e_))
            firstH = [hits[0][0]] + [AND_(*([1.0 - h_[0] for h_ in hits[:k]] + [hits[k][0]])) for k in range(1, KR)]
            hid = sum((c.sel(AND_(f_, h_[1]), h_[2]['tid']) for f_, h_ in zip(firstH, hits)), lit(0.0))
            hd = sum((c.sel(AND_(f_, h_[1]), h_[2]['d']) for f_, h_ in zip(firstH, hits)), lit(0.0))
            # the stop: 4 units before a line, 10 before a thing (along the ray), at the bullet's height there; blood
            # where it is a monster (barrels: a puff). hvd: its view depth (melee: within 64)
            fsel = lambda key_: sum((c.sel(f_, h_[2][key_]) for f_, h_ in zip(firstH, hits)), lit(0.0))
            ha = sum(firstH, lit(0.0)); hth = sum((c.sel(f_, h_[2]['th']) for f_, h_ in zip(firstH, hits)), lit(0.0))
            hb = sum((c.sel(f_, c.cstep(h_[2]['im'] - 0.5, S=100)) for f_, h_ in zip(firstH, hits)), lit(0.0))
            hinv = c.relu(fsel('inv')); hvd = 4096.0 * ct.recip_(c, hinv, 1.0, 65536.0)
            vd_ = c.relu(hvd - c.mul(isq, 4.0 + 6.0 * hth))
            dxr, dyr = c.shared['ca'] - c.mul(u, c.shared['sa']), c.shared['sa'] + c.mul(u, c.shared['ca'])
            hx = c.shared['px'] + c.mul(vd_, dxr) * (1.0 / SC); hy = c.shared['py'] + c.mul(vd_, dyr) * (1.0 / SC)
            hz = szR + c.mul(sR_, vd_ + 0.5 * c.mul(c.mul(u, u), vd_))
            c.rays = [dict(key=rq[r], id=c.on(rq[r], hid), d=c.on(rq[r], hd), keyon=[rq[r]],
                           fx=[c.on(rq[r], v_) for v_ in (ha, hb, hvd, hx, hy, hz, fsel('tz'))]) for r in range(3, NR)]
            c.pool('walls')
        _ray_tokens()
    key = [c.on(onlyw, k) for k in kx] + [c.on(onlyw, tb * 1e-5)] + [lit(0.0)] * (W - 1) + [w * -LAM for w in wone[:NL]]
    keyS = [c.on(spr, k) for k in kx] + [c.on(spr, tb * 1e-5)] + [lit(0.0)] * (W - 1) + [w * -LAM for w in wone[NL:]] if tex else None
    # A fallback for columns that run out of walls: the player token scores 1/2 in every column, below any covering wall
    # (>= 1). An empty peel then takes it decisively instead of a faint blend of every earlier token (garbage, and
    # slow: the engine adds the zero-score keys' share by a cumsum over all of them).
    key[W] = key[W] + 0.5 * isply
    wpen = [I('wng%d' % g) for g in range(WG)] if tex else []   # wall-list groups: -LAM where a line is not in group g
    if tex: keyS[W] = keyS[W] + 0.5 * isply
    if tex:
        # the grate list: lines with a see-through middle texture on either side, peeled into a short list of their own
        # (like the sprites), so the main list's entries test no posts: post tests per pixel no longer grow with K, and
        # a far grate needs no room in the main list
        issee = I('issee'); oneG = [wone[j] for j in SEEL]
        keyG = [c.on(issee, k) for k in kx] + [c.on(issee, tb * 1e-5)] + [lit(0.0)] * (W - 1) + [w * -LAM for w in oneG]
        keyG[W] = keyG[W] + 0.5 * isply
    ff = fR + c.mul(left, fL - fR); fc = cR + c.mul(left, cL - cR)
    def th(h, solid, low=False):
        a, b = c.mul(h - e, ia), c.mul(h - e, ib)
        if solid and tex:                                      # sprites never stop the ray: open from -BIG to BIG
            a, b = c.sel(1.0 - os - spr, a) + os * BIG + spr * (-BIG if low else BIG), c.sel(1.0 - os - spr, b)
        elif solid: a, b = c.sel(1.0 - os, a) + os * BIG, c.sel(1.0 - os, b)
        return [a, b]
    if tex:
        sfx = [c.sel(left, b_) + c.sel(1.0 - left, a_) for a_, b_ in zip(sR, sL)]  # the side facing the camera
        # floor / ceiling tests stop where this side's floor and ceiling visibly stop (missing textures: see texdata)
        payload = dig + th(lo, True, low=True) + th(hi, True) + th(sfx[15], False) + th(sfx[16], False) + [ia, ib]
        e0 = c.mul(ex, ca) + c.mul(ey, sa); e1 = c.mul(ey, ca) - c.mul(ex, sa)   # ray direction along the wall
        payload += [a0, e0, e1] + sfx + [ff, fc]
        # 1 / height of the floor and ceiling above or below the eye: a flat pixel's inverse depth is then |v| times it
        for h in (ff, fc):
            ah = c.pwl(c.relu(h - e) + c.relu(e - h), [1 / SC, 2.0], [1 / SC, 2.0])
            kh = np.geomspace(1 / SC, 2.0, 48); rh = c.pwl(ah, kh, 1 / kh)
            for _ in range(2): rh = c.mul(rh, 2.0 - c.mul(ah, rh))
            payload.append(rh)
        payload += th(sfx[18], False) + th(sfx[19], False)    # see-through layer: top and bottom
        # its length (walls: an input; sprites: their width, boff - aoff, per rotation frame for monsters): a hit is
        # clamped onto the entry it belongs to (last in the payload, so earlier indices stay put)
        payload.append(wlen); WLEN = len(payload) - 1
        # a sprite's centre T, as a screen column u (for Doom's sprite clipping, below): T = A - aoff * (screen right),
        # so cross(T - P, d_u) = pA - aoff + u qA, zero at u = (aoff - pA) / depth, and a sprite's ia is 1 / depth
        payload.append(c.mul(aoff - pA, ia)); UT = len(payload) - 1
        # a wall says it is one: an empty peel takes the fallback (the player token), whose entry is garbage and carries 0
        payload.append(isw); RW = len(payload) - 1
    else:
        payload = dig + th(lo, True) + th(hi, True) + th(ff, False) + th(fc, False) + [ia, ib]
        payload += [c.sel(left, a_) + c.sel(1.0 - left, b_) for a_, b_ in zip(colL, colR)]

    if tex:
        # wrap into one texture period: attend to the period token n nearest to t/64 - 1/2. The score
        # 2 (t/64) (n + .5) - (n + .5)^2 is -(t/64 - n - .5)^2 plus a term that is the same for every key.
        pk1, pk2, pn, pkp = I('pk1'), I('pk2'), I('pn'), I('pkpad')   # pkpad: every period key the same length
        QC = 100.0                                                 # a constant query part keeps |q| steady
        def wrap(t_, who=None):
            who = ispix if who is None else who
            # beta: at a seam (t a multiple of 64) two periods tie; at 1e5 the blend reached ~0.2 texels either side
            # and gave a column from mid-texture ("panel gaps"); 3e6 narrows it to ~0.01. The result is kept in its own
            # channel (small, 0..64): sharp steps on it stay exact in fp32.
            nn = c.attend([t_ / TS, lit(1.0), lit(QC), lit(0.0)], [pk1, pk2, lit(0.0), pkp], [pn], who * 50.0 - 25.0, beta=3e6)[0]
            return c.buf(t_ - nn * TS)
        # two sets of texture-column tokens with their own key channels: every texture (solid surfaces), and again only
        # the see-through ones (sprites, masked middles), so those fetches compare against far fewer keys
        NH = nhi()                                                 # values of the high digit (16: 256 ids)
        tkeys = {a: ([I('%sh%d' % (pf, i)) for i in range(NH)], [I('%sl%d' % (pf, i)) for i in range(16)],
                     I(pf + 'k1'), I(pf + 'k2'), I(pf + 'kpad')) for a, pf in ((False, 't'), (True, 's'))}
        txl = [I('tx%d' % i) for i in range(3 * RB)]; tal = [I('ta%d' % i) for i in range(RB)]   # one block's rows
        tbn = I('tbn')                                             # the block's number (an input is made once: I() makes a new channel per call)
        tblk = {a: [I('%sb%d' % (pf, i)) for i in range(NBLK)] for a, pf in ((False, 't'), (True, 's'))}
        tpo = [I('tp%d' % i) for i in range(2 * MAXP)]           # see-through columns: posts (start, end) x MAXP

        def onehots(tid):
            # texture id as two one-hots: tid // 16 (NH values) and tid % 16
            T = [lit(1.0)] + [c.cstep(tid - 16 * k + 0.5, S=100) for k in range(1, NH)] + [lit(0.0)]
            hi_d = sum(T[1:NH], lit(0.0)); lo_v = tid - hi_d * 16.0
            Lt = [lit(1.0)] + [c.cstep(lo_v - k + 0.5, S=100) for k in range(1, 16)] + [lit(0.0)]
            return [T[k] - T[k + 1] for k in range(NH)], [Lt[k] - Lt[k + 1] for k in range(16)]

        def column_of(tid, u_t, vals, alpha, who, oh_blk=None, oh=None):
            """The texture token nearest u_t of texture tid (and block oh_blk, a one-hot; None: any block, all of a
            column's blocks carry the same per-column values): its values vals (alpha: see-through textures only)."""
            oh_hi, oh_lo = onehots(tid) if oh is None else oh
            oh_blk = oh_blk or [lit(0.0)] * NBLK
            # fetch: texture match (both digits) and block, plus nearest column centre
            th_, tl_, tk1, tk2, tkp = tkeys[alpha]                # tkpad: equal key lengths
            return c.attend(oh_hi + oh_lo + oh_blk + [u_t, lit(1.0), lit(QC), lit(0.0)],
                            [z * 100.0 for z in th_ + tl_ + tblk[alpha]] + [tk1, tk2, lit(0.0), tkp],
                            vals, who * 50.0 - 25.0, beta=1e5)

        def fetch(tid, u_t, v_t, alpha=False, who=None, oh=None):
            # the block of RB rows holding row v_t is part of the lookup (a token per block), so only the row within
            # the block is picked here: RB - 1 steps instead of 63
            # (a block starts just after its boundary: v exactly on it, as whole-number status-bar coordinates are, keeps
            # the block below, whose last row is the row the step convention below keeps; never half of two blocks)
            # sharp (S 3e4 on the stored 0..64 coordinate): at S 1000 a pixel within ~0.001 of a block boundary blended
            # two blocks' one-hots and fetched garbage (white texels on dark walls)
            Bs = [lit(1.0)] + [c.cstep(v_t - RB * k - 0.005, S=3e4) for k in range(1, NBLK)] + [lit(0.0)]
            oh_blk = [Bs[k] - Bs[k + 1] for k in range(NBLK)]
            colv = column_of(tid, u_t, txl + (tal if alpha else []) + [tbn], alpha, ispix if who is None else who, oh_blk, oh)
            rows = [colv[3 * r:3 * r + 3] + ([colv[3 * RB + r]] if alpha else []) for r in range(RB)]
            # the row within the block the lookup picked (each token returns its block number): decided once. On an
            # exact tie (v on a block edge: 1 texel per pixel puts pixel centres there) the lookup takes one block and
            # the row follows it: the texel next to the edge on either side, never a row from neither block
            rr = v_t - RB * colv[-1]
            # pick the row as a running sum: row 0, plus each step "v >= r" times the change from row r-1 to r. A pixel
            # exactly on a row boundary (step = 0.5, which sel() maps to 0) keeps the row below instead of turning black.
            texel = list(rows[0])
            for r in range(1, RB):
                R = c.cstep(rr - r, S=3e4)
                for ch in range(len(texel)): texel[ch] = texel[ch] + c.sel(R, rows[r][ch] - rows[r - 1][ch])
            return texel

    # ================= columns: peel the nearest unlisted wall, K times
    c.pool('cols')
    def peel(n, key_, chk, ones):
        """n entries, nearest first: each attend takes the nearest unlisted token covering this column."""
        outs = []
        for k in range(n):
            # attention normalises the query (|colq| ~ sqrt(2), more as walls are taken): beta 3e6 per unit of score, or
            # near ties blend (score gaps of ~3e-5 at a few logits)
            out = c.attend(colq + chk, key_, ones + payload, iscol * 50.0 - 25.0, beta=3e6 * np.sqrt(2.0),
                           into=chk + [None] * len(payload))
            outs.append(out[len(ones):])
        return outs

    def hit(p):
        """Inverse depth (raw and clamped), depth, Doom texture u and distance light of an entry in this column."""
        inv = p[11] + c.mul(u, p[12])                                        # inverse depth here (map units / 4096)
        # depth = 1 / inverse depth. Clamp first: unused slots carry garbage (even negative) inverse depths, and an
        # unbounded Newton step on those grows to ~1e7 and swamps the ballast that fixes RMSNorm's scale.
        invc = c.pwl(inv, [0.2, 65536.0], [0.2, 65536.0])              # down to 1/16 map unit away
        kt = np.geomspace(0.2, 65536.0, 64); t = c.pwl(invc, kt, 1 / kt)
        for _ in range(2): t = c.mul(t, 2.0 - c.mul(invc, t))
        f_ = p[16:16 + NF]
        along = p[13] + c.mul(p[14] + c.mul(u, p[15]), t)                   # hit point, along the wall from A
        if tex:
            # onto the wall: the list already decided this entry covers the column, so its hit lies on it. At a far,
            # grazing corner the sum above cancels big numbers in fp32 and came out units off the end (a column of the
            # wrong texels); clamped, such a column shows the wall's edge texel.
            along = along - c.relu(along - p[WLEN]) + c.relu(-along)
        uw = f_[8] + c.mul(f_[9], along * SC)                               # Doom texture u (map units, both sides)
        # Doom's wall light: 1280 / distance is 0.3125 * inv, at most 23.5 levels (its light scale tops out at 47)
        dl = 0.3125 * invc - c.relu(0.3125 * invc - 23.5)
        return inv, invc, t, uw, dl

    def nearer_than(t_far, t_near):
        # a thing standing on a wall line counts as a hair (2e-5) nearer, as in the peel. The step must be sharp, so
        # clamp the difference first (clamp1: one op): a step fed ~64 * 1e6 rounds to garbage in fp32
        return c.cstep(c.clamp1((t_far - t_near + 2e-5) * 1e3), S=1e3)
    strictly = lambda t_far, t_near: c.cstep(c.clamp1((t_far - t_near - 2e-5) * 1e3), S=1e3)   # nearer by more than a hair
    SEE0 = float(tex_data()[4][0]) if tex else 0.0           # a see-through texture that exists

    def posts(tid, ut, top, invc, n, pres):
        """The texture column's first n posts as thresholds on v: a run from h0 to h1 below the top covers v from
        (top - h1 - e) inv up to (top - h0 - e) inv."""
        # entries without a see-through texture (tid 0) ask for a real one, whose posts their present = 0 discards:
        # every lookup then has an exact match (no near-miss blends, and the engine can bucket the keys by id)
        # (an absent entry's tid and u are leftovers: it asks for SEE0's first column exactly, else its id is between
        # ids and the engine cannot bucket the read: a 150k-key scan per column, ~0.9 ms)
        po = column_of(c.sel(pres, tid) + (1.0 - pres) * SEE0, c.sel(pres, ut) + (1.0 - pres) * 0.5, tpo[:2 * n], True, iscol)
        return [c.mul(invc, top - e - h / SC) for h in po]

    def peel_group(n, g):
        """The wall list's group g (lines j with j mod WG == g), n entries nearest first. Every group shares the walls'
        coverage keys; a line of another group carries -LAM in this group's penalty dimension (below the empty
        fallback's 1/2), and only this group's lines' 'taken' channels are in the query and running totals, so the
        groups peel in the same layers (the depth is n, not K)."""
        grp = [j for j in range(NL) if j % WG == g]
        q_ = colq + [check[j] if j % WG == g else lit(0.0) for j in range(NL)] + [lit(1.0 if h == g else 0.0) for h in range(WG)]
        outs = []
        for k in range(n):
            out = c.attend(q_, key + wpen, [wone[j] for j in grp] + payload, iscol * 50.0 - 25.0, beta=3e6 * np.sqrt(2.0),
                           into=[check[j] for j in grp] + [None] * len(payload))
            outs.append(out[len(grp):])
        return outs

    slots = []
    entries = [p for g in range(WG) for p in peel_group(KP, g)] if tex else peel(K, key, check, wone[:NL])
    for p in entries:
        thr = [p[3 + 2 * h] + c.mul(u, p[4 + 2 * h]) for h in range(4)]    # threshold on v in this column
        inv = p[11] + c.mul(u, p[12])
        shade = c.pwl(inv, [0.0, 2.0, 5.0, 10.0, 20.0, 40.0], [0.35, 0.5, 0.68, 0.85, 1.0, 1.0])  # light fades with distance
        if tex:
            f_ = p[16:16 + NF]; q = p[16 + NF:]                             # q: ff, fc, 1/dh x2, see-through thr x4
            inv, invc, t, uw, dl = hit(p)
            sthr = [q[4 + 2 * h] + c.mul(u, q[5 + 2 * h]) for h in range(2)]  # see-through top / bottom on v
            slots.append(p[:3] + thr + [t, uw] + f_[0:8] + f_[10:12] + [q[0], q[1], doom_light(f_[12], dl)] +
                         [q[2], q[3], f_[13], f_[14], p[11], p[12]])
            IAW = len(slots[-1]) - 2                           # its line's inverse depth on u, ia + u ib (sprite clipping)
            if DBGCOL:                                         # (debugging: each column's list, exp/col_check.py)
                kk_ = len(slots) - 1
                for nm_, e_ in [('id', p[0] * 256.0 + p[1] * 16.0 + p[2]), ('t', t)] + [('th%d' % h, thr[h]) for h in range(4)]:
                    c.output('dbg_c%d_%s' % (kk_, nm_), c.on(iscol, e_))
            # slot: 0-2 id, 3-6 thresholds, 7 t, 8 u, 9-16 lower/upper tex, 17-18 flats, 19-20 heights, 21 light,
            # 22-23 1/dh, 24-25 flat light, 26-27 the line's ia, ib
        else:
            lit_walls = [c.mul(shade, z) for z in p[13:19]]
            slots.append(p[:3] + thr + lit_walls + p[19:25])

    gslots = []
    if tex:
        # ---- the grate list: a line with a see-through middle (masked middle texture): where it is open, its posts
        for p in peel(KG, keyG, checkG, oneG):
            thr = [p[3 + 2 * h] + c.mul(u, p[4 + 2 * h]) for h in range(4)]
            f_ = p[16:16 + NF]; q = p[16 + NF:]
            inv, invc, t, uw, dl = hit(p)
            ut_k = wrap(c.mul(f_[20], uw) + HALF, iscol)      # (masked middles tile sideways, never up and down)
            gslots.append(thr[:2] + [t, ut_k, f_[17], f_[18], f_[21], f_[22], doom_light(f_[12], dl), p[11], p[12]] +
                          posts(f_[17], ut_k, f_[18], invc, MAXP, f_[22]))
            # grate slot: 0-1 its line's low / high thresholds (its opening), 2 t, 3 u (wrapped), 4 tid, 5 top, 6 sy,
            # 7 present, 8 light, 9-10 ia ib, 11.. post thresholds on v (start, end) x MAXP, then per wall-list entry:
            # is it nearer than this grate (by more than a hair: the grate's own line is not)
    sslots = []
    if tex:
        # ---- the sprite list: only what a sprite needs, and its texture u needs no wrap (one copy, 0..64)
        for p in peel(KS, keyS, checkS, wone[NL:]):
            f_ = p[16:16 + NF]; inv, invc, t, uw, dl = hit(p)
            ut_k = c.mul(f_[20], uw) + HALF
            sslots.append([t, doom_light(f_[12], dl), f_[17], f_[18], f_[21], f_[22], ut_k] +
                          posts(f_[17], ut_k, f_[18], invc, MAXP, f_[22]) + [p[0] * 256.0 + p[1] * 16.0 + p[2]] +
                          ([f_[13]] if hud else []) + [strictly(t, g_[2]) for g_ in gslots] + [p[UT], p[11]])
            # sprite slot: 0 t, 1 light, 2 tid, 3 top, 4 sy, 5 present, 6 u, 7.. post thresholds x MAXP, then its id,
            # then (the game) shootable

    if tex:
        # ================= spans (Doom's clip arrays, R_DrawColumn's runs): the column resolves which wall-list entry
        # stops the ray in which run of rows; each run is a span token; a pixel finds its span by one lookup. Entry k
        # stops rows below its bottom threshold (v < lo_k) and above its top (v > hi_k); the first entry to stop a row
        # wins. With B_k the running max of lo (Doom's floorclip) and T_k the running min of hi (ceilingclip), entry k
        # owns [B_k-1, min(B_k, T_k)) from below and (max(T_k, B_k), T_k-1] from above; the run between B_K-1 and T_K-1,
        # where nothing stops the ray, goes to the last entry (no wall: fuzz, as before).
        QC_ = thk.QC
        # (per group: each group's own spans; a pixel takes the nearest of the groups' answers, below)
        SPF = [0, 1, 2, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, IAW, IAW + 1, 5, 6]
        sk = [I('spk%d' % k) for k in range(KP)]                  # a span token's entry in its group (one-hot)
        spg = [I('spg%d' % g) for g in range(WG)]                 # ... and its group (one-hot)
        isspan, slo, shi, smid = I('isspan'), I('slo'), I('shi'), I('smid')
        spv = None
        for g in range(WG):
            gs = slots[g * KP:(g + 1) * KP]; real = [entries[g * KP + k][RW] for k in range(KP)]
            # (|v| < 0.6: lossless; an entry that is not a real line blocks nothing)
            # (sentinels at +-1, not further: a run's key term -(v - a)(v - b) must stay <= 1, under one id digit's 2)
            lo_ = [c.sel(real[k], c.clamp1(sl_[3]) + 1.0) - 1.0 for k, sl_ in enumerate(gs)]
            hi_ = [1.0 - c.sel(real[k], 1.0 - c.clamp1(sl_[4])) for k, sl_ in enumerate(gs)]
            Bs, Ts, r_ = lo_, hi_, 1
            while r_ < KP:                                     # running max / min: log2(KP) rounds (Hillis-Steele)
                Bs = [Bs[k] + c.relu(Bs[k - r_] - Bs[k]) if k >= r_ else Bs[k] for k in range(KP)]
                Ts = [Ts[k] - c.relu(Ts[k] - Ts[k - r_]) if k >= r_ else Ts[k] for k in range(KP)]
                r_ *= 2
            # every span token reads its entry's fields and bounds from its column: one head per entry, into shared channels
            for k in range(KP):
                vals_ = [gs[k][i] for i in SPF] + [Bs[k - 1] if k else lit(-1.0), Bs[k], Ts[k - 1] if k else lit(1.0), Ts[k]]
                out_ = c.attend([pxi, lit(1.0), lit(QC_), lit(0.0)], [ck[0], ck[1], lit(0.0), ck[2]], vals_,
                                (sk[k] + spg[g] - 1.5) * 50.0, beta=1e3 * float(np.sqrt((W - 1) ** 2 + 1.0 + QC_ ** 2)), into=spv)
                spv = spv or out_
        F_ = dict(zip(SPF, spv[:len(SPF)])); Bp, Bk, Tp, Tk = spv[len(SPF):]
        c.pool('spans')
        ov = c.relu(Bk - Tk)
        a_ = c.on(slo, Bp) + c.on(shi, Tk + ov) + c.on(smid, Bk)            # the run [a, b) in v
        b_ = c.on(slo, Bk - ov) + c.on(shi, Tp) + c.on(smid, Tk)
        valid = c.cstep(c.clamp1((b_ - a_) * 1e4) - 0.5, S=100)
        if DBGCOL:
            for nm_, e_ in (('a', a_), ('b', b_), ('valid', valid), ('id', F_[0] * 256.0 + F_[1] * 16.0 + F_[2])):
                c.output('dbg_s_' + nm_, c.on(isspan, e_))
        # the key: -(v - a)(v - b) = v (a + b) - a b is > 0 inside the run, the best there; an empty run scores -2. With
        # the column's id digits (2 per matching digit) the engine buckets the keys by column (a lookup).
        # (the penalty is relu(1 - valid): valid's step overshoots to ~1.03 for runs of near-zero width, and 2 (1 - valid)
        # then was a bonus of 0.06, more than any real run's score (~0.005 for a far wall): one sliver took the column)
        skey = [c.on(isspan, c.sel(valid, a_ + b_)), c.on(isspan, c.sel(valid, -c.mul(a_, b_)) - 2.0 * c.relu(1.0 - valid))]
        skey += [c.on(isspan, d_ * 2 ** 0.5) for d_ in cxd]
        skeys = [[c.on(spg[g], z) for z in skey] for g in range(WG)]   # per group its own keys (only its spans)
        side = lambda i_lo, i_hi: c.on(slo, F_[i_lo]) + c.on(shi, F_[i_hi])   # the lower or the upper wall's field
        spvals = [F_[0], F_[1], F_[2], F_[7], F_[8]] + [side(9 + i, 13 + i) for i in range(4)] +                  [F_[17], F_[19], F_[24], F_[18], F_[20], F_[25], F_[21], F_[5], F_[6], 1.0 - smid, F_[IAW], F_[IAW + 1],
                  F_[22], F_[23]]
        if DBGCOL: spvals += [a_, b_, valid]                  # (debugging: the run a pixel matched)
        spvals = [c.on(isspan, z) for z in spvals]
        # span: 0-2 id, 3 t, 4 u, 5-8 wall tid, v, sx, sy, 9-11 floor tid, height, light, 12-14 the ceiling's, 15 wall
        # light, 16 floor stop, 17 ceiling stop (thresholds on v), 18 has a wall (not the middle run), 19-20 ia ib,
        # 21-22 1 / (floor, ceiling height above the eye)

    if tex:
        # ================= see-through runs (NOTES "Design: see-through runs"). On the column, per sprite and grate
        # slot, the window of rows it may show in, as Doom clips them (R_DrawSprite): a sprite by the cumulative clip
        # (Bs, Ts: Doom's sprbottomclip / sprtopclip) of the farthest wall-list entry that hides it (not in front of it
        # by its line's side, and not more than 32 units behind it); a grate by that of the farthest entry nearer than
        # it, within its line's opening. And each slot's rank in depth, sprites and grates together (a sprite level with
        # a grate goes first), as Doom's R_DrawMasked orders them.
        assert WG == 1, 'see-through runs: one wall-list group'
        c.pool('cols')                                        # (column tokens' values: never the spans' channels, or the
                                                              # planner gives span tokens every column computation)
        NSL = len(sslots) + len(gslots); LAMP = 0.02         # slots; the nearer bonus per rank (16 ranks: < 0.5)
        hidx = 7 + 2 * MAXP + 1 + (1 if hud else 0)          # a sprite slot's "behind grate g" flags
        def window(hide):                                     # the cumulative clip at the farthest entry that hides
            S_ = [c.cstep(sum(hide[j:], lit(0.0)) - 0.5, S=100) for j in range(KP)] + [lit(0.0)]
            oh_ = [S_[j] - S_[j + 1] for j in range(KP)]
            return (sum((c.sel(oh_[j], Bs[j] + 1.0) for j in range(KP)), lit(0.0)) - 1.0,
                    sum((c.sel(oh_[j], Ts[j] - 1.0) for j in range(KP)), lit(0.0)) + 1.0)
        runv = []                                             # per slot: the values its post tokens read
        for k, ss in enumerate(sslots):
            hide = []
            for j in range(KP):
                ia_j, ib_j, t_j = slots[j][IAW], slots[j][IAW + 1], slots[j][7]
                front = c.cstep(c.clamp1((ss[-1] - ia_j - c.mul(ss[-2], ib_j) + 1e-3) * 1e3), S=1e3)
                far = nearer_than(t_j, ss[0] + 32.0 / SC)
                hide.append(c.cstep(real[j] - front - far - 0.5, S=100))
            B_, T_ = window(hide)
            rank = float(k) + sum((ss[hidx + g] for g in range(len(gslots))), lit(0.0))
            runv.append([ss[0], ss[1], ss[2], ss[3], ss[4], ss[5], ss[6]] + ss[7:7 + 2 * MAXP] +
                        [ss[7 + 2 * MAXP], ss[8 + 2 * MAXP] if hud else lit(0.0), B_, T_, (16.0 - rank) * LAMP])
        for g, gs in enumerate(gslots):
            hide = [c.cstep(real[j] + strictly(gs[2], slots[j][7]) - 1.5, S=100) for j in range(KP)]
            B_, T_ = window(hide)
            B_ = B_ + c.relu(gs[0] - B_); T_ = T_ - c.relu(T_ - gs[1])        # and within its line's opening
            rank = float(g) + sum((1.0 - ss[hidx + g] for ss in sslots), lit(0.0))
            runv.append([gs[2], gs[8], gs[4], gs[5], gs[6], gs[7], gs[3]] + gs[11:11 + 2 * MAXP] +
                        [lit(0.0), lit(0.0), B_, T_, (16.0 - rank) * LAMP])
        # ---- post tokens: per column, per slot, per post one run of rows, and one "nothing here". Each reads its
        # slot from its column (one head per slot, into shared channels, as spans read their entry), cuts its post
        # (rows with v in [end, start)) to the slot's window, and turns it into the rows it covers: rows with v >= x are
        # the first N(x) = floor((v0 - x) / dv) + 1 (row_v), so the run is rows [N(top), N(bottom)),
        # thermometer(N(bottom)) - thermometer(N(top)): two reads of the row table (thinker's table trick)
        # (one-hot input families: the structure analysis treats a family as one input, see onehot_families)
        c.pool('posts')
        ispost, pnone = I('ispost'), I('pnone')
        psl = [I('psl%d' % k) for k in range(NSL)]; ppj = [I('ppj%d' % j) for j in range(MAXP)]
        pv = None
        for k in range(NSL):
            o_ = c.attend([pxi, lit(1.0), lit(QC_), lit(0.0)], [ck[0], ck[1], lit(0.0), ck[2]], runv[k], psl[k] * 50.0 - 25.0,
                          beta=1e3 * float(np.sqrt((W - 1) ** 2 + 1.0 + QC_ ** 2)), into=pv)
            pv = pv or o_
        rt, rl, rtid, rtop, rsy, rpres, ru = pv[:7]; rpo = pv[7:7 + 2 * MAXP]
        rid, rshoot, rB, rT, rprio = pv[7 + 2 * MAXP:]
        lo_v = sum((c.on(ppj[j], rpo[2 * j + 1]) for j in range(MAXP)), lit(0.0))   # my post: v from its end ...
        hi_v = sum((c.on(ppj[j], rpo[2 * j]) for j in range(MAXP)), lit(0.0))       # ... up to its start
        lo_v = lo_v + c.relu(rB - lo_v); hi_v = hi_v - c.relu(hi_v - rT)           # cut to the slot's window
        cl = lambda z: z - c.relu(z - (HT + 1.0)) + c.relu(-1.0 - z)               # (the table's rows: 0 .. HT)
        rv_ = row_v(hud); v0_, dv_ = float(rv_[0]), float(rv_[0] - rv_[1])     # v of row y: v0 - y dv (row_v)
        iB, iT = cl((v0_ - lo_v) / dv_ + 0.5), cl((v0_ - hi_v) / dv_ + 0.5)   # N(x) = floor((v0 - x) / dv) + 1
        iT = iT - c.relu(iT - iB)                                                  # an empty run: no rows
        iT = iB + c.sel(rpres, iT - iB)                                            # absent: no rows
        nrt = HT + 1; kr = np.arange(nrt, dtype=float)
        rI = lambda nm: E({c.inputs['rowt' + nm]: 1.0}) if 'rowt' + nm in c.inputs else c.input('rowt' + nm, (-1.0, 1.0))
        rk = [c.inputs.get('rowtk1') and E({c.inputs['rowtk1']: 1.0}) or c.input('rowtk1', (0.0, 2.0 * nrt)),
              c.inputs.get('rowtk2') and E({c.inputs['rowtk2']: 1.0}) or c.input('rowtk2', (0.5 - nrt ** 2, 0.5)),
              c.inputs.get('rowtkpad') and E({c.inputs['rowtkpad']: 1.0}) or c.input('rowtkpad', (0.0, 2.0 * nrt ** 2))]
        bt = 1e3 * float(np.sqrt((nrt - 1) ** 2 + 1.0 + QC_ ** 2))
        ind = c.attend([iB, lit(1.0), lit(QC_), lit(0.0)], [rk[0], rk[1], lit(0.0), rk[2]], [rI('_p%d' % y) for y in range(HT)],
                       ispost * 50.0 - 25.0, beta=bt)
        ind = c.attend([iT, lit(1.0), lit(QC_), lit(0.0)], [rk[0], rk[1], lit(0.0), rk[2]], [rI('_p%d' % y) * -1.0 for y in range(HT)],
                       ispost * 50.0 - 25.0, beta=bt, into=ind)          # (the same fields, negated by the value projection)
        # the key: per row +1 covered, -1 not (exactly; every key the same length, and two values per dimension, so the
        # engine takes only the column's digits as the lookup's id and buckets by column), the column's digits, the
        # nearer bonus (and its length pad). A pixel scores 4 for its column, +-1 for its row, plus the bonus; "nothing
        # here" (no rows, bonus 0.5) beats every run that misses the row (bonus <= 0.32)
        prio = rprio + 0.5 * pnone
        pad = ispost - 0.5 * c.mul(prio, prio)                # sqrt(1 - p^2) to within p^4 / 8 (p <= 0.5)
        pdig = [I('pch%d' % i) for i in range((W + 15) // 16)] + [I('pcl%d' % i) for i in range(16)]
        rkey = [2.0 * z - ispost for z in ind] + [d_ * 2 ** 0.5 for d_ in pdig] + [prio, pad]
        ohp = onehots(c.sel(rpres, rtid) + (1.0 - rpres) * SEE0)   # the texture's id digits, once per run
        rvals = [rt, rl, rtop, rsy, ru, rpres, rid] + ohp[0] + ohp[1]
        c.dbg_post = dict(lo=lo_v, hi=hi_v, rB=rB, rT=rT, iB=iB, iT=iT, pres=rpres, prio=prio, nrows=sum(ind, lit(0.0)),
                          ppost=rpo[0], ppost1=rpo[1], ppost2=rpo[2], ppost3=rpo[3])   # (debugging: exp/post_dbg.py)
        c.pool(None)

    # ================= pixels: read the column's list, find the first slot that stops the ray
    c.pool(None)
    QC_ = thk.QC                                                 # (neighbouring columns: 1000 logits apart, as thinker.read)
    got = c.attend([pxi, lit(1.0), lit(QC_), lit(0.0)], [ck[0], ck[1], lit(0.0), ck[2]],
                   [z for sl in slots for z in sl], ispix * 50.0 - 25.0,
                   beta=1e3 * float(np.sqrt((W - 1) ** 2 + 1.0 + QC_ ** 2))) if not tex else []
    NS = len(slots[0]); NSS = len(sslots[0]) if sslots else 0; NG_ = len(gslots[0]) if gslots else 0
    sl = [got[NS * k:NS * k + NS] for k in range(K)] if not tex else None
    o_ = NS * K if not tex else 0; gl = [got[o_ + NG_ * g:o_ + NG_ * g + NG_] for g in range(len(gslots))]
    o_ += NG_ * len(gslots); ssl = [got[o_ + NSS * k:o_ + NSS * k + NSS] for k in range(len(sslots))]
    sh = lambda a: c.cstep(c.clamp1(a), S=1e6)             # sharp tests on v (clamped first: exact in fp32)
    if not tex:
        blocked, low, high, fl, ce = [], [], [], [], []
        for k in range(K):
            tlo, thi, tfl, tce = sl[k][3:7]
            # which part of the column this pixel is in (below the wall's bottom, above its top, past the floor or ceiling
            # stop): sharp, so a pixel on a boundary is decisively one surface (at S 1e4 ~1.6% of boundary pixels were
            # half wall, half floor, and their texture ids averaged into a third texture). Thresholds reach thousands up
            # close: clamped to [-1, 1] first (exact near 0), so the sharp step stays exact in fp32.
            sh = lambda a: c.cstep(c.clamp1(a), S=1e6)
            low.append(sh(tlo - v)); high.append(sh(v - thi))
            blocked.append(low[-1] + high[-1])
            fl.append(sh(tfl - v)); ce.append(sh(v - tce))
        for k in range(K): c.output('dbg_blk%d' % k, blocked[k]); c.output('dbg_sid%d' % k, sl[k][0] * 256 + sl[k][1] * 16 + sl[k][2])
        first = []
        for k in range(K):
            mine = blocked[k] if k < K - 1 else lit(1.0)           # the last slot always stops it: fuzz, not holes
            # blocked is 2 where a sector's floor is above its ceiling (below the one, above the other): earlier stops
            # count double, so such a slot can never be a second "first"
            first.append(c.cstep(mine - 2.0 * sum(blocked[:k], lit(0.0)) - 0.5, S=100))
        for i in range(3):
            c.output('d%d' % i, sum((c.sel(first[k], sl[k][i]) for k in range(K)), lit(0.0)))
        isF = [c.cstep(first[k] + fl[k] - 1.5, S=100) for k in range(K)]
        isC = [c.cstep(first[k] + ce[k] - 1.5, S=100) for k in range(K)]
        # wall parts exclude both the floor and the ceiling: a one-sided wall "blocks low" at every height
        isLo = [c.cstep(first[k] + low[k] - fl[k] - ce[k] - 1.5, S=100) for k in range(K)]
        isUp = [c.cstep(first[k] + high[k] - ce[k] - fl[k] - 1.5, S=100) for k in range(K)]
        c.output('floor', sum(isF, lit(0.0))); c.output('ceil', sum(isC, lit(0.0)))
        fsh = c.pwl(c.relu(v) + c.relu(-v), [0.0, 0.02, 0.06, 0.15, 0.3], [0.3, 0.45, 0.68, 0.9, 1.0])
        if not tex:
            # colour: walls already lit at the column; floors and ceilings fade towards the horizon
            rgb_w, rgb_fc = [lit(0.0)] * 3, [lit(0.0)] * 3
            for k in range(K):
                lw, uw, fcol, ccol = sl[k][7:10], sl[k][10:13], sl[k][13:16], sl[k][16:19]
                for i in range(3):
                    rgb_w[i] = rgb_w[i] + c.sel(isLo[k], lw[i]) + c.sel(isUp[k], uw[i])
                    rgb_fc[i] = rgb_fc[i] + c.sel(isF[k], fcol[i]) + c.sel(isC[k], ccol[i])
            for i, nm in enumerate('rgb'): c.output(nm, rgb_w[i] + c.mul(fsh, rgb_fc[i]))
            if control: ct.control_stage(c)
            return c.finish()

    # ================= textures: where did the ray hit, in texture space? One lookup: this pixel's span (the column's
    # run of rows it lies in: the bucket is the column, the key -(v - a)(v - b) picks the run)
    # one lookup per wall-list group (side by side), then the nearest of their answers: the first wall that stops this
    # row. A group whose run here stops nothing (its middle run) counts as far away (+100 in depth)
    sps_ = [c.attend([d_ * 2 ** 0.5 for d_ in cxd] + [v, lit(1.0)], skeys[g][2:] + skeys[g][:2], spvals, ispix * 50.0 - 25.0,
                     beta=1e7 * 2.3) for g in range(WG)]
    dg = [sp_g[3] + 100.0 * (1.0 - sp_g[18]) for sp_g in sps_]
    if DBGCOL:
        for i_, nm_ in enumerate(('pa', 'pb', 'pvalid')): c.output('dbg_' + nm_, sps_[0][-3 + i_])
    # g wins against h when nearer (on an exact tie: the lower group); clamp first, so the step stays sharp
    le = lambda g, h: c.cstep(c.clamp1((dg[h] - dg[g] + (2e-5 if h > g else -2e-5)) * 1e3), S=1e3)   # (as nearer_than)
    win = [c.cstep(sum((le(g, h) for h in range(WG) if h != g), lit(0.0)) - (WG - 1.5), S=100) for g in range(WG)]
    sp = [sum((c.sel(win[g], sps_[g][i]) for g in range(WG)), lit(0.0)) for i in range(len(spvals))]
    for i in range(3): c.output('d%d' % i, sp[i])
    tw, uw = sp[3], sp[4]                                      # depth and texture u of the stopping wall
    tid_w, vt_w, sx_w, sy_w = sp[5:9]
    isF, isC = sh(sp[16] - v), sh(v - sp[17])                  # past its floor or ceiling stop: the flat in front
    c.output('floor', isF); c.output('ceil', isC)
    isW = c.cstep(sp[18] - isF - isC - 0.5, S=100); isFC = isF + isC
    tid_f = c.sel(isF, sp[9]) + c.sel(isC, sp[12]); h_f = c.sel(isF, sp[10]) + c.sel(isC, sp[13])
    flt = c.sel(isF, sp[11]) + c.sel(isC, sp[14])
    shade_w = sp[15]
    invv, pu = I('invv'), I('pu')
    zmap = (e + c.mul(v, tw)) * SC                             # height of the hit on the wall
    ut_w = c.mul(sx_w, uw); vt_w2 = c.mul(sy_w, vt_w - zmap)
    tf = c.mul(h_f - e, invv)                                  # distance to the floor or ceiling plane
    dxp, dyp = ca - c.mul(pu, sa), sa + c.mul(pu, ca)
    X, Y = px + c.mul(dxp, tf), py + c.mul(dyp, tf)
    # (flats: map units are their native 64x64 texels; stored at TS)
    ut = c.sel(isW, ut_w) + c.sel(isFC, X * (SC * TS / 64)) + HALF; vt = c.sel(isW, vt_w2) + c.sel(isFC, Y * -SC) + HALF
    tid = c.sel(isW, tid_w) + c.sel(isFC, tid_f)
    u_t, v_t = wrap(ut), wrap(vt)
    for nm, e_ in (("dbg_ut", ut), ("dbg_vt", vt), ("dbg_u", u_t), ("dbg_tid", tid), ("dbg_tw", tw), ("dbg_uw", uw)): c.output(nm, e_)
    if hud:
        # ---- status bar: its pixels fetch the bar background, or a big digit of the player's ammo, health or armour
        # (Doom's layout: right-aligned, no leading zeros). Where in the bar a pixel is, is static (like a position).
        ui = tex_data()[7]; isbar = I('isbar')
        NN = len(ui['nums'])
        bn = [I('bn%d' % i) for i in range(NN)]; bp = [I('bp%d' % i) for i in range(3)]   # which number, which digit
        N = sum((c.on(bn[i], c.shared[ui['nums'][i][0]]) for i in range(NN)), lit(0.0))
        q1 = sum((c.cstep(N - 10.0 * k + 0.5, S=100) for k in range(1, 41)), lit(0.0))   # floor(N / 10), N <= 409
        q2 = sum((c.cstep(N - 100.0 * k + 0.5, S=100) for k in range(1, 5)), lit(0.0))   # floor(N / 100)
        dig = c.on(bp[0], N - 10.0 * q1) + c.on(bp[1], q1 - 10.0 * q2) + c.on(bp[2], q2)
        show = bp[0] + c.on(bp[1], c.cstep(q1 - 0.5, S=100)) + c.on(bp[2], c.cstep(q2 - 0.5, S=100))
        show = c.cstep(show + c.cstep(N + 0.5, S=100) - 1.5, S=100)   # (a negative number: none)
        btid, bu, bv, du, dv = I('btid'), I('bu'), I('bv'), I('du'), I('dv')
        tid_b = btid + c.on(show, I('dbase') + dig - btid)     # (dbase: the number's glyph set, static)
        u_b, v_b = bu + c.on(show, du - bu), bv + c.on(show, dv - bv)
        # the keys the player has: each its picture in its box (static place, texture id ktid)
        showk = sum((c.on(I('iskey%d' % j), c.shared[k_[0]]) for j, k_ in enumerate(ui['keys'])), lit(0.0))
        tid_b = tid_b + c.on(showk, I('ktid') - tid_b)
        u_b, v_b = u_b + c.on(showk, I('ku') - u_b), v_b + c.on(showk, I('kv') - v_b)
        # the face: its atlas texture and cell (player state, from the shot token's face logic) plus where in the
        # face this pixel is (static)
        isface = I('isface'); S_ = c.shared
        tid_b = tid_b + c.on(isface, S_['ftid'] - tid_b)
        u_b = u_b + c.on(isface, I('fu') + S_['fu0'] - u_b); v_b = v_b + c.on(isface, I('fv') + S_['fv0'] - v_b)
        tid = c.on(1.0 - isbar, tid) + c.on(isbar, tid_b)
        u_t, v_t = c.on(1.0 - isbar, u_t) + c.on(isbar, u_b), c.on(1.0 - isbar, v_t) + c.on(isbar, v_b)
        # the intermission (wis > 0): every pixel shows its static place in the tally picture (itid, iu, iv)
        inter = c.cstep(c.shared['wis'] - 0.5, S=100)
        tid = tid + c.sel(inter, I('itid') - tid)
        u_t, v_t = u_t + c.sel(inter, I('iu') - u_t), v_t + c.sel(inter, I('iv') - v_t)
    texel = fetch(tid, u_t, v_t)
    # flats: inverse depth = |v| / |height above the eye|, at most 80 levels brighter (Doom's zlight table)
    inv_f = c.mul(c.relu(v) + c.relu(-v), c.sel(isF, sp[21]) + c.sel(isC, sp[22]))
    dl_f = 0.3125 * inv_f - c.relu(0.3125 * inv_f - 80.0)
    shade_f = doom_light(flt, dl_f)
    shade = c.sel(isW, shade_w) + c.sel(isFC, shade_f)

    # ================= see-through: masked middle textures and sprites in front of the hit, by their posts
    # A wall-list entry is opaque here when it blocks the ray, or carries a see-through texture with v in one of that
    # texture column's posts. The first opaque entry is what the ray really meets (a wall or a grate); a sprite shows
    # when it is in a post and nearer than that. Any number of see-through things stack; only the winner fetches.
    # one lookup: this pixel's row (a one-hot, static) against the column's post tokens (rows covered, exactly 0 or
    # 1), the nearest such run first; "nothing here" (0.5) when no run covers the row
    rowq = [I('ry%d' % y) for y in range(HT)]
    qdig = [d_ * 2 ** 0.5 for d_ in cxd]
    win_ = c.attend(rowq + qdig + [lit(1.0), lit(0.0)], rkey, rvals, ispix * 50.0 - 25.0, beta=2e6,
                    keyon=[ispost])
    t_s, shade_s, top_s, sy_s, ut_s, pres_s, id_s = win_[:7]; oh_s = (win_[7:7 + NH], win_[7 + NH:])
    c.dbg_pix = dict(pres=pres_s, id=id_s, t=t_s, top=top_s, ohsum=sum(oh_s[0], lit(0.0)), row0=rowq[0] + 0.0)
    if hud:
        c.output('dbg_vsid', id_s)                             # (the sprite it shows: exp/shoot_through.py)
    vt_s = c.mul(sy_s, (top_s - e - c.mul(v, t_s)) * SC) + HALF
    tex_s = fetch(None, ut_s, vt_s, alpha=True, oh=oh_s)
    opaque = c.cstep(pres_s + tex_s[3] - 1.5, S=100)               # a run is here and the texel agrees (edges)
    c.dbg_pix.update(ut=ut_s, vt=vt_s, sy=sy_s, alpha=tex_s[3], ohhi=sum((oh_s[0][i] * float(i) for i in range(NH)), lit(0.0)), ohlo=sum((oh_s[1][i] * float(i) for i in range(16)), lit(0.0)))
    colour = [c.mul(shade, texel[i]) for i in range(3)]
    colour = [c.sel(opaque, c.mul(shade_s, tex_s[i])) + c.sel(1.0 - opaque, colour[i]) for i in range(3)]
    if hud:
        colour = [c.on(1.0 - isbar, colour[i]) + c.on(isbar, texel[i]) for i in range(3)]   # the bar is unlit
        # ---- weapon: one more see-through layer on top, at a static place on the screen
        # the frame (and flash) is the texture id: each weapon's canvas place is static (texdata's gun canvases), the
        # ready weapon picks which (native rows: lowered by wdy rows, Doom's psprite sy - WEAPONTOP)
        wsel = [c.cstep(c.shared['wpn'] - k + 0.5, S=100) - c.cstep(c.shared['wpn'] - k - 0.5, S=100) for k in range(len(ui['gcanvas']))]
        isw = sum((c.sel(wsel[k], I('isweap%d' % k)) for k in range(len(wsel))), lit(0.0))
        wu_g = sum((c.sel(wsel[k], I('wu%d' % k)) for k in range(len(wsel))), lit(0.0))
        wv_ = sum((c.sel(wsel[k], I('wv%d' % k)) for k in range(len(wsel))), lit(0.0)) - c.shared['wdy']
        vok = c.cstep(wv_ + 0.5, S=100)
        # the intermission's numbers (WI_drawPercent, WI_drawTime): field in# (value wn#, -1: not drawn), digit ip#
        # (leading zeros where ibz), or the field's sign (% or :, isy, its texture isyt); drawn with the gun's fetch
        UI_ = ui['inter']; NF_ = len(UI_['fields'])
        Ni = sum((c.on(I('in%d' % i), c.shared['wn%d' % i]) for i in range(NF_)), lit(0.0))
        visi = c.cstep(Ni + 0.5, S=100)
        q1i = sum((c.cstep(Ni - 10.0 * k + 0.5, S=100) for k in range(1, 11)), lit(0.0)); q2i = c.cstep(Ni - 99.5, S=100)
        ip = [I('ip%d' % k) for k in range(3)]
        digi = c.on(ip[0], Ni - 10.0 * q1i) + c.on(ip[1], q1i - 10.0 * q2i) + c.on(ip[2], q2i)
        lead = c.cstep(c.cstep(q1i - 0.5, S=100) + I('ibz') - 0.5, S=100)
        showi = c.cstep(visi + ip[0] + c.on(ip[1], lead) + c.on(ip[2], c.cstep(q2i - 0.5, S=100)) - 1.5, S=100)
        symi = c.cstep(visi + I('isy') - 1.5, S=100)
        gtid = UI_['num0'] + digi + c.sel(symi, I('isyt') - UI_['num0'] - digi)
        gshow = c.cstep(showi + symi - 0.5, S=100)
        wtid_ = c.shared['wtid'] + c.sel(inter, gtid - c.shared['wtid'])
        wu_ = wu_g + c.sel(inter, I('gu') - wu_g); wv2 = wv_ + c.sel(inter, I('gv') - wv_)
        tex_w = fetch(wtid_, wu_, wv2, alpha=True)   # every pixel asks: gating it to the gun's rectangle split the pixel group (slower)
        opw = c.cstep(isw + tex_w[3] + vok - 2.5 - 3.0 * inter, S=100) + c.cstep(gshow + tex_w[3] + inter - 2.5, S=100)
        colour = [c.sel(inter, texel[i]) + c.sel(1.0 - inter, colour[i]) for i in range(3)]   # (the picture: unlit)
        wl = 0.85 + 0.15 * c.shared['xlight'] + c.sel(inter, 0.15 - 0.15 * c.shared['xlight'])   # lit by the flash
        colour = [c.sel(opw, c.mul(wl, tex_w[i])) + c.sel(1.0 - opw, colour[i]) for i in range(3)]
    if hud:                                                    # Doom's palette shift: towards a tint, the whole screen
        colour = [colour[i] - c.mul(c.shared['pf'], colour[i]) + c.shared[t_] for i, t_ in enumerate(('ptr', 'ptg', 'ptb'))]
    for i, nm in enumerate('rgb'): c.output(nm, colour[i])
    if control: ct.control_stage(c)
    c.pool('game')                                             # (gameplay: brief values on few tokens; channel reuse)
    if hud: shot_stage(c)
    if control and tex: monster_stage(c, SR[0])
    if hud and control: pickup_stage(c, SR[0])
    if control and tex: world_stage(c)
    if hud and control: fx_stage(c)
    if hud and hasattr(c, 'pdmg'): player_stage(c)
    c.pool(None)
    return c.finish()


MSLOT = int(os.environ.get('MSLOT', 10))                  # monsters per group of line copies (monster_stage)
MSPEED, MR, MHT, MSTOP = 8.0, 20.0, 56.0, 40.0             # imp: speed, radius, height; stop this close (each axis)
MELEE = 60.0
DG = 47000 / 65536
DIRS = [(1.0, 0.0), (DG, DG), (0.0, 1.0), (-DG, DG), (-1.0, 0.0), (-DG, -DG), (0.0, -1.0), (DG, -DG)]   # Doom's movedirs                                                # Doom's melee range: 64 - 20 + the player's radius 16
MWAKE = 512.0                                               # wakes when the player is this close (each axis)


def monster_stage(c, mfloor):
    """Movers: the monsters and their fireballs (one slot per imp). Each mover's token proposes its move: an imp, on
    its A_Chase tics, Doom's chase step towards the player (8 directions, speed 8; then x only, then y only); a
    fireball in flight, its velocity (speed 10 along its aim). Each publishes its proposals in its own channels; the
    line copies (after everything the movers need) test each proposal's box against themselves (an imp: blocking
    and monster-blocking lines, opening, step 24, headroom 56; a fireball, Doom's missile rule: blocking flags do not
    stop it, too low an opening or a floor more than 24 over it does). One decision token per mover (after the final
    token) reads "blocked?" per proposal and decides: an imp moves, takes its damage (pain, death), faces its target
    when attacking and on A_TroopAttack scratches (melee range) or throws its fireball; a fireball takes its owner's
    throw, flies, and explodes on a wall or on the player. The host copies each decision back into the mover's token.
    mfloor: the mover's sector floor (map units), read by id like every sprite's."""
    I = lambda n: ct.inp(c, n)
    NM, NI = nmovers(), nmovers('imp')
    MT = mover_types()                                         # per mover its type (MOBJ key; BALL)
    if NM == 0:                                                # (a level without monsters, E1M8: nothing hits the player,
        z_ = lit(0.0)                                          # nobody dies; the player's last token still runs)
        c.pdmg = dict(hit=z_, dmg=z_, dx=z_, dy=z_, src=z_); c.kill = dict(take=z_, src=z_)
        return
    EPS, EH = ct.EPS, ct.EH
    gt = lambda a, eps=EPS: c.step(c.clamp1((a - eps) * 100.0), S=1e3)   # a > 0
    ge = lambda a, eps=EPS: c.step(c.clamp1((a + eps) * 100.0), S=1e3)   # a >= 0
    AND = lambda *f: c.cstep(sum(f[1:], f[0]) - (len(f) - 0.5), S=100)
    OR = lambda *f: c.cstep(sum(f[1:], f[0]) - 0.5, S=100)
    pmul = lambda u, b: c.mul(c.relu(u), b) - c.mul(c.relu(-u), b)
    M = c.mon; isball, mone = M['isball'], M['mone']
    ismon, lcopy = I('ismon'), I('lcopy')
    mdq = [I('mdq%d' % m) for m in range(NM)]
    dq = lambda f: sum((mdq[m] * float(f(thk.MOBJ[MT[m]])) for m in range(NI)), lit(0.0))   # my type's constants
    RAD, SPD = dq(lambda i: i['radius']), dq(lambda i: i['speed'])
    BI = thk.MOBJ[thk.BALL]; BR, BH, BS = BI['radius'], BI['height'], BI['speed']
    on_i = lambda v: c.on(1.0 - isball, v); on_b = lambda v: c.on(isball, v)
    # ---- on each mover's token: its position (and a fireball's velocity) for the line copies, which test the moves
    MX, MY = I('ax') * SC, I('ay') * SC
    mca, msa = I('mca'), I('msa')
    bvx, bvy = c.sel(M['fly'], BS * mca), c.sel(M['fly'], BS * msa)   # a fireball: along its aim, while flying
    mz = I('mz')                                               # the mover's bottom: an imp's floorz, a fireball's own z
    NP = 5                                                     # (a fireball: position, floor, velocity)
    # ---- the tests run on line copies. Fireballs (one test each: their next position) on the ordinary copies; the
    # monsters on their own copies of the lines, in groups of MSLOT (mcp tokens, group one-hot mcg#): each group's
    # copies read their monsters' positions into MSLOT slots and test those, so the work per copy (and the channels)
    # is MSLOT monsters, not all of them; a monster's decision token reads its own group's copies
    NB_ = NM - NI; GM = -(-NI // MSLOT)
    gof, jof = (lambda m: m // MSLOT), (lambda m: m % MSLOT)
    mcp = I('mcp'); mcg = [I('mcg%d' % g) for g in range(GM)]
    nG = [sum(gof(m) == g for m in range(NI)) for g in range(GM)]          # monsters per group
    mmg = [sum((mone[m] for m in range(NI) if gof(m) == g), lit(0.0)) for g in range(GM)]   # a monster's group
    privm = []
    for j in range(MSLOT):                                     # per slot: its monster's position and floor (x group size:
        ms_ = [m for m in range(NI) if jof(m) == j]            # the read averages over the group)
        privm += [sum((c.on(mone[m], v_ * float(nG[gof(m)])) for m in ms_), lit(0.0)) for v_ in (MX, MY, mz)]
    gotm = c.attend(mcg, mmg, privm, mcp * 50.0 - 25.0, beta=1e3, share=float(MSLOT))
    privb = []
    for m in range(NI, NM):
        privb += [c.on(mone[m], MX), c.on(mone[m], MY), c.on(mone[m], mz), c.on(mone[m], bvx), c.on(mone[m], bvy)]
    gotb = c.attend([lcopy], [isball], privb, lcopy * 50.0 - 25.0, beta=1e3, share=float(max(NB_, 1))) if NB_ else []
    gotb = [g * float(NB_) for g in gotb]
    L = {k: I(k) for k in ('lax', 'lay', 'ldx', 'ldy', 'lr', 'lx0', 'lx1', 'ly0', 'ly1', 'l2s', 'lblk', 'lbm', 'ltop',
                           'lbot', 'lff', 'lbf', 'lw', 'ltr', 'lthing', 'llen')}
    dz = L['lff'] - L['lbf']; gap = L['ltop'] - L['lbot']
    # a monster: one-sided, flagged blocking (players or monsters), too low an opening, or a dropoff / step over 24
    wall = OR(1.0 - L['l2s'], L['lblk'], L['lbm'], gt(MHT - gap, EH), gt(c.relu(dz) + c.relu(-dz) - 24.0, EH))
    # ---- the monsters' moves on blockmap pairs (Doom's blockmap, bmap): one token per (monster, slot). It reads its
    # monster's position, finds the monster's cell and its slot's entry there in the blockmap table (a line or solid
    # decoration within reach, or none), fetches that wall's data by index, and tests the 8 steps and the floor
    # against it: one monster against one wall, instead of every line copy testing every monster
    BM = bmap(); C_ = BM['C']; NW = nwalls(True)
    ispair = I('ispair'); pm = [I('pm%d' % m) for m in range(NI)]; pslot = [I('pslot%d' % s_) for s_ in range(C_)]
    gate_p = ispair * 50.0 - 25.0
    mx, my, zm = c.attend(pm, mone[:NI], [MX, MY, mz], gate_p, beta=1e3)
    ix, iy = (mx - float(BM['org'][0])) / BMS - 0.5, (my - float(BM['org'][1])) / BMS - 0.5   # nearest cell centre
    lid, lok = c.attend(pslot + [ix, lit(1.0), iy, lit(1.0), lit(100.0), lit(0.0)],
                        [I('bms%d' % s_) * 100.0 for s_ in range(C_)] + [I('bmk1x'), I('bmk2x'), I('bmk1y'), I('bmk2y'), lit(0.0),
                                                                        I('bmkpad')], [I('bmw'), I('bmok')], gate_p, beta=1e6)
    FL = ('lax', 'lay', 'ldx', 'ldy', 'lr', 'lx0', 'lx1', 'ly0', 'ly1', 'l2s', 'lblk', 'lbm', 'ltop', 'lbot', 'lff', 'lbf',
          'lw', 'ltr', 'lthing', 'llen')
    sid_of = lambda pf: sum((float(16 * i) * I('%sh%d' % (pf, i)) for i in range(1, SH)), lit(0.0)) + \
        sum((float(i) * I('%sl%d' % (pf, i)) for i in range(1, 16)), lit(0.0))
    FL = FL + ('lfsid', 'lbsid'); L = dict(L, lfsid=sid_of('qr'), lbsid=sid_of('ql'))   # (the line's two sectors, by id)
    Lp = dict(zip(FL, c.attend([lid, lit(1.0), lit(thk.QC), lit(0.0)], [I('wk1'), I('wk2'), lit(0.0), I('wkpad')],
                               [L[k] for k in FL], gate_p, beta=1e3 * float(np.sqrt((NW - 1) ** 2 + 1.0 + thk.QC ** 2)))))
    def per_type(f, v):                                        # v times my monster type's constant (one unit per value)
        grp = {}
        for m in range(NI): grp.setdefault(float(f(thk.MOBJ[MT[m]])), []).append(m)
        return sum((c.on(sum((pm[m] for m in ms), lit(0.0)), v * k) for k, ms in grp.items()), lit(0.0))
    pq = lambda f: sum((pm[m] * float(f(thk.MOBJ[MT[m]])) for m in range(NI)), lit(0.0))   # my type's constant (free)
    r_, spd_ = pq(lambda i: i['radius']), pq(lambda i: i['speed'])
    lrm = per_type(lambda i: i['radius'] / ct.R, Lp['lr'])      # half the box's extent across the line
    dzp = Lp['lff'] - Lp['lbf']; gapp = Lp['ltop'] - Lp['lbot']
    wallp = OR(1.0 - Lp['l2s'], Lp['lblk'], Lp['lbm'], gt(MHT - gapp, EH), gt(c.relu(dzp) + c.relu(-dzp) - 24.0, EH))
    # the 8 steps share their parts: the side of the line is the centre's plus a per-step offset (speed x the line's
    # direction); the box edges take 5 offsets per axis (0, +-1, +-0.717 x speed); the opening and step rule do not
    # depend on the step
    sP0 = pmul(my - Lp['lay'], Lp['ldx']) - pmul(mx - Lp['lax'], Lp['ldy'])
    sdx, sdy = per_type(lambda i: i['speed'], Lp['ldx']), per_type(lambda i: i['speed'], Lp['ldy'])
    hit = OR(wallp, gt(Lp['lbot'] - zm - 24.0, EH))
    tr_ = Lp['ltr'] + (r_ - ct.R)                              # a solid thing (PIT_CheckThing): its box and mine overlap
    ex_, ey_ = {}, {}
    for f_ in sorted({a_ for a_, _ in DIRS}):
        qx = mx + spd_ * f_
        ex_[f_] = (gt(qx + r_ - Lp['lx0']), gt(Lp['lx1'] - qx + r_), gt(tr_ - (qx - Lp['lax'])), gt(tr_ + (qx - Lp['lax'])))
    for f_ in sorted({b_ for _, b_ in DIRS}):
        qy = my + spd_ * f_
        ey_[f_] = (gt(qy + r_ - Lp['ly0']), gt(Lp['ly1'] - qy + r_), gt(tr_ - (qy - Lp['lay'])), gt(tr_ + (qy - Lp['lay'])))
    blkP = []
    for a_, b_ in DIRS:
        sQ = sP0 + b_ * sdx - a_ * sdy
        tch = AND(ex_[a_][0], ex_[a_][1], ey_[b_][0], ey_[b_][1], ge(sQ + lrm), gt(lrm - sQ), Lp['lw'], lok)
        thg = AND(Lp['lthing'], lok, ex_[a_][2], ex_[a_][3], ey_[b_][2], ey_[b_][3])
        blkP.append(OR(AND(tch, hit), thg))
    # Doom's floorz where it stands (P_CheckPosition): the highest opening bottom of the two-sided lines its box
    # touches; touching none, its centre's sector floor, which only changes when the centre crosses a line (and then
    # the box touches that line): the centre-side floor of the nearest touched line
    t0 = AND(ex_[0.0][0], ex_[0.0][1], ey_[0.0][0], ey_[0.0][1], ge(sP0 + lrm), gt(lrm - sP0), Lp['lw'], lok)   # where it stands
    tp = pmul(mx - Lp['lax'], Lp['ldx']) + pmul(my - Lp['lay'], Lp['ldy'])   # along the line from A
    ad = c.relu(sP0) + c.relu(-sP0) + c.relu(-tp) + c.relu(tp - Lp['llen'])   # ~ distance to the segment (not the line)
    t2P = AND(t0, Lp['l2s'])
    blk = {}
    for m in range(NI, NM):                                    # a fireball: Doom's missile line rule, its next position
        o_ = NP * (m - NI); mx, my, zm = gotb[o_], gotb[o_ + 1], gotb[o_ + 2]
        qx, qy = mx + gotb[o_ + 3], my + gotb[o_ + 4]; lrm = L['lr'] * (BR / ct.R)
        sQ = pmul(qy - L['lay'], L['ldx']) - pmul(qx - L['lax'], L['ldy'])
        bb = [gt(qx + BR - L['lx0']), gt(L['lx1'] - qx + BR), gt(qy + BR - L['ly0']), gt(L['ly1'] - qy + BR)]
        tch = AND(*bb, ge(sQ + lrm), gt(lrm - sQ), L['lw'])
        hit = OR(1.0 - L['l2s'], gt(BH - gap, EH), gt(zm + BH - L['ltop'], EH), gt(L['lbot'] - zm - 24.0, EH))
        tr_ = L['ltr'] + (BR - ct.R)
        thg = AND(L['lthing'], gt(tr_ - (qx - L['lax'])), gt(tr_ + (qx - L['lax'])), gt(tr_ - (qy - L['lay'])), gt(tr_ + (qy - L['lay'])))
        blk[m] = [c.on(lcopy, OR(AND(tch, hit), thg))] * 8
    # sight (Doom's P_CheckSight, per line): the segment from monster m's eye (z + 42) towards the player crosses this
    # line at fraction f of the way; the line is one-sided or closed (gap <= 0), or its opening alone shuts Doom's window: the
    # player's body spans [pz, pz + 56] at the far end, so the bottom (where floors differ) shuts it when
    # (lbot - eye) / f >= pz + 56 - eye, the top when (ltop - eye) / f <= pz - eye. (Doom narrows one window over all
    # lines crossed; per line this misses a bottom from one line and a top from another shutting it together.) With
    # the sides' cross products sM, sP (opposite signs), f = |sM| / (|sM| + |sP|): the tests multiply instead of divide.
    # Masked middles (grates) do not block sight. In units of 64 map units (the cross products stay small on every token).
    PX64, PY64, PZ = I('px') * (SC / 64.0), I('py') * (SC / 64.0), I('pz')
    ax64, ay64, bx64, by64 = L['lax'] / 64.0, L['lay'] / 64.0, I('lbx') / 64.0, I('lby') / 64.0
    side = lambda ox, oy, dx_, dy_, qx_, qy_: c.mul(dx_, qy_ - oy) - c.mul(dy_, qx_ - ox)   # > 0: q left of o + t d
    XOR = lambda a_, b_: OR(AND(a_, 1.0 - b_), AND(b_, 1.0 - a_))
    sbs = []
    sPr = side(ax64, ay64, bx64 - ax64, by64 - ay64, PX64, PY64); sP = gt(sPr)   # the player's side (every slot's)
    aP = c.relu(sPr) + c.relu(-sPr)
    fdif = gt(c.relu(dz) + c.relu(-dz) - 0.5)                 # floors differ (Doom tests the bottom only then)
    dzc = I('lfc') - I('lbc'); cdif = gt(c.relu(dzc) + c.relu(-dzc) - 0.5)   # (ceilings: the top)
    for j in range(MSLOT):
        mx, my, zm = gotm[3 * j] / 64.0, gotm[3 * j + 1] / 64.0, gotm[3 * j + 2]
        sMr = side(ax64, ay64, bx64 - ax64, by64 - ay64, mx, my); sM = gt(sMr)
        sA = gt(side(mx, my, PX64 - mx, PY64 - my, ax64, ay64)); sB = gt(side(mx, my, PX64 - mx, PY64 - my, bx64, by64))
        eM = zm + 42.0; aM = c.relu(sMr) + c.relu(-sMr); den = aM + aP
        # (c.mul's first factor must stay above about -K: the magnitudes go first, the heights can be -200)
        bot = gt(c.mul(den, L['lbot'] - eM) - c.mul(aM, PZ + 56.0 - eM) + 1e-3)   # (>=: Doom shuts on topslope <= bottomslope)
        top = gt(c.mul(aM, PZ - eM) - c.mul(den, L['ltop'] - eM) + 1e-3)
        shut = OR(1.0 - L['l2s'], gt(EH - gap), AND(fdif, bot), AND(cdif, top))   # (a closed door: bottom >= top)
        sbs.append(AND(XOR(sM, sP), XOR(sA, sB), shut, L['lw']))
    sblk = [c.on(mcg[gof(m)], sbs[jof(m)]) for m in range(NI)]
    # ---- one decision token per mover: its own state by id; which of its 8 moves some line copy blocks: one read
    # over the copies that block any of them (they score 2, the token's own key 1) averages their 8 bits, so a bit is
    # non-zero exactly when some copy blocks that move; and whether some copy blocks its sight
    isdec = sum(mdq[1:], mdq[0]); isbd = I('isbdec')
    own = c.attend(mdq, mone, [MX, MY, mca, msa, bvx, bvy, M['chase'], I('mdir'), M['st'], M['tics'], I('mhp'), I('mcnt'),
                               M['troop'], M['face'], M['melee'], M['ux'], M['uy'], M['fly'], mz, M['pos'], M['spos'],
                               M['sarg'], M['atk'], M['wake']], isdec * 50.0 - 25.0, beta=1e3)
    (oX, oY, omca, omsa, obvx, obvy, ochase, odir, ost, otics, ohp, omcnt, otroop, oface, omelee, oux, ouy, ofly, oz,
     opos, ospos, osarg, oatk, owake) = own
    # floorz (see above): the highest touched opening bottom (keys 2 + bot / 256: the max wins; my own key 1: nothing
    # touched), and the nearest touched line's centre-side floor (keys 2 - distance / 32)
    imq = mdq[:NI]; isid = sum(imq[1:], imq[0])
    zt2 = [c.on(pm[m], t2P) * 2.0 + c.on(pm[m], c.sel(t2P, Lp['lbot'] / 256.0)) for m in range(NI)]   # (per monster: its pairs')
    zn = [c.on(pm[m], t0) * 2.0 - c.on(pm[m], c.sel(t0, ad / 64.0)) for m in range(NI)]
    zb = c.attend(imq, [zt2[m] + imq[m] for m in range(NI)], [c.on(ispair, Lp['lbot']), ispair], isid * 50.0 - 25.0, beta=1e5)
    zc = c.attend(imq, [zn[m] + imq[m] for m in range(NI)], [c.on(ispair, Lp['lff']), ispair,
                  c.on(ispair, c.sel(ge(sP0), Lp['lbf'] - Lp['lff'])), c.on(ispair, Lp['lfsid']),
                  c.on(ispair, c.sel(ge(sP0), Lp['lbsid'] - Lp['lfsid']))], isid * 50.0 - 25.0, beta=1e5)
    t2, tany = c.cstep(zb[1] - 0.5, S=100), c.cstep(zc[1] - 0.5, S=100)
    # its sector (msid): the side of the nearest line it touches, else the one it was in; touching none, it stands on
    # that sector's floor as it is now (P_ChangeSector: things on a lift ride it; before, the floor last seen at a line)
    osid = c.attend(mdq, mone, [I('msid')], isdec * 50.0 - 25.0, beta=1e3)[0]
    shd = [lit(1.0)] + [c.cstep(osid - 16 * k + 0.5, S=100) for k in range(1, SH)] + [lit(0.0)]
    lo_v = osid - sum(shd[1:SH], lit(0.0)) * 16.0
    sld = [lit(1.0)] + [c.cstep(lo_v - k + 0.5, S=100) for k in range(1, 16)] + [lit(0.0)]
    sdq = [c.on(isid, shd[k] - shd[k + 1]) for k in range(SH)] + [c.on(isid, sld[k] - sld[k + 1]) for k in range(16)]
    szk = [I('zh%d' % i) for i in range(SH)] + [I('zl%d' % i) for i in range(16)]
    ocf = c.attend(sdq, szk, [I('sf')], isid * 50.0 - 25.0, beta=1e3)[0]
    ncf = ocf + c.sel(tany, zc[0] + c.on(isid, zc[2]) - ocf)
    nsid = osid + c.sel(tany, zc[3] + c.on(isid, zc[4]) - osid)
    nfz = ncf + c.sel(t2, zb[0] - ncf)
    # the other imps (Doom's monsters are solid to each other, PIT_CheckThing): every mover's position and whether it is
    # a live imp, on every decision token (one equal-weight read); a step towards a live imp within 56 (each axis: the
    # boxes touch at 40, and both may step this tic) is blocked; a step away is free, so overlapping imps part
    ipos = c.attend([isdec], [ismon], [v_ for m in range(NI) for v_ in (c.on(mone[m], MX), c.on(mone[m], MY),
                    c.on(mone[m], c.cstep(I('mhp') - 0.5, S=100)))], isdec * 50.0 - 25.0, beta=1e3, share=float(NM))
    ipos = [v_ * float(NM) for v_ in ipos]
    iblk = [lit(0.0)] * 8
    for j in range(NI):
        dxj, dyj = ipos[3 * j] - oX, ipos[3 * j + 1] - oY
        reach = RAD + SPD + float(thk.MOBJ[MT[j]]['radius'] + thk.MOBJ[MT[j]]['speed'])   # (two imps: 56)
        near = AND(c.cstep(reach - c.relu(dxj) - c.relu(-dxj), S=100), c.cstep(reach - c.relu(dyj) - c.relu(-dyj), S=100),
                   c.cstep(ipos[3 * j + 2] - 0.5, S=100), 1.0 - mdq[j])
        for k, (a_, b_) in enumerate(DIRS):
            iblk[k] = iblk[k] + AND(near, c.cstep(a_ * dxj + b_ * dyj - 0.5, S=100))
    anyP = OR(*blkP)                                           # (exact 0 off the pairs)
    key = [c.on(pm[m], anyP) * 2.0 + mdq[m] if m < NI else blk[m][0] * 2.0 + mdq[m] for m in range(NM)]
    # (a monster's 8 bits from its pairs, in 8 channels every monster shares; a fireball's from the line copies)
    bits = c.attend(mdq, key, blkP + [blk[m][k] for m in range(NI, NM) for k in range(8)], isdec * 50.0 - 25.0,
                    beta=1e3, keyon=[lcopy, ispair] + mdq)
    free = [1.0 - c.cstep(c.on(isid, bits[k]) + sum((c.on(mdq[m], bits[8 + 8 * (m - NI) + k]) for m in range(NI, NM)), lit(0.0))
                          - 0.01, S=1e3) for k in range(8)]
    key = [sblk[m] * 2.0 + mdq[m] if m < NI else mdq[m] for m in range(NM)]
    see = 1.0 - c.cstep(c.attend(mdq, key, [mcp], isdec * 50.0 - 25.0, beta=1e3, keyon=[mcp] + mdq)[0] - 0.5, S=100)
    prnd = I('prnd'); mi = sum((mdq[m] * float(m) for m in range(1, NM)), lit(0.0))   # which mover
    wrap = lambda r: r - 256.0 * c.cstep(r - 255.5, S=100)
    RL_ = thk.read(c, 'rnds', wrap(prnd + mi), isdec)       # every draw this token makes, in one read (thinker.ROLLS)
    roll = lambda off, f: RL_[f'{f}_{int(off)}']
    PX, PY = I('px') * SC, I('py') * SC
    PALIVE = c.cstep(I('hp') - 0.5, S=100)                     # the player is solid and a target while alive
    # ======== an imp: Doom's A_Chase walk. It keeps its direction (movedir) while its movecount lasts and the step is
    # free; else P_NewChaseDir: towards the player diagonally, then the two axes (swapped when P_Random() > 200 or
    # the y distance is the larger), then its old direction, then all 8 in a random order, then turning around; never
    # the reverse of the old direction before that. A step is free when no line blocks it and it does not run into
    # the player (Doom's player is solid: boxes 20 + 16). A new direction draws a new movecount (P_Random() % 16).
    is_ = lambda a, k: c.cstep(a - k + 0.5, S=100) - c.cstep(a - k - 0.5, S=100)
    dxp, dyp = PX - oX, PY - oY
    lfree0 = free[0]                                           # (a fireball: only lines stop it; the player it hits)
    for k, (a_, b_) in enumerate(DIRS):                        # not into the player
        qx, qy = oX + SPD * a_ - PX, oY + SPD * b_ - PY
        bump = AND(c.cstep(RAD + ct.R - c.relu(qx) - c.relu(-qx), S=100), c.cstep(RAD + ct.R - c.relu(qy) - c.relu(-qy), S=100), PALIVE)
        free[k] = AND(free[k], 1.0 - bump, 1.0 - c.cstep(iblk[k] - 0.5, S=100))
    oh = lambda d: [is_(d, float(k)) for k in range(8)]       # a direction (0..7; 8: none) as 8 flags
    free_at = lambda f_: sum((c.sel(f_[k], free[k]) for k in range(8)), lit(0.0))
    odh = oh(odir); has_old = 1.0 - is_(odir, 8.0)
    keep = AND(ochase, c.cstep(omcnt - 0.5, S=100), has_old, free_at(odh))
    turn = [odh[(k + 4) % 8] for k in range(8)]               # the reverse of the old direction, as flags
    ex, wx = c.cstep(dxp - 10.0, S=100), c.cstep(-dxp - 10.0, S=100)
    ny_, sy_ = c.cstep(dyp - 10.0, S=100), c.cstep(-dyp - 10.0, S=100)
    d1 = [ex, 0, 0, 0, wx, 0, 0, 0]; d2 = [0, 0, ny_, 0, 0, 0, sy_, 0]
    diag = [0, AND(ex, ny_), 0, AND(wx, ny_), 0, AND(wx, sy_), 0, AND(ex, sy_)]
    swap = c.cstep(roll(60.0, 'v') - 200.5, S=100) + c.cstep(c.relu(dyp) + c.relu(-dyp) - c.relu(dxp) - c.relu(-dxp), S=100)
    swap = c.cstep(swap - 0.5, S=100)
    lit_ = lambda v: v if isinstance(v, E) else lit(float(v))
    mix = lambda f_, g_, s_: [c.sel(s_, lit_(g_[k])) + c.sel(1.0 - s_, lit_(f_[k])) for k in range(8)]
    first, second = mix(d1, d2, swap), mix(d2, d1, swap)
    rev = c.cstep(roll(80.0, 'v2') - 0.5, S=100)              # the search's order (P_Random() & 1)
    unturn = lambda f_: [c.sel(1.0 - turn[k], lit_(f_[k])) for k in range(8)]
    search = [[lit(1.0) if k == j else lit(0.0) for k in range(8)] for j in range(8)]
    search = [mix(search[j], search[7 - j], rev) for j in range(8)]
    tries = [unturn(diag), unturn(first), unturn(second), odh] + [unturn(s_) for s_ in search] + [turn]
    found, ndh = lit(0.0), [lit(0.0)] * 8
    for f_ in tries:                                            # the first try that is a direction and free
        take = AND(free_at(f_), 1.0 - found)
        ndh = [ndh[k] + c.sel(take, lit_(f_[k])) for k in range(8)]; found = found + take
    new = AND(ochase, 1.0 - keep)
    dh = [c.sel(keep, odh[k]) + c.sel(new, ndh[k]) for k in range(8)]    # the direction it steps in (flags)
    moved = c.cstep(sum(dh, lit(0.0)) - 0.5, S=100)
    nx = oX + sum((c.sel(dh[k], SPD * a_) for k, (a_, b_) in enumerate(DIRS)), lit(0.0))
    ny = oY + sum((c.sel(dh[k], SPD * b_) for k, (a_, b_) in enumerate(DIRS)), lit(0.0))
    ndir = odir + c.sel(new, sum((ndh[k] * float(k) for k in range(8)), lit(0.0)) + 8.0 * (1.0 - found) - odir)
    nmcnt = omcnt + c.sel(keep, lit(-1.0)) + c.sel(new, c.sel(found, roll(120.0, 'v15')) - omcnt)
    # after an attack (MF_JUSTATTACKED) Doom's next A_Chase picks a new direction, which draws a new movecount: so it
    # walks a while before it may attack again (else, movecount 0, it would attack at every chase)
    nmcnt = nmcnt + c.sel(oatk, roll(140.0, 'v15') - nmcnt); ndir = ndir + c.sel(oatk, 8.0 - ndir)
    # face the way it steps (Doom turns 45 degrees a step towards movedir); while attacking (A_FaceTarget,
    # A_TroopAttack) face the player exactly
    fx = sum((c.sel(dh[k], a_ / np.hypot(a_, b_)) for k, (a_, b_) in enumerate(DIRS)), lit(0.0))
    fy = sum((c.sel(dh[k], b_ / np.hypot(a_, b_)) for k, (a_, b_) in enumerate(DIRS)), lit(0.0))
    ica = omca + c.sel(moved, fx - omca); isa = omsa + c.sel(moved, fy - omsa)
    ica = ica + c.sel(oface, oux - ica); isa = isa + c.sel(oface, ouy - isa)
    # damage taken (Doom's P_DamageMobj): the sum of every hit on it (thinker.sum_read), then health, and a jump to
    # the pain row (P_Random() < painchance) or the death row (health <= 0), taken next tic
    if hasattr(c, 'shot'):
        dl_ = thk.sum_read(c, mdq, [c.shot['h'][m] if m < NI else lit(0.0) for m in range(NM)], c.shot['dmg'], c.shot['who'])
        dsum = sum((c.on(mdq[m], dl_[m]) for m in range(NI)), lit(0.0))
    else: dsum = lit(0.0)
    alive = c.cstep(ohp - 0.5, S=100)
    hurt = AND(alive, c.cstep(dsum - 0.5, S=100))
    nhp = ohp - c.sel(alive, dsum)
    dies = AND(alive, c.cstep(0.5 - nhp, S=100))
    pain = AND(hurt, 1.0 - dies, c.cstep(dq(lambda i: i['painchance']) - 0.5 - roll(1.0, 'v'), S=100))
    ist = ost + c.sel(dies, dq(lambda i: thk.SID[i['death']]) - ost) + c.sel(pain, dq(lambda i: thk.SID[i['pain']]) - ost)
    itics = otics + c.sel(dies + pain, -otics)
    # A_TroopAttack: in melee range a scratch, (P_Random() % 8 + 1) * 3, else the fireball (thrown below)
    scratch = AND(otroop, omelee, alive); throw = AND(otroop, 1.0 - omelee, alive)
    dmg = (roll(40.0, 'v8') + 1.0) * 3.0
    # A_SargAttack: in melee range a bite, (P_Random() % 10 + 1) * 4
    bite = AND(osarg, omelee, alive); dbite = (roll(30.0, 'v10') + 1.0) * 4.0
    # A_PosAttack (one bullet), A_SPosAttack (three pellets): each along the aim turned by (P_Random() - P_Random()) << 20
    # (BAM: 360 / 4096 degrees a unit), damage (P_Random() % 5 + 1) * 3. It hits the player when the monster sees it
    # (P_AimLineAttack found it) and the bullet passes within its radius (16): |spread| * distance * 2 pi / 4096 < 16
    # (small angles: within 2.5% at the widest spread, 22 degrees, where only point blank hits)
    hdx, hdy = PX - oX, PY - oY; hax, hay = c.relu(hdx) + c.relu(-hdx), c.relu(hdy) + c.relu(-hdy)
    hdist = hax + hay - 0.5 * (hax - c.relu(hax - hay))
    hits, dhit = [], lit(0.0)
    for j, (o1, o2, o3) in enumerate(((50.0, 70.0, 90.0), (160.0, 180.0, 200.0), (210.0, 230.0, 250.0))):
        sp_ = roll(o1, 'v') - roll(o2, 'v'); asp = c.relu(sp_) + c.relu(-sp_)
        on_ = c.cstep(opos + ospos - 0.5, S=100) if j == 0 else ospos
        h_ = AND(on_, alive, see, PALIVE, c.cstep(16.0 * 4096.0 / (2.0 * np.pi) / 1000.0 - c.mul(asp, hdist) / 1000.0, S=100))
        hits.append(h_); dhit = dhit + c.sel(h_, (roll(o3, 'v5') + 1.0) * 3.0)
    # ======== a fireball: its owner's throw (P_SpawnMissile: at the imp, 32 up, half a step out), else its flight
    mob = [I('mob%d' % m) for m in range(NI)]
    sp = c.attend(mob, mdq[:NI], [throw, oX + 5.0 * oux, oY + 5.0 * ouy, oz + 32.0, oux, ouy], isbd * 50.0 - 25.0, beta=1e3)
    spawn = c.cstep(sp[0] - 0.5, S=100)
    bnx, bny = oX + obvx, oY + obvy                            # where it flies to (if nothing is in the way)
    PZ = I('pz')
    touch = AND(c.cstep(BR + ct.R - (c.relu(bnx - PX) + c.relu(PX - bnx)), S=100),
                c.cstep(BR + ct.R - (c.relu(bny - PY) + c.relu(PY - bny)), S=100),
                c.cstep(PZ + ct.HT_ - oz, S=100), c.cstep(oz + BH - PZ, S=100), PALIVE)
    phit = AND(ofly, touch)
    boom = AND(ofly, OR(1.0 - lfree0, touch), 1.0 - spawn)
    fly_on = AND(ofly, 1.0 - boom, 1.0 - spawn)
    bst = ost + c.sel(spawn, thk.SID[BI['fly']] - ost) + c.sel(boom, thk.SID[BI['death']] - ost)
    btics = otics + c.sel(spawn + boom, -otics)
    bxx = oX + c.sel(fly_on, obvx) + c.sel(spawn, sp[1] - oX); byy = oY + c.sel(fly_on, obvy) + c.sel(spawn, sp[2] - oY)
    bca = omca + c.sel(spawn, sp[4] - omca); bsa = omsa + c.sel(spawn, sp[5] - omsa)
    bz = oz + c.sel(spawn, sp[3] - oz)
    # ======== the decision, by kind (isbdec: a fireball's decision token)
    pick = lambda b_, i_: c.on(isbd, b_) + c.on(1.0 - isbd, i_)
    c.output('nmst', pick(bst, ist)); c.output('nmtics', pick(btics, itics))
    # its sound (thinker.SOUNDS): death, pain, the attack (zombie pistol, sergeant shotgun, imp claw or fireball
    # launch, demon bite), waking (sight), else now and then while chasing (A_Chase: P_Random() < 3); a fireball's
    # burst (P_ExplodeMissile)
    S_ = thk.SND; isnd, left = lit(0.0), lit(1.0)
    for f_, v_ in ((dies, dq(lambda i: i['sdeath'])), (AND(pain, 1.0 - dies), dq(lambda i: i['spain'])),
                   (AND(opos, alive), lit(S_['pistol'])), (AND(ospos, alive), lit(S_['shotgn'])), (scratch, lit(S_['claw'])),
                   (throw, lit(S_['firsht'])), (AND(osarg, alive), lit(S_['sgtatk'])), (AND(owake, alive), dq(lambda i: i['ssee'])),
                   (AND(ochase, alive, c.cstep(2.5 - roll(100, 'v'), S=100)), dq(lambda i: i['sact']))):
        hit_ = c.cstep(f_ - (1.0 - left) - 0.5, S=100); isnd = isnd + c.sel(hit_, v_); left = left - f_   # (none before it)
    c.output('nmsnd', pick(c.sel(boom, lit(S_['firxpl'])), isnd))
    c.output('nmx', pick(bxx, nx) / SC); c.output('nmy', pick(byy, ny) / SC)
    c.output('nmca', pick(bca, ica)); c.output('nmsa', pick(bsa, isa))
    c.output('nmhp', pick(ohp, nhp)); c.output('nmcnt', pick(lit(0.0), nmcnt)); c.output('nmz', pick(bz, nfz))
    c.output('nmcf', pick(lit(0.0), ncf)); c.output('nmsid', pick(lit(0.0), nsid))
    c.output('nmdir', pick(lit(8.0), ndir))
    c.output('nmsee', pick(lit(0.0), see))                    # (an imp's sight of the player, used next tic)
    for k in range(8): c.output('dbg_free%d' % k, free[k])
    c.output('dbg_dsum', dsum)
    # what hurts the player this tic (summed on the player's last token): a scratch or a fireball's hit, from where
    c.kill = dict(take=c.on(isdec, c.on(1.0 - isbd, dies)), src=isdec)   # (an imp's death this tic: the kill count)
    mhit = c.cstep(scratch + bite + sum(hits, lit(0.0)) - 0.5, S=100)
    hitp = pick(phit, mhit)
    dall = pick(dmg, c.sel(scratch, dmg) + c.sel(bite, dbite) + dhit)
    c.pdmg = dict(hit=c.on(isdec, hitp), dmg=c.on(isdec, c.sel(hitp, dall)), dx=c.on(isdec, c.sel(hitp, oX - PX)),
                  dy=c.on(isdec, c.sel(hitp, oY - PY)), src=isdec)


DOORSPEED, DOORWAIT, BLAZE, LIFTSPEED, LIFTWAIT, FLOORSPEED = 2.0, 150.0, 8.0, 4.0, 105.0, 1.0   # Doom's (p_spec.h)
USERANGE = 64.0
# per sector: Doom's sector thinkers as a mode (0 none; door: 1 opening, 2 waiting open, 3 closing, 4 opening to stay,
# 5 open for good; lift: 6 lowering, 7 waiting low, 8 rising; 9 a floor lowering for good), its timer and speed
WMODES = 10


def fx_stage(c):
    """The shot's effects (P_SpawnPuff, P_SpawnBlood, P_MobjThinker), on NFX decision tokens after the shot, one per
    effect sprite (two sets of the 7 pellets). A token whose pellet spawned this tic in its set (the shot's set before
    the toggle) starts it: a puff (a line or a barrel stopped the bullet) at PUFF1, tics 4 - (P_Random() & 3) (at
    least 1), melee at PUFF3 (4 tics); blood at BLOOD1 (C, 8 - draw) for damage >= 13, BLOOD2 (B, 8) for 9-12,
    BLOOD3 (A, 8) below. Then (also a just-spawned one: its thinker runs in the same tic) one think: a puff rises 1
    a tic (NOGRAVITY); blood moves by its momz (from 2), to the floor (its monster's) and stops, else falls (momz 0
    -> -2, else -1); the tics run down and the next state follows (puff A B C D, blood C B A), then it is gone.
    The result goes to its sprite (picture row fxr: its type's row + frame x 8; gone: the puff's empty row)."""
    I = lambda n: ct.inp(c, n)
    AND = lambda *f: c.cstep(sum(f[1:], f[0]) - (len(f) - 0.5), S=100)
    is_ = lambda a, k: c.cstep(a - k + 0.5, S=100) - c.cstep(a - k - 0.5, S=100)
    import texdata as td
    NFX = td.NFX; isfd = I('isfxd'); fq = [I('fxq%d' % k) for k in range(NFX)]
    q_ = isfd * 50.0 - 25.0
    own = c.attend(fq, [I('fxo%d' % k) for k in range(NFX)], [I(k) for k in ('ax', 'ay', 'fz', 'fvz', 'ffl', 'fxkd', 'fxfr', 'fxt')],
                   q_, beta=1e3)
    R = c.shot['fx']
    rec = c.attend([lit(1.0)], [c.shot['who']], [v_ for r_ in R for v_ in (r_['a'], r_['b'], r_['x'], r_['y'], r_['z'], r_['fl'],
                                                                          r_['t'], r_['dmg'], r_['mel'])] + [I('fxset')], q_, beta=1e3)
    fj = [I('fxj%d' % j) for j in range(7)]                   # this token's pellet (one-hot) and set
    pick = lambda i: sum((c.on(fj[j], rec[9 * j + i]) for j in range(7)), lit(0.0))
    a_, b_, x_, y_, z_, fl_, t_, dmg, mel = (pick(i) for i in range(9))
    spawn = AND(c.cstep(a_ - 0.5, S=100), 1.0 - is_(rec[-1] - I('fxs'), 1.0) - is_(I('fxs') - rec[-1], 1.0))
    # the spawned state (before its first think)
    tp, tb = 4.0 - t_, 8.0 - t_                               # (draw <= 3: never below 1)
    hi_ = c.cstep(dmg - 12.5, S=100); mid = c.cstep(dmg - 8.5, S=100) - hi_
    puff = 1.0 - c.cstep(b_ - 0.5, S=100)
    sk = 1.0 + c.sel(1.0 - puff, lit(1.0))                    # kind: 1 puff, 2 blood
    sfr = c.sel(puff, c.sel(mel, lit(2.0))) + c.sel(1.0 - puff, 2.0 * hi_ + mid)
    st_ = c.sel(puff, 4.0 + c.sel(1.0 - mel, tp - 4.0)) + c.sel(1.0 - puff, 8.0 + c.sel(hi_, tb - 8.0))
    sv = 1.0 + c.sel(1.0 - puff, lit(1.0))                    # momz: 1 (a puff's rise), 2 (blood)
    ox, oy, oz, ovz, ofl, okd, ofr, ot = own
    pickv = lambda a1, a2: a2 + c.sel(spawn, a1 - a2)
    X, Y, Z, VZ, FL, KD, FR, T = (pickv(*p_) for p_ in ((x_, ox), (y_, oy), (z_, oz), (sv, ovz), (fl_, ofl), (sk, okd), (sfr, ofr), (st_, ot)))
    live = c.cstep(KD - 0.5, S=100); isp = is_(KD, 1.0); isb = is_(KD, 2.0)
    # one think: z, then the tics
    z1 = Z + c.sel(isp, lit(1.0)) + c.sel(isb, VZ)
    low = AND(isb, c.cstep(FL - z1 + 0.5, S=100))                       # blood at or below its floor
    z1 = z1 + c.sel(low, FL - z1)
    vz1 = VZ + c.sel(AND(isb, 1.0 - low), c.sel(is_(VZ, 0.0), lit(-2.0)) + c.sel(1.0 - is_(VZ, 0.0), lit(-1.0))) - c.sel(low, VZ)
    t1 = T - c.sel(live, lit(1.0)); nxt = AND(live, is_(t1, 0.0))
    fr1 = FR + c.sel(AND(nxt, isp), lit(1.0)) - c.sel(AND(nxt, isb), lit(1.0))
    gone = c.cstep(c.sel(isp, c.cstep(fr1 - 3.5, S=100)) + c.sel(isb, c.cstep(-0.5 - fr1, S=100)) - 0.5, S=100)
    kd1 = c.sel(1.0 - gone, KD)
    t1 = t1 + c.sel(nxt, c.sel(isp, lit(4.0)) + c.sel(isb, lit(8.0)))
    base = spr_base(); bp, bb = float(base[td.PUFF]), float(base[td.BLOOD])
    row = c.sel(is_(kd1, 1.0), bp + 8.0 * fr1) + c.sel(is_(kd1, 2.0), bb + 8.0 * fr1) + c.sel(1.0 - c.cstep(kd1 - 0.5, S=100), lit(bp + 32.0))
    for k, v_ in (('nfxx', X), ('nfxy', Y), ('nfxz', z1), ('nfxvz', vz1), ('nfxfl', FL), ('nfxkd', kd1), ('nfxfr', fr1),
                  ('nfxt', t1), ('nfxr', row)):
        c.output(k, c.on(isfd, v_))


def world_stage(c):
    """Doors and lifts: Doom's sector thinkers (T_VerticalDoor, T_PlatRaise, T_MoveFloor) on one decision token per
    sector (after everything else). The triggers come from the line copies: the use button (P_UseLines: the line a
    64-unit ray from the player crosses, from its front side, with a usable special: a manual door opens its back
    sector, a switch the sectors with its tag) and walking over a line (the player's last step crossed it: lifts,
    doors that open for good). Each decision token reads its own sector's state by id and the two events, and outputs
    the next heights, mode, timer and speed; the host copies them back into the sector token (af.FEED), and every
    wall, line copy and the player's collision read the sector tokens, so the world follows. MVP: no keys (the
    blue-key doors stay locked), no exit, monsters do not open doors, a closing door reopens when the player stands
    in its sector's box (Doom: when a thing is crushed)."""
    I = lambda n: ct.inp(c, n)
    EPS = ct.EPS
    gt = lambda a, eps=EPS: c.step(c.clamp1((a - eps) * 100.0), S=1e3)   # a > 0
    ge = lambda a, eps=EPS: c.step(c.clamp1((a + eps) * 100.0), S=1e3)   # a >= 0
    AND = lambda *f: c.cstep(sum(f[1:], f[0]) - (len(f) - 0.5), S=100)
    OR = lambda *f: c.cstep(sum(f[1:], f[0]) - 0.5, S=100)
    XOR = lambda a_, b_: OR(AND(a_, 1.0 - b_), AND(b_, 1.0 - a_))
    pmul = lambda u, b: c.mul(c.relu(u), b) - c.mul(c.relu(-u), b)
    is_ = lambda a, k: c.cstep(a - k + 0.5, S=100) - c.cstep(a - k - 0.5, S=100)    # a == k (whole numbers)
    lcopy, issd = I('lcopy'), I('issd')
    I('issec')                                                 # (the sector tokens' flag: the host writes their state)
    lax, lay, lbx, lby, ldx, ldy, lw = (I(k) for k in ('lax', 'lay', 'lbx', 'lby', 'ldx', 'ldy', 'lw'))
    PX, PY, OX, OY = I('px') * SC, I('py') * SC, I('opx') * SC, I('opy') * SC
    ca, sa = I('ca'), I('sa')
    # ---- on the line copies: the use ray P -> P + 64 (ca, sa), entering from the line's front (Doom never uses a
    # back side), and the last step O -> P crossing it (either way)
    side = lambda x_, y_: pmul(y_ - lay, ldx) - pmul(x_ - lax, ldy)          # >= 0: the back side
    sP = side(PX, PY)
    sQ = sP + c.mul(ldx, USERANGE * sa) - c.mul(ldy, USERANGE * ca)
    ends = lambda x_, y_, dx_, dy_: XOR(ge(pmul(lay - y_, dx_) - pmul(lax - x_, dy_)), ge(pmul(lby - y_, dx_) - pmul(lbx - x_, dy_)))
    locked = sum((c.on(I(l_), 1.0 - I(k_)) for l_, k_ in (('lkb', 'kb'), ('lky', 'ky'), ('lkr', 'kr'))), lit(0.0))   # no key
    used = AND(1.0 - ge(sP), ge(sQ), ends(PX, PY, ca, sa), lw, I('luse'), I('buse'), 1.0 - locked)
    adist = c.relu(sP) + c.relu(-sP)                                         # (the nearest used line wins)
    keyU = c.on(lcopy, used) * 2.0 - c.on(lcopy, c.sel(used, adist / 128.0)) + issd
    sO = side(OX, OY)
    walked = AND(XOR(ge(sO), ge(sP)), ends(OX, OY, PX - OX, PY - OY), lw, I('lwalk'), 1.0 - I('ptel'))   # (not across a teleport's jump)
    keyW = c.on(lcopy, walked) * 2.0 + issd
    # ---- on every decision token: the events (nothing happened: its own key wins, its values are 0)
    ev = c.attend([lit(1.0)], [keyU], [c.on(lcopy, I(k)) for k in ('lcopy', 'ldr', 'lfast', 'lsw', 'lfl', 'lbid', 'ltag', 'lsd',
                                                                     'ldstay', 'lfh', 'lf8')],
                  issd * 50.0 - 25.0, beta=1e3)
    wv = c.attend([lit(1.0)], [keyW], [c.on(lcopy, I(k)) for k in ('lcopy', 'lwl', 'lwd', 'ltag', 'lwf', 'lfast', 'ldstay', 'lfh', 'lf8')],
                  issd * 50.0 - 25.0, beta=1e3)
    # its own sector's state, by id
    own = c.attend([I('dzh%d' % i) for i in range(SH)] + [I('dzl%d' % i) for i in range(16)],
                   [I('zh%d' % i) for i in range(SH)] + [I('zl%d' % i) for i in range(16)],
                   [I(k) for k in ('sf', 'sc', 'smode', 'stimer', 'sspd', 'sfound', 'slev', 'slc', 'sdest')], issd * 50.0 - 25.0, beta=1e3)
    sf, sc, mode, timer, spd, sfound, lev0, lc0, dest = own
    # ---- lights (T_LightFlash, T_StrobeFlash): the count runs down; when it runs out the level toggles and a new count
    # starts: a flash goes dark for (P_Random() & 7) + 1 tics, bright for (P_Random() & 64) + 1; a strobe bright for 5,
    # dark for its dark time. Only while the level runs (not in the tally).
    llt, lmx, lmn = I('llt'), I('lmx'), I('lmn')
    runs = AND(c.cstep(llt - 0.5, S=100), c.cstep(0.5 - I('wis'), S=100))
    fl_ = is_(llt, 1.0); tog = AND(runs, is_(lc0, 1.0)); atmax = is_(lev0 - lmx, 0.0)
    ri = I('prnd') + I('lro'); ri = ri - 256.0 * c.cstep(ri - 255.5, S=100)
    RL = thk.read(c, 'rnd', ri, issd)
    newc = c.sel(fl_, c.sel(atmax, RL['v8']) + c.sel(1.0 - atmax, RL['v64']) + 1.0) +            c.sel(1.0 - fl_, c.sel(atmax, I('ldk')) + c.sel(1.0 - atmax, lit(5.0)))
    nlev = lev0 + c.sel(tog, c.sel(atmax, lmn - lmx) + c.sel(1.0 - atmax, lmx - lev0))
    nlc = lc0 + c.sel(tog, newc - lc0) - c.sel(AND(runs, 1.0 - tog), lit(1.0))
    c.output('nslev', c.on(issd, nlev)); c.output('nslc', c.on(issd, nlc))
    # a secret (special 9) is found when the player stands on its floor (P_PlayerInSpecialSector: alive, z == floor)
    live = c.cstep(I('hp') - 0.5 - 2.0 * c.cstep(I('wis') - 0.5, S=100), S=100)
    onfl = c.cstep(c.cstep(I('pz') - sf + 0.5, S=100) + c.cstep(sf - I('pz') + 0.5, S=100) - 1.5, S=100)
    c.output('nsfound', c.on(issd, c.cstep(sfound + c.cstep(I('ssec') + is_(I('psid'), I('sdid')) + onfl + live - 3.5, S=100) - 0.5, S=100)))
    # the exits (G_ExitLevel, G_SecretExitLevel): a switch (11; 51 secret) used or a line (52; 124 secret) walked over
    xit = OR(AND(used, I('lexit')), AND(walked, I('lwexit')))
    c.exit_used = c.on(lcopy, xit); c.exit_secret = c.on(lcopy, AND(xit, I('lsx')))   # (read by the player's last token)
    # switches (P_ChangeSwitchTexture, P_StartButton): on the switch line's copy, used -> on; an SR switch (62) goes
    # back after 35 tics (BUTTONTIME); the host copies swon to the wall token, which shows the SW2 texture
    isswc, swon, swt = I('isswc'), I('swon'), I('swt')
    press = c.on(isswc, AND(used, 1.0 - swon))
    back = c.on(isswc, is_(swt, 1.0))
    c.output('nswon', c.on(isswc, swon + press - back))
    c.output('nswsnd', c.on(isswc, c.sel(press, lit(thk.SND['swtchn']) + c.sel(I('lexit'), lit(thk.SND['swtchx'] - thk.SND['swtchn'])))))
    c.output('nswt', c.on(isswc, c.sel(press, I('lsrep') * 35.0) + c.relu(swt - 1.0)))
    sdid, stag = I('sdid'), I('stag')
    hastag = c.cstep(stag - 0.5, S=100)
    eu, ew = c.cstep(ev[0] - 0.5, S=100), c.cstep(wv[0] - 0.5, S=100)
    mine_id = is_(ev[5], sdid); mine_tagU = AND(hastag, is_(ev[6], stag)); mine_tagW = AND(hastag, is_(wv[3], stag))
    m = [is_(mode, float(k)) for k in range(WMODES)]
    tman = AND(eu, ev[1], mine_id)                             # a manual door (its back sector)
    tdoor = OR(tman, AND(eu, ev[7], mine_tagU))                # ... or a switch's (the tagged sectors)
    start_open = AND(tdoor, OR(m[0], m[3]))                    # open (a closing one reverses)
    close_now = AND(tman, 1.0 - ev[8], m[2])                   # a manual one used again while open: it closes
    wdoor = AND(ew, wv[2], mine_tagW, OR(m[0], m[3]))          # walked over
    lift = AND(OR(AND(eu, ev[3], mine_tagU), AND(ew, wv[1], mine_tagW)), m[0])
    floU = AND(eu, ev[4], mine_tagU, m[0]); floW = AND(ew, wv[4], mine_tagW, m[0]); flo = OR(floU, floW)
    stay = c.sel(start_open, ev[8]) + c.sel(wdoor, wv[6])      # (it stays open: mode 4, else 1)
    ffh = c.sel(floU, ev[9]) + c.sel(floW, wv[7]); ff8 = c.sel(floU, ev[10]) + c.sel(floW, wv[8])
    lfast_ = c.sel(AND(eu, ev[3]), ev[2]) + c.sel(AND(ew, wv[1]), wv[5])
    trig = start_open + close_now + wdoor + lift + flo
    # ---- one tic of motion in the mode it had (not on the tic it is triggered)
    top, low, home = I('sdtop'), I('slow'), I('shome')
    upm = AND(OR(m[1], m[4]), 1.0 - trig)
    up_hit = ge(sc + spd - top)
    nsc_up = sc + spd - c.relu(sc + spd - top)
    pin = AND(gt(PX - I('sbx0')), gt(I('sbx1') - PX), gt(PY - I('sby0')), gt(I('sby1') - PY))   # the player under it
    downm = AND(m[3], 1.0 - trig)
    reopen = AND(downm, pin)
    down_hit = ge(sf - (sc - spd))
    nsc_dn = sc - spd + c.relu(sf - (sc - spd))
    tdone = c.cstep(1.5 - timer, S=100)                        # the countdown ends this tic
    w2 = AND(m[2], 1.0 - trig); w7 = m[7]
    ldn = m[6]; l_hit = ge(low - (sf - spd)); nsf_ldn = sf - spd + c.relu(low - (sf - spd))   # (spd: set when it starts)
    lup = m[8]; u_hit = ge(sf + spd - home); nsf_lup = sf + spd - c.relu(sf + spd - home)
    fdn = m[9]; f_hit = ge(dest - (sf - spd)); nsf_fdn = sf - spd + c.relu(dest - (sf - spd))   # (to dest; above: at once)
    nsc = sc + c.sel(upm, nsc_up - sc) + c.sel(AND(downm, 1.0 - reopen), nsc_dn - sc)
    nsf = sf + c.sel(ldn, nsf_ldn - sf) + c.sel(lup, nsf_lup - sf) + c.sel(fdn, nsf_fdn - sf)
    nmode = mode + c.sel(start_open, 1.0 - mode) + c.sel(close_now, 3.0 - mode) + c.sel(wdoor, 1.0 - mode) + 3.0 * stay + \
        c.sel(lift, 6.0 - mode) + c.sel(flo, 9.0 - mode) + \
        c.sel(AND(upm, up_hit), lit(1.0)) + c.sel(AND(w2, tdone), lit(1.0)) + \
        c.sel(AND(downm, 1.0 - reopen, down_hit), lit(-3.0)) + c.sel(reopen, lit(-2.0)) + \
        c.sel(AND(ldn, l_hit), lit(1.0)) + c.sel(AND(w7, tdone), lit(1.0)) + c.sel(AND(lup, u_hit), lit(-8.0)) + \
        c.sel(AND(fdn, f_hit), lit(-9.0))
    ntimer = c.sel(OR(w2, w7), timer - 1.0) + c.sel(AND(upm, m[1], up_hit), lit(DOORWAIT)) + c.sel(AND(ldn, l_hit), lit(LIFTWAIT))
    nspd = spd + c.sel(start_open, ev[2] * (BLAZE - DOORSPEED) + DOORSPEED - spd) + c.sel(wdoor, wv[5] * (BLAZE - DOORSPEED) + DOORSPEED - spd) + \
        c.sel(lift, LIFTSPEED + lfast_ * LIFTSPEED - spd) + c.sel(flo, FLOORSPEED + ff8 * (4.0 * FLOORSPEED - FLOORSPEED) - spd)
    ndest = dest + c.sel(flo, low + c.sel(ffh, I('shigh') - low) + 8.0 * ff8 - dest)
    for k, v in (('nsf', nsf), ('nsc', nsc), ('nsmode', nmode), ('nstimer', ntimer), ('nsspd', nspd), ('nsdest', ndest)):
        c.output(k, c.on(issd, v))
    # their sounds (EV_DoDoor, T_VerticalDoor, T_PlatRaise, T_MoveFloor): a door opening or closing (a blazing one its
    # own), a lift starting or stopping, a floor moving (every 8th tic)
    S_ = thk.SND; isop = lambda m_: is_(m_, 1.0) + is_(m_, 4.0); blz = c.cstep(nspd - 4.0, S=100)
    sd_ = c.sel(AND(c.cstep(isop(nmode) - 0.5, S=100), 1.0 - isop(mode)), lit(S_['doropn']) + c.sel(blz, lit(S_['bdopn'] - S_['doropn']))) + \
          c.sel(AND(is_(nmode, 3.0), 1.0 - is_(mode, 3.0)), lit(S_['dorcls']) + c.sel(blz, lit(S_['bdcls'] - S_['dorcls']))) + \
          c.sel(AND(c.cstep(is_(nmode, 6.0) + is_(nmode, 8.0) - 0.5, S=100), 1.0 - is_(nmode - mode, 0.0)), lit(S_['pstart'])) + \
          c.sel(AND(c.cstep(is_(mode, 6.0) + is_(mode, 8.0) - 0.5, S=100), c.cstep(is_(nmode, 7.0) + is_(nmode, 0.0) - 0.5, S=100)), lit(S_['pstop'])) + \
          c.sel(AND(is_(nmode, 9.0), sum((is_(I('lmod'), float(k_)) for k_ in (0, 8, 16, 24)), lit(0.0))), lit(S_['stnmov']))
    c.output('nssnd', c.on(issd, sd_))
    c.output('nopx', I('px')); c.output('nopy', I('py'))      # the step's start, next tic (walk-over lines)


def shot_stage(c):
    """The player's weapons (Doom's p_pspr.c), on one shot token after the pixels. The weapon thinker runs the ready
    weapon's rows (thinker.WEAPONS): A_WeaponReady lowers it when another is pending or the player is dead, else fires
    while fire is held and there is ammo (P_CheckAmmo: none -> the best weapon with ammo becomes pending, and this one
    lowers); A_Lower drops it 6 a tic and at the bottom swaps in the pending one (its raise rows); A_Raise lifts it 6 a
    tic, then its ready row; A_ReFire fires again while fire is held (the pistol then spreads). Hits are reads of the
    shot ray tokens (each pellet's angle (P_Random() - P_Random()) << 18, at the autoaim slope; melee: ray 8, slope
    0, within 64): the first shootable thing hit (0: a line stopped it) and its depth. Damage: pistol and shotgun pellets 5 (P_Random() % 3 + 1), fist (P_Random() % 10 + 1) * 2 (x10 berserk),
    chainsaw (P_Random() % 10 + 1) * 2. Sets c.shot: per monster "hit" and its damage, and the token."""
    I = lambda n: ct.inp(c, n)
    isshot = I('isshot')
    AND = lambda *f: c.cstep(sum(f[1:], f[0]) - (len(f) - 0.5), S=100)
    OR = lambda *f: c.cstep(sum(f[1:], f[0]) - 0.5, S=100)
    is_ = lambda a, k: c.cstep(a - k + 0.5, S=100) - c.cstep(a - k - 0.5, S=100)
    WP = thk.WEAPONS; NWP = len(WP)
    am, sh, fire_b, wpn, wpend, wdy0 = I('am'), I('sh'), I('bfire'), I('wpn'), I('wpend'), I('wdy')
    ws = [is_(wpn, float(k)) for k in range(NWP)]                 # the ready weapon, one-hot
    row = lambda key, sel_: sum((sel_[k] * float(thk.SID[WP[k][key]]) for k in range(NWP)), lit(0.0))
    alive = c.cstep(I('hp') - 0.5, S=100); play = c.cstep(0.5 - I('wis'), S=100)
    owns = [lit(1.0), lit(1.0), I('wsg'), I('wcs')]
    hasam = [lit(1.0), c.cstep(am - 0.5, S=100), c.cstep(sh - 0.5, S=100), lit(1.0)]
    have = sum((c.sel(ws[k], hasam[k]) for k in range(NWP)), lit(0.0))
    pend = c.cstep(float(NWP) - 0.5 - wpend, S=100)               # a weapon is pending
    # P_CheckAmmo's choice when out: shotgun (with shells), pistol (with bullets), chainsaw, fist
    b_sg = AND(owns[2], hasam[2]); b_pi = AND(1.0 - b_sg, hasam[1]); b_cs = AND(1.0 - b_sg, 1.0 - b_pi, owns[3])
    best = 2.0 * b_sg + 1.0 * b_pi + 3.0 * b_cs
    # weapon keys (P_PlayerThink, BT_CHANGE): 1 the fist (the chainsaw when owned), 2 the pistol, 3 the shotgun
    key1, key2, key3 = I('bw1'), I('bw2'), I('bw3')
    kw = c.sel(key1, 3.0 * owns[3]) + c.sel(key2, lit(1.0)) + c.sel(key3, lit(2.0))
    kok = AND(c.cstep(key1 + key2 + c.on(key3, owns[2]) - 0.5, S=100), 1.0 - is_(kw - wpn, 0.0), alive, play)
    wpend = wpend + c.sel(kok, kw - wpend)                        # (P_PlayerThink sets it before the psprites run)
    pend = c.cstep(float(NWP) - 0.5 - wpend, S=100)
    A_ = {}
    def jumps(T):
        rdy, rf = thk.action(c, T['act'], 'weaponready'), thk.action(c, T['act'], 'refire')
        A_['lower'], A_['raise'] = thk.action(c, T['act'], 'lower'), thk.action(c, T['act'], 'raise')
        fok = AND(fire_b, alive, play, have, 1.0 - pend)
        drop = AND(rdy, OR(pend, 1.0 - alive))                    # A_WeaponReady: pending or dead -> lower
        A_['fire'] = OR(AND(rdy, fok, 1.0 - drop), AND(rf, fok))
        A_['noammo'] = AND(1.0 - have, OR(AND(rdy, fire_b), rf), alive)   # P_CheckAmmo failed: the best one, lower
        A_['refire'] = AND(rf, fok)
        swap = AND(A_['lower'], c.cstep(wdy0 + 6.0 - 95.5, S=100), alive)   # A_Lower at the bottom: the pending one
        A_['swap'] = swap
        raised = AND(A_['raise'], c.cstep(6.5 - wdy0, S=100))              # A_Raise at the top: ready
        nws = [is_(wpend, float(k)) for k in range(NWP)]
        return [(c.cstep(drop + A_['noammo'] - 0.5, S=100), row('down', ws)), (A_['fire'], row('atk', ws)),
                (swap, row('up', nws)), (raised, row('ready', ws))]
    T = thk.step(c, isshot, I('wst'), I('wtics'), jumps)
    act = lambda n: thk.action(c, T['act'], n)
    fpi, fsg, fpu, fsa = act('firepistol'), act('fireshotgun'), act('punch'), act('saw')
    # the flash thinker (P_SetPsprite(ps_flash)): the pistol's or the shotgun's flash rows
    F = thk.step(c, isshot, I('fst'), I('ftics'), lambda F: [(fpi, float(thk.SID['PISTOLFLASH'])), (fsg, float(thk.SID['SGUNFLASH1']))])
    ff = is_(F['st'], float(thk.SID['PISTOLFLASH'])) + is_(F['st'], float(thk.SID['SGUNFLASH1'])) + 2.0 * is_(F['st'], float(thk.SID['SGUNFLASH2']))
    flash = c.cstep(ff - 0.5, S=100)
    wtid = thk.read(c, 'psp', T['st'] * 3.0 + ff, isshot)['tid']   # what the next frame shows
    # ---- the hits: up to 7 reads of the crosshair row by column (thinker.WROLLS: each read's draws in one read)
    prnd = I('prnd'); RW = thk.read(c, 'rndw', prnd, isshot)
    refire = I('refire'); spread0 = c.cstep(refire - 0.5, S=100)   # the pistol is accurate unless refiring
    spr = tex_data()[3]
    ids = [NL + j + 1 for j, o in enumerate(spr) if o.get('mon', thk.BALL) != thk.BALL]   # each monster's sprite id
    melee = OR(fpu, fsa)
    on_j = [OR(fpi, fsg, fpu, fsa)] + [fsg] * 6
    dmgs, hs = [], [[] for _ in ids]
    fxrec = []; FXR = thk.read(c, 'rndfx', prnd, isshot)          # (the effects' draws: z jitter, tics)
    rhit, rfx = [], []                                         # per ray: the nearest candidate's id (0: a wall) and depth
    for k_, R in enumerate(c.rays):
        got_ = c.attend([lit(1.0)], [R['key']], [R['id'], R['d']], isshot * 50.0 - 25.0, beta=1e3, keyon=R['keyon'])
        rhit.append(got_)                                      # (the hit first: damage does not wait for the effects' point)
        rfx.append(c.attend([lit(1.0)], [R['key']], R['fx'], isshot * 50.0 - 25.0, beta=1e3, keyon=R['keyon']))
        c.output('shid%d' % k_, got_[0]); c.output('shd%d' % k_, got_[1])
    for j in range(7):
        s_ = RW['v_%d' % (3 * j + 1)] - RW['v_%d' % (3 * j + 2)]
        if j == 0: s_ = c.sel(OR(spread0, fsg, fpu, fsa), s_)
        sid_, sd_ = rhit[j]
        if j == 0:                                             # (the accurate pistol: the centre ray)
            acc = 1.0 - OR(spread0, fsg, fpu, fsa)
            sid_, sd_ = (sid_ + c.sel(acc, rhit[7][0] - sid_), sd_ + c.sel(acc, rhit[7][1] - sd_))
            sid_, sd_ = (sid_ + c.sel(melee, rhit[8][0] - sid_), sd_ + c.sel(melee, rhit[8][1] - sd_))   # (slope 0)
        inr = 1.0 - c.sel(melee, c.cstep(sd_ * SC - 64.0 - 20.0, S=100))   # melee: within 64 of its edge (radius ~20)
        r3 = RW['v3_%d' % (3 * j + 3)]; r10 = RW['v10_%d' % (3 * j + 3)]
        d_ = c.sel(OR(fpi, fsg), 5.0 * (r3 + 1.0)) + c.sel(fpu, c.mul(2.0 * (r10 + 1.0), 1.0 + 9.0 * c.cstep(I('pstr') - 0.5, S=100))) + \
            c.sel(fsa, 2.0 * (r10 + 1.0))
        dmgs.append(d_)
        for m, i in enumerate(ids): hs[m].append(AND(on_j[j], inr, is_(sid_, float(i))))
        # the effect (P_SpawnPuff, P_SpawnBlood): the stop's point; melee only within 64 (a thing: of its edge)
        fx_ = rfx[j]
        if j == 0:
            fx_ = [a_ + c.sel(acc, b_ - a_) for a_, b_ in zip(fx_, rfx[7])]
            fx_ = [a_ + c.sel(melee, b_ - a_) for a_, b_ in zip(fx_, rfx[8])]
        ha_, hb_, hvd_, hx_, hy_, hz_, htz_ = fx_
        near_ = 1.0 - c.sel(melee, c.cstep(hvd_ - 64.0 - 20.0 * c.cstep(sid_ - 0.5, S=100), S=100))
        fxrec.append(dict(a=AND(on_j[j], c.cstep(ha_ - 0.5, S=100), near_), b=c.cstep(hb_ - 0.5, S=100), x=hx_, y=hy_,
                          z=hz_ + FXR['z%d' % j], fl=htz_, t=FXR['t%d' % j], dmg=d_, mel=melee))
        if j == 0:                                             # (fx_test reads pellet 0's record)
            for k_, v_ in fxrec[0].items(): c.output('dbg_fx0' + k_, c.on(isshot, v_))
    h = [c.on(isshot, OR(*hm)) for hm in hs]
    dm = [c.on(isshot, sum((c.sel(hm[j], dmgs[j]) for j in range(7)), lit(0.0))) for hm in hs]
    c.shot = dict(h=h, dmg=dm, who=isshot, fx=fxrec)
    hitm = OR(*h) if h else lit(0.0); S_ = thk.SND
    wsnd = c.sel(fpi, lit(S_['pistol'])) + c.sel(fsg, lit(S_['shotgn'])) + c.sel(AND(fpu, hitm), lit(S_['punch'])) + \
           c.sel(fsa, lit(S_['sawful']) + c.sel(hitm, lit(S_['sawhit'] - S_['sawful']))) + \
           c.sel(AND(act('weaponready'), is_(wpn, 3.0)), lit(S_['sawidl'])) + c.sel(AND(A_['swap'], is_(wpend, 3.0)), lit(S_['sawup']))
    c.output('nwsnd', c.on(isshot, wsnd))
    # the effects' set (two sets of 7 sprites): the next shot that spawns any uses the other set
    anyfx = OR(*[r_['a'] for r_ in fxrec]); fset = I('fxset')
    c.output('nfxset', c.on(isshot, fset + c.sel(anyfx, 1.0 - 2.0 * fset)))
    # ---- the gun's height: lowering, raising, dead (P_DropWeapon: down to the bottom and staying)
    dead = 1.0 - alive
    wdy = wdy0 + 6.0 * OR(A_['lower'], dead) - 6.0 * A_['raise']   # (dead: lowering, once a tic; P_DropWeapon)
    wdy = c.relu(wdy) - c.relu(wdy - 96.0)
    c.output('nwdy', c.on(isshot, wdy))
    nwpn = wpn + c.sel(A_['swap'], wpend - wpn)
    npend = wpend + c.sel(A_['swap'], float(thk.NOWPN) - wpend) + c.sel(A_['noammo'], best - wpend)
    c.output('nwpn_s', c.on(isshot, nwpn)); c.output('nwpend_s', c.on(isshot, npend))
    c.output('nrefire', c.on(isshot, c.sel(1.0 - act('refire'), refire) + c.sel(A_['refire'], refire + 1.0)))   # A_ReFire
    c.output('nwst', T['st']); c.output('nwtics', T['tics']); c.output('nam', am - fpi); c.output('nsh_s', sh - fsg)
    c.output('nfst', F['st']); c.output('nftics', F['tics']); c.output('nwtid', wtid); c.output('nxlight', flash)
    c.output('nprnd', prnd + 1.0 - 256.0 * c.cstep(prnd - 254.5, S=100))
    c.output('dbg_fire', OR(fpi, fsg, fpu, fsa)); c.output('dbg_shid', sum((c.sel(hm[0], float(i)) for hm, i in zip(hs, ids)), lit(0.0)))


def pickup_stage(c, sfloor):
    """Pickups (Doom's P_TouchSpecialThing), on each pickup's sprite token: touched when the player's last step ended
    with the boxes overlapping (radii 20 + 16, strictly: PIT_CheckThing runs on a move), its height within the player's
    (delta = its floor - the player's z in [-8, 56]), the player alive, and the item wanted (texdata.PICKUPS: always, or
    the state it checks below its cap; a medikit at full health stays). Output ngone (copied back: no longer drawn,
    never taken again); c.pick: what this token gives (texdata.PGAIN), for player_stage's sum.
    sfloor: the item's sector floor (read by id, so items on lifts would ride)."""
    import texdata as td
    I = lambda n: ct.inp(c, n)
    ispick, gone = I('ispick'), I('gone')
    AND = lambda *f: c.cstep(sum(f[1:], f[0]) - (len(f) - 0.5), S=100)
    OR = lambda *f: c.cstep(sum(f[1:], f[0]) - 0.5, S=100)
    gt = lambda a, eps=ct.EPS: c.step(c.clamp1((a - eps) * 100.0), S=1e3)
    ab = lambda a: c.relu(a) + c.relu(-a)
    S_ = c.shared
    PX, PY = S_['px'] * SC, S_['py'] * SC
    dx, dy = I('ax') * SC - PX, I('ay') * SC - PY
    RR = 20.0 + ct.R                                               # the item's radius + the player's
    isdrop = I('isdrop'); sfloor = sfloor + c.on(isdrop, I('mz') - sfloor)   # (a drop lies on its monster's floor)
    dz = sfloor - S_['pz']
    zok = AND(gt(56.5 - dz), gt(dz + 8.5))                         # (whole heights: delta <= 56, >= -8)
    stp = ab(PX - S_['opx'] * SC) + ab(PY - S_['opy'] * SC); stp = stp - c.relu(stp - 1.0)
    moved = c.step(c.clamp1((stp - 1e-3) * 1e4), S=1e3)              # the last tic moved the player (P_TryMove ran)
    cur = sum((c.on(I('pn_' + r), S_[r]) for r in td.PNEED), lit(0.0))   # the state this item checks
    cur2 = sum((c.on(I('pn2_' + r), S_[r]) for r in td.PNEED), lit(0.0))   # a second state it may check (the shotgun:
    want = OR(I('palw'), c.cstep(I('pcap') - cur - 0.5, S=100), c.cstep(I('pcap2') - cur2 - 0.5, S=100))   # its shells)
    dal = c.on(isdrop, c.cstep(I('dhp') - 0.5, S=100))            # a drop whose monster still lives: not there
    take = c.on(ispick, AND(gt(RR - ab(dx)), gt(RR - ab(dy)), zok, moved, c.cstep(S_['hp'] - 0.5, S=100), want, 1.0 - gone, 1.0 - dal))
    c.output('ngone', c.on(ispick, gone + take))
    c.output('npsnd', c.on(ispick, c.sel(take, I('psnd'))))      # (its sound: itemup, wpnup, getpow; the host sets psnd)
    c.pick = dict(take=take, src=ispick, gain=[c.on(ispick, c.sel(take, I('pg_' + b))) for b in td.PGAIN])
    c.output('dbg_take', take)


def player_stage(c):
    """The player's last token (after every mover's decision): the damage it took this tic (thinker.sum_read over
    the scratches and fireball hits), its health, and the status bar face (Doom's ST_updateFaceWidget, the parts we
    have): dead; hurt: ouch for over 20, else turned towards where the hit came from (head-on: the rampage face) for
    35 tics; rampage after fire held 70 tics; else looking straight, right or left (P_Random % 3, Doom's M_Random)
    for 17 tics at a time. The pain level (0 healthy .. 4): 4 - floor(min(health, 100) * 5 / 101)."""
    I = lambda n: ct.inp(c, n)
    import texdata as td
    ispend = I('ispend'); P = c.pdmg
    d, sx, sy = thk.sum_read(c, [ispend], [P['hit']], [P['dmg'], P['dx'], P['dy']], P['src'])
    alive0 = c.cstep(I('hp') - 0.5, S=100)
    d = c.sel(alive0, d)                                        # (a dead player takes no damage)
    raw = d                                                     # (the damage before armour: dbg_pdmg)
    # ---- the player's sector, by id (psid's two digits): secret, damaging floor (nukage: 5 every 32 tics on its floor)
    is_ = lambda a, k: c.cstep(a - k + 0.5, S=100) - c.cstep(a - k - 0.5, S=100)
    psid = I('psid'); hi_ = sum((c.cstep(psid - 16.0 * k + 0.5, S=100) for k in range(1, SH)), lit(0.0)); lo_ = psid - 16.0 * hi_
    qd = [is_(hi_, float(k)) for k in range(SH)] + [is_(lo_, float(k)) for k in range(16)]
    ssec, sfnd, sdmg, sfl = c.attend(qd, [I('zh%d' % i) for i in range(SH)] + [I('zl%d' % i) for i in range(16)],
                                     [I('ssec'), I('sfound'), I('sdmg'), I('sf')], ispend * 50.0 - 25.0, beta=1e3)
    inter0 = c.cstep(I('wis') - 0.5, S=100)
    live0 = c.cstep(alive0 - inter0 - 0.5, S=100)
    onfl = c.cstep(c.cstep(I('pz') - sfl + 0.5, S=100) + c.cstep(sfl - I('pz') + 0.5, S=100) - 1.5, S=100)
    tick32 = c.cstep(0.5 - I('lmod'), S=100)                   # leveltime & 31 == 0
    d = c.sel(1.0 - inter0, d) + c.sel(c.cstep(live0 + onfl + tick32 - 2.5, S=100), sdmg)
    raw = d
    found = c.cstep(ssec - sfnd + onfl + live0 - 2.5, S=100)
    hurt0 = c.cstep(d - 0.5, S=100)                             # the attacker: where the hits came from (P_DamageMobj)
    c.output('nkilx', c.on(ispend, I('kilx') + c.sel(hurt0, I('px') * SC + sx - I('kilx'))))
    c.output('nkily', c.on(ispend, I('kily') + c.sel(hurt0, I('py') * SC + sy - I('kily'))))
    is_ = lambda a, k: c.cstep(a - k + 0.5, S=100) - c.cstep(a - k - 0.5, S=100)
    mn = lambda a, k: a - c.relu(a - k)                         # min(a, k)
    # ---- pickups first (Doom: the player moves, touching, before the monsters think): the sum of what this tic took
    K_ = c.pick
    g = dict(zip(td.PGAIN + ['n'], thk.sum_read(c, [ispend], [K_['take']], K_['gain'] + [K_['take']], K_['src'])))
    hp0, ap0, at0 = I('hp'), I('ap'), I('at')
    hp1 = hp0 + c.relu(mn(hp0 + g['h100'], 100.0) - hp0); hp1 = mn(hp1 + g['h200'], 200.0)      # never lowered
    ap1 = ap0 + c.relu(mn(ap0 + g['a100'], 100.0) - ap0); ap1 = mn(ap1 + g['a200'], 200.0)
    suit = c.cstep(g['at'] - 0.5, S=100)
    at1 = at0 + c.sel(suit, mn(g['at'], 2.0) - at0)
    at1 = at1 + c.cstep(c.cstep(g['abon'] - 0.5, S=100) - at1 - 0.5, S=100)   # a bonus: type 1 if it had none
    fired, fsh, swpn, swpend = c.attend([lit(1.0)], [I('isshot')], [c.outputs[k_] for k_ in ('nam', 'nsh_s', 'nwpn_s', 'nwpend_s')],
                                        ispend * 50.0 - 25.0, beta=1e3)   # (the shot token's: after firing, switching)
    nam_ = mn(fired + g['am'], td.AMAX['am']); nsh_ = mn(fsh + g['sh'], td.AMAX['sh'])
    c.output('npam', c.on(ispend, nam_)); c.output('nsh', c.on(ispend, nsh_))
    for r in ('rk', 'ce'): c.output('n' + r, c.on(ispend, mn(I(r) + g[r], td.AMAX[r])))
    for r in ('kb', 'ky', 'kr', 'wcs', 'wsg'): c.output('n' + r, c.on(ispend, mn(I(r) + g[r], 1.0)))
    # berserk (pw_strength): counts up every tic once had (P_PlayerThink, before the touches), a pickup sets it to 1;
    # (capped: past 768 its red is gone, and only 'had' matters)
    pst = I('pstr'); hadb = c.cstep(pst - 0.5, S=100)
    pst = mn(pst + hadb, 1023.0); pst = pst + c.sel(c.cstep(g['pstr'] - 0.5, S=100), 1.0 - pst)
    c.output('npstr', c.on(ispend, pst))
    newsg = c.cstep(c.cstep(g['wsg'] - 0.5, S=100) - I('wsg') - 0.5, S=100)    # the shotgun, newly
    newcs = c.cstep(c.cstep(g['wcs'] - 0.5, S=100) - I('wcs') - 0.5, S=100)    # the chainsaw, newly
    bers = c.cstep(c.cstep(g['pstr'] - 0.5, S=100) + c.cstep(swpn - 0.5, S=100) - 1.5, S=100)   # berserk, not on the fist
    npend = swpend + c.sel(newsg, 2.0 - swpend) + c.sel(newcs, 3.0 - swpend) + c.sel(bers, 0.0 - swpend)
    c.output('nwpend', c.on(ispend, npend)); c.output('nwpn', c.on(ispend, swpn))
    is1, is2 = c.cstep(1.5 - c.relu(swpn - 1.0) - c.relu(1.0 - swpn), S=100), c.cstep(swpn - 1.5, S=100) - c.cstep(swpn - 2.5, S=100)
    c.output('nwam', c.on(ispend, c.sel(is1, nam_ + 1.0) + c.sel(is2, nsh_ + 1.0) - 1.0))   # (fist, chainsaw: -1)
    # ---- armour takes its share of the damage (P_DamageMobj: a third, or half for blue; at most what is left)
    d3 = sum((c.cstep(d - 3.0 * k + 0.5, S=100) for k in range(1, 41)), lit(0.0))      # floor(d / 3), d <= 122
    d2 = sum((c.cstep(d - 2.0 * k + 0.5, S=100) for k in range(1, 61)), lit(0.0))      # floor(d / 2)
    saved = c.sel(is_(at1, 1.0), d3) + c.sel(c.cstep(at1 - 1.5, S=100), d2)
    allin = c.cstep(saved - ap1 + 0.5, S=100)                  # armour <= saved: all of it, and the type goes
    saved = saved + c.sel(allin, ap1 - saved)
    at2 = c.sel(1.0 - c.cstep(c.cstep(at1 - 0.5, S=100) + allin - 1.5, S=100), at1)
    c.output('nap', c.on(ispend, ap1 - saved)); c.output('nat', c.on(ispend, at2))
    d = d - saved
    hp = c.relu(hp1 - d)
    # the player's pain (its pain row: A_Pain) or death (A_PlayerScream)
    AND3 = lambda *f: c.cstep(sum(f[1:], f[0]) - (len(f) - 0.5), S=100)
    dead_now = AND3(alive0, c.cstep(0.5 - hp, S=100))
    c.output('nplsnd', c.on(ispend, c.sel(dead_now, lit(thk.SND['pldeth'])) + c.sel(AND3(c.cstep(d - 0.5, S=100), 1.0 - dead_now, alive0), lit(thk.SND['plpain']))))
    # ---- the palette (ST_doPaletteStuff): damagecount (+ damage, at most 100) red, else bonuscount (+6 a pickup) gold;
    # both count down a tic first (P_PlayerThink runs before the touches and the monsters)
    looks = c.attend([lit(1.0)], [I('qcs')], [c.outputs['dbg_kface']], ispend * 50.0 - 25.0, beta=1e3)[0]   # (final token)
    dc = mn(c.relu(I('dcnt') - c.sel(alive0, lit(1.0)) - c.sel(1.0 - alive0, looks)) + d, 100.0)   # dead: fades facing the killer
    bc = c.relu(I('bcnt') - 1.0) + 6.0 * g['n']
    # ---- the level's counters: kills (imps dying this tic), items (MF_COUNTITEM pickups), secrets; time (stops at the
    # tally)
    kn = thk.sum_read(c, [ispend], [c.kill['take']], c.kill['take'], c.kill['src'])
    kc = I('kcnt') + kn; ic = I('icnt') + g['cnt']; scn = I('scnt') + found
    lt = I('ltic') + 1.0 - inter0; wrap35 = c.cstep(lt - 34.5, S=100)
    lsec = I('lsec') + wrap35; lt = lt - 35.0 * wrap35
    lm = I('lmod') + 1.0 - inter0; lm = lm - 32.0 * c.cstep(lm - 31.5, S=100)
    # ---- an exit (switch 11, 51; walk-over 52, 124): the tally starts (G_ExitLevel -> WI_Start: state 1, a second's pause,
    # every count -1: not drawn)
    xu, xsec = c.attend([lit(1.0)], [c.on(I('lcopy'), c.exit_used) * 2.0 + ispend], [c.on(I('lcopy'), c.exit_used), c.exit_secret],
                  ispend * 50.0 - 25.0, beta=1e3, keyon=[I('lcopy'), ispend])
    start = c.cstep(c.cstep(xu - 0.5, S=100) + live0 - 1.5, S=100)
    # which exit (the host picks the next map at the tally's end: the secret one goes to E1M9)
    c.output('nxsec', c.on(ispend, I('xsec') + c.sel(start, c.cstep(xsec - 0.5, S=100) - I('xsec'))))
    # ---- WI_updateStats: per state; use or fire newly pressed (acceleratestage) jumps to the end, and at the end
    # restarts (Doom: the next map; here the level again)
    s_ = I('wis'); st_ = [is_(s_, float(k)) for k in range(11)]
    bu, bf = I('buse'), I('bfire')
    acc = c.cstep(inter0 + c.cstep(bu - I('pbu') + bf - I('pbf') - 0.5, S=100) - 1.5, S=100)
    accm = c.cstep(acc - st_[10] - 0.5, S=100); acc10 = c.cstep(acc + st_[10] - 1.5, S=100)
    MK, MI, MS = float(nmovers('imp')), float(sum('pick' in o and 'cnt' in td.PICKUPS[o['pick']][2] for o in tex_data()[3])), float(world_data()['sec']['ssec'].sum())
    pct = lambda n_, M_: sum((c.cstep(100.0 * n_ - j * M_ + 0.5, S=100) for j in range(1, 101)), lit(0.0)) if M_ else lit(100.0)
    tk, ti, ts = pct(I('kcnt'), MK), pct(I('icnt'), MI), pct(I('scnt'), MS)   # (the counts this tic started with: no wait for
    # this tic's kills; the tally first counts a second after the exit)
    tt, tp = lsec, lit(float(td.PAR))
    cnt = [I('wck'), I('wci'), I('wcx')]; tgt = [tk, ti, ts]; nc = []
    adv = lit(0.0)
    for j, (cn, tg) in enumerate(zip(cnt, tgt)):               # states 2, 4, 6: +2 a tic up to the target
        on_ = st_[2 + 2 * j]; up = cn + 2.0; done = c.cstep(up - tg + 0.5, S=100)
        nc.append(cn + c.sel(on_, up - c.relu(up - tg) - cn)); adv = adv + c.sel(on_, done)
    t8 = st_[8]; ut = I('wct') + 3.0; up_ = I('wcp') + 3.0
    nct = I('wct') + c.sel(t8, ut - c.relu(ut - tt) - I('wct')); ncp = I('wcp') + c.sel(t8, up_ - c.relu(up_ - tp) - I('wcp'))
    adv = adv + c.sel(t8, c.cstep(c.cstep(up_ - tp + 0.5, S=100) + c.cstep(ut - tt + 0.5, S=100) - 1.5, S=100))
    odd = st_[1] + st_[3] + st_[5] + st_[7] + st_[9]
    pz_ = c.cstep(1.5 - I('wip'), S=100)                       # the pause runs out this tic
    adv = adv + c.sel(odd, pz_)
    nwip = I('wip') - odd + c.sel(c.cstep(odd + pz_ - 1.5, S=100), lit(35.0))
    nwis = s_ + adv
    nc = [c.sel(1.0 - accm, a_) + c.sel(accm, b_) for a_, b_ in zip(nc + [nct, ncp], tgt + [tt, tp])]
    nwis = c.sel(1.0 - accm, nwis) + c.sel(accm, lit(10.0))
    nwis = nwis + c.sel(start, lit(1.0)); nwip = nwip + c.sel(start, 35.0 - nwip)
    nc = [a_ + c.sel(start, -1.0 - a_) for a_ in nc]
    for k_, v_ in zip(('nwck', 'nwci', 'nwcx', 'nwct', 'nwcp'), nc): c.output(k_, c.on(ispend, v_))
    # what the tally shows: the percents, and time / par as seconds (two digits) and minutes (from 60 s); -1: not drawn
    shown = nc[:3]
    for tv in nc[3:]:
        mins = sum((c.cstep(tv - 60.0 * k + 0.5, S=100) for k in range(1, 60)), lit(0.0))
        neg = c.cstep(-0.5 - tv, S=100)
        shown += [tv - 60.0 * mins + c.sel(neg, lit(0.0)), mins + c.sel(c.cstep(0.5 - mins, S=100), -1.0 - mins)]
    for i_, v_ in enumerate(shown): c.output('nwn%d' % i_, c.on(ispend, v_))
    for k_, v_ in (('nwis', nwis), ('nwip', nwip), ('nkcnt', kc), ('nicnt', ic), ('nscnt', scn), ('nltic', lt), ('nlsec', lsec),
                   ('nlmod', lm), ('npbu', bu), ('npbf', bf)):
        c.output(k_, c.on(ispend, v_))
    c.output('nreborn', c.on(ispend, c.cstep(c.cstep(bu - alive0 - 0.5, S=100) + acc10 - 0.5, S=100)))   # dead and use, or the tally's end
    # berserk's red haze (ST_doPaletteStuff): cnt = max(damagecount, 12 - (pw_strength >> 6)) while it has strength
    bzc = c.sel(c.cstep(pst - 0.5, S=100), 12.0 - sum((c.cstep(pst - 64.0 * k + 0.5, S=100) for k in range(1, 13)), lit(0.0)))
    rc = dc + c.relu(bzc - dc)
    hd, hb = c.cstep(rc - 0.5, S=100), c.cstep(bc - 0.5, S=100)
    red = sum((c.cstep(rc - 8.0 * k + 7.5, S=100) for k in range(1, 8)), lit(0.0)) + 1.0      # min((cnt + 7) >> 3, 7) + 1
    gold = sum((c.cstep(bc - 8.0 * k + 7.5, S=100) for k in range(1, 4)), lit(0.0)) + 9.0     # min((bc + 7) >> 3, 3) + 9
    pal = c.sel(hd, red) + c.sel(c.cstep(hb - hd - 0.5, S=100), gold)
    pal = c.sel(1.0 - inter0, pal)
    pt = thk.read(c, 'pal', pal, ispend)
    for k, v_ in (('ndcnt', dc), ('nbcnt', bc), ('npf', pt['f']), ('nptr', pt['r']), ('nptg', pt['g']), ('nptb', pt['b'])):
        c.output(k, c.on(ispend, v_))
    hurt = c.cstep(d - 0.5, S=100); big = c.cstep(d - 20.5, S=100)
    ca, sa = I('ca'), I('sa')
    fwd = c.mul(sx, ca) + c.mul(sy, sa); side = c.mul(sy, ca) - c.mul(sx, sa)     # where it came from: ahead, left
    ahead = c.cstep(fwd - c.relu(side) - c.relu(-side), S=100)                   # within 45 degrees of ahead
    left = c.cstep(side, S=100)
    react = c.sel(big, lit(5.0)) + c.sel(1.0 - big, c.sel(ahead, lit(7.0)) + c.sel(1.0 - ahead, 4.0 * left + 3.0 * (1.0 - left)))
    lvl = 4.0 - sum((c.cstep(hp - t + 0.5, S=100) for t in (21.0, 41.0, 61.0, 81.0)), lit(0.0))
    prnd = I('prnd'); cnt = I('fcnt'); again = c.cstep(0.5 - cnt, S=100)
    ri = prnd + 100.0; ri = ri - 256.0 * c.cstep(ri - 255.5, S=100)
    look = I('flook') + c.sel(again, thk.read(c, 'rnd', ri, ispend, ['v3'])['v3'] - I('flook'))
    ncnt = cnt - 1.0 + c.sel(again, 18.0 - cnt)
    look = look + c.sel(hurt, react - look); ncnt = ncnt + c.sel(hurt, 35.0 - ncnt)
    rage = I('frage') + 1.0; rage = c.sel(I('bfire'), rage - c.relu(rage - 70.0))
    dead = c.cstep(0.5 - hp, S=100)
    ramp = c.cstep(rage - 69.5 - 100.0 * c.cstep(ncnt - 17.5, S=100), S=100)    # (a hurt face, 35 tics, wins)
    idx = 41.0 * dead + c.sel(1.0 - dead, 8.0 * lvl + 7.0 * ramp + c.sel(1.0 - ramp, look))
    fc = thk.read(c, 'face', idx, ispend)
    c.output('nhp', hp); c.output('nflook', look); c.output('nfcnt', ncnt); c.output('nfrage', rage)
    c.output('nftid', fc['tid']); c.output('nfu0', fc['u0']); c.output('nfv0', fc['v0']); c.output('dbg_pdmg', raw)


# ---- the game loop's feedback: what the host copies from outputs into inputs each tic. It computes nothing: it
# copies, and rounds the whole-number state (the network's outputs are whole to ~1e-4). (from token, to tokens,
# {input: output}); '-' negates (a sprite's cwx, cwy are minus its position).
FEED = [('final', 'player', dict(ptel='ntel', px='npx', py='npy', e='ne', ca='nca', sa='nsa', mvx='nmvx', mvy='nmvy', pz='npz',
                                 pvz='npvz', pfz='npfz', psf='npsf', psc='npsc', pth='npth', psid='npsid', opx='nopx',
                                 opy='nopy', pvh='npvh')),
        ('shot', 'player', dict(wst='nwst', wtics='nwtics', wdy='nwdy', refire='nrefire', prnd='nprnd', fst='nfst', ftics='nftics',
                                wtid='nwtid', xlight='nxlight')),
        ('pend', 'player', dict(xsec='nxsec', hp='nhp', flook='nflook', fcnt='nfcnt', frage='nfrage', ftid='nftid', fu0='nfu0', fv0='nfv0',
                                am='npam', sh='nsh', wpn='nwpn', wpend='nwpend', wsg='nwsg', pstr='npstr', wam='nwam', rk='nrk', ce='nce', ap='nap', at='nat', kb='nkb', ky='nky', kr='nkr',
                                wcs='nwcs', kcnt='nkcnt', icnt='nicnt', scnt='nscnt', ltic='nltic', lsec='nlsec',
                                lmod='nlmod', wis='nwis', wip='nwip', wck='nwck', wci='nwci', wcx='nwcx', wct='nwct',
                                wcp='nwcp', pbu='npbu', pbf='npbf', **{'wn%d' % i: 'nwn%d' % i for i in range(7)}, kilx='nkilx', kily='nkily', dcnt='ndcnt', bcnt='nbcnt', pf='npf', ptr='nptr', ptg='nptg', ptb='nptb')),
        ('pick', 'pickups', dict(gone='ngone')),
        ('mdrop', 'drops', dict(ax='nmx', bx='nmx', ay='nmy', by='nmy', cwx='-nmx', cwy='-nmy', dhp='nmhp', mz='nmz')),
        ('swc', 'switches', dict(swon='nswon')), ('swc', 'swcopies', dict(swon='nswon', swt='nswt')),
        ('mdec', 'movers', dict(mst='nmst', mtics='nmtics', mhp='nmhp', mcnt='nmcnt', mz='nmz', mcf='nmcf', msid='nmsid', msee='nmsee', mdir='nmdir', ax='nmx', bx='nmx',
                                ay='nmy', by='nmy', cwx='-nmx', cwy='-nmy', mca='nmca', msa='nmsa')),
        ('sdec', 'sectors', dict(sf='nsf', sc='nsc', smode='nsmode', stimer='nstimer', sspd='nsspd', sfound='nsfound', slev='nslev', slc='nslc', sdest='nsdest')),
        ('shot', 'player', dict(fxset='nfxset')),
        ('fxd', 'fxs', dict(ax='nfxx', bx='nfxx', ay='nfxy', by='nfxy', cwx='-nfxx', cwy='-nfxy', fz='nfxz', fvz='nfxvz', ffl='nfxfl',
                            fxkd='nfxkd', fxfr='nfxfr', fxt='nfxt', fxr='nfxr'))]
WHOLE = {'pth', 'wst', 'wtics', 'am', 'prnd', 'fst', 'ftics', 'wtid', 'xlight', 'hp', 'flook', 'fcnt', 'frage', 'ftid',
         'fu0', 'fv0', 'mst', 'mtics', 'mhp', 'mcnt', 'mz', 'mcf', 'msid', 'msee', 'mdir', 'psid', 'sf', 'sc', 'smode', 'stimer',
         'sspd', 'sdest', 'slev', 'slc', 'ptel', 'xsec', 'fxset', 'fvz', 'fxkd', 'fxfr', 'fxt', 'fxr', 'sh', 'rk', 'ce', 'ap', 'at', 'kb', 'ky', 'kr', 'wcs', 'dcnt', 'bcnt', 'gone', 'pvh', 'wdy', 'sfound', 'kcnt', 'icnt', 'scnt', 'ltic', 'lsec', 'lmod',
         'wis', 'wip', 'wck', 'wci', 'wcx', 'wct', 'wcp', 'pbu', 'pbf', 'swon', 'swt', 'wpn', 'wpend', 'wsg', 'pstr', 'refire', 'wam'} | {'wn%d' % i for i in range(7)}


class Feedback:
    """The host's copy-back for circuit c and input x (rows from layout). outs: the output names to ask the engine
    for (after any others: start = their first column in eng(x, OC)); rows: the rows to plan for; apply(x, o): copy
    one tic's outputs (o scaled, columns as asked) into x. Only names the circuit has are used."""
    def __init__(s, c, x, start):
        import torch
        lay = layout(c); s.c = c
        mov = torch.nonzero(x[:, c.inputs['ismon']] > 0.5).flatten() if 'ismon' in c.inputs else torch.zeros(0, dtype=torch.long)
        pk = torch.nonzero(x[:, c.inputs['ispick']] > 0.5).flatten() if 'ispick' in c.inputs else torch.zeros(0, dtype=torch.long)
        nz_ = lambda f_: torch.nonzero(x[:, c.inputs[f_]] > 0.5).flatten() if f_ in c.inputs else torch.zeros(0, dtype=torch.long)
        sw, swc = nz_('isswitch'), nz_('isswc')                    # switch lines: their wall tokens, their copies
        dr = nz_('isdrop')                                         # drops, and their monsters' decision tokens
        drs = [o['dropper'] for o in tex_data()[3] if o.get('dropper') is not None]
        mdr = torch.tensor([lay['mdec'] + m_ for m_ in drs], dtype=torch.long) if 'mdec' in lay and drs else torch.zeros(0, dtype=torch.long)
        s.groups = {'player': torch.tensor([lay['player']]), 'movers': mov,
                    'sectors': torch.arange(lay['sec'], lay['sec'] + len(mp['S'])), 'pickups': pk, 'switches': sw,
                    'swcopies': swc, 'drops': dr, 'fxs': nz_('isfx')}
        frm = lambda k: pk if k == 'pick' else swc if k == 'swc' else mdr if k == 'mdrop' else torch.arange(lay['mdec'], lay['mdec'] + len(mov)) if k == 'mdec' else             torch.arange(lay['sdec'], lay['sdec'] + len(mp['S'])) if k == 'sdec' else torch.arange(lay['fxd'], lay['fxd'] + 14) if k == 'fxd' else torch.tensor([lay[k]])
        s.items, s.outs, s.rows = [], [], []
        for src, dst, mp_ in FEED:
            if src not in lay and not (src == 'pick' and len(pk)) and not (src == 'swc' and len(swc)) and not (src == 'mdrop' and len(mdr)): continue
            pairs = [(i, o_) for i, o_ in mp_.items() if i in c.inputs and o_.lstrip('-') in c.outputs]
            if not pairs: continue
            rs = frm(src).to(x.device); s.rows += rs.tolist()
            for i, o_ in pairs:
                if o_.lstrip('-') not in s.outs: s.outs.append(o_.lstrip('-'))
            s.items.append((rs, s.groups[dst].to(x.device), pairs))
        # the level restarts (Doom's PST_REBORN -> G_DoReborn reloads the map; later: the intermission's end) when the
        # player's last token says so: the host puts back the frame it started from (kept at the first apply)
        s.rb = None
        if 'nreborn' in c.outputs and 'pend' in lay:
            s.outs.append('nreborn'); s.rb = int(lay['pend']); s.rows.append(s.rb)
        s.x0 = None
        s.OC = [next(iter(c.outputs[k])) for k in s.outs]; s.col = {k: start + j for j, k in enumerate(s.outs)}
        # every row apply() writes (the engine's dirty rows: a fused frame copies only these from x)
        s.dirty = torch.unique(torch.cat([dst for _, dst, _ in s.items])) if s.items else torch.zeros(0, dtype=torch.long)

    def plan_outs(s):
        """For Engine.plan: per source token, the channels read from it (and the ballast, for the scale)."""
        out = [(rs.tolist(), [0] + sorted({next(iter(s.c.outputs[o_.lstrip('-')])) for _, o_ in pairs})) for rs, _, pairs in s.items]
        if s.rb is not None: out.append(([s.rb], [0, next(iter(s.c.outputs['nreborn']))]))
        return out

    def apply(s, x, o):
        """Returns True when the level restarted (x is the start frame again)."""
        import torch
        if s.x0 is None: s.x0 = x.clone()
        if s.rb is not None and float(o[s.rb, s.col['nreborn']]) > 0.5:
            x.copy_(s.x0); return True
        for rs, dst, pairs in s.items:
            for i, o_ in pairs:
                v = o[rs, s.col[o_.lstrip('-')]] * (-1.0 if o_.startswith('-') else 1.0)
                if i in WHOLE: v = torch.round(v)
                x[dst, s.c.inputs[i]] = v.to(x.dtype)


def writable(c):
    """What the host may write between frames, for the engine's structural planning (Engine._structure): [(flag
    channels, channels)]: on tokens where a flag is non-zero, those inputs can change. Everything else stays as the
    embedded frame has it (a 0 there is 0 forever). The copy-back (FEED), the buttons, the test scripts' state
    edits (all FEED inputs) and sector edits (edit_demo: world state as tokens)."""
    I = c.inputs; out = []
    to = {'player': 'isply', 'movers': 'ismon', 'sectors': 'issec', 'pickups': 'ispick', 'switches': 'isswitch',
          'swcopies': 'isswc', 'drops': 'isdrop', 'fxs': 'isfx'}
    for _, dst, mp_ in FEED:
        if to[dst] in I: out.append(([I[to[dst]]], sorted({I[i] for i in mp_ if i in I})))
    btn = [I[k] for k in list(ct.button_inputs(0, 0, 0)) + ['bfire', 'buse', 'bw1', 'bw2', 'bw3'] if k in I]
    if btn: out.append(([I['isply']], btn))
    zh = [I['zh%d' % i] for i in range(SH) if 'zh%d' % i in I]
    sec = [I[k] for k in ('sf', 'sc', 'slev', 'slc', 'sft', 'sct') if k in I]
    if zh and sec: out.append((zh, sec))
    return [(f, ch) for f, ch in out if ch]


def invisible_lines():
    """Two-sided lines that draw nothing: both sides the same floor, ceiling, flats and light, no middle texture,
    and neither sector moved by a door, lift or floor (their heights would change). Left out of the wall list's peel:
    each took a slot in every column it crosses (at the start, 12 of 160 columns ran out of slots before reaching a
    solid wall). A sector edited by hand (edit_demo) could make one visible: it would not draw."""
    LD, S_, D_ = ml.LD, mp['S'], mp['D']; moving = set()
    for L in LD:
        if L[3] in (1, 26, 117) and L[6] != -1: moving.add(D_[L[6]]['sec'])
        if L[4]: moving |= {i for i, s_ in enumerate(S_) if s_['tag'] == L[4]}
    out = np.zeros(len(LD))
    for j, L in enumerate(LD):
        if L[6] == -1: continue
        a_, b_ = D_[L[5]], D_[L[6]]; sa, sb = S_[a_['sec']], S_[b_['sec']]
        out[j] = (all(sa[k] == sb[k] for k in ('f', 'c', 'ft', 'ct', 'light')) and a_['mid'] == '-' and b_['mid'] == '-'
                  and a_['sec'] not in moving and b_['sec'] not in moving)
    return out


_world = {}
def af_special(j):
    return ml.LD[j][3]


# Doom's line specials by what they do (p_spec.c's P_UseSpecialLine / P_CrossSpecialLine; doors p_doors.c, lifts
# p_plats.c, floors p_floor.c). Doors: manual ones act on the line's back sector, the rest on the tagged sectors;
# 'door_stay' opens for good, else it closes after VDOORWAIT; 'fast' blazes (doors 8 a tic, lifts 8). Lifts lower to
# the lowest neighbouring floor, wait, come back. Floors lower to the lowest neighbouring floor (1 a tic), or with
# 'floor_high' to the highest neighbouring floor, 'floor_turbo' that + 8 at 4 a tic.
LINE_KINDS = dict(
    door_manual={1, 117, 26, 27, 28, 31, 32, 33, 34}, door_switch={103, 61, 63, 114, 133}, door_walk={2, 109, 105},
    door_stay={31, 32, 33, 34, 103, 61, 109, 2, 133}, fast={117, 114, 105, 109, 133, 120, 123},
    key_blue={26, 32, 133}, key_yellow={27, 34}, key_red={28, 33},
    lift_switch={62, 123}, lift_walk={88, 120}, floor_switch={23, 102, 71}, floor_walk={19, 36, 38},
    floor_high={19, 102, 36, 71}, floor_turbo={36, 71},
    exit_sw={11, 51}, exit_walk={52, 124}, secret={51, 124}, teleport={39, 97})
LINE_KINDS['use'] = LINE_KINDS['door_manual'] | LINE_KINDS['door_switch'] | LINE_KINDS['lift_switch'] | \
    LINE_KINDS['floor_switch'] | LINE_KINDS['exit_sw']
LINE_KINDS['walk'] = LINE_KINDS['door_walk'] | LINE_KINDS['lift_walk'] | LINE_KINDS['floor_walk'] | LINE_KINDS['exit_walk']
# (teleport lines are found by the player's own move: control.py, not by the walk-over test)


def world_data():
    """Static inputs for world_stage, from the map: per line its special (usable: a manual door (1; 117 fast; 26 is the
    blue-key door: it needs the blue key; 27, 28: yellow, red), a lift switch (62), a floor-lower switch (23); walk-over: a lift (88), a door
    that opens for good (2)), its tag and its back sector; per sector its tag, a door's open height (the lowest
    surrounding ceiling - 4), the lowest surrounding floor (lifts, floors), its own floor (a lift comes back to it) and
    its box widened by the player's radius (a closing door reopens while the player is in it)."""
    if 'v' in _world: return _world['v']
    LD, S_, D_ = ml.LD, mp['S'], mp['D']; NS_ = len(S_)
    sp = np.array([L[3] for L in LD]); tag = np.array([float(L[4]) for L in LD])
    back = np.array([float(D_[L[6]]['sec']) if L[6] != -1 else -1.0 for L in LD])
    K = LINE_KINDS; inn = lambda k: np.isin(sp, sorted(K[k])) * 1.0
    line = dict(luse=inn('use'), lexit=inn('exit_sw'), lwexit=inn('exit_walk'), lsx=inn('secret'), ldr=inn('door_manual'),
                lsd=inn('door_switch'), lwd=inn('door_walk'), ldstay=inn('door_stay'), lfast=inn('fast'),
                lkb=inn('key_blue'), lky=inn('key_yellow'), lkr=inn('key_red'), lsw=inn('lift_switch'), lwl=inn('lift_walk'),
                lfl=inn('floor_switch'), lwf=inn('floor_walk'), lfh=inn('floor_high'), lf8=inn('floor_turbo'),
                lwalk=inn('walk'), ltag=tag, lbid=np.maximum(back, 0.0))
    # teleporters (39 W1, 97 WR; EV_Teleport): the destination is the teleport thing (14) in a sector with the line's
    # tag: its place, its angle, that sector's floor, ceiling and id. (Monster-only ones, 125, 126: not yet.)
    tel = {k_: np.zeros(len(LD)) for k_ in ('ltel', 'ltx', 'lty', 'ltz', 'ltc', 'ltsid', 'ltca', 'ltsa')}
    dests = []
    for t_ in mp['T']:
        if int(t_[3]) != 14: continue
        sec_ = lv.sector_at(float(t_[0]), float(t_[1])); si = next(i for i, ss in enumerate(lv.m['S']) if ss is sec_)
        dests.append((si, float(t_[0]), float(t_[1]), np.radians(float(t_[2]))))
    for j, L in enumerate(LD):
        if int(L[3]) not in LINE_KINDS['teleport'] or L[4] == 0: continue
        d_ = next((d for d in dests if S_[d[0]]['tag'] == L[4]), None)
        if d_ is None: continue
        si, tx_, ty_, ta_ = d_
        for k_, v_ in (('ltel', 1.0), ('ltx', tx_), ('lty', ty_), ('ltz', float(S_[si]['f'])), ('ltc', float(S_[si]['c'])),
                       ('ltsid', float(si)), ('ltca', np.cos(ta_)), ('ltsa', np.sin(ta_))): tel[k_][j] = v_
    line.update(tel)
    nb = [set() for _ in range(NS_)]; box = np.array([[1e9, 1e9, -1e9, -1e9]] * NS_)
    for j, L in enumerate(LD):
        ss_ = [D_[L[k]]['sec'] for k in (5, 6) if L[k] != -1]
        for a_ in ss_:
            for b_ in ss_:
                if a_ != b_: nb[a_].add(b_)
            for P_ in (ml.A[j], ml.B[j]):
                box[a_, :2] = np.minimum(box[a_, :2], P_); box[a_, 2:] = np.maximum(box[a_, 2:], P_)
    f = np.array([float(x['f']) for x in S_]); cc = np.array([float(x['c']) for x in S_])
    top = np.array([min([cc[b_] for b_ in nb[i]] or [cc[i]]) - 4.0 for i in range(NS_)])
    low = np.array([min([f[b_] for b_ in nb[i]] + [f[i]]) for i in range(NS_)])
    high = np.array([max([f[b_] for b_ in nb[i]] or [-500.0]) for i in range(NS_)])
    R_ = ct.R
    spc = [x.get('special', 0) for x in S_]
    sec = dict(stag=np.array([float(x['tag']) for x in S_]), sdtop=top, slow=low, shigh=high, shome=f,
               ssec=np.array([float(k == 9) for k in spc]), sdmg=np.array([{5: 10.0, 7: 5.0, 16: 20.0, 4: 20.0}.get(k, 0.0) for k in spc]),
               sbx0=box[:, 0] - R_, sby0=box[:, 1] - R_, sbx1=box[:, 2] + R_, sby1=box[:, 3] + R_)
    # lights (P_SpawnSpecials): 1 LightFlash; 2, 3 StrobeFlash (fast, slow); 12, 13 the same in sync. The level (light
    # >> 4) toggles between the sector's and its darkest neighbour's (P_FindMinSurroundingLight; a strobe with none
    # darker goes to 0). Each has its own random offset (draws are per entity: NOTES). Not here: 8 glow, 17 flicker.
    lv_ = np.array([float(x['light']) for x in S_])
    mn_ = np.array([min([lv_[b_] for b_ in nb[i]] + [lv_[i]]) for i in range(NS_)])
    stb = np.isin(spc, [2, 3, 12, 13])
    mn_ = np.where(stb & (mn_ == lv_), 0.0, mn_)
    RT = np.array(thk.RNDTABLE, int); lro = (97 + 37 * np.arange(NS_)) % 256
    c0 = np.where(np.array(spc) == 1, (RT[lro] & 64) + 1, np.where(np.isin(spc, [2, 3]), (RT[lro] & 7) + 1, np.where(stb, 1, 0)))
    sec.update(llt=np.where(np.array(spc) == 1, 1.0, np.where(stb, 2.0, 0.0)), lmx=np.floor(lv_ / 16), lmn=np.floor(mn_ / 16),
               ldk=np.where(np.isin(spc, [2, 13]), 15.0, 35.0), lro=(lro + 1).astype(float), slc0=c0.astype(float))
    _world['v'] = dict(line=line, sec=sec); return _world['v']


_cols = {}
def wall_colours():
    """Per wall and side: lower, upper, floor, ceiling colour, each times its sector's light (static map data)."""
    if 'v' in _cols: return _cols['v']
    w = lv.w; pal = w.palette() / 255.0; tx = w.textures(); cache = {}
    def avg(name, flat):
        if name in cache: return cache[name]
        if name == 'F_SKY1': col = np.array([0.35, 0.45, 0.75])
        else:
            try:
                im = w.flat(name) if flat else w.texture(tx, name)
                col = pal[im[im >= 0]].mean(0)
            except Exception:
                col = np.array([0.45, 0.45, 0.45])
        cache[name] = col; return col
    out = []
    for side in (5, 6):
        arr = np.zeros((NL, 12))
        for j, L in enumerate(ml.LD):
            sd = L[side] if L[side] != -1 else L[5 if side == 6 else 6]
            S_ = mp['D'][sd]; sec = mp['S'][S_['sec']]
            light = min(1.0, 1.45 * sec["light"] / 255.0)   # average colours read darker than textures look
            E_ = ml.B[j] - ml.A[j]; fake = 0.88 + 0.12 * abs(E_[1]) / (np.hypot(*E_) + 1e-9)   # Doom-ish wall contrast
            onesided = ml.os[j]
            lowt = S_['mid'] if onesided else S_['lo']; upt = S_['mid'] if onesided else S_['up']
            arr[j, 0:3] = avg(lowt, False) * light * fake
            arr[j, 3:6] = avg(upt, False) * light * fake
            arr[j, 6:9] = avg(sec['ft'], True) * light
            arr[j, 9:12] = avg(sec['ct'], True) * (1.0 if sec['ct'] == 'F_SKY1' else light)
        out.append(arr)
    _cols['v'] = (out[0], out[1]); return _cols['v']


NPER = (-80, 80)                                            # period tokens n
HUD = ['am', 'hp', 'ap']                                    # ammo, health, armour: player state, in the bar's order
HUD0 = (50.0, 100.0, 0.0)                                   # Doom's start (until pickups and damage change them)
# the player's game state besides movement: the weapon's thinker (state row, tics), the random index (counts tics,
# 0..255: every draw is RNDTABLE at it plus a fixed offset per use), the fire button
# the flash's thinker (Doom's second psprite), the gun's texture (frame, flash: copied back from the shot token so
# the pixels have it from the start), the flash's extra light (A_Light1: one light level, everywhere)
GAME = dict(xsec=[0.0, 1.0], ptel=[0.0, 1.0], wst=(0.0, 60.0), wtics=(-1.0, 10.0), prnd=(0.0, 255.0), fxset=[0.0, 1.0], bfire=[0.0, 1.0], fst=(0.0, 60.0),
            ftics=(-1.0, 10.0), wtid=(0.0, 1024.0), xlight=[0.0, 1.0],
            flook=(0.0, 2.0), fcnt=(0.0, 17.0), frage=(0.0, 70.0), ftid=(0.0, 1024.0), fu0=(0.0, 128.0), fv0=(0.0, 128.0),
            sh=(0.0, 50.0), rk=(0.0, 50.0), ce=(0.0, 300.0), at=[0.0, 1.0, 2.0], kb=[0.0, 1.0], ky=[0.0, 1.0], kr=[0.0, 1.0],
            wcs=[0.0, 1.0], wpn=[0.0, 1.0, 2.0, 3.0], wpend=(0.0, 9.0), wsg=[0.0, 1.0], pstr=(0.0, 1023.0), refire=(0.0, 255.0),
            wam=(-1.0, 300.0), bw1=[0.0, 1.0], bw2=[0.0, 1.0], bw3=[0.0, 1.0], kcnt=(0.0, 64.0), icnt=(0.0, 64.0), scnt=(0.0, 16.0), ltic=(0.0, 34.0), lsec=(0.0, 3600.0),
            lmod=(0.0, 31.0), wis=(0.0, 10.0), wip=(0.0, 35.0), wck=(-1.0, 100.0), wci=(-1.0, 100.0), wcx=(-1.0, 100.0),
            wct=(-1.0, 3600.0), wcp=(-1.0, 3600.0), pbu=[0.0, 1.0], pbf=[0.0, 1.0],
            **{'wn%d' % i: (-1.0, 100.0) for i in range(7)}, pvh=(6.0, 41.0), wdy=(0.0, 96.0), kilx=(-8192.0, 8192.0), kily=(-8192.0, 8192.0), bcnt=(0.0, 1000.0), dcnt=(0.0, 100.0), pf=(0.0, 1.0), ptr=(0.0, 1.0), ptg=(0.0, 1.0), ptb=(0.0, 1.0))
# (pickups: shells, rockets, cells, armour type, keys, the chainsaw; Doom's bonuscount and damagecount, and the palette
# they pick: the screen blends towards a tint, colour * (1 - pf) + (ptr, ptg, ptb))
# (the face: where it looks, tics until it looks again, tics fire has been held; and its picture, copied back)
def spr_rows():
    """The sprite table (thinker.TABLES['spr']): per monster type (texdata.MONTYPES, in order; spr_base) its rows frame
    * 8 + rotation, e = (texture id, width, height, left offset, top offset, mirrored, present) as the fields."""
    E_ = [e for tab in tex_data()[9].values() for row in tab for e in row]
    col = lambda fn: np.array([float(fn(e)) for e in E_])
    vsc = tex_data()[10]
    return dict(tid=col(lambda e: e[0]), sw=col(lambda e: TS / e[1]), sh=col(lambda e: vsc[e[0]]),
                fl8=col(lambda e: e[1] if e[5] else 0.0), fl9=col(lambda e: -1.0 if e[5] else 1.0),
                k18=col(lambda e: e[4]), k19=col(lambda e: -e[2]), aoff=col(lambda e: -e[3] / SC),
                boff=col(lambda e: (e[1] - e[3]) / SC), pres=col(lambda e: e[6]))


def spr_base():
    """Each monster type's first row in the sprite table."""
    out, n = {}, 0
    for t, tab in tex_data()[9].items(): out[t] = n; n += 8 * len(tab)
    return out


def mover_types():
    """Per mover (monster_stage's order: the sprite order) its type: a MOBJ key, thinker.BALL for a fireball slot."""
    return [o['mon'] for o in tex_data()[3] if 'mon' in o]


BMS = 128.0                                                  # blockmap cell size (map units), as Doom's
BMR = 41.0                                                   # reach past a cell: radius + speed of the largest mover (demon 30 + 10), + 1
_bm = {}


def bmap():
    """The monsters' blockmap (static): a grid of BMS cells; per cell every line within BMR of it and every solid
    decoration within its radius + BMR, as wall indices (lines, then NL + sprite index), at most C per cell (C: the
    fullest cell). A monster whose centre is in a cell can touch nothing else this tic (P_CheckPosition's box, one step
    out). The grid's lines sit half a unit off whole numbers, where positions (spawns, orthogonal steps) usually are.
    dict(org, nx, ny, C, idx (nx, ny, C) wall indices, ok (nx, ny, C) 1 for a real entry)."""
    if 'v' in _bm: return _bm['v']
    import move_ref as mr
    A, B_ = ml.A.astype(float), ml.B.astype(float)
    lo, hi = np.minimum(A, B_), np.maximum(A, B_)
    org = np.floor(lo.min(0) / BMS) * BMS - BMS + 0.5
    nx, ny = (int(v) for v in np.ceil((hi.max(0) - org) / BMS) + 1)
    spr = tex_data()[3]
    sol = [(NL + j, o['x'], o['y'], mr.SOLID.get(o['t'], 0)) for j, o in enumerate(spr) if mr.SOLID.get(o['t'], 0) > 0]
    def seg_box(a, b, x0, y0, x1, y1):                         # segment a-b meets the box (Liang-Barsky)
        t0, t1 = 0.0, 1.0; d = b - a
        for p, q in ((-d[0], a[0] - x0), (d[0], x1 - a[0]), (-d[1], a[1] - y0), (d[1], y1 - a[1])):
            if p == 0:
                if q < 0: return False
            else:
                r = q / p
                if p < 0: t0 = max(t0, r)
                else: t1 = min(t1, r)
        return t0 <= t1
    cells = {}
    for i in range(nx):
        for j in range(ny):
            x0, y0 = org[0] + i * BMS - BMR, org[1] + j * BMS - BMR; x1, y1 = x0 + BMS + 2 * BMR, y0 + BMS + 2 * BMR
            lst = [k for k in range(NL) if not (hi[k, 0] < x0 or lo[k, 0] > x1 or hi[k, 1] < y0 or lo[k, 1] > y1)
                   and seg_box(A[k], B_[k], x0, y0, x1, y1)]
            lst += [w for w, tx, ty, r in sol if x0 - r < tx < x1 + r and y0 - r < ty < y1 + r]
            cells[i, j] = lst
    C = max(len(v) for v in cells.values())
    idx = np.zeros((nx, ny, C)); ok = np.zeros((nx, ny, C))
    for (i, j), lst in cells.items(): idx[i, j, :len(lst)] = lst; ok[i, j, :len(lst)] = 1.0
    _bm['v'] = dict(org=org, nx=nx, ny=ny, C=C, idx=idx, ok=ok)
    return _bm['v']


def nmovers(kind=None):
    """Movers: the monsters (kind 'imp') and their fireball slots (kind 'ball'), in sprite order."""
    spr = tex_data()[3]
    return sum('mon' in o and (kind is None or (o['mon'] == thk.BALL) == (kind == 'ball')) for o in spr)


thk.TABLES['spr'] = spr_rows


def _rndfx_rows():
    """The shot effects' draws per pellet j (P_SpawnPuff / P_SpawnBlood): z jitter (P_Random() - P_Random()) << 10 (map
    units / 64) and tics P_Random() & 3, from their own offsets in Doom's table (draws are per entity: NOTES)."""
    r = np.array(thk.RNDTABLE, float); i = np.arange(256); out = {}
    for j in range(7):
        out['z%d' % j] = (r[(i + 60 + 3 * j) % 256] - r[(i + 61 + 3 * j) % 256]) / 64.0
        out['t%d' % j] = np.bitwise_and(r[(i + 62 + 3 * j) % 256].astype(int), 3).astype(float)
    return out


thk.TABLES['rndfx'] = _rndfx_rows


def psp_rows():
    """The weapon's picture (thinker.TABLES['psp']): row state * 3 + flash frame (0 none, 1 A, 2 B) -> its weapon's
    canvas texture with that frame (and flash)."""
    gun = tex_data()[7]['gun']; tid = np.zeros(3 * len(thk.STATES))
    pre = [('PUNCH', 0), ('PISTOL', 1), ('SGUN', 2), ('SAW', 3)]
    for i, s_ in enumerate(thk.STATES):
        w_ = next((k for p_, k in pre if s_[0].startswith(p_) and 'FLASH' not in s_[0]), None)
        if w_ is None: continue
        for fl in (0, 1, 2): tid[3 * i + fl] = gun.get((w_, chr(65 + s_[1]), fl), gun[(w_, chr(65 + s_[1]), 0)])
    return dict(tid=tid)
thk.TABLES['psp'] = psp_rows


def face_rows():
    """The status bar face (thinker.TABLES['face']): Doom's face index -> its atlas texture and cell (texdata)."""
    f = np.array(tex_data()[7]['face'], float)
    return dict(tid=f[:, 0], u0=f[:, 1], v0=f[:, 2])
thk.TABLES['face'] = face_rows


def pal_rows():
    """Doom's palettes (thinker.TABLES['pal']): PLAYPAL n = base * (1 - f) + f * tint, fitted (exact to < 1/255): per
    palette f and f * tint (the pixels add it)."""
    b = np.frombuffer(Wad(wad).lump('PLAYPAL'), np.uint8).reshape(-1, 256, 3) / 255.0
    F, T = [], []
    for P_ in b:
        co = [np.linalg.lstsq(np.stack([np.ones(256), b[0][:, ch]], 1), P_[:, ch], rcond=None)[0] for ch in range(3)]
        f_ = 1.0 - float(np.mean([k[1] for k in co])); F.append(max(f_, 0.0)); T.append([max(k[0], 0.0) if f_ > 1e-4 else 0.0 for k in co])
    T = np.array(T)
    return dict(f=np.array(F), r=T[:, 0], g=T[:, 1], b=T[:, 2])
thk.TABLES['pal'] = pal_rows
thk.TABLES['rowt'] = lambda: {'p%d' % y: (np.arange(HT + 1) > y) * 1.0 for y in range(HT)}   # row n: rows y < n (see-through runs)


_tex = {}
def tex_data():
    if 'v' not in _tex:
        import texdata
        _tex['v'] = texdata.build(lv, mp, ml, ui_px=(320.0 / W, 200.0 / HT))   # (the bar: pre-filtered for W x HT)
    return _tex['v']


def nhi():
    """Texture ids are two digits, tid // 16 and tid % 16; the high one takes as many values as there are textures
    (at least 16: 256 ids, as before)."""
    return max(16, -(-len(tex_data()[0]) // 16))


def onehot_families(c):
    """Inputs that are one-hot families (at most one member non-zero on a token, and no unit or head reads one member
    differently from another in a way the analysis could exploit): the engine's structure analysis treats a family as
    one input (any member non-zero: all may be), so tokens that differ only in which member is set share an input
    pattern. Without this every pixel (row one-hot x column) and post token was its own pattern: 124k patterns, the
    analysis' tables over 10 GB."""
    fams = [[k for k in c.inputs if k.startswith(pf) and k[len(pf):].isdigit()]
            for pf in ('ry', 'psl', 'ppj', 'pch', 'pcl', 'qrh', 'qrl', 'qlh', 'qll')]   # (+ sector ids: a monster placed
                                                                       # in another sector stays inside the plan)
    return [[c.inputs[k] for k in f] for f in fams if len(f) > 1]


def row_v(bar):
    """Each screen row's v (the pixels' input; post tokens turn v ranges into rows with it). With the status bar: Doom's
    168-row view, same scale. Sampled a tenth of a row off the pixel centre: with whole-number heights and distances an
    edge can project exactly onto a centre, where both surfaces' cover steps read 0.5 and neither takes the pixel (a
    black line). The shift is the tie rule, like Doom's pixel-centre convention; the picture moves by a tenth of a pixel."""
    if bar: v = (84.0 - (np.arange(HT) + 0.5) * 200.0 / HT) / 160.0
    else: v = camera_inputs(0.0, 0.0, 0.0, 0.0, W, HT)['v'].reshape(HT, W)[:, 0].astype(float)
    dv = abs(v[1] - v[0]) if HT > 1 else 0.0
    return v + 0.1 * dv


_sightl = {}
def sight_lines():
    """The lines that can ever block a monster's sight (the monsters' line copies hold only these): Doom's
    P_CrossSubsector skips a two-sided line whose sides' floors and ceilings are equal, so a line can only block if it
    is one-sided, its sides' heights differ, or a sector on either side can move (tagged by a special, or a manual
    door's back). Things (the sprite tokens after the lines) never block sight. E1M2: 1,990 of 2,640 wall tokens."""
    if 'v' not in _sightl:
        S_, D_, LD = mp['S'], mp['D'], ml.LD; mov = set()
        for L in LD:
            if int(L[3]) == 0: continue
            if int(L[4]): mov |= {i for i, s_ in enumerate(S_) if s_['tag'] == int(L[4])}
            elif L[6] != -1: mov.add(D_[L[6]]['sec'])
        keep = []
        for j, L in enumerate(LD):
            if L[6] == -1: keep.append(j); continue
            a, b = D_[L[5]]['sec'], D_[L[6]]['sec']
            if S_[a]['f'] != S_[b]['f'] or S_[a]['c'] != S_[b]['c'] or a in mov or b in mov: keep.append(j)
        _sightl['v'] = np.array(keep, dtype=np.int64)
    return _sightl['v']


def nwalls(tex):
    return NL + (len(tex_data()[3]) if tex else 0)


def layout(c):
    """Token blocks in sequence order: [periods, texture columns, tables], [sectors], player, walls, columns, pixels. The
    static data comes first: columns fetch see-through posts from the texture tokens (and it is the cacheable prefix)."""
    tex = 'pk1' in c.inputs
    nper = NPER[1] - NPER[0] if tex else 0
    ntex = sum(len(tex_tokens(ids)[0]) for ids in tex_sets()) if tex else 0   # all textures, then see-through ones
    NW = nwalls(tex); NS = len(mp['S']) if tex else 0
    ntab = thk.ntokens(c) if tex else 0                        # table rows (thinker.py: Doom's state table)
    nbm = bmap()['nx'] * bmap()['ny'] * bmap()['C'] if 'bmk1x' in c.inputs else 0   # the blockmap's rows (bmap)
    o = dict(per=0, tex=nper, tab=nper + ntex, bm=nper + ntex + ntab, sec=nper + ntex + ntab + nbm)
    o['player'] = o['sec'] + NS; o['walls'] = o['player'] + 1; o['cols'] = o['walls'] + NW
    o['rays'] = o['cols'] + W; NRT = 12 if 'isray' in c.inputs else 0   # (the shot's ray tokens: after the walls)
    o['spans'] = o['rays'] + NRT; o['posts'] = o['spans'] + (NSPAN * W if tex else 0)   # (spans: per column, its runs)
    o['pix'] = o['posts'] + (NPOST * W if tex else 0)       # (post tokens: per column, its see-through runs)
    o['n'] = o['pix'] + HT * W
    if 'qcs' in c.inputs:                                     # movement: queries, line copies, queries, final token
        o['qa'] = o['n']; o['copies'] = o['qa'] + ct.NA; o['mcop'] = o['copies'] + NW
        o['mpair'] = o['mcop'] + (len(sight_lines()) * -(-nmovers('imp') // MSLOT) if 'mcp' in c.inputs else 0)
        o['qb'] = o['mpair'] + (nmovers('imp') * bmap()['C'] if 'ispair' in c.inputs else 0); o['final'] = o['qb'] + ct.NB
        o['n'] = o['final'] + 1
        if 'isshot' in c.inputs:                              # the shot (after the pixels: it reads the crosshair's)
            o['shot'] = o['n']; o['n'] += 1
        if 'mdq0' in c.inputs:                                # the movers' decision tokens
            o['mdec'] = o['n']; o['n'] += nmovers()
        if 'ispend' in c.inputs:                              # the player's last token (damage, health, face)
            o['pend'] = o['n']; o['n'] += 1
        if 'issd' in c.inputs:                                # the sectors' decision tokens (doors, lifts)
            o['sdec'] = o['n']; o['n'] += len(mp['S'])
        if 'isfxd' in c.inputs:                               # the shot's effects' decision tokens
            import texdata as td
            o['fxd'] = o['n']; o['n'] += td.NFX
    # the prefix (periods, texture tokens) is cached by the engine (prefix_inputs, engine()): positions count from the
    # first frame token, the prefix's are negative, and embed() returns the frame tokens only
    P = o['sec']; o['N'] = o['n']; o = {k: (v - P if k != 'N' else v) for k, v in o.items()}; o['P'] = P
    return o


def tex_sets():
    """The two sets of texture tokens: every texture, then the see-through ones again (their own keys)."""
    return [np.arange(len(tex_data()[0])), np.array(tex_data()[4])]


_tt = {}
def tex_tokens(ids):
    """Texture tokens for textures ids, at native sizes: per texture, per column, per block of RB rows (rows padded to
    whole blocks, transparent). Returns per token: texture id, column, block, the column's centre in stored u (0..TS:
    TS / width apart), its RB texels (RB, rgba), and (see-through) its posts (2 MAXP)."""
    key = tuple(int(i) for i in ids)
    if key in _tt: return _tt[key]
    tex, posts = tex_data()[0], tex_data()[8]
    T, C, Bk, Pz, BL, PO = [], [], [], [], [], []
    for t in ids:
        im = tex[t]; nr, nc = im.shape[:2]; nb = -(-nr // RB)
        im = np.concatenate([im, np.zeros((nb * RB - nr, nc, 4))]) if nb * RB > nr else im
        T.append(np.full(nc * nb, t)); C.append(np.repeat(np.arange(nc), nb)); Bk.append(np.tile(np.arange(nb), nc))
        Pz.append(np.repeat((np.arange(nc) + 0.5) * TS / nc, nb))
        BL.append(im.transpose(1, 0, 2).reshape(nc, nb, RB, 4).reshape(-1, RB, 4))
        po = posts[t] if posts[t] is not None else np.zeros((nc, MAXP, 2))
        PO.append(np.repeat(po.reshape(nc, 2 * MAXP), nb, axis=0))
    _tt[key] = tuple(np.concatenate(a) for a in (T, C, Bk, Pz, BL, PO))
    return _tt[key]


_pre_in = {}
def prefix_inputs(c):
    """The prefix tokens' non-zero inputs (row, channel, value), never a dense matrix: periods, then the texture
    tokens (per set: every texture, then the see-through ones; per texture column NBLK blocks of RB rows)."""
    if 'v' in _pre_in: return _pre_in['v']
    import torch
    from compiler import B as BALL
    txs, _, _, _, see = tex_data()[:5]
    R, C, V = [], [], []
    def put(rows, name, vals_):
        if name not in c.inputs: return                       # a table field this circuit never reads (no game: rnd_v2)
        vals_ = np.broadcast_to(np.asarray(vals_, np.float64), rows.shape); m_ = vals_ != 0
        R.append(rows[m_]); C.append(np.full(int(m_.sum()), c.inputs[name])); V.append(vals_[m_])
    pad = lambda n2: np.sqrt(n2.max() * 1.0001 - n2)         # attention normalises each key's length: keep them equal
    nn = np.arange(*NPER); rp = np.arange(len(nn))
    pk1, pk2 = 2 * (nn + 0.5), 1.0 - (nn + 0.5) ** 2          # + 1: the winner scores >= x^2 + 3/4, above 0
    put(rp, 'pn', nn); put(rp, 'pk1', pk1); put(rp, 'pk2', pk2); put(rp, 'pkpad', pad(pk1 ** 2 + pk2 ** 2))
    start = len(nn)
    for pf, ids in zip('ts', tex_sets()):
        ti, cc, bb, pos, blk, po_ = tex_tokens(ids)
        rows = start + np.arange(len(ti)); start = rows[-1] + 1
        for i in range(nhi()): put(rows, '%sh%d' % (pf, i), ti // 16 == i)
        for i in range(16): put(rows, '%sl%d' % (pf, i), ti % 16 == i)
        for i in range(NBLK): put(rows, '%sb%d' % (pf, i), bb == i)
        put(rows, 'tbn', bb)                                       # the block's number (fetch returns it)
        k1, k2 = 2 * pos, -pos ** 2                                # nearest column centre (stored u: TS / width apart)
        put(rows, pf + 'k1', k1); put(rows, pf + 'k2', k2); put(rows, pf + 'kpad', pad(3 * 100.0 ** 2 + k1 ** 2 + k2 ** 2))
        for r in range(RB):
            for ch in range(3): put(rows, 'tx%d' % (3 * r + ch), blk[:, r, ch])
            put(rows, 'ta%d' % r, blk[:, r, 3])
        if pf == 's':                                          # posts: (start, end) x MAXP per (texture, column)
            for i in range(2 * MAXP): put(rows, 'tp%d' % i, po_[:, i])
    tabs, start = thk.prefix_puts(c, start)                     # then the tables' rows
    for rows, name, vals_ in tabs: put(rows, name, vals_)
    if 'bmk1x' in c.inputs:                                    # then the blockmap: a row per (cell, slot) (monster_stage)
        bm = bmap(); nx, ny, C_ = bm['nx'], bm['ny'], bm['C']
        ii, jj, ss_ = (a.ravel().astype(float) for a in np.meshgrid(np.arange(nx), np.arange(ny), np.arange(C_), indexing='ij'))
        rows = start + np.arange(nx * ny * C_); start = rows[-1] + 1
        for s_ in range(C_): put(rows, 'bms%d' % s_, ss_ == s_)
        k1x, k2x, k1y, k2y = 2 * ii, -ii ** 2, 2 * jj, -jj ** 2
        put(rows, 'bmk1x', k1x); put(rows, 'bmk2x', k2x); put(rows, 'bmk1y', k1y); put(rows, 'bmk2y', k2y)
        put(rows, 'bmkpad', pad(100.0 ** 2 + k1x ** 2 + k2x ** 2 + k1y ** 2 + k2y ** 2))
        put(rows, 'bmw', bm['idx'].ravel()); put(rows, 'bmok', bm['ok'].ravel())
    P = start
    rows, cols, vals_ = np.concatenate(R), np.concatenate(C), np.concatenate(V)
    bal = np.arange(P); extra = [c.n + i for i in range(c.NBAL - 1)]  # the ballast, on every token
    rows = np.concatenate([rows, bal] + [bal] * len(extra)); cols = np.concatenate([cols, np.zeros(P, int)] + [np.full(P, e) for e in extra])
    vals_ = np.concatenate([vals_, np.full(P, BALL)] + [np.full(P, BALL)] * len(extra))
    t_ = lambda a, d: torch.as_tensor(a, dtype=d, device='cuda')
    _pre_in['v'] = (int(P), t_(rows, torch.long), t_(cols, torch.long), t_(vals_, torch.float32))
    return _pre_in['v']


# ---- a disk cache for the slow start-up steps (compiling, building the engine, planning): keyed on every repo source
# file this run loaded, the resolution, the settings and the sprites' positions; any change rebuilds. In .cache/.
CACHE = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '.cache')
DBGCOL = os.environ.get('DBGCOL', '0') != '0'
ADOPT = os.environ.get('ADOPT', '1') != '0'                # planned engines run frames in place in their x (Engine.adopt)
ENVS = ('MAP', 'DBGCOL', 'MSLOT', 'KS', 'KG', 'WG', 'RB', 'TOPK', 'CHUNK', 'FUSE', 'TS', 'REUSE', 'STRUCT')        # (the imp: its position is part of the key)


def _key(*extra):
    import hashlib
    root = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
    h = hashlib.sha1()
    main = os.path.abspath(getattr(sys.modules.get('__main__'), '__file__', '') or '')   # (the script itself: not part
    for f in sorted({os.path.abspath(m.__file__) for m in list(sys.modules.values()) if getattr(m, '__file__', None)} - {main}):   # of the network)
        if f.startswith(root) and '.venv' not in f and f.endswith('.py') and os.path.isfile(f): h.update(f.encode()); h.update(open(f, 'rb').read())
    # (movers' positions are inputs only: a monster moved, even into another sector, compiles to identical weights)
    spr = [(o.get('x'), o.get('y'), o.get('sec')) for o in tex_data()[3] if 'mon' not in o]
    h.update(repr((W, HT, K, [(e, os.environ.get(e)) for e in ENVS], spr, extra)).encode())
    return h.hexdigest()[:16]


CACHE_GB = float(os.environ.get('CACHE_GB', 20))              # the cache keeps its newest entries up to this size


def cache_trim(keep_gb=None):
    """Delete the least recently used cache entries (and stale .tmp files) beyond keep_gb. Every code change makes
    new keys (engines are 1-5 GB each): unbounded, the cache filled the disk (134 GB, the drive full)."""
    if not os.path.isdir(CACHE): return
    keep = (CACHE_GB if keep_gb is None else keep_gb) * 2 ** 30
    fs = [os.path.join(CACHE, f) for f in os.listdir(CACHE)]
    for f in fs:
        if f.endswith('.tmp'): os.remove(f)
    fs = sorted((f for f in fs if os.path.isfile(f)), key=os.path.getmtime, reverse=True)   # (a load touches it: Windows keeps no access times)
    tot = 0
    for f in fs:
        tot += os.path.getsize(f)
        if tot > keep: os.remove(f)


def _cached(name, key, make, save, load):
    from progress import log
    path = os.path.join(CACHE, f'{name}_{key}')
    if os.path.exists(path):
        log(f'{name}: loading from the cache'); r = load(path); os.utime(path); log(f'{name}: loaded')
        try: r._loaded = True                                  # (planned(): no reload needed)
        except AttributeError: pass
        return r
    log(f'{name}: not cached, building'); r = make(); log(f'{name}: built, saving to the cache')
    os.makedirs(CACHE, exist_ok=True); cache_trim()
    save(r, path + '.tmp'); os.replace(path + '.tmp', path); log(f'{name}: saved'); return r


def compile_vis(tex=False, control=False):
    """The circuit (cached on disk; see _key)."""
    import pickle
    return _cached('circuit', _key('vis', tex, control), lambda: _compile_vis(tex, control),
                   lambda r, p: pickle.dump(r, open(p, 'wb'), protocol=pickle.HIGHEST_PROTOCOL), lambda p: pickle.load(open(p, 'rb')))


_suite = {}                                                  # exp/suite.py: one shared plan for the tests


def circuit_sig(c):
    """Which circuit this is, for the suite: its size and heads, and where the sprites stand (tests that move sprites
    before compiling get a circuit of their own)."""
    return (c.n, c.L, len(c.attns), tuple((o['x'], o['y'], o.get('sec')) for o in tex_data()[3] if 'mon' not in o))


def _covers(spec, rows, OC):
    """Does the shared plan (row -> channels) compute every (row, channel) this request asks for?"""
    req = [(rows, OC)] if OC is not None else rows
    for rs, cs in req:
        cs = set(int(v) for v in cs)
        for r in rs:
            have = spec.get(int(r))
            if have is None or not cs <= have: return False
    return True


def planned(c, x, rows, OC=None):
    """engine(c) planned for x (rows, OC as Engine.plan: rows and channels, or OC None and rows [(rows, channels)]),
    from the disk cache when the code, settings and x match. Under exp/suite.py: the suite's shared engine when it
    was planned for the same circuit and covers the request (it was planned from the start frame and holds for every
    state the host may write, as play_live's plan does); else a plan of its own."""
    import torch
    if _suite.get('eng') is not None:
        from progress import log
        if _suite['sig'] == circuit_sig(c) and x.shape == _suite['shape'] and _covers(_suite['spec'], rows, OC):
            log('suite: the shared plan'); return _suite['eng']
        log('suite: this test needs a plan of its own (another circuit, or outputs the shared plan lacks)')
    from engine import Engine
    g = torch.Generator(device='cpu').manual_seed(0)
    probe = torch.rand(x.shape[1], generator=g, dtype=torch.float64).to(x.device)
    fp = torch.cat([x[i:i + 4096].double() @ probe for i in range(0, len(x), 4096)]).cpu().numpy()   # a fingerprint of x:
                                                                       # one number per token (in chunks: x can be 4 GB)
    import hashlib
    spec = [(list(r_), list(c_)) for r_, c_ in rows] if OC is None else (list(rows), list(OC))
    key = _key('plan', hashlib.sha1(fp.tobytes()).hexdigest(), spec, x.shape)
    def make():
        eng = engine(c); eng.plan(x, rows, OC); return eng
    eng = _cached('engine', key, make, lambda e, p: e.save(p), lambda p: Engine.load(p))
    adopt = lambda e: (e.adopt(x), e)[1] if ADOPT else e      # frames in place in x: one copy of the frame on the GPU
    if not getattr(eng, '_loaded', False):
        # just planned: the probe's leftovers hold GBs of GPU memory, and a card that full spills into system memory
        # (frames ran 2-5x slower, erratically). Start clean: load the saved plan instead.
        import gc
        from progress import log
        del eng; gc.collect(); torch.cuda.empty_cache()
        eng = Engine.load(os.path.join(CACHE, f'engine_{key}')); log('engine: reloaded clean from the cache')
    return adopt(eng)


def engine(c, dtype=None):
    """The engine for circuit c, its prefix (the textures) cached."""
    import torch
    from engine import Engine
    eng = Engine(build_attn(c, lazy='cuda'), dtype or torch.float32)
    # heads with declared key tokens (compiler.attend's keyon), by (layer, head) as stock.build_attn numbers them
    eng.keyon, per = {}, {}
    for a in c.attns:
        h = per.get(a['layer'], 0); per[a['layer']] = h + 1
        if a.get('keyon'):
            assert max(a['keyon']) < c.H, 'keyon: channel ids after compiler.finish'
            eng.keyon[(a['layer'] - 1, h)] = torch.tensor(a['keyon'], device='cuda')
    eng.writable = writable(c); eng.families = onehot_families(c)
    if 'pk1' in c.inputs: eng.set_prefix(*prefix_inputs(c))
    return eng


_lines = {}
def embed(c, P, eye, ang, st=None, btn=(0, 0, 0), hud=HUD0):
    """st: the movement state (control.STATE, map units), btn: (forward, strafe right, turn left), each -1, 0 or 1;
    hud: ammo, health, armour (with the status bar)."""
    cam = camera_inputs(P[0], P[1], eye, ang, W, HT)
    u = cam['u'].reshape(HT, W)[0]
    bar = 'isbar' in c.inputs
    v = row_v(bar); dv = abs(v[1] - v[0]) if HT > 1 else 0.0
    lay = layout(c); n = lay['n']; tex = 'pk1' in c.inputs   # the frame tokens (prefix_inputs: the rest)
    vals = {k: np.zeros(n, np.float32) for k in c.inputs}
    pl = lay['player']; vals['isply'][pl] = 1.0; vals['rdply'][pl:lay['pix']] = 1.0; vals['rdply'][lay['pix']:] = 1.0
    vals['isw'][lay['walls']:lay['walls'] + nwalls(tex)] = 1.0
    for k, val in (('px', P[0] / SC), ('py', P[1] / SC), ('e', eye / SC), ('ca', np.cos(ang)), ('sa', np.sin(ang))):
        vals[k][pl] = val
    NW = nwalls(tex); w0 = lay['walls']
    w = slice(w0, w0 + NL); cs = slice(lay['cols'], lay['cols'] + W); ps = slice(lay['pix'], lay['pix'] + HT * W)
    E_ = ml.B - ml.A; ln = np.hypot(E_[:, 0], E_[:, 1]); nrm = np.stack([E_[:, 1], -E_[:, 0]], 1) / ln[:, None]
    vals['ax'][w], vals['ay'][w] = ml.A[:, 0] / SC, ml.A[:, 1] / SC
    vals['bx'][w], vals['by'][w] = ml.B[:, 0] / SC, ml.B[:, 1] / SC
    vals['nx'][w], vals['ny'][w] = nrm[:, 0], nrm[:, 1]
    vals['cw'][w] = (nrm * ml.A).sum(1) / SC
    if not tex:
        vals['lo'][w], vals['hi'][w] = np.where(ml.os, 0, ml.lo) / SC, np.where(ml.os, 0, ml.hi) / SC
        for nm, side, fld in (('fR', ml.R, 'f'), ('cR', ml.R, 'c'), ('fL', ml.Lf, 'f'), ('cL', ml.Lf, 'c')):
            vals[nm][w] = [(sd if sd is not None else ml.R[j])[fld] / SC for j, sd in enumerate(side)]
    vals['os'][w] = ml.os
    vals['tb'][w] = (np.arange(NL) + 1) / NW
    if tex:
        txs, side, _, spr, see = tex_data()[:5]
        vals['ex'][w], vals['ey'][w] = E_[:, 0] / ln, E_[:, 1] / ln; vals['wlen'][w] = ln / SC
        vals['issee'][w] = (side[0][:, 22] > 0) | (side[1][:, 22] > 0)        # a see-through middle: the grate list
        vals['nopeel'][w] = invisible_lines()
        for g in range(WG): vals['wng%d' % g][w] = np.where(np.arange(NL) % WG != g, -LAM, 0.0)   # wall-list groups
        for i in range(NF): vals['sR%d' % i][w] = side[0][:, i]; vals['sL%d' % i][w] = side[1][:, i]
        for s_i, pf in ((0, 'dR'), (1, 'dL')):
            for k, a_ in side['dep'][s_i].items(): vals[pf + k][w] = a_
        # sectors: the world state the walls read
        S_ = mp['S']; ss = slice(lay['sec'], lay['sec'] + len(S_)); sid = np.arange(len(S_)); secflat = tex_data()[5]
        for i in range(SH): vals['zh%d' % i][ss] = sid // 16 == i
        for i in range(16): vals['zl%d' % i][ss] = sid % 16 == i
        vals['sf'][ss] = [S['f'] for S in S_]; vals['sc'][ss] = [S['c'] for S in S_]
        vals['slev'][ss] = [S['light'] >> 4 for S in S_]; vals['sft'][ss], vals['sct'][ss] = secflat[:, 0], secflat[:, 1]
        D_ = mp['D']
        secR = [D_[L[5]]['sec'] for L in ml.LD]; secL = [D_[L[6]]['sec'] if L[6] != -1 else D_[L[5]]['sec'] for L in ml.LD]
        sp = slice(w0 + NL, w0 + NW)                         # sprites: walls whose ends turn with the camera
        TP = np.array([[o['x'], o['y']] for o in spr], float).reshape(-1, 2) / SC
        vals['ax'][sp], vals['ay'][sp] = TP[:, 0], TP[:, 1]; vals['bx'][sp], vals['by'][sp] = TP[:, 0], TP[:, 1]
        vals['aoff'][sp] = [o['aoff'] / SC for o in spr]; vals['boff'][sp] = [o['boff'] / SC for o in spr]
        mrow = np.array(['mon' in o for o in spr], bool)        # monsters: facing, and the walk cycle staggered
        if mrow.any():
            mr = np.arange(w0 + NL, w0 + NW)[mrow]; ang_ = np.radians([o['ang'] for o in spr if 'mon' in o])
            vals['ismon'][mr] = 1.0; vals['mca'][mr], vals['msa'][mr] = np.cos(ang_), np.sin(ang_)
            ball = np.array([o['mon'] == thk.BALL for o in spr if 'mon' in o]); imp = ~ball; NI_ = int(imp.sum())
            vals['isball'][mr[ball]] = 1.0
            base = spr_base(); vals['msb'][mr] = [base[o['mon']] for o in spr if 'mon' in o]   # its sprite table rows
            # Doom's spawn: the spawn state, its tics drawn 1..10 (P_SpawnMapThing); here a fixed stagger. A fireball
            # slot starts empty (no picture, forever)
            MT_ = [o['mon'] for o in spr if 'mon' in o and o['mon'] != thk.BALL]
            vals['mst'][mr[imp]] = [thk.SID[thk.MOBJ[t_]['spawn']] for t_ in MT_]; vals['mtics'][mr[imp]] = 1 + (np.arange(NI_) * 3) % 10
            if 'mdeaf' in vals: vals['mdeaf'][mr[imp]] = [o.get('deaf', 0.0) for o in spr if 'mon' in o and o['mon'] != thk.BALL]
            vals['mst'][mr[ball]] = thk.SID[thk.MOBJ[thk.BALL]['spawn']]; vals['mtics'][mr[ball]] = -1.0
            if 'mhp' in vals: vals['mhp'][mr[imp]] = [thk.MOBJ[t_]['health'] for t_ in MT_]
            if 'mz' in vals:                                     # an imp stands on its spawn sector's floor
                fz = np.array([mp['S'][o['sec']]['f'] for o in spr if 'mon' in o], float)   # (by its sector: tests move imps)
                vals['mz'][mr[imp]] = fz[imp]
                if 'mcf' in vals: vals['mcf'][mr[imp]] = fz[imp]
                if 'msid' in vals: vals['msid'][mr[imp]] = np.array([o['sec'] for o in spr if 'mon' in o], float)[imp]
            if 'mcnt' in vals: vals['mcnt'][mr[imp]] = (np.arange(NI_) * 5) % 16
            if 'mdir' in vals: vals['mdir'][mr] = 8.0                   # no direction yet (DI_NODIR)
            for m_, r_ in enumerate(mr): vals['mone%d' % m_][r_] = 1.0
            if 'mdq0' in vals:
                for m_ in range(len(mr)): vals['mdq%d' % m_][lay['mdec'] + m_] = 1.0
                for j in range(len(mr) - NI_):                   # fireball j belongs to imp j
                    vals['isbdec'][lay['mdec'] + NI_ + j] = 1.0; vals['mob%d' % j][lay['mdec'] + NI_ + j] = 1.0
        vals['cwx'][sp], vals['cwy'][sp] = -TP[:, 0], -TP[:, 1]; vals['spr'][sp] = 1.0
        if 'shoot' in vals: vals['shoot'][sp] = [float(o['t'] == 2035) for o in spr]   # barrels (no health yet: they only stop bullets)
        if 'thr' in vals:                                     # things' boxes for the shot's rays: radius and height
            th_ = [thk.MOBJ[o['mon']] if 'mon' in o and o['mon'] in thk.MOBJ else None for o in spr]
            vals['thr'][sp] = [t['radius'] if t else (10.0 if o['t'] == 2035 else 0.0) for t, o in zip(th_, spr)]
            vals['thh'][sp] = [t['height'] if t else (42.0 if o['t'] == 2035 else 0.0) for t, o in zip(th_, spr)]
        if 'isdrop' in vals:                                  # drops: their monster's floor and health to start
            mvz = [o for o in spr if 'mon' in o]
            for j, o in enumerate(spr):
                if o.get('dropper') is None: continue
                r_ = w0 + NL + j; mo = mvz[o['dropper']]; vals['isdrop'][r_] = 1.0
                vals['dhp'][r_] = thk.MOBJ[mo['mon']]['health']; vals['mz'][r_] = mp['S'][mo['sec']]['f']
        if 'ispick' in vals:                                  # pickups: what each checks and gives (texdata.PICKUPS)
            import texdata as td
            for j, o in enumerate(spr):
                if 'pick' not in o: continue
                if 'psnd' in vals:
                    vals['psnd'][w0 + NL + j] = thk.SND['wpnup' if o['pick'] in (2001, 2002, 2003, 2004, 2005, 2006) else
                                                       'getpow' if o['pick'] in (2013, 2022, 2023, 2024, 2025, 2026, 2045) else 'itemup']
                r_ = w0 + NL + j; need, cap, gain = (td.PICKUPS_DROP if o.get('dropper') is not None else td.PICKUPS)[o['pick']][:3]
                alt = (td.PICKUPS_DROP if o.get('dropper') is not None else td.PICKUPS)[o['pick']][3:]
                vals['ispick'][r_] = 1.0
                if alt: vals['pn2_' + alt[0][0]][r_] = 1.0; vals['pcap2'][r_] = alt[0][1]
                if need: vals['pn_' + need][r_] = 1.0; vals['pcap'][r_] = cap
                else: vals['palw'][r_] = 1.0
                for b_, a_ in gain.items(): vals['pg_' + b_][r_] = a_
        fs = np.array([o['fields'] for o in spr]).reshape(-1, NF)
        for i in range(NF): vals['sR%d' % i][sp] = fs[:, i]; vals['sL%d' % i][sp] = fs[:, i]
        for pf in ('dR', 'dL'):
            for k in (spr[0]['dep'] if spr else []): vals[pf + k][sp] = [o['dep'][k] for o in spr]
        secs = np.array(secR + [o['sec'] for o in spr]); secs2 = np.array(secL + [o['sec'] for o in spr])   # sprites: one sector
        def put_sec(rows, a_, b_):
            for i in range(SH): vals['qrh%d' % i][rows] = a_ // 16 == i; vals['qlh%d' % i][rows] = b_ // 16 == i
            for i in range(16): vals['qrl%d' % i][rows] = a_ % 16 == i; vals['qll%d' % i][rows] = b_ % 16 == i
            vals['issq'][rows] = 1.0
        put_sec(slice(w0, w0 + NW), secs, secs2)
        vals['tb'][sp] = (np.arange(NL, NW) + 1) / NW
        # (periods and texture tokens: the prefix, prefix_inputs())
    else:
        cR, cL = wall_colours()
        for i in range(12): vals['cR%d' % i][w] = cR[:, i]; vals['cL%d' % i][w] = cL[:, i]
    ids = np.arange(NW) + 1
    for i, dg in enumerate((ids // 256, ids // 16 % 16, ids % 16)): vals['dig%d' % i][w0:w0 + NW] = dg
    for j in range(NW): vals['w%d' % j][w0 + j] = 1.0
    vals['iscol'][cs] = 1.0; vals['u'][cs] = u
    tcol = np.zeros((W, 2 * W))
    for x in range(W): tcol[x, :x + 1] = 1.0; tcol[x, W + x + 1:] = 1.0
    for i in range(2 * W): vals['t%d' % i][cs] = tcol[:, i]
    vals['ispix'][ps] = 1.0
    yy, xx = np.mgrid[0:HT, 0:W]
    if 'isspan' in vals:                                      # span tokens: per column x, entry k from below / above, the middle
        sp0 = lay['spans']; xs_ = np.repeat(np.arange(W), NSPAN); jj = np.tile(np.arange(NSPAN), W)
        gg, ii = jj // (2 * KP + 1), jj % (2 * KP + 1)            # per column: per group, 2 KP + 1 runs
        sps = slice(sp0, sp0 + NSPAN * W); vals['rdply'][sps] = 0.0
        vals['isspan'][sps] = 1.0; vals['pxi'][sps] = xs_
        kk_ = np.where(ii < 2 * KP, ii // 2, KP - 1)
        for k in range(KP): vals['spk%d' % k][sps] = kk_ == k
        for g in range(WG): vals['spg%d' % g][sps] = gg == g
        vals['slo'][sps] = (ii < 2 * KP) & (ii % 2 == 0); vals['shi'][sps] = (ii < 2 * KP) & (ii % 2 == 1); vals['smid'][sps] = ii == 2 * KP
        for rows_, xv in ((sps, xs_), (ps, xx.ravel())):          # the column's id digits: span keys, pixel queries
            for i in range((W + 15) // 16): vals['cxh%d' % i][rows_] = xv // 16 == i
            for i in range(16): vals['cxl%d' % i][rows_] = xv % 16 == i
    if 'ispost' in vals:                                      # post tokens: per column x, per slot, per post; then 'nothing'
        po0 = lay['posts']; xp_ = np.repeat(np.arange(W), NPOST); jp = np.tile(np.arange(NPOST), W)
        pss = slice(po0, po0 + NPOST * W); vals['rdply'][pss] = 0.0
        vals['ispost'][pss] = 1.0; vals['pxi'][pss] = xp_; vals['pnone'][pss] = jp == NPOST - 1
        for k in range(KS + KG): vals['psl%d' % k][pss] = (jp < NPOST - 1) & (jp // MAXP == k)
        for j in range(MAXP): vals['ppj%d' % j][pss] = (jp < NPOST - 1) & (jp % MAXP == j)
        for i in range((W + 15) // 16): vals['pch%d' % i][pss] = xp_ // 16 == i
        for i in range(16): vals['pcl%d' % i][pss] = xp_ % 16 == i
        for y in range(HT): vals['ry%d' % y][ps] = yy.ravel() == y
        if 'iscrow' in vals: vals['iscrow'][ps] = yy.ravel() == int(84 * HT / 200)
    vals['v'][ps] = v[yy.ravel()]
    if tex:                                                   # the eye-level row (odd heights) sees no floor: 1/v -> 0 there
        vy = v[yy.ravel()]; vals['invv'][ps] = np.divide(1.0, vy, out=np.zeros(len(vy)), where=np.abs(vy) > 0.25 * dv)
        vals['pu'][ps] = u[xx.ravel()]
    vals['pxi'][ps] = xx.ravel()
    kk = np.arange(W, dtype=float); n2 = 4 * kk ** 2 + (0.5 - kk ** 2) ** 2       # (thinker.read's key, padded to one length)
    vals['ck1'][cs], vals['ck2'][cs] = 2.0 * kk, 0.5 - kk ** 2
    vals['ckpad'][cs] = np.sqrt(n2.max() * 1.0001 - n2)
    if bar:
        import texdata as td
        ui = tex_data()[7]; HV = int(round(HT * 168 / 200))
        for k, val in zip(HUD, hud): vals[k][pl] = val
        vals['wst'][pl], vals['wtics'][pl] = thk.SID['PISTOL'], 1.0          # the pistol, ready; random index 0
        vals['pvh'][pl] = ct.VIEW                                            # (Doom's viewheight: 41 while alive)
        vals['fst'][pl], vals['ftics'][pl] = thk.SID['LIGHTDONE'], -1.0      # no flash
        vals['wtid'][pl] = ui['gun'][(1, 'A', 0)]; vals['wpn'][pl] = 1.0; vals['wpend'][pl] = float(thk.NOWPN)   # the pistol
        vals['ftid'][pl], vals['fu0'][pl], vals['fv0'][pl] = ui['face'][0]            # looking straight, healthy
        if 'iscross' in vals: vals['iscross'][ps] = (yy.ravel() == int(84 * HT / 200)) & (xx.ravel() == W // 2)   # the crosshair: view centre
        vals['isshot'][lay['shot']] = 1.0
        if 'isray' in vals:                                   # the ray tokens: the aim tries, the shot rays, melee
            vals['isray'][lay['rays']:lay['rays'] + 12] = 1.0
            for r in range(12): vals['rq%d' % r][lay['rays'] + r] = 1.0
        if 'ispend' in vals: vals['ispend'][lay['pend']] = 1.0
        if 'isfxd' in vals:                                   # the effects: sprites (empty) and their decision tokens
            import texdata as td
            fxr_ = [w0 + NL + j for j, o in enumerate(spr) if 'fx' in o]; e0 = float(spr_base()[td.PUFF] + 32)
            for k, r_ in enumerate(fxr_):
                vals['isfx'][r_] = 1.0; vals['fxo%d' % k][r_] = 1.0; vals['fxr'][r_] = e0
                d_ = lay['fxd'] + k; vals['isfxd'][d_] = 1.0; vals['fxq%d' % k][d_] = 1.0
                vals['fxj%d' % (k % 7)][d_] = 1.0; vals['fxs'][d_] = float(k // 7)
        X = (xx.ravel() + 0.5) * 320.0 / W; Y = (yy.ravel() + 0.5) * 200.0 / HT; Yb = Y - 168.0
        # each screen pixel samples the centre of the first texel of its box (the pictures are pre-filtered over it)
        kb, kd, kf = (ui['k'][n_] for n_ in ('bar', 'dig', 'face'))
        inb = yy.ravel() >= HV; pix = lambda nm, m_, a_: vals[nm].__setitem__(ps, np.where(m_, a_, 0.0))
        tile = np.clip(X // 64, 0, 4).astype(int)
        pix('isbar', inb, 1.0); pix('btid', inb, np.array(ui['bar'])[tile]); pix('bu', inb, (X - 64 * tile) * (TS / 64) - kb[0] / 2 + 0.5); pix('bv', inb, Yb * 2 * (TS / 64) - kb[1] / 2 + 0.5)   # (64-pixel tiles, stored at TS)
        dsum = {k: np.zeros(len(X)) for k in ('du', 'dv', 'dbase', 'ku', 'kv', 'ktid')}
        for n_, (_, right, ny_, gw, gh, gb, kd) in enumerate(ui['nums']):      # every number (texdata.UI_NUMS)
            for p_ in range(3):
                x0 = right - (p_ + 1) * gw
                m_ = inb & (X >= x0) & (X < x0 + gw) & (Yb >= ny_) & (Yb < ny_ + gh)
                vals['bn%d' % n_][ps] += m_; vals['bp%d' % p_][ps] += m_; dsum['dbase'] += m_ * gb
                dsum['du'] += m_ * ((X - x0) * TS / gw - kd[0] / 2 + 0.5); dsum['dv'] += m_ * ((Yb - ny_) * TS / gh - kd[1] / 2 + 0.5)
        for j, (_, kt, kx0, ky0, kw, kh, kk) in enumerate(ui['keys']):         # the key boxes
            m_ = inb & (X >= kx0) & (X < kx0 + kw) & (Yb >= ky0) & (Yb < ky0 + kh)
            vals['iskey%d' % j][ps] += m_; dsum['ktid'] += m_ * kt
            dsum['ku'] += m_ * ((X - kx0) * TS / kw - kk[0] / 2 + 0.5); dsum['kv'] += m_ * ((Yb - ky0) * TS / kh - kk[1] / 2 + 0.5)
        for k_, a_ in dsum.items(): vals[k_][ps] = a_
        # (texel coordinates on whole numbers tie two texels: sampled at the centre of the texel
        # before: the left / upper one, with a clear margin, so the bar's left borders stay on screen at 160 wide,
        # where a pixel's centre falls between two bar pixels)
        fx0, fy0, fcw, fch = ui['fcanvas']                     # the face: where in its canvas (one texel a bar pixel)
        m_ = inb & (X >= fx0) & (X < fx0 + fcw) & (Yb >= fy0) & (Yb < fy0 + fch)
        pix('isface', m_, 1.0); pix('fu', m_, (X - fx0) * TS / 128.0 - kf[0] / 2 + 0.5); pix('fv', m_, (Yb - fy0) * TS / 128.0 - kf[1] / 2 + 0.5)
        for k_, (x1, ytop, sw_, sh_) in enumerate(ui['gcanvas']):   # each weapon's canvas (Doom's psprite placement)
            kg = ui['k']['gun%d' % k_]
            m_ = (~inb) & (X >= x1) & (X < x1 + sw_) & (Y >= ytop) & (Y < ytop + sh_)
            pix('isweap%d' % k_, m_, 1.0); pix('wu%d' % k_, m_, (X - x1) * TS / sw_ - kg[0] / 2 + 0.5)
            pix('wv%d' % k_, m_, (Y - ytop) - kg[1] / 2 + 0.5)   # (native rows)
        # the intermission: every pixel's place in the tally picture (64x50 tiles), and the numbers' cells
        IU = ui['inter']; ki = ui['k']['inter']; kn = ui['k']['wnum']
        tr, tq = np.clip(Y // IU['th'], 0, 3).astype(int), np.clip(X // IU['tw'], 0, 4).astype(int)
        vals['itid'][ps] = np.array(IU['tiles'])[tr, tq]
        vals['iu'][ps] = (X - IU['tw'] * tq) * TS / IU['tw'] - ki[0] / 2 + 0.5
        vals['iv'][ps] = (Y - IU['th'] * tr) * TS / IU['th'] - ki[1] / 2 + 0.5
        isum = {k: np.zeros(len(X)) for k in ('gu', 'gv', 'ibz', 'isy', 'isyt')}
        fw, fh = IU['fw'], IU['fh']
        for f_, (right, top, nd, bz, sym, sx) in enumerate(IU['fields']):
            iny = (Y >= top) & (Y < top + fh)
            for p_ in range(nd):
                x0 = right - (p_ + 1) * fw; m_ = iny & (X >= x0) & (X < x0 + fw)
                vals['in%d' % f_][ps] += m_; vals['ip%d' % p_][ps] += m_; isum['ibz'] += m_ * bz
                isum['gu'] += m_ * ((X - x0) * TS / fw - kn[0] / 2 + 0.5); isum['gv'] += m_ * ((Y - top) * TS / fh - kn[1] / 2 + 0.5)
            if sym:
                st_, sw2, sh2, kk = IU['sym'][sym]; m_ = (Y >= top) & (Y < top + sh2) & (X >= sx) & (X < sx + sw2)
                vals['in%d' % f_][ps] += m_; isum['isy'] += m_; isum['isyt'] += m_ * st_
                isum['gu'] += m_ * ((X - sx) * TS / sw2 - kk[0] / 2 + 0.5); isum['gv'] += m_ * ((Y - top) * TS / sh2 - kk[1] / 2 + 0.5)
        for k_, a_ in isum.items(): vals[k_][ps] = a_
    if 'qcs' in c.inputs:
        if 'v' not in _lines:                                 # lines, then the sprite tokens (solid things collide)
            import move_ref as mr
            ld = ct.line_data(mp, ml, Wad(wad), MAP); spr = tex_data()[3] if tex else []
            sol = [(o['x'], o['y'], mr.SOLID.get(o['t'], 0)) for o in spr]
            td = ct.thing_data(sol); td['lthing'] = np.array([float(r > 0) for _, _, r in sol])
            _lines['v'] = {k: np.concatenate([ld.get(k, np.zeros(NL)), td.get(k, np.zeros(len(sol)))]) for k in set(ld) | set(td)}
        st = st or dict(mvx=0.0, mvy=0.0, pz=eye - ct.VIEW, pvz=0.0, pfz=eye - ct.VIEW,
                        psf=float(lv.sector_at(*P)['f']), psc=float(lv.sector_at(*P)['c']), pth=0)
        for k, val in list(st.items()) + list(ct.button_inputs(*btn).items()): vals[k][pl] = val
        cp = slice(lay['copies'], lay['copies'] + NW)
        for k, val in _lines["v"].items():
            if k in vals: vals[k][w0:w0 + NW] = val; vals[k][cp] = val            # (heights come from the sectors)
        vals['lcopy'][cp] = 1.0; vals['rdhit'][cp] = 1.0
        if tex: put_sec(cp, secs, secs2)
        if 'mcp' in vals:                                     # the monsters' copies of the lines (monster_stage)
            SL_ = sight_lines(); NSL = len(SL_)                 # (only the lines that can ever block sight)
            for g in range((lay['mpair'] - lay['mcop']) // NSL):
                mc = slice(lay['mcop'] + g * NSL, lay['mcop'] + (g + 1) * NSL)
                for k, val in _lines["v"].items():
                    if k in vals: vals[k][mc] = val[SL_]
                vals['mcp'][mc] = 1.0; vals['mcg%d' % g][mc] = 1.0; put_sec(mc, secs[SL_], secs2[SL_])
        if 'ispair' in vals:                                  # the monsters' blockmap pairs: (monster, slot) (monster_stage)
            C_ = bmap()['C']; NI_ = (lay['qb'] - lay['mpair']) // C_
            for m_ in range(NI_):
                r0 = lay['mpair'] + m_ * C_
                vals['ispair'][r0:r0 + C_] = 1.0; vals['pm%d' % m_][r0:r0 + C_] = 1.0
                for s_ in range(C_): vals['pslot%d' % s_][r0 + s_] = 1.0
            kw = np.arange(NW, dtype=float); k1, k2 = 2.0 * kw, 0.5 - kw ** 2; n2 = k1 ** 2 + k2 ** 2
            vals['wk1'][w0:w0 + NW], vals['wk2'][w0:w0 + NW] = k1, k2      # walls by index (the pairs' fetch)
            vals['wkpad'][w0:w0 + NW] = np.sqrt(n2.max() * 1.0001 - n2)
        if 'issd' in vals:                                    # world state: doors and lifts (world_stage)
            W_ = world_data(); cpl = slice(lay['copies'], lay['copies'] + NL)
            for k, a_ in W_['line'].items(): vals[k][cpl] = a_
            vals['issec'][ss] = 1.0
            sd_ = slice(lay['sdec'], lay['sdec'] + len(S_)); sid_ = np.arange(len(S_))
            vals['issd'][sd_] = 1.0; vals['sdid'][sd_] = sid_
            for i in range(SH): vals['dzh%d' % i][sd_] = sid_ // 16 == i
            for i in range(16): vals['dzl%d' % i][sd_] = sid_ % 16 == i
            for k, a_ in W_['sec'].items():
                if k != 'slc0' and k in vals: vals[k][sd_] = a_      # (a level without e.g. damaging floors: no such input)
            if 'slc' in vals: vals['slc'][ss] = W_['sec']['slc0']             # (the lights' counts: on the sector tokens)
            for k in ('ssec', 'sdmg'):                         # (also on the sector tokens: read by id)
                if k in vals: vals[k][ss] = W_['sec'][k]
            import texdata as td
            for j, (flds, dlt) in tex_data()[7]['switch'].items():   # switches: the wall token and the line's copy
                vals['isswitch'][w0 + j] = 1.0; vals['isswc'][lay['copies'] + j] = 1.0
                vals['lsrep'][lay['copies'] + j] = float(af_special(j) in td.SWITCH_REPEAT)
                for f_ in flds: vals['swd%d' % f_][w0 + j] = dlt
            vals['psid'][pl] = next(i for i, s_ in enumerate(lv.m['S']) if s_ is lv.sector_at(*P))
            vals['opx'][pl], vals['opy'][pl] = P[0] / SC, P[1] / SC
        for i in range(ct.NA): vals['qa%d' % i][lay['qa'] + i] = 1.0
        for i in range(ct.NB): vals['qb%d' % i][lay['qb'] + i] = 1.0
        vals['qcs'][lay['final']] = 1.0; vals['rdhit'][lay['final']] = 1.0
    return c.embed(**vals), u, v


if __name__ == '__main__':
    t0 = time.time(); c = compile_vis(); print('compiled', round(time.time() - t0, 1), 's', c.stats(), 'attention layers', [a['layer'] for a in c.attns], flush=True)
    t0 = time.time(); model = build_attn(c).cuda(); print('built', round(time.time() - t0, 1), 's, params', sum(p.numel() for p in model.parameters()) // 10 ** 6, 'M', flush=True)
    views = [((-416, 256), 0.0)]
    pts = [(x, y) for (x, y, a, t, f) in mp['T'] if lv.leaf_at(x, y) is not None]
    rng = np.random.default_rng(0)
    views += [(pts[i], rng.uniform(0, 2 * np.pi)) for i in rng.choice(len(pts), int(sys.argv[4]) if len(sys.argv) > 4 else 3, replace=False)]
    oc = {k: next(iter(c.outputs[k])) for k in c.outputs}
    for vi, (P, ang) in enumerate(views):
        P = np.array(P, float); eye = lv.floor_under(*P) + 41
        x, u, v = embed(c, P, eye, ang)
        torch.cuda.synchronize(); t1 = time.time()
        with torch.no_grad():
            o = model(inputs_embeds=x.cuda()[None], position_ids=torch.arange(len(x), device='cuda')[None],
                      use_cache=False).last_hidden_state[0][layout(c)['pix']:].cpu().numpy()
        torch.cuda.synchronize(); dt = time.time() - t1
        sc = BALL / o[:, 0]
        dg = np.stack([o[:, oc['d%d' % i]] * sc for i in range(3)], 1)
        pid = (np.rint(dg) @ np.array([256, 16, 1])).astype(int) - 1
        ppart = np.where(o[:, oc['floor']] * sc > 0.5, 1, np.where(o[:, oc['ceil']] * sc > 0.5, 2, 0))
        tid, tpart, _ = ml.truth(P, eye, ang, u, v)
        from PIL import Image
        img = np.stack([o[:, oc[k]] * sc for k in 'rgb'], 1).reshape(HT, W, 3)
        Image.fromarray((img.clip(0, 1) * 255).astype('uint8')).resize((W * 6, int(HT * 6 * 1.2)), 0).save('exp/rgb%d.png' % vi)
        np.savez('exp/full%d.npz' % vi, pid=pid.reshape(HT, W), ppart=ppart.reshape(HT, W), tid=tid, tpart=tpart)
        print(f'view {vi}: wall differs {100 * (pid != tid.ravel()).mean():.2f}%, part differs '
              f'{100 * (ppart != tpart.ravel()).mean():.2f}%, forward {dt:.2f}s', flush=True)
