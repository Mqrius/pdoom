"""Texture data for the map-as-tokens renderer: every wall texture, flat and sprite at its native size (with an alpha
channel; walls and flats tiled to TS rows, Doom's vertical wrap; the status bar, gun and face pictures resampled to
TSxTS, their screen coordinates are built for that), per wall and side the Doom alignment of its lower (or middle), upper and see-through middle texture, and the
map's things as sprite tokens. All of it is static map data, fed in as tokens."""
import numpy as np

TS = int(__import__('os').environ.get('TS', 128))   # stored texture size: 128 keeps E1M1's walls (mostly 64x128 and
                                                    # 128x128) whole; 64 halved them (TS=64 to compare)
MAXP = 10          # most opaque runs in one see-through texture column (grates); more: the smallest gaps are closed
HALF = 1e-3        # texture coordinates are sampled this far on, so an exact whole number takes the upper texel (Doom's
                   # floor); posts must agree. It was 0.5 (round) while seams and blocks were soft decisions; with hard
                   # picks and decide-once-derive, only the row step inside a block needs a tie rule, and this is it
NF = 23            # fields per wall side (see the end of build)

# Doom thing type -> (sprite lump, hangs from the ceiling with this height, fullbright). Monsters stand still, frame A
# seen from the front, until gameplay moves them.
SPRITES = {
    5: ('BKEYA0',), 6: ('YKEYA0',), 13: ('RKEYA0',), 38: ('RSKUA0',), 39: ('YSKUA0',), 40: ('BSKUA0',),
    8: ('BPAKA0',), 17: ('CELPA0',), 2001: ('SHOTA0',), 2002: ('MGUNA0',), 2003: ('LAUNA0',), 2004: ('PLASA0',),
    2005: ('CSAWA0',), 2006: ('BFUGA0',), 2007: ('CLIPA0',), 2008: ('SHELA0',), 2010: ('ROCKA0',),
    2011: ('STIMA0',), 2012: ('MEDIA0',), 2013: ('SOULA0', 0, True), 2014: ('BON1A0',), 2015: ('BON2A0',),
    2018: ('ARM1A0',), 2019: ('ARM2A0',), 2022: ('PINVA0', 0, True), 2023: ('PSTRA0', 0, True),
    2024: ('PINSA0', 0, True), 2025: ('SUITA0', 0, True), 2026: ('PMAPA0', 0, True), 2045: ('PVISA0', 0, True),
    2046: ('BROKA0',), 2047: ('CELLA0',), 2048: ('AMMOA0',), 2049: ('SBOXA0',),
    2028: ('COLUA0', 0, True), 2035: ('BAR1A0',), 48: ('ELECA0',), 43: ('TRE1A0',), 47: ('SMITA0',),
    54: ('TRE2A0',), 34: ('CANDA0', 0, True), 35: ('CBRAA0', 0, True), 44: ('TBLUA0', 0, True),
    45: ('TGRNA0', 0, True), 46: ('TREDA0', 0, True), 85: ('TLMPA0', 0, True), 86: ('TLP2A0', 0, True),
    10: ('PLAYW0',), 12: ('PLAYW0',), 15: ('PLAYN0',), 18: ('POSSL0',), 19: ('SPOSL0',), 20: ('TROOM0',),
    21: ('SARGN0',), 22: ('HEADL0',), 24: ('POL5A0',), 25: ('POL1A0',), 26: ('POL6A0',), 27: ('POL4A0',),
    28: ('POL2A0',), 29: ('POL3A0', 0, True), 49: ('GOR1A0', 68), 50: ('GOR2A0', 84), 51: ('GOR3A0', 84),
    52: ('GOR4A0', 68), 53: ('GOR5A0', 52), 59: ('GOR2A0', 84), 60: ('GOR4A0', 68), 61: ('GOR3A0', 52),
    62: ('GOR5A0', 52), 63: ('GOR1A0', 68),
}
# Pickups (Doom's P_TouchSpecialThing, skill 3, no backpack): type -> (the player state it checks or None: always
# taken, the cap it must be below, {gain bucket: amount}). The buckets are summed on the player's last token
# (attn_full.player_stage): h100 / a100 raise health / armour to at most 100 (and never lower it), h200 / a200 add up to
# 200; am sh rk ce: bullets, shells, rockets, cells; kb ky kr: keys (cards and skulls alike); wcs: the chainsaw (no
# chainsaw yet: picked up, not wielded); at: the armour type a suit sets; abon: armour bonuses (type 1 if none).
# Berserk heals to 100 (no berserk fist yet). Not here (stay scenery): backpack, weapons other than the chainsaw,
# powerups other than berserk and soulsphere.
AMAX = dict(am=200.0, sh=50.0, rk=50.0, ce=300.0)
PICKUPS = {2026: (None, 0, dict(cnt=1)),                             # the computer map: taken and counted (no automap to fill in)
           2014: (None, 0, dict(h200=1, cnt=1)), 2015: (None, 0, dict(a200=1, abon=1, cnt=1)), 2013: (None, 0, dict(h200=100, cnt=1)),
           2011: ('hp', 100, dict(h100=10)), 2012: ('hp', 100, dict(h100=25)), 2023: (None, 0, dict(h100=100, pstr=1, cnt=1)),
           2018: ('ap', 100, dict(a100=100, at=1)), 2019: ('ap', 200, dict(a200=200, at=2)),
           2007: ('am', 200, dict(am=10)), 2048: ('am', 200, dict(am=50)), 2008: ('sh', 50, dict(sh=4)),
           2049: ('sh', 50, dict(sh=20)), 2010: ('rk', 50, dict(rk=1)), 2046: ('rk', 50, dict(rk=5)),
           2047: ('ce', 300, dict(ce=20)), 17: ('ce', 300, dict(ce=100)),
           5: (None, 0, dict(kb=1)), 40: (None, 0, dict(kb=1)), 6: (None, 0, dict(ky=1)), 39: (None, 0, dict(ky=1)),
           13: (None, 0, dict(kr=1)), 38: (None, 0, dict(kr=1)), 2005: ('wcs', 1, dict(wcs=1)),
           2001: ('wsg', 1, dict(wsg=1, sh=8), ('sh', 50))}       # the shotgun: new, or shells below the maximum
PNEED = ['hp', 'ap', 'am', 'sh', 'rk', 'ce', 'wcs', 'wsg']                  # the states a pickup may check (one-hot inputs)
PGAIN = ['h100', 'h200', 'a100', 'a200', 'am', 'sh', 'rk', 'ce', 'kb', 'ky', 'kr', 'wcs', 'wsg', 'pstr', 'at', 'abon', 'cnt']   # cnt: MF_COUNTITEM
PAR = 30                                                             # E1M1's par time (seconds)
# the status bar's numbers: (player state, right edge x, top y in the bar, glyph prefix): ammo, health, armour (big),
# then Doom's small ammo table (bullets, shells, rockets, cells: ST_AMMO0..3; the maxima beside them are static)
UI_NUMS = [('wam', 44, 3, 'STTNUM'), ('hp', 90, 3, 'STTNUM'), ('ap', 221, 3, 'STTNUM'),
           ('am', 288, 5, 'STYSNUM'), ('sh', 288, 11, 'STYSNUM'), ('rk', 288, 17, 'STYSNUM'), ('ce', 288, 23, 'STYSNUM')]
UI_KEYS = [('kb', 'STKEYS0', 239, 3), ('ky', 'STKEYS1', 239, 13), ('kr', 'STKEYS2', 239, 23),   # (Doom's ST_KEY0X/Y..)
           ('wsg', 'STYSNUM3', 123, 4)]                    # (the arms panel's 3: yellow when the shotgun is owned)
WPN_ROWS = [['PUNCH', 'PUNCH1', 'PUNCH2', 'PUNCH3'], ['PISTOL', 'PISTOL2', 'PISTOL3'], ['SGUN', 'SGUN3', 'SGUN4', 'SGUN5'],
            ['SAW', 'SAWB', 'SAW1', 'SAW2']]               # (rows showing each frame of each weapon)
FLASH_ROWS = [[], ['PISTOLFLASH'], ['SGUNFLASH1', 'SGUNFLASH2'], []]
DROPS = {3004: 2007, 9: 2001}                     # what a monster leaves (P_KillMobj): a clip, a shotgun
# dropped pickups give half (MF_DROPPED): a clip 5 bullets, a shotgun 4 shells
PICKUPS_DROP = {2007: ('am', 200, dict(am=5)), 2001: ('wsg', 1, dict(wsg=1, sh=4), ('sh', 50))}
SWITCH_SPECIALS = {11, 51, 23, 62, 102, 71, 103, 61, 63, 114, 123, 133}   # switch lines (attn_full.LINE_KINDS)
SWITCH_REPEAT = {62, 61, 63, 114, 123}             # SR: the switch goes back after 35 tics
MONSTERS = {3004: 'POSSA1', 9: 'SPOSA1', 3001: 'TROOA1', 3002: 'SARGA1', 58: 'SARGA1', 3006: 'SKULA1',
            3005: 'HEADA1', 3003: 'BOSSA1'}
# Monsters as state tokens (exp/attn_full.py picks the rotation image and walk frame in the network). Imps only for
# now: every frame and rotation of one type is ~45 textures.
BALL = -1                                       # the imp's fireball: a pseudo type (one slot per imp), as thinker.BALL
MONTYPES = {3001: ('TROO', 'ABCDEFGHIJKLM'),    # frames with images (the imp's gib frames N-U: later)
            3004: ('POSS', 'ABCDEFGHIJKL'), 9: ('SPOS', 'ABCDEFGHIJKL'), 3002: ('SARG', 'ABCDEFGHIJKLMN'),   # (no gibs yet)
            BALL: ('BAL1', 'ABCDE'), -2: ('PUFF', 'ABCD'), -3: ('BLUD', 'ABC')}   # (-2, -3: the shot's puffs, blood)
PUFF, BLOOD, FXT, NFX = -2, -3, -4, 14          # effects: 14 sprites (two sets of the 7 pellets), drawn from the network
GUN = ('PISG', 'ABC', 'PISFA0')                   # the weapon: sprite, its frames, the muzzle flash
SKILL = 2          # thing flag bit for "hurt me plenty"; ViZDoom's default skill 3
UI_NUM, UI_NUMY, UI_DW, UI_DH = (44, 90, 221), 3, 13, 16   # ammo, health, armour: right edges; top row in the bar; digit size


def things(mp, monsters=False):
    out = []
    for (x, y, a, t, f) in mp['T']:
        if not f & SKILL or f & 16: continue                 # other skills, multiplayer only
        if t in SPRITES: out.append((x, y, t) + tuple(SPRITES[t]))
        elif monsters and t in MONSTERS: out.append((x, y, t, MONSTERS[t]))
    return out


def ui_k(stored_per_px, f):
    """The status bar's pictures are drawn at a fixed place on the screen: one screen pixel covers f bar pixels a side
    (f = 320 / W across, 200 / H down), stored_per_px stored texels each. Returns the box (in stored texels) one screen
    pixel covers: the pictures are pre-filtered over it, and each screen pixel samples one texel (a clean half-size
    status bar at 160x100, unchanged at 320x200)."""
    return max(1, int(round(stored_per_px * f)))


def box(im, kx, ky):
    """Forward box filter: texel (v, u) becomes the mean of [v, v + ky) x [u, u + kx) (edges clamped); colours
    weighted by alpha (see-through texels do not darken the edges), alpha the plain mean."""
    if kx == ky == 1: return im
    P_ = np.pad(im, ((0, ky - 1), (0, kx - 1), (0, 0)), mode='edge')
    acc = np.zeros_like(im)
    for dy in range(ky):
        for dx in range(kx):
            t = P_[dy:dy + im.shape[0], dx:dx + im.shape[1]]
            acc[..., :3] += t[..., :3] * t[..., 3:]; acc[..., 3] += t[..., 3]
    a = acc[..., 3:]; out = np.concatenate([np.where(a > 0, acc[..., :3] / np.maximum(a, 1e-9), im[..., :3]), a / (kx * ky)], 2)
    return out


def build(lv, mp, ml, monsters=False, ui_px=(1.0, 1.0)):
    w = lv.w; pal = w.palette() / 255.0; tx = w.textures()
    names, imgs, sizes, vsc = [], [], [], []                # vsc: stored rows per map unit (1: native rows)
    index = {}
    rgba = lambda r: np.concatenate([pal[np.clip(r, 0, 255)], (r >= 0)[..., None] * 1.0], 2)

    def resample(raw):
        hh, ww = raw.shape
        yy = np.arange(TS) * hh // TS; xx = np.arange(TS) * ww // TS
        return rgba(raw[yy][:, xx]), ww, hh

    def native(raw, kind):
        """Native columns (the renderer spaces them TS / width apart in its stored u). Rows: walls and flats tiled to TS
        rows (Doom wraps a wall column at 128: a taller texture is cut, a shorter one repeats); a sprite keeps its own
        rows (resampled only if taller than TS). Returns (image, width, height, stored rows per map unit)."""
        hh, ww = raw.shape
        if kind == 'sprite' and hh > TS: return rgba(raw[np.arange(TS) * hh // TS]), ww, hh, TS / hh
        rows = np.arange(TS) % hh if kind != 'sprite' else np.arange(hh)
        return rgba(raw[rows]), ww, hh, 1.0

    def tid(name, kind):                                    # kind: 'wall', 'flat' or 'sprite'
        key = (name, kind)
        if key in index: return index[key]
        if name == 'F_SKY1':                                 # (a flat: 64 map units a tile, as the texture it was)
            yy = (np.arange(TS) % 64 / 63.0)[:, None, None]
            rgb = np.broadcast_to(np.array([0.30, 0.42, 0.75]) * (0.75 + 0.25 * yy), (TS, 64, 3))
            im = np.concatenate([rgb, np.ones((TS, 64, 1))], 2); ww, hh, vs = 64, 64, 1.0
        else:
            try:
                raw = w.flat(name).astype(int) if kind == 'flat' else w.patch(name) if kind == 'sprite' else w.texture(tx, name)
                im, ww, hh, vs = native(raw, kind)
            except Exception:
                im = np.concatenate([np.full((TS, 64, 3), 0.45), np.ones((TS, 64, 1))], 2); ww, hh, vs = 64, TS, 1.0
        index[key] = len(names); names.append(name); imgs.append(np.asarray(im, float)); sizes.append((ww, hh)); vsc.append(vs)
        return index[key]

    # Doom's light: colormap level = startmap - 1280 / distance (clamped to 0..31), startmap = (15 - light/16) * 4.
    sm = lambda n: (15 - min(15, max(0, n))) * 4.0
    S, D = mp['S'], mp['D']
    NL = ml.NL
    side = {}; seen = set()                                 # seen: textures drawn see-through (get their own tokens)
    # The fields that depend on the sectors (heights, light, flats) are computed in the network from the sector tokens;
    # dep holds, per side, how: constants and 0/1 coefficients on own floor / ceiling (f, c), the other side's (bf, bc),
    # max of the floors (mf) and min of the ceilings (mc). See attn_full's wall program.
    DEP = ['k1', 'a1', 'b1', 'd1', 'k5', 'a5', 'b5', 'e5', 'm15', 'm16', 'k18', 'af18', 'ac18', 'amf18', 'amc18', 'k19',
           'fake', 'g12', 'g13']
    side['dep'] = {}
    for s_i, col in ((0, 5), (1, 6)):                       # 0: right (front sidedef), 1: left
        a = np.zeros((NL, NF)); dep = {k: np.zeros(NL) for k in DEP}
        for j, L in enumerate(ml.LD):
            sd_i = L[col] if L[col] != -1 else L[5 if col == 6 else 6]
            other = L[11 - col] if L[11 - col] != -1 else sd_i
            sd = D[sd_i]; fr = S[sd['sec']]; bk = S[D[other]['sec']]
            flags = L[2]; upper_unpeg, lower_unpeg = bool(flags & 8), bool(flags & 16)
            ffe, fce = fr['f'], fr['c']                    # heights where this side's floor / ceiling stop
            see = [0.0] * 6                                 # see-through middle: tid, top, bottom, sx, sy, present
            d = {k: 0.0 for k in DEP}; d['g12'] = d['g13'] = 1.0
            if ml.os[j]:
                lt = tid(sd['mid'], 'wall'); hgt = sizes[lt][1]
                lv_ = fr['f'] + hgt if lower_unpeg else fr['c']
                ut, uv_ = lt, lv_
                for n in '15': d['k' + n] = sd['y'] + (hgt if lower_unpeg else 0.0); d['a' + n] = float(lower_unpeg); d['b' + n] = float(not lower_unpeg)
            else:
                lt = tid(sd['lo'], 'wall'); lv_ = fr['c'] if lower_unpeg else bk['f']
                ut = tid(sd['up'], 'wall'); uv_ = fr['c'] if upper_unpeg else bk['c'] + sizes[ut][1]
                d['k1'] = sd['y']; d['b1'] = float(lower_unpeg); d['d1'] = float(not lower_unpeg)
                d['k5'] = sd['y'] + (0.0 if upper_unpeg else sizes[ut][1]); d['b5'] = float(upper_unpeg); d['e5'] = float(not upper_unpeg)
                # Doom draws nothing for a missing lower/upper texture (or an upper wall between two skies); the
                # front sector's floor / ceiling simply carries on over it, up to the edge of the opening.
                if sd['lo'] == '-': ffe = max(fr['f'], bk['f']); d['m15'] = 1.0
                # (two skies: decided here from the flats; a flat changed at run time keeps this choice)
                if sd['up'] == '-' or (fr['ct'] == 'F_SKY1' and bk['ct'] == 'F_SKY1'): fce = min(fr['c'], bk['c']); d['m16'] = 1.0
                if sd['mid'] != '-':
                    # a masked middle texture is drawn once, not tiled vertically: hung from the lower ceiling, or
                    # standing on the higher floor when lower-unpegged; the opening clips it
                    mt = tid(sd['mid'], 'wall'); mw, mh = sizes[mt]
                    top = (max(fr['f'], bk['f']) + mh if lower_unpeg else min(fr['c'], bk['c'])) + sd['y']
                    seen.add(mt); see = [mt, top / 4096.0, (top - mh) / 4096.0, TS / mw, vsc[mt], 1.0]
                    d['k18'] = sd['y'] + (mh if lower_unpeg else 0.0); d['amf18'] = float(lower_unpeg)
                    d['amc18'] = float(not lower_unpeg); d['k19'] = -mh
            E_ = ml.B[j] - ml.A[j]; ln = np.hypot(*E_)
            # Walls get the fake contrast: one level darker running east-west, one brighter running north-south.
            ln_ = fr['light'] >> 4
            fake = -1 if E_[1] == 0 else (1 if E_[0] == 0 else 0); d['fake'] = fake
            sky = fr['ct'] == 'F_SKY1'
            a[j] = [lt, lv_ + sd['y'], TS / sizes[lt][0], vsc[lt],
                    ut, uv_ + sd['y'], TS / sizes[ut][0], vsc[ut],
                    sd['x'] + (ln if s_i == 1 else 0.0), -1.0 if s_i == 1 else 1.0,   # u = base + sign * along
                    tid(fr['ft'], 'flat'), tid(fr['ct'], 'flat'),
                    sm(ln_ + fake), sm(ln_), 0.0 if sky else sm(ln_), ffe / 4096.0, fce / 4096.0] + see   # sky: fullbright
            for k in DEP: dep[k][j] = d[k]
        side[s_i] = a; side['dep'][s_i] = dep

    # things: a sprite is a wall that always faces the camera, from its left edge A to its right edge B
    spr = []
    for th in things(mp, monsters):
        x, y, t, lump = th[:4]; hang = th[4] if len(th) > 4 else 0; bright = len(th) > 5 and th[5]
        sec = lv.sector_at(x, y)
        try: sw, sh, lo, to = w.patch_offsets(lump)
        except KeyError: continue
        st = tid(lump, 'sprite'); seen.add(st)
        z = sec['c'] - hang if hang else sec['f']
        dep = {k: 0.0 for k in DEP}; dep['g12'] = 0.0 if bright else 1.0
        dep['k18'] = to - hang if hang else to; dep['ac18' if hang else 'af18'] = 1.0; dep['k19'] = -sh
        top = z + to
        f_ = [st, 0.0, 1.0, 1.0, st, 0.0, 1.0, 1.0, 0.0, 1.0, tid(sec['ft'], 'flat'), tid(sec['ct'], 'flat'),
              0.0 if bright else sm(sec['light'] >> 4), 0.0, 0.0, sec['f'] / 4096.0, sec['c'] / 4096.0,
              st, top / 4096.0, (top - sh) / 4096.0, TS / sw, vsc[st], 1.0]
        sid = next(i for i, S_ in enumerate(lv.m['S']) if S_ is sec)
        spr.append(dict(x=x, y=y, t=t, aoff=-lo, boff=sw - lo, f=sec['f'], c=sec['c'], fields=f_, dep=dep, sec=sid))
        if t in PICKUPS: spr[-1]['pick'] = t
    # ---- status bar and weapon (Doom's 320x200 screen). The bar background is STBAR with the arms panel, the face and
    # the percent signs pasted on (static), cut into five 64-wide textures; the big digits are textures of their own
    # (consecutive ids), their transparent texels filled with the colour under the number boxes.
    def paste(dst, nm, x, y):
        im = w.patch(nm); _, _, lo_, to_ = w.patch_offsets(nm); x, y = x - lo_, y - to_
        h_, w_ = im.shape; reg = dst[y:y + h_, x:x + w_]; m_ = im[:reg.shape[0], :reg.shape[1]] >= 0
        reg[m_] = im[:reg.shape[0], :reg.shape[1]][m_]
    bar = -np.ones((32, 320), int); paste(bar, 'STBAR', 0, 0); paste(bar, 'STARMS', 104, 0); paste(bar, 'STFST00', 143, 0)
    for x_ in UI_NUM[1:]: paste(bar, 'STTPRCNT', x_, UI_NUMY)
    def num_at(n, right, y, pf):                             # a number drawn into the bar (Doom's STlib_drawNum)
        gw = w.patch_offsets(pf + '0')[0]
        for p_, ch in enumerate(reversed(str(int(n)))): paste(bar, pf + ch, right - (p_ + 1) * gw, y)
    for (_, _, y_, _), mx in zip(UI_NUMS[3:], (200, 50, 50, 300)): num_at(mx, 314, y_, 'STYSNUM')   # the maxima (static)
    for i_, n_ in enumerate(range(2, 8)):                   # the arms panel (ST_WEAPON0X..): yellow owned (the pistol), grey
        paste(bar, ('STYSNUM%d' if n_ == 2 else 'STGNUM%d') % n_, 111 + 12 * (i_ % 3), 4 + 10 * (i_ // 3))   # (static for now)
    under = np.concatenate([bar[UI_NUMY:UI_NUMY + 16, x_ - 3 * UI_DW:x_].ravel() for x_ in UI_NUM])
    fillc = np.bincount(under[under >= 0]).argmax()

    def add(name, raw, k=(1, 1)):
        im, ww, hh = resample(raw); im = box(im, *k)
        index[(name, 'ui')] = len(names); names.append(name); imgs.append(np.asarray(im, float)); sizes.append((ww, hh)); vsc.append(TS / hh)
        return index[(name, 'ui')]
    fx_, fy_ = ui_px
    ui = dict(k=dict(bar=(ui_k(TS / 64, fx_), ui_k(TS / 32, fy_)), dig=(ui_k(TS / UI_DW, fx_), ui_k(TS / UI_DH, fy_))))
    ui['bar'] = [add('BAR%d' % i, bar[:, 64 * i:64 * i + 64], ui['k']['bar']) for i in range(5)]
    # the glyph sets: their transparent texels filled with the commonest colour under their numbers; per number of
    # UI_NUMS (state, right edge, top, glyph width, height, first glyph's texture id); the box filter per glyph set
    ui['nums'], gbase = [], {}
    for pf in dict.fromkeys(n_[3] for n_ in UI_NUMS):
        gw, gh = w.patch_offsets(pf + '0')[:2]
        und = np.concatenate([bar[y_:y_ + gh, r_ - 3 * gw:r_].ravel() for _, r_, y_, p2 in UI_NUMS if p2 == pf])
        fc = np.bincount(und[und >= 0]).argmax(); ui['k'][pf] = (ui_k(TS / gw, fx_), ui_k(TS / gh, fy_))
        for d_ in range(10):
            g = w.patch(pf + str(d_)); g = np.where(g >= 0, g, fc); i_ = add(pf + str(d_), g, ui['k'][pf])
            if d_ == 0: gbase[pf] = i_
    ui['dig0'] = gbase['STTNUM']
    for st_, r_, y_, pf in UI_NUMS:
        gw, gh = w.patch_offsets(pf + '0')[:2]; ui['nums'].append((st_, r_, y_, gw, gh, gbase[pf], ui['k'][pf]))
    # the keys: each its own picture over the bar under it (opaque), at Doom's place; (state, tid, x0, y0, w, h, k)
    ui['keys'] = []
    for st_, nm, x_, y_ in UI_KEYS:
        kw, kh, lo_, to_ = w.patch_offsets(nm); x0_, y0_ = x_ - lo_, y_ - to_
        cv = bar[y0_:y0_ + kh, x0_:x0_ + kw].copy(); km = w.patch(nm); cv[km >= 0] = km[km >= 0]
        kk = (ui_k(TS / kw, fx_), ui_k(TS / kh, fy_)); ui['keys'].append((st_, add(nm, cv, kk), x0_, y0_, kw, kh, kk))
    # ---- the weapon (Doom's psprites): every frame of the gun, alone and with the muzzle flash on top, pasted on one
    # canvas in screen coordinates (the union of their rectangles; Doom's placement: x = 1 - left offset, top =
    # 84 - (100.5 - (32 - top offset))), so where a pixel is on the canvas is static and only the texture id changes
    # with the frame. ui['gun'][(frame letter, flash on)] = texture id; ui['gcanvas'] = (x0, y0, width, height).
    def prect(nm):
        sw_, sh_, lo_, to_ = w.patch_offsets(nm); return 1 - lo_, 84.0 - (100.5 - (32 - to_)), sw_, sh_
    # one canvas per weapon (thinker.WEAPONS): the union of its frames' and flashes' rectangles, cropped to the view,
    # at native size (one texel a screen pixel at 320x200; pre-filtered for smaller screens). ui['gun'][(weapon, frame
    # letter, flash frame: 0 none, 1 A, 2 B)] = texture id; ui['gcanvas'][weapon] = (x0, y0, width, height)
    import thinker as thk_
    ui['gun'], ui['gcanvas'] = {}, []
    for wi_, wp in enumerate(thk_.WEAPONS):
        sp_ = wp['sprite']; frames = sorted({chr(65 + s_[1]) for s_ in thk_.STATES if s_[0] in WPN_ROWS[wi_]})
        fls = [] if not wp['flash'] else sorted({chr(65 + s_[1]) for s_ in thk_.STATES if s_[0] in FLASH_ROWS[wi_]})
        fsp = {1: 'PISF', 2: 'SHTF'}.get(wi_)
        lumps = [sp_ + f + '0' for f in frames] + [fsp + f + '0' for f in fls]
        R_ = [prect(nm) for nm in lumps]
        x0, y0 = max(0, min(r[0] for r in R_)), min(r[1] for r in R_)
        cw, ch_ = int(min(320, max(r[0] + r[2] for r in R_)) - x0), int(round(min(168.0, max(r[1] + r[3] for r in R_)) - y0))
        def onto(cv, nm):
            im = w.patch(nm); x_, y_, _, _ = prect(nm); x_, y_ = int(x_ - x0), int(round(y_ - y0))
            full = -np.ones((ch_ + 400, cw + 400), int); sub = full[200 + y_:200 + y_ + im.shape[0], 200 + x_:200 + x_ + im.shape[1]]
            sub[im >= 0] = im[im >= 0]; m_ = full[200:200 + ch_, 200:200 + cw] >= 0; cv[m_] = full[200:200 + ch_, 200:200 + cw][m_]
        kk = (ui_k(1.0, fx_), ui_k(1.0, fy_)); ui['k']['gun%d' % wi_] = kk
        for f in frames:
            for fl in [0] + [k_ + 1 for k_ in range(len(fls))]:
                cv = -np.ones((ch_, cw), int); onto(cv, sp_ + f + '0')
                if fl: onto(cv, fsp + fls[fl - 1] + '0')
                im = box(rgba(cv), *kk); nm = sp_ + f + ('+' + fls[fl - 1] if fl else '')
                index[(nm, 'sprite')] = len(names); names.append(nm); imgs.append(np.asarray(im, float)); sizes.append((cw, ch_)); vsc.append(1.0)
                ui['gun'][(wi_, f, fl)] = index[(nm, 'sprite')]; seen.add(index[(nm, 'sprite')])
        ui['gcanvas'].append((x0, y0, cw, ch_))
    # ---- the face (Doom's status bar, ST_FACESX = 143): every face on one canvas size (the union of their
    # rectangles), backed by the bar under it, packed 16 to a texture at one texel a bar pixel (an atlas: 3 textures,
    # not 42). Doom's order, face i: per pain level p (0: healthy .. 4), 8 faces (straight x3, turn right, turn left,
    # ouch, evil grin, rampage), then god (40) and dead (41). ui['face'][i] = (texture id, u, v of its cell);
    # ui['fcanvas'] = (x0, y0 in the bar, width, height).
    fl = [n for p_ in range(5) for n in ['STFST%d0' % p_, 'STFST%d1' % p_, 'STFST%d2' % p_, 'STFTR%d0' % p_, 'STFTL%d0' % p_,
                                         'STFOUCH%d' % p_, 'STFEVL%d' % p_, 'STFKILL%d' % p_]] + ['STFGOD0', 'STFDEAD0']
    FR = [(143 - lo_, -to_, sw_, sh_) for sw_, sh_, lo_, to_ in (w.patch_offsets(n) for n in fl)]
    fx0, fy0 = min(r[0] for r in FR), max(0, min(r[1] for r in FR))
    fcw, fch = max(r[0] + r[2] for r in FR) - fx0, min(32, max(r[1] + r[3] for r in FR)) - fy0
    per = (128 // fcw) * (128 // fch); ncol = 128 // fcw
    ui['face'] = []
    for a_ in range(-(-len(fl) // per)):
        at = -np.ones((128, 128), int)
        for j, nm in enumerate(fl[a_ * per:(a_ + 1) * per]):
            cv = bar[fy0:fy0 + fch, fx0:fx0 + fcw].copy(); full = -np.ones((32, 320), int); paste(full, nm, 143, 0)
            m_ = full[fy0:fy0 + fch, fx0:fx0 + fcw] >= 0; cv[m_] = full[fy0:fy0 + fch, fx0:fx0 + fcw][m_]
            u_, v_ = (j % ncol) * fcw, (j // ncol) * fch; at[v_:v_ + fch, u_:u_ + fcw] = cv
            ui['face'].append((len(names), u_ * TS / 128.0, v_ * TS / 128.0))
        ui['k']['face'] = (ui_k(TS / 128, fx_), ui_k(TS / 128, fy_))
        add('FACES%d' % a_, at, ui['k']['face'])
    ui['fcanvas'] = (fx0, fy0, fcw, fch)
    # ---- the intermission (Doom's WI_drawStats, single player): the map picture with the static words pasted on
    # (the level's name, "finished", kills, items, secret, time, par), cut into 64x50 tiles; the numbers' glyphs
    # (WINUM0-9 on one 15-wide cell, %, :) are see-through textures drawn over it by the pixels (the gun's fetch:
    # there is no gun on that screen). ui['inter'] = dict(tiles, glyph ids, fields: per number (right edge, top,
    # digits, leading zeros, its sign glyph and where)).
    wi = -np.ones((200, 320), int); paste(wi, 'WIMAP0', 0, 0)
    lw_, lh_ = w.patch_offsets('WILV00')[:2]; paste(wi, 'WILV00', (320 - lw_) // 2, 2)
    paste(wi, 'WIF', (320 - w.patch_offsets('WIF')[0]) // 2, 2 + (5 * lh_) // 4)
    nh_ = w.patch_offsets('WINUM0')[1]; LH = (3 * nh_) // 2
    for i_, nm in enumerate(('WIOSTK', 'WIOSTI', 'WISCRT2')): paste(wi, nm, 50, 50 + i_ * LH)
    paste(wi, 'WITIME', 16, 168); paste(wi, 'WIPAR', 176, 168)
    TW, TH = 64, 50
    ui['k']['inter'] = (ui_k(TS / TW, fx_), ui_k(TS / TH, fy_))
    tiles = [[add('WI%d_%d' % (r_, q_), wi[r_ * TH:(r_ + 1) * TH, q_ * TW:(q_ + 1) * TW], ui['k']['inter']) for q_ in range(5)] for r_ in range(4)]
    def addsee(name, raw, k):                               # a see-through picture (its own texture tokens)
        im, ww, hh = resample(raw); im = box(im, *k)
        index[(name, 'sprite')] = len(names); names.append(name); imgs.append(np.asarray(im, float)); sizes.append((ww, hh))
        vsc.append(TS / hh); seen.add(index[(name, 'sprite')]); return index[(name, 'sprite')]
    fw_ = w.patch_offsets('WINUM0')[0]; ui['k']['wnum'] = (ui_k(TS / fw_, fx_), ui_k(TS / nh_, fy_))
    gl0 = None
    for d_ in range(10):
        cv = -np.ones((nh_, fw_), int); g = w.patch('WINUM%d' % d_); cv[:g.shape[0], :g.shape[1]] = np.where(g >= 0, g, -1)[:nh_, :fw_]
        i_ = addsee('WINUM%d' % d_, cv, ui['k']['wnum']); gl0 = i_ if d_ == 0 else gl0
    sym = {}
    for nm in ('WIPCNT', 'WICOLON'):
        sw_, sh_ = w.patch_offsets(nm)[:2]; kk = (ui_k(TS / sw_, fx_), ui_k(TS / sh_, fy_))
        sym[nm] = (addsee(nm, w.patch(nm), kk), sw_, sh_, kk)
    # the numbers: kills, items, secret (percent: digits as needed, % right of them); time and par: seconds (two
    # digits, : left of them) and minutes (two digits, only from 60 s): WI_drawPercent, WI_drawTime
    cw_ = sym['WICOLON'][1]
    F = [(270, 50 + i_ * LH, 3, False, 'WIPCNT', 270) for i_ in range(3)]
    for right in (144, 304):
        F += [(right, 168, 2, True, 'WICOLON', right - 2 * fw_ - cw_), (right - 2 * fw_ - cw_, 168, 2, True, None, None)]
    ui['inter'] = dict(tiles=tiles, tw=TW, th=TH, num0=gl0, fw=fw_, fh=nh_, sym=sym, fields=F)
    # ---- monsters: per type, a table [frame][rotation 1-8] = (texture id, width, height, left offset, top offset,
    # mirrored, present). Doom stores rotation pairs as one lump, e.g. TROOA2A8: rotation 2 as is, rotation 8
    # mirrored; rotation 0 (TROOI0: the death frames) is one image for every angle. Imp: A-D walk, E-G attack, H pain,
    # I-M death. A last frame per type has no picture (present 0: a fireball not in flight).
    mon = {}
    for mt, (pre, frames) in MONTYPES.items():
        tab = []
        for f in frames:
            row = []
            for r in range(1, 9):
                if pre + f + '0' in w.idx: lump, flip = pre + f + '0', False
                elif pre + f + str(r) in w.idx: lump, flip = pre + f + str(r), False
                else:
                    lump, flip = next((nm, nm[7] == str(r)) for nm in w.idx if len(nm) == 8 and nm[:5] == pre + f and
                                      (nm[5] == str(r) or (nm[6] == f and nm[7] == str(r))))
                sw, sh, lo, to = w.patch_offsets(lump); t_ = tid(lump, 'sprite'); seen.add(t_)
                row.append((t_, sw, sh, lo, to, flip, 1.0))
            tab.append(row)
        tab.append([tab[0][0][:6] + (0.0,)] * 8)
        mon[mt] = tab
    for (x, y, a_, t, fl) in mp['T']:
        if t not in MONTYPES or not fl & SKILL or fl & 16: continue
        sec = lv.sector_at(x, y); sid = next(i for i, S_ in enumerate(lv.m['S']) if S_ is sec)
        st = mon[t][0][0][0]
        dep = {k: 0.0 for k in DEP}; dep['g12'] = 1.0   # top and height come from the network (its floor: mz, Doom's floorz)
        f_ = [st, 0.0, 1.0, 1.0, st, 0.0, 1.0, 1.0, 0.0, 0.0, tid(sec['ft'], 'flat'), tid(sec['ct'], 'flat'),
              sm(sec['light'] >> 4), 0.0, 0.0, sec['f'] / 4096.0, sec['c'] / 4096.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        spr.append(dict(x=x, y=y, t=t, aoff=0.0, boff=0.0, f=sec['f'], c=sec['c'], fields=f_, dep=dep, sec=sid,
                        mon=t, ang=float(a_), deaf=float(bool(fl & 8))))   # (MTF_AMBUSH: wakes by sight only)
    # each imp's fireball slot, after all the monsters (in the same order): fullbright, its height its own (mz)
    for o in [o for o in spr if o.get('mon') == 3001]:
        dep = {k: 0.0 for k in DEP}
        spr.append(dict(o, t=BALL, mon=BALL, dep=dep, fields=list(o['fields'][:12]) + [0.0] + list(o['fields'][13:])))
    # drops (P_KillMobj): per zombieman a clip, per shotgun guy a shotgun; a pickup that follows its monster (the host
    # copies its position, floor and health) and is shown and takeable once the monster is dead. After everything
    # else (the movers keep their order)
    movers = [o for o in spr if 'mon' in o]
    for m_, o in enumerate(movers):
        if o['mon'] not in DROPS: continue
        t_ = DROPS[o['mon']]; lump = SPRITES[t_][0]; sw, sh, lo, to = w.patch_offsets(lump)
        st = tid(lump, 'sprite'); seen.add(st); sec = S[o['sec']]
        dep = {k: 0.0 for k in DEP}; dep['g12'] = 1.0; dep['k18'] = to; dep['k19'] = -sh   # (its bottom: its monster's mz)
        f_ = [st, 0.0, 1.0, 1.0, st, 0.0, 1.0, 1.0, 0.0, 1.0, tid(sec['ft'], 'flat'), tid(sec['ct'], 'flat'),
              sm(sec['light'] >> 4), 0.0, 0.0, sec['f'] / 4096.0, sec['c'] / 4096.0,
              st, (sec['f'] + to) / 4096.0, (sec['f'] + to - sh) / 4096.0, TS / sw, vsc[st], 1.0]
        spr.append(dict(x=o['x'], y=o['y'], t=t_, aoff=-lo, boff=sw - lo, f=sec['f'], c=sec['c'], fields=f_, dep=dep,
                        sec=o['sec'], pick=t_, dropper=m_))
    # the shot's effects (P_SpawnPuff, P_SpawnBlood): NFX sprites after everything, their picture, position and height
    # from the network (attn_full.fx_stage); lit as a mid-bright sector (Doom: the sector they are in; here the first
    # puff frame is full bright anyway)
    st = mon[PUFF][0][0][0]
    for k in range(NFX):
        dep = {k_: 0.0 for k_ in DEP}
        f_ = [st, 0.0, 1.0, 1.0, st, 0.0, 1.0, 1.0, 0.0, 0.0, tid(S[0]['ft'], 'flat'), tid(S[0]['ct'], 'flat'),
              sm(11), 0.0, 0.0, S[0]['f'] / 4096.0, S[0]['c'] / 4096.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        spr.append(dict(x=0.0, y=0.0, t=FXT, aoff=0.0, boff=0.0, f=S[0]['f'], c=S[0]['c'], fields=f_, dep=dep, sec=0, fx=k))
    secflat = np.array([(tid(S_['ft'], 'flat'), tid(S_['ct'], 'flat')) for S_ in S], float)   # every sector's flats
    sky = index.get(('F_SKY1', 'flat'), -1)
    tex = imgs                                              # per texture: (rows, cols, rgba), native sizes
    # posts (Doom's word): each see-through column's opaque runs, as map units below the texture's top, start and end.
    # The renderer's row lookup takes row floor(vt + HALF), so a run of rows [a, b) is vt in [a - HALF, b - HALF) (it
    # said + 0.01 after the old nudge: with the half-texel shift that left half a row under each run where the run said
    # opaque but the fetched texel was the transparent one below it: dark fringes under grate bars and sprite parts).
    # Unused posts are (0, 0): an empty run.
    posts = [None] * len(tex)                               # per see-through texture: (columns, MAXP, 2)
    for t in seen:
        op = tex[t][..., 3] > 0.5; hs = 1.0 / vsc[t]; posts[t] = np.zeros((op.shape[1], MAXP, 2))
        for col in range(op.shape[1]):
            d = np.diff(np.concatenate([[0], op[:, col].astype(int), [0]]))
            st, en = np.nonzero(d == 1)[0], np.nonzero(d == -1)[0]
            while len(st) > MAXP:                            # close the smallest gap (at TS 128 one lamp has 16 runs)
                g = int(np.argmin(st[1:] - en[:-1])); en = np.delete(en, g); st = np.delete(st, g + 1)
            posts[t][col, :len(st), 0] = (st - HALF) * hs; posts[t][col, :len(st), 1] = (en - HALF) * hs
    # ---- switches (P_ChangeSwitchTexture): a used switch line's front side shows its SW1 texture's SW2 partner (the
    # first of upper, middle, lower that has one); ui['switch'][line] = (the side fields it changes, texture id delta)
    # (the delta lands on tex, built above: the SW2 textures were added with tid(); posts are for see-through only)
    ui['switch'] = {}
    for j, L in enumerate(ml.LD):
        if L[3] not in SWITCH_SPECIALS: continue
        sd = D[L[5]]
        for part in ('up', 'mid', 'lo'):
            nm = sd[part]; other = {'SW1': 'SW2', 'SW2': 'SW1'}.get(nm[:3], '') + nm[3:]
            if nm[:3] in ('SW1', 'SW2') and other in tx and (ml.os[j] or part != 'mid'):
                flds = (0, 4) if ml.os[j] else ((4,) if part == 'up' else (0,))
                ui['switch'][j] = (flds, float(tid(other, 'wall') - tid(nm, 'wall'))); break
    tex = imgs; posts += [None] * (len(tex) - len(posts))   # (the SW2 textures: opaque, no posts)
    return tex, side, names, spr, sorted(seen), secflat, sky, ui, posts, mon, vsc
