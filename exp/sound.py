"""Doom's sound effects, played by the host from the game state the network hands back each tic (as the host shows its
pixels). Each tic the host compares a few state channels before and after the tic and starts Doom's sounds for what
changed: the gun's state entering a firing row (pistol, shotgun, fist on a hit, chainsaw), a monster's state (waking:
its sight sound; pain; death and gibbing; its attack: zombie pistol, sergeant shotgun, imp claw or fireball launch,
demon bite), a fireball bursting, a door opening or closing (blazing ones their own), a lift starting and stopping, a
floor moving, a switch, an item taken (weapon, power-up, other), the player hurt or killed, and now and then a chasing
monster's active sound (Doom: P_Random() < 3 a tic). Volume and stereo follow Doom's S_AdjustSoundParams: full within
160 units, silent past 1200, panned by the angle to the source (S_STEREO_SWING 96). The WAD's DMX lumps (8-bit, 11 or
22 kHz) are resampled for the mixer.
Usage (play_live): snd = Sound(c, lay, x); per tic b = snd.snap(x) before the network, then after the copy-back
snd.tic(b, snd.snap(x))."""
import struct, numpy as np, torch, pygame
import attn_full as af, thinker as th
from wad import Wad

RATE = 44100
NAMES = {i: n for n, i in th.SID.items()}
ROWS = th._state_rows()
ACT = lambda st: th.ACTIONS[int(ROWS['act'][st])]
TYPE = {3004: 'POSS', 9: 'SPOS', 3001: 'TROO', 3002: 'SARG'}
SEE = dict(POSS=['posit1', 'posit2', 'posit3'], SPOS=['posit1', 'posit2', 'posit3'], TROO=['bgsit1', 'bgsit2'], SARG=['sgtsit'])
PAIN = dict(POSS='popain', SPOS='popain', TROO='popain', SARG='dmpain')
DEATH = dict(POSS=['podth1', 'podth2', 'podth3'], SPOS=['podth1', 'podth2', 'podth3'], TROO=['bgdth1', 'bgdth2'], SARG=['sgtdth'])
ACTIVE = dict(POSS='posact', SPOS='posact', TROO='bgact', SARG='dmact')
WEAPONS = {2001, 2002, 2003, 2004, 2005, 2006}; POWERS = {2013, 2022, 2023, 2024, 2025, 2026, 2045}


class Sound:
    def __init__(s, c, lay, x, volume=0.6):
        s.ok = True
        try:
            if not pygame.mixer.get_init(): pygame.mixer.init(RATE, -16, 2, 512)
            pygame.mixer.set_num_channels(16)
        except pygame.error as e:
            print('sound: no mixer', e); s.ok = False; return
        s.w = Wad(af.wad); s.cache = {}; s.vol = volume; s.rng = np.random.default_rng(); s.log = []   # (tic, name)
        s.t = 0
        ch = lambda k: c.inputs.get(k)
        s.c, s.pl = c, lay['player']
        spr = af.tex_data()[3]; w0 = lay['walls'] + af.NL
        s.mov = [w0 + j for j, o in enumerate(spr) if 'mon' in o]; s.mtype = [o['mon'] for o in spr if 'mon' in o]
        s.pick = [(w0 + j, o['pick']) for j, o in enumerate(spr) if 'pick' in o]
        s.sec = list(range(lay['sec'], lay['sec'] + len(af.mp['S'])))
        sw = torch.nonzero(x[:, ch('isswitch')] > 0.5).flatten().tolist() if ch('isswitch') is not None else []
        s.sw = sw
        S_, D_ = af.mp['S'], af.mp['D']; cen = np.zeros((len(S_), 2)); cnt = np.zeros(len(S_))
        for k, L in enumerate(af.ml.LD):                       # a sector's sound origin: the middle of its lines
            for j in (5, 6):
                if L[j] != -1: sid = D_[L[j]]['sec']; cen[sid] += (af.ml.A[k] + af.ml.B[k]) / 2; cnt[sid] += 1
        s.cen = cen / np.maximum(cnt, 1)[:, None]
        s.exit_sw = {r_ for r_ in sw if int(af.ml.LD[r_ - lay['walls']][3]) == 11} if sw else set()
        s.idx = {k: ch(k) for k in ('mst', 'ax', 'ay', 'mhp', 'gone', 'smode', 'sspd', 'swon', 'hp', 'px', 'py', 'ca', 'sa', 'wst', 'wpn')}

    def snap(s, x):
        """The few channels the sounds come from, on the CPU."""
        if not s.ok: return None
        i = s.idx; g = lambda rows, k: x[rows, i[k]].cpu().numpy() if i[k] is not None and len(rows) else np.zeros(0)
        return dict(mst=g(s.mov, 'mst'), mx=g(s.mov, 'ax') * af.SC, my=g(s.mov, 'ay') * af.SC, mhp=g(s.mov, 'mhp'),
                    gone=g([r_ for r_, _ in s.pick], 'gone'), smode=g(s.sec, 'smode'), sspd=g(s.sec, 'sspd'),
                    swon=g(s.sw, 'swon'), p=x[s.pl, [i['hp'], i['px'], i['py'], i['ca'], i['sa'], i['wst'], i['wpn']]].cpu().numpy())

    def _sound(s, name):
        if name not in s.cache:
            b = s.w.lump('DS' + name.upper()); fmt, rate, n = struct.unpack('<HHI', b[:8])
            a = np.frombuffer(b[8 + 16:8 + n - 16], np.uint8).astype(np.float32) - 128.0
            t = np.arange(int(len(a) * RATE / rate)) * (rate / RATE)
            a = np.interp(t, np.arange(len(a)), a) * (32767.0 / 128.0)
            s.cache[name] = pygame.sndarray.make_sound(np.ascontiguousarray(np.stack([a, a], 1).astype(np.int16)))
        return s.cache[name]

    def play(s, name, src=None, lis=None):
        """Doom's S_AdjustSoundParams: volume by distance, separation by angle (src None: the player's own)."""
        s.log.append((s.t, name)); vol, sep = 1.0, 128.0
        if src is not None and lis is not None:
            dx, dy = src[0] - lis[0], src[1] - lis[1]; adx, ady = abs(dx), abs(dy)
            dist = adx + ady - min(adx, ady) / 2                # P_AproxDistance
            if dist > 1200: return
            if dist > 160: vol = (1200 - dist) / (1200 - 160)
            ang = np.arctan2(dy, dx) - np.arctan2(lis[3], lis[2])
            sep = 128.0 - 96.0 * np.sin(ang)                   # (left: angle positive)
        l_ = vol - vol * sep * sep / 65536.0; sp = sep - 257.0; r_ = vol - vol * sp * sp / 65536.0
        chn = s._sound(name).play()
        if chn is not None: chn.set_volume(max(0.0, l_) * s.vol, max(0.0, r_) * s.vol)

    def tic(s, a, b):
        if not s.ok or a is None: return
        s.t += 1
        hp0, hp1 = a['p'][0], b['p'][0]; lis = b['p'][1:5] * np.array([af.SC, af.SC, 1, 1])
        # the gun: a firing row entered
        if b['p'][5] != a['p'][5]:
            act = ACT(int(round(b['p'][5])))
            if act == 'firepistol': s.play('pistol')
            elif act == 'fireshotgun': s.play('shotgn')
            elif act == 'saw': s.play('sawhit' if (b['mhp'] < a['mhp']).any() else 'sawful')
            elif act == 'punch' and (b['mhp'] < a['mhp']).any(): s.play('punch')
        # monsters
        for m, (p_, n_) in enumerate(zip(a['mst'], b['mst'])):
            p_, n_ = int(round(p_)), int(round(n_)); src = (b['mx'][m], b['my'][m]); t = s.mtype[m]
            if t not in TYPE:                                   # a fireball: bursting
                if p_ != n_ and NAMES.get(n_, '') == 'BAL1X1': s.play('firxpl', src, lis)
                if p_ != n_ and NAMES.get(n_, '').startswith('BAL1') and NAMES.get(p_, '') == 'BALNULL': s.play('firsht', src, lis)
                continue
            T = TYPE[t]; nn, pn = NAMES.get(n_, ''), NAMES.get(p_, '')
            if p_ != n_:
                act = ACT(n_)
                if 'STND' in pn and 'RUN' in nn: s.play(s.rng.choice(SEE[T]), src, lis)
                elif act == 'pain': s.play(PAIN[T], src, lis)
                elif act == 'scream': s.play(s.rng.choice(DEATH[T]), src, lis)
                elif act == 'xscream': s.play('slop', src, lis)
                elif act == 'posattack': s.play('pistol', src, lis)
                elif act == 'sposattack': s.play('shotgn', src, lis)
                elif act == 'troopattack' and np.hypot(src[0] - lis[0], src[1] - lis[1]) < 84: s.play('claw', src, lis)
                elif T == 'SARG' and nn == 'SARG_ATK1': s.play('sgtatk', src, lis)
            elif 'RUN' in nn and s.rng.integers(256) < 3: s.play(ACTIVE[T], src, lis)
        # doors, lifts, floors (by their sector's mode)
        for k, (p_, n_) in enumerate(zip(a['smode'], b['smode'])):
            p_, n_ = int(round(p_)), int(round(n_)); src = s.cen[k]
            if p_ == n_:
                if n_ == 9 and s.rng.integers(8) == 0: s.play('stnmov', src, lis)
                continue
            blaze = b['sspd'][k] > 4.0
            if n_ in (1, 4) and p_ not in (1, 4): s.play('bdopn' if blaze else 'doropn', src, lis)
            elif n_ == 3: s.play('bdcls' if blaze else 'dorcls', src, lis)
            elif n_ in (6, 8) or (n_ == 9 and p_ != 9): s.play('pstart' if n_ != 9 else 'stnmov', src, lis)
            elif n_ in (7, 0) and p_ in (6, 8): s.play('pstop', src, lis)
        # switches, items, the player
        for r_, p_, n_ in zip(s.sw, a['swon'], b['swon']):
            if n_ > 0.5 and p_ < 0.5: s.play('swtchx' if r_ in s.exit_sw else 'swtchn')
        for (r_, t), p_, n_ in zip(s.pick, a['gone'], b['gone']):
            if n_ > 0.5 and p_ < 0.5: s.play('wpnup' if t in WEAPONS else 'getpow' if t in POWERS else 'itemup')
        if hp1 < hp0: s.play('pldeth' if hp1 <= 0 < hp0 else 'plpain')
