"""Doom's sound effects, played by the host as the network outputs them (as it shows the pixels): each token that
decides an event outputs its sound id (thinker.SOUNDS, 0: none): a mover's decision token (death, pain, its attack,
waking, now and then while chasing; a fireball's launch and burst), the shot token (the gun), a sector's decision token
(doors, lifts, floors), a pickup (taken), a switch's line copy (pressed), the player's last token (pain, death). The
host only plays them: at the monster's or the sector's place, with Doom's S_AdjustSoundParams (full within 160 units,
silent past 1200, panned by the angle to the source: S_STEREO_SWING 96). A group name (posit, podth, bgsit, bgdth)
picks one of its lumps. The WAD's DMX lumps (8-bit) are resampled for the mixer.
Usage: snd = Sound(c, lay, x); plan with snd.plan_outs() added and snd.OC appended to the output channels; per tic,
after the network: snd.tic(o, col0, x) (o: the outputs, col0: snd.OC's first column in o)."""
import struct, numpy as np, torch, pygame
import attn_full as af, thinker as th
from wad import Wad

RATE = 44100
OUTS = ['nmsnd', 'nwsnd', 'nssnd', 'npsnd', 'nswsnd', 'nplsnd', 'ntsnd']


class Sound:
    def __init__(s, c, lay, x, volume=0.6):
        s.ok = True; s.log = []; s.t = 0
        try:
            if not pygame.mixer.get_init(): pygame.mixer.init(RATE, -16, 2, 512)
            pygame.mixer.set_num_channels(16)
        except pygame.error as e:
            print('sound: no mixer', e); s.ok = False
        s.w = Wad(af.wad); s.cache = {}; s.vol = volume; s.rng = np.random.default_rng()
        s.c, s.pl = c, lay['player']
        nz = lambda f: torch.nonzero(x[:, c.inputs[f]] > 0.5).flatten().tolist() if f in c.inputs else []
        mov = nz('ismon'); S_, D_ = af.mp['S'], af.mp['D']
        cen = np.zeros((len(S_), 2)); cnt = np.zeros(len(S_))
        for k, L in enumerate(af.ml.LD):                       # a sector's sound origin: the middle of its lines
            for j in (5, 6):
                if L[j] != -1: sid = D_[L[j]]['sec']; cen[sid] += (af.ml.A[k] + af.ml.B[k]) / 2; cnt[sid] += 1
        s.cen = cen / np.maximum(cnt, 1)[:, None]
        # (output, rows, where: 'mover' (the mover's own token), 'sector', None: the player's own)
        s.groups = []
        if 'mdec' in lay: s.groups.append(('nmsnd', [lay['mdec'] + m for m in range(len(mov))], ('mover', mov)))
        if 'shot' in lay: s.groups.append(('nwsnd', [lay['shot']], None))
        if 'sdec' in lay: s.groups.append(('nssnd', list(range(lay['sdec'], lay['sdec'] + len(S_))), ('sector', None)))
        s.groups.append(('npsnd', nz('ispick'), None)); s.groups.append(('nswsnd', nz('isswc'), None))
        if 'pend' in lay: s.groups.append(('nplsnd', [lay['pend']], None))
        if 'final' in lay: s.groups.append(('ntsnd', [lay['final']], None))
        s.groups = [g for g in s.groups if g[0] in c.outputs and g[1]]
        s.OC = [next(iter(c.outputs[g[0]])) for g in s.groups]
        s.ix = {k: c.inputs[k] for k in ('px', 'py', 'ca', 'sa', 'ax', 'ay')}

    def plan_outs(s):
        return [(sorted({r for g in s.groups for r in g[1]}), [0] + s.OC)]

    def _sound(s, name):
        if name not in s.cache:
            opts = [n for n in (name, name + '1', name + '2', name + '3') if 'DS' + n.upper() in s.w.idx]
            snds = []
            for n in opts:
                b = s.w.lump('DS' + n.upper()); fmt, rate, n_ = struct.unpack('<HHI', b[:8])
                a = np.frombuffer(b[8 + 16:8 + n_ - 16], np.uint8).astype(np.float32) - 128.0
                t = np.arange(int(len(a) * RATE / rate)) * (rate / RATE)
                a = np.interp(t, np.arange(len(a)), a) * (32767.0 / 128.0)
                snds.append(pygame.sndarray.make_sound(np.ascontiguousarray(np.stack([a, a], 1).astype(np.int16))))
            s.cache[name] = snds
        return s.cache[name][s.rng.integers(len(s.cache[name]))] if s.cache[name] else None

    def play(s, name, src=None, lis=None):
        """Doom's S_AdjustSoundParams: volume by distance, separation by angle (src None: the player's own)."""
        s.log.append((s.t, name))
        if not s.ok: return
        vol, sep = 1.0, 128.0
        if src is not None and lis is not None:
            dx, dy = src[0] - lis[0], src[1] - lis[1]; adx, ady = abs(dx), abs(dy)
            dist = adx + ady - min(adx, ady) / 2                # P_AproxDistance
            if dist > 1200: return
            if dist > 160: vol = (1200 - dist) / (1200 - 160)
            sep = 128.0 - 96.0 * np.sin(np.arctan2(dy, dx) - np.arctan2(lis[3], lis[2]))
        l_ = vol - vol * sep * sep / 65536.0; sp = sep - 257.0; r_ = vol - vol * sp * sp / 65536.0
        snd = s._sound(name); chn = snd.play() if snd is not None else None
        if chn is not None: chn.set_volume(max(0.0, l_) * s.vol, max(0.0, r_) * s.vol)

    def tic(s, o, col0, x):
        """o: the network's outputs (scaled), its column col0 onwards s.OC; x: the state (positions)."""
        s.t += 1
        lis = x[s.pl, [s.ix['px'], s.ix['py'], s.ix['ca'], s.ix['sa']]].cpu().numpy() * np.array([af.SC, af.SC, 1, 1])
        for gi, (name, rows, where) in enumerate(s.groups):
            ids = torch.round(o[rows, col0 + gi]).cpu().numpy().astype(int)
            for k in np.nonzero((ids > 0) & (ids <= len(th.SOUNDS)))[0]:
                src = None
                if where and where[0] == 'mover':
                    r_ = where[1][k]; src = (float(x[r_, s.ix['ax']]) * af.SC, float(x[r_, s.ix['ay']]) * af.SC)
                elif where and where[0] == 'sector': src = s.cen[k]
                s.play(th.SOUNDS[ids[k] - 1], src, lis if src is not None else None)
