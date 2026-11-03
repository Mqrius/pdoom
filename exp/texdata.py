"""Texture data for the map-as-tokens renderer: every wall texture and flat resampled to 64x64, and per wall and side
the Doom alignment of its lower (or middle) and upper texture. All of it is static map data, fed in as tokens."""
import numpy as np

TS = 64


def build(lv, mp, ml):
    w = lv.w; pal = w.palette() / 255.0; tx = w.textures()
    names, imgs, sizes = [], [], []
    index = {}

    def tid(name, flat):
        key = (name, flat)
        if key in index: return index[key]
        if name == 'F_SKY1':
            yy = np.linspace(0, 1, TS)[:, None, None]
            im = np.broadcast_to(np.array([0.30, 0.42, 0.75]) * (0.75 + 0.25 * yy), (TS, TS, 3)); ww = hh = TS
        else:
            try:
                raw = w.flat(name) if flat else w.texture(tx, name)
                hh, ww = raw.shape
                yy = np.arange(TS) * hh // TS; xx = np.arange(TS) * ww // TS
                im = pal[np.clip(raw[yy][:, xx], 0, 255)]
            except Exception:
                im = np.full((TS, TS, 3), 0.45); ww = hh = TS
        index[key] = len(names); names.append(name); imgs.append(np.asarray(im, float)); sizes.append((ww, hh))
        return index[key]

    S, D = mp['S'], mp['D']
    NL = ml.NL
    side = {}
    for s_i, col in ((0, 5), (1, 6)):                       # 0: right (front sidedef), 1: left
        a = np.zeros((NL, 17))
        for j, L in enumerate(ml.LD):
            sd_i = L[col] if L[col] != -1 else L[5 if col == 6 else 6]
            other = L[11 - col] if L[11 - col] != -1 else sd_i
            sd = D[sd_i]; fr = S[sd['sec']]; bk = S[D[other]['sec']]
            flags = L[2]; upper_unpeg, lower_unpeg = bool(flags & 8), bool(flags & 16)
            ffe, fce = fr['f'], fr['c']                    # heights where this side's floor / ceiling stop
            if ml.os[j]:
                lt = tid(sd['mid'], False); hgt = sizes[lt][1]
                lv_ = fr['f'] + hgt if lower_unpeg else fr['c']
                ut, uv_ = lt, lv_
            else:
                lt = tid(sd['lo'], False); lv_ = fr['c'] if lower_unpeg else bk['f']
                ut = tid(sd['up'], False); uv_ = fr['c'] if upper_unpeg else bk['c'] + sizes[ut][1]
                # Doom draws nothing for a missing lower/upper texture (or an upper wall between two skies); the
                # front sector's floor / ceiling simply carries on over it, up to the edge of the opening.
                if sd['lo'] == '-': ffe = max(fr['f'], bk['f'])
                if sd['up'] == '-' or (fr['ct'] == 'F_SKY1' and bk['ct'] == 'F_SKY1'): fce = min(fr['c'], bk['c'])
            E_ = ml.B[j] - ml.A[j]; ln = np.hypot(*E_)
            # Doom's light: colormap level = startmap - 1280 / distance (clamped to 0..31), startmap = (15 - light/16) * 4.
            # Walls get the fake contrast: one level darker running east-west, one brighter running north-south.
            ln_ = fr['light'] >> 4
            sm = lambda n: (15 - min(15, max(0, n))) * 4.0
            fake = -1 if E_[1] == 0 else (1 if E_[0] == 0 else 0)
            sky = fr['ct'] == 'F_SKY1'
            a[j] = [lt, lv_ + sd['y'], TS / sizes[lt][0], TS / sizes[lt][1],
                    ut, uv_ + sd['y'], TS / sizes[ut][0], TS / sizes[ut][1],
                    sd['x'] + (ln if s_i == 1 else 0.0), -1.0 if s_i == 1 else 1.0,   # u = base + sign * along
                    tid(fr['ft'], True), tid(fr['ct'], True),
                    sm(ln_ + fake), sm(ln_), 0.0 if sky else sm(ln_), ffe / 4096.0, fce / 4096.0]   # the sky is fullbright
        side[s_i] = a
    tex = np.stack(imgs)                                    # T, rows, cols, 3
    assert len(tex) < 256, 'texture ids are two base-16 digits'
    return tex, side, names
