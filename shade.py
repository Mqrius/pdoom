"""Second half of the pixel program: depth, texture coordinates, a texture read from DeltaNet state, light."""
import numpy as np
from compiler import lit, E
from scene import SC

TS = 64      # texels per side in the atlas
VD_ = 257
PER = 128    # period range for the comb
YMAX = 320.0


def sumc(c, items):
    r = lit(0.0)
    for sf, k in items:
        if k != 0: r = r + sf['c'] * float(k)
    return r


def atlas_for(lv, surfaces):
    """Resample every used texture and flat to TS x TS RGB."""
    w = lv.w; pal = w.palette() / 255.0; tx = w.textures(); names = {}; imgs = []; sizes = {}
    def get(name, flat):
        key = (name, flat)
        if key in names: return names[key]
        try:
            im = w.flat(name) if flat else w.texture(tx, name)
        except Exception:
            im = None
        if im is None: im = np.zeros((TS, TS), int) + 96
        h, ww = im.shape; sizes[key] = (ww, h)
        yy = (np.arange(TS) * h // TS); xx = (np.arange(TS) * ww // TS)
        rgb = pal[np.clip(im[yy][:, xx], 0, 255)]
        names[key] = len(imgs); imgs.append(rgb); return names[key]
    for s in surfaces:
        if s['kind'] == 'wall':
            s['tid'] = get(s['w']['tex'], False); s['tsize'] = sizes[(s['w']['tex'], False)]
        else:
            nm = s['sec']['ft'] if s['kind'] == 'floor' else s['sec']['ct']
            s['sky'] = nm == 'F_SKY1'
            s['tid'] = None if s['sky'] else get(nm, True); s['tsize'] = (64, 64)
    return np.stack(imgs)  # T, rows(y), cols(x), 3


def textured(c, lv):
    S = c.surfaces; f = c.f
    px, py, e, v, dx, dy = (f[k] for k in ('px', 'py', 'e', 'v', 'dx', 'dy'))
    atlas = atlas_for(lv, S); c.atlas = atlas; T = len(atlas)
    # --- depth t = Num / Den, with coefficients selected by the one-hot c
    walls = [s for s in S if s['kind'] == 'wall']; floors = [s for s in S if s['kind'] == 'floor']; ceils = [s for s in S if s['kind'] == 'ceil']
    snx = sumc(c, [(s, s['n'][0]) for s in walls]); sny = sumc(c, [(s, s['n'][1]) for s in walls])
    fe = sumc(c, [(s, 1.0) for s in floors]) - sumc(c, [(s, 1.0) for s in ceils])
    kon = -sumc(c, [(s, s['nA']) for s in walls]) - sumc(c, [(s, s['h']) for s in floors]) + sumc(c, [(s, s['h']) for s in ceils])
    Num = c.mul(snx, px) + c.mul(sny, py) + c.mul(fe, e) + kon
    Den = -(c.mul(snx, dx) + c.mul(sny, dy)) - c.mul(fe, v)
    kn = np.geomspace(1 / YMAX, 3.0, 40); y0 = c.pwl(Den, kn, 1 / kn / YMAX)
    y1 = c.mul(y0, 2.0 - YMAX * c.mul(Den, y0))           # one Newton step
    t = YMAX * c.mul(Num, y1)
    c.ranges = {next(iter(y0)): (0.0, 1.0), next(iter(y1)): (0.0, 2.0), max(t): (-1.0 / YMAX, 5.0 / YMAX)}
    c.t = t; c.dbg = dict(Num=Num, Den=Den, y0=y0, y1=y1, t=t)
    # --- hit point
    X = px + c.mul(dx, t); Y = py + c.mul(dy, t); Z = e + c.mul(v, t)
    # --- texture coordinates in periods, scaled by 1/PER for the multiplier
    ux, uy, uk, vx, vy, vz, vk = [], [], [], [], [], [], []
    for s in S:
        tw, th = s['tsize']
        if s['kind'] == 'wall':
            Ed = (s['Bv'] - s['A']) / s['L']; w = s['w']; sc = SC / tw / PER
            ux.append((s, Ed[0] * sc)); uy.append((s, Ed[1] * sc))
            uk.append((s, (-(Ed @ s['A']) * SC + w['off']) / tw / PER))
            vz.append((s, -SC / th / PER)); vk.append((s, (w['vtop'] + w['yoff']) / th / PER))
        else:
            ux.append((s, SC / 64 / PER)); vy.append((s, -SC / 64 / PER))
    U = PER * (c.mul(sumc(c, ux), X) + c.mul(sumc(c, uy), Y) + sumc(c, uk))
    V = PER * (c.mul(sumc(c, vx), X) + c.mul(sumc(c, vy), Y) + c.mul(sumc(c, vz), Z) + sumc(c, vk))
    # --- fract() in one layer, then a texel one-hot in one more
    def frac_onehot(a):
        n = lit(0.0)
        for k in range(-PER, PER): n = n + c.step(c.clamp1(a - k), S=256.0, dedup=False)
        fr = c.buf((a + PER - n + 1.0) * TS)               # in [0, TS)
        st = [c.step(fr - k, S=1e3, dedup=False) for k in range(1, TS)]
        c.__dict__.setdefault('frs', []).append((a, n, fr, st))
        ones = [1.0 * lit(1.0) - st[0]] + [st[i] - st[i + 1] for i in range(TS - 2)] + [st[-1]]
        return ones
    ou = frac_onehot(U); ov = frac_onehot(V); c.dbg.update(U=U, V=V, X=X, Y=Y, Z=Z, ou=sum(ou[1:], ou[0]), ov=sum(ov[1:], ov[0]))
    c.ov=ov; c.ou=ou
    # --- one DeltaNet read: row = (texture, column)
    tsel = [lit(0.0) for _ in range(T)]
    for s in S:
        if s['tid'] is not None: tsel[s['tid']] = tsel[s['tid']] + s['c']
    q = []
    for ti in range(T):
        for k in range(TS):
            q.append(c.step(tsel[ti] + ou[k] - 1.5, S=1000, dedup=False))
    vd = 3 * TS
    col = c.read(0, q, lit(20.0), vd, 'atlas'); c.col=col; c.qq=q
    state = np.zeros((T * TS, 1 + 4 * TS), np.float32); state[:, 0] = BALL
    for ti in range(T):
        for k in range(TS):
            state[ti * TS + k, 1:1 + vd] = atlas[ti, :, k, :].reshape(-1)
    c.atlas_state = state
    # --- pick the row inside that column
    rgb = [lit(0.0), lit(0.0), lit(0.0)]
    for y in range(TS):
        for ch in range(3):
            rgb[ch] = rgb[ch] + c.relu(col[y * 3 + ch] + ov[y] - 1.0, S=1e4)
    c.dbg.update(r=rgb[0], g=rgb[1], col0=col[0])
    # --- Doom-style light: sector level dims with distance; walls get a little N/S contrast
    L = sumc(c, [(s, s['w']['light'] / 255 * (0.82 + 0.18 * abs(s['n'][0]))) for s in walls]) + \
        sumc(c, [(s, s['sec']['light'] / 255) for s in floors + ceils if not s.get('sky')])
    on = sumc(c, [(s, 1.0) for s in S if not s.get('sky')])
    shade = c.relu(on * 1.0 * 0.0 + L * 1.25 - 1.6 * t - 0.0 * on, S=1e4) + on * 0.06
    sky = sumc(c, [(s, 1.0) for s in S if s.get('sky')])
    skyv = c.mul(sky, v)
    base = (.32, .42, .62); grad = (.55, .55, .45)
    c.dbg.update(shade=shade, L=L)
    out = []
    for ch in range(3):
        out.append(c.mul(rgb[ch], shade) + sky * base[ch] + skyv * grad[ch])
    c.world_rgb = out
    if getattr(c, 'overlays', True): out = overlays(c, lv, out, t)
    for nm, o in zip('rgb', out): c.output(nm, o)


SPRITES = {3004: 'POSS', 9: 'SPOS', 3001: 'TROO', 3002: 'SARG', 58: 'SARG', 3003: 'BOSS', 3005: 'HEAD', 3006: 'SKUL',
           2011: 'STIM', 2012: 'MEDI', 2014: 'BON1', 2015: 'BON2', 2018: 'ARM1', 2019: 'ARM2', 2001: 'SHOT', 2002: 'MGUN',
           2003: 'LAUN', 2007: 'CLIP', 2008: 'SHEL', 2010: 'ROCK', 2048: 'AMMO', 2049: 'SBOX', 2035: 'BAR1', 48: 'ELEC',
           2028: 'COLU', 34: 'CAND', 2046: 'BROK', 8: 'BPAK', 5: 'BKEY', 6: 'YKEY', 13: 'RKEY', 2013: 'SOUL', 15: 'PLAY'}


def rgba(w, lump, pal):
    im = w.patch(lump); a = (im >= 0)
    return pal[np.clip(im, 0, 255)], a.astype(float)


def comb(c, a, n):
    a = c.buf(a)
    st = [c.step(a - k, S=1e3, dedup=False) for k in range(1, n)]
    return [lit(1.0) - st[0]] + [st[i] - st[i + 1] for i in range(n - 2)] + [st[-1]]


def pick(c, col, ov, nch):
    r = [lit(0.0) for _ in range(nch)]
    for y in range(len(ov)):
        for ch in range(nch):
            r[ch] = r[ch] + c.relu(col[y * nch + ch] + ov[y] - 1.0, S=1e4)
    return r


def blend(c, base, top, A):
    keep = lit(1.0) - A
    return [c.mul(base[i], keep) + top[i] for i in range(3)]


def state_of(rows, width, ball=None):
    st = np.zeros((len(rows), VD), np.float32); st[:, 0] = BALL
    st[:, 1:1 + rows.shape[1]] = rows
    return st


VD = 1 + 4 * TS


def overlays(c, lv, out, tw):
    w = lv.w; pal = w.palette() / 255.0; f = c.f
    px, py, e, u, v = f['px'], f['py'], f['e'], c.u_, f['v']
    ca, sa = c.ca_, c.sa_
    capx, sapy, sapx, capy = c.mul(ca, px), c.mul(sa, py), c.mul(sa, px), c.mul(ca, py)
    uca, usa, ucapx, usapy = c.mul(u, ca), c.mul(u, sa), c.mul(u, capx), c.mul(u, sapy)
    vca, vsa, vcapx, vsapy = c.mul(v, ca), c.mul(v, sa), c.mul(v, capx), c.mul(v, sapy)
    # --- world sprites: billboards are half-space tests on 12 more shared features
    items = []; names = {}; imgs = []
    S_ = lv.m['S']
    for (x, y, ang, typ, flags) in lv.m['T']:
        if typ not in SPRITES or flags & 16 or not (flags & 2): continue
        lump = None
        for suffix in ('A1', 'A0', 'A1A5', 'A2A8'):
            nm = SPRITES[typ] + suffix
            if nm in w.idx: lump = nm; break
        if lump is None: continue
        leaf = lv.leaf_at(x, y)
        if leaf is None: continue
        if lump not in names:
            rgb_, a_ = rgba(w, lump, pal); h_, w_ = a_.shape
            yy = np.arange(TS) * h_ // TS; xx = np.arange(TS) * w_ // TS
            imgs.append(np.concatenate([rgb_[yy][:, xx], a_[yy][:, xx][..., None]], -1))
            names[lump] = (len(imgs) - 1, w_, h_)
        i_, w_, h_ = names[lump]
        items.append(dict(x=x / SC, y=y / SC, z=leaf['sec']['f'] / SC, w=w_ / SC, h=h_ / SC, tid=i_, L=leaf['sec']['light'] / 255))
    c.n_sprites = len(items)
    sel = []; ons = []; tss = []
    for it in items:
        ts = it['x'] * ca + it['y'] * sa - capx - sapy
        lat = capy - sapx + it['x'] * sa - it['y'] * ca + it['x'] * uca + it['y'] * usa - ucapx - usapy
        zz = e + it['x'] * vca + it['y'] * vsa - vcapx - vsapy
        tests = [c.step(ts - 16 / SC), c.step(lat + it['w'] / 2), c.step(it['w'] / 2 - lat),
                 c.step(zz - it['z']), c.step(it['z'] + it['h'] - zz), c.step(tw - ts, S=1e4)]
        on = c.step(sum(tests[1:], tests[0]) - 5.5, S=1000)
        ons.append(on); tss.append(ts)
    # nearest sprite wins: "j is closer than i" depends only on the camera, so it costs one pass per frame
    for i, it in enumerate(items):
        blk = lit(0.0)
        for j in range(len(items)):
            if j == i: continue
            d2 = (items[j]['x'] - it['x']) ** 2 + (items[j]['y'] - it['y']) ** 2
            if d2 > (96 / SC) ** 2 * 64: continue      # far apart sprites overlap only when small; keep the pair count down
            closer = c.step(tss[i] - tss[j] + (1e-5 if j < i else -1e-5), S=1e4, dedup=False)
            blk = blk + c.step(ons[j] + closer - 1.5, S=1000, dedup=False)
        sel.append((c.step(ons[i] - blk - 0.5, S=1000, dedup=False), it))
    any_ = sum((s for s, _ in sel), lit(0.0))
    sx = sum((s * it['x'] for s, it in sel), lit(0.0)); sy = sum((s * it['y'] for s, it in sel), lit(0.0))
    tsel = c.mul(sx, ca) + c.mul(sy, sa) - c.mul(any_, capx) - c.mul(any_, sapy)
    lat = c.mul(any_, capy) - c.mul(any_, sapx) + c.mul(sx, sa) - c.mul(sy, ca) + c.mul(u, tsel)
    zh = e + c.mul(v, tsel)
    # U, V in [0, 1): 1/w and 1/h are selected from the one-hot, scaled for the multiplier
    iw = sum((s * (it['w'] ** -1 / 512) for s, it in sel), lit(0.0)); ih = sum((s * (it['h'] ** -1 / 512) for s, it in sel), lit(0.0))
    ztop = sum((s * (it['z'] + it['h']) for s, it in sel), lit(0.0))
    U = 512 * c.mul(lat, iw) + any_ * 0.5
    V = 512 * c.mul(ztop - zh, ih)
    ou = comb(c, U * TS, TS); ov = comb(c, V * TS, TS)
    tids = [lit(0.0) for _ in imgs]
    for s, it in sel: tids[it['tid']] = tids[it['tid']] + s
    q = [c.step(tids[t] + ou[k] - 1.5, S=1000, dedup=False) for t in range(len(imgs)) for k in range(TS)]
    col = c.read(0, q, lit(20.0), 4 * TS, 'sprites')
    rows = np.zeros((len(imgs) * TS, 4 * TS), np.float32)
    for t, im in enumerate(imgs):
        for k in range(TS): rows[t * TS + k] = im[:, k, :].reshape(-1)
    c.states = {'atlas': c.atlas_state, 'sprites': state_of(rows, 4 * TS)}
    r_ = pick(c, col, ov, 4)
    L = sum((s * it['L'] for s, it in sel), lit(0.0))
    shade = c.relu(L * 1.25 - 1.6 * YMAX / YMAX * tsel, S=1e4) + any_ * 0.08
    top = [c.mul(r_[i], shade) for i in range(3)]
    out = blend(c, out, top, r_[3])
    # --- screen-space overlays read from their own heads: the weapon, then the status bar
    def screen(lump, x0, y0, wpx, hpx, name, base):
        rgb_, a_ = rgba(w, lump, pal)
        h_, w_ = a_.shape
        u_ = lambda x: (160 - x) / 160
        v_ = lambda y: (100 - y) / 160
        Us = (u_(x0) - u) / (u_(x0) - u_(x0 + wpx))
        Vs = (v_(y0) - v) / (v_(y0) - v_(y0 + hpx))
        inside = c.step(c.step(Us) + c.step(1.0 - Us) + c.step(Vs) + c.step(1.0 - Vs) - 3.5, S=1000)
        n = min(w_, 320); m = min(h_, TS)
        ou = comb(c, Us * n, n); ov = comb(c, Vs * m, m)
        q = [c.step(ou[k] + inside - 1.5, S=1000, dedup=False) for k in range(n)]
        col = c.read(0, q, lit(20.0), 4 * m, name)
        yy = np.arange(m) * h_ // m; xx = np.arange(n) * w_ // n
        im = np.concatenate([rgb_[yy][:, xx], a_[yy][:, xx][..., None]], -1)
        rows = im.transpose(1, 0, 2).reshape(n, -1).astype(np.float32)
        c.states[name] = state_of(rows, 4 * m)
        r2 = pick(c, col, ov, 4)
        return blend(c, base, r2[:3], r2[3])
    b = w.patch('PISGA0'); out = screen('PISGA0', 160 - b.shape[1] // 2, 168 - b.shape[0], b.shape[1], b.shape[0], 'gun', out)
    out = screen('STBAR', 0, 168, 320, 32, 'hud', out)
    return out


BALL = 1000.0
