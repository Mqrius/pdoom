"""Compile a Level into a per-pixel program. Visibility is constant-depth.

Key fact: every visibility test (is this ray inside this wall quad, inside this floor polygon?)
is a half-space test on 13 shared features of (camera, pixel). No per-wall multiply, no division.
"""
import numpy as np
from compiler import Circuit, lit, E

SC = 4096.0  # map units per unit


def compile_scene(lv, shade=None, verbose=True, control=False):
    c = Circuit()
    px, py, e = c.input('px'), c.input('py'), c.input('e')
    ca, sa = c.input('ca'), c.input('sa')
    u, v = c.input('u'), c.input('v')
    c.u_, c.ca_, c.sa_ = u, ca, sa
    if control:
        c.fwd, c.turn, c.tabs = c.input('fwd'), c.input('turn'), c.input('tabs')
        c.ca, c.sa = ca, sa
    dx = ca - c.mul(u, sa); dy = sa + c.mul(u, ca)
    vpx, vpy = c.mul(v, px), c.mul(v, py)
    edx, edy = c.mul(e, dx), c.mul(e, dy)
    dxpy, dypx = c.mul(dx, py), c.mul(dy, px)
    f = dict(px=px, py=py, e=e, v=v, dx=dx, dy=dy, vpx=vpx, vpy=vpy, edx=edx, edy=edy, dxpy=dxpy, dypx=dypx)
    surfaces = []  # one-hot-able surfaces, with metadata for shading
    down = c.step(-v); up_ = c.step(v)
    hits_by_leaf = []
    for li, leaf in enumerate(lv.leaves):
        hs = []
        # walls
        for w in leaf['walls']:
            A = np.array(w['A'], float) / SC; Bv = np.array(w['B'], float) / SC
            E_ = Bv - A; L = np.hypot(*E_)
            if L == 0: continue
            n = np.array([E_[1], -E_[0]]) / L
            nA = float(n @ A)
            front = c.step(n[0] * px + n[1] * py - nA)
            def crs(V): return V[1] * dx - V[0] * dy - dxpy + dypx
            a = c.step(crs(A)); b = c.step(-crs(Bv))
            vC = n[0] * vpx + n[1] * vpy - nA * v
            D = -(n[0] * dx + n[1] * dy)
            eD = -(n[0] * edx + n[1] * edy)
            hb, ht = w['bot'] / SC, w['top'] / SC
            zlo = c.step(vC - (hb * D - eD))
            zhi = c.step((ht * D - eD) - vC)
            hit = c.step(front + a + b + zlo + zhi - 4.5, S=1000)
            hs.append(hit)
            surfaces.append(dict(hit=hit, leaf=li, kind='wall', n=n, nA=nA, w=w, A=A, Bv=Bv, L=L))
        # floor and ceiling of the leaf's convex polygon
        poly = leaf['poly']; sec = leaf['sec']
        if len(poly) >= 3:
            area = sum(poly[i][0] * poly[(i + 1) % len(poly)][1] - poly[(i + 1) % len(poly)][0] * poly[i][1] for i in range(len(poly)))
            sgn = 1 if area > 0 else -1
            for kind in ('floor', 'ceil'):
                h = (sec['f'] if kind == 'floor' else sec['c']) / SC
                tests = [down if kind == 'floor' else up_]
                tests.append(c.step(e - h) if kind == 'floor' else c.step(h - e))
                for i in range(len(poly)):
                    P = np.array(poly[i], float) / SC; Q = np.array(poly[(i + 1) % len(poly)], float) / SC
                    d = Q - P; ln = np.hypot(*d)
                    if ln < 1e-9: continue
                    m = np.array([-d[1], d[0]]) * sgn / ln; cc = float(m @ P)
                    md = m[0] * dx + m[1] * dy; med = m[0] * edx + m[1] * edy
                    mvp = m[0] * vpx + m[1] * vpy
                    if kind == 'floor':
                        t = -mvp + cc * v + med - h * md
                    else:
                        t = mvp - cc * v + h * md - med
                    tests.append(c.step(t))
                hit = c.step(sum(tests[1:], tests[0]) - (len(tests) - 0.5), S=1000)
                hs.append(hit)
                surfaces.append(dict(hit=hit, leaf=li, kind=kind, h=h, sec=sec, poly=[(p[0]/SC,p[1]/SC) for p in poly], sgn=sgn))
        hits_by_leaf.append(hs)
    # Front-to-back priority, resolved in constant depth from the BSP's camera-side tests.
    any_ = [sum(h[1:], h[0]) if h else None for h in hits_by_leaf]
    N = len(surfaces) + 2
    blk_of_leaf = [[] for _ in lv.leaves]
    for nd in lv.tree:
        ln = np.hypot(nd['dx'], nd['dy'])
        side = c.step((nd['dy'] * (px * SC - nd['x']) - nd['dx'] * (py * SC - nd['y'])) / (ln * SC))
        side = c.step(side - 0.5, S=1000)  # clean to exactly 0 or 1 before scaling by N
        sa_ = [any_[i] for i in nd['a'] if any_[i] is not None]
        sb_ = [any_[i] for i in nd['b'] if any_[i] is not None]
        if sb_:  # child 1 is near when side == 0: blocks child 0's leaves
            blk = c.step(sum(sb_[1:], sb_[0]) - 0.5 - N * side, S=1000, dedup=False)
            for i in nd['a']: blk_of_leaf[i].append(blk)
        if sa_:
            blk = c.step(sum(sa_[1:], sa_[0]) - 0.5 - N * (1 - side), S=1000, dedup=False)
            for i in nd['b']: blk_of_leaf[i].append(blk)
    en = [c.step(0.5 - sum(b[1:], b[0]), S=1000, dedup=False) if b else lit(1.0) for b in blk_of_leaf]
    earlier = {}
    for sf in surfaces:  # inside a leaf, surfaces are ordered: boundary ties resolve to one winner
        prev = earlier.get(sf['leaf'], lit(0.0))
        sf['c'] = c.step(sf['hit'] + en[sf['leaf']] - 1.5 - prev, S=1000, dedup=False)
        earlier[sf['leaf']] = prev + sf['hit']
    c.surfaces = surfaces; c.f = f
    if control: control_stage(c, lv)
    if shade is None:
        flat_shade(c, lv)
    else:
        shade(c, lv)
    return c.finish()


def control_stage(c, lv, speed=24.0, dtheta=np.deg2rad(7.0)):
    """Next camera state, in the same forward pass, from the same weights. Every position computes it;
    the host copies position 0's output into the next frame's inputs_embeds. Tokens never appear."""
    px, py, e = c.f['px'], c.f['py'], c.f['e']
    ca, sa = c.ca, c.sa
    ct = 1.0 - (1.0 - np.cos(dtheta)) * c.tabs; st = np.sin(dtheta) * c.turn
    nca = c.mul(ca, ct) - c.mul(sa, st); nsa = c.mul(sa, ct) + c.mul(ca, st)
    mx = c.mul(c.fwd, ca) * (speed / SC); my = c.mul(c.fwd, sa) * (speed / SC)
    tx, ty = px + mx, py + my                  # candidate position
    floor_next = lit(0.0); ok = lit(0.0)
    for leaf in lv.leaves:
        poly = leaf['poly']; sec = leaf['sec']
        if len(poly) < 3: continue
        area = sum(poly[i][0] * poly[(i + 1) % len(poly)][1] - poly[(i + 1) % len(poly)][0] * poly[i][1] for i in range(len(poly)))
        sgn = 1 if area > 0 else -1
        tests = []
        for i in range(len(poly)):
            P = np.array(poly[i], float) / SC; Q = np.array(poly[(i + 1) % len(poly)], float) / SC
            d = Q - P; ln = np.hypot(*d)
            if ln < 1e-9: continue
            m = np.array([-d[1], d[0]]) * sgn / ln
            tests.append(c.step(m[0] * tx + m[1] * ty - float(m @ P)))
        inside = c.step(sum(tests[1:], tests[0]) - (len(tests) - 0.5), S=1000)
        # walkable: step up at most 24 units from the current floor (e - 41), head clearance 56
        fl, ce = sec['f'] / SC, sec['c'] / SC
        reach = c.step((e - 41 / SC) + 24 / SC - fl)
        room = 1.0 if ce - fl >= 56 / SC else 0.0
        walk = c.step(inside + reach * room - 1.5, S=1000)
        first = c.step(walk - ok - 0.5, S=1000, dedup=False)  # first match wins at shared edges
        ok = ok + walk
        floor_next = floor_next + first * fl
    can = c.step(ok - 0.5, S=1000)
    # blocked moves keep the old position; only the turn applies
    nx = px + c.mul(can, mx); ny = py + c.mul(can, my)
    ne = c.mul(1.0 - can, e) + floor_next + can * (41 / SC)
    for nm, o in (('nx', nx), ('ny', ny), ('ne', ne), ('nca', nca), ('nsa', nsa)): c.output(nm, o)


def flat_shade(c, lv):
    pal = lv.w.palette(); tx = lv.w.textures()
    colors = {}
    def color(name, flat):
        if name in colors: return colors[name]
        try:
            im = lv.w.flat(name) if flat else lv.w.texture(tx, name)
            col = pal[np.clip(im, 0, 255).reshape(-1)].mean(0) / 255
        except Exception:
            col = np.array([.4, .4, .4])
        colors[name] = col; return col
    out = [lit(0.0), lit(0.0), lit(0.0)]
    for sf in c.surfaces:
        if sf['kind'] == 'wall':
            col = color(sf['w']['tex'], False); L = sf['w']['light'] / 255
            nx = abs(sf['n'][0]); L = L * (0.8 + 0.2 * nx)
        else:
            nm = sf['sec']['ft'] if sf['kind'] == 'floor' else sf['sec']['ct']
            col = np.array([.35, .5, .8]) if nm == 'F_SKY1' else color(nm, True)
            L = 1.0 if nm == 'F_SKY1' else sf['sec']['light'] / 255
        for i in range(3):
            out[i] = out[i] + sf['c'] * float(col[i] * L)
    for nm, o in zip('rgb', out): c.output(nm, o)


def camera_inputs(x, y, z, ang, W, H):
    ys, xs = np.mgrid[0:H, 0:W]
    u = -(xs + .5 - W / 2) / (W / 2)
    v = (H / 2 - ys - .5) / (W / 2) * (200 / H) * (W / 320)
    return dict(px=x / SC, py=y / SC, e=z / SC, ca=np.cos(ang), sa=np.sin(ang),
                u=u.reshape(-1).astype(np.float32), v=v.reshape(-1).astype(np.float32))
