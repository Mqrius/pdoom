"""The level in words, for the commentator (NOTES 'Qwen: context as a story'): sectors grouped into areas, each
with features a person would name it by; names written once per map (by Qwen, commentator.name_areas) and cached.
Static map data only: the game's state never goes through here (the scene's area comes from the player's sector).
areas(): {'sector_area': [area id per sector], 'areas': [{features...}]}.   python exp/areas.py: print them."""
import os, sys, json, numpy as np

DOORS = {1, 117, 26, 27, 28, 31, 32, 33, 34, 103, 61, 63, 114, 133, 2, 109, 105, 29, 50, 42, 46, 90, 86, 75, 76, 16, 63}
KEYDOOR = {26: 'blue', 32: 'blue', 99: 'blue', 133: 'blue', 27: 'yellow', 34: 'yellow', 136: 'yellow', 137: 'yellow',
           28: 'red', 33: 'red', 134: 'red', 135: 'red'}
LIFTS = {62, 88, 10, 21, 120, 121, 122, 123}
EXITS = {11, 51, 52, 124}; TELE = {39, 97}
ITEMS = {2001: 'the shotgun', 2005: 'the chainsaw', 2002: 'the chaingun', 2003: 'a rocket launcher', 5: 'the blue key',
         6: 'the yellow key', 13: 'the red key', 40: 'the blue skull', 39: 'the yellow skull', 38: 'the red skull',
         2023: 'a berserk pack', 2019: 'blue armour', 2018: 'green armour', 2012: 'a medikit', 2013: 'a soul sphere', 8: 'a backpack'}
LIQUID = ('NUKAGE', 'FWATER', 'SLIME', 'LAVA', 'BLOOD')


def areas(mp, ml, lv):
    S, D, LD = mp['S'], mp['D'], ml.LD; n = len(S)
    land = {}                                                  # sectors that stay landmarks of their own
    for L in LD:
        sp, tag = int(L[3]), int(L[4])
        tgt = [i for i, s in enumerate(S) if tag and s['tag'] == tag] if tag else ([D[L[6]]['sec']] if L[6] != -1 else [])
        if sp in DOORS: k = 'a %s door' % KEYDOOR[sp] if sp in KEYDOOR else 'a door'
        elif sp in LIFTS: k = 'a lift'
        else: continue
        for t in tgt: land.setdefault(t, k)
    for i, s in enumerate(S):
        if s['special'] == 9: land.setdefault(i, 'a secret spot')
    par = list(range(n))
    def find(a):
        while par[a] != a: par[a] = par[par[a]]; a = par[a]
        return a
    shared = {}; near_ = set()                                 # sector pair -> shared line length (walkable lines)
    for k, L in enumerate(LD):
        if L[6] == -1: continue
        a, b = D[L[5]]['sec'], D[L[6]]['sec']
        if a == b: continue
        fa, fb = S[a], S[b]
        key = (min(a, b), max(a, b)); near_.add(key)
        if abs(fa['f'] - fb['f']) > 24 or min(fa['c'], fb['c']) - max(fa['f'], fb['f']) < 56: continue
        ln = float(np.hypot(*(ml.B[k] - ml.A[k]).astype(float)))
        shared[key] = shared.get(key, 0.0) + ln
    # each sector's size: its lines' extent (a box)
    box = [[1e9, 1e9, -1e9, -1e9] for _ in range(n)]
    for k, L in enumerate(LD):
        for j in (5, 6):
            if L[j] == -1: continue
            s_ = D[L[j]]['sec']
            for P in (ml.A[k], ml.B[k]):
                box[s_][0] = min(box[s_][0], P[0]); box[s_][1] = min(box[s_][1], P[1])
                box[s_][2] = max(box[s_][2], P[0]); box[s_][3] = max(box[s_][3], P[1])
    bsz = [(b[2] - b[0]) * (b[3] - b[1]) if b[2] > b[0] else 0.0 for b in box]
    for (a, b), ln in shared.items():                          # an opening 64 wide joins two sectors into one area;
        if a in land or b in land: continue                    # a tiny sector (steps, a light strip) joins its neighbour
        if ln >= 64 or min(bsz[a], bsz[b]) < 128 * 128: par[find(a)] = find(b)
    roots = sorted({find(i) for i in range(n)}); aid = {r: j for j, r in enumerate(roots)}
    sa = [aid[find(i)] for i in range(n)]
    A = [dict(id=j, sectors=[], size=0.0, sky=False, liquid=None, light=[], holds=[], kind=None, near=set()) for j in range(len(roots))]
    for i, s in enumerate(S):
        a = A[sa[i]]; a['sectors'].append(i); b = box[i]
        if b[2] > b[0]: a['size'] += (b[2] - b[0]) * (b[3] - b[1])
        a['sky'] |= s['ct'] == 'F_SKY1'; a['light'].append(s['light'])
        if any(w in s['ft'] for w in LIQUID) or s['special'] in (5, 7, 16, 4, 11): a['liquid'] = next((w.lower() for w in LIQUID if w in s['ft']), 'nukage')
        if i in land: a['kind'] = land[i]
    for (a_, b_) in near_:
        if sa[a_] != sa[b_]: A[sa[a_]]['near'].add(sa[b_]); A[sa[b_]]['near'].add(sa[a_])
    for k, L in enumerate(LD):                                 # what is in it: the exit, teleporters
        sp = int(L[3])
        if sp in EXITS or sp in TELE:
            for j in (5, 6):
                if L[j] != -1: A[sa[D[L[j]]['sec']]]['holds'].append('the exit' if sp in EXITS else 'a teleporter')
    import texdata as td
    for t in mp['T']:
        if not int(t[4]) & td.SKILL or int(t[4]) & 16: continue    # (this skill's things; no multiplayer-only ones)
        if int(t[3]) in ITEMS:
            sec = lv.sector_at(float(t[0]), float(t[1]))
            if sec is not None: A[sa[next(i for i, s in enumerate(lv.m['S']) if s is sec)]]['holds'].append(ITEMS[int(t[3])])
        if int(t[3]) == 1:
            sec = lv.sector_at(float(t[0]), float(t[1])); A[sa[next(i for i, s in enumerate(lv.m['S']) if s is sec)]]['holds'].append('the start')
    for a in A:
        a['light'] = float(np.mean(a['light'])); a['holds'] = sorted(set(a['holds'])); a['near'] = sorted(a['near'])
    return dict(sector_area=sa, areas=A)


def describe(a):
    """An area's features in words (for naming it, and for the level brief)."""
    sz = a['size']; w = []
    w.append('a lift' if a['kind'] == 'a lift' else a['kind'] if a['kind'] else
             ('a huge' if sz > 1.5e6 else 'a big' if sz > 4e5 else 'a small' if sz < 5e4 else 'a') +
             (' outdoor yard' if a['sky'] else ' room'))
    if a['liquid']: w.append(f"with a {dict(fwater='water', nukage='nukage', slime='slime', lava='lava', blood='blood').get(a['liquid'], a['liquid'])} floor")
    if a['light'] < 120: w.append('dark')
    elif a['light'] > 220: w.append('brightly lit')
    if a['holds']: w.append('holding ' + ', '.join(a['holds']))
    return ', '.join(w)


if __name__ == '__main__':
    sys.path.insert(0, '.'); sys.path.insert(0, 'exp'); sys.argv = sys.argv[:1] + ['160', '100', '24']
    import attn_full as af
    r = areas(af.mp, af.ml, af.lv)
    print(f"{af.MAP}: {len(af.mp['S'])} sectors -> {len(r['areas'])} areas")
    for a in r['areas']:
        if len(a['sectors']) > 1 or a['kind'] or a['holds']: print(f"  {a['id']:3d} ({len(a['sectors'])} sectors): {describe(a)}; next to {a['near'][:6]}")
