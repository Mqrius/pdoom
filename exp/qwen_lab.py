"""Prompt lab (no game): qwen_lab.py [variant ...]. A scripted three minutes of E1M1-like play (events, the state as
Facts writes it, the player talking now and then) goes through commentator.Commentator.step, a look a second, for
each prompt variant in exp/qwen_prompts.toml (each overrides exp/qwen.toml's knobs), the same session and seed for
all. Prints each variant's transcript: the game's events, its lines, the player's lines, and how often it spoke.
-> DONE"""
import sys, random, torch
sys.path.insert(0, '.'); sys.path.insert(0, 'exp')
import tomllib, commentator as cm
base = cm.load_cfg('exp/qwen.toml')
V = tomllib.load(open('exp/qwen_prompts.toml', 'rb'))
names = sys.argv[1:] or list(V)
brain = cm.Brain(base)
if __import__('os').environ.get('CTX'): brain.ctx_limit = int(__import__('os').environ['CTX'])   # (a low context limit: test the trim)

# the session: (second, events); the state follows from them
EV = {3: ['a door opened'], 9: ['a zombieman noticed you'], 10: ['you took 8 damage'], 11: ['you hit a zombieman'],
      12: ['you killed a zombieman'], 16: ['you picked up ammo'], 22: ['you picked up armour'],
      30: ['a zombieman noticed you', 'a zombieman noticed you'], 31: ['you took 10 damage'], 32: ['you took 6 damage'],
      33: ['you killed a zombieman'], 35: ['you hit a zombieman'], 36: ['you killed a zombieman'],
      44: ['you found the shotgun!'], 45: ['you switched to the shotgun'], 52: ['a lift started moving'],
      60: ['you found a secret!'], 61: ['you picked up health'], 70: ['an imp noticed you'], 71: ['you took 20 damage'],
      72: ['you took 17 damage'], 73: ['you hit an imp'], 74: ['you killed an imp'], 78: ['you picked up health'],
      90: ['a door opened'], 95: ['a shotgun guy noticed you', 'an imp noticed you'], 96: ['you took 27 damage'],
      97: ['you took 12 damage'], 98: ['you killed a shotgun guy'], 99: ['you took 15 damage'], 101: ['you killed an imp'],
      115: ['you got the blue key'], 130: ['a demon noticed you'], 131: ['you took 9 damage'], 133: ['you hit a demon'],
      134: ['you hit a demon'], 135: ['you killed a demon'], 150: ['you picked up armour'], 165: ['a door opened']}
TALK = {40: "you're awfully quiet", 105: 'that was close', 140: 'do you even like me?', 170: 'what do you think of my aim?'}
WHO = {9: (1, 'zombieman', 300), 30: (2, 'zombieman', 260), 34: (1, 'zombieman', 150), 37: None, 70: (1, 'imp', 120),
       75: None, 95: (2, 'shotgun guy', 200), 99: (1, 'imp', 90), 102: None, 130: (1, 'demon', 80), 136: None}


def state(t, p):
    who = None
    for k in sorted(WHO):
        if k <= t: who = WHO[k]
    after = 'No monster is after you right now.' if who is None else \
        f'After you: {who[0]} {cm.plural(who[1]) if who[0] > 1 else who[1]} (nearest {who[2]} away).'
    return (f"Level E1M1, {cm.clock(t)} in. Health {p['hp']}%, armour {p['ap']}%. Weapon: {p['w']} "
            f"({p['am']} bullets, {p['sh']} shells).{' Keys: blue.' if p['kb'] else ''} Kills {p['k']} of 29, secrets {p['s']} of 3.\n{after}")


def story_setup():
    """story style: E1M1's real areas, named by Qwen (cached), and a route through them for the session."""
    import story as sty, areas as ar
    argv = sys.argv; sys.argv = argv[:1] + ['160', '100', '24']
    import attn_full as af
    sys.argv = argv
    R = ar.areas(af.mp, af.ml, af.lv); A = R['areas']; nm = sty.area_names(brain, A, af.MAP)
    big = lambda f: max((a for a in A if f(a) and not a['kind']), key=lambda a: a['size'])['id']
    start = next(a['id'] for a in A if 'the start' in a['holds']); water = big(lambda a: a['liquid'] == 'fwater')
    yard = big(lambda a: a['liquid'] == 'nukage' and a['sky']); secret = next(a['id'] for a in A if a['kind'] == 'a secret spot')
    key = next(a['id'] for a in A if 'the blue key' in a['holds']); hall = big(lambda a: not a['sky'] and not a['liquid'] and a['id'] not in (start, key))
    route = {0: start, 25: water, 58: secret, 63: yard, 85: hall, 112: key, 125: yard, 150: start}
    return sty, nm, sty.level_brief(A, nm, af.MAP), route


ST = None
for vn in names:
    cfg = dict(base); cfg.update(V.get(V[vn].get("base", ""), {})); cfg.update(V[vn]); random.seed(0); torch.manual_seed(0)
    out = []
    def on_text(kind, t):
        if kind == 'you': out.append(f'        > {t}')
    com = cm.Commentator('exp/qwen.toml', on_text, 'logs/qwen_lab.log', log=lambda m: None, cfg=cfg, brain=brain)
    com.last_line = com.prev_look = -1.0
    if cfg.get('style') == 'story':
        if ST is None: ST = story_setup()
        sty, nm, brief, route = ST; com.brief = brief; com.story_t = 0.0; com.turn_t = -1.0
        lab = dict(area=None, since=0.0, visits={}, still=0.0, log=[], shots=0, hits=0, t=0.0)
        def where(t):
            a = None
            for k in sorted(route):
                if k <= t: a = route[k]
            return a
        def scene(new, old, lab=lab):
            t = lab['t']; who = None
            for k in sorted(WHO):
                if k <= t: who = WHO[k]
            seen = [] if who is None else [(who[1], who[2], 'front')] * who[0]
            w = 'the ' + p['w']; ammo = f"{p['am']} bullets" if p['w'] == 'pistol' else f"{p['sh']} shells"
            return sty.scene_words(nm.get(lab['area'], 'somewhere'), lab['visits'].get(lab['area'], 0), t - lab['since'],
                                   lab['still'], seen, p['hp'], p['ap'], w, ammo, ['blue'] if p['kb'] else [], new, old)
        com.scene_src = scene
        com.story_src = lambda lab=lab: (lab['log'], sty.profile_words(lab['shots'], lab['hits'], p['k'], 29, 0, p['s'], 3, lab['t']))
        out_story = lambda t_: out.append(f'        (story: {com.story})') if com.story else None
    p = dict(hp=100, ap=0, w='pistol', am=50, sh=0, kb=0, k=0, s=0); events = []; lines = 0; looks = 0
    print(f'==== {vn}: {cfg.get("style", "chat")} style, pass bias {cfg.get("pass_bias", 0)}, temperature {cfg.get("temperature")}', flush=True)
    for t in range(1, 181):
        for e in EV.get(t, []):
            events.append((t - 0.5, e, t - 0.5))
            if 'damage' in e: p['hp'] = max(1, p['hp'] - int(e.split()[2]))
            if 'killed' in e: p['k'] += 1
            if 'health' in e: p['hp'] = min(100, p['hp'] + 25)
            if 'armour' in e: p['ap'] = min(100, p['ap'] + 100)
            if 'ammo' in e: p['am'] += 10
            if 'shotgun!' in e: p['sh'] = 8
            if 'switched' in e: p['w'] = 'shotgun'
            if 'secret' in e: p['s'] += 1
            if 'blue key' in e: p['kb'] = 1
            out.append(f'[{cm.clock(t)}] {e}')
        if t % 2 and p['w'] == 'pistol' and any('hit' in e or 'killed' in e for e in EV.get(t, [])): p['am'] = max(0, p['am'] - 3)
        if cfg.get('style') == 'story':
            lab['t'] = float(t); a = where(t)
            if a != lab['area']:
                if lab['area'] is not None: lab['visits'][lab['area']] = lab['visits'].get(lab['area'], 0) + 1
                lab['area'], lab['since'] = a, float(t); lab['log'].append(f'[{cm.clock(t)}] went into {nm.get(a)}')
                out.append(f'[{cm.clock(t)}] (into {nm.get(a)})')
            lab['still'] = float(t - 160) if 160 <= t <= 178 else 0.0
            for e in EV.get(t, []):
                lab['log'].append(f'[{cm.clock(t)}] {e}'); lab['hits'] += ('hit' in e or 'killed' in e)
                lab['shots'] += 2 if ('hit' in e or 'killed' in e) else 0
            old_story = com.story
        owner = [TALK[t]] if t in TALK else []
        if owner: out.append(f'        > {owner[0]}')
        if not owner and t - com.last_line < cfg.get('min_gap', 3.0): continue
        looks += 1
        line = com.step(state(t, p), events[-8:], float(t), owner, float(t))
        if cfg.get('style') == 'story' and com.story != old_story: out_story(t)
        if line: lines += 1; out.append(f'        {cfg.get("name", "Qwen").upper()}: {line}')
    print('\n'.join(out))
    if cfg.get('style') == 'story': print('---- the level as it saw it:\n' + com.brief)
    a = [st for st in com.stats]
    print(f'---- {vn}: {lines} lines in {looks} looks; a look {sorted(x[1] for x in a)[len(a) // 2]:.0f} ms, {a[-1][0]} tokens fresh at the end\n', flush=True)
print('DONE')
