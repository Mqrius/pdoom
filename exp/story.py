"""The commentator's context as a story (style 'story'; NOTES 'Qwen: context as a story'). Three layers, by how often
they change: the level (named areas: areas.py, named once per map by Qwen and cached), the story so far (written by
Qwen itself every so often, with a few numbers about the player), both in the cached part of the prompt; and the
scene now (a few sentences of narration: where you are, what is in sight, what you are doing, what just happened),
each look. The formatting is pure functions of plain values, so the prompt lab can script a session through them;
Tracker keeps the game-side bookkeeping (phase 0: host-side, like commentator.Facts)."""
import os, json, time, numpy as np

CACHE = '.cache'


def distance_words(d):
    return 'right on top of you' if d < 128 else 'close' if d < 400 else 'across the room' if d < 1000 else 'far off'


def scene_words(area, been, secs_here, still, seen, hp, ap, weapon, ammo, keys, new, old):
    """area: its name; been: times here before; secs_here: seconds in it; still: seconds standing still (0: moving);
    seen: [(kind, distance, 'front' | 'side' | 'behind')] monsters with sight of you; new / old: event texts (new since
    the last look; earlier ones still fresh)."""
    w = [f"You are in {area}" + ('' if not been else ', again' if been == 1 else f', for the {been + 1}th time') +
         (f', {int(secs_here)} seconds now' if secs_here >= 20 else '') + '.']
    if still >= 4: w.append(f'You have been standing still for {int(still)} seconds.')
    if seen:
        grp = {}
        for k, d, side in seen: grp.setdefault((k, side), []).append(d)
        parts = []
        for (k, side), ds in grp.items():
            n = len(ds); nm = k if n == 1 else f'{n} {k}s' if not k.endswith('man') else f'{n} {k[:-3]}men'
            where = {'front': 'in front of you', 'side': 'to your side', 'behind': 'behind you'}[side]
            parts.append(f"{'a ' + nm if n == 1 else nm} {where}, {distance_words(min(ds))}")
        w.append('In sight: ' + '; '.join(parts) + '.')
    else: w.append('No monster has sight of you.')
    w.append(f"Health {int(hp)}%{f', armour {int(ap)}%' if ap else ''}, {weapon}{f' ({ammo})' if ammo else ''}"
             f"{', carrying the ' + ' and '.join(keys) + ' key' + ('s' if len(keys) > 1 else '') if keys else ''}.")
    if new: w.append('Just now: ' + '; '.join(new) + '.')
    if old: w.append('A moment ago: ' + '; '.join(old) + '.')
    return ' '.join(w)


def third_person(text, who):
    """A scene told about someone else (owner, 2026-11-07: in a user message "you" means the assistant, so "You are in
    the healing chamber, health 118%" told Qwen that it was there): "you" -> who ("the user", "the player"). Only
    the scene's line; the lines that address Qwen ("You said lately", "... says to you now") stay."""
    import re
    if not who or who == 'you': return text
    W = who[0].upper() + who[1:]
    first, nl, rest = text.partition('\n')
    for a, b in ((r'\bYou are\b', f'{W} is'), (r'\byou are\b', f'{who} is'), (r'\bYou have\b', f'{W} has'),
                 (r'\byou have\b', f'{who} has'), (r'\bYour\b', f"{W}'s"), (r'\byour\b', f"{who}'s"),
                 (r'\bYou\b', W), (r'\byou\b', who)):
        first = re.sub(a, b, first)
    first = re.sub(r'(^|\. )Health ', lambda m: f"{m.group(1)}{W}'s health: ", first)
    rest = rest.replace('The player says to you now', f'{W} says to you now')
    return first + nl + rest


def merge_events(ev):
    """Repeated events once, with a count ("you picked up armour (x3)"), in order of first appearance."""
    n = {}
    for e in ev: n[e] = n.get(e, 0) + 1
    return [e if c == 1 else f'{e} (x{c})' for e, c in n.items()]


def profile_words(shots, hits, kills, total, deaths, secrets, nsec, secs):
    acc = f'{int(round(100 * hits / shots))}% of {shots} shots hit' if shots >= 5 else 'barely a shot fired yet'
    return (f"{int(secs // 60)} minutes in. {kills} of {total} monsters dead, {acc}, "
            f"{'no deaths' if not deaths else f'died {deaths} time' + ('s' if deaths > 1 else '')}, "
            f"{secrets} of {nsec} secrets found.")


# ---- the level: areas named once per map
def area_names(brain, A, map_name, log=print):
    """{area id: name} for the areas worth naming, from Qwen (cached in .cache/areas_<MAP>.json); doors, lifts and
    secret spots are named after what they join."""
    import areas as ar
    path = os.path.join(CACHE, f'areas_{map_name}.json')
    if os.path.isfile(path): return {int(k): v for k, v in json.load(open(path)).items()}
    rooms = [a for a in A if not a['kind'] and (len(a['sectors']) > 1 or a['holds'])]
    ask = '\n'.join(f"Area {a['id']}: {ar.describe(a)}" for a in rooms)
    msgs = [dict(role='system', content='You name places in a Doom level for a sports-style commentator.'),
            dict(role='user', content='Give each area of this Doom level a short, vivid name of 2 to 4 words that a '
                 'player would use, starting with "the" (like "the nukage yard" or "the crate room"). Every name must '
                 'be different. One line for every area, in the same order, as "Area <number>: <name>", nothing '
                 'else.\n\n' + ask)]
    txt = brain.write(msgs, max_tokens=24 * len(rooms) + 40, temperature=0.4, why='naming the areas')
    os.makedirs('logs', exist_ok=True)
    open(os.path.join('logs', f'areas_{map_name}_raw.txt'), 'w', encoding='utf-8').write(ask + '\n----\n' + txt)
    import re
    names, order = {}, []
    for ln in txt.splitlines():                                # "12: the crate room", "- 12 - The Crate Room", "**12**: ..."
        ln = ln.strip()
        m = re.match(r'\W*(?:area\s*)?(\d+)\W+(.+)$', ln, re.I)
        if m: v, k = m.group(2), int(m.group(1))
        elif ':' in ln: v, k = ln.split(':', 1)[1], None       # ("id: the crate room": it copied the label; in order)
        else: continue
        v = v.strip().strip('."*').lower(); v = v if v.startswith('the ') else 'the ' + v
        if k is None: order.append(v)
        else: names[k] = v
    for a, v in zip([a for a in rooms if a['id'] not in names], order): names[a['id']] = v
    seen_ = {}                                                 # (two "the empty room"s: the second is "the other ...")
    for a in rooms:
        v = names.get(a['id'])
        if v is None: continue
        if v in seen_: names[a['id']] = v.replace('the ', 'the other ', 1) if seen_[v] == 1 else f'{v} {seen_[v] + 1}'
        seen_[v] = seen_.get(v, 0) + 1
    for a in rooms:
        names.setdefault(a['id'], ('the outdoor yard' if a['sky'] else 'a room') + f" #{a['id']}")
    room_ids = {a['id'] for a in rooms}
    for a in A:                                                # landmarks: after the rooms they join
        if a['id'] in names: continue
        nb = [names[b] for b in a['near'] if b in room_ids][:2]   # (named after rooms only)
        k = a['kind'] or ('a passage' if len(a['sectors']) == 1 else 'a corner')
        names[a['id']] = (k.replace('a ', 'the ', 1) if k.startswith('a ') else k) + (f" between {nb[0]} and {nb[1]}" if len(nb) == 2 else f" by {nb[0]}" if nb else '')
    os.makedirs(CACHE, exist_ok=True); json.dump(names, open(path, 'w'), indent=1)
    log(f'story: named {len(rooms)} areas of {map_name} -> {path}')
    return names


def level_brief(A, names, map_name):
    import areas as ar
    rooms = [a for a in A if not a['kind'] and (len(a['sectors']) > 1 or a['holds'])]
    lines = [f"{map_name}: the level, area by area."]
    for a in rooms:
        nb = sorted({names[b] for b in a['near'] if b in names and b != a['id']})[:4]
        lines.append(f"- {names[a['id']]}: {ar.describe(a)}" + (f"; leads to {', '.join(nb)}" if nb else '') + '.')
    return '\n'.join(lines)


def story_messages(cfg, brief, story, log_lines, profile):
    """The request for a new story so far: the old one, what happened since (the log), the numbers."""
    name = cfg.get('name', 'Qwen')
    sysm = cfg['prompt'].replace('{name}', name)
    u = (f"Your private notes on the marine playing you. So far:\n{story or '(nothing yet: the marine just arrived)'}\n\n"
         f"The game's log since then:\n" + '\n'.join(log_lines[-30:]) + f"\n\nThe numbers: {profile}\n\n"
         "Rewrite your notes: at most three short sentences about the marine (call them 'the marine'), past tense, "
         "only what the log and the numbers say (no invented monsters or items), keeping what matters most: deaths, "
         "close calls, habits, where things happened. Only the notes.")
    return [dict(role='system', content=sysm + '\n\n' + brief), dict(role='user', content=u)]


class Tracker:
    """Game-side bookkeeping for the scene and the profile (phase 0, host-side): the player's area by sector, visits,
    time standing still, shots and hits, deaths; the monsters with sight of the player and where they stand."""
    def __init__(s, sector_area, names):
        s.sa, s.names = sector_area, names
        s.area = None; s.since = time.time(); s.visits = {}; s.still_since = time.time(); s.last_xy = None
        s.shots = s.hits = s.deaths = 0; s.t0 = time.time(); s.log = []; s.last_hp = None; s.seen = []

    def update(s, p, xy, ang, mons, sounds, events_new):
        now = time.time()
        a = s.sa[int(round(p.get('psid', 0)))] if 'psid' in p else None
        if a != s.area:
            if s.area is not None: s.visits[s.area] = s.visits.get(s.area, 0) + 1
            s.area, s.since = a, now
            if a is not None: s.log.append(f"[{s.clock()}] went into {s.names.get(a, 'somewhere')}")
        if s.last_xy is None or np.hypot(xy[0] - s.last_xy[0], xy[1] - s.last_xy[1]) > 1.0: s.still_since = now
        s.last_xy = xy
        s.shots += sum(1 for n in sounds if n in ('pistol', 'shotgn'))
        for e in events_new:
            gun = int(round(p.get('wpn', 1))) in (1, 2)          # (accuracy is about the guns: shots are their sounds)
            if gun and (e.startswith('you hit') or e.startswith('you killed')): s.hits += 1
            if e == 'you died': s.deaths += 1
            s.log.append(f'[{s.clock()}] {e}')
        del s.log[:-80]
        s.seen = []
        for kind, mx, my in mons:                              # (monsters alive and with sight of the player)
            dx, dy = mx - xy[0], my - xy[1]; d = float(np.hypot(dx, dy)) + 1e-6
            c_ = (dx * np.cos(ang) + dy * np.sin(ang)) / d
            s.seen.append((kind, d, 'front' if c_ > 0.7 else 'behind' if c_ < -0.5 else 'side'))

    def clock(s):
        t = time.time() - s.t0; return f'{int(t // 60)}:{int(t % 60):02d}'

    def scene(s, p, weapon, ammo, keys, new, old):
        now = time.time()
        return scene_words(s.names.get(s.area, 'somewhere'), s.visits.get(s.area, 0), now - s.since,
                           now - s.still_since if now - s.still_since >= 4 else 0, s.seen, p.get('hp', 0),
                           p.get('ap', 0), weapon, ammo, keys, new, old)
