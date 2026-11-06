"""Qwen alone (no game): qwen_bench.py [pass_token] [bias]. Loads exp/qwen.toml's model in fp16 (commentator.Brain,
the same looks as in the game) and plays it a scripted run: calm stretches, a fight, low health, a kill, a secret,
the player talking. Prints each look's pass or line, log10 p('-') and log10 p(end of turn) before the bias, and the
timings (a look: its question prefilled on the cached system prompt; a token while speaking). pass_token '-' or
'end' and bias override qwen.toml's; its drift and minimum gap apply as in the game. -> DONE"""
import sys, torch
sys.path.insert(0, '.'); sys.path.insert(0, 'exp')
import commentator as cm
cfg = cm.load_cfg('exp/qwen.toml')
if len(sys.argv) > 1: cfg['pass_token'] = sys.argv[1]
bias = float(sys.argv[2]) if len(sys.argv) > 2 else cfg.get('pass_bias', 0.0)
brain = cm.Brain(cfg)
CALM = 'No monster is after you right now.'
# (second, who is after you, what just happened, the player's line)
script = [(2, CALM, [], None), (4, CALM, [], None), (6, CALM, ['a door opened'], None), (8, CALM, [], None), (10, CALM, [], None),
          (12, 'After you: 2 zombiemen (nearest 300 away).', ['a zombieman noticed you'], None),
          (13, 'After you: 2 zombiemen (nearest 250 away).', ['you took 9 damage'], None),
          (14, 'After you: 2 zombiemen (nearest 230 away).', ['you hit a zombieman'], None),
          (15, 'After you: 1 zombieman (nearest 200 away).', ['you killed a zombieman'], None),
          (17, CALM, ['you killed a zombieman'], None), (19, CALM, [], None), (21, CALM, [], None), (23, CALM, [], None),
          (25, CALM, ['you picked up ammo'], None), (27, CALM, [], None),
          (29, 'After you: 1 imp (nearest 120 away).', ['an imp noticed you', 'you took 24 damage'], None),
          (30, 'After you: 1 imp (nearest 120 away).', [], "shut up, I know what I'm doing"),
          (32, 'After you: 1 imp (nearest 90 away).', ['you took 20 damage'], None),
          (34, CALM, ['you killed an imp'], None), (36, CALM, [], None), (38, CALM, ['you found a secret!'], None),
          (40, CALM, [], None), (42, CALM, [], None), (44, CALM, ['you picked up health'], None), (46, CALM, [], None),
          (48, CALM, [], 'what do you even want from me?'), (50, CALM, [], None), (52, CALM, [], None), (55, CALM, [], None)]
def state(t):
    hp = 100 if t < 13 else 91 if t < 29 else 67 if t < 32 else 47 if t < 44 else 72
    k = 0 if t < 15 else 1 if t < 17 else 2 if t < 34 else 3
    return (f'Level E1M1, 0:{t:02d} in. Health {hp}%, armour 0%. Weapon: pistol ({max(10, 50 - t // 2)} bullets, 0 shells). '
            f'Kills {k} of 29, secrets {int(t >= 38)} of 3.')
print(f"pass token {cfg.get('pass_token', '-')!r}, bias {bias:+.1f}, drift {cfg.get('drift', 0)}/s, repeat penalty {cfg.get('repeat_penalty', 0)}")
said, events, last, last_look = [], [], 0.0, 0.0; lines = 0; ms = []
for t, who, new, owner in script:
    events += [(t - 0.5, e) for e in new]
    if owner is None and t - last < cfg.get('min_gap', 3.0): print(f'[{t:3d}s] (minimum gap)'); continue
    user = cm.user_text(state(t) + '\n' + who, events[-8:], said[-cfg.get('history', 6):], [owner] if owner else [], t, last_look)
    adj = bias - cfg.get('drift', 0.0) * (t - last) - cfg.get('news_bonus', 0.0) * any(e[0] > last_look for e in events)
    last_look = t
    line, st = brain.look(cfg, user, adj, answer=owner is not None, avoid=[a for _, w, a in said if w == 'me']); ms.append(st[1])
    if owner: said.append((t, 'you', owner))
    head = f'[{t:3d}s] {"+".join(new) or "-":28s} look {st[0]} tokens {st[1]:4.0f} ms, log p(-) {st[2]:5.1f} log p(end) {st[3]:5.1f} (bias {adj:+.1f})'
    if line is None: print(head + ' | pass', flush=True); continue
    said.append((t, 'me', line)); last = t; lines += 1
    print(head + f' | {st[4]} tokens at {st[5]:.0f} ms' + (f'  [you: {owner}]' if owner else '') + f'\n        {line}', flush=True)
print(f'{lines} lines in {len(script)} moments; a look {sorted(ms)[len(ms) // 2]:.0f} ms (median); peak {torch.cuda.max_memory_allocated() / 1e9:.2f} GB')
print('DONE')
