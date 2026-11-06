"""Qwen commenting on the game, phase 0 (NOTES 'Qwen integration: the plan'): the real Qwen3.5 beside the network,
in its own thread and CUDA stream (a slow token never holds up a frame). The host formats the game's facts as text
for now (Facts: phase 1 moves this into the network as word slots).

Turns (the owner's design): Qwen always has one. At each look it reads the dashboard (the game now plus a short
rolling list of what just happened) and either says a line or emits the pass token ('-'); a pass is computed and
thrown away. Chattiness: a bias on the pass token's logit, minus a drift per second of silence; a minimum gap after a
line. A line from the owner always gets an answer. Knobs: exp/qwen.toml, re-read whenever it changes.
Its text streams to on_text(kind, s): kind 'tok' (a piece of a line), 'end' (the line is done), 'pass', 'you' (the
owner's line), 'info'. Every look, line and knob change is logged (logs/qwen_<stamp>.log)."""
import os, sys, time, copy, threading, tomllib
from collections import deque
import numpy as np, torch
af = th = None                                                # (the game's modules: imported by Facts, so Brain runs alone)

WEAPON = ['fist', 'pistol', 'shotgun', 'chainsaw']


def load_cfg(path):
    with open(path, 'rb') as f: return tomllib.load(f)


class Facts:
    """The game as words (host-side, phase 0): read the player's and the monsters' state each tic, diff it into
    events, and write the dashboard text."""
    def __init__(s, c, x, pl, mrows, names):
        global af, th
        import attn_full as af, thinker as th
        s.c, s.pl, s.mrows = c, pl, mrows
        kinds = [o['mon'] for o in af.tex_data()[3] if 'mon' in o]          # (the movers' rows, in order)
        s.kind = kinds[:len(mrows)]
        s.real = [k != th.BALL for k in s.kind]
        s.name = lambda k: names.get(str(k), 'monster')
        s.pk = [k for k in ('hp', 'ap', 'am', 'sh', 'wpn', 'wsg', 'wcs', 'kb', 'ky', 'kr', 'pstr', 'kcnt', 'scnt') if k in c.inputs]
        s.pidx = torch.tensor([c.inputs[k] for k in s.pk], device=x.device)
        s.mk = [k for k in ('mhp', 'msee', 'ax', 'ay') if k in c.inputs]
        s.midx = torch.tensor([c.inputs[k] for k in s.mk], device=x.device)
        s.nsec = sum(1 for S in af.mp['S'] if S.get('special', 0) == 9)
        s.prev = None; s.mprev = None; s.tic = 0; s.events = deque(maxlen=8); s.ver = 0

    def _event(s, kind, text, merge=None):
        t = time.time()                                      # (wall time: the ages Qwen is told are its own seconds)
        if merge is not None and s.events and s.events[-1][1] == kind and t - s.events[-1][0] < 1.5:
            t0, _, n, _ = s.events[-1]; n += merge; s.events[-1] = (t, kind, n, text.format(n))
        else: s.events.append((t, kind, merge, text.format(merge) if merge is not None else text))
        s.ver += 1

    def update(s, x, sounds=()):
        s.tic += 1
        p = dict(zip(s.pk, x[s.pl, s.pidx].tolist()))
        m = x[s.mrows][:, s.midx].cpu().numpy() if len(s.mrows) else np.zeros((0, len(s.mk)))
        M = {k: m[:, i] for i, k in enumerate(s.mk)}
        q, mq = s.prev, s.mprev
        if q is not None:
            if p['hp'] < q['hp']:
                if p['hp'] <= 0: s._event('died', 'you died')
                else: s._event('hurt', 'you took {} damage', merge=int(round(q['hp'] - p['hp'])))
            elif p['hp'] > q['hp']: s._event('heal', 'you picked up health')
            if p.get('ap', 0) > q.get('ap', 0): s._event('armour', 'you picked up armour')
            if p.get('am', 0) + p.get('sh', 0) > q.get('am', 0) + q.get('sh', 0) and p['hp'] > 0: s._event('ammo', 'you picked up ammo')
            for k_, w_ in (('wsg', 'the shotgun'), ('wcs', 'the chainsaw')):
                if p.get(k_, 0) > q.get(k_, 0): s._event(k_, 'you found ' + w_ + '!')
            for k_, w_ in (('kb', 'blue'), ('ky', 'yellow'), ('kr', 'red')):
                if p.get(k_, 0) > q.get(k_, 0): s._event(k_, f'you got the {w_} key')
            if p.get('pstr', 0) > q.get('pstr', 0) + 1: s._event('berserk', 'you took a berserk pack: your fists are deadly')
            if p.get('scnt', 0) > q.get('scnt', 0): s._event('secret', 'you found a secret!')
            if p.get('wpn') != q.get('wpn'): s._event('wpn', f'you switched to the {WEAPON[int(round(p["wpn"]))]}')
            for j in range(len(s.kind)):
                if not s.real[j] or 'mhp' not in M: continue
                n = s.name(s.kind[j])
                if mq['mhp'][j] > 0 >= M['mhp'][j]: s._event('kill', f'you killed a {n}')
                elif M['mhp'][j] < mq['mhp'][j]: s._event('hit' + n, f'you hit a {n}')
                if 'msee' in M and M['msee'][j] > 0.5 >= mq['msee'][j] and M['mhp'][j] > 0: s._event('woke' + n, f'a {n} noticed you')
        for nm in sounds:
            if nm in ('doropn', 'bdopn'): s._event('door', 'a door opened')
            elif nm == 'pstart': s._event('lift', 'a lift started moving')
            elif nm == 'telept': s._event('tele', 'you teleported')
        s.prev, s.mprev = p, M
        s.p, s.M = p, M
        s.c_px = float(x[s.pl, s.c.inputs['px']]) * af.SC; s.c_py = float(x[s.pl, s.c.inputs['py']]) * af.SC

    def dashboard(s):
        """-> (the state as text, the recent events [(wall time, text)])."""
        p, M = s.p, s.M; t = s.tic / 35.0
        w = WEAPON[int(round(p.get('wpn', 1)))]
        ammo = f"{int(p.get('am', 0))} bullets, {int(p.get('sh', 0))} shells"
        keys = [c_ for k_, c_ in (('kb', 'blue'), ('ky', 'yellow'), ('kr', 'red')) if p.get(k_, 0) > 0.5]
        tot = sum(s.real)
        lines = [f"Level {af.MAP}, {int(t // 60)}:{int(t % 60):02d} in. Health {int(p['hp'])}%, armour {int(p.get('ap', 0))}%. "
                 f"Weapon: {w} ({ammo}).{' Keys: ' + ', '.join(keys) + '.' if keys else ''} "
                 f"Kills {int(p.get('kcnt', 0))} of {tot}" + (f", secrets {int(p.get('scnt', 0))} of {s.nsec}." if s.nsec else '.')]
        if 'mhp' in M and len(M['mhp']):
            px, py = float(s.c_px), float(s.c_py)
            hunt = {}
            for j in range(len(s.kind)):
                if not s.real[j] or M['mhp'][j] <= 0 or 'msee' not in M or M['msee'][j] < 0.5: continue
                d = np.hypot(M['ax'][j] * af.SC - px, M['ay'][j] * af.SC - py); n = s.name(s.kind[j])
                hunt.setdefault(n, []).append(d)
            if hunt:
                lines.append('After you: ' + ', '.join(f"{len(v)} {plural(n) if len(v) > 1 else n} (nearest {int(min(v))} away)" for n, v in hunt.items()) + '.')
            else: lines.append('No monster is after you right now.')
        return '\n'.join(lines), [(e[0], e[3]) for e in s.events]


def plural(n): return n[:-3] + 'men' if n.endswith('man') else n + 's'


def user_text(state, events, said, owner, now, last_look):
    """One look's question: the game now; what is NEW since its last look, apart from what it already saw (so it
    reacts to news, not to the same kill for ten seconds); what it said lately (quoted, not as past turns: a history
    of turns that all speak teaches it to always speak); what the player says."""
    t = 'GAME NOW:\n' + state
    new = [e for e in events if e[0] > last_look]; old = [e for e in events if e[0] <= last_look and now - e[0] < 15.0]
    t += ('\nNEW since your last look: ' + '; '.join(e[1] for e in new) + '.') if new else \
         f'\nNothing new since your last look ({max(0, int(now - last_look))}s ago).'
    if old: t += '\nEarlier (already seen): ' + '; '.join(f'{e[1]} ({int(now - e[0])}s ago)' for e in reversed(old[-4:])) + '.'
    if said: t += '\nYou said lately (oldest first; never repeat these): ' + '; '.join(
        (f'the player said "{a}"' if who == 'you' else f'"{a}"') + f' ({int(now - t_)}s ago)' for t_, who, a in said)
    else: t += '\nYou have said nothing yet.'
    return t + ''.join(f'\nThe player says to you now: "{o}"' for o in owner)


class Brain:
    """The model and one look: the system prompt's cache (kept until the prompt changes) plus this look's question;
    the first token is a pass or the start of a line."""
    def __init__(s, cfg, log=print):
        from transformers import AutoTokenizer, AutoModelForCausalLM
        t0 = time.time(); mid = cfg.get('model', 'Qwen/Qwen3.5-4B')
        s.tok = AutoTokenizer.from_pretrained(mid)
        s.model = AutoModelForCausalLM.from_pretrained(mid, dtype=torch.float16).cuda().eval()
        s.pass_id = s.tok.encode('-', add_special_tokens=False)[0]
        s.ims, s.user_id = s.tok.convert_tokens_to_ids('<|im_start|>'), s.tok.encode('user', add_special_tokens=False)[0]
        s.end_ids = sorted({s.tok.convert_tokens_to_ids(t) for t in ('<|im_end|>', '<|endoftext|>')} - {None})
        s.pids = s.pcache = None; s.prompt = None
        log(f'qwen: {mid} loaded in {time.time() - t0:.0f} s, {torch.cuda.memory_allocated() / 1e9:.1f} GB on the GPU so far')

    def _ids(s, msgs):
        return s.tok.apply_chat_template(msgs, add_generation_prompt=True, enable_thinking=False, tokenize=True,
                                         return_tensors='pt', return_dict=True)['input_ids'].cuda()

    def _sample(s, lg, T):
        if T <= 0: return int(torch.argmax(lg))
        return int(torch.multinomial(torch.softmax(lg / T, -1), 1))

    @torch.inference_mode()
    def look(s, cfg, user, pass_adj=0.0, answer=False, on_tok=None, avoid=()):
        """-> (line or None, stats: new tokens, look ms, log10 p('-') and log10 p(end of turn) before the bias, line
        tokens, ms a token). avoid: its recent lines (their tokens get cfg's repeat_penalty off their logits)."""
        prompt = cfg['prompt'].replace('{name}', cfg.get('name', 'Qwen'))
        t0 = time.perf_counter()
        full = s._ids([dict(role='system', content=prompt), dict(role='user', content=user)])
        f = full[0].tolist(); n = max(i for i in range(len(f) - 1) if f[i] == s.ims and f[i + 1] == s.user_id)
        if s.prompt != prompt or s.pids is None or not torch.equal(full[0, :n], s.pids[0]):
            s.pids = full[:, :n]; s.pcache = s.model(s.pids, use_cache=True).past_key_values; s.prompt = prompt
        cache = copy.deepcopy(s.pcache)
        out = s.model(full[:, n:], past_key_values=cache, use_cache=True); cache = out.past_key_values
        rp = cfg.get('repeat_penalty', 0.0)
        av = sorted({t_ for a in avoid for t_ in s.tok.encode(a, add_special_tokens=False)} - {s.pass_id} - set(s.end_ids))
        lg = out.logits[0, -1].float(); lp = torch.log_softmax(lg, -1) / np.log(10.0)
        p_dash, p_end = float(lp[s.pass_id]), float(torch.logsumexp(lp[s.end_ids] * np.log(10.0), 0) / np.log(10.0))
        if av and rp: lg[av] -= rp
        # the pass: '-' (the prompt asks for it) or the end of the turn (an empty reply; no instruction needed)
        if cfg.get('pass_token', '-') == 'end': lg[s.end_ids] += pass_adj
        else: lg[s.pass_id] += pass_adj
        if answer: lg[s.pass_id] = -1e9; lg[s.end_ids] = -1e9      # (the player spoke: it answers)
        T = cfg.get('temperature', 0.8); tk = s._sample(lg, T)
        torch.cuda.current_stream().synchronize(); t1 = time.perf_counter()
        if tk == s.pass_id or tk in s.end_ids: return None, (full.shape[1] - n, 1000 * (t1 - t0), p_dash, p_end, 0, 0.0)
        toks, shown = [tk], ''
        for _ in range(cfg.get('max_tokens', 40)):
            txt = s.tok.decode(toks, skip_special_tokens=True)
            if on_tok and len(txt) > len(shown) and not txt.endswith('�'): on_tok(txt[len(shown):]); shown = txt
            out = s.model(torch.tensor([[tk]], device='cuda'), past_key_values=cache, use_cache=True); cache = out.past_key_values
            lg = out.logits[0, -1].float()
            if av and rp: lg[av] -= rp
            tk = s._sample(lg, T)
            if tk in s.end_ids: break
            toks.append(tk)
        t2 = time.perf_counter(); line = s.tok.decode(toks, skip_special_tokens=True).strip()
        if on_tok and len(line) > len(shown.strip()): on_tok(line[len(shown.strip()):])
        return line, (full.shape[1] - n, 1000 * (t1 - t0), p_dash, p_end, len(toks), 1000 * (t2 - t1) / len(toks))


class Commentator:
    def __init__(s, cfg_path, on_text, logpath, log=print):
        s.path, s.on_text, s.logf, s.plog = cfg_path, on_text, open(logpath, 'a', encoding='utf-8', buffering=1), log
        s.mt = os.path.getmtime(cfg_path); s.cfg = load_cfg(cfg_path); s.bias_adj = 0.0
        s.dash, s.events, s.ver, s.owner = None, [], 0, []
        s.lock = threading.Lock(); s.said = deque(maxlen=s.cfg.get('history', 6))
        s.last_line = time.time(); s.ready = False; s.running = True; s.stats = []
        s.thread = threading.Thread(target=s._run, daemon=True); s.thread.start()

    def _w(s, msg): s.logf.write(f'{time.strftime("%H:%M:%S")} {msg}\n')

    # ---- called from the game's thread
    def look_at(s, state, events, ver):
        with s.lock: s.dash, s.events, s.ver = state, list(events), ver

    def say(s, text):
        with s.lock: s.owner.append(text)
        s._w(f'YOU: {text}'); s.on_text('you', text)

    def nudge(s, d):
        s.bias_adj += d; s._w(f'pass bias {s.cfg["pass_bias"] + s.bias_adj:+.1f} (hotkey)')
        s.on_text('info', f'pass bias {s.cfg["pass_bias"] + s.bias_adj:+.1f} ({"quieter" if d > 0 else "chattier"})')

    def stop(s): s.running = False

    # ---- its own thread
    def _knobs(s):
        try:
            mt = os.path.getmtime(s.path)
            if mt == s.mt: return
            s.mt = mt; old = s.cfg; s.cfg = load_cfg(s.path)
        except (OSError, tomllib.TOMLDecodeError) as e:
            s.on_text('info', f'qwen.toml: {e}'); return
        ch = {k: v for k, v in s.cfg.items() if old.get(k) != v}
        s._w(f'qwen.toml changed: {ch}')
        s.on_text('info', 'knobs: ' + ', '.join(f'{k}={v}' for k, v in ch.items() if k != 'prompt') + (' new prompt' if 'prompt' in ch else ''))
        s.said = deque(s.said, maxlen=s.cfg.get('history', 6))

    def _run(s):
        try:
            s.brain = Brain(s.cfg, s.plog)
        except Exception as e:
            s.plog(f'qwen: could not load ({type(e).__name__}: {e})'); s.on_text('info', f'Qwen failed to load: {e}'); return
        s.ready = True; s.on_text('info', f"{s.cfg.get('name', 'Qwen')} is watching.")
        stream = torch.cuda.Stream(); seen, last_look = -1, time.time()
        with torch.cuda.stream(stream):
            while s.running:
                if len(s.stats) >= 20: s._report()
                s._knobs()
                with s.lock: dash, events, ver, owner = s.dash, s.events, s.ver, list(s.owner); s.owner.clear()
                now = time.time(); C = s.cfg
                if dash is None or (not owner and ver == seen and now - last_look < C.get('look_every', 0.7)) or \
                   (not owner and now - s.last_line < C.get('min_gap', 3.0)):
                    time.sleep(0.01); continue
                user = user_text(dash, events, list(s.said), owner, now, last_look); s.prev_look = last_look; seen, last_look = ver, now
                news = any(e[0] > s.prev_look for e in events)
                adj = C.get('pass_bias', 0.0) + s.bias_adj - C.get('drift', 0.0) * (now - s.last_line) - C.get('news_bonus', 0.0) * news
                line, st = s.brain.look(C, user, adj, answer=bool(owner), on_tok=lambda t: s.on_text('tok', t),
                                        avoid=[a for _, who, a in s.said if who == 'me'])
                s.stats.append(st)
                for o in owner: s.said.append((now, 'you', o))
                if line is None: s.on_text('pass', ''); continue
                s.on_text('end', line); s._w(f'LOOK {user!r}\n{C.get("name", "QWEN").upper()}: {line}')
                s.said.append((time.time(), 'me', line)); s.last_line = time.time()

    def _report(s):
        a = np.array(s.stats); sp = a[a[:, 4] > 0]
        msg = (f'qwen: a look ({a[:, 0].mean():.0f} new tokens) {a[:, 1].mean():.0f} ms, log p(-) {a[:, 2].mean():.1f} log p(end) {a[:, 3].mean():.1f}'
               + (f', speaking {sp[:, 5].mean():.0f} ms a token' if len(sp) else '') + f'; {len(sp)} lines in {len(a)} looks')
        s.plog(msg); s._w(msg); s.stats = []
