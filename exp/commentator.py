"""Qwen commenting on the game, phase 0 (NOTES 'Qwen integration: the plan'): the real Qwen3.5 beside the network,
in its own thread and CUDA stream (a slow token never holds up a frame). The host formats the game's facts as text
for now (Facts: phase 1 moves this into the network as word slots).

Turns (the owner's design): Qwen always has one. At each look it reads the dashboard (the game now plus a short
rolling list of what just happened) and either says a line or emits the pass token ('-'); a pass is computed and
thrown away. Chattiness: a bias on the pass token's logit, minus a drift per second of silence; a minimum gap after a
line. A line from the owner always gets an answer. Knobs: exp/qwen.toml, re-read whenever it changes.
Its text streams to on_text(kind, s): kind 'tok' (a piece of a line), 'end' (the line is done), 'pass', 'you' (the
owner's line), 'info'. Every look, line and knob change is logged (logs/qwen_<stamp>.log)."""
import os, sys, time, copy, json, threading, tomllib
from collections import deque
import numpy as np, torch
af = th = None                                                # (the game's modules: imported by Facts, so Brain runs alone)

WEAPON = ['fist', 'pistol', 'shotgun', 'chainsaw']


def prompts_path(path): return os.path.join(os.path.dirname(path), 'qwen_prompts.toml')


def load_cfg(path):
    """qwen.toml; its 'use' names a variant of qwen_prompts.toml (and that one's 'base'), under qwen.toml's own keys."""
    with open(path, 'rb') as f: cfg = tomllib.load(f)
    if cfg.get('use'):
        with open(prompts_path(path), 'rb') as f: V = tomllib.load(f)
        v = V[cfg['use']]; out = dict(V.get(v.get('base', ''), {})); out.update(v); out.update(cfg); return out
    return cfg


def cfg_mtime(path):
    return max(os.path.getmtime(p) for p in (path, prompts_path(path)) if os.path.isfile(p))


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
        s.pk = [k for k in ('hp', 'ap', 'am', 'sh', 'wpn', 'wsg', 'wcs', 'kb', 'ky', 'kr', 'pstr', 'kcnt', 'scnt', 'psid', 'ca', 'sa') if k in c.inputs]
        s.tracker = None                                     # (story style: story.Tracker, set once the areas are named)
        s.pidx = torch.tensor([c.inputs[k] for k in s.pk], device=x.device)
        s.mk = [k for k in ('mhp', 'msee', 'ax', 'ay') if k in c.inputs]
        s.midx = torch.tensor([c.inputs[k] for k in s.mk], device=x.device)
        s.nsec = sum(1 for S in af.mp['S'] if S.get('special', 0) == 9)
        s.prev = None; s.mprev = None; s.tic = 0; s.events = deque(maxlen=8); s.ver = 0
        s._fresh = []                                        # (every new event's text, for the tracker: the deque
                                                             # holds only 8, so an index into it stopped once full)

    def _event(s, kind, text, merge=None):
        t = time.time()                                      # (wall time: the ages Qwen is told are its own seconds)
        if merge is not None and s.events and s.events[-1][1] == kind and t - s.events[-1][0] < 1.5:
            n = s.events[-1][2] + merge; s.events[-1] = (t, kind, n, text.format(n), s.tic / 35.0)
        else:
            s.events.append((t, kind, merge, text.format(merge) if merge is not None else text, s.tic / 35.0))
            s._fresh.append(s.events[-1][3])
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
        if s.tracker is not None:
            mons = [(s.name(s.kind[j]), M['ax'][j] * af.SC, M['ay'][j] * af.SC) for j in range(len(s.kind))
                    if s.real[j] and 'mhp' in M and M['mhp'][j] > 0 and 'msee' in M and M['msee'][j] > 0.5]
            nev = s._fresh
            s.tracker.update(p, (s.c_px, s.c_py), float(np.arctan2(p.get('sa', 0.0), p.get('ca', 1.0))), mons, sounds, nev)
        s._fresh = []

    def scene(s, new, old):
        """story style: the scene's words (story.Tracker), from the latest state."""
        p = s.p; w = WEAPON[int(round(p.get('wpn', 1)))]
        ammo = '' if w in ('fist', 'chainsaw') else f"{int(p.get('am', 0))} bullets" if w == 'pistol' else f"{int(p.get('sh', 0))} shells"
        keys = [c_ for k_, c_ in (('kb', 'blue'), ('ky', 'yellow'), ('kr', 'red')) if p.get(k_, 0) > 0.5]
        return s.tracker.scene(p, 'the ' + w, ammo, keys, new, old)

    def profile(s):
        import story as sty
        tr = s.tracker; p = s.p
        return sty.profile_words(tr.shots, tr.hits, int(p.get('kcnt', 0)), sum(s.real), tr.deaths, int(p.get('scnt', 0)), s.nsec, time.time() - tr.t0)

    def dashboard(s):
        """-> (the state as text, the recent events [(wall time, text, game time)], the game time)."""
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
        return '\n'.join(lines), [(e[0], e[3], e[4]) for e in s.events], t


def plural(n): return n[:-3] + 'men' if n.endswith('man') else n + 's'


def clock(gt): return f'{int(gt // 60)}:{int(gt % 60):02d}'


# ---- the two prompt styles. Each gives (cached text, this look's text) and how a look decides to speak.
def user_text(state, events, said, owner, now, last_look):
    """chat style, one look's question: the game now; what is NEW since its last look, apart from what it already saw;
    what it said lately (quoted, not as past turns: a history of turns that all speak teaches it to always speak);
    what the player says."""
    t = 'GAME NOW:\n' + state
    new = [e for e in events if e[0] > last_look]; old = [e for e in events if e[0] <= last_look and now - e[0] < 15.0]
    t += ('\nNEW since your last look: ' + '; '.join(e[1] for e in new) + '.') if new else \
         f'\nNothing new since your last look ({max(0, int(now - last_look))}s ago).'
    if old: t += '\nEarlier (already seen): ' + '; '.join(f'{e[1]} ({int(now - e[0])}s ago)' for e in reversed(old[-4:])) + '.'
    if said: t += '\nYou said lately (oldest first): ' + '; '.join(
        (f'the player said "{a}"' if who == 'you' else f'"{a}"') + f' ({int(now - t_)}s ago)' for t_, who, a in said)
    else: t += '\nYou have said nothing yet.'
    return t + ''.join(f'\nThe player says to you now: "{o}"' for o in owner)


def chat_texts(tok, cfg, user, extra='', turns=()):
    """chat style: the chat template, cut where the user's message starts (the system prompt, its example turns and
    extra text after it, e.g. story style's level and story so far: the cached part)."""
    prompt = cfg['prompt'].replace('{name}', cfg.get('name', 'Qwen')) + (('\n\n' + extra) if extra else '')
    import story as sty                                        # (who: the scenes told about the user, not to "you")
    shots = [m for sh in cfg.get('shots', []) for m in (dict(role='user', content=sty.third_person(sh['user'], cfg.get('who', 'you'))),
                                                        dict(role='assistant', content=sh['reply']))]
    shots += [m for u_, a_ in turns for m in (dict(role='user', content=u_), dict(role='assistant', content=a_))]   # (real past turns)
    full = tok.apply_chat_template([dict(role='system', content=prompt)] + shots + [dict(role='user', content=user)],
                                   add_generation_prompt=True, enable_thinking=False, tokenize=False)
    i = full.rindex('<|im_start|>user'); return full[:i], full[i:]


class DocLog:
    """doc style (the Janus way: no assistant, a document whose natural next line is the commentary): a running game
    log, its lines and the player's. A look asks: does the log's next line start with NAME: ? The document's header
    (cfg 'doc': the vibe, and a stretch of an earlier session to set the shape) is the cached part."""
    def __init__(s, n=40): s.lines = deque(maxlen=n); s.last_status = -99.0; s.seen = 0.0

    def add_game(s, state_line, events, gt, status_every):
        new = [e for e in events if e[0] > s.seen]
        if events: s.seen = max(s.seen, max(e[0] for e in events))
        for e in new: s.lines.append(f'[{clock(e[2])}] {e[1][0].upper() + e[1][1:]}.')
        if new or gt - s.last_status >= status_every:
            s.lines.append(f'[{clock(gt)}] {state_line}'); s.last_status = gt; return True
        return False                       # (nothing added: no look; the same page again is only another roll of the dice)

    def texts(s, cfg):
        name = cfg.get('name', 'Qwen').upper()
        head = cfg['doc'].replace('{name}', cfg.get('name', 'Qwen')).replace('{NAME}', name).rstrip('\n') + '\n'
        return head, '\n'.join(s.lines) + '\n'


def ngrams(t, n):
    w = [x.strip('.,!?;:"\'()*-').lower() for x in t.split()]; w = [x for x in w if x]
    return {tuple(w[i:i + n]) for i in range(len(w) - n + 1)}


def sentence_end(t, n):
    """Where the n-th sentence ends, once the next one has begun (a space after the mark), else None."""
    import re
    ends = [m.end() for m in re.finditer(r'[.!?]+["\')]*(?=\s+\S)', t)]
    return ends[n - 1] if n and len(ends) >= n else None


class Brain:
    """The model and one look on plain text: the cached part (kept while it stays the same) plus this look's part.
    The first token decides: chat style, the pass token (or the turn's end) is a pass; doc style, only the speaker's
    name starts a line. A line ends at a newline or a pass token (never shown); one that starts with it is a pass."""
    def __init__(s, cfg, log=print):
        from transformers import AutoTokenizer, AutoModelForCausalLM
        t0 = time.time(); mid = cfg.get('model', 'Qwen/Qwen3.5-4B'); s.engine = cfg.get('engine', 'q4')
        if cfg.get('auto', False) and torch.cuda.is_available():   # (the biggest that fits beside what the game holds)
            used = torch.cuda.memory_allocated() / 1e9; room = cfg.get('gpu_limit', 18.0) - used - 0.8
            try: room = min(room, torch.cuda.mem_get_info()[0] / 1e9 - 0.8)   # (the card's free memory: other processes too)
            except Exception: pass
            sizes = [tuple(z) for z in cfg.get('sizes', [['Qwen/Qwen3.5-9B', 'q4', 6.3], ['Qwen/Qwen3.5-4B', 'q8', 4.1],
                                                          ['Qwen/Qwen3.5-4B', 'q4', 2.5]])]
            mid, s.engine, _ = next((z for z in sizes if z[2] <= room), sizes[-1])
            log(f'qwen: the game holds {used:.1f} GB, {room:.1f} GB left under the limit: {mid} at {s.engine}')
        s.tok = AutoTokenizer.from_pretrained(mid)
        if s.engine in ('q4', 'q8'):                             # 4 or 8 bits, our kernel, one GPU graph a token (q4.py,
            import q4, qfast                                     # qfast.py): loaded on the CPU, quantized onto the GPU
            keep = q4.prose_tokens(s.tok) if cfg.get('english', True) else None   # (output: English prose only)
            s.model = q4.quantize_model(AutoModelForCausalLM.from_pretrained(mid, dtype=torch.float16).eval(), log,
                                        bits=8 if s.engine == 'q8' else 4, keep=keep, fallback=s.tok.encode('?')[0])
            s.fq = qfast.FastQwen(s.model)
        else:
            s.model = AutoModelForCausalLM.from_pretrained(mid, dtype=torch.float16).cuda().eval()
            if s.engine == 'fp16': import qfast; s.fq = qfast.FastQwen(s.model)
        s.end_ids = sorted({s.tok.convert_tokens_to_ids(t) for t in ('<|im_end|>', '<|endoftext|>')} - {None})
        s.ptext = None; s.pcache = None; s.trace = None; s._traced = None
        s.ctx_limit = s.fq.tmax - 800 if s.engine != 'hf' else 10 ** 9    # (the prompt, before this look's part and its line)
        log(f'qwen: {mid} loaded in {time.time() - t0:.0f} s, {torch.cuda.memory_allocated() / 1e9:.1f} GB on the GPU so far')

    def enc(s, t): return s.tok.encode(t, add_special_tokens=False)

    def _begin(s, cached, fids):
        """The cached part (kept while unchanged) and then this look's tokens -> the last logits (fp32)."""
        if s.engine == 'hf':
            if cached != s.ptext:
                s.pcache = s.model(torch.tensor([s.enc(cached)], device='cuda'), use_cache=True).past_key_values if cached else None
                s.ptext = cached
            s._cache = copy.deepcopy(s.pcache) if s.pcache is not None else None
            out = s.model(torch.tensor([fids], device='cuda'), past_key_values=s._cache, use_cache=True)
            s._cache = out.past_key_values; return out.logits[0, -1].float()
        if cached != s.ptext:
            if s.ptext and cached.startswith(s.ptext):         # (new turns after the old ones: only those are read)
                s.fq.restore(s.pcache); s.fq.prefill(s.enc(cached[len(s.ptext):]))
            else: s.fq.reset(); s.fq.prefill(s.enc(cached))
            s.pcache = s.fq.snapshot(); s.ptext = cached
        s.fq.restore(s.pcache); return s.fq.prefill(fids).float()

    @torch.inference_mode()
    def write(s, msgs, max_tokens=120, temperature=0.7, think=0, why=''):
        """Plain generation (naming areas, writing the story so far): the chat messages -> the reply's text. The cached
        prompt is dropped (the next look builds it again). think: Qwen's thinking mode, at most this many thinking
        tokens (cut there: '</think>' is fed and it answers); the thinking is kept in s.last_think, not returned."""
        ids = s.tok.apply_chat_template(msgs, add_generation_prompt=True, enable_thinking=bool(think), tokenize=True,
                                        return_dict=True)['input_ids']
        if s.engine == 'hf': s.ptext = None; lg = s._begin('', list(ids))
        else: s.fq.reset(); lg = s.fq.prefill(list(ids)).float()   # (the cached prompt's snapshot stays good)
        out = []; s.last_think = ''
        if think:
            end_t = s.enc('</think>'); th = []
            for _ in range(think):
                tk = s._sample(lg, temperature)
                if tk in s.end_ids: break
                th.append(tk); lg = s._feed([tk])
                if th[-len(end_t):] == end_t: break
            else: lg = s._feed(end_t + s.enc('\n\n'))           # (out of thinking budget: close it, answer)
            s.last_think = s.tok.decode(th, skip_special_tokens=True).replace('</think>', '').strip()
            s.think_n = len(th); out_th = th
        for _ in range(max_tokens):
            tk = s._sample(lg, temperature)
            if tk in s.end_ids: break
            out.append(tk); lg = s._feed([tk])
        if s.engine == 'hf': s.ptext = None
        if s.trace is not None:
            D = lambda i_: s.tok.decode(i_, skip_special_tokens=False)
            s.trace(dict(k='write', why=why, text=D(list(ids)), n=len(ids), gen=(D(out_th) if think else '') + D(out), gen_n=len(out), T=temperature))
        return s.tok.decode(out, skip_special_tokens=True).strip()

    def _feed(s, ids):
        """More tokens after the last -> the last one's logits (fp32)."""
        if s.engine == 'hf':
            out = s.model(torch.tensor([ids], device='cuda'), past_key_values=s._cache, use_cache=True)
            s._cache = out.past_key_values; return out.logits[0, -1].float()
        return (s.fq.step(ids[0]) if len(ids) == 1 else s.fq.prefill(ids)).float()

    def _sample(s, lg, T):
        if T <= 0: return int(torch.argmax(lg))
        return int(torch.multinomial(torch.softmax(lg / T, -1), 1))

    def look(s, cfg, cached, fresh, pass_adj=0.0, answer=False, on_tok=None, avoid=(), speak=None):
        """One look (_look), and its trace: the tokens really fed (decoded, nothing hidden), all it generated, and why
        it came to what it did."""
        s._toks, s._pre, s._why = [], [], ''
        line, st = s._look(cfg, cached, fresh, pass_adj, answer, on_tok, avoid, speak)
        if s.trace is not None:
            D = lambda ids: s.tok.decode(ids, skip_special_tokens=False)
            if cached != s._traced:
                c_ = s.enc(cached); s.trace(dict(k='cached', text=D(c_), n=len(c_))); s._traced = cached
            f_ = s.enc(fresh); g_ = s._pre + s._toks
            s.trace(dict(k='look', text=D(f_), n=len(f_), gen=D(g_), gen_n=len(g_), why=s._why, line=line, p_speak=st[2], bias=pass_adj,
                         answer=answer, T=cfg.get('temperature', 0.8), rp=cfg.get('repeat_penalty', 0.0), avoid=len(avoid), ms=st[1]))
        return line, st

    @torch.inference_mode()
    def _look(s, cfg, cached, fresh, pass_adj=0.0, answer=False, on_tok=None, avoid=(), speak=None):
        """cached + fresh: the prompt as text. speak None (chat style): the pass is cfg's pass_token ('end': the
        turn's end); else (doc style) speak is the text that starts a line of its own ('QVETCH:'): its first token
        is the decision, the rest is fed. -> (line or None, stats: new tokens, look ms, log10 p(speaking) before the
        bias, line tokens, ms a token). avoid: its recent lines (their tokens lose cfg's repeat_penalty)."""
        t0 = time.perf_counter()
        fids = s.enc(fresh); lg = s._begin(cached, fids); lp = torch.log_softmax(lg, -1)
        rp = cfg.get('repeat_penalty', 0.0); pt = cfg.get('pass_token', '@')
        av = sorted({t_ for a in avoid for t_ in s.enc(a)} - set(s.end_ids))
        T = cfg.get('temperature', 0.8)
        if speak is None:                                              # chat: a pass token
            pids = s.end_ids if pt == 'end' else s.enc(pt)[:1]
            p_speak = float(torch.log1p(-torch.exp(torch.logsumexp(lp[pids], 0)).clamp(max=1 - 1e-7)) / np.log(10.0))
            if av and rp: lg[av] -= rp
            lg[pids] += pass_adj
            if answer: lg[pids] = -1e9; lg[s.end_ids] = -1e9      # (the player spoke: it answers)
            tk = s._sample(lg, T); passed = tk in pids or tk in s.end_ids; toks = s._toks = [tk]
        else:                                                          # doc: does the next line start with its name?
            sp = s.enc(speak); p_speak = float(lp[sp[0]] / np.log(10.0))
            lg[sp[0]] -= pass_adj
            if answer: lg[:] = -1e9; lg[sp[0]] = 0.0
            tk = s._sample(lg, T); passed = tk != sp[0]; s._toks = [tk]
            if not passed:
                lg = s._feed(sp)                                       # (its name, fed)
                if av and rp: lg[av] -= rp
                tk = s._sample(lg, T); toks = s._toks = [tk]; s._pre = sp
        torch.cuda.current_stream().synchronize(); t1 = time.perf_counter()
        st = lambda n, ms_: (len(fids), 1000 * (t1 - t0), p_speak, n, ms_)
        if passed: s._why = 'passed: its first token'; return None, st(0, 0.0)
        stops = ['\n'] + ([pt] if speak is None and pt != 'end' else [])
        shown, line = '', None
        NG = cfg.get('repeat_words', 4); old = {g for a in avoid for g in ngrams(a, NG)} if NG else set()
        def drop():                                                    # (a pass after all; take back what was shown)
            if on_tok and shown: on_tok(None)
            s._why = 'dropped (the pass token, or a repeat of a recent line)'; return None, st(0, 0.0)
        for _ in range(cfg.get('max_tokens', 40)):
            txt = s.tok.decode(toks, skip_special_tokens=True)
            if speak is None and pt != 'end' and txt.lstrip().startswith(pt): return drop()
            cut = min([txt.find(x) for x in stops if x in txt.lstrip()] or [-1]) if txt.strip() else -1
            if cut > 0 and txt[:cut].strip(): line = txt[:cut]; break
            e = sentence_end(txt, cfg.get('sentences', 2))             # (its length: a sentence or two, then it stops)
            if e is not None: line = txt[:e]; break
            if old and ngrams(txt.rsplit(' ', 1)[0], NG) & old: return drop()   # (saying it again: dropped)
            safe = txt[:-1] if txt.endswith('�') else txt
            if on_tok and len(safe) > len(shown) and safe.strip(): on_tok(safe[len(shown):].lstrip() if not shown else safe[len(shown):]); shown = safe
            if tk in s.end_ids: break
            lg = s._feed([tk])
            if av and rp: lg[av] -= rp
            tk = s._sample(lg, T)
            if tk in s.end_ids: break
            toks.append(tk)
        t2 = time.perf_counter()
        if line is None: line = s.tok.decode(toks, skip_special_tokens=True)
        import re
        line = re.sub(r'\*[^*]*\*', '', line).strip()           # (stage directions: "*shakes head*")
        if not line or (old and ngrams(line, NG) & old): return drop()
        if on_tok and len(line) > len(shown.strip()): on_tok(line[len(shown.strip()):])
        s._why = 'spoke'
        return line, st(len(toks), 1000 * (t2 - t1) / len(toks))


class Commentator:
    def __init__(s, cfg_path, on_text, logpath, log=print, cfg=None, brain=None, on_ready=None):
        """brain given (qwen_lab.py): no thread, the caller runs step(); cfg: knobs instead of the file's."""
        s.path, s.on_text, s.logf, s.plog = cfg_path, on_text, open(logpath, 'a', encoding='utf-8', buffering=1), log
        s.on_ready = on_ready; s._ctx_ok = None
        # (every token it sees and writes, decoded from the ids really used; exp/prompt_view.py shows it live)
        s.trace_path = (logpath[:-4] if logpath.endswith('.log') else logpath) + '_trace.jsonl'
        s.tracef = open(s.trace_path, 'a', encoding='utf-8', buffering=1)
        s.mt = cfg_mtime(cfg_path); s.cfg = cfg or load_cfg(cfg_path); s.bias_adj = 0.0
        s.dash, s.events, s.gt, s.ver, s.owner = None, [], 0.0, 0, []
        s.lock = threading.Lock(); s.said = deque(maxlen=s.cfg.get('history', 6)); s.doc = DocLog(s.cfg.get('doc_lines', 40))
        s.last_line = time.time(); s.prev_look = time.time(); s.ready = False; s.running = True; s.stats = []
        # story style: the level brief, the story so far (Qvetch's own), where its log and numbers come from
        s.brief, s.story, s.story_t, s.story_n = '', '', time.time(), 0
        s.turns, s.turn_t, s.quiet = [], time.time(), None   # (real past turns; when the last ended; a quiet look's text)
        s.story_src = None                      # () -> (log lines, profile words); the game's Tracker, or the lab
        s.scene_src = None                      # (new event texts, old ones) -> the scene's words
        if brain is not None: s.brain = brain; s.brain.trace = s._trace; s.ready = True; return
        s.thread = threading.Thread(target=s._run, daemon=True); s.started = False

    def start(s):
        """Load and watch (its own thread). play_live starts it after the game's first frames: the size is chosen by
        what the game holds, and its frame buffers come after the plan (E1M2: 9.6 GB seen at the start, ~14 GB once
        running; the 9B on top spilled into system memory: 170 ms frames)."""
        if not s.started: s.started = True; s.thread.start()

    def _trace(s, rec):
        try: s.tracef.write(json.dumps(dict(rec, ts=time.strftime('%H:%M:%S'))) + '\n')
        except (OSError, ValueError): pass

    def _w(s, msg): s.logf.write(f'{time.strftime("%H:%M:%S")} {msg}\n')

    # ---- called from the game's thread
    def look_at(s, state, events, gt, ver):
        with s.lock: s.dash, s.events, s.gt, s.ver = state, list(events), gt, ver

    def say(s, text):
        import unicodedata                                   # (the vocabulary is plain ASCII: é -> e, the rest dropped)
        text = unicodedata.normalize('NFKD', text).encode('ascii', 'ignore').decode().strip() or '...'
        with s.lock: s.owner.append(text)
        s._w(f'YOU: {text}'); s.on_text('you', text)

    def nudge(s, d):
        s.bias_adj += d; s._w(f'pass bias {s.cfg["pass_bias"] + s.bias_adj:+.1f} (hotkey)')
        s.on_text('info', f'pass bias {s.cfg["pass_bias"] + s.bias_adj:+.1f} ({"quieter" if d > 0 else "chattier"})')

    def stop(s): s.running = False

    # ---- its own thread
    def _knobs(s):
        try:
            mt = cfg_mtime(s.path)
            if mt == s.mt: return
            s.mt = mt; old = s.cfg; s.cfg = load_cfg(s.path)
        except (OSError, tomllib.TOMLDecodeError, KeyError) as e:
            s.on_text('info', f'qwen.toml: {e}'); return
        ch = {k: v for k, v in s.cfg.items() if old.get(k) != v}
        s._w(f'qwen.toml changed: {ch}')
        s.on_text('info', 'knobs: ' + ', '.join(f'{k}={v}' for k, v in ch.items() if k not in ('prompt', 'doc'))
                  + (' new prompt' if 'prompt' in ch or 'doc' in ch else ''))
        s.said = deque(s.said, maxlen=s.cfg.get('history', 6))

    def step(s, state, events, gt, owner, now):
        """One look (also run by qwen_lab.py without the game): -> the line or None."""
        C = s.cfg; doc = C.get('style', 'chat') == 'doc'; name = C.get('name', 'Qwen')
        if C.get('style') == 'story' and s.scene_src is not None:
            s.maybe_story(now)
            news = any(e[0] > s.prev_look for e in events)
            new = [e[1] for e in events if e[0] > s.prev_look]
            old = [e[1] for e in events if e[0] <= s.prev_look and now - e[0] < 12.0][-3:]
            import story as sty
            pw = C.get('who', 'you'); pn = 'the player' if pw == 'you' else pw; PN = pn[0].upper() + pn[1:]
            extra_ = s.brief + ('\n\nYour notes on the marine so far: ' + s.story if s.story else '')
            if C.get('turns'):                                 # real turns: the game's readout, then the user's own words
                ev = sty.merge_events([e[1] for e in events if e[0] > s.turn_t])[-6:]
                u = f'[Game {clock(gt)}] ' + sty.third_person(s.scene_src(ev, []), pw) + ''.join(f'\n{o}' for o in owner)
                cached, fresh = chat_texts(s.brain.tok, C, u, extra_, s.turns)
                while s.turns and cached != s._ctx_ok and len(s.brain.enc(cached)) > s.brain.ctx_limit:   # (full: the oldest go)
                    del s.turns[:max(1, len(s.turns) // 4)]; cached, fresh = chat_texts(s.brain.tok, C, u, extra_, s.turns)
                s._ctx_ok = cached
            else: u = None
            if u is None or not C.get('turns'): u = sty.third_person(s.scene_src(new, old), pw)
            if not C.get('turns') and s.said: u += '\nYou said lately (oldest first): ' + '; '.join(
                (f'{pn} said "{a}"' if who == 'you' else f'"{a}"') + f' ({int(now - t_)}s ago)' for t_, who, a in s.said)
            if not C.get('turns'):
                u += ''.join(f'\n{PN} says to you now: "{o}"' for o in owner)
                cached, fresh = chat_texts(s.brain.tok, C, u, extra_)
        elif doc:
            news = s.doc.add_game(state.replace('\n', ' '), events, gt, C.get('status_every', 8.0))
            if not news and not owner: return None
            for o in owner: s.doc.lines.append(f'PLAYER: {o}')
            cached, fresh = s.doc.texts(C)
        else:
            news = any(e[0] > s.prev_look for e in events)
            cached, fresh = chat_texts(s.brain.tok, C, user_text(state, events, list(s.said), owner, now, s.prev_look))
        s.prev_look = now
        adj = C.get('pass_bias', 0.0) + s.bias_adj - C.get('drift', 0.0) * (now - s.last_line) - C.get('news_bonus', 0.0) * news
        line, st = s.brain.look(C, cached, fresh, adj, answer=bool(owner), on_tok=lambda t: s.on_text('tok', t) if t is not None else s.on_text('retract', ''),
                                avoid=[a for _, who, a in s.said if who == 'me'], speak=(name.upper() + ':') if doc else None)
        s.stats.append(st)
        for o in owner: s.said.append((now, 'you', o))
        if C.get('turns') and C.get('style') == 'story':
            if line is None and owner: s.turns.append((u, '@')); s.turn_t = now      # (what the user said stays)
            elif line is None: s.quiet = s.quiet or u                                 # (the first quiet look since a reply)
            else:
                if s.quiet: s.turns.append((s.quiet, '@'))                            # (a real silence, then the line)
                s.turns.append((u, line)); s.turn_t = now; s.quiet = None
        if line is None: s.on_text('pass', ''); return None
        s.on_text('end', line); s._w(f'LOOK {fresh!r}\n{name.upper()}: {line}')
        if doc: s.doc.lines.append(f'{name.upper()}: {line}')
        s.said.append((now, 'me', line)); s.last_line = now
        return line

    def maybe_story(s, now, force=False):
        """Every story_every seconds (if something happened since), Qvetch rewrites its story so far."""
        if s.story_src is None or not s.brief: return
        lines, prof = s.story_src()
        key = lines[-1] if lines else 0                      # (not its length: the log is capped, the notes froze at 80)
        if not force and (now - s.story_t < s.cfg.get('story_every', 30.0) or key == s.story_n): return
        import story as sty
        t0 = time.time()
        txt = s.brain.write(sty.story_messages(s.cfg, s.brief, s.story, lines, prof), max_tokens=120, temperature=0.5, why='rewriting its notes')
        txt = txt.replace(s.cfg.get('pass_token', '@'), '').strip()
        e = sentence_end(txt + ' X', 3)                       # (three sentences at most; a cut-off one is dropped)
        if e is None:
            ends = [i + 1 for i, ch in enumerate(txt) if ch in '.!?']; e = ends[-1] if ends else len(txt)
        s.story = txt[:e].strip()
        s.story_t, s.story_n = now, key
        s._w(f'STORY ({time.time() - t0:.1f} s): {s.story}'); s.on_text('info', 'story: ' + s.story)

    def _run(s):
        try:
            s.brain = Brain(s.cfg, s.plog); s.brain.trace = s._trace
        except Exception as e:
            s.plog(f'qwen: could not load ({type(e).__name__}: {e})'); s.on_text('info', f'Qwen failed to load: {e}'); return
        if s.cfg.get('style') == 'story' and s.on_ready is not None:
            try: s.on_ready(s)                   # (the game's: name the areas, set the brief and the sources)
            except Exception as e: s.plog(f'story: setup failed ({type(e).__name__}: {e})')
        s.ready = True; s.on_text('info', f"{s.cfg.get('name', 'Qwen')} is watching.")
        stream = torch.cuda.Stream(); seen, last = -1, 0.0
        with torch.cuda.stream(stream):
            while s.running:
                if len(s.stats) >= 20: s._report()
                s._knobs()
                with s.lock: dash, events, gt, ver, owner = s.dash, s.events, s.gt, s.ver, list(s.owner); s.owner.clear()
                now = time.time(); C = s.cfg
                if dash is None or (not owner and ver == seen and now - last < C.get('look_every', 0.7)) or \
                   (not owner and now - s.last_line < C.get('min_gap', 3.0)):
                    time.sleep(0.01); continue
                seen, last = ver, now
                s.step(dash, events, gt, owner, now)

    def _report(s):
        a = np.array(s.stats); sp = a[a[:, 3] > 0]
        msg = (f'qwen: a look ({a[:, 0].mean():.0f} new tokens) {a[:, 1].mean():.0f} ms, log p(speak) {a[:, 2].mean():.1f}'
               + (f', speaking {sp[:, 4].mean():.0f} ms a token' if len(sp) else '') + f'; {len(sp)} lines in {len(a)} looks')
        s.plog(msg); s._w(msg); s.stats = []
