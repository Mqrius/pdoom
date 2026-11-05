"""Recording live play without stopping it (play_live): every tic, the inputs the host wrote before running the
network (the player's state and buttons, every mover's state: af.writable's channels on those rows), so any frame
can be rebuilt exactly afterwards (exp/replay.py), plus a readable line per tic in logs/ (the player, the awake imps,
the flying fireballs) and marks (F2 in the window: "something happened here").
Files: exp/recs/rec_<time>.npz (saved every 350 tics and at the end) and logs/play_<time>.log."""
import os, time, numpy as np, torch
import attn_full as af, thinker as th

REC_DIR = os.path.join('exp', 'recs')
PNAMES = None


def demo_imp():
    """play_live's 'imp': the first imp moved in front of the start (before compiling: it is part of the map)."""
    spr = af.tex_data()[3]; i_ = next(j for j, o in enumerate(spr) if 'mon' in o); S_ = af.lv.m['S']
    spr[i_]['x'], spr[i_]['y'] = -300.0, 256.0; sec_ = af.lv.sector_at(-300.0, 256.0)
    spr[i_]['sec'] = next(j for j, s_ in enumerate(S_) if s_ is sec_)


def chans(c):
    """Per row kind: the input names recorded (what the host may write there: af.writable, by name)."""
    names = {v: k for k, v in c.inputs.items()}
    out = {'player': [], 'movers': [], 'sectors': [], 'pickups': []}   # pickups: also switches (walls, copies)
    for fl, ch in af.writable(c):
        kind = {c.inputs.get('isply'): 'player', c.inputs.get('ismon'): 'movers',
                c.inputs.get('issec'): 'sectors', c.inputs.get('ispick'): 'pickups', c.inputs.get('isswitch'): 'pickups',
                c.inputs.get('isswc'): 'pickups'}.get(fl[0]) if len(fl) == 1 else None
        if kind: out[kind] += [names[k] for k in ch if names[k] not in out[kind]]
    return out


class Recorder:
    def __init__(s, c, x, pl, mrows, meta):
        s.c, s.pl, s.mrows = c, pl, mrows
        s.names = chans(c)
        s.pch = torch.tensor([c.inputs[k] for k in s.names['player']], device=x.device)
        s.mch = torch.tensor([c.inputs[k] for k in s.names['movers']], device=x.device)
        s.sch = torch.tensor([c.inputs[k] for k in s.names['sectors']], device=x.device, dtype=torch.long)
        s.kch = torch.tensor([c.inputs[k] for k in s.names['pickups']], device=x.device, dtype=torch.long)
        fl_ = [c.inputs[f] for f in ('ispick', 'isswitch', 'isswc') if f in c.inputs]   # items taken, switches pressed
        s.krows = torch.nonzero((x[:, fl_] > 0.5).any(1)).flatten() if fl_ else torch.zeros(0, dtype=torch.long, device=x.device)
        lay = af.layout(c); s.srows = torch.arange(lay['sec'], lay['sec'] + len(af.mp['S']), device=x.device)
        s.P, s.M, s.S, s.K, s.marks = [], [], [], [], []
        stamp = time.strftime('%Y%m%d_%H%M%S'); os.makedirs(REC_DIR, exist_ok=True); os.makedirs('logs', exist_ok=True)
        s.path = os.path.join(REC_DIR, f'rec_{stamp}.npz'); s.logpath = os.path.join('logs', f'play_{stamp}.log')
        s.meta = dict(meta, W=af.W, H=af.HT, K=af.K)
        s.log = open(s.logpath, 'w', buffering=1)
        s.log.write(f'# p(Doom) play log {stamp}: {s.meta}; one line per tic (the inputs of that tic, before the network '
                    f'ran); replay: exp/replay.py {s.path}\n')
        s.NI = af.nmovers('imp')

    def tic(s, x):
        """Call with this tic's inputs, just before running the network."""
        p = x[s.pl, s.pch].float().cpu().numpy(); m = x[s.mrows][:, s.mch].float().cpu().numpy()
        s.P.append(p); s.M.append(m)
        sv = x[s.srows][:, s.sch].float().cpu().numpy() if len(s.sch) else np.zeros((0, 0)); s.S.append(sv)
        s.K.append(x[s.krows][:, s.kch].float().cpu().numpy() if len(s.kch) and len(s.krows) else np.zeros((0, 0)))
        ln = s.line(len(s.P) - 1, p, m)
        if len(s.sch):                                             # sectors in motion (doors, lifts)
            S_ = {k: sv[:, j] for j, k in enumerate(s.names['sectors'])}
            for i in np.nonzero(S_.get('smode', np.zeros(0)) > 0.5)[0]:
                ln += f' | sector{i} mode {S_["smode"][i]:.0f} floor {S_["sf"][i]:.0f} ceiling {S_["sc"][i]:.0f}'
        s.log.write(ln + '\n')
        if len(s.P) % 350 == 0: s.save()

    def mark(s, note='mark'):
        s.marks.append(len(s.P) - 1); s.log.write(f'MARK at tic {len(s.P) - 1}: {note}\n')

    def line(s, t, p, m):
        P = dict(zip(s.names['player'], p)); SC = af.SC
        ang = np.degrees(np.arctan2(P.get('sa', 0.0), P.get('ca', 1.0)))
        btn = ''.join(k_ for k_, n_ in (('W', 'bfw'), ('S', 'bbk'), ('D', 'bsr'), ('A', 'bsl'), ('F', 'bfire')) if P.get(n_, 0) > 0.5)
        out = [f'tic {t:5d}  player ({P.get("px", 0) * SC:7.1f},{P.get("py", 0) * SC:7.1f}) z {P.get("pz", 0):5.1f} '
               f'ang {ang:6.1f} hp {P.get("hp", 0):3.0f} ap {P.get("ap", 0):3.0f} am {P.get("am", 0):3.0f} '
               f'sh {P.get("sh", 0):2.0f} keys {"".join(k_ for k_, n_ in (("B", "kb"), ("Y", "ky"), ("R", "kr")) if P.get(n_, 0) > 0.5) or "-":3s} {btn:5s}']
        for i, row in enumerate(m):
            M = dict(zip(s.names['movers'], row)); st = th.STATES[int(round(M['mst']))][0]
            if i < s.NI and '_STND' in st: continue                       # asleep: nothing to say
            if i >= s.NI and st == 'BALNULL': continue                    # an empty fireball slot
            who = f'{st[:4].lower()}{i}' if i < s.NI else f'ball{i - s.NI}'
            out.append(f'{who} {st} ({M["ax"] * SC:.0f},{M["ay"] * SC:.0f}) z {M.get("mz", 0):.0f}'
                       + (f' hp {M["mhp"]:.0f}' if i < s.NI else ''))
        return ' | '.join(out)

    def save(s):
        if not s.P: return
        np.savez(s.path, P=np.stack(s.P), M=np.stack(s.M), S=np.stack(s.S), snames=np.array(s.names['sectors']),
                 K=np.stack(s.K), knames=np.array(s.names['pickups']), krows=s.krows.cpu().numpy(),
                 pnames=np.array(s.names['player']),
                 mnames=np.array(s.names['movers']), marks=np.array(s.marks, int), mrows=s.mrows.cpu().numpy(),
                 pl=s.pl, meta=repr(s.meta))

    def close(s):
        s.save(); s.log.close()
        print(f'recorded {len(s.P)} tics -> {s.path}, log {s.logpath}', flush=True)


def restore(c, x, rec, t, pl, mrows):
    """Put tic t's recorded inputs into x (from exp/recs/rec_*.npz)."""
    pch = torch.tensor([c.inputs[str(k)] for k in rec['pnames']], device=x.device)
    mch = torch.tensor([c.inputs[str(k)] for k in rec['mnames']], device=x.device)
    x[pl, pch] = torch.as_tensor(rec['P'][t], device=x.device, dtype=x.dtype)
    x[mrows[:, None], mch[None, :]] = torch.as_tensor(rec['M'][t], device=x.device, dtype=x.dtype)
    if 'snames' in rec and len(rec['snames']):                 # the sectors' state (doors, lifts)
        sch = torch.tensor([c.inputs[str(k)] for k in rec['snames']], device=x.device)
        lay = af.layout(c); sr = torch.arange(lay['sec'], lay['sec'] + rec['S'].shape[1], device=x.device)
        x[sr[:, None], sch[None, :]] = torch.as_tensor(rec['S'][t], device=x.device, dtype=x.dtype)
    if 'knames' in rec and len(rec['knames']) and rec['K'].shape[1]:   # the pickups taken, switches pressed
        kch = torch.tensor([c.inputs[str(k)] for k in rec['knames']], device=x.device)
        kr = torch.as_tensor(rec['krows'], device=x.device)
        x[kr[:, None], kch[None, :]] = torch.as_tensor(rec['K'][t], device=x.device, dtype=x.dtype)
