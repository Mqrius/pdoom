"""2.5D visibility in a stock Qwen3_5TextModel, with the map as tokens rather than weights.

Sequence: [walls][screen columns][pixels]. Layers:
  1..K   peel k: every column attends to the nearest wall its ray crosses that it has not listed yet, and
         stores it in list slot k (the attention value also ticks the wall off the column's checklist).
         The MLP turns the wall's per-frame coefficients into this column's height thresholds.
  K+1    each pixel attends to its own column and copies the list; the MLP tests the pixel against each slot.
  K+2    first slot that stops the ray.
  K+3    output: that wall's id, and whether the pixel shows its floor, its ceiling or the wall itself.
Wall templates (which columns a wall covers, its per-frame coefficients) are computed in numpy for now.
"""
import sys, time, numpy as np, torch
sys.path.insert(0, '.')
import transformers.models.qwen3_5.modeling_qwen3_5 as qm
from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
from wad import Wad
from world import Level
from scene import camera_inputs

W, HT = int(sys.argv[1]), int(sys.argv[2])            # screen size
K = int(sys.argv[3])                                   # list length: walls crossed before the ray is stopped
DT = getattr(torch, sys.argv[4]) if len(sys.argv) > 4 else torch.float32
dev = 'cuda'
BETA, LAM, G2, S, BALL = 300000.0, 20.0, 50.0, 8000.0, 1e4
INV = 64.0
BIG = 50.0                                             # threshold meaning "always below" (one-sided walls)

wad = 'wad_in/freedoom-0.13.0/freedoom1.wad'
mp = Wad(wad).map('E1M1'); lv = Level(wad)
Vx = np.array(mp['V'], float); LD = mp['L']; NL = len(LD)
A = Vx[[l[0] for l in LD]]; B = Vx[[l[1] for l in LD]]
SEC = mp['S']; SD = mp['D']
side_sec = lambda sd: SEC[SD[sd]['sec']] if sd != -1 else None

# ---------------------------------------------------------------- channel layout
D = 2048; R0 = D // 4                                  # head dim; RoPE rotates [0, R0), left at zero
QT, QC, QX, QK = R0, R0 + W, R0 + 2 * W, R0 + 2 * W + NL   # thermometer, complement, checklist, key pad
assert QK < D
ch = {}
def alloc(name, n):
    ch[name] = (alloc.n, alloc.n + n); alloc.n += n
alloc.n = 0
for nm, n in [('ball', 1), ('wkey', D), ('therm', 2 * W), ('check', NL), ('wone', NL), ('wdig', 3), ('wth', 8),
              ('slot', 11 * K), ('px', W), ('pv', 1), ('pslot', 7 * K), ('test', 4 * K), ('first', K), ('out', 5),
              ('iscol', 1), ('ispix', 1), ('wpad', 1)]:
    alloc(nm, n)
H = alloc.n
c0 = lambda nm: ch[nm][0]
print('hidden', H, 'head dim', D, 'layers', K + 3)


# ---------------------------------------------------------------- per-frame inputs (numpy)
def frame(px, py, eye, ang):
    cam = camera_inputs(px, py, eye, ang, W, HT)
    u = cam['u'].reshape(HT, W)[0]; v = cam['v'].reshape(HT, W)[:, 0]
    P = np.array([px, py], float)
    f = np.array([np.cos(ang), np.sin(ang)]); l = np.array([-np.sin(ang), np.cos(ang)])
    d = f[None] + u[:, None] * l[None]
    E_ = B - A; AP = A[None] - P
    den = d[:, 0:1] * E_[None, :, 1] - d[:, 1:2] * E_[None, :, 0]
    with np.errstate(divide='ignore', invalid='ignore'):
        t = (AP[..., 0] * E_[None, :, 1] - AP[..., 1] * E_[None, :, 0]) / den
        s = (AP[..., 0] * d[:, 1:2] - AP[..., 1] * d[:, 0:1]) / den
    hit = (t > 1e-6) & (s >= 0) & (s <= 1)
    # per-wall heights as seen from the camera's side
    lo = np.full(NL, BIG); hi = np.full(NL, BIG); ff = np.zeros(NL); fc = np.zeros(NL); onesided = np.zeros(NL, bool)
    for j, L in enumerate(LD):
        right = E_[j, 0] * (P[1] - A[j, 1]) - E_[j, 1] * (P[0] - A[j, 0]) < 0
        fr, bk = (side_sec(L[5]), side_sec(L[6])) if right else (side_sec(L[6]), side_sec(L[5]))
        if fr is None: fr, bk = bk, None
        ff[j], fc[j] = fr['f'], fr['c']
        if bk is None: onesided[j] = True
        else: lo[j], hi[j] = max(fr['f'], bk['f']), min(fr['c'], bk['c'])
    # ---- truth: per pixel, first crossed line that stops the ray, and what part is seen
    tid = np.full((HT, W), -1); tpart = np.zeros((HT, W), int)
    for c in range(W):
        idx = np.where(hit[c])[0]; idx = idx[np.argsort(t[c, idx])]
        z = eye + v[:, None] * t[c, idx][None]
        blk = onesided[idx][None] | (z < lo[idx][None]) | (z > hi[idx][None])
        has = blk.any(1); k = blk.argmax(1)
        j = idx[k]; zz = z[np.arange(HT), k]
        tid[has, c] = j[has]
        tpart[:, c] = np.where(zz < ff[j], 1, np.where(zz > fc[j], 2, 0))
    # ---- wall tokens
    xw = np.zeros((NL, H))
    xw[:, c0('ball')] = BALL
    key = np.zeros((NL, D))
    for j in range(NL):
        cols = np.where(hit[:, j])[0]
        nrm = np.array([E_[j, 1], -E_[j, 0]]); cc = nrm @ A[j]; dist = cc - nrm @ P
        key[j, QX + j] = -LAM                                     # ticked off the checklist: drops out
        if abs(dist) < 1e-6 or not len(cols): continue
        ia, ib = nrm @ f / dist, nrm @ l / dist                   # true inverse depth = ia + ib * u
        xa, xb = cols.min(), cols.max() + 1
        fx = np.zeros(W); fx[xa:xb] = 1.0 + INV * (ia + ib * u[xa:xb])
        key[j, QT:QT + W] = np.diff(np.r_[0.0, fx])
        th = []
        for h in (lo[j], hi[j], ff[j], fc[j]):                     # thresholds on v: (h - eye) * inverse depth
            th += ([BIG, 0.0] if h == BIG else [(h - eye) * ia, (h - eye) * ib])
        if onesided[j]: th[0:4] = [BIG, 0.0, BIG, 0.0]
        xw[j, c0('wth'):c0('wth') + 8] = th
    kn = (key ** 2).sum(1); key[:, QK] = np.sqrt(kn.max() * 1.01 - kn)    # equal key lengths
    xw[:, c0('wkey'):c0('wkey') + D] = key
    xw[np.arange(NL), c0('wone') + np.arange(NL)] = 1.0
    ids = np.arange(NL) + 1
    xw[:, c0('wdig'):c0('wdig') + 3] = np.stack([ids // 256, ids // 16 % 16, ids % 16], 1)
    hn = (xw ** 2).sum(1); xw[:, c0('wpad')] = np.sqrt(hn.max() * 1.01 - hn)
    # ---- column tokens
    xc = np.zeros((W, H)); xc[:, c0('ball')] = BALL; xc[:, c0('iscol')] = 1.0
    for x in range(W):
        xc[x, c0('therm'):c0('therm') + x + 1] = 1.0
        xc[x, c0('therm') + W + x + 1:c0('therm') + 2 * W] = 1.0
    # ---- pixel tokens
    xp = np.zeros((HT * W, H)); xp[:, c0('ball')] = BALL; xp[:, c0('ispix')] = 1.0
    yy, xx = np.mgrid[0:HT, 0:W]
    xp[np.arange(HT * W), c0('px') + xx.ravel()] = 1.0
    xp[:, c0('pv')] = v[yy.ravel()]
    return np.concatenate([xw, xc, xp]), tid, tpart, u


# ---------------------------------------------------------------- weights
def build():
    cfg = Qwen3_5TextConfig(vocab_size=8, hidden_size=H, intermediate_size=4 * W, num_hidden_layers=K + 3,
                            layer_types=['full_attention'] * (K + 3), num_attention_heads=1, num_key_value_heads=1,
                            head_dim=D, hidden_act='silu', dtype='float32')
    cfg._attn_implementation = 'sdpa'
    mod = qm.Qwen3_5TextModel(cfg).float().eval()
    gain = BALL / np.sqrt(H)                              # RMSNorm (1 + w): keeps the ballast at BALL
    u = [float(z) for z in camera_inputs(0, 0, 0, 0.0, W, 1)['u']]
    with torch.no_grad():
        for p in mod.parameters(): p.zero_()
        mod.norm.weight.fill_(gain - 1)
        cb = lambda w, nm: w[:, c0('ball')]                 # constant term: coefficient on the ballast
        for li, lay in enumerate(mod.layers):
            lay.input_layernorm.weight.fill_(gain - 1); lay.post_attention_layernorm.weight.fill_(gain - 1)
            a = lay.self_attn; q, gq = a.q_proj.weight[:D], a.q_proj.weight[D:]
            a.k_norm.weight.zero_()
            mg, mu, md = lay.mlp.gate_proj.weight, lay.mlp.up_proj.weight, lay.mlp.down_proj.weight
            if li < K:                                      # ---- peel k
                k = li
                q[QT:QT + 2 * W, c0('therm'):c0('therm') + 2 * W] = torch.eye(2 * W)
                q[QX:QX + NL, c0('check'):c0('check') + NL] = torch.eye(NL)
                a.q_norm.weight.fill_(BETA - 1)
                a.k_proj.weight[:, c0('wkey'):c0('wkey') + D] = torch.eye(D)
                a.v_proj.weight[:NL, c0('wone'):c0('wone') + NL] = torch.eye(NL)
                a.v_proj.weight[NL:NL + 11, c0('wdig'):c0('wdig') + 11] = torch.eye(11)   # wdig, wth are adjacent
                a.o_proj.weight[c0('check'):c0('check') + NL, :NL] = torch.eye(NL)
                s0 = c0('slot') + 11 * k
                a.o_proj.weight[s0:s0 + 11, NL:NL + 11] = torch.eye(11)
                gq[:, c0('iscol')] = 50.0; gq[:, c0('ball')] = -25.0 / BALL         # only columns update
                # MLP: threshold_h = A_h + B_h * u_x, with u_x picked by the column's one-hot (gated, no multiply)
                n = 0
                for h in range(4):
                    Ach, Bch = s0 + 3 + 2 * h, s0 + 4 + 2 * h
                    for c in range(W):
                        t0 = c0('therm')
                        mg[n, t0 + c] = G2
                        if c + 1 < W: mg[n, t0 + c + 1] = -G2
                        mg[n, c0('ball')] = -0.5 * G2 / BALL
                        mu[n, Bch] = u[c] * 2 / G2
                        md[Ach, n] = 1.0
                        n += 1
            elif li == K:                                   # ---- pixel reads its column's list
                t0 = c0('therm')
                for c in range(W):
                    q[R0 + c, c0('px') + c] = 1.0
                    a.k_proj.weight[R0 + c, t0 + c] = 1.0
                    if c + 1 < W: a.k_proj.weight[R0 + c, t0 + c + 1] = -1.0
                a.q_norm.weight.fill_(BETA - 1)
                for k in range(K):
                    s0, p0 = c0('slot') + 11 * k, c0('pslot') + 7 * k
                    for i, src in enumerate([0, 1, 2, 3, 5, 7, 9]):   # 3 digits, then the four thresholds
                        a.v_proj.weight[7 * k + i, s0 + src] = 1.0
                        a.o_proj.weight[p0 + i, 7 * k + i] = 1.0
                gq[:, c0('ispix')] = 50.0; gq[:, c0('ball')] = -25.0 / BALL
                # MLP: four tests per slot, step(z) = silu(S z + .5) - silu(S z - .5): exactly 0.5 at z = 0,
                # so a pixel only flips when its centre is truly on the edge
                n = 0
                for k in range(K):
                    p0 = c0('pslot') + 7 * k
                    for h, sg in ((0, 1), (1, -1), (2, 1), (3, -1)):   # lo: v < th; hi: v > th; floor; ceiling
                        for off, coef in ((0.5, 1.0), (-0.5, -1.0)):
                            mg[n, p0 + 3 + h] = S * sg; mg[n, c0('pv')] = -S * sg
                            mg[n, c0('ball')] = off / BALL; mu[n, c0('ball')] = 1.0 / BALL
                            md[c0('test') + 4 * k + h, n] = coef; n += 1
            elif li == K + 1:                               # ---- first slot that stops the ray
                n = 0
                for k in range(K):
                    for off, coef in ((7.0, 1.0), (6.0, -1.0)):
                        # blocked_k - sum of earlier blocked - 0.5, sharp; blocked = lo test + hi test
                        for i in range(k + 1):
                            if i == k == K - 1: continue    # the last slot always stops the ray: no holes, just fuzz
                            sgn = 1.0 if i == k else -1.0
                            mg[n, c0('test') + 4 * i + 0] = 100.0 * sgn
                            mg[n, c0('test') + 4 * i + 1] = 100.0 * sgn
                        last = 100.0 if k == K - 1 else 0.0
                        mg[n, c0('ball')] = (-50.0 + last + off) / BALL; mu[n, c0('ball')] = 1.0 / BALL
                        md[c0('first') + k, n] = coef; n += 1
            elif li == K + 2:                               # ---- output: id digits, floor flag, ceiling flag
                n = 0
                for k in range(K):
                    p0 = c0('pslot') + 7 * k
                    for i in range(3):                      # digit of the first stopping slot (gated copy)
                        mg[n, c0('first') + k] = G2; mg[n, c0('ball')] = -0.5 * G2 / BALL
                        mu[n, p0 + i] = 2 / G2; md[c0('out') + i, n] = 1.0; n += 1
                    for flag, tst in ((3, 2), (4, 3)):      # first_k AND floor test / ceiling test
                        for off, coef in ((7.0, 1.0), (6.0, -1.0)):
                            mg[n, c0('first') + k] = 100.0; mg[n, c0('test') + 4 * k + tst] = 100.0
                            mg[n, c0('ball')] = (-150.0 + off) / BALL; mu[n, c0('ball')] = 1.0 / BALL
                            md[c0('out') + flag, n] = coef; n += 1
    return mod.to(dev, DT)


def run(mod, x):
    with torch.no_grad():
        o = mod(inputs_embeds=torch.tensor(x, dtype=DT, device=dev)[None],
                position_ids=torch.arange(len(x), device=dev)[None], use_cache=False).last_hidden_state[0]
    return o.float().cpu().numpy()


if __name__ == '__main__':
    t0 = time.time(); mod = build(); print('built', round(time.time() - t0, 1), 's', flush=True)
    pts = [(x, y) for (x, y, a, t, f) in mp['T'] if lv.leaf_at(x, y) is not None]
    rng = np.random.default_rng(0); pts = [pts[i] for i in rng.choice(len(pts), int(sys.argv[5]) if len(sys.argv) > 5 else 6, replace=False)]
    tot = idbad = partbad = unres = 0; tt = 0.0
    for (px, py) in pts:
        eye = lv.leaf_at(px, py)['sec']['f'] + 41
        ang = rng.uniform(0, 2 * np.pi)
        x, tid, tpart, _ = frame(px, py, eye, ang)
        torch.cuda.synchronize(); t1 = time.time(); o = run(mod, x); torch.cuda.synchronize(); tt += time.time() - t1
        op = o[NL + W:]; sc = BALL / op[:, c0('ball')]
        dig = op[:, c0('out'):c0('out') + 3] * sc[:, None]
        pid = (np.rint(dig) @ np.array([256, 16, 1])).astype(int) - 1
        fl = op[:, c0('out') + 3] * sc > 0.5; ce = op[:, c0('out') + 4] * sc > 0.5
        ppart = np.where(fl, 1, np.where(ce, 2, 0))
        tid_, tpart_ = tid.ravel(), tpart.ravel()
        tot += len(pid); unres += int((pid < 0).sum())
        idbad += int(((pid != tid_) & (pid >= 0)).sum()); partbad += int(((ppart != tpart_) & (pid >= 0)).sum())
        np.savez('exp/last_frame.npz', pid=pid.reshape(HT, W), ppart=ppart.reshape(HT, W), tid=tid, tpart=tpart)
    print(f'{tot} pixels, {len(pts)} views, K={K}, {DT}: unresolved {100*unres/tot:.2f}%, '
          f'different wall {100*idbad/tot:.2f}%, different part {100*partbad/tot:.2f}%, forward {tt/len(pts):.2f}s/frame')
