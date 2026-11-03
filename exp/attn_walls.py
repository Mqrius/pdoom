"""Can one stock Qwen3.5 full-attention layer find, for every screen column, the nearest wall its ray hits?

Walls are tokens; screen columns are tokens after them. Query = "I am column x" (a thermometer code),
key = "I cover columns [xa, xb) and my inverse depth there is a + b*u". The softmax picks the max score,
so the nearest covering wall wins. This experiment computes the per-frame wall keys in numpy (later they
come from MLP layers at the wall tokens) and checks the stock attention module against brute force.
"""
import sys, time, numpy as np, torch
sys.path.insert(0, '.')
import transformers.models.qwen3_5.modeling_qwen3_5 as qm
from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
from wad import Wad
from world import Level
from scene import camera_inputs

W = 160                       # screen columns
M, G = 1000.0, 1.0            # cover bonus must beat any inverse depth: the line (not segment) can pass near the camera
INV = 64.0                    # inverse depth scale (map units)
D = 448                       # head dim; first 25% is rotated by RoPE and left at zero
R0 = int(D * 0.25)            # our features start here
QT, QC, Q1, QU, QK = R0, R0 + W, R0 + 2 * W, R0 + 2 * W + 1, R0 + 2 * W + 2   # query/key layout, QK = norm pad
H = 2 * D + 6                 # hidden: [0..D) wall key, [D..2D) column query, then value, ballast, norm pad
VAL, BAL, PAD = 2 * D, 2 * D + 3, 2 * D + 4
dev = 'cuda' if torch.cuda.is_available() else 'cpu'
DT = getattr(torch, sys.argv[2]) if len(sys.argv) > 2 else torch.float32
MODE = sys.argv[3] if len(sys.argv) > 3 else 'line'   # 'line': bonus + a + b*u;  'cum': exact per-column score
VALS = 3                                              # wall id in base 16 over 3 channels: exact even in bf16

wad = 'wad_in/freedoom-0.13.0/freedoom1.wad'
m = Wad(wad).map('E1M1'); lv = Level(wad)
V = np.array(m['V'], float); A = V[[l[0] for l in m['L']]]; B = V[[l[1] for l in m['L']]]; NL = len(A)


def truth(P, ang, u):
    """Brute force: nearest line crossed by each column's ray, and its inverse depth."""
    d = np.stack([np.cos(ang) - u * np.sin(ang), np.sin(ang) + u * np.cos(ang)], 1)
    E_ = B - A; AP = A[None] - P
    den = d[:, 0:1] * E_[None, :, 1] - d[:, 1:2] * E_[None, :, 0]
    with np.errstate(divide='ignore', invalid='ignore'):
        t = (AP[..., 0] * E_[None, :, 1] - AP[..., 1] * E_[None, :, 0]) / den
        s = (AP[..., 0] * d[:, 1:2] - AP[..., 1] * d[:, 0:1]) / den
    hit = (t > 1e-6) & (s >= 0) & (s <= 1)
    tt = np.where(hit, t, np.inf)
    return hit, tt.argmin(1), tt


def wall_keys(P, ang, u, hit):
    """Per-frame key of every wall: thermometer edges of its covered column range, and inverse depth a + b*u."""
    k = np.zeros((NL, D))
    f = np.array([np.cos(ang), np.sin(ang)]); l = np.array([-np.sin(ang), np.cos(ang)])
    for j in range(NL):
        cols = np.where(hit[:, j])[0]
        E_ = B[j] - A[j]; n = np.array([E_[1], -E_[0]]); c = n @ A[j]
        dist = c - n @ P
        if abs(dist) < 1.0 or not len(cols): continue        # seen edge-on (camera on the line), or off screen
        a, b = n @ f / dist * INV, n @ l / dist * INV        # 1/t = (n.f + u n.l) / (c - n.P), exact in u
        xa, xb = cols.min(), cols.max() + 1                     # rays hitting a segment form one interval
        if MODE == 'line':
            k[j, QT + xa] += M
            if xb < W: k[j, QT + xb] -= M
            k[j, Q1], k[j, QU] = G * a, G * b
        else:
            # thermometer . key = cumulative sum, so the key can spell out any per-column score:
            # 1 + inverse depth where the wall covers the column, exactly 0 elsewhere. No big bonus needed.
            fx = np.zeros(W + 1); fx[xa:xb] = 1.0 + G * (a + b * u[xa:xb])
            k[j, QT:QT + W] = np.diff(np.r_[0.0, fx[:W]])
    pad = np.sqrt(np.maximum((k ** 2).sum(1).max() * 1.01 - (k ** 2).sum(1), 0))
    k[:, QK] = pad                                            # every key the same length, so k_norm is uniform
    return k


def column_queries(u):
    q = np.zeros((W, D))
    for x in range(W):
        q[x, QT:QT + x + 1] = 1.0                            # thermometer: [x >= k]
        q[x, QC + x + 1:QC + W] = 1.0                        # complement: every query has exactly W ones
    q[:, Q1] = 1.0; q[:, QU] = u
    return q


def build(beta):
    cfg = Qwen3_5TextConfig(vocab_size=8, hidden_size=H, intermediate_size=8, num_hidden_layers=1,
                            layer_types=['full_attention'], num_attention_heads=1, num_key_value_heads=1,
                            head_dim=D, hidden_act='silu', dtype='float32')
    cfg._attn_implementation = 'sdpa'
    mod = qm.Qwen3_5TextModel(cfg).float().eval()
    with torch.no_grad():
        for p in mod.parameters(): p.zero_()
        a = mod.layers[0].self_attn
        eye = torch.eye(D)
        a.q_proj.weight[:D, D:2 * D] = eye                         # query half of q_proj
        a.q_proj.weight[D:, BAL] = 50.0                     # gate half: reads the ballast, so sigmoid(gate) = 1
        a.k_proj.weight[:, :D] = eye
        for i in range(VALS):
            a.v_proj.weight[i, VAL + i] = 1.0                   # value: the wall id, base-16 digits
            a.o_proj.weight[VAL + i, i] = 1.0
        a.q_norm.weight.fill_(beta - 1.0)                     # (1 + w) scales the query: softmax sharpness
        a.k_norm.weight.zero_()
    return mod.to(dev, DT)


def run(mod, x):
    n = len(x)
    with torch.no_grad():
        out = mod(inputs_embeds=torch.tensor(x, dtype=DT, device=dev)[None],
                  position_ids=torch.arange(n, device=dev)[None], use_cache=False).last_hidden_state[0]
    return out.float().cpu().numpy()


BALL = 100.0
pts = [(x, y) for (x, y, a, t, f) in m['T'] if lv.leaf_at(x, y) is not None]
rng = np.random.default_rng(0); pts = [pts[i] for i in rng.choice(len(pts), 30, replace=False)]
mod = build(beta=float(sys.argv[1]) if len(sys.argv) > 1 else 400.0)
tot = bad = real = 0; derr = []; t0 = time.time()
for (px, py) in pts:
    for ang in np.deg2rad(rng.uniform(0, 360, 4)):
        P = np.array([px, py], float)
        cam = camera_inputs(px, py, 0, ang, W, 1); u = cam['u']
        hit, near, tt = truth(P, ang, u)
        x = np.zeros((NL + W, H))
        x[:NL, :D] = wall_keys(P, ang, u, hit); ids = np.arange(NL) + 1; x[:NL, VAL:VAL + 3] = np.stack([ids // 256, ids // 16 % 16, ids % 16], 1)
        x[NL:, D:2 * D] = column_queries(u); x[:, BAL] = BALL
        nrm = (x ** 2).sum(1); x[:, PAD] = np.sqrt(nrm.max() * 1.01 - nrm)   # equal hidden norms: same layernorm scale
        r = np.sqrt(nrm.max() * 1.01 / H)                       # the input layernorm divides values by this
        o = run(mod, x)[NL:]
        dig = o[:, VAL:VAL + 3] / o[:, BAL:BAL + 1] * BALL * r  # selected id digits, undoing both norms' scales
        sel = dig @ np.array([256.0, 16.0, 1.0])
        pred = (np.rint(dig) @ np.array([256, 16, 1])).astype(int) - 1
        clean = np.abs(dig - np.rint(dig)).max(1) < 0.2
        tmin = tt[np.arange(W), near]
        # a wrong id is harmless if that wall sits at the same depth (corners, collinear neighbours)
        same_depth = clean & (pred >= 0) & (pred < NL) & (np.abs(tt[np.arange(W), np.clip(pred, 0, NL - 1)] / tmin - 1) < 1e-3)
        # a blend is harmless if every wall tied at the nearest depth (the softmax averages exact ties)
        ties = (np.abs(tt / tmin[:, None] - 1) < 1e-3).sum(1) > 1
        wr = (pred != near) & clean & (pred >= 0) & (pred < NL)
        derr.extend((tt[np.arange(W), np.clip(pred, 0, NL - 1)][wr] / tmin[wr] - 1).tolist())
        tot += W; bad += int((pred != near).sum())
        real += int(((pred != near) & ~same_depth & ~(~clean & ties)).sum())
        
print(f'{tot} columns, {len(pts) * 4} views: different id in {bad} ({100 * bad / tot:.3f}%), '
      f'visibly wrong (different depth, not a tie) in {real} ({100 * real / tot:.3f}%), {time.time() - t0:.1f}s on {dev}')
d = np.array(derr); print("of those:", int(np.isnan(d).sum()), "columns where the ray hits nothing,", int(np.isinf(d).sum()), "picks of a wall not covering the column"); d = d[np.isfinite(d) & (d > 1e-3)]
if len(d): print(f'wrong clean picks: depth off by median {100*np.median(d):.2f}%, p90 {100*np.percentile(d, 90):.2f}%, max {100*d.max():.1f}%')
