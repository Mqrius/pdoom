"""Qwen3.5 (text) decoding as one GPU graph a token (the commentator's speed; NOTES 'Qwen: making it cheap').
transformers' decode launches ~1,500 small kernels a token and is CPU-bound (45.8 ms, 40.6 of it issuing them).
Here the state has fixed shapes, so one token's whole forward is recorded once and replayed:
- a linear-attention (Gated DeltaNet) layer: the conv's last 3 inputs and the recurrent matrix (32 x 128 x 128, fp32);
- a full-attention layer: key and value buffers for TMAX positions; the position is a GPU counter, the RoPE angles
  a table indexed by it, the keys past it masked.
prefill(ids) runs a sequence eagerly (the chunked delta rule from transformers); step() feeds the token in
s.tok_in and leaves the logits in s.logits; snapshot() / restore() copy the whole state (the cached system prompt).
Same weights as the transformers model (it is passed in); qfast_check.py compares the logits with it."""
import torch, torch.nn.functional as F
from transformers.models.qwen3_5 import modeling_qwen3_5 as hq

TMAX = 6144                                                    # (doc style's prompts reach ~2,300 tokens)


def rms0(x, w, eps):                     # Qwen3_5RMSNorm (zero-centred weight), in fp32, back to x's dtype
    xf = x.float(); return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps) * (1.0 + w.float())).to(x.dtype)


class FastQwen:
    def __init__(s, model, tmax=TMAX):
        s.m = model; s.cfg = cfg = model.config; s.tmax = tmax
        s.layers = model.model.layers; s.dev = next(model.parameters()).device; s.dt = next(model.parameters()).dtype
        s.eps = cfg.rms_norm_eps
        s.full = [i for i, t in enumerate(cfg.layer_types) if t == 'full_attention']
        s.lin = [i for i, t in enumerate(cfg.layer_types) if t == 'linear_attention']
        s.hd, s.nh, s.nkv = cfg.head_dim, cfg.num_attention_heads, cfg.num_key_value_heads
        s.rot = int(s.hd * cfg.rope_parameters.get('partial_rotary_factor', 1.0))
        inv = 1.0 / (cfg.rope_parameters['rope_theta'] ** (torch.arange(0, s.rot, 2, dtype=torch.float32) / s.rot))
        fr = torch.arange(tmax, dtype=torch.float32)[:, None] * inv[None, :]
        emb = torch.cat([fr, fr], -1)                            # (text: the three mrope grids are the same position)
        s.cos, s.sin = emb.cos().to(s.dev, s.dt), emb.sin().to(s.dev, s.dt)
        L0 = s.layers[s.lin[0]].linear_attn
        s.kd, s.vd = L0.key_dim, L0.value_dim; s.nvh, s.nkh = L0.num_v_heads, L0.num_k_heads
        s.dk, s.dv = L0.head_k_dim, L0.head_v_dim; s.K = L0.conv_kernel_size; s.cdim = L0.conv_dim
        z = lambda *sh, dt=s.dt: torch.zeros(*sh, device=s.dev, dtype=dt)
        s.conv = {i: z(s.cdim, s.K - 1) for i in s.lin}
        s.S = {i: z(s.nvh, s.dk, s.dv, dt=torch.float32) for i in s.lin}
        s.kc = {i: z(s.nkv, tmax, s.hd) for i in s.full}; s.vc = {i: z(s.nkv, tmax, s.hd) for i in s.full}
        s.pos = torch.zeros((), device=s.dev, dtype=torch.long)
        s.tok_in = torch.zeros(1, device=s.dev, dtype=torch.long)
        s.logits = None; s.graph = None; s.ar = torch.arange(tmax, device=s.dev)

    # ---- state
    def _bufs(s):
        return [s.pos] + [s.conv[i] for i in s.lin] + [s.S[i] for i in s.lin] + [s.kc[i] for i in s.full] + [s.vc[i] for i in s.full]

    def reset(s):
        for b in s._bufs(): b.zero_()

    def snapshot(s):
        n = int(s.pos)                                           # (the key buffers only up to the position)
        return dict(pos=n, conv={i: s.conv[i].clone() for i in s.lin}, S={i: s.S[i].clone() for i in s.lin},
                    kc={i: s.kc[i][:, :n].clone() for i in s.full}, vc={i: s.vc[i][:, :n].clone() for i in s.full})

    def restore(s, sn):
        n = sn['pos']; s.pos.fill_(n)
        for i in s.lin: s.conv[i].copy_(sn['conv'][i]); s.S[i].copy_(sn['S'][i])
        for i in s.full: s.kc[i][:, :n].copy_(sn['kc'][i]); s.vc[i][:, :n].copy_(sn['vc'][i])

    # ---- the layers (T tokens at positions pos .. pos + T - 1; T == 1 in the recorded step)
    def _attn(s, i, x, T, p0):
        A = s.layers[i].self_attn
        q, gate = torch.chunk(A.q_proj(x).view(T, s.nh, 2 * s.hd), 2, dim=-1)
        gate = gate.reshape(T, -1)
        q = rms0(q, A.q_norm.weight, s.eps); k = rms0(A.k_proj(x).view(T, s.nkv, s.hd), A.k_norm.weight, s.eps)
        v = A.v_proj(x).view(T, s.nkv, s.hd)
        idx = p0 + torch.arange(T, device=s.dev)
        c, sn = s.cos[idx][:, None, :], s.sin[idx][:, None, :]
        rot = lambda t: torch.cat([t[..., :s.rot] * c + hq.rotate_half(t[..., :s.rot]) * sn, t[..., s.rot:]], -1)
        q, k = rot(q), rot(k)
        s.kc[i].index_copy_(1, idx, k.transpose(0, 1)); s.vc[i].index_copy_(1, idx, v.transpose(0, 1))
        g = s.nh // s.nkv
        kk = s.kc[i].repeat_interleave(g, 0); vv = s.vc[i].repeat_interleave(g, 0)   # (nh, tmax, hd)
        sc = torch.matmul(q.transpose(0, 1), kk.transpose(1, 2)) * (s.hd ** -0.5)     # (nh, T, tmax)
        sc = sc.masked_fill(s.ar[None, None, :] > idx[None, :, None], float('-inf'))
        pr = torch.softmax(sc, -1, dtype=torch.float32).to(s.dt)
        o = torch.matmul(pr, vv).transpose(0, 1).reshape(T, -1)
        return A.o_proj(o * torch.sigmoid(gate))

    def _lin(s, i, x, T):
        D = s.layers[i].linear_attn
        qkv = D.in_proj_qkv(x)                                   # (T, cdim)
        zz = D.in_proj_z(x).view(T, s.nvh, s.dv); b = D.in_proj_b(x); a = D.in_proj_a(x)
        seq = torch.cat([s.conv[i], qkv.transpose(0, 1)], 1)     # (cdim, K - 1 + T): a causal depthwise conv, SiLU
        w = D.conv1d.weight[:, 0]                                # (cdim, K)
        # (K shifted multiply-adds, not F.conv1d: on ROCm that goes to MIOpen, which compiles and tunes a kernel for
        # every new length; a long prompt hung there for 20 minutes, 2026-11-06)
        y = seq[:, 0:T] * w[:, 0:1]
        for j in range(1, s.K): y = y + seq[:, j:j + T] * w[:, j:j + 1]
        y = F.silu(y)                                            # (cdim, T)
        s.conv[i].copy_(seq[:, -(s.K - 1):])
        y = y.transpose(0, 1)
        q, k, v = torch.split(y, [s.kd, s.kd, s.vd], -1)
        q = q.reshape(1, T, s.nkh, s.dk); k = k.reshape(1, T, s.nkh, s.dk); v = v.reshape(1, T, s.nvh, s.dv)
        beta = b.sigmoid()[None]; g = (-D.A_log.float().exp() * F.softplus(a.float() + D.dt_bias))[None]
        r = s.nvh // s.nkh
        if r > 1: q = q.repeat_interleave(r, 2); k = k.repeat_interleave(r, 2)
        if T == 1:                                               # one token: the recurrence, in place
            qf = hq.l2norm(q[0, 0].float(), dim=-1, eps=1e-6) / (s.dk ** 0.5); kf = hq.l2norm(k[0, 0].float(), dim=-1, eps=1e-6)
            vf = v[0, 0].float(); S = s.S[i]
            S.mul_(g[0, 0].exp()[:, None, None])
            mem = (S * kf[:, :, None]).sum(-2)
            dl = (vf - mem) * beta[0, 0].float()[:, None]
            S.add_(kf[:, :, None] * dl[:, None, :])
            o = (S * qf[:, :, None]).sum(-2)[None, None].to(s.dt)   # (1, 1, nvh, dv)
        else:
            o, last = hq.torch_chunk_gated_delta_rule(q, k, v, g=g, beta=beta, initial_state=s.S[i][None],
                                                      output_final_state=True, use_qk_l2norm_in_kernel=True)
            s.S[i].copy_(last[0])
        o = D.norm(o.reshape(-1, s.dv), zz.reshape(-1, s.dv)).reshape(T, -1)
        return D.out_proj(o)

    def _forward(s, x, T, last_only=True):
        p0 = s.pos
        for i, Ly in enumerate(s.layers):
            h = rms0(x, Ly.input_layernorm.weight, s.eps)
            x = x + (s._attn(i, h, T, p0) if i in s.kc else s._lin(i, h, T))
            h = rms0(x, Ly.post_attention_layernorm.weight, s.eps)
            x = x + Ly.mlp(h)
        x = rms0(x[-1:] if last_only else x, s.m.model.norm.weight, s.eps)
        return s.m.lm_head(x)

    @torch.inference_mode()
    def prefill(s, ids):
        """ids: a list or 1-D tensor of token ids, appended at the current position; -> the last token's logits."""
        ids = torch.as_tensor(ids, device=s.dev).view(-1); T = ids.numel()
        assert int(s.pos) + T <= s.tmax, 'over TMAX'
        out = s._forward(s.m.model.embed_tokens(ids), T)[0]; s.pos.add_(T)
        return out

    @torch.inference_mode()
    def _step_eager(s):
        out = s._forward(s.m.model.embed_tokens(s.tok_in), 1)[0]; s.pos.add_(1); return out

    @torch.inference_mode()
    def step(s, tok=None):
        """One token (tok, or what is in s.tok_in) -> its logits (s.logits, overwritten by the next step)."""
        if tok is not None: s.tok_in.fill_(int(tok))
        if s.graph is None:
            sn = s.snapshot(); st = torch.cuda.Stream(); st.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(st):
                for _ in range(2): s.restore(sn); s._step_eager()   # (warm-up off the main stream)
            torch.cuda.current_stream().wait_stream(st); s.restore(sn)
            s.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(s.graph, capture_error_mode='thread_local'):   # (the game's thread keeps running)
                s.logits = s._step_eager()
            s.restore(sn)
        s.graph.replay()
        return s.logits
