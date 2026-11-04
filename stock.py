"""Pour a compiled circuit into a real, unmodified transformers Qwen3_5TextModel."""
import inspect, torch, numpy as np
import transformers.models.qwen3_5.modeling_qwen3_5 as m
from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig


def build(c, k_heads=1, v_heads=1, kdim=2, vdim=2):
    cfg = Qwen3_5TextConfig(vocab_size=8, hidden_size=c.H, intermediate_size=c.M, num_hidden_layers=c.L,
                            num_attention_heads=1, num_key_value_heads=1, head_dim=8, hidden_act='silu',
                            layer_types=['linear_attention'] * c.L, linear_num_key_heads=k_heads,
                            linear_num_value_heads=v_heads, linear_key_head_dim=kdim, linear_value_head_dim=vdim,
                            linear_conv_kernel_dim=4, dtype='float32')
    cfg._attn_implementation = 'sdpa'
    with torch.no_grad():
        model = m.Qwen3_5TextModel(cfg).float().eval()
        gain = c.rms_ref - 1.0
        for p in model.parameters(): p.zero_()
        model.norm.weight.fill_(gain)
        for i, lay in enumerate(model.layers):
            lay.input_layernorm.weight.fill_(gain); lay.post_attention_layernorm.weight.fill_(gain)
            a = lay.linear_attn
            a.dt_bias.fill_(1.0); a.A_log.fill_(-50.0); a.norm.weight.fill_(1.0)
            a.conv1d.weight.zero_(); a.conv1d.weight[:, :, -1] = 1.0  # identity taps
            L = i + 1
            if L in c.mats:
                G, U, D = (t.to_dense() for t in c.mats[L])
                n = G.shape[0]
                lay.mlp.gate_proj.weight[:n] = G
                lay.mlp.up_proj.weight[:n] = U
                lay.mlp.down_proj.weight[:, :n] = D
    return model


def build_attn(c, kb=1e5, lazy=None):
    """Like build, but layers with attend()s get a real full-attention block, one head per attend.

    q/k/v are the circuit's expressions on the normalised residual. Every key also gets a constant kb, so all keys
    have nearly the same length and k_norm rescales them uniformly; the query has 0 there. RoPE rotates the first
    quarter of the head, which stays zero. The heads of a layer share q_norm and k_norm, so the norm is set for the
    layer's sharpest head and each other head gets a larger constant (kb * beta_max / beta): its keys come out of
    k_norm smaller by that factor, which is its own beta.
    lazy: a device. The layers are then made one at a time by model._fill(i), which engine.Engine calls and frees
    after reading: the same weights, never all dense at once (with several wide heads a layer is ~2 GB of zeros)."""
    from compiler import B
    attn_at = {}
    for a in c.attns: attn_at.setdefault(a['layer'], []).append(a)
    NH = max(len(v) for v in attn_at.values())
    n = max(max(len(a['query']), len(a['value'])) for a in c.attns) + 1
    D = int(np.ceil(n / 0.75 / 64)) * 64; R0 = D // 4
    cfg = Qwen3_5TextConfig(vocab_size=8, hidden_size=c.H, intermediate_size=max(c.M, 1), num_hidden_layers=c.L,
                            num_attention_heads=NH, num_key_value_heads=NH, head_dim=D, hidden_act='silu',
                            layer_types=['full_attention' if L + 1 in attn_at else 'linear_attention' for L in range(c.L)],
                            linear_num_key_heads=1, linear_num_value_heads=1, linear_key_head_dim=2,
                            linear_value_head_dim=2, linear_conv_kernel_dim=4, dtype='float32')
    cfg._attn_implementation = 'sdpa'
    gain = c.rms_ref - 1.0

    @torch.no_grad()
    def fill(todo):                                       # (index, layer) pairs, the layers' weights all zero
        for i, lay in todo:
            lay.input_layernorm.weight.fill_(gain); lay.post_attention_layernorm.weight.fill_(gain)
            L = i + 1
            if L in attn_at:
                a = lay.self_attn; bmax = max(at['beta'] for at in attn_at[L])
                for h, at in enumerate(attn_at[L]):
                    q, g = a.q_proj.weight[2 * h * D:2 * h * D + D], a.q_proj.weight[2 * h * D + D:2 * h * D + 2 * D]
                    kw, vw = a.k_proj.weight[h * D:h * D + D], a.v_proj.weight[h * D:h * D + D]
                    for r, e in enumerate(at['query']):
                        for ch, co in e.items(): q[R0 + r, ch] = co
                    for r, e in enumerate(at['key']):
                        for ch, co in e.items(): kw[R0 + r, ch] = co
                    kw[D - 1, 0] = kb * (bmax / at['beta']) / B
                    for ch, co in at['gate'].items(): g[:, ch] = co
                    for r, e in enumerate(at['value']):
                        for ch, co in e.items(): vw[r, ch] = co
                    for r, ch in enumerate(at['chans']): a.o_proj.weight[ch, h * D + r] = 1.0
                # q_norm makes |q| = sqrt(D); score = q.k / sqrt(D) with |k| ~ kb, so (1 + w) = beta * kb / sqrt(D)
                # gives a score of beta * (q . k_raw) / |q_raw|
                a.q_norm.weight.fill_(bmax * kb / D ** 0.5 - 1.0)
            else:
                a = lay.linear_attn
                a.dt_bias.fill_(1.0); a.A_log.fill_(-50.0); a.norm.weight.fill_(1.0)
                a.conv1d.weight.zero_(); a.conv1d.weight[:, :, -1] = 1.0
            if L in c.mats:
                G, U, Dn = (t.to_dense() for t in c.mats[L])
                k = G.shape[0]
                lay.mlp.gate_proj.weight[:k] = G
                lay.mlp.up_proj.weight[:k] = U
                lay.mlp.down_proj.weight[:, :k] = Dn

    with torch.no_grad():
        if lazy:                                          # layers on the meta device until model._fill(i)
            with torch.device('meta'): model = m.Qwen3_5TextModel(cfg)
            model.eval(); model.norm.to_empty(device=lazy); model.norm.weight.fill_(gain)

            def make(i):
                lay = model.layers[i]; lay.to_empty(device=lazy)
                with torch.no_grad():
                    for p_ in lay.parameters(): p_.zero_()
                fill([(i, lay)])
            model._fill = make

            def sparse(i):
                """Layer i's weights as non-zeros, never dense: what fill() writes, as {(row, col): value} per matrix
                (Engine reads these instead of scanning dense matrices: ~30 s at full res). Per head: q, g (its one
                gate row: every row of the dense gate is the same), k, v, o, and q_norm's value; the MLP as the
                compiler's sparse matrices; gain: the layer norms' value."""
                L = i + 1; out = dict(gain=gain, heads=None, mlp=c.mats.get(L))
                if L in attn_at:
                    bmax = max(at['beta'] for at in attn_at[L]); heads = []
                    for at in attn_at[L]:
                        q = {(R0 + r, ch): co for r, e in enumerate(at['query']) for ch, co in e.items()}
                        k = {(R0 + r, ch): co for r, e in enumerate(at['key']) for ch, co in e.items()}
                        k[(D - 1, 0)] = kb * (bmax / at['beta']) / B
                        v = {(r, ch): co for r, e in enumerate(at['value']) for ch, co in e.items()}
                        o = {(ch, r): 1.0 for r, ch in enumerate(at['chans'])}
                        g = {(0, ch): co for ch, co in at['gate'].items()}
                        heads.append(dict(q=q, k=k, v=v, o=o, g=g, qn=bmax * kb / D ** 0.5 - 1.0))
                    out['heads'] = heads
                return out
            model._sparse = sparse
            return model
        model = m.Qwen3_5TextModel(cfg).float().eval()
        for p in model.parameters(): p.zero_()
        model.norm.weight.fill_(gain)
        fill(enumerate(model.layers))
    return model


def build_tex(c, ball=1000.0):
    """Every read is a real DeltaNet head in its layer; its table is that head's starting state."""
    vd = max(c.states[r['name']].shape[1] for r in c.reads)
    kd = max(len(r['query']) for r in c.reads)
    model = build(c, kdim=kd, vdim=vd)
    states = {}
    with torch.no_grad():
        for r in c.reads:
            a = model.layers[r['layer'] - 1].linear_attn
            for i, qq in enumerate(r['query']):
                for ch, co in qq.items(): a.in_proj_qkv.weight[i, ch] = co * r.get('qscale', 1e3)
            a.in_proj_z.weight[:, 0] = r['gate'][0]
            gain = ball / vd ** 0.5 / torch.nn.functional.silu(torch.tensor(20.0))
            for j, ch in enumerate(r['chans']): a.out_proj.weight[ch, j + 1] = gain
            st = np.zeros((kd, vd), np.float32); t = c.states[r['name']]
            st[:len(t), :t.shape[1]] = t
            states[r['layer']] = torch.tensor(st)[None, None]
    return model, states


def forward_tex(model, x, states):
    """A plain forward with use_cache: each table is simply a DeltaNet head's starting state."""
    from transformers import DynamicCache
    cache = DynamicCache(config=model.config)
    for L, st in states.items():
        a = model.layers[L - 1].linear_attn
        cache.update_conv_state(torch.zeros(1, a.conv_dim, a.conv_kernel_size), L - 1, conv_kernel_size=a.conv_kernel_size)
        cache.update_recurrent_state(st, L - 1)
    with torch.no_grad():
        return model(inputs_embeds=x[None], past_key_values=cache, use_cache=True,
                     position_ids=torch.arange(len(x))[None],
                     attention_mask={'linear_attention': None, 'full_attention': None}).last_hidden_state[0]


def forward(model, x):
    with torch.no_grad():
        return model(inputs_embeds=x[None], use_cache=False).last_hidden_state[0]
