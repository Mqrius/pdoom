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


def build_attn(c, kb=1e5):
    """Like build, but layers with an attend() get a real full-attention block (one head).

    q/k/v are the circuit's expressions on the normalised residual. Every key also gets a constant kb, so all keys
    have nearly the same length and k_norm rescales them uniformly; the query has 0 there. RoPE rotates the first
    quarter of the head, which stays zero."""
    from compiler import B
    attn_at = {a['layer']: a for a in c.attns}
    n = max(max(len(a['query']), len(a['value'])) for a in c.attns) + 1
    D = int(np.ceil(n / 0.75 / 64)) * 64; R0 = D // 4
    cfg = Qwen3_5TextConfig(vocab_size=8, hidden_size=c.H, intermediate_size=max(c.M, 1), num_hidden_layers=c.L,
                            num_attention_heads=1, num_key_value_heads=1, head_dim=D, hidden_act='silu',
                            layer_types=['full_attention' if L + 1 in attn_at else 'linear_attention' for L in range(c.L)],
                            linear_num_key_heads=1, linear_num_value_heads=1, linear_key_head_dim=2,
                            linear_value_head_dim=2, linear_conv_kernel_dim=4, dtype='float32')
    cfg._attn_implementation = 'sdpa'
    with torch.no_grad():
        model = m.Qwen3_5TextModel(cfg).float().eval()
        gain = c.rms_ref - 1.0
        for p in model.parameters(): p.zero_()
        model.norm.weight.fill_(gain)
        for i, lay in enumerate(model.layers):
            lay.input_layernorm.weight.fill_(gain); lay.post_attention_layernorm.weight.fill_(gain)
            L = i + 1
            if L in attn_at:
                at, a = attn_at[L], lay.self_attn
                q, g = a.q_proj.weight[:D], a.q_proj.weight[D:]
                for r, e in enumerate(at['query']):
                    for ch, co in e.items(): q[R0 + r, ch] = co
                for r, e in enumerate(at['key']):
                    for ch, co in e.items(): a.k_proj.weight[R0 + r, ch] = co
                a.k_proj.weight[D - 1, 0] = kb / B
                for ch, co in at['gate'].items(): g[:, ch] = co
                for r, e in enumerate(at['value']):
                    for ch, co in e.items(): a.v_proj.weight[r, ch] = co
                for r, ch in enumerate(at['chans']): a.o_proj.weight[ch, r] = 1.0
                # q_norm makes |q| = sqrt(D); score = q.k / sqrt(D) with |k| ~ kb, so (1 + w) = beta * kb / sqrt(D)
                # gives a score of beta * (q . k_raw) / |q_raw|
                a.q_norm.weight.fill_(at['beta'] * kb / D ** 0.5 - 1.0)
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
