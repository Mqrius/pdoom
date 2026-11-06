"""Where a Qwen token's time goes (no game): qwen_prof.py. One decode step of exp/qwen.toml's model through
transformers: its wall time, the CPU's time to issue it (no sync), the kernels it launches and the GPU's busy time
(torch.profiler), the top kernels. -> DONE"""
import sys, time, torch
sys.path.insert(0, '.'); sys.path.insert(0, 'exp')
import commentator as cm
from torch.profiler import profile, ProfilerActivity
cfg = cm.load_cfg('exp/qwen.toml'); b = cm.Brain(cfg); m = b.model
ids = torch.tensor([b.enc('The quick brown fox jumps over the lazy dog. ' * 10)], device='cuda')
with torch.inference_mode():
    out = m(ids, use_cache=True); cache = out.past_key_values; tk = torch.tensor([[int(out.logits[0, -1].argmax())]], device='cuda')
    for _ in range(5): out = m(tk, past_key_values=cache, use_cache=True); cache = out.past_key_values
    torch.cuda.synchronize(); w = []; issue = []
    for _ in range(20):
        t0 = time.perf_counter(); out = m(tk, past_key_values=cache, use_cache=True); t1 = time.perf_counter()
        torch.cuda.synchronize(); t2 = time.perf_counter(); cache = out.past_key_values; issue.append(t1 - t0); w.append(t2 - t0)
    print(f'a token: {1000 * sum(w) / len(w):.1f} ms wall, {1000 * sum(issue) / len(issue):.1f} ms to issue (CPU)')
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as pr:
        for _ in range(3): out = m(tk, past_key_values=cache, use_cache=True); cache = out.past_key_values
        torch.cuda.synchronize()
ev = [e for e in pr.events() if e.device_type == torch.autograd.DeviceType.CUDA]
gpu = sum(e.device_time for e in ev) / 3 / 1000.0
print(f'kernels a token: {len(ev) / 3:.0f}, GPU busy {gpu:.1f} ms')
print(pr.key_averages().table(sort_by='device_time_total', row_limit=12, max_name_column_width=60))
print(f'weights {sum(p.numel() * p.element_size() for p in m.parameters()) / 1e9:.2f} GB')
print('DONE')
