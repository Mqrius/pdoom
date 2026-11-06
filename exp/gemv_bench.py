"""Batch-1 matrix-vector speed on this GPU (no game): gemv_bench.py. fp16 x (1, k) @ W (n, k)^T through torch
(rocBLAS) for Qwen3.5-4B's shapes, and a plain copy of the same bytes (the memory's own speed). -> DONE"""
import time, torch
def t(fn, n=50):
    for _ in range(5): fn()
    torch.cuda.synchronize(); t0 = time.perf_counter()
    for _ in range(n): fn()
    torch.cuda.synchronize(); return (time.perf_counter() - t0) / n
for n, k in ((8192, 2560), (9216, 2560), (2560, 9216), (4096, 2560), (248320, 2560)):
    W = torch.randn(n, k, device='cuda', dtype=torch.float16) * 0.02; x = torch.randn(1, k, device='cuda', dtype=torch.float16)
    a = t(lambda: torch.nn.functional.linear(x, W)); B = W.numel() * 2
    d = torch.empty_like(W); c = t(lambda: d.copy_(W))
    print(f'{n:6d} x {k:5d}: linear {1e3 * a:6.2f} ms = {B / a / 1e9:5.0f} GB/s; copy {2 * B / c / 1e9:5.0f} GB/s (read + write)', flush=True)
print('DONE')
