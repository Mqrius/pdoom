"""The 4-bit kernel's speed (no game): q4_bench.py. Per Qwen3.5-4B shape: q4.Q4Linear on one row (the kernel) and on
200 rows (dequantize + matmul), against fp16 torch.linear; GB/s on the 4-bit bytes. -> DONE"""
import sys, time, torch
sys.path.insert(0, '.'); sys.path.insert(0, 'exp')
import q4
def t(fn, n=30):
    for _ in range(3): fn()
    torch.cuda.synchronize(); t0 = time.perf_counter()
    for _ in range(n): fn()
    torch.cuda.synchronize(); return (time.perf_counter() - t0) / n
for n, k in ((8192, 2560), (9216, 2560), (2560, 9216), (248320, 2560)):
    L = torch.nn.Linear(k, n, bias=False).cuda().half(); Q = q4.Q4Linear(L, {})
    x = torch.randn(1, k, device='cuda', dtype=torch.float16); X = torch.randn(200, k, device='cuda', dtype=torch.float16)
    a = t(lambda: Q(x)); f = t(lambda: L(x)); d = t(lambda: Q.weight16(), 5); p = t(lambda: Q(X), 5)
    err = float((Q.weight16().float() - q4.unpack(Q.P, Q.sc, Q.lo).float()).abs().max()); assert err < 1e-3, err   # (one fp16 rounding at most)
    B = Q.P.numel() + 2 * Q.sc.numel() * 2
    print(f'{n:6d} x {k:5d}: kernel {1e3 * a:6.2f} ms ({B / a / 1e9:4.0f} GB/s), fp16 linear {1e3 * f:5.2f} ms; '
          f'dequantize {1e3 * d:6.1f} ms, 200 rows {1e3 * p:6.1f} ms', flush=True)
    del L, Q
print('DONE')
