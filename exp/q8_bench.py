"""The 8-bit kernels (no game): q8_bench.py. Per Qwen3.5-4B shape: q4.Q8Linear on one row (the kernel) against the
dequantized matrix times x (correctness), the dequantize kernel against unpack8, the int8 error on W itself, and the
times next to fp16 torch.linear and 4-bit. -> DONE"""
import sys, time, torch
sys.path.insert(0, '.'); sys.path.insert(0, 'exp')
import q4
def t(fn, n=30):
    for _ in range(3): fn()
    torch.cuda.synchronize(); t0 = time.perf_counter()
    for _ in range(n): fn()
    torch.cuda.synchronize(); return (time.perf_counter() - t0) / n
for n, k in ((8192, 2560), (9216, 2560), (2560, 9216), (248320, 2560)):
    L = torch.nn.Linear(k, n, bias=False).cuda().half(); Q8 = q4.Q8Linear(L, {}); Q4_ = q4.Q4Linear(L, {})
    x = torch.randn(1, k, device='cuda', dtype=torch.float16)
    ref = torch.nn.functional.linear(x.float(), q4.unpack8(Q8.P, Q8.sc).float()); got = Q8(x).float()
    dqe = float((Q8.weight16().float() - q4.unpack8(Q8.P, Q8.sc).float()).abs().max())
    werr = float((q4.unpack8(Q8.P, Q8.sc).float() - L.weight.float()).abs().max()); w4 = float((q4.unpack(Q4_.P, Q4_.sc, Q4_.lo).float() - L.weight.float()).abs().max())
    a8, a4, f = t(lambda: Q8(x)), t(lambda: Q4_(x)), t(lambda: L(x))
    B = Q8.P.numel() + Q8.sc.numel() * 2
    print(f'{n:6d} x {k:5d}: kernel vs matmul {float((ref - got).abs().max()):.4f} of {float(ref.abs().max()):.2f}, dequant {dqe:.1e}; '
          f'weight error 8-bit {werr:.5f} vs 4-bit {w4:.5f}; 8-bit {1e3 * a8:.2f} ms ({B / a8 / 1e9:.0f} GB/s), 4-bit {1e3 * a4:.2f}, fp16 {1e3 * f:.2f}', flush=True)
    del L, Q8, Q4_
print('DONE')
