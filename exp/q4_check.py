"""4-bit Qwen vs fp16 (no game): q4_check.py. The kernel against the dequantized matrix times x; then the fp16
model's prefill and 20 greedy tokens (logits kept), the model quantized in place (q4.quantize_model), the same
tokens through qfast.FastQwen: picks agreeing, the logits' largest difference and the reference's top-5 overlap;
a token's time (GPU graph) and the memory. -> DONE"""
import sys, time, torch
sys.path.insert(0, '.'); sys.path.insert(0, 'exp')
import commentator as cm, qfast, q4
W = torch.randn(9216, 2560, device='cuda', dtype=torch.float16) * 0.02; x = torch.randn(1, 2560, device='cuda', dtype=torch.float16)
L = torch.nn.Linear(2560, 9216, bias=False).cuda().half(); L.weight.data.copy_(W); Q = q4.Q4Linear(L, {})
ref = torch.nn.functional.linear(x.float(), q4.unpack(Q.P, Q.sc, Q.lo).float()); got = Q(x).float()
print(f'kernel vs dequantized matmul: max |diff| {float((ref - got).abs().max()):.4f} of {float(ref.abs().max()):.2f}; '
      f'4-bit error on W itself {float((q4.unpack(Q.P, Q.sc, Q.lo) - W).abs().max()):.4f}', flush=True)
del W, L, Q
cfg = cm.load_cfg('exp/qwen.toml'); b = cm.Brain(cfg); m = b.model
ids = b.enc(''.join(cm.chat_texts(b.tok, cfg, 'GAME NOW:\nLevel E1M1, 0:12 in. Health 92%. A zombieman noticed you.')))
with torch.inference_mode():
    r = m(torch.tensor([ids], device='cuda'), use_cache=True); cache = r.past_key_values
    refs = [r.logits[0, -1].float()]; toks = [int(refs[0].argmax())]
    for _ in range(20):
        r = m(torch.tensor([[toks[-1]]], device='cuda'), past_key_values=cache, use_cache=True); cache = r.past_key_values
        refs.append(r.logits[0, -1].float()); toks.append(int(refs[-1].argmax()))
    refs = [l.cpu() for l in refs]; del r, cache; torch.cuda.empty_cache()
    print('fp16 says:', repr(b.tok.decode(toks)), flush=True)
    q4.quantize_model(m)
    fq = qfast.FastQwen(m)
    t0 = time.perf_counter(); lg = [fq.prefill(ids).float().cpu()]; torch.cuda.synchronize(); tp = time.perf_counter() - t0
    for t in toks[:-1]: lg.append(fq.step(t).float().cpu())
    agree = sum(int(a.argmax()) == int(b_.argmax()) for a, b_ in zip(refs, lg))
    top5 = sum(len(set(a.topk(5).indices.tolist()) & set(b_.topk(5).indices.tolist())) for a, b_ in zip(refs, lg)) / (5 * len(lg))
    worst = max(float((a - b_).abs().max()) for a, b_ in zip(refs, lg))
    print(f'4-bit: picks agree {agree}/{len(lg)}, top-5 overlap {100 * top5:.0f}%, max |logit diff| {worst:.2f}; prefill of {len(ids)} tokens {1000 * tp:.0f} ms')
    gen = [int(lg[0].argmax())]; fq2 = fq.snapshot()
    for _ in range(20): gen.append(int(fq.step(gen[-1]).argmax()))
    print('4-bit says:', repr(b.tok.decode(gen)))
    fq.restore(fq2); torch.cuda.synchronize(); t0 = time.perf_counter()
    for _ in range(30): fq.step(gen[0])
    torch.cuda.synchronize(); print(f'a token (graph): {1000 * (time.perf_counter() - t0) / 30:.1f} ms')
    for T in (50, 200, 600):
        fq.restore(fq2); torch.cuda.synchronize(); t0 = time.perf_counter(); fq.prefill(ids[:T]); torch.cuda.synchronize()
        print(f'a {T}-token prefill: {1000 * (time.perf_counter() - t0):.0f} ms', flush=True)
print(f'GPU now {torch.cuda.memory_allocated() / 1e9:.2f} GB, peak {torch.cuda.max_memory_allocated() / 1e9:.2f} GB')
print('DONE')
