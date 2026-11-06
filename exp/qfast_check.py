"""qfast.FastQwen vs transformers (no game): qfast_check.py. The same prompt through both: the prefill's last logits,
then 20 greedy tokens (each decoded by both from its own state), the largest logit difference and whether the
picks agree; snapshot / restore gives the same logits again; a token's time, eager and as a GPU graph. -> DONE"""
import sys, time, torch
sys.path.insert(0, '.'); sys.path.insert(0, 'exp')
import commentator as cm, qfast
cfg = cm.load_cfg('exp/qwen.toml'); b = cm.Brain(cfg); m = b.model
ids = b.enc(cm.chat_texts(b.tok, cfg, 'GAME NOW:\nLevel E1M1, 0:12 in. Health 92%. A zombieman noticed you.')[0]
            + cm.chat_texts(b.tok, cfg, 'GAME NOW:\nLevel E1M1, 0:12 in. Health 92%. A zombieman noticed you.')[1])
print(f'{len(ids)} prompt tokens')
fq = qfast.FastQwen(m)
with torch.inference_mode():
    ref = m(torch.tensor([ids], device='cuda'), use_cache=True); cache = ref.past_key_values; lr = ref.logits[0, -1].float()
    lf = fq.prefill(ids).float()
    print(f'prefill: max |logit diff| {float((lr - lf).abs().max()):.3f} (logits up to {float(lr.abs().max()):.1f}), '
          f'top token {int(lr.argmax())} vs {int(lf.argmax())}')
    sn = fq.snapshot()
    tr, tf, worst, agree = int(lr.argmax()), int(lf.argmax()), 0.0, 0
    for n in range(20):
        r = m(torch.tensor([[tr]], device='cuda'), past_key_values=cache, use_cache=True); cache = r.past_key_values
        lr = r.logits[0, -1].float(); lf = fq.step(tr).float()       # (both fed the reference's pick)
        worst = max(worst, float((lr - lf).abs().max())); agree += int(lr.argmax()) == int(lf.argmax()); tr = int(lr.argmax())
    print(f'20 decoded tokens: picks agree {agree}/20, max |logit diff| {worst:.3f}')
    fq.restore(sn); a1 = fq.step(int(lf.argmax())).float().clone(); fq.restore(sn); a2 = fq.step(int(lf.argmax())).float()
    print(f'restore then the same step twice: max diff {float((a1 - a2).abs().max()):.5f}')
    for name, fn in (('eager', fq._step_eager), ('graph', fq.step)):
        fq.restore(sn); torch.cuda.synchronize(); t0 = time.perf_counter()
        for _ in range(30): fn()
        torch.cuda.synchronize(); print(f'a token, {name}: {1000 * (time.perf_counter() - t0) / 30:.1f} ms')
    fq.restore(sn); torch.cuda.synchronize(); t0 = time.perf_counter(); fq.prefill(ids[:200]); torch.cuda.synchronize()
    print(f'a 200-token prefill: {1000 * (time.perf_counter() - t0):.0f} ms; snapshot+restore: ', end='')
    t0 = time.perf_counter(); fq.restore(fq.snapshot()); torch.cuda.synchronize(); print(f'{1000 * (time.perf_counter() - t0):.1f} ms')
print(f'peak {torch.cuda.max_memory_allocated() / 1e9:.2f} GB')
print('DONE')
