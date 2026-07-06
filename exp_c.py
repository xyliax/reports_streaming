"""Experiment C: decode scaling (counterpart to A, which was prefill).

Decode = autoregressive generation, 1 new token/step but attends to full n-context.
It is memory-bandwidth bound (must re-read all weights + KV every step), unlike prefill
which is compute-bound. We measure, at several context lengths n, decode of length
D in {1,16,64,128,256} (<=256), plus a fixed-n prefill-vs-k sweep so decode and prefill
land on one figure.
"""
import torch, csv, gc, statistics, common

DS = [1, 16, 64, 128, 256]
NS = [0, 2048, 8192, 16384, 32768]
N_FIXED = 8192          # for the combined prefill-vs-decode figure
OUT_DECODE = "/home/yuxing/experiments/exp_c_decode.csv"
OUT_COMBINED = "/home/yuxing/experiments/exp_c_combined.csv"


@torch.no_grad()
def time_decode(model, cache, n, D, reps=5, warmup=2):
    """Generate D tokens one-by-one on top of an n-length cache (reused via crop).
    Returns (total_ms_median, per_token_ms, peak_alloc_GB)."""
    dev = model.device
    V = common.vocab_size(model)
    toks = [torch.randint(0, V, (1, 1), device=dev) for _ in range(D)]
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    times = []
    peak = 0.0
    for it in range(warmup + reps):
        cache.crop(n)
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        start.record()
        for i in range(D):
            cp = torch.arange(n + i, n + i + 1, device=dev)
            model.model(input_ids=toks[i], past_key_values=cache, use_cache=True, cache_position=cp)
        end.record()
        torch.cuda.synchronize()
        if it >= warmup:
            times.append(start.elapsed_time(end))
            peak = max(peak, torch.cuda.max_memory_allocated() / 1e9)
    cache.crop(n)
    med = statistics.median(times)
    return med, med / D, peak


@torch.no_grad()
def time_prefill_k(model, n, k, reps=5, warmup=3):
    """One forward pass processing k tokens in parallel on top of n-length cache."""
    cache = common.build_prefix_cache(model, n)
    med, p90, ts = common.time_chunk(model, cache, n, k, reps=reps, warmup=warmup)
    del cache; torch.cuda.empty_cache()
    return med


def main():
    m = common.load_model()
    print(f"[C] param floor = {torch.cuda.memory_allocated()/1e9:.2f} GB")

    # --- decode grid: (n, D) — build cache once per n, reuse for all D ---
    rows = []
    for n in NS:
        torch.cuda.empty_cache(); gc.collect()
        try:
            cache = common.build_prefix_cache(m, n)
        except torch.cuda.OutOfMemoryError:
            print(f"n={n:6d}  OOM at build"); break
        for D in DS:
            tot, per, peak = time_decode(m, cache, n, D)
            _, _, C1 = common.theory_flop(n, 1)  # per-step FLOP (k=1)
            rows.append(dict(n=n, decode_len=D, total_ms=round(tot, 3),
                             per_token_ms=round(per, 4), peak_alloc_GB=round(peak, 3),
                             per_step_GFLOP=round(C1 / 1e9, 3)))
            print(f"n={n:6d} D={D:4d}  total={tot:8.2f}ms  per_tok={per:6.3f}ms  peak={peak:6.2f}GB",
                  flush=True)
        del cache
    with open(OUT_DECODE, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    print(f"[C] wrote {OUT_DECODE}")

    # --- combined: at N_FIXED, prefill-of-k vs decode-of-D, same x-axis (new tokens) ---
    comb = []
    torch.cuda.empty_cache(); gc.collect()
    dcache = common.build_prefix_cache(m, N_FIXED)
    for k in DS:
        pf = time_prefill_k(m, N_FIXED, k)
        dec, dec_per, _ = time_decode(m, dcache, N_FIXED, k)
        comb.append(dict(new_tokens=k, prefill_ms=round(pf, 3), decode_ms=round(dec, 3),
                         prefill_per_tok=round(pf / k, 4), decode_per_tok=round(dec_per, 4)))
        print(f"n={N_FIXED} newtok={k:4d}  prefill={pf:8.2f}ms ({pf/k:.3f}/tok)  "
              f"decode={dec:8.2f}ms ({dec_per:.3f}/tok)", flush=True)
    del dcache
    with open(OUT_COMBINED, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(comb[0].keys())); w.writeheader(); w.writerows(comb)
    print(f"[C] wrote {OUT_COMBINED}")


if __name__ == "__main__":
    main()
