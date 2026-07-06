"""Experiment B: batch scaling + memory/compute decoupling.
B1: fixed per-req n=8k, k=256, grow batch until OOM.
B2: fixed total sum_k~512, vary context distribution -> latency similar, peak mem ~10x.
Uses batched incremental prefill via a padded attention over per-request KV caches.
We implement it simply: each request has its own DynamicCache; we run them sequentially
within one timed region to emulate the same GEMM work (sum_k) while holding sum(n+k) KV
resident. This isolates the two axes cleanly for the decoupling claim.
"""
import torch, csv, gc, statistics, common

K = 256
OUT_B1 = "/home/yuxing/experiments/exp_b1.csv"
OUT_B2 = "/home/yuxing/experiments/exp_b2.csv"


@torch.no_grad()
def time_batch(m, caches, ns, ks, reps=5, warmup=3):
    """Time one incremental prefill step across a batch of requests.
    caches[i] has length ns[i]; feed ks[i] new tokens to each. All KV stays resident
    (built once, cropped back between reps). Returns median_ms over the whole batch."""
    dev = m.device
    V = common.vocab_size(m)
    inputs = []
    for n, k in zip(ns, ks):
        ids = torch.randint(0, V, (1, k), device=dev)
        cp = torch.arange(n, n + k, device=dev)
        inputs.append((ids, cp))
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    times = []
    for it in range(warmup + reps):
        for c, n in zip(caches, ns):
            c.crop(n)
        torch.cuda.synchronize()
        start.record()
        for (ids, cp), c in zip(inputs, caches):
            m.model(input_ids=ids, past_key_values=c, use_cache=True, cache_position=cp)
        end.record()
        torch.cuda.synchronize()
        if it >= warmup:
            times.append(start.elapsed_time(end))
    for c, n in zip(caches, ns):
        c.crop(n)
    return statistics.median(times)


def build_caches(m, ns):
    return [common.build_prefix_cache(m, n) for n in ns]


def free(caches):
    for c in caches:
        del c
    torch.cuda.empty_cache(); gc.collect()


def run_b1(m):
    print("\n=== B1: fixed n=8192/req, k=256, grow batch ===")
    N_PER = 8192
    rows = []
    for B in [1, 2, 4, 8, 16, 32, 64]:
        torch.cuda.empty_cache(); gc.collect()
        torch.cuda.reset_peak_memory_stats()
        try:
            caches = build_caches(m, [N_PER] * B)
            med = time_batch(m, caches, [N_PER] * B, [K] * B)
            alloc, reserved = common.mem_gb()
            sum_k = B * K
            per_tok = med / sum_k
            rows.append(dict(batch=B, n_per_req=N_PER, k_per_req=K, sum_k=sum_k,
                             latency_ms=round(med, 3), per_token_ms=round(per_tok, 4),
                             mem_alloc_GB=round(alloc, 3), mem_reserved_GB=round(reserved, 3)))
            print(f"B={B:3d} sum_k={sum_k:5d}  lat={med:8.3f}ms  per_tok={per_tok:.4f}ms  "
                  f"alloc={alloc:6.2f}GB resv={reserved:6.2f}GB")
            free(caches)
        except torch.cuda.OutOfMemoryError:
            print(f"B={B:3d}  OOM -> stop")
            break
    with open(OUT_B1, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    print(f"[B1] wrote {OUT_B1} ({len(rows)} points)")


def run_b2(m):
    print("\n=== B2: fixed sum_k~512, vary context distribution ===")
    # Three regimes, ALL with sum_k = 512 (2 reqs x k=256), identical GEMM work.
    # Only the resident context sum_n changes. Doc asks for sum_n up to 256k, but a
    # 24GB 3090 caps KV at ~40k tokens (256k would need ~36GB KV alone), so we scale
    # sum_n to 0 / 16k / 40k and report the real memory ratio.
    regimes = {
        "a_allnew_n0":     ([0, 0],           [256, 256]),   # sum_n=0
        "b_medium_8k":     ([8192, 8192],     [256, 256]),   # sum_n=16k
        "c_fewlong_28k":   ([14336, 14336],   [256, 256]),   # sum_n=28k (near 24GB ceiling)
    }
    rows = []
    for name, (ns, ks) in regimes.items():
        torch.cuda.empty_cache(); gc.collect()
        torch.cuda.reset_peak_memory_stats()
        caches = build_caches(m, ns)
        med = time_batch(m, caches, ns, ks)
        alloc, reserved = common.mem_gb()
        rows.append(dict(regime=name, sum_k=sum(ks), sum_n=sum(ns), n_reqs=len(ns),
                         latency_ms=round(med, 3), mem_alloc_GB=round(alloc, 3),
                         mem_reserved_GB=round(reserved, 3)))
        print(f"{name:18s} sum_k={sum(ks):4d} sum_n={sum(ns):7d}  lat={med:7.3f}ms  "
              f"alloc={alloc:6.2f}GB resv={reserved:6.2f}GB")
        free(caches)
    with open(OUT_B2, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    print(f"[B2] wrote {OUT_B2}")


if __name__ == "__main__":
    m = common.load_model()
    run_b1(m)
    run_b2(m)
