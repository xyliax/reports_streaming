"""Experiment A: batch=1, fixed k=256, sweep context length n.
Verify latency two-phase (const -> linear in n) and memory linear (144 KiB/token)."""
import torch, csv, gc, common

K = 256
NS = [0, 1024, 2048, 4096, 8192, 16384, 24576, 32768, 49152, 65536, 98304, 131072]
OUT = "/home/yuxing/experiments/exp_a.csv"


def main():
    m = common.load_model()
    param_gb = torch.cuda.memory_allocated() / 1e9
    print(f"[A] param floor = {param_gb:.2f} GB")
    rows = []
    for n in NS:
        torch.cuda.empty_cache(); gc.collect()
        torch.cuda.reset_peak_memory_stats()
        try:
            cache = common.build_prefix_cache(m, n)
            med, p90, ts = common.time_chunk(m, cache, n, K)
            alloc, reserved = common.mem_gb()
            _, _, C = common.theory_flop(n, K)
            gflops = C / med / 1e6  # GFLOP/s = C[GFLOP]/med[ms]*1e3... C in FLOP: C/1e9 GFLOP / (med/1e3 s)
            gflops = (C / 1e9) / (med / 1e3)
            row = dict(n=n, k=K, latency_ms_med=round(med, 4), latency_ms_p90=round(p90, 4),
                       mem_alloc_GB=round(alloc, 3), mem_reserved_GB=round(reserved, 3),
                       theory_C_GFLOP=round(C / 1e9, 2), achieved_GFLOPs=round(gflops, 1))
            rows.append(row)
            print(f"n={n:7d}  lat={med:8.3f}ms p90={p90:8.3f}  alloc={alloc:6.2f}GB "
                  f"resv={reserved:6.2f}GB  C={C/1e9:8.1f}GF  {gflops/1e3:5.1f} TFLOP/s")
            del cache
        except torch.cuda.OutOfMemoryError as e:
            print(f"n={n:7d}  OOM -> stopping sweep (24GB ceiling reached)")
            break
    with open(OUT, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    print(f"[A] wrote {OUT} ({len(rows)} points)")


if __name__ == "__main__":
    main()
