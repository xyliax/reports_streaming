"""Generate plots for Experiment A (latency vs n, memory vs n) with theory overlays."""
import pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import common

a = pd.read_csv("/home/yuxing/experiments/exp_a.csv")
K = 256

# --- latency vs n ---
# theory: linear-attn segment slope = 2*L*q_dim*k / achieved_FLOPs (s per token of n).
# achieved FLOPs from the largest-n point (compute-bound end).
achieved = a["achieved_GFLOPs"].iloc[-1] * 1e9  # FLOP/s
lat0 = a["latency_ms_med"].iloc[0]              # ~const (linear-layer) floor
# attn latency slope in ms per unit n: d/dn [2*L*q_dim*k*(2n)] / achieved  * 1e3
slope_ms_per_n = (2 * common.L * common.Q_DIM * K * 2) / achieved * 1e3
n = a["n"].values
lat_theory = lat0 + slope_ms_per_n * n

fig, ax = plt.subplots(figsize=(7, 5))
ax.plot(n, a["latency_ms_med"], "o-", label="measured (median)")
ax.plot(n, lat_theory, "--", color="C3",
        label=f"theory: {lat0:.0f}ms + {slope_ms_per_n*1000:.3f}ms/1k·n")
ax.axvline(24576, color="gray", ls=":", label="theory crossover n≈24k")
ax.set_xlabel("context length n (tokens)"); ax.set_ylabel("prefill latency for k=256 chunk (ms)")
ax.set_title("Exp A: incremental prefill latency vs context (k=256, RTX 3090)")
ax.legend(); ax.grid(alpha=0.3)
fig.tight_layout(); fig.savefig("/home/yuxing/experiments/fig_a_latency.png", dpi=120)

# --- memory vs n ---
floor = 16.38
slope_gb_per_tok = common.C_KV_BYTES / 1e9  # 144 KiB/token in GB
mem_theory = floor + slope_gb_per_tok * n
fig, ax = plt.subplots(figsize=(7, 5))
ax.plot(n, a["mem_alloc_GB"], "o-", label="measured max_allocated")
ax.plot(n, a["mem_reserved_GB"], "s-", alpha=0.6, label="measured max_reserved")
ax.plot(n, mem_theory, "--", color="C3",
        label=f"theory: 16.38GB + 144KiB/tok")
ax.set_xlabel("context length n (tokens)"); ax.set_ylabel("GPU memory (GB)")
ax.set_title("Exp A: memory vs context (k=256)")
ax.legend(); ax.grid(alpha=0.3)
fig.tight_layout(); fig.savefig("/home/yuxing/experiments/fig_a_memory.png", dpi=120)

# report fitted slope vs theory
# empirical KV slope from alloc between n=8192 and n=32768
import numpy as np
mask = a["n"] >= 4096
p = np.polyfit(a["n"][mask], a["mem_alloc_GB"][mask], 1)
print(f"empirical mem slope = {p[0]*1024*1024:.1f} KiB/token (theory 144.0)")
print(f"empirical latency attn-slope (fit n>=8k) ...")
mask2 = a["n"] >= 8192
pl = np.polyfit(a["n"][mask2], a["latency_ms_med"][mask2], 1)
print(f"  measured slope = {pl[0]*1000:.4f} ms per 1k n ; theory = {slope_ms_per_n*1000:.4f} ms per 1k n")
print("saved fig_a_latency.png, fig_a_memory.png")
