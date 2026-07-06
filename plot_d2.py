"""Plot Exp D2 (vLLM incremental chunk prefill) overlaid with Exp A (HF incremental)."""
import pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

a = pd.read_csv("/home/yuxing/experiments/exp_a.csv")
d2 = pd.read_csv("/home/yuxing/experiments/exp_d2_vllm.csv")

fig, ax = plt.subplots(figsize=(7.5, 5))
ax.plot(a["n"], a["latency_ms_med"], "o-", color="C0",
        label="Exp A: HF incremental 256-chunk")
ax.plot(d2["n"], d2["incremental_chunk_ms"], "s-", color="C1",
        label="Exp D2: vLLM incremental 256-chunk (prefix-cached n)")
ax.plot(d2["n"], d2["full_n_prefill_ms"], "^--", color="C2", alpha=0.7,
        label="Exp D2: vLLM full-n prefill (cache HIT, ~free)")
ax.axvline(24576, color="gray", ls=":", label="theory crossover n≈24k")
ax.set_xlabel("cached context length n (tokens)")
ax.set_ylabel("latency (ms)")
ax.set_title("Incremental 256-chunk prefill: HF vs vLLM (both two-phase)")
ax.legend(fontsize=8); ax.grid(alpha=0.3)
fig.tight_layout(); fig.savefig("/home/yuxing/experiments/fig_d2_incremental.png", dpi=120)
print("saved fig_d2_incremental.png")
print(d2.to_string(index=False))
