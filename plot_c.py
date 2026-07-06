"""Plots for Experiment C (decode) + D (vLLM). Puts prefill vs decode on one figure."""
import pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

dec = pd.read_csv("/home/yuxing/experiments/exp_c_decode.csv")
comb = pd.read_csv("/home/yuxing/experiments/exp_c_combined.csv")
vd = pd.read_csv("/home/yuxing/experiments/exp_d_vllm.csv")

# ---- FIG 1: combined prefill vs decode at n=8192 (one figure, HF) ----
fig, ax = plt.subplots(figsize=(7.5, 5))
ax.plot(comb["new_tokens"], comb["prefill_ms"], "o-", color="C0",
        label="prefill (k tokens in ONE parallel pass)")
ax.plot(comb["new_tokens"], comb["decode_ms"], "s-", color="C3",
        label="decode (D tokens one-by-one)")
ax.set_xlabel("# new tokens processed"); ax.set_ylabel("total latency (ms)")
ax.set_title("Exp C: prefill vs decode @ n=8192 (Qwen3-8B, RTX3090)")
ax.legend(); ax.grid(alpha=0.3)
# annotate the crossover meaning
ax.annotate("decode ~51ms/token (memory-bound, no batching)",
            xy=(256, comb["decode_ms"].iloc[-1]), xytext=(60, 9000),
            fontsize=8, color="C3")
ax.annotate("prefill amortizes: 256 tok in 117ms (compute-bound)",
            xy=(256, comb["prefill_ms"].iloc[-1]), xytext=(30, 2200),
            fontsize=8, color="C0", arrowprops=dict(arrowstyle="->", color="C0"))
fig.tight_layout(); fig.savefig("/home/yuxing/experiments/fig_c_prefill_vs_decode.png", dpi=120)

# ---- FIG 2: decode per-token latency & peak mem vs context n ----
d1 = dec[dec["decode_len"] == 256]
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))
# left: per-token decode latency vs n (for a few D)
for D in [1, 64, 256]:
    sub = dec[dec["decode_len"] == D]
    ax1.plot(sub["n"], sub["per_token_ms"], "o-", label=f"D={D}")
ax1.set_xlabel("context length n"); ax1.set_ylabel("decode per-token latency (ms)")
ax1.set_title("Exp C: decode per-token vs context (grows slowly with n)")
ax1.legend(); ax1.grid(alpha=0.3); ax1.set_ylim(0, 75)
# right: peak mem vs n (decode barely adds over KV floor)
ax2.plot(d1["n"], d1["peak_alloc_GB"], "s-", color="C2", label="decode D=256 peak")
ax2.set_xlabel("context length n"); ax2.set_ylabel("peak mem (GB)")
ax2.set_title("Exp C: decode peak memory vs context")
ax2.legend(); ax2.grid(alpha=0.3)
fig.tight_layout(); fig.savefig("/home/yuxing/experiments/fig_c_decode_scaling.png", dpi=120)

# ---- FIG 3: vLLM TTFT vs TPOT (production engine) ----
fig, ax = plt.subplots(figsize=(7.5, 5))
ax.plot(vd["n"], vd["ttft_ms"], "o-", color="C0", label="TTFT (prefill)")
ax.set_xlabel("context length n"); ax.set_ylabel("TTFT prefill latency (ms)", color="C0")
ax.tick_params(axis="y", labelcolor="C0"); ax.grid(alpha=0.3)
ax2 = ax.twinx()
ax2.plot(vd["n"], vd["tpot_ms"], "s-", color="C3", label="TPOT (decode/token)")
ax2.set_ylabel("TPOT decode per-token (ms)", color="C3")
ax2.tick_params(axis="y", labelcolor="C3"); ax2.set_ylim(0, 35)
ax.set_title("Exp D (vLLM): TTFT explodes with n, TPOT ~flat")
fig.tight_layout(); fig.savefig("/home/yuxing/experiments/fig_d_vllm.png", dpi=120)

print("saved fig_c_prefill_vs_decode.png, fig_c_decode_scaling.png, fig_d_vllm.png")

# quick numeric summary
print("\n-- decode per-token vs n (D=256) --")
print(d1[["n", "per_token_ms", "peak_alloc_GB"]].to_string(index=False))
print("\n-- vLLM TTFT/TPOT --")
print(vd[["n", "ttft_ms", "tpot_ms"]].to_string(index=False))
