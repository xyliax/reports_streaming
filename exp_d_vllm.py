"""Experiment D: vLLM chunked-prefill + decode at several context lengths.

Uses the production engine (vLLM 0.14) with:
  - enable_chunked_prefill=True, max_num_batched_tokens small -> forces small-chunk prefill
  - enable_prefix_caching=False -> the n-prefix is really recomputed, no contamination
We feed a prompt of length ~n and generate a few tokens, using vLLM per-request metrics
to split TTFT (prefill) vs TPOT (per-token decode). Verifies the prefill/decode split
reproduces on a real serving engine.
"""
import time, csv, torch
from vllm import LLM, SamplingParams
from vllm.inputs import TokensPrompt

NS = [256, 2048, 8192, 16384, 32768]
GEN = 32
CHUNK = 512  # max_num_batched_tokens -> small-chunk prefill
OUT = "/home/yuxing/experiments/exp_d_vllm.csv"


def main():
    llm = LLM(
        model="Qwen/Qwen3-8B", dtype="bfloat16",
        enable_chunked_prefill=True, max_num_batched_tokens=CHUNK,
        enable_prefix_caching=False, gpu_memory_utilization=0.95,
        max_model_len=34816, enforce_eager=False,
    )
    # confirm attention backend from env/log; vLLM picks FlashAttention on Ampere by default.
    import random, statistics
    rows = []

    def timed_gen(ids, mt):
        sp = SamplingParams(temperature=0.0, max_tokens=mt, ignore_eos=True)
        prompt = TokensPrompt(prompt_token_ids=ids)
        llm.generate(prompt, sampling_params=sp, use_tqdm=False)  # warmup
        ts = []
        for _ in range(3):
            t0 = time.perf_counter()
            llm.generate(prompt, sampling_params=sp, use_tqdm=False)
            ts.append((time.perf_counter() - t0) * 1000)
        return statistics.median(ts)

    for n in NS:
        ids = [random.randint(1000, 100000) for _ in range(n)]
        # TTFT ~= wall time to produce 1 token (prefill dominated);
        # total for GEN tokens -> TPOT = (total - ttft)/(GEN-1) (decode per token).
        ttft = timed_gen(ids, 1)
        total = timed_gen(ids, GEN)
        tpot = (total - ttft) / max(1, GEN - 1)
        rows.append(dict(n=n, gen=GEN, chunk=CHUNK,
                         ttft_ms=round(ttft, 2), tpot_ms=round(tpot, 3),
                         total_ms=round(total, 1)))
        print(f"n={n:6d}  TTFT(prefill)={ttft:8.2f}ms  TPOT(decode)={tpot:6.3f}ms/tok", flush=True)
    with open(OUT, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    print(f"[D] wrote {OUT}")


if __name__ == "__main__":
    main()
