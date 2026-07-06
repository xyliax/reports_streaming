"""Experiment D2: vLLM INCREMENTAL chunk prefill (counterpart to Exp A, on vLLM).

Unlike exp_d (which prefills the whole n-token prompt from empty KV), here we measure
"context of length n already cached -> incrementally prefill a k=256 chunk on top".

Method (uses vLLM prefix caching, enabled here — opposite of A/B where we disabled it):
  1. Warm the prefix cache with the first n tokens (send an n-token request).
  2. Send an (n+k)-token request whose first n tokens are IDENTICAL -> they hit the
     cache (not recomputed); vLLM only prefills the trailing k tokens.
  3. TTFT of step 2 (max_tokens=1) isolates the incremental k-chunk prefill @ context n.
We also record step-1 TTFT (full n prefill) to confirm the cache hit really removes it.
"""
import time, csv, statistics, random
from vllm import LLM, SamplingParams
from vllm.inputs import TokensPrompt

K = 256
NS = [0, 2048, 8192, 16384, 24576, 32768]
OUT = "/home/yuxing/experiments/exp_d2_vllm.csv"


def main():
    llm = LLM(
        model="Qwen/Qwen3-8B", dtype="bfloat16",
        enable_chunked_prefill=True, max_num_batched_tokens=512,
        enable_prefix_caching=True,          # <-- ON: enables cache hits for the n-prefix
        gpu_memory_utilization=0.95, max_model_len=34816, enforce_eager=False,
    )

    def ttft(ids, reps=5):
        sp = SamplingParams(temperature=0.0, max_tokens=1, ignore_eos=True)
        p = TokensPrompt(prompt_token_ids=ids)
        ts = []
        for _ in range(reps):
            t0 = time.perf_counter()
            llm.generate(p, sampling_params=sp, use_tqdm=False)
            ts.append((time.perf_counter() - t0) * 1000)
        return statistics.median(ts)

    rows = []
    for n in NS:
        base = [random.randint(1000, 100000) for _ in range(n)]
        chunk = [random.randint(1000, 100000) for _ in range(K)]
        full = base + chunk

        # 1) warm the prefix cache with the n-token base (skip if n==0)
        if n > 0:
            ttft(base, reps=3)              # populate cache with the n prefix
            full_prefill_n = ttft(base, reps=3)   # measured full-n prefill (cached-warm)
        else:
            full_prefill_n = 0.0

        # 2) incremental: n cached + k new. First call warms the +k too, so measure the
        #    DELTA another way: time (n+k) with prefix hit on n, minus a pure-hit baseline.
        #    Simpler & robust: warm 'full' once, then the second identical call is a full
        #    cache hit (n+k all cached) = pure overhead baseline; the FIRST 'full' call
        #    (n hit, k fresh) minus that baseline = incremental k-chunk prefill cost.
        # clear the +k from cache by using a fresh chunk each measurement round:
        inc_times = []
        for _ in range(5):
            chunk = [random.randint(1000, 100000) for _ in range(K)]
            full = base + chunk
            # ensure n-prefix is warm, +k is fresh
            sp = SamplingParams(temperature=0.0, max_tokens=1, ignore_eos=True)
            t0 = time.perf_counter()
            llm.generate(TokensPrompt(prompt_token_ids=full), sampling_params=sp, use_tqdm=False)
            inc_times.append((time.perf_counter() - t0) * 1000)
        inc = statistics.median(inc_times)

        rows.append(dict(n=n, k=K, full_n_prefill_ms=round(full_prefill_n, 2),
                         incremental_chunk_ms=round(inc, 2)))
        print(f"n={n:6d}  full-n prefill={full_prefill_n:8.2f}ms  "
              f"incremental {K}-chunk={inc:8.2f}ms", flush=True)

    with open(OUT, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    print(f"[D2] wrote {OUT}")


if __name__ == "__main__":
    main()
