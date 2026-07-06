"""Shared harness: load Qwen3-8B (bf16, FlashAttention-2) and time incremental prefill.

We use HuggingFace transformers + manual KV-cache (DynamicCache) incremental prefill,
which the task doc explicitly permits and which gives clean per-chunk CUDA-event timing.
We time `model.model(...)` (transformer blocks only, no lm_head / embedding-free logits),
which matches the theory: C_lin = 2*k*P_block (P_block=6.945e9), C_attn = 2*L*q_dim*k*(2n+k).
"""
import time, statistics, torch
from transformers import AutoModelForCausalLM, AutoConfig

MODEL = "Qwen/Qwen3-8B"

# ---- architecture constants (verified against config, used for theory) ----
L = 36            # layers
D = 4096          # hidden
H = 32            # attn heads
N_KV = 8          # kv heads
HEAD_DIM = 128
Q_DIM = H * HEAD_DIM        # 4096
KV_DIM = N_KV * HEAD_DIM    # 1024
D_FF = 12288
P_BLOCK = 6.945e9           # total linear params across all blocks
C_KV_BYTES = 2 * L * KV_DIM * 2   # bytes/token of KV cache = 144 KiB
DTYPE = torch.bfloat16


def theory_flop(n, k):
    c_lin = 2 * k * P_BLOCK
    c_attn = 2 * L * Q_DIM * k * (2 * n + k)
    return c_lin, c_attn, c_lin + c_attn


def load_model():
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, dtype=DTYPE, attn_implementation="flash_attention_2",
    ).to("cuda:0")
    model.eval()
    # verify backend
    impl = model.config._attn_implementation
    assert impl == "flash_attention_2", f"attn backend is {impl}, not flash_attention_2"
    print(f"[load] {MODEL} loaded, attn_impl={impl}, dtype={DTYPE}")
    return model


def vocab_size(model):
    return model.config.vocab_size


@torch.no_grad()
def build_prefix_cache(model, n, chunk=8192):
    """Fill a DynamicCache with n tokens of KV, chunked to bound transient activation.
    Returns the cache (length n). n==0 returns an empty cache."""
    from transformers import DynamicCache
    cache = DynamicCache()
    if n == 0:
        return cache
    dev = model.device
    V = vocab_size(model)
    pos = 0
    while pos < n:
        c = min(chunk, n - pos)
        ids = torch.randint(0, V, (1, c), device=dev)
        cache_position = torch.arange(pos, pos + c, device=dev)
        model.model(input_ids=ids, past_key_values=cache, use_cache=True,
                    cache_position=cache_position)
        pos += c
    return cache


@torch.no_grad()
def time_chunk(model, cache, n, k, reps=5, warmup=3):
    """Time one incremental prefill of k tokens on top of a cache of length n.
    Crops the cache back to n between reps. Returns (median_ms, p90_ms, all_ms)."""
    dev = model.device
    V = vocab_size(model)
    ids = torch.randint(0, V, (1, k), device=dev)
    cache_position = torch.arange(n, n + k, device=dev)
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    times = []
    for i in range(warmup + reps):
        cache.crop(n)
        torch.cuda.synchronize()
        start.record()
        model.model(input_ids=ids, past_key_values=cache, use_cache=True,
                    cache_position=cache_position)
        end.record()
        torch.cuda.synchronize()
        if i >= warmup:
            times.append(start.elapsed_time(end))
    cache.crop(n)
    times.sort()
    med = statistics.median(times)
    p90 = times[min(len(times) - 1, int(0.9 * len(times)))]
    return med, p90, times


def mem_gb():
    return (torch.cuda.max_memory_allocated() / 1e9,
            torch.cuda.max_memory_reserved() / 1e9)
