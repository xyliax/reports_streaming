# Streaming Multimodal Rollout 的调度优化

## Background

Streaming multimodal inference（如 JoyAI-VL 的视频理解/同声传译）与传统 LLM serving 有本质区别：

| | 传统 LLM Serving | Streaming Multimodal Rollout |
|---|---|---|
| 请求生命周期 | 一次性：prefill → decode → 结束 | 多轮交替：prefill → decode → prefill → decode → ... |
| Prefill 来源 | 新请求的 prompt | 同一请求的新视频帧 |
| Decode 结束 | 输出 EOS，请求终止 | 输出完本轮，等下一帧，请求继续 |
| 可预测性 | 低（不知道何时结束） | 高（帧大小固定，decode 长度有界） |

一个典型的 streaming rollout 场景：用户让模型同声传译一段视频。模型每 200ms 收到一帧（256 tokens），然后 decode 输出翻译。大部分时间模型在"听"（输出 `<silence>`），偶尔在"说"（输出翻译文本）。

## Problem: Batch 内 Decode 长度不均衡

一个 batch 内，不同请求的 decode 长度差异很大：

```
Batch size = 4，本轮 decode:

请求 A: 输出 <silence>        →  1 token,  51ms
请求 B: 输出 "好的"           →  3 tokens, 153ms
请求 C: 输出 <silence>        →  1 token,  51ms
请求 D: 输出 "这段话的意思是..." → 50 tokens, 2550ms
```

当前的处理方式（等齐）：

```
时间线:
A: |=|                        等待 D...                        |prefill|
B: |===|                      等待 D...                        |prefill|
C: |=|                        等待 D...                        |prefill|
D: |==================================================|        |prefill|
                                                               ↑
                                                        所有 prefill 串行
```

A、B、C 早早结束，但必须等 D 说完才能一起进入下一轮 prefill。这段等待时间里，A、B、C 要么空转（陪跑 decode 算无意义的 token），要么干等。

## Solution: Prefill-Decode 交错调度

核心思想：**让提前结束的请求立即开始下一帧的 prefill，与其他请求的 decode 并行**。

```
时间线 (优化后):
A: |=|p_A|                                                     |
B: |===|  |p_B|                                                |
C: |=|p_C|                                                     |
D: |==================================================|        |p_D|
                                                               ↑
                                                        只剩 D 的 prefill
```

A 结束后立即 prefill，p_A 和 D 的 decode 并行。B、C 同理。等 D 结束时，A、B、C 的 prefill 都已完成，只需再做 D 的 prefill。

### 为什么可行

1. **Prefill 和 decode 可以混合 batch**：vLLM/Sarathi 已经验证了 chunked prefill 的可行性。一次 forward 里，部分请求做 prefill，部分做 decode，GEMM 层共享计算。

2. **Decode 是访存瓶颈**：decode 每步要读 16GB 权重，不管 batch 里有 4 个还是 8 个 token，权重都要读一遍。所以 decode batch size 减半，时间并不会翻倍。

3. **帧数据已就绪**：rollout 是 offline 场景，视频帧全部预加载，不存在"等下一帧到达"的延迟。

### 收益估算

基于实测数据（RTX 3090，Qwen3-8B，n=8192）：
- Decode 1 token: 51ms
- Prefill 256 tokens: 113ms

假设 batch=4，decode 长度分别为 1, 10, 30, 100 tokens：

```
策略 A（等齐）:
  Decode 阶段: 100 × 51ms = 5100ms（全员等 D）
  Prefill 阶段: 4 × 113ms = 452ms（串行）
  总时间: 5552ms

策略 B（交错）:
  D decode 期间: A/B/C 的 prefill 已完成（藏在 5100ms 里）
  D 结束后: 只需做 D 的 prefill = 113ms
  总时间: 5213ms

节省: 339ms (6%)
```

**收益与 decode 最大长度负相关**：decode chunk 上限越小，prefill 占比越高，优化效果越明显。

| Decode 上限 | Decode 最长时间 | Prefill 占比 | 优化潜力 |
|---|---|---|---|
| 256 tokens | 13000ms | 0.9% | 低 |
| 32 tokens | 1632ms | 7% | 中 |
| 8 tokens | 408ms | 28% | 高 |

---

## 其他优化方向

### 1. CUDA Graph for Prefill Chunk

**问题**：传统 prefill 的 sequence length 不确定，无法使用 CUDA Graph。每次 forward 都要重新 launch kernel，有 Python/调度开销。

**为什么 streaming 场景可以解决**：Prefill chunk 大小固定（如 k=256），可预测。

**做法**：
- 预编译几个常用的 (batch_size, n_range) 组合的 CUDA Graph
- 比如 (batch=1, n∈[0,8k])、(batch=1, n∈[8k,16k])、(batch=4, n∈[0,8k]) 等
- Prefill 时直接 replay graph，省掉 kernel launch overhead

**预期收益**：实测 vLLM 的 decode 比 HuggingFace 快 2.4×（20ms vs 51ms），主要来自 CUDA Graph。Prefill 理论上也能获得类似加速。

### 2. 基于剩余轮次的 KV 优先级调度

**问题**：显存有限，不能无限缓存所有请求的 KV。当显存紧张时，需要决定哪些请求的 KV 换出到 CPU。

传统做法基于 LRU 或请求等待时间，但不考虑请求"还要活多久"。可能出现：一个快结束的请求被换出，下一帧又要换回来。

**为什么 streaming 场景可以解决**：视频长度已知，可以估算每个请求还剩多少帧/轮次。

**做法**：
- 维护每个请求的"预期剩余轮次"
- KV 换出优先选剩余轮次多的（反正还要算很久，换出换入开销摊薄）
- KV 保留优先选剩余轮次少的（快结束了，别临门一脚被换出）

**预期收益**：减少不必要的 KV 换入换出，降低 CPU-GPU 数据传输开销。

### 3. Decode 长度预测

**问题**：交错调度的收益取决于提前知道谁会先结束。如果能预测 decode 长度，可以做更优的调度决策。

**为什么 streaming 场景可能可以预测**：
- `<silence>` 的输出与视频内容相关（没人说话 → 大概率输出 silence）
- 可以用一个轻量模型或启发式规则，根据当前帧的 embedding 预测本轮 decode 长度

**做法**：
- 在 prefill 阶段，用视频帧的 embedding 预测本轮 decode 大致长度（短/中/长）
- 调度器根据预测排序：预测短的请求优先 prefill（它们会先结束，prefill 能更早开始藏）
- 或者：预测长的请求单独成 batch，避免拖累短请求

**预期收益**：让交错调度的"藏 prefill"效果最大化。

---

## Summary

Streaming multimodal rollout 的独特性质（固定 chunk 大小、有界 decode 长度、可预测的请求生命周期）为调度优化提供了传统 LLM serving 不具备的机会：

1. **Prefill-Decode 交错**：消除 batch 内等待，提升 iteration 吞吐
2. **CUDA Graph for prefill**：利用固定 chunk 大小，减少 kernel launch 开销
3. **生命周期感知的 KV 调度**：利用已知视频长度，优化换入换出策略
4. **Decode 长度预测**：利用视频内容可预测性，优化调度决策

这些优化互相独立，可以逐个实现和验证。
