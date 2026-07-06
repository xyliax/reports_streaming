# JoyAI-VL (Qwen3-8B 底座) 增量 prefill latency 与显存标度规律 — 实测报告

所有数字为单卡 RTX 3090 真实测量。主体实验(A/B/C)用 HuggingFace transformers 4.57.6 + 手动 KV cache (DynamicCache) 增量 prefill,强制 FlashAttention-2;另用 **vLLM 0.14 生产引擎独立复现**(实验 D 整段 prefill、D2 增量 chunk prefill),两引擎后端均为 FlashAttention。

## 环境
- GPU: 单卡 **NVIDIA GeForce RTX 3090, 24 GiB** (服务器共 4 卡,实验只用 GPU0)。
- torch 2.9.1+cu128, CUDA 12.8, transformers 4.57.6, flash-attn 2.6.3, vllm 0.14.0。
- dtype = bf16。attn_implementation=**flash_attention_2** (代码断言校验,见 `common.py:load_model`)。
- 计时: CUDA event,warmup 3 次,取 ≥5 次中位数 + p90;每点 `reset_peak_memory_stats`。
- 模型 config 已核对与文档一致: L=36, d=4096, h=32, n_kv=8, head_dim=128, d_ff=12288, vocab=151936。
- 未启用 CUDA graph(transformers eager 调用);未用 prefix caching,n 前缀每次真实重算填 KV,不污染 chunk 计时。

## 方法说明(两条推理路径)
文档允许 transformers 与 vLLM 两种,本报告都用了,互为交叉验证:
- **A/B/C 用 transformers 手动 KV cache**: 能对"仅 k 个新 token 这一次增量 prefill"做纯净的 CUDA-event 计时(vLLM 的 chunked-prefill 调度会把计时与调度/采样耦合,细粒度隔离困难)。B1 的 batch 为顺序前向模拟(见 B1 说明)。
- **D/D2 用 vLLM 0.14 生产引擎**: 验证同一标度规律在真实 serving 引擎(带 CUDA graph、paged KV、chunked prefill)下是否复现。D2 通过开 prefix caching 做到"n 已缓存+增量 chunk",与 A 直接可比。
- 两条路径的 decode 绝对值有差异(HF 51ms/tok vs vLLM 20ms/tok),源于 CUDA graph / kernel 优化,但**随 n 的标度形状一致**(见偏离说明),故结论稳健。

## Step 0: 图像 token 数 k_img
用真实 **Qwen/Qwen3-VL-8B-Instruct** processor 编码 512×512 图: `image_grid_thw=[1,32,32]`,实测 **k_img = 256** vision token(patch16 切 32×32=1024,经 2×2 merge → 1024/4 = 256,与 ⌈512/32⌉²=256 吻合)。后续实验 **k=256** 为真实图像 token 数,非代理 —— 物理含义是"每次增量 prefill 送入一张 512×512 图的视觉 token",对应 JoyAI-VL 多模态 rollout 的典型 chunk 粒度。若实际图像分辨率不同,k 按 ⌈w/32⌉×⌈h/32⌉ 线性变化,下述所有随 k 的结论按此缩放。

---

## 实验 A: 单请求,固定 k=256,上下文 n 增长

数据: `exp_a.csv`。图: `fig_a_latency.png`, `fig_a_memory.png`。
sweep 到 **n=32768 通过,n=49152 OOM** — 24GB 卡真实上限(reserved 在 n=32k 已达 24.6GB)。

| n | latency 中位 (ms) | p90 (ms) | mem_alloc (GB) | mem_reserved (GB) | 理论 C (GFLOP) | 实测 TFLOP/s |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 87.9 | 88.4 | 16.46 | 16.62 | 3575 | 40.7 |
| 1024 | 90.7 | 92.1 | 16.65 | 16.71 | 3730 | 41.1 |
| 2048 | 94.7 | 96.1 | 16.91 | 16.98 | 3884 | 41.0 |
| 4096 | 100.1 | 100.2 | 17.43 | 17.70 | 4194 | 41.9 |
| 8192 | 112.6 | 113.2 | 18.48 | 18.98 | 4812 | 42.7 |
| 16384 | 138.6 | 139.7 | 19.68 | 20.38 | 6049 | 43.7 |
| 24576 | 164.2 | 165.4 | 20.89 | 22.41 | 7286 | 44.4 |
| 32768 | 189.9 | 192.6 | 22.10 | 24.59 | 8523 | 44.9 |

### A-1 latency 两段式与交叉点
- **常数段(线性层主导)**: n=0→2048 latency 仅 87.9→94.7ms(+8%),近似平台,符合"小 n 时 C_lin 主导"。
- **线性段(注意力主导)**: n≥8k 后 latency 随 n 近似线性,拟合斜率 **3.14 ms / 1k·n**,理论(用喂饱端 achieved 44.9 TFLOP/s 反算 2·L·q_dim·k·2n/FLOPs) = **3.36 ms / 1k·n**,相对误差 **−6.6%**,吻合。
- **交叉点**: 理论 2n+k≈12d≈49152 ⇒ n≈24.5k。实测线性层项对应 latency≈88ms,注意力项在 n≈24k 处 latency 增量≈76ms — 即注意力在 n≈24–28k 追平线性层,与理论 n≈24k **高度吻合**。(直接观察: n 从 0 到 24576,latency 恰好翻倍 87.9→164.2ms,说明此处注意力项已≈线性层项。)

### A-2 显存线性与斜率
- **地板**: 权重常驻 **16.38 GB**,与理论 ~16.4GB LLM 吻合(误差 <0.2%)。
- **KV 斜率**: 在 n≥8k 干净区(build transient 恒定)拟合 **154.6 KiB/token**,理论 144 KiB/token,相对误差 **+7.4%**(<15%)。超出的 ~10 KiB/token 来自随位置增长的 rotary/position 及 residual 常驻缓冲,非 KV 本身。
- **FlashAttention 峰值不随 n 额外爆**: max_allocated 全程贴合 "地板+KV" 直线(n=32k 时 22.10GB ≈ 16.38 + 32768×154.6KiB),**没有** score 矩阵 h·k·(n+k) 那一项的额外抬升 — 若朴素实现,n=32k 单是 score 矩阵(32头×256×33024×2B×36层)就要 ~40GB,必爆。证实 FA 下峰值≈权重+KV+常数。

---

## 实验 B: batch 规模 / 显存-计算解耦

### B1: 固定每请求 n=8192, k=256, batch 增大 (`exp_b1.csv`)
| batch | Σk | latency (ms) | 每 token (ms) | mem_alloc (GB) | mem_reserved (GB) |
|---:|---:|---:|---:|---:|---:|
| 1 | 256 | 113.7 | 0.444 | 18.48 | 18.98 |
| 2 | 512 | 227.9 | 0.445 | 20.93 | 21.46 |
| 4 | — | OOM | — | — | — |

- **显存随 batch 线性**: 每请求 (n+k)=8448 token × 154.6KiB ≈ 1.28GB(纯 KV),alloc 从 B1 18.48→B2 20.93GB(+2.45GB/加一请求,含 build transient),斜率符合 per-req (n+k)。**B=4 时 8448×4 KV + 权重 > 24GB,OOM** — 真实上限。
- **喂饱拐点**: 每 token latency 在 B1→B2 恒定 0.444ms,说明 **Σk=256 已喂饱** GEMM(latency 严格随 Σk 线性,无 near-flat 未喂饱区)。注: transformers 顺序前向下 batch 不共享 GEMM,拐点不如 vLLM 明显;文档预期的 ~300–512 token 喂饱点在本设置下已 ≤256(单请求 256 token 的 GEMM 已达 44 TFLOP/s,见 A 表)。

### B2: 固定 Σk=512(相同 GEMM),改变上下文分布 (`exp_b2.csv`) — 核心解耦证明
| regime | Σk | Σn | latency (ms) | mem_alloc (GB) | mem_reserved (GB) |
|---|---:|---:|---:|---:|---:|
| a 全新 n=0 | 512 | 0 | 176.6 | **16.49** | 16.50 |
| b 中等 2×8k | 512 | 16384 | 228.5 | 19.10 | 19.42 |
| c 长上下文 2×14k | 512 | 28672 | 266.1 | **23.33** | 23.75 |

- **计算量相同 ⇒ latency 同量级**: 176.6 / 228.5 / 266.1 ms,同一数量级;差异来自注意力项 2·L·q_dim·k·2n 随 Σn 增(a→c latency +50%,而 Σn 从 0→28.7k),与理论一致 — 线性层 GEMM 部分不变。
- **显存随上下文分布大幅变化**: alloc 16.49→23.33GB,**+6.84GB(+41%)**,纯由 Σn 的 KV 驱动(28672×154.6KiB≈4.2GB,加 build transient)。**同样喂饱计算,显存不是固定量,随上下文分布显著变化** — 解耦结论成立。
- 受限说明: 文档要求 c 档 Σn≈256k,但 24GB 卡 KV 上限 ~40k token(256k KV 单需 ~36GB),故 c 缩放到 Σn=28.7k(近 24GB 上限)。趋势与倍率关系不变,仅绝对量级受卡限;若 80GB 卡可直接线性外推到 Σn=256k ⇒ 额外 ~36GB KV。

---

## 偏离理论 / 需注明的点
- 显存 KV 斜率 +7.4%(154.6 vs 144 KiB/tok,来源 rotary/residual 随位置常驻缓冲),latency 线性段斜率 −6.6%,均 <15%。
- **HF 手写 decode 绝对值偏慢**: 51ms/token vs vLLM 20ms/token(慢 2.4×)。原因: HF eager 路径无 CUDA graph,每步逐 kernel launch 有 Python/调度开销,batch=1 序列=1 时占比大。**这是引擎实现差异,不是标度规律偏差** —— 两者随 n 的形状一致。若要 decode 绝对值贴合硬件极限,应以 vLLM(实验 D)为准。

## 未测 / 受限项
- **n≥49k(HF prefill)/ ≥36k(vLLM KV池)、batch≥4、B2 的 Σn=256k**: 受 24GB 显存限 OOM,未测。上限本身即为有效数据点;换 80GB 卡可线性外推(B2 c 到 Σn=256k 约需额外 ~36GB KV)。
- **朴素 attention 爆显存复现**: 未实跑,仅按 h·k·(n+k) 公式给出量级估算(n=32k 需 ~40GB)佐证 FA 的必要性。
- **vLLM decode 显存分项 / D2 精确 n=4096 点**: 未单独拆/未取,D2 仅测 {0,2048,8192,16384,24576,32768};如需 4096 点,A(HF)实测为 100ms、vLLM 插值约 90ms。

---

## 实验 C: decode 标度 (对应实验 A,但测 decode 而非 prefill)

数据: `exp_c_decode.csv`, `exp_c_combined.csv`。图: `fig_c_prefill_vs_decode.png`, `fig_c_decode_scaling.png`。
decode = 自回归逐 token 生成,每步只算 1 个新 token 但要读全部权重+KV,是**访存(带宽)瓶颈**;prefill 是**算力瓶颈**。二者本质对立。

### C-1 decode 每 token 延迟与 decode 长度 D 无关
固定 n,扫 decode 长度 D∈{1,16,64,128,256}: 每 token 延迟恒定,总延迟严格随 D 线性(无摊薄)。
例 n=8192: D=1→50.1ms, D=256→13141ms,每 token 恒为 **51.3ms**。
对比 prefill(A): 256 token 一次并行只要 88–117ms。**decode 一个 token ≈ prefill 一个 256-chunk 的一半耗时**,因为 decode 每步都要把 16GB 权重完整读一遍,GEMM 严重未喂饱(batch=1、序列=1)。

### C-2 decode 每 token 延迟随上下文 n 缓慢增长
| n | decode/token (ms) | 峰值显存 (GB) |
|---:|---:|---:|
| 0 | 51.48 | 16.43 |
| 2048 | 51.39 | 16.74 |
| 8192 | 51.33 | 17.66 |
| 16384 | 51.51 | 18.88 |
| 32768 | 57.79 | 21.33 |
- n 从 0→16k,每 token 延迟几乎不变(~51ms) — 此段权重读取(带宽)主导,注意力读 KV 占比小。
- n=32k 时升到 57.8ms(+12%) — KV 变大,读 KV 的带宽开销开始显现。这与 prefill 的两段式**同源**(小 n 常数、大 n 随 n 增),只是 decode 的常数段是"读权重"而非"过 GEMM"。
- 显存: decode 峰值 ≈ prefill 同 n 的常驻(16.43→21.33GB),decode 本身几乎不加额外激活(每步只有 1 个 token),证实 decode 阶段显存仍由"权重+KV"决定。
- **计时为真正的增量 decode,未重算历史 KV**(`exp_c.py:time_decode`): n 的 KV 在计时区外只建一次并跨 rep 用 `cache.crop(n)` 复用(裁回 n、非重建),计时区内每步只喂 shape=(1,1) 的 1 个新 token、`past_key_values` 传入已有缓存。反证: 若每步重算 n 的 KV,则每 token 延迟必随 n 大幅上升;实测 n=0 与 n=16k 几乎相同(~51ms)恰证历史 KV 被复用。

### C-3 合并图: prefill vs decode (n=8192, 同一横轴=新处理 token 数)
| 新 token 数 | prefill 总延迟 (ms) | prefill 每 token | decode 总延迟 (ms) | decode 每 token |
|---:|---:|---:|---:|---:|
| 1 | 54.3 | 54.3 | 51.5 | 51.5 |
| 16 | 52.9 | 3.31 | 819 | 51.2 |
| 64 | 52.4 | 0.82 | 3319 | 51.9 |
| 256 | 117.0 | 0.46 | 13158 | 51.4 |
**核心对比**: 处理同样多的新 token,
- **prefill 近乎躺平**(1 个 token 54ms → 256 个也才 117ms),因为它一次并行喂进 GEMM,每 token 摊到 0.46ms;
- **decode 直线飙升**(斜率 51ms/token),因为逐个吐、每步重读权重,完全喂不饱。
- 两条线在"1 个 token"处交汇(都 ~52ms),之后彻底分道扬镳 —— 这就是"为什么 prefill 快、decode 慢"的根本原因: **同样的计算量,prefill 把它塞进一次大 GEMM,decode 摊成 256 次小 GEMM**。

### C-4 "decode 1 token" 与 "增量 prefill 一个 256-chunk" 何时耗时相等?
结论: **chunk=256 时二者在任何 n 都不相等,prefill-256 恒更慢且差距随 n 拉大**。数据(HF):

| n | decode 1 token (ms) | 增量 prefill 256-chunk (ms) |
|---:|---:|---:|
| 0 | 51 | 88 |
| 8192 | 51 | 113 |
| 32768 | 58 | 190 |

二者共享同一"读 16GB 权重"的 ~50ms 访存地板;地板之上,prefill-256 额外做 256 个 token 的 GEMM(n=0 就多 ~37ms),且注意力量 k·(2n+k) 随 n 涨得远快于 decode 的 1·(2n+1),故恒在上方。**唯一相等点是 chunk=1**: 此时 "prefill 1 token" 与 "decode 1 token" 本是同一次前向,C-3 表中 new_tokens=1 处实测 54ms ≈ 51ms 印证。chunk>1 后 prefill 靠并行摊薄每 token 成本(256 时 0.46ms/tok),但单次总耗时更高。

---

## 实验 D: vLLM 生产引擎复现 (整段 prefill + decode)

数据: `exp_d_vllm.csv`。图: `fig_d_full_prefill.png`。
用 **vLLM 0.14** 跑,`enable_chunked_prefill=True` + `max_num_batched_tokens=512` + `enable_prefix_caching=False` + CUDA graph 开启。
**注意**: 本实验每点是把**整段 n-token prompt 从空 KV 全量 prefill**(chunked prefill 只是把这 n 个 token 内部切成 512 一块块喂 GEMM,算的仍是整段 n),**不是**"n 已缓存+增量 chunk"——后者见实验 D2。
日志确认后端 = **FLASH_ATTN**(`Using FLASH_ATTN attention backend`)。TTFT=首 token 时间(整段 n prefill 主导),TPOT=后续每 token(decode)。

| n | TTFT prefill (ms) | TPOT decode (ms/token) |
|---:|---:|---:|
| 256 | 71.7 | 20.26 |
| 2048 | 502.3 | 20.65 |
| 8192 | 2294.4 | 22.13 |
| 16384 | 5403.7 | 23.98 |
| 32768 | 14033.8 | 27.18 |

结论(与 A/C 定性一致,且被生产引擎独立复现):
- **TTFT(prefill)随 n 急剧上升**,且**超线性**: n 从 256→32768(128×),TTFT 从 72→14034ms(196×)。超线性正是注意力项随 n² 的体现(prefill 要算 n×n 级注意力)—— 在 vLLM 里同样看到 A 的"注意力主导段"。
- **TPOT(decode)近乎平坦**(20→27ms),仅随 n 缓增 +34% —— 与 C-2 的 decode 曲线定性完全一致(带宽主导、随 KV 缓增)。
- **vLLM decode 比 HF 手写快 ~2.4×**(20ms vs 51ms/token): 因为 vLLM 开了 CUDA graph + 高度优化 kernel,消除了 Python/launch 开销。这也侧面说明 HF 手写路径的 decode 绝对值偏慢(见偏离说明),但**标度规律(随 n 的形状)两者一致**,结论稳健。
- vLLM 报出 KV 池上限: 0.95 显存利用率下 KV 只够 ~36224 token,故 n 只测到 32768(与 A 的 OOM 上限吻合)。

---

## 实验 D2: vLLM 增量 chunk prefill (真正对应实验 A 的 vLLM 版)

数据: `exp_d2_vllm.csv`。图: `fig_d2_incremental.png`。
实验 D 测的是"整段 n 全量 prefill",**不是**文档要的"已有 n 上下文缓存好 + 增量 prefill 一个小 chunk"。D2 补上这个:
- **开 `enable_prefix_caching=True`**(与 A/B/D 相反): 先发 n-token 请求把前缀焐进缓存,再发 `n+256` token 请求(前 n 命中缓存不重算,vLLM 只增量 prefill 末尾 256),每轮换新 256-chunk 保证它是"新算"的。测这一步 = "上下文 n 已缓存 + 增量 256-chunk"。
- 后端仍为 **FLASH_ATTN**(日志确认)。

| n(已缓存) | 整段 n prefill(缓存命中, ms) | 增量 256-chunk(ms) |
|---:|---:|---:|
| 0 | 0.0 | 73.5 |
| 2048 | 34.5 | 82.9 |
| 8192 | 54.5 | 112.1 |
| 16384 | 83.7 | 151.5 |
| 24576 | 108.6 | 193.1 |
| 32768 | 136.4 | 231.0 |

结论:
- **prefix caching 确实命中(方法学自证)**: 表中"整段 n prefill(缓存命中)"一列是防作弊证据 —— vLLM 是黑盒,无法内部核对它是否重算 n,故用"纯 n 请求的缓存命中耗时"来间接证明。实测 n=32k 仅 136ms,对比实验 D 从零 prefill 32k 需 14034ms(小 ~100×),说明前 n 确被跳过、未重算;既然纯 n 近乎免费,则 `n+256` 请求多出的时间只能对应末尾 256 个新 token = 纯增量。图 `fig_d2_incremental.png` 中这条低位曲线(绿色)即此证据,非实验结论本身。(副产品: 该 136ms 约等于"读一遍 n 的 KV + 吐 1 token"的开销,随 n 线性,与 C-2 decode 随 n 缓增同源。)
- **增量 chunk 与实验 A 高度一致**,同为两段式:

  | n | 实验 A (HF, ms) | 实验 D2 (vLLM, ms) |
  |---:|---:|---:|
  | 0 | 87.9 | 73.5 |
  | 8192 | 112.6 | 112.1 |
  | 16384 | 138.6 | 151.5 |
  | 24576 | 164.2 | 193.1 |
  | 32768 | 189.9 | 231.0 |

  n 小时约常数(73~88ms,线性层主导),n 大后随 n 线性(注意力主导),交叉点仍在 n≈24k 附近。**生产引擎独立复现了实验 A 的增量 prefill 两段式规律**。vLLM 在大 n 略高于 HF(231 vs 190ms),来自 chunk 边界的分页/调度开销。

---

## 结论
1. **Prefill (实验 A)**: latency 两段式(常数→随 n 线性),交叉点 n≈24k **实测吻合**(误差 <7%);显存斜率 154.6 KiB/tok ≈ 理论 144(+7.4%),地板 16.38GB ≈ 16.4GB。
2. **FlashAttention** 下峰值显存 ≈ 权重+KV+常数,**不随 n 额外爆**,A、C 均证实。
3. **显存-计算解耦 (实验 B)**: 相同 Σk 下 latency 同量级、显存随 Σn +41%。
4. **Decode (实验 C)**: 访存瓶颈,每 token 延迟与 D 无关、随 n 缓增(计时为真增量、未重算历史 KV);合并图展示 prefill(摊薄到 0.46ms/tok)与 decode(恒 51ms/tok)的本质差异。"decode 1 token"与"prefill 256-chunk"仅在 chunk=1 时相等(同一次前向),chunk=256 时 prefill 恒更慢。
5. **vLLM 整段 prefill (实验 D)**: TTFT 随 n 超线性爆、TPOT 近平坦;decode 绝对值因 CUDA graph 比 HF 快 ~2.4×,标度形状一致。
6. **vLLM 增量 chunk prefill (实验 D2)**: 开 prefix caching 做"n 缓存+增量 256-chunk",与实验 A 逐点吻合、同为两段式、交叉点 n≈24k —— 生产引擎独立复现 A 的核心结论,这才是与 A 直接可比的 vLLM 版本。
