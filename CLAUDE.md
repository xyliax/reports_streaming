---
# 任务:实验验证 JoyAI-VL(Qwen3-8B 底座)增量 prefill 的 latency 与显存标度规律

你要在 GPU 服务器上跑真实实验,验证两条理论结论。不要臆造数据,所有数字必须来自真实测量。
如果环境/依赖缺失或与假设不符,先报告再继续,不要静默换方案。

## 背景与被测模型
- 模型:Qwen/Qwen3-8B(JoyAI-VL 的 LLM 底座;纯文本侧实验即可复现结论,若能拿到 Qwen/Qwen3-VL-8B-Instruct 则做真实图像 chunk)。
- 关键配置(已核实,用于理论对照,勿改):
  L=36 层, hidden d=4096, 注意力头 h=32, KV 头 n_kv=8, head_dim=128,
  q_dim=h*128=4096, kv_dim=n_kv*128=1024, FFN d_ff=12288, dtype=bf16。
- 精度 bf16;单卡;强制 FlashAttention(或 FlashAttention-2/flash-attn 后端)。
- 推理引擎优先用 vLLM(rollout 用的就是它);若 vLLM 不便做细粒度计时,可用 HuggingFace transformers + KV cache 手动增量 prefill。两种都可,注明用了哪种。

## 术语
- "chunk" = 一次增量 prefill 送入的新 token 数,记 k。
- 一张 Qwen3-VL 图像的 token 数 = ⌈w/32⌉×⌈h/32⌉(patch16 + 2×2 merge)。
  第 0 步先实测:用 Qwen3-VL processor 把一张 512×512 图编码,打印实际 vision token 数,记为 k_img。
  预期 512×512≈256。文本实验里就用 k = k_img(若没跑 VL,直接令 k=256 并注明是文本代理)。
- n = 已缓存的上下文长度(KV 已存在,不重算)。

## 理论公式(实测后要和这些对比,算相对误差)
单卡 bf16、KV 已缓存、只算 k 个新 token:
- 线性层 FLOP:  C_lin  = 2*k*P_block,  P_block=6.945e9  => 13.9 GFLOP/token
- 注意力 FLOP:  C_attn = 2*L*q_dim*k*(2n+k)
- 总 FLOP:      C = C_lin + C_attn
- 预测:latency 对固定 k、随 n 增大,应先近似常数(线性层主导)、后转为随 n 线性增长(注意力主导);
  交叉点约在 2n+k ≈ 12d ≈ 49152,即 n≈24k token 处注意力追平线性层。
- KV cache 常驻:c_kv = 2*L*kv_dim*2 bytes = 144 KiB/token。
  预测:显存随总上下文 Σ(n+k) 线性增长,斜率= 144 KiB/token;权重(~16.4GB LLM)是固定地板。
- FlashAttention 下峰值激活不物化 score 矩阵,峰值显存应≈ 权重 + KV(Σ(n+k)) + 常数开销,几乎不随 n 额外抬高。

## 实验 A:上下文增长,单请求,固定 chunk k
目的:验证 latency 的两段式(常数→线性 n)与显存的线性(斜率 144 KiB/token)。

步骤:
1. 固定 batch=1,固定 k=k_img(或 256)。
2. 让 n 取一组值:{0, 1k, 2k, 4k, 8k, 16k, 24k, 32k, 48k, 64k, 96k, 128k},只要不 OOM 就继续加大。
   实现方式:先 prefill 一个长度 n 的前缀填充 KV cache,再计时"增量 prefill 一个 k-chunk"这一步。
3. 每个 n 测量:
   - prefill_chunk_latency:仅这一次 k-token 增量 prefill 的耗时。用 CUDA event 计时,
     先 warmup 3 次、torch.cuda.synchronize()、取中位数 of ≥5 次。
   - mem_reserved 和 mem_allocated(torch.cuda.max_memory_allocated / memory_reserved),
     以及 nvidia-smi 的显存占用,分别记录常驻与峰值。
4. 输出表格 CSV:n, k, latency_ms(中位数+p90), mem_alloc_GB, mem_reserved_GB, 理论C_total_GFLOP,
   实测吞吐 GFLOP/s(=C_total/latency)。
5. 画两张图:latency vs n;显存 vs n。在图上叠加理论线(latency 的线性段斜率 = 2*L*q_dim*k / achieved_FLOPs;
   显存斜率 = 144 KiB/token)。报告交叉点实测位置 vs 理论 n≈24k。

## 实验 B:batch 规模上升,固定/受控上下文
目的:验证"喂饱计算看 Σk,显存被 Σ(n+k) 主导"这条解耦结论。

分两个子实验:
B1(固定每请求 n,batch 增大):
   - 固定每请求 n=8k、k=k_img;batch_size ∈ {1,2,4,8,16,32,...} 直到 OOM。
   - 测:整个 batch 的 prefill latency、每 token 摊薄 latency、峰值显存。
   - 预期:显存随 batch 线性增(斜率 = per-req (n+k)*144KiB);
     latency 在小 batch 时near-flat(未喂饱、访存瓶颈),Σk 越过约 ~300–512 token 后转为随 Σk 线性(算力瓶颈)。
     报告"喂饱"拐点对应的 Σk。
B2(固定总 token 预算,改变组成):
   - 固定 Σk ≈ 512(都喂饱同样 GEMM),但改变上下文分布三档:
     (a) 多请求全新 nᵢ≈0; (b) 中等 8×8k; (c) 少数长上下文 使 Σn≈256k。
   - 测三档的:latency(应相近,线性计算量相同,注意力项略增) 和 峰值显存(应差 10× 量级)。
   - 这一组是核心:直接证明"同样喂饱计算,显存随上下文分布大幅变化,不是固定量"。

## 通用要求
- 记录环境:GPU 型号与显存、CUDA/torch/vLLM/flash-attn 版本、是否启用 CUDA graph。
- 确认 attention 后端确实是 FlashAttention(打印或从 vLLM 日志确认),否则显存峰值结论不成立。
- 每个数据点跑多次取中位数,报告方差;剔除首次 warmup。
- 若用 vLLM:用 max_num_batched_tokens 控 Σk、gpu_memory_utilization 圈定 KV 池;
  用 chunked prefill,关闭 prefix caching 以免污染 n 的重算计时。
- 最终产出:
  1) 两个 CSV(实验A、B)与对应图;
  2) 一份简短报告(markdown),逐条对比实测 vs 理论:
     - latency 两段式与交叉点是否吻合;
     - 显存斜率是否≈144 KiB/token、地板是否≈16.4GB(LLM)/~18GB(含ViT,若VL);
     - FlashAttention 下峰值是否不随 n 额外爆(与朴素实现的 h*k*(n+k) 对比,可选做一次朴素后端复现爆显存);
     - B2 是否证明了显存-计算解耦。
  3) 明确列出任何偏离理论>15%的点及其可能原因(kernel 开销、CUDA graph pad、内存碎片、分页粒度等)。
- 全程不要编造数字;测不出来的项标注"未测/受限原因"。
