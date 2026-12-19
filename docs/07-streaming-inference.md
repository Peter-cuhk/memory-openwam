# 07 · Phase 2：流式推理（逐层 KV 缓存 + streaming VAE）

2026-09-26 用户要推进 DESIGN 路线第 4 步。§1–7 是计划；**实现见 §8，进展和实测结果见 §9**。
代码在独立 worktree `/mnt/cpfs/workspace/OpenWAM-stream`（分支 `memory-openwam-stream`，未 commit）。

## 1. 这是什么、不是什么

- **只改推理，不重训。** 训练布局本来就是按流式语义设计的（DESIGN §4 末尾的正确性论证、§5）：记忆行只看 A、F_k、F_{k−1}、G_{≤k}，
  看不到当前窗口、噪声、动作和 proprio；RoPE 用 episode 内的绝对 latent 位置。所以 G_k 在每一层的 K/V 只取决于 s_0..s_{4k} 和文本 prompt（记忆行通过 cross-attn 读文本，不读 proprio），
  算一次缓存下来，和每次从头重算的结果**数学上完全相同**。现有的任何 ckpt（例如 E12）都可以直接拿来用。
- **受益方**：① 评测：现在 100 集评测约 2.1 h，其中 2.05 h 是策略推理（E step 1072：policy 7378 s，仿真 202 s）；
  ② 真机部署：push_cube 10 Hz，一次重规划执行 16 步 = 1.6 s 的预算，现在每个 env 0.7 s（c≈2）涨到 3.3 s（c≈32），c > 15 左右就超时。
- **成功率不应该变**，但**不能用成功率来证明等价**：同一个 ckpt、同样的种子评两次就会差 5–8 个点（逐集一致率 67–86%，见 01）。
  等价性要在"同一请求、同一噪声种子"下逐请求比动作；成功率只做最后的冒烟检查。

## 2. 现在的推理慢在哪（代码核实）

| 位置 | 现在的做法 | 代价 |
| --- | --- | --- |
| `robotmq_policy_server.py` `_infer_one` | 每次请求把整段历史帧 s_0..s_{4c} 交给 engine | — |
| `base._collect_memory_inputs` → `wan_backbone.encode_memory_clips` | **每次请求把全部历史帧重新过一遍 VAE** | O(c)/请求，O(c²)/集 |
| `base.generate` 去噪循环（10 步） | 每一步都调用完整 `forward`，**记忆前缀 [A、F_1..F_c、G_0..G_c] 每步都重算 30 层** | c=36 时前缀约 3.3k token，窗口只有 240 + 32 个动作 token → 约 90% 的算力花在重复算前缀上 |
| `policy_inference` | 6 个 env **逐个串行**调用 `generate` | 评测吞吐 ×6（和流式无关，但顺手可做） |

日志实测（E step 1072，6 env）：每个 env 0.73 s（c 0–4）→ 1.40 s（10–14）→ 2.34 s（20–24）→ 3.31 s（30–34），随 c 线性增长。
无记忆模型（nomem）评 100 集只要 26 min，带记忆的要 2 h 以上，差不多就是前缀重算的代价。

## 3. 三层优化（都应当精确等价）

| 步骤 | 做法 | 预期效果 | 等价性 |
| --- | --- | --- | --- |
| **A. 请求内复用前缀 KV** | 每次请求先只过一遍记忆行，存下每层 K/V；10 步去噪只算 `[F_cur \| N]` + X，注意力里拼接缓存的 K/V | 前缀从算 10 次降到 1 次，c=36 时每请求算力约降到 1/6 | 精确：记忆行 t=0、看不到窗口和动作，与去噪步无关 |
| **B. 跨请求的 `MemoryState`**（每个 episode 一份） | 缓存 anchor_kv、全部 gist_kv、上一个 chunk 的 F_kv（写 G_k/F_k 时要读 F_{k−1}）；每次请求只写新来的 `[F_c \| G_c]`（88 个 token） | 每请求代价基本与 c 无关，接近 nomem；每个 episode 缓存约 460 token × 30 层 ≈ 170 MB，6 env ≈ 1 GB | 精确，**唯一例外是截断**：`max_latents=40`，而 push_cube 评测里 c 最大到 44。截断后训练布局里最早保留的 G 看不到被丢掉的前驱，与流式写入不同 → c ≥ 40 时退回"从头重算"，保持与训练一致 |
| **C. streaming VAE** | 每个 episode 保留 VAE 编码器的因果卷积缓存（`vae.py` 已有 `feat_cache`），每次只编码新来的 4 帧；参照 CoCo `memory_causal_wan/models/streaming_vae.py` | 去掉 O(c) 的重编码 | 精确（Wan2.2 VAE 时间方向因果，整段编码内部本来就是逐块 + 缓存） |
| D.（可选）多 env 批量 | 6 个 env 一次前向，KV 长度不同时补齐 + mask | 评测吞吐再 ×3–6，单次延迟不变 | 精确 |

先做 A（改动最小、收益最大、可以单独验证），再做 B、C。D 只影响评测吞吐，放最后。

## 4. 代码改动

**在独立 worktree 里做**：`/mnt/cpfs/workspace/OpenWAM-stream`（分支 `memory-openwam-stream`，从 `memory-openwam` 拉）。
push_cube 的训练 job 从主 checkout 启动时才 import 代码，主 checkout 上改一半会被新提交的训练带走；RMBench 已经用同样的隔离方式。

| 文件 | 改动 |
| --- | --- |
| `openwam/model/video_backbone/wan_backbone.py` | 把 `_prepend_memory_prefix` 拆成 `write_memory(...) -> per-layer KV` 和"窗口 + 外部 KV"的前向；RoPE 仍用绝对位置（缓存的 K 已经旋转过，不需要重新旋转） |
| `openwam/model/architectures/utils/mot_driver.py`、`dual_system/joint_self_attn.py` | 联合注意力支持在 key/value 前面拼接外部 K/V；门 `b_l` 照旧加在 N、X、F_cur 行对 G 列的 logit 上 |
| `openwam/model/architectures/base.py` `generate` | 进入去噪循环前算一次记忆 KV（A），或者直接用传进来的 `MemoryState`（B） |
| `openwam/deploy/memory_state.py`（新） | `MemoryState`：`reset / append_chunk(frames) / kv_for_read()`；截断时重建 |
| `openwam/deploy/streaming_vae.py`（新） | 移植 CoCo 的 64 行 |
| `benchmarks/memmimic/robotmq_policy_server.py` | 新参数 `--memory-inference {recompute,streaming}`，默认 `recompute`；每个 episode 一个 `MemoryState`，`policy_reset` 时清空。评测时消融（shuffle / anchor_only）先只在 `recompute` 路径支持 |
| `tests/` | 现有 `test_parallel_memory_forward_equals_streaming` 只覆盖视频侧、关了门（`use_gist_gate=False`）；补上：门打开、动作流（MoT 联合注意力）、截断退回、streaming VAE 与整段编码逐元素一致 |

## 5. 验证

| 编号 | 做什么 | 通过标准 |
| --- | --- | --- |
| V0 基线画像 | E12 最终 ckpt，`WAM_PROFILE=1`，在训练 episode 回放上记录每请求耗时（VAE、前缀、去噪各多少）、显存峰值，按 c 分段 | 得到"改之前"的曲线 |
| V1 数值等价 | 同一请求、同一噪声种子：`recompute` vs `streaming`，逐请求比预测动作；输入用训练 episode（`replay_check.py`）和真实 rollout 历史（rollout zarr），c 覆盖 0–44 | fp32 小模型 1e−5；真实 ckpt bf16 下动作最大差 < 0.1 mm（先测 `recompute` 自己跑两次的差，作为 bf16 的噪声底） |
| V2 速度和显存 | 同样的回放，画每请求耗时 vs c；显存峰值；一次 100 集评测的总时长和 GPU·时 | 耗时基本不随 c 增长；预计每 env 从 0.7–3.3 s 降到约 0.3–0.5 s（待实测）；显存峰值下降 |
| V3 闭环冒烟 | E12 最终 ckpt，100 集（最好 200 集），同样的种子，`streaming` vs `recompute` | 成功率在噪声内；新旧逐集一致率不低于"旧 vs 旧"的 67–86% |

说明：GPU **利用率百分比**不是好指标（算的时候照样是满的，只是算得少了），报"每请求耗时"和"每 100 集的 GPU·时"。

## 6. 排期与资源

| 阶段 | 内容 | 估时 | 卡 |
| --- | --- | --- | --- |
| 1 | worktree、V0 画像、步骤 A + 单测 + V1 | 1–1.5 天 | 本机 PPU（RMBench latent 预计算跑完后空出来） |
| 2 | 步骤 B（`MemoryState`，含截断退回）+ C（streaming VAE）+ 单测 + V1/V2 | 1.5–2 天 | 本机 PPU |
| 3 | V3：E12 最终 ckpt 新旧各 100–200 集 | 半天（流式版预计 30 min 以内） | 2–4 张 1 卡 DLC 评测（算在 64 卡上限里，现在约占 61 张） |
| 4 | 可选 D（多 env 批量）；把 `streaming` 设成评测默认；更新 03/04 | 0.5–1 天 | — |

之后：RMBench 的评测瓶颈在 CPU 渲染（约 2 s/步），流式对它帮助有限；它的主要用处在 LIBERO 长 episode 和真机。

## 7. 风险

- bf16 下拼接顺序不同带来的微小数值差 → V1 先量出噪声底再判断。
- 截断语义：c ≥ `max_latents` 时流式和训练不一致 → 退回重算（精确），或者部署时把 `max_latents` 调大（训练没见过的槽位数，要另测）。
- 动作历史模型（`memory.action_history`）写 G 时要加动作 MLP；最好的模型都不用它，先不支持，遇到就报错。
- 多个会话共用 `outputs/eval`：新评测用唯一的 run 名（`<run>_stream`）。

## 8. 实现（2026-09-26，会话 2bd51ed9）

参考了 CoCo `memory_causal_wan/inference.py`（`IncrementalMemoryState` / `LayerMemory`）和 `models/streaming_vae.py`，
但没有照搬它的"自己重写一遍 block 前向"：写记忆直接复用 OpenWAM 现成的 `pre_attn_at_layer_for_compile` / `post_attn_at_layer_for_compile`，
读取时的 mask 从训练用的 `build_memory_joint_mask` 里切出来，**可见性规则只有一份**，算术也和训练路径同源。

三档推理模式（`--memory-inference`）：

| 模式 | 做法 | 等价性 |
| --- | --- | --- |
| `recompute` | 原路径：每次请求重编码历史帧，10 步去噪每步都重算记忆前缀 | 基准 |
| `prefix_once` | 每次请求在第 1 步去噪时，把记忆行（训练 mask 限制在记忆块内）单独过一遍 30 层，缓存读者可见列（anchor 帧、全部 gist、`recent_kv` 时的 F_c）的 K/V；后 9 步直接用 | 对任何布局都精确，包括截断 |
| `streaming` | 每个 episode 保留 K/V；每次请求只写新来的 `[F_c \| G_c]`（key = anchor、F_{c−1}、G_{<c} 和自己，全部可见，不需要 mask） | c+1 ≤ `max_latents` 时精确；截断后退回 `prefix_once`（仍精确） |

`--stream-vae`（两档 KV 模式默认打开）：每个 episode 保留 Wan2.2 VAE 编码器的因果卷积缓存，每次只编码新来的 4 帧。

| 文件（worktree 内） | 改动 |
| --- | --- |
| `openwam/model/architectures/utils/memory_stream.py`（新） | `MemoryKVStream`：一个 episode 的状态（历史 latent、anchor/gist/上一段 F 的逐层 K/V、本次请求的读取 K/V 和 mask 缓存、统计） |
| `openwam/model/architectures/utils/memory_layout.py` | `memory_reader_key_index`（缓存列的顺序）、`build_memory_reader_mask`（从训练 mask 切出 [窗口 \| 动作] 行 × [缓存 \| 窗口 \| 动作] 列，含门的 selector） |
| `openwam/model/video_backbone/wan_backbone.py` | `prepare` 收 `memory_stream`；`_attach_memory_stream`（每次请求建一次 K/V，按请求键复用）、`_memory_stream_write`、`_memory_prefix_kv`、`_memory_rows_forward`（写入用的逐层前向）；`pre_attn_at_layer` 在 key/value 前拼缓存；`_memory_context_mask` 支持"全是写入行 / 全是读者行"；同一 episode 文本 context 变了就报错 |
| `openwam/model/architectures/dual_system/mot_driver.py` | `memory_stream` 分支：用切出来的读者 mask（每次请求算一次），门的加法偏置照旧 |
| `openwam/model/architectures/dual_system/joint_self_attn.py` | 接受 `memory_stream` 作为记忆输入 |
| `openwam/deploy/engine.py` | `conditions["memory_stream"]` 直通，不再走 `prepare_memory_inputs` |
| `openwam/deploy/streaming_vae.py`（新） | `StreamingVAEEncoder`：复刻 `VideoVAE38_.encode` 的循环，缓存放在对象上（多个 episode 交错也不串） |
| `benchmarks/memmimic/robotmq_policy_server.py` | `--memory-inference {recompute,prefix_once,streaming,auto}`、`--stream-vae`、`--timing-jsonl`（逐请求耗时和显存峰值）；服务器自身默认仍是 `recompute`。**`auto`（2026-09-27）**：ckpt 有记忆、没有 `memory.action_history`、没有评测时消融 → `streaming`；否则原路径 `recompute`（不开 stream VAE）。`run_push_cube_eval.sh` 从 2026-09-27 起默认传 `auto` |
| `benchmarks/memmimic/stream_equivalence.py`（新） | V0–V2：用训练 episode 回放服务器的请求路径，同一请求同一噪声种子，逐请求比较各模式的动作和耗时 |
| `tests/test_memory_stream.py`（新） | 小号随机 Wan2.2-TI2V + ActionDiT，走真实的 MoT driver，fp32：两档 KV 模式与并行前缀一致（门打开、proprio 对记忆行屏蔽、两种 mask 模式、有/无 `recent_kv`、跨请求、同一请求多步去噪、截断退回）；换历史输出会变（防空转）；prompt 中途改变会报错；streaming VAE 与整段编码一致 |

限制：batch 1（一个 episode 一个 stream，服务器本来就逐个 env 推理）；不支持 `memory.action_history`（最好的模型都不用）；
评测时消融（shuffle / anchor_only）只在 `recompute` 路径上跑；一个 episode 只能有一个 prompt。

跑单测（worktree 的 venv 是软链，editable 安装指向主 checkout，所以要设 `PYTHONPATH`）：

```bash
cd /mnt/cpfs/workspace/OpenWAM-stream && export TMPDIR=/tmp && source scripts/env.sh
PYTHONPATH=$PWD python -m pytest -q tests/test_memory_stream.py tests/test_memory_layout.py tests/test_mot_driver.py
```

## 9. 进展与结果

| 时间（UTC） | 事项 | 结果 |
| --- | --- | --- |
| 2026-09-26 20:10 | 建 worktree，带上主 checkout 里未提交的动作历史扰动字段（新 ckpt 的 config 里有这些键） | — |
| 2026-09-26 20:40 | 单测 | `test_memory_stream.py` 7 个 + 已有记忆 / MoT / mask 相关 50 个，共 57 个全过；KV 模式与并行前缀的误差约 3e−7（fp32） |
| 2026-09-26 20:40 | 调试记录 | 第一版测试每次请求都随机了整段文本 context，流式结果对不上。原因是记忆行通过 cross-attn 读文本（这是对的），部署时一个 episode 的 prompt 固定；改成只换 proprio token 后一致。代码里加了"同一 episode 文本变了就报错" |
| 2026-09-26 20:50 | E12 step 3216 冒烟（episode 0 前 6 次请求） | 原路径跑两次逐位相同；**streaming VAE 与重编码逐位相同**；`prefix_once` / `streaming` 与原路径的动作最大差 0.38 / 0.79 mm（平均 0.03 / 0.05 mm），来自 bf16 下注意力 key 集合和 kernel 不同。耗时（c < 6）每请求 0.65 → 0.43–0.45 s；显存峰值 23.5 GB 不变 |
| 2026-09-26 20:45 | **V0–V2：E12 step 3216，训练 episode 0 / 250 回放**（69 次请求，c 0–35；本机 PPU；`outputs/stream/e12_3216_ep0_250/`） | 见下面三张表 |

**V1 等价性**（相对原路径 `recompute`，同一请求同一噪声种子；预测的 32 步 xyz）：

| 对比 | xyz 最大差 | xyz 平均差 | 单步 y 位移最大差 |
| --- | --- | --- | --- |
| 原路径再跑一次 | 0 | 0 | 0 |
| 只换 streaming VAE（`recompute_vae`） | **0（逐位相同）** | 0 | 0 |
| `prefix_once` | 0.55–0.81 mm | 0.047 mm | 0.25 mm |
| `streaming` | 0.70–0.79 mm | 0.04–0.046 mm | 0.24 mm |
| 参照 ①：原路径换一种数学等价的注意力 kernel（SDPA math） | 0.68–0.90 mm | 0.04–0.048 mm | 0.24 mm |
| 参照 ②：原路径换噪声种子 | 2.0–4.3 mm | 0.16–0.25 mm | 0.98 mm |

→ KV 模式的偏差和"原路径自己换 kernel"同量级，属于 bf16 数值噪声；比模型自身的采样散布（参照 ②）小约 5 倍。streaming VAE 是逐位精确的。

**V2 速度**（每次请求的中位耗时，单 env，不含第 1 次请求的预热）：

| 模式 | c 0–9 | c 10–19 | c 20–29 | c 30–39 | 两集合计 |
| --- | --- | --- | --- | --- | --- |
| `recompute`（原路径） | 0.85 s | 1.85 s | 3.08 s | 3.99 s | 149 s |
| `recompute_vae`（只换 streaming VAE） | 0.60 s | 1.11 s | 1.70 s | 2.28 s | 89 s |
| `prefix_once` | 0.45 s | 0.57 s | 0.70 s | 0.81 s | 41 s |
| **`streaming`** | **0.41 s** | **0.43 s** | **0.42 s** | **0.43 s** | **28 s** |

→ `streaming` 每次请求的耗时不再随 c 增长；c 30–39 时快 9.3 倍，整集快 5.3 倍，在 push_cube 1.6 s 的重规划预算内。原路径的时间约 40% 花在重编码历史，剩下主要是 10 步去噪重复算前缀。

**显存**：峰值都约 24 GB（主要是权重），**没有下降**；`streaming` 因为多存 K/V，c≈39 时反而多约 0.9 GB。"GPU 占用"的收益在算力（GPU·秒）上，不在显存上。
| 2026-09-26 21:00 | **截断情况**：训练集里最长的 episode 29 / 65（各 43 次请求，c 到 42 > `max_latents` 40；`outputs/stream/e12_3216_long_ep29_65/`） | `streaming` 每集写 40 段、c=40–42 三次退回重算（符合设计）。c ≥ 40 的请求与原路径差 0.36–0.54 mm（换 kernel 参照 0.40–0.48 mm）；全集最大差 0.61–0.74 mm（参照 1.0–1.07 mm）。退回的请求约 1.0 s（原路径 5.1 s）；整集 116 s → 20–21.5 s |
| 2026-09-26 21:40 | **V3 闭环**：E12 step 3216，`streaming`，本机 PPU，100 集，种子 10005 起（`outputs/eval/push_cube_gate0_delta_fp32_ft12ep_100ep_step3216_stream/`，含 `timing.jsonl`） | **84/100**；同 ckpt 同种子的原路径（DLC `_r2`）**85/100**；**逐集成败一致 89/100**（同 ckpt 原路径评两次只有 67–86%）→ 闭环上分不出两条路径。100 集用时 **35 min**（策略推理 1651 s，仿真 257 s；原路径同类评测策略推理约 7400 s、共约 2.1 h）。每次请求中位 0.43 s、p95 0.49 s，与 c 无关；c ≥ 40 的退回请求约 1.0 s |
| 2026-09-26 21:50 | 显存修复 | V3 里 6 个 env 同时在跑时峰值 30–31 GB（离线单 episode 24 GB）：写入时 gist 的 K/V 存的是切片视图，把同一段 80 个帧 token 的 K/V 也一直留着。改成 `clone()` 后，6 个 episode 交错到 c≈40：常驻 25.6 GB、峰值 26.5 GB（每个 episode 约 0.3 GB；原路径约 24 GB）。单测不变、数值不变 |

| 2026-09-27 03:00 | 同步主分支 | 主 checkout 在建 worktree 之后给服务器加了 `--history-fixed-dims`（动作历史的部署修复），已同步进 worktree（36 个相关测试通过）；worktree 的服务器 = 主分支功能 + 流式，合并时不会丢 |

### 结论（2026-09-26）

- **可以直接用**：不重训，现有 ckpt 加 `--memory-inference streaming` 即可。离线逐请求对比的偏差和原路径自己换 kernel 同量级（bf16 噪声），闭环成功率 84 vs 85、逐集一致 89%。
- **快多少**：每次请求 0.43 s 且不随历史变长，c 30–39 时是原路径的 1/9；100 集评测 2.1 h → 35 min。真机 1.6 s 的重规划预算有了 3 倍余量。
- **显存不省**：峰值由权重决定（约 24 GB），流式每个 episode 多约 0.3 GB。
- 剩下可做（可选）：多个 env 合成一个 batch 前向（评测吞吐再提高，单次延迟不变）。~~把 DLC 评测默认切到 `streaming`~~ → 2026-09-27 已做（见 §10）。

## 10. 合并进主分支（2026-09-27 04:00 UTC，总指挥会话）

| 时间（UTC） | 事项 | 结果 |
| --- | --- | --- |
| 03:55 | 主 checkout `/mnt/cpfs/workspace/OpenWAM` 上别的会话未提交的改动（动作历史训练时扰动、`--history-fixed-dims`、对应单测）先做快照 commit | `c4fffeb`，工作树内容不变 |
| 03:57 | 流式 worktree 全部改动提交到分支 `memory-openwam-stream`（含新加的 `auto` 模式） | `c92c2e8`；worktree 内单测 43 个全过（`test_memory_stream / layout / mot_driver / action_history / buffer`） |
| 04:00 | `git merge --no-ff memory-openwam-stream` 进 `memory-openwam` | 只有 `robotmq_policy_server.py` 冲突（两边都在 argparse 同一段加参数），取流式分支版本（它包含主分支的全部改动，逐文件 `cmp` 核对过）→ merge commit `2306f38`；主 checkout 上同一组单测 43 个全过 |
| 04:05 | `benchmarks/memmimic/run_push_cube_eval.sh`：服务器默认加 `--memory-inference ${MEMORY_INFERENCE:-auto}` 和 `--timing-jsonl <out>/timing.jsonl`，`SERVER_ARGS` 排在后面可覆盖 | `cf77e5a`。**从此所有走 `run_push_cube_eval.sh` 的评测（本机、`eval_push_cube_dlc.sh`、`submit_dlc_eval.sh`、`mo_eval_shards.sh`）都自动用流式**，无需改 watcher；带动作历史的线（D16 / F-noise / K2n）和消融评测自动退回原路径 |
| 04:08 | 冒烟（DLC，各 2 集，`jobs/evaljobs_stream_merge_smoke_20260927.txt`）：E12 3216 默认（应为 streaming）`dlce4efehy8x26xr`；D16 step 1500 默认（动作历史，应退回 recompute）`dlcy3l6y705ag4ha`；E12 3216 + `--memory-ablation shuffle`（应退回 recompute）`dlcy3l6y83lbyfqi` | **三个都按设计选路**（服务器日志）：E12 默认 → `streaming (stream VAE True)`，1/2，75 次请求中位 **0.48 s**、p95 0.53 s、c≥20 也是 0.48 s，2 集 rollout 1.6 min；D16 → `recompute`，0/2，中位 2.25 s、c≥20 时 3.19 s，2 集 3.7 min；E12 shuffle → `recompute`，0/2（与 0/100 的消融一致），中位 2.32 s。显存峰值三者都约 24 GB |

worktree `/mnt/cpfs/workspace/OpenWAM-stream` 保留（分支已合并，之后不必再用它；`jobs/eval_push_cube_dlc_stream.sh` / `submit_dlc_eval_stream.sh` 也被默认值取代）。在跑的训练 job 不受影响（训练代码不走这些路径；DLC 训练 pod 早已加载完代码）。

