# 07 · Phase 2：流式推理（逐层 KV 缓存 + streaming VAE）

2026-09-26 用户要推进 DESIGN 路线第 4 步。本篇是计划，做完后把实测结果补到 §6 和 [04](04-evaluation.md)。

## 1. 这是什么、不是什么

- **只改推理，不重训。** 训练布局本来就是按流式语义设计的（DESIGN §4 末尾的正确性论证、§5）：记忆行只看 A、F_k、F_{k−1}、G_{≤k}，
  看不到当前窗口、噪声、动作和 proprio；RoPE 用 episode 内的绝对 latent 位置。所以 G_k 在每一层的 K/V 只取决于 s_0..s_{4k}，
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
