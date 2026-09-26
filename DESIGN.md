# Memory-OpenWAM：把 CoCo MemoryWAM 的记忆语义接进 OpenWAM-Alpha 的 World-Action 联合架构

> 依据：`/mnt/cpfs/workspace/OpenWAM`（commit 345f733）与
> `/mnt/cpfs/workspace/coco_pretrain_memory/memory_causal_wan`（commit 0e156db）的实际代码，不是论文描述。
> 文中 `file:line` 均可直接打开核对。

---

## 0. 一句话结论

**不 merge 两个 repo，也不动 OpenWAM 的 ActionDiT。** 只在 OpenWAM 的 video 侧 token 序列前面
追加一块 “记忆前缀” `[A | F_1..F_c | G_0..G_c]`，用一个 role-aware mask 取代
`build_cross_modal_attention_mask`，其余（Wan DiT 权重、ActionDiT 权重、80-D 表示、
文本/proprio 条件、flow-matching loss、deploy executor）全部原样保留。
CoCo 的东西只搬四样：gist token 参数、gist 的 RoPE 标记、memory 可见性规则、
per-layer KV 的流式写/读。CoCo 代码不在运行时 import，只作为单测的 oracle。

这样做之所以自然，是因为两边的 action expert 读视频的方式**本来就是同一种机制**：
CoCo action expert 读的是 video block 自己的 `self_attn.k/v`（`memory_causal_dit.py:266-272`
→ `action_expert.py:83-90`），OpenWAM MoT driver 也是把 video 与 action 的 Q/K/V 拼在一起做一次
attention（`mot_driver.py:212-230`）。差别只有两点：CoCo 的 video 看不到 action
（等价于 OpenWAM 的 `action_sees_video`），以及 CoCo 的 video 序列里多了 gist 和历史 clean latent。
所以“加记忆”在 OpenWAM 里就是：**多几类 token + 换一张 mask**。

---

## 1. 两边到底是什么（代码事实）

| | OpenWAM-Alpha dual_system / joint_self_attn | CoCo memory_causal_wan |
|---|---|---|
| World DiT | Wan2.2-TI2V-5B，dim 3072，24×128 heads，30 层 | 同一个 Wan2.2-TI2V-5B（`memory_causal_dit.py:40-56`） |
| Action 分支 | ActionDiT dim 1024 / FFN 4096 / 24×128 / 30 层，1D RoPE；文本+proprio 走 action 自己的 cross-attn（`separate_action_dit.py:781-870`） | 自研 action expert，同样 1024/4096/24×128/30 层，从 Wan 权重插值初始化（`action_expert.py:377-440`） |
| 视频 token 序列 | 一个窗口：`[F_cur | N_1 N_2]`，F_cur = 当前单帧 clean latent（t=0），N = 2 个 noisy 未来 latent；384×320 → 每 latent 120 token，共 360 | `[F_0..F_T | G_0..G_T | N]`，每 latent 追加 8 个 gist（`layout.py:95-180`） |
| v↔v mask | `first_frame_causal`：第 0 帧只看自己，其余全可见（`wan_backbone.py:245-250`） | memory-causal：见 §4 |
| v↔a mask | `mutual`：action 看全部视频；视频看 action，但**第 0 帧行除外**（`mask_modes.py:60-88`） | video 完全看不到 action；action 看 `F_0, F_c, G_{≤c}`（`action_layout.py:48-88`） |
| Action 序列 | 32 个 noisy action token；proprio 作为 1 个 context token（`base.py:521-612`） | state token + 16 步 action history + 16 noisy action（`action_layout.py:97-140`） |
| 训练样本 | episode 内滑窗，33 源步 → 9 帧 → 3 latent，`window_stride=1`（`configs/dataloader/libero.yaml`） | (episode, c)：完整 clean 前缀 F_0..F_c + 1 个 noisy latent，`training_sample_unit=noisy_chunk`（`config.py:131`） |
| 推理 | 每次 replan 重新 `generate(first_frame_image=当前图)`，**无跨调用状态**（`policy.py:84-102`、`sync_executor.py:44-66`） | per-layer `{anchor_kv, gist_kv, recent_kv}`，真实 latent 到来时 `append_ground_truth`，预测不写回（`inference.py:37-80, 224-330`） |
| 记忆写入条件 | 无 | 只有真实观测（`predict_velocity(update_memory=False)`，`inference.py:292-330`） |

两个直接推论：

1. **OpenWAM-Alpha 不只是“没有 persistent memory”，它连观测历史都没有**：窗口里唯一的 clean 内容是当前一帧。
   策略在观测层面是 Markov 的（当前图 + proprio + 文本）。
2. 因此“anchor + recent frame”这种最弱的 baseline 对 foundation model 来说也是**一条没训过的输入路径**。
   你在 LIBERO-Recovery 上量到过“打开未训练输入路径 −4.4 pt”，这里同样适用：
   所有含记忆的变体都必须经过 finetune 才有意义，推理期硬塞没有意义。

---

## 2. 对 26 节 12 个问题的直接回答

1. **OpenWAM 有没有 persistent memory？** 没有，而且比“fixed-window temporal context”还弱：默认窗口只有 1 帧 clean 观测，
   其余是待预测的未来。`dit_cache` 是 denoising 内的速度缓存（`deploy.yaml`），与记忆无关。
2. **gist 直接做 video 侧 token 是否最自然？** 是。gist 必须走 3072 宽的 video 残差流并被 video block 处理（CoCo 就是这么做的，
   `memory_causal_dit.py:317-328`），因为 (a) 未来视频预测也要读它；(b) MoT 每层都拼 K/V，放在 video 侧后 ActionDiT 零改动就能读到。
   放 action 侧（1024 宽）会让 world prediction 读不到记忆，否定。
3. **保留 OpenWAM ActionDiT？** 必须保留。CoCo 的 action expert 结构上几乎是同一个东西，但它是从 Wan 权重插值 + 400 条 RMBench episode 训出来的；
   OpenWAM 的是 518M 帧 world-action 联合预训练的。唯一会丢的是 CoCo 的 in-sequence state token 和 action history token，
   这两个可以之后作为 action 侧的可选附加 token 加回来（§8 ablation）。
4. **role-aware mask 怎么设计？** 见 §4 的表。核心是把 OpenWAM “第 0 帧行不看 action” 这条已有例外推广为
   “所有 memory-write 行（A、F_k、G_k）不看 N 和 X”。
5. **mutual 会不会 leak？** 会，且是两种 leak：(a) 训练时 G_k 看到 noisy 未来 N 和 noisy action X；
   (b) 训练时所有 video 行 cross-attend 到 proprio token，而 proprio 是窗口起点时刻的状态，对 t<c 的 G_t 来说是未来信息，
   推理时写 G_t 时又根本没有这个 proprio。解法：memory-write 行只保留 `mutual` 之外的可见性，并且 cross-attn 的 context mask
   对 memory 行屏蔽 proprio token（只看文本）。`mutual` 只保留在 `{F_cur, N} ↔ X` 这一块，world-action coupling 不受影响。
6. **gist 是 KV-space 还是 hidden token？** 只能是 hidden token 逐层传播；“每层 KV”是推理时缓存的东西，不是另一种设计。
   训练时它就是序列成员，没有第二种选择。
7. **每层都做 memory 还是部分层？** 每层。MoT 每层都做 mixed attention（`bridge_interval=1`），部分层只是省算力；
   在 ≤3k token 的序列上没有省的必要。CoCo 也是全层（`inference.py:249-289`）。
8. **训练策略？** full finetune（与官方 downstream 配方一致，避免引入 LoRA 混淆变量），新增参数只有 8×3072 的 gist embedding
   和每层一个“gist 读取门”标量。关键是让初始化时模型函数与 foundation 完全一致（门初始化为关），再让模型自己学着打开。见 §6。
9. **80-D 表示保留？** 完全保留，记忆只在 video 侧。
10. **训练/推理对齐？** 先定义 streaming 语义（§5.1），训练布局是它在时刻 c 的并行展开（§5.2），并用单测强制
    “并行 teacher-forcing 得到的 G_k == 逐 latent 用 KV cache 得到的 G_k”。
11. **保留“预测不入记忆”？** 保留。OpenWAM deploy 本来就丢弃预测视频（`decode_video: false`）和未执行的 action 尾巴，语义天然一致。
12. **哪些 benchmark 最能验证？** 首个验证任务用 MemMimic 的 Iterative Pushing（`push_cube`）：任务定义上无记忆必败，
    你已有 GMP 97/100 与无记忆 DP 0/100 的括号和现成评测链路，信号接近二值（§9.1）。
    之后是 RMBench 8 任务（与 CoCo MemoryWAM 同口径），再是 LIBERO-10 + LIBERO-Recovery；RoboTwin 子集只做回归。
---

## 3. 目标架构与 token 布局

时间单位：**1 latent = 4 个采样帧 = 16 个控制步**（LIBERO/RoboTwin 配置 `video_stride=4`，Wan VAE 4× 时间压缩且首帧独立，
`wan_backbone.py:110-114`）。记 s_j 为第 j 个采样帧，A = s_0 单独编码的 anchor latent，F_k = s_{4k-3..4k} 编码的 chunk latent。

在 replan 时刻 c（当前图 = s_{4c}）的 joint 序列：

```
video 侧（dim 3072，Wan DiT 处理）
┌────────┬──────────────────┬───────────────────┬──────────┬────────────────┐
│  A     │  F_1 ... F_c     │  G_0 G_1 ... G_c  │  F_cur   │  N_{c+1} N_{c+2}│
│ anchor │ 历史 chunk latent │ 每 latent 8 gist   │ 当前单帧 │  noisy 未来     │
│ t=0    │ t=0（训练时才有） │ t=0               │ t=0      │  t=σ           │
└────────┴──────────────────┴───────────────────┴──────────┴────────────────┘
action 侧（dim 1024，ActionDiT 处理）
┌──────────────────────────┐
│  X_1 ... X_32  noisy     │   proprio、文本仍走 action 自己的 cross-attn，不变
└──────────────────────────┘
```

关于 **F_cur 与 F_c 并存**的说明：OpenWAM 的 TI2V 条件是“当前图单独编码成一个 latent 放在位置 0”，
foundation 权重是按这个契约训的；CoCo 的 recent 是一个 4 帧 chunk latent。两者分布不同。
为了不动 foundation 的输入契约，`[F_cur | N]` 这一块保持与今天**逐 bit 相同**（同样的 patchify、
同样的 t=0 / t=σ、同样的相对 RoPE 位置），记忆块只是前缀。
F_c 的作用是写 G_c；G_c 写完后 F_c 的 KV 是否保留作为 “recent detail” 是一个 ablation（§8），默认不保留。

**推理时**（Phase 2 流式）：序列里只有 `[F_cur | N]` 和 `[X]` 作为 query，`A / G_{≤c}` 只以 per-layer KV 形式存在；
每 16 步真实观测到齐后，把 `[F_c | G_c]` 作为 query 过一遍 30 层并只缓存它们的 K/V。
这和 CoCo `IncrementalMemoryState.append_ground_truth` 一模一样，只是 query 里多了 OpenWAM 的 F_cur。

**RoPE**：全部用 episode 绝对 latent 索引。A 在 0，F_k / G_k 在 k，F_cur 在 c，N 在 c+1、c+2。
gist 的空间轴用 CoCo 的 −1 标记（`memory_causal_dit.py:412-432`）。因为 RoPE 是相对的，
`[F_cur | N]` 内部的相对位置与今天完全一致。

**t_mod**：memory 块全部 t=0（沿用 `build_time_modulation` 的 per-token 路径，`dit_forward.py:32-45`），
与 OpenWAM 现在给 clean 首帧 t=0 的做法同源。

**输出头**：`finalize()` 只对 `[F_cur | N]` 切片做 head/unpatchify，loss 仍只落在 N（首帧 skip 逻辑不变）。

---

## 4. Role-aware mask（训练时的并行布局）

行 = query，列 = key。✓ 可见，✗ 不可见。角色：A anchor；F_k 历史 chunk（1≤k≤c）；G_k gist；
F_cur 当前帧；N noisy 未来；X noisy action。

| query \ key | A | F_j (j≤c) | G_j | F_cur | N | X |
|---|---|---|---|---|---|---|
| **A, G_0**（memory write, k=0） | ✓ | ✗ | G_0 | ✗ | ✗ | ✗ |
| **F_k, G_k**（memory write, k≥1） | ✓ | j∈{k, k−1} | j≤k | ✗ | ✗ | ✗ |
| **F_cur** | ✓ *（可选，默认 ✗）* | ✗ | ≤c *（可选，默认 ✗）* | ✓ | ✗ | ✗ |
| **N** | ✓ | ✗ | ≤c | ✓ | 同窗口 ✓ | ✓（保留 mutual） |
| **X** | ✓ | ✗ | ≤c | ✓ | ✓（保留 mutual） | ✓ |

- 前两行逐字复刻 CoCo `MemoryTokenLayout.allowed`（`layout.py:60-92`）的 memory 分支。
- N 行、X 行对 `{F_cur, N, X}` 这一子块的规则就是今天的 `mutual` + `first_frame_causal`
  （`mask_modes.py:60-88`），可以继续用 `attention_mask_mode` 切到 `action_sees_video` 做 ablation。
- F_cur 默认保持今天的“只看自己”，这样 foundation 在这一行上的函数完全不变；
  让 F_cur 读记忆（CoCo 的 F_c 行为）是 §8 的 ablation。
- **cross-attn 的 context mask**：memory-write 行（A、F_k、G_k）只看文本 token，屏蔽 proprio token；
  F_cur、N 看文本 + proprio（与今天一致）。Wan cross-attn 已支持 (B, L, L_ctx) 的逐行 mask
  （`wan_backbone.py:579-584`）。
- 可行性：SDPA 用一张 (S, S) 的 bool/float mask（`mot_driver.py:127-140`）。序列规模：
  H_max=16 时 video 侧 = 120 + 16×120 + 17×8 + 360 ≈ 2.6k token，加 32 action，远小于 Wan 预训练的 token 数。
  不需要 CoCo 的 compact-KV / FA4 varlen 路径。

**正确性论证**（为什么并行布局 == 流式写入）：G_k 在每一层只读 `A, F_k, F_{k-1}, G_{≤k}` 的 K/V，
这些 K/V 又只由同样受限的 hidden state 产生；按层归纳，G_k 在训练时的值只依赖 s_0..s_{4k}，
与 c、N、X、proprio(c) 无关。推理时按 k 递增逐个写入并缓存 K/V，得到相同的值。
这是 Phase 0 必须用单测钉死的等式（§7）。

---

## 5. 训练 / 流式推理的严格对齐

### 5.1 先定义 streaming 语义（推理是标准，训练去对齐它）

```
reset(episode):
    A  ← VAE(s_0 单帧)                       # 即今天的 first_frame_latents 路径
    M  ← write([A | G_0])                    # per-layer KV：anchor_kv, gist_kv
    c  ← 0
loop:
    obs ← 当前图 s_{4c}、proprio(16c)、文本
    F_cur ← VAE(obs 单帧)                    # 与今天完全相同
    (video_pred, X) ← denoise([F_cur | N], [X]) 读 M   # 不写 M
    执行 X[:inference_horizon]               # 16 或 32 步
    每收满 4 个新采样帧 s_{4k-3..4k}:
        F_k ← VAE(chunk)                     # Phase 1: 重编码 [s_0 .. s_{4k}] 取最后一个 latent；Phase 2: streaming VAE
        M   ← M ∪ write([F_k | G_k]) 读 M    # 只缓存 K/V，F_k 的 KV 默认丢弃，G_k 的保留
        c   ← k
```

三条硬规则：
1. 只有真实观测写 M；video_pred、X、未执行的 action 尾巴都不写。
2. 写 M 的 cadence 固定为每 16 控制步 1 个 latent，与 `inference_horizon` 解耦（horizon=32 时一次写两个 gist）。
3. 写 M 的 forward 里没有 N、X、proprio；训练 mask 必须让 memory 行看不到这三者（§4）。

### 5.2 训练样本 = 时刻 c 的并行展开

样本键 (episode, c)，c 在 episode 内**均匀采样**（CoCo 的 flat noisy-chunk 采样，`config.py:131-133`）。
每个样本返回：
- `memory_latents`：`[A, F_1..F_c]`（预先按 episode 编码好的 latent 序列切片；一个 episode 只过一次 VAE）
- OpenWAM 现有窗口：从源步 16c 开始的 33 步 → 9 帧、32 action、proprio(16c)、prompt。这部分零改动。

历史长度上限 H_max（默认 16 latent = 256 控制步）；超过时保留 A 与最近 H_max−1 个 F_k、G_k
（G 的绝对 RoPE 位置不动）。推理时的 KV 也做同样的截断，保持一致。

可选增强（都来自 CoCo，成本低）：
- clean-context noise：p=0.5、scale≤0.3 在 F_k 上混高斯，A 不动（`loss.py:22-44`）。
- memory dropout：p=0.1 整体屏蔽 G 块，让模型不过度依赖记忆，也方便推理期做 “no gist” 对照。

### 5.3 与 OpenWAM 已有对象的对应

| 概念 | Phase 1（teacher forcing 验证） | Phase 2（真正流式） |
|---|---|---|
| 记忆状态 | 每次 replan 用缓存的历史 latent 重算一遍 memory 前缀（≤2k token，30 层，代价可忽略） | `MemoryState`：per-layer `{anchor_kv, gist_kv, recent_kv}`，同 CoCo `LayerMemory` |
| VAE | 重编码 `[s_0..s_{4k}]` 取尾 latent（精确、O(T)，LIBERO ≤33 latent 可接受） | 移植 CoCo `streaming_vae.py`（64 行，Wan2.2 VAE causal conv cache） |
| deploy 接入点 | `JointInferenceEngine.generate` 前组装 `memory_latents` | engine 持有 `MemoryState`，`reset()`/`write()`/`generate()` |

---

## 6. 预训练权重如何平稳接纳 gist

新增参数：`memory_gist_tokens (1, 8, 3072)`，init `randn/√dim`（同 CoCo）；
每层一个 **gist 读取门** `b_l`（标量，加在 N、X、F_cur 行对 G 列的 attention logit 上，init −8，
即初始时 gist 对读者几乎不可见）。SDPA 支持 float additive mask，实现是把 bool mask 转成 `0/−inf`
再加 `b_l`。这不是 CoCo 的做法，是我为“先保住 foundation 函数，再逐步打开记忆”加的；
它的价值是 step 0 的 loss 与 baseline 一致，训练曲线上任何变化都可归因于记忆。

训练配方（在 OpenWAM 现有 trainer 内，DeepSpeed ZeRO-2 + grad ckpt）：
- 初始化：`training.finetune_ckpt_path = <OpenWAM-Alpha-Pretrain-Foundation-Model>`，
  加载时允许新 key 缺失（只允许 `memory_gist_tokens` 与门标量，其他 key 仍 strict）。
- 全参 finetune；`video_lr` 取 base 的 0.5 倍，`action_lr` = base（OpenWAM 已有这两个 knob）。
- 不做 “先 freeze backbone 只训 gist” 的阶段：只有 24k 参数可训时，冻结的网络不会产生有用的 gist；
  门机制已经给了同样的“不破坏”保证。
- 不做 LoRA、不做蒸馏：官方 downstream 配方是全参，保持可比。
- batch：token 数从 392 涨到 ~2.6k，per-GPU batch 从 16 降到 2–4；8 卡有效 batch 16–32。

---

## 7. 实施路线与 OpenWAM 改动清单

### Phase 0：基础设施 + 等价性测试（不训练）

改动点全部在 OpenWAM 内，新增约 600 行：

| 文件 | 改动 |
|---|---|
| `openwam/model/architectures/utils/memory_layout.py`（新） | 角色/时间索引的 `MemoryTokenLayout`，`build_memory_joint_mask()`，输出 bool mask + 可选 float 门偏置；`memory.enabled=false` 时返回与 `build_cross_modal_attention_mask` 逐元素相同的 mask |
| `openwam/model/video_backbone/wan_backbone.py` | `prepare()` 接受 `memory_latents`，拼接 `[A, F_1..F_c, G_0..G_c]` 到 hidden_states 前缀，扩展 `rope_freqs`（绝对 latent 位置 + gist 空间 −1 标记）、per-token `time_mod`（t=0），把 layout 放进 `state.extras`；`post_attn_at_layer` 用逐行 context mask 屏蔽 memory 行的 proprio；`finalize()` 只切窗口 token |
| `openwam/model/architectures/dual_system/mot_driver.py` | `run_joint_loop` 若 `extras` 里有 layout 则用新 mask 构造器；`_mixed_attention` 支持 float mask |
| `openwam/model/architectures/base.py` | `prepare_inputs` 读取样本里的历史 latent；`load_checkpoint` 的新 key allowlist；`generate()` 接受 `memory_latents` |
| `openwam/dataloader/bases/lerobot_v3_reader.py` | 可选 `memory: {enabled, max_latents, latent_cache_dir}`，按 (episode, c) 采样，返回 `memory_latents` 切片；一次性 per-episode VAE 编码脚本放 `scripts/` |
| `openwam/deploy/engine.py` | Phase 1：维护历史帧缓冲并在 `generate` 前组装 `memory_latents`；Phase 2：`MemoryState` |
| `configs/model/dual_system.yaml` | `architecture.memory: {enabled, gist_tokens: 8, max_latents: 16, recent_kv: false, f_cur_reads_memory: false, gate_init: -8, memory_dropout: 0.1}` |

测试（`tests/`）：
1. `memory.enabled=false` 时 mask、forward 输出与现版本逐 bit 相同（回归）。
2. video 子块 mask 与 CoCo `MemoryTokenLayout.allowed` 在随机 (T, h·w, 8) 下逐元素一致（CoCo 只在测试里 import）。
3. **并行 vs 流式等价**：随机权重的小 Wan（2 层、dim 64），并行布局算出的 G_k、F_cur/N 输出，与逐 latent 写 KV 再预测的结果一致（fp32 下 1e-5）。
4. memory 行看不到 proprio 的 cross-attn mask 断言。

### Phase 1：验证 gist bottleneck（teacher forcing，~2–3 周）

从 OpenWAM-Alpha foundation 出发，在 RMBench 8 任务上跑 §8 的梯子；推理用 “每次 replan 重算 memory 前缀” 的简单流式（§5.3 左列）。
这一版的目标只有一个：**在 c 较大的任务上，Full-Gist 明显好于 No-Gist 与 Anchor+Recent，且 Shuffled-Gist 明显差于 Full-Gist。**
达不到就不值得做 Phase 2。

### Phase 2：per-layer KV 流式（~2 周）

`MemoryState` + streaming VAE，LIBERO-10 / LIBERO-Recovery 上验证长 episode；再看 H_max 和 gist 数的 scaling。

---

## 8. 实验矩阵

全部从同一个 foundation checkpoint、同样 step 数、同样数据 finetune，一行一个变量：

| # | 变体 | 说明 |
|---|---|---|
| 0a | OpenWAM baseline | 官方 downstream 配方，不加任何 token |
| 0b | 同布局无记忆 | `memory.enabled` 但 G 块全屏蔽、无 A：验证新代码路径本身不掉点 |
| 1 | Anchor only | 只有 A |
| 2 | Anchor + Recent | A + F_c 的 KV（`recent_kv=true`，无 G） |
| 3 | + Latest gist only | A + G_c |
| 4 | **+ Full gist history** | A + G_0..G_c（主方法） |
| 5 | Full gist, shuffled time | 推理期打乱 G 的时间顺序（CoCo `shuffle_gist_time`，`inference.py:78-89`） |
| 6 | Full gist, zero value | 推理期 gist value 置零：区分“看到了 key”与“用到了内容” |
| 7 | 全历史 clean frames | 不压缩，A + F_1..F_c 全部作为 KV：短 horizon 上界，说明 gist 的信息损失 |
| 8 | gist 数 2 / 4 / 8 / 16 | |
| 9 | F_cur 读记忆 | CoCo 的 F_c 行为（表 4 的可选项） |
| 10 | `action_sees_video` | N 行不看 X，检验 mutual 对记忆模型是否仍有益 |
| 11 | + action history token | 在 action 侧加 16 步已执行 action 作为 clean token（补回 CoCo 唯一多出来的东西） |
| 12 | 去掉 gist 门 / 门 init 0 | 验证 §6 的门是否必要 |

最能说明“学到了时间历史”的是 4 vs 3 vs 5 vs 6 四个对比；2 vs 4 说明压缩记忆优于只看最近；7 vs 4 说明压缩代价。

---

## 9. Benchmark 选择

### 9.1 首个验证任务：MemMimic Iterative Pushing（`push_cube`）

**为什么先做它。** 任务定义（`mujoco-env/config/task/push_cube.yaml`、`push_cube_judge.py`）：每个 episode 的方块滑动摩擦在
0.005–0.015 随机且画面里看不出；机器人推 6 次，**最后 3 次都停进目标 ±5 cm 才算成功**；推完方块回到起点，
“上一次用多快、停在哪”只存在于历史里，专家在 15 档推速上二分查找。你在 M0 已复现：GMP gated **97/100**，
无记忆 DP **0/100**。所以这个任务给出的是接近二值的信号：Markov 的 OpenWAM baseline 应当 ≈0，
记忆版若 work 应当显著拉开，且 shuffled / zero-value gist 应回落到 0 附近。评测链路（Pro5000 + robotmq +
`rollout_policy_parallel.py`）、数据（`/mnt/cpfs/shared/datasets/memmimic/v1/push_cube`）都已就位。

**数据事实。** 500 episode 全成功，545–711 步（均值 572）@ 10 Hz；单路第三视角 256×256；
zarr 每 episode 含 `third_person_camera (T,256,256,3)`、`robot0_tcp_xyz_wxyz (T,7)`、`robot0_gripper_width (T,1)`、
`action0_tcp_xyz_wxyz (T,7)`、`action0_gripper_width (T,1)`，以及方块位姿/摩擦等特权量（只用于诊断）。
GMP 训练时用 `traj_num: 64`、`max_history_len: 30`。

**到 OpenWAM-α 契约的映射。** GMP 的 10-D = tcp xyz(3) + rot6d(6) + 夹爪宽(1)，
与 α 左臂槽位 `0:3 xyz, 3:9 rot6d, 9 gripper` **一一对应**：`unify_action_map: ["0-9"]`、`unify_state_map: ["0-9"]`。
注意三点：(a) rot6d 按 α 规则走 identity 归一化；(b) 夹爪恒 0.08（`move_gripper: false`）、运动只在 y 轴
（`movement_constraints: ["y"]`），min-max 统计会出现 max==min，这些维要么 mask 掉（`action_mask`/`proprio_mask` 置 False），
要么 pin 统计量，不能让归一化除零；(c) 图像 256×256 → 单视角 256×320（resize 或 pad），`multiview: false`，
每 latent 8×10 = 80 token。读法上推荐先把 zarr 转成 LeRobot v3 再复用 `LeRobotV3Reader`，
这样 §5.2 的 (episode, c) 记忆采样只写一次，RMBench / LIBERO 也能用。

**时间契约。** 10 Hz 下 33 步窗口 = 3.3 s（32 action），1 latent = 16 步 = 1.6 s；一次 trial ≈ 95 步 ≈ 6 latent，
整条 episode ≈ 36 latent。这个任务要记住至少前 3 次 trial 的结果，所以 `max_latents` 设 40 覆盖整条 episode；
训练序列 ≈ 80 + 36×80 + 37×8 + 240 + 32 ≈ 3.5k token，仍然很小。`inference_horizon=16`，每次 replan 恰好写 1 个 gist。

**评测桥。** 写一个 robotmq policy server 包装 OpenWAM `WAMPolicy`：回答 `policy_config` 请求时给出
`image_length=1 / proprio_length=1 / image_indices=[0] / proprio_indices=[0]`，让 env 只送最新一帧和最新 proprio
（`rollout_policy_parallel.py:80-101`）；每步 `predict_action`；episode reset 时清空 memory。复用
`outputs/gmp_push_cube_eval_20260917/run.sh` 的并行 rollout 协议（100 ep，start_seed 10005）。
要确认的一点：MuJoCo env 是否按 wall-clock 推进；5B 模型每 16 步做一次 10-step denoise，若 env 不等待就要用
OpenWAM 的 async executor 或把 env 改成步同步。

**训练与判读。** 数据默认用全部 500 条；另跑一个 64 条的版本与 GMP 做数据效率对比。报告：总成功率；
逐 trial 的 success@k（第 4/5/6 次是否进框，记忆的作用应集中在 k≥2）；推速–摩擦斜率图（沿用你 M3 的设计，
斜率为正说明模型在用历史做系统辨识）。§8 的梯子在这个任务上至少跑 0a、0b、2、3、4、5、6 七行。

### 9.2 后续 benchmark

- **RMBench 8 任务**（`battery_try, blocks_ranking_try, cover_blocks, press_button, put_back_block, rearrange_blocks, swap_T, swap_blocks`）。
  专为记忆设计；CoCo 仓库自带 LeRobot 数据（`datasets/rmbench_lerobot_dataset.py`）和 socket RPC eval server，
  可与 MemoryWAM（8 任务 × 100 rollout）同口径对比。环境是 RoboTwin 2.0（SAPIEN + cuRobo），OpenWAM 有 RoboTwin reader 和 eval client。
- **LIBERO-10 + LIBERO-Recovery**。LIBERO-10 是两阶段任务，当前帧对“做到哪一步”常常歧义；Recovery 评测你已搭好
  （`RSS/jobs/recovery-eval-5kpro.yaml`），且量化过“纯推理期加初始帧 −8.7 pt”，一个带历史 finetune 的模型正是论文
  `(temporal)` 变体最可能的真实做法。
- **RoboTwin 10 任务子集**：基本是 Markov 任务，只用来证明记忆不伤 world-action coupling。

评测口径统一按 episode 内的 c 分桶报告（c<4 / 4–8 / >8 latent），记忆收益应随 c 增大。

## 10. 风险与待验证项

1. **Foundation checkpoint 拿不到（当前最大阻塞）**：本机已查 `/mnt/cpfs/shared/models`、`/mnt/cpfs/feiyang`、
   `/mnt/cpfs/workspace` 均无 `OpenWAM-Alpha-Pretrain-Foundation-Model`；ModelScope 无此记录
   （`OpenWAM/OpenWAM-Alpha-Pretrain-Foundation-Model` 返回 record not found）；HF 本机不通；
   官方下载脚本只支持 HF（`scripts/download_assets/download_openwam_checkpoints.py`）。需要一台有外网的机器拉 24.8 GB
   放到 OSS/CPFS。拿不到就只能从 Wan2.2 起训，那与 CoCo 无异，方案的核心前提（继承 world-action 预训练）不成立。
2. **RMBench 的 action 表示**：CoCo 用 14-D joint；OpenWAM-Alpha 的 RoboTwin 配方是 eef 20-D → 80-D unify（`configs/dataloader/robotwin.yaml:20-22`）。
   要确认 RMBench 的 LeRobot 数据里存了 eef pose（RoboTwin 2.0 原始数据两者都有）；否则要走 joint 模式，foundation 权重对 joint 空间的收益会打折。
3. **Wan 实现差异**：OpenWAM vendored 的 Wan 与 CoCo 依赖的 DiffSynth Wan 的 block 结构相同（`self_attn.q/k/v/o`、`norm_q/k`、`modulation`、`gate`），
   但 torch 版本（2.7.1 vs 2.11）与 attention 后端（SDPA vs FA4）不同，所以只搬语义不搬代码；CoCo 只做测试 oracle。
4. **首帧 latent 与 chunk latent 并存**（§3）是我为保护 foundation 输入契约做的取舍，不是 CoCo 的做法；ablation 9 检验反向选择。
5. **算力**：token 数 ×6.6，5B 全参 + DeepSpeed ZeRO-2，需要 8 卡节点；本机 PPU 单卡不能训。评测 RMBench 需要 NVIDIA GPU（SAPIEN）。
6. **短 horizon 上可能看不到收益**甚至略负（token 更多、分布更宽）；这是预期内的，结论要看按 c 分桶的曲线，不看总平均。

---

## 11. 实现记录（2026-09-23，OpenWAM 分支 `memory-openwam`）

Phase 0 + push_cube 数据接入已完成，与 §7 的清单一一对应；与设计的差异用 **(变)** 标出。

| 文件 | 内容 |
|---|---|
| `openwam/model/architectures/utils/memory_layout.py` | `MemoryTokenLayout`、`build_memory_token_layout`（batch 内 c 可不同：pad + `valid`）、`build_memory_joint_mask`（§4 的表，输出 `(B,1,S,S)`）、`build_gist_gate_selector`、`build_memory_rope_freqs`（逐样本 `(B,S,1,D/2)`，gist 空间轴用 −1 标记） |
| `openwam/model/architectures/utils/memory_tokens.py` | `MemoryConfig` + `MemoryTokens`（gist embedding `(1,8,3072)` + 每层门标量）。**(变)** `gate_init` 从 −8 调到 −4：smoke 显示 −8 时门梯度 ~5e−5，Adam 下打开需要十几万步；−4 时 gist 相对权重仍只有 e^−4 |
| `openwam/model/video_backbone/wan_backbone.py` | `prepare()` 接 `memory_latents/memory_times/memory_context_index/memory_tokens` 并拼前缀（t=0 调制、绝对时间 RoPE）；`_memory_context_mask` 让 memory 行在 cross-attn 里看不到 proprio；`finalize()` 只解码窗口；`encode_memory_clips()` |
| `openwam/model/architectures/dual_system/mot_driver.py` | 有 `memory_layout` 时用 role-aware mask；门以 additive float mask 逐层加在 reader→gist 的 logit 上 |
| `openwam/model/architectures/base.py` | `_init_memory`、`_collect_memory_inputs`（VAE 编码 + 按 `memory_times` 选 slot + pad）、`_augment_memory_inputs`（clean-context noise、memory dropout）、`load_checkpoint` 允许 `memory.*` 缺失、`prepare_memory_inputs` |
| `openwam/model/architectures/dual_system/joint_self_attn.py` | 把记忆输入接到 `vb.prepare`，给 driver 传 mask cfg / 门；video-only 路径也走 memory mask |
| `openwam/dataloader/memmimic.py` + `configs/dataloader/memmimic.yaml` | zarr → α 契约；10-D = xyz+rot6d+gripper → 槽位 0:10；`window_stride=16` 使窗口起点落在 latent 边界；常数维（x、z、gripper）拓宽到单位区间；统计写 `openwam_normalization_stats.npy` |
| `openwam/train/utils/optimizer_groups.py` | **(新)** `memory_lr`：记忆参数单独一个 LR 组（默认配置 1e−3） |
| `openwam/deploy/memory_buffer.py`、`deploy/policy.py`、`deploy/engine.py` | Phase 1 部署：每个控制步收帧、每 4 帧一个 chunk、replan 时重编码前缀（§5.3 左列）；只支持 sync executor |
| `scripts/precompute_memmimic_latents.py` | 逐 episode 一次性 VAE 编码历史流（训练期跳过在线 VAE） |
| `tests/test_memory_layout.py`、`tests/test_memory_buffer.py` | 12 个测试：memory 块与 CoCo `allowed` 逐元素一致 ×3；并行 teacher-forcing == 逐 latent KV 流式（gist hidden 与窗口输出，1e−4）×2；mask 因果/隔离/pad/dropout；门 selector；cross-attn 屏蔽 proprio；deploy buffer 与 reader 对齐 |

**smoke（单卡 PPU，真实 foundation 权重）**：batch 内 c=0 与 c=30 混合，video token 2968 + action 32；forward+backward 11 s，峰值 36.5 GiB；gist/门/video/action 均有梯度；门在初值下 gist 可见与否 loss 差 <0.5%。

**训练期瓶颈**：在线 VAE 编码 121 帧历史约 10 s/样本，正式训练前先跑 `precompute_memmimic_latents.py` 并设 `memory_latent_cache_dir`。
