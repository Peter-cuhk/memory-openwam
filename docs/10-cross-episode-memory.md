# 10 跨 episode 记忆（xep）：LIBERO dataloader + 模型支持 + 提速

分支 `memory-openwam-xep`，worktree `/mnt/cpfs/workspace/OpenWAM-xep`（2026-09-29 从 `memory-openwam` 0da7014 开）。
本会话（「Memory OpenWAM 跨集问题」）负责。隔壁会话「LIBERO Recovery 数据对应问题」做的是**单 episode 拼接**
（失败段 + 人工接管拼成一条，分支 `memory-openwam-librecov`），两条线不共享文件。

## 1. 要做什么（会议任务）

写一个 dataloader：每个训练样本 = 当前 episode 的窗口 + **本 episode 历史**（intra-episode）+ **其他轮次的失败轨迹**
（cross-episode，中间隔着 reset，多对一）。batch 内用 padding 对齐，要快；在 LIBERO 上测速。
用户（2026-09-29）：开分支实现、自己迭代，训练和速度都要快。

## 2. 设计决定

### 2.1 模型：多 episode 放在一条"流时间轴"上（已实现，commit 5ddd7d0）

- 每个记忆槽多带一个 **episode age**（0 = 当前 episode，k = k 个 episode 之前）。所有槽共用一条时间轴：
  旧 episode 在前，episode 之间留 reset 间隔，当前 episode 的 anchor 仍是 slot 0（时间不必为 0），窗口在 c。
- mask 只多一条规则：**写记忆的行只看自己 episode 的 anchor（该 episode 第一个槽）和自己 episode 的 F_{t-1}**；
  gist 在流时间上因果、跨 episode 可见；读者（未来帧 / 动作）看当前 anchor + 所有 gist。
  - 为什么每个旧 episode 的第一个槽都要当它自己的 anchor：部署时旧 episode 的 gist 是它"还在进行时"写的，
    那时它的行能看到自己的首帧；训练若不给，gist 数值就和部署对不上。
- 可选 `memory.episode_embed=N`：按 age 的可学习 embedding（零初始化），让读者不只靠 RoPE 时间区分"上一轮"和"这一轮"。
- **不变量（有测试）**：episode 全 0 时 mask 与原单 episode 逐元素相同；多 episode 的并行前向 = 逐 episode 流式写
  （reset 时丢旧 anchor / recent 帧、保留 gist）的结果（`tests/test_memory_cross_episode.py`，1e-4）。
  原有 33 个记忆测试全过。
- 部署：跨 episode 的槽选择每次请求 recompute（`prefix_once`）即与训练逐位一致；streaming 只覆盖连续未截断的情形（同单 episode）。

### 2.2 数据：预先把一切算成 latent（训练时不解码视频、不跑 VAE）

- 动作/状态表示对齐 **OpenWAM-Alpha-Sim-LIBERO**（`/mnt/cpfs/workspace/models/openwam/OpenWAM-Alpha-Sim-LIBERO`，
  隔壁会话下载）的 `native_delta_eef10`：state = [xyz, rot6d(R), 夹爪开度 ±1]，action = [原生 Δxyz, rot6d(Exp(原生 Δ轴角)), 夹爪命令 2a−1]。
  **实测**：用这套换算把本地 no_noops v3（273,465 帧，与 ckpt stats 的帧数相同）算一遍，xyz / 夹爪维的 min/max/mean
  与 ckpt 的 normalization_stats 一致到 5 位小数（rot6d 维 ckpt 固定成 identity，按设计不比）。
- 画面：384×320 L 形拼图（agentview→256×320、wrist→128×160，右下黑）。**实测**：缓存帧与 OpenWAM `LiberoDataset`
  同一窗口的 9 帧逐像素相同（max diff 0）。
- 三类 episode（`scripts/build_libero_xep_cache.py`，index 已建）：

  | kind | 来源 | 数量 | 用途 |
  | --- | --- | --- | --- |
  | demo | LIBERO no_noops v3（spatial 432 + object 454） | 886 | 当前 episode |
  | expert | LIBERO-Recovery Expert clean（v2.1，object/spatial 来源，去掉 C 档） | 1820（strict 训练集 1820 / balanced 1651） | 当前 episode，带配对的失败 rollout 和接管步 |
  | fail | LIBERO_10_LL 失败 rollout（object 325 + spatial 84；超时、定长 280/220 步） | 409 | 只当跨 episode 上下文 |

  训练窗口共 26,142 个（demo 7,072 + expert 19,070；窗口起点在 latent 边界 16c）。
  失败 rollout 标了 `test_strict/test_balanced`（它上面有测试场景）：strict 下 object 28、spatial 58 条不能当上下文。
  **spatial 只剩 26 条可用失败 rollout，"同任务 K 条"经常凑不齐**；"table center" 任务没有失败 rollout。
- 缓存内容：每 episode 一个 `lat/<key>.pt`（整条 episode 的记忆 latent + 每个窗口的 3 个 latent）和 `arrays/<key>.npz`（原始 eef10）。
  本地 PPU 实测约 5 s/episode；全量 3115 条 → 8 PPU DLC job。

## 3. 实测：注意力内核（本机 PPU，torch 2.6）

| 设置 | fwd+bwd / 层 |
| --- | --- |
| S=4096 无 mask（flash） | 11.7 ms |
| S=4096 带 mask（efficient） | 24.4 ms |
| S=8192 无 mask（flash） | 43.7 ms |
| S=8192 带 mask（efficient） | 99.8 ms |

- 带任意 mask 时 flash 不可用（No available kernel），掉到 efficient，慢 2.1–2.3 倍。
- `flex_attention` 前向能编译运行，**反向在 PPU 上编译失败**（NoValidChoicesError / 改 kernel_options 也失败）→ 训练用不了。
- 另一个已知隐患（代码阅读，未实测）：带 gist 门时每层都新建一个 (B,1,S,S) float32 mask 并留到反向，S≈8k、B=2 时约 30 GB。

## 3b. 提速实测（本机 PPU，整模型 fwd+bwd，全参可训、grad ckpt，B=2）

| 记忆槽数 | dense | 结构化注意力 | 倍数 |
| --- | --- | --- | --- |
| 12 | 2.25 s | 1.94 s | 1.16× |
| 28 | 5.68 s | 3.94 s | 1.44× |
| 37 | 8.13 s | 5.08 s | 1.60× |

- 结构化注意力（`memory.structured_attention`，`utils/memory_attention.py`）：记忆写入行按槽只算"本 episode anchor + 上一槽 + 本槽 + 所有 gist"，读者行只算"当前 anchor + gist + 窗口 + 动作"。
  注意力单层 2.7–6.1× 快、显存约减半；与 dense SDPA 数值一致（float64 测试 1e-10，fp32 整模型 loss 相同到 7 位）。
- 旧 episode 不回传梯度（`memory.context_grad=false`，可选）：旧 episode 的记忆行只算一次前向，gist 以逐层 K/V 前缀进入主前向。
  前向与全梯度一致（fp64 整模型 ~3e-8），再快 1.14–1.43×；代价：当前 loss 不再训练"旧 episode 怎么写 gist"，age>0 的 episode embedding 不更新。**首轮 A 用全梯度**，这个开关留作提速对照。
- batch 4 比 batch 2 吞吐不涨（0.86 vs 0.83 samples/s，卡已满）；关 grad ckpt 快 1.28× 但 16 槽就 61 GB、36 槽 OOM → 不用。
- 数据侧：窗口 latent 和记忆 latent 全部预算好，T5 用 prompt 缓存（从带 T5 的 ckpt finetune 时保留 T5 权重但走缓存）。

## 4. 台账

| 时间 (UTC) | job | 内容 | 状态 |
| --- | --- | --- | --- |
| 2026-09-29 05:0x | `dlcq413bet4x41qt` | 建 xep 缓存（8 PPU，8 分片），输出 `memory-openwam/cache/libero_xep/` | **完成**（~75 min；886 demo / 1820 expert / 409 fail） |
| 2026-09-29 07:0x | `dlc1axyqdm9csbc0` | **A**：跨 episode 上下文（配对接管前缀 + 最多 1 条同任务失败，每条 8 latent，p_empty 0.2），结构化注意力，全梯度；2×accum2×8=32，4 epoch（3268 opt 步） | 已提交 |
| 2026-09-29 07:0x | `dlc1bhxx56x7t1ap` | **B**：同 A 但 `xep_enabled=false`（只有本 episode 历史），用来分离"跨 episode 上下文"的作用 | 已提交 |
| 2026-09-29 | — | 8 卡实测步速：A ≈2.4 s/微步（平均 15 槽），B ≈1.8 s/微步（平均 6 槽）；A 预计 ~4.2 h，B ~3 h | 训练中 |
| 2026-09-29 | `dlc118pl3edgi61n` | **A-fast**：A + `context_grad=false`（旧 episode 只前向） | **排队中被停**（StoppedByUser，08:34:27 UTC；停止者 UID 209928480368231295 = **shengpingyue**，同一时刻停了 xieyuxiang 名下全部 15 个排队 job，含 LIBERO Recovery 会话的 4 个；在跑的没动）→ 暂不重提，提速数据已有本机实测 |
| 2026-09-29 | 10×1 PPU | 基线 Sim-LIBERO（无记忆）strict 145 场景 | **排队中被停**（同上）→ 并入 A 训完后的评测批次 |
| 2026-09-29 11:17 | `dlc1axyqdm9csbc0` | **A 训完**（≈4.8 h） | 最终 ckpt 3 臂 × 5 pod + 基线 5 pod 已提交（`jobs/xep/evaljobs_libero_xep_ctx2_ep4.txt`） |
| 2026-09-29 09:29 | `dlc1bhxx56x7t1ap` | **B 训完**（Succeeded，≈3 h；ckpt 3000/4500/6000/6532，各 24.8 GB） | 最终 ckpt 评测 5 pod 已跑（`jobs/xep/evaljobs_libero_xep_intra_ep4.txt`） |
| 2026-09-29 08:4x | — | 评测改轻量：A/B 只评最终 ckpt、每个模型 5 个 1 卡 pod（A 三个臂、B 一个臂、基线一个臂）；watcher 只在账号已提交卡数 < 64 时才提交，不再堆队列 | 等训练结束 |

## 3c. 评测：LIBERO-Recovery 闭环 + 注入上一轮失败（`benchmarks/libero_recovery/`）

- 场景：`RSS/data/recovery_eval_splits/strict` 里 spatial 116 + object 29 = **145 个**失败快照（只有这两个 suite 有失败录像）。
- 协议（精确快照）：`set_init_state` 恢复到快照，**不扰动物体、不预设夹爪、不重置控制器目标、不跑 dummy 等待**
  （LIBERO 的 dummy 动作会张开夹爪，破坏与注入历史的连续性）；最多 520 步；成功 = env done。
  → 数字和 π0.5（39.8%）/ OFT（26.8%）那套带扰动的协议**不能直接比**。
- 记忆臂：`none`（只有本 episode 历史）/ `paired`（该场景自己那条失败 rollout 到快照为止，作为上一 episode，
  规则同训练：anchor + 尾部共 8 个 latent）/ `mismatch`（同任务另一条失败 rollout，截在同一步，对照）。
- 客户端：commit ab1db9b 的 eef10 客户端（HEAD 的是 7/8 维，与 Sim-LIBERO ckpt 不兼容）；服务端 reset 可带
  `memory_context` + `seed`，引擎用与训练共用的 `assemble_xep_memory` 组槽（有训练/部署一致性测试）。
- **本地冒烟（实测）**：Sim-LIBERO 基线在 clean（t=0）场景 3/3 成功（77–85 步）→ 客户端/画面/恢复链路正确；
  strict 恢复场景 4 个里 3 个成功（失败的那个跑满 520 步 ≈130 s）；注入路径（paired 臂）端到端跑通。
- 部署坑（已修）：带 T5 的 ckpt + prompt 缓存训练出的 ckpt 仍带冻结 T5，部署按缓存配置不建 T5 → strict load 报多余 key；
  现在加载时忽略这些冻结 T5 key（T5 另从 base 路径加载，权重相同）。
- 自动评测：`jobs/xep/wait_and_eval_xep.sh`（本机 nohup）等训练写 `TRAIN_DONE` 后提交：最终 ckpt 全部臂 × 10 分片，
  其余保留的 ckpt 只跑关键臂 × 5 分片。汇总：`python jobs/xep/summarize_eval_xep.py`。

## 3d. 结果（LIBERO-Recovery strict，spatial+object 145 场景，精确快照协议，520 步；实测，每场景 1 次 rollout）

| 模型 | 记忆臂 | 总 | object (29) | spatial (116) |
| --- | --- | --- | --- | --- |
| 基线 Sim-LIBERO（无记忆，未见过恢复数据） | none | 87/145 (60.0%) | 19 (65.5%) | 68 (58.6%) |
| **B**（本 episode 历史，恢复数据训练） | none | **100/145 (69.0%)** | 24 (82.8%) | 76 (65.5%) |
| A（跨 episode 训练） | none | 94/145 (64.8%) | 24 (82.8%) | 70 (60.3%) |
| A | mismatch（同任务另一条失败） | 93/145 (64.1%) | 26 (89.7%) | 67 (57.8%) |
| A | **paired（该场景自己的失败前缀）** | 87/145 (60.0%) | 23 (79.3%) | 64 (55.2%) |
| B2（B + gate_init 0，门打开：−0.12） | none | 99/145 (68.3%) | 25 (86.2%) | 74 (63.8%) |
| A2（A + gate_init 0，门打开：−0.14） | none | 95/145 (65.5%) | 26 (89.7%) | 69 (59.5%) |
| A2 | mismatch | 97/145 (66.9%) | 27 (93.1%) | 70 (60.3%) |
| A2 | **paired** | **101/145 (69.7%)** | 25 (86.2%) | 76 (65.5%) |

逐场景配对（McNemar，双侧）：

| 比较 | 前者独赢 | 后者独赢 | p |
| --- | --- | --- | --- |
| B vs 基线 | 31 | 18 | 0.085 |
| A-none vs 基线 | 28 | 21 | 0.39 |
| B vs A-none | 21 | 15 | 0.41 |
| A-paired vs A-none | 10 | 17 | 0.25 |
| A-paired vs A-mismatch | 6 | 12 | 0.24 |
| A-paired vs B | 13 | 26 | 0.053 |

第二轮（gate 0）：

| 比较 | 前者独赢 | 后者独赢 | p |
| --- | --- | --- | --- |
| A2-paired vs A2-none | 8 | 2 | 0.11 |
| A2-paired vs A2-mismatch | 12 | 8 | 0.50 |
| A2-mismatch vs A2-none | 8 | 6 | 0.79 |
| A2-paired vs B2 | 12 | 10 | 0.83 |
| B2 vs 基线 | 29 | 17 | 0.10 |

**第二轮实测结论**：记忆门打开后，注入该场景自己的失败前缀有正向趋势（比 none 多 6 个场景，8 比 2，p=0.11），
但和"不给上下文、只用本 episode 历史"的 B2 持平（69.7% vs 68.3%），teacher forcing 下有无前缀动作 loss 也完全一样。
**所以在 LIBERO-Recovery 上没有证据表明跨 episode 失败记忆有用**；在恢复数据上训练本身比基线高 8–10 点（都 p≈0.1）。

**第一轮实测结论**：注入"这一轮之前的失败"没有带来提升（paired 比 none 少 7 个场景、比 mismatch 少 6 个），方向一致但都不显著；
在恢复数据上训练（B、A）比基线高 5–9 点，也未到显著。145 场景 × 1 次 rollout 的噪声很大（每对比较有 25–50 个场景结果翻转）。

**未验证的解释**（待诊断）：恢复任务里失败状态本身已在当前画面里，专家接管动作只取决于当前状态，
"之前怎么失败的"对预测动作几乎没有额外信息 → 模型学会忽略上下文，推理时注入反而是分布扰动。
这和 push_cube（摩擦只能从之前几推推断）性质不同。

### 3e. 诊断：第一轮 A/B 的记忆根本没打开（实测）

| 模型 | gist 门（初值 −4） | 专家窗口动作 loss：有配对失败前缀 / 无 |
| --- | --- | --- |
| A | 均值 −3.99（−4.06…−3.89） | 0.0158 / 0.0159（差 −0.0001 ± 0.0003） |
| B | 均值 −3.97 | 0.0207 / 0.0170（+22%，B 训练时没见过上下文） |
| **A2**（gate 0） | 均值 −0.14（−0.32…−0.02），**已打开** | **0.0159 / 0.0159**（差 +0.0001 ± 0.0003） |
| B2（gate 0） | 均值 −0.12 | 0.0200 / 0.0167（+20%，没见过上下文） |

- **A2 的门开了，有无配对失败前缀的动作 loss 仍然完全一样** → 不是"读不到"，而是**上一轮失败对预测专家接管动作没有信息量**
  （teacher forcing 下测得；A2 训练时 80% 的样本带上下文，也没学出依赖）。这支持"恢复任务在当前画面里已经可解"的解释。

- 门 3268 步几乎没动 → 读者对 gist 的相对权重始终约 e^−4 ≈ 2%，记忆（本 episode 的和跨 episode 的）基本没被用。
  A 有没有上下文 loss 一样 → **第一轮的"跨 episode 没用"不是对这个问题的有效检验**。
- 这正是 push_cube 踩过的坑：gate −4 的首跑 0/100，gate 0 才起来（最好的 N 配方 `gate_init: 0.0`）。这次用了默认 −4，是我的疏忽。
- 第二轮：A2 / B2 = A / B + `gate_init=0.0`，其余不变（2026-09-29 14:43 UTC 提交）。
  B2（`dlc24cutm277zbkx`）17:44 UTC 训完（≈3 h），最终 ckpt 评测 5 pod 已提交；A2（`dlc1vvn7yiqgu36l`）训练中。
- A/B 的中间 ckpt（3000/4500/6000，共 149 GB）按"评完删中间 ckpt"规则已删；最终 ckpt 保留。

## 4b. 整体结论（2026-09-29 晚）

1. 工程部分完成且都有验证：跨 episode 布局（等价性测试）、LIBERO 缓存 + reader + 分桶 sampler、结构化注意力（整模型 1.2–1.6×）、
   无梯度上下文（再 1.14–1.43×）、预计算 latent / prompt 缓存、闭环评测 + 注入。
2. 科学部分：LIBERO-Recovery 不是检验跨 episode 记忆的好任务——失败状态已经在当前画面里，接管动作只由当前状态决定，
   上一轮怎么失败对预测动作没有信息（A2 的 loss 诊断实测为 0 差异；闭环最多是不显著的正向趋势）。
3. 要证明这套跨 episode 机制有用，需要"上一轮里有、当前画面里没有"的信息，例如**跨 episode 版 push_cube**：
   每推一次就 reset 成一个新 episode（摩擦跨 episode 不变），只有靠跨 episode 记忆才能从前几推推断摩擦。
   这个任务的单 episode 版本我们已做到 85–93%，是现成的对照（待用户定是否做）。

## 5. 下一步

- 候选 1（推荐）：跨 episode 版 push_cube（见 4b.3），直接检验"跨 reset 传递信息"。
- 候选 2：LIBERO-Recovery 上每场景多次 rollout（降噪），确认 A2-paired 的 +6 场景趋势是否真实。
- 候选 3：无梯度上下文（A-fast）在 8 卡上的实际步速和效果（排队中被停过，未重提）。
- 权重：4 个最终 ckpt 已按规则移 OSS（`oss://ali-pai-oss-ppu/PeterX/memory-openwam/outputs/libero_xep/...`），中间 ckpt 已删。
