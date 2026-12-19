# 03 · 代码设计

设计推导在 `/mnt/cpfs/workspace/memory-openwam/DESIGN.md`（§3–§7）；本篇只记录落到代码里的部分。

## 1. 核心思路

ActionDiT 和 foundation 权重都不改，只在 video 侧 token 序列前面拼一块记忆前缀：

```
[ A | F_1..F_c | G_0..G_c ] [ F_cur | N_1 N_2 ] [ action ]
  anchor  历史 chunk latent  每个 latent 8 个 gist   原 OpenWAM 窗口
```

原来的 `build_cross_modal_attention_mask` 换成 role-aware mask。gist 只由干净的历史观测写入，
只被未来帧和 action 读取。

### 可见性（行 = query，列 = key）

| query | 能看到 |
| --- | --- |
| memory-write 行 `A / F_k / G_k` | anchor、`F_k`、`F_{k-1}`、`G_{≤k}` |
| `F_cur` | 只有自己 |
| `N` | anchor + `G_{≤c}` + `F_cur` + `N`（+ action，mutual） |
| action | anchor + `G_{≤c}` + `F_cur`（+ `N`，mutual） |

另外，memory 行在 cross-attn 里看不到 proprio。

### 门

每层有一个标量门，作为 additive float mask 加在 reader→gist 的 attention logit 上。
初值 `gate_init`，目前默认 −4，gate0 实验中为 0。`use_gist_gate=false` 表示不用门。

### 动作历史（`memory.action_history`，2026-09-24 新增）

对应 GMP 的 `include_action_history`。记忆槽 `t ≥ 1` 对应的是观测第 `t` 个 latent 期间执行的指令，
也就是控制步 `[16(t-1), 16t)`；anchor 槽（t=0）没有过去的动作，填 0。每槽 16 × 10 的归一化位姿，
再拼上 10 倍的逐步差分（推速信息靠差分表达），经过 `MLP(320→1024→3072)` 得到一个向量，加到该槽全部 8 个 gist 上。
MLP 输出层初始化为 0，所以打开这个开关时，模型和不带动作历史的模型逐位相同（已在 gate0 权重上验证）。

- 训练：reader 从 `action0`（录制的指令）取，用训练 action 统计量做 min-max 归一化。
- 部署：服务器每次请求后记下本块的前 16 步（仿真会执行的部分），用 ckpt 里 `normalization_stats.npy` 的 `action` 统计量归一化；
  第 `c` 次请求时正好有 `c` 块，拼起来和训练走同一个函数 `memory_action_history`。
- 打开了开关却没收到 `memory_actions` 时直接报错（`wan_backbone._prepend_memory_prefix`），防止动作输入在中途被悄悄丢掉。

### 部署端：历史里的常数维（`--history-fixed-dims`，2026-09-26）

`benchmarks/memmimic/robotmq_policy_server.py` 把每次请求执行的前 `exec_horizon` 步写进动作历史。默认写模型的原始输出；
`--history-fixed-dims 0=0.1,2=0.365,9=0.08` 让这些维改写成固定值（push_cube 的 x / z / 夹爪：录制指令里恒定，仿真也只动 y）。
**增量模型必须带**：它的历史用 `state` 统计量归一化（`_memory_action_stats`），这三维的 state 范围只有 0.88 / 2.95 / 0.033 mm，
原始输出 ±2 mm 的抖动会被裁成 ±1，而训练时恒为 0.887 / 1.0 / 0.363。绝对动作模型用 action 统计量（常数维拓宽到 1 m），不受影响。
诊断见 01"动作历史偏移测试"一节。

### 动作历史的训练时扰动（anti-copycat，2026-09-26）

`memory.action_history_noise_offset`（每槽常数偏移的标准差）、`action_history_noise_drift`（每槽内线性漂移的标准差，模拟推速误差）、
`action_history_dropout`（整段历史置零的概率），单位都是归一化后的位姿。只作用在真实槽上（anchor 和 padding 不动），只在训练时生效
（`base.perturb_action_history`，由 `_augment_memory_inputs` 调用）。单测在 `tests/test_memory_action_history.py`。

### 只留首帧画面的记忆（`memory.history_video_blind`，实验 B，2026-09-27）

`MemoryConfig.history_video_blind`（默认 false，训练命令 `+model.architecture.memory.history_video_blind=true`）：记忆槽、时间戳和动作历史不变，
历史槽（t>0）的画面 latent 在进入记忆行之前换成 anchor 槽的 latent（detach）。实现是 `memory_tokens.blind_history_latents`，
在 `wan_backbone.py` 三处调用：`_prepend_memory_prefix`（训练 forward / 部署 recompute，在 patchify、gist 与动作历史相加之前）、
`_memory_stream_write`（streaming 每槽写入读 `latents_at([0])`）、`_memory_prefix_kv`（prefix_once 和截断重建）。padding 槽不动。
开关随 ckpt 的 config 走，部署端不用加参数。单测 `tests/test_memory_history_blind.py`。**目前是主 checkout 的未提交改动**（补丁 `jobs/blindvid_openwam_patch_20260927.diff`）。

### 增量动作表示（`dataloader.action_repr: delta`，2026-09-25）

xyz 改为逐步增量：`d_0 = a_0 − s_0`（相对窗口起点的 proprio），`d_i = a_i − a_{i−1}`；rot6d 和夹爪仍为绝对值（`pose10_to_delta` / `delta_to_pose10`）。
统计量写在 `openwam_normalization_stats_delta.npy`（包含 command-to-command 和 command-to-state 两种增量），部署键 `memmimic_delta10` /
`memmimic_delta10_state`，所以要同时设 `dataloader.action_mode=memmimic_delta10`。服务器从 ckpt 配置读 `action_repr`，把预测的增量从当前
proprio 起累加（`MemMimicPolicyServer.to_absolute`）；x、z 本来就被 GMP agent 的 `movement_constraints: [y]` 锁住。

### 动作数值精度（2026-09-25 修复）

`base.generate` 的动作样本用 float32 保存和做 Euler 积分，只在每次前向时 `.to(model dtype)`；`compute_loss` 里干净动作、噪声、
flow 目标都是 float32，只有 `noisy_actions` 转成 bf16 送进网络。原因：bf16 会把归一化动作量化到约 2⁻⁸，在 MemMimic 的 y 上是 0.72 mm/步，
逐步速度的量化约 0.007 m/s，约等于 push_cube 推速档距（0.0134）的一半。同一个种子的初始噪声不变（仍按 bf16 生成后再转 float32）。

### 时间对齐（push_cube，10 Hz）

1 latent = 4 帧（stride 4）= 16 控制步。`window_stride=16` 让窗口起点落在 latent 边界。
每次 replan 执行 16 步，正好写入 1 个 gist。`max_latents=40` 覆盖整条 episode（约 36 个 latent）。

## 2. 代码地图

| 文件 | 作用 |
| --- | --- |
| `openwam/model/architectures/utils/memory_layout.py` | token 布局（batch 内 c 可不同，用 pad + valid 处理）、role-aware joint mask `(B,1,S,S)`、gist 门 selector、记忆 token 的绝对时间 RoPE（gist 的空间轴标记为 −1） |
| `openwam/model/architectures/utils/memory_tokens.py` | `MemoryConfig`（对应 `architecture.memory.*`）+ `MemoryTokens`（gist embedding `(1,8,3072)` + 每层门） |
| `openwam/model/video_backbone/wan_backbone.py` | `prepare()` 拼接记忆前缀（t=0 调制、绝对时间 RoPE）；memory 行在 cross-attn 里屏蔽 proprio；`finalize()` 只解码窗口；`encode_memory_clips()` |
| `openwam/model/architectures/dual_system/mot_driver.py` | 存在 `memory_layout` 时改用新 mask；逐层加门 |
| `openwam/model/architectures/dual_system/joint_self_attn.py` | 把记忆输入接到 `vb.prepare`；video-only 路径也使用 memory mask |
| `openwam/model/architectures/base.py` | `_init_memory`、`_collect_memory_inputs`、`_augment_memory_inputs`（clean-context noise / memory dropout）；`load_checkpoint` 允许缺少 `memory.*` |
| `openwam/dataloader/memmimic.py` + `configs/dataloader/memmimic.yaml` | MemMimic zarr → α 契约：10-D（xyz + rot6d + gripper）映射到槽位 0:10；常数维（x、z、gripper）拓宽到单位区间；支持读 latent 缓存 |
| `openwam/train/utils/optimizer_groups.py` | `training.memory_lr`：记忆参数单独一个 LR 组 |
| `openwam/deploy/memory_buffer.py`、`deploy/policy.py`、`deploy/engine.py` | 部署：每步收帧，每 4 帧组成一个 chunk，replan 时重编码前缀（Phase 1，只支持 sync executor） |
| `scripts/precompute_memmimic_latents.py` | 逐 episode 一次性完成 VAE 编码 |
| `configs/train_memmimic.yaml` | push_cube 训练配置 |
| `benchmarks/memmimic/*` | 评测桥，见 [04](04-evaluation.md) |

## 3. 配置项（`model.architecture.memory.*`）

| 键 | 默认 | 含义 |
| --- | --- | --- |
| `enabled` | true | 关掉后退化成原 OpenWAM（同时设 `dataloader.memory_enabled=false`） |
| `gist_tokens` | 8 | 每个 latent 的 gist 数 |
| `max_latents` | 40 | 记忆里最多保留多少个历史 latent |
| `action_history` | false | 动作历史加进 gist（需同时开 `dataloader.memory_action_history`） |
| `action_history_steps` / `action_history_dim` | 16 / 10 | 每槽步数 / 动作宽度 |
| `recent_kv` | false | 是否额外给 F_c 的 KV（消融 #2） |
| `f_cur_reads_memory` | false | F_cur 是否读记忆（消融 #9） |
| `use_gist_gate` / `gate_init` | true / −4.0 | 门 |
| `memory_dropout` | 0.1 | 训练时随机丢弃记忆 |
| `clean_noise_prob` / `clean_noise_scale` | 0.5 / 0.3 | 给历史 clean latent 加噪 |

hydra 新增的键要写成 `+task.xxx` / `+model.xxx`。

## 4. 不变量与测试

```bash
.venv/bin/python -m pytest -q tests/test_memory_layout.py tests/test_memory_buffer.py tests/test_memmimic_bridge.py tests/test_memory_action_history.py
```

`test_memory_action_history.py`：槽对齐（anchor 为 0，截断后仍按绝对时间取）、部署端逐块拼接 == reader、零初始化无影响且可训练、reader 取的是录制指令。

- memory 块的 mask 与 CoCo 的 `allowed` 逐元素一致（CoCo 只作 oracle）
- 并行 teacher-forcing 与逐 latent KV 流式的结果等价（误差 1e−4）
- mask 满足因果、隔离，pad 和 dropout 行为正确；cross-attn 屏蔽 proprio
- deploy buffer 与 dataloader 的历史对齐
- rot6d 约定互换：GMP 用 R 的前两行，OpenWAM 用前两列

改 mask、布局或部署 buffer 时，以上测试必须全部通过。

## 5. Phase 2 流式推理（worktree `OpenWAM-stream`，2026-09-26）

推理时记忆前缀以逐层 K/V 缓存的形式存在（`prefix_once` / `streaming` 两档），文件和不变量见 [07 §8](07-streaming-inference.md)。
新增的不变量（`tests/test_memory_stream.py`）：

- KV 模式与并行前缀的视频、动作预测一致（fp32 1e−4；门打开、proprio 对记忆行屏蔽、两种 mask 模式、有/无 `recent_kv`、截断退回）
- 读取 mask 只从 `build_memory_joint_mask` 切出来，不另写规则；缓存列顺序 = `memory_reader_key_index`
- 记忆行读文本 prompt：同一 episode 文本 context 变了必须报错
- streaming VAE 与整段编码逐元素一致

## 6. RMBench worktree（`OpenWAM-rmbench`，分支 `memory-openwam-rmbench`）与主分支的差异

RMBench 支线的代码改动都在这个 worktree（未 commit），详细见 [06-rmbench.md](06-rmbench.md) §4。合并回主分支时要注意：

- **数据读取**：新增 `openwam/dataloader/rmbench.py`（RoboTwin HDF5 + 记忆）、`configs/{dataloader/rmbench,train_rmbench}.yaml`、
  `scripts/{make_rmbench_view,precompute_rmbench_latents}.py`、`tests/test_rmbench_reader.py`；`robotwin.py` 多任务类加 `_sub_dataset_cls` 与 `_kwargs_from_config`；registry 注册 `rmbench`。
- **部署（2026-09-27）**：`openwam/deploy/policy.py::_build_conditions` 只在 `SyncInferenceExecutor.will_generate()`（新方法，动作缓冲区为空）为真时才
  `memory_buffer.snapshot()`。主分支仍是每步快照：记忆输入相同，但非重规划步也会跑分块边界检查，产生 "not on a chunk boundary" 误报，还多一次每步复制帧列表。
  push_cube 评测服务器（`benchmarks/memmimic/robotmq_policy_server.py`）自己管记忆前缀、不走 `_build_conditions`，所以主分支暂不同步。
  单测 `tests/test_memory_buffer.py::test_policy_snapshots_memory_only_at_replans`。
- **训练调度**（总管会话，2026-09-27）：`openwam/train/utils/training_utils.py::build_cosine_scheduler` 加了可选键 `lr_total_opt_steps` / `lr_skip_opt_steps`
  （默认关），用于权重 warm-start 后把学习率调度快进到原 run 的位置（32 卡接着训）。
