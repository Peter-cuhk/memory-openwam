# 06 · RMBench 支线

用户 2026-09-26：把 RMBench 下载到 shared data，**另拨 16 卡训一版 Memory-OpenWAM、20 epoch**，看效果。
这条支线和 push_cube 主线（01–05，另一个会话在推进）分开：**代码在独立 worktree、输出在独立目录**，互不影响。

## 0. 现状（2026-10-04 更新；只看这一节就够，下面 §1–§8 是按时间的原始记录）

**用户 2026-10-04 决定：RMBench 做到现在这样就收尾，不再追分**（"不是把 memory 作为创新点刷 SOTA，有 memory 就可以"）。最终配置 = **B**。

### 0.1 几个版本

B 的完整配置（batch、学习率、步数、记忆秒数、token 数）整理在 [rmbench-final-config.md](rmbench-final-config.md)。

| 版本 | 动作 | 记忆读取 | 起点 / 训练 | 最终权重（10-04 已移 OSS，`oss://ali-pai-oss-ppu/PeterX/memory-openwam/outputs/rmbench/<run>/`，含 config / 归一化 / tokenizer） |
| --- | --- | --- | --- | --- |
| r32b | eef 20 维（每步 cuRobo 规划） | 首帧 + 历史 gist（8 个/段） | foundation，20 epoch | `rmbench8_gist8_20ep_r32b/2026-09-27_15-23-45/training/checkpoint_step_4320.safetensors` |
| A | 关节 qpos 14 维 | 同上 | r32b step 4320 热启动，10 epoch | `rmbench8_joint_ws4320_p16/2026-09-29_13-51-33/training/checkpoint_step_5320.safetensors` |
| **B（最终）** | 关节 qpos | 同上 + **最近一段历史的完整 token**（`memory.recent_kv=true`） | 同 A | `rmbench8_joint_rkv_ws4320_p16/2026-09-29_13-51-31/training/checkpoint_step_5320.safetensors` |
| C | 关节 qpos | 同 B，gist 8 → **16** | 同 A | `rmbench8_joint_rkv_g16_ws4320_p16/2026-10-02_11-41-20/training/checkpoint_step_5320.safetensors` |

### 0.2 结果（实测）

B 每任务 100 集（800 集，10-04 13:18 UTC 全部完成）：

| 任务 | B | MemoryWAM（论文） |
| --- | --- | --- |
| put_back_block | 100/100 | 100 |
| swap_T | 100/100 | 94 |
| blocks_ranking_try | 75/100 | 100 |
| battery_try | 74/100 | 41 |
| cover_blocks | 68/100 | 98 |
| rearrange_blocks | 66/100 | 100 |
| swap_blocks | 20/100 | 100 |
| press_button | 0/100 | 87 |
| **8 任务平均** | **62.9%** | 90（这 8 个；论文 9 任务 83） |

- A vs B（10-01，同种子各 15–30 集/任务）：A 平均 35%、B 59% → "最近一段完整 token"有效；只换 qpos 不够。
- C vs B（10-04，按种子配对 308 集）：B 190 / C 173，只有 B 成功 34、只有 C 成功 17（p = 0.024）；put_back 10:0、cover 8:0 显著变差 → gist 加到 16 没用。
- press_button 诊断（10-01，逐步按钮 trace）：按压执行正常，但按的次数和卡片数字对不上，然后反复按确认钮直到超时 → 计数记忆不行 `[推测]`。swap_blocks 未深查。
- **关掉记忆的对照（10-06，实测，按种子配对）**：同一个 B 权重，评测时记忆只留首帧（`OPENWAM_MEMORY_ABLATION=anchor_only`，与 push_cube 的 `--memory-ablation anchor_only` 同义，`OpenWAM-rmbench/openwam/deploy/memory_buffer.py`）：
  - put_back_block：B 40/40 → **只留首帧 7/40**（只有 B 成功 33、只有消融成功 0，p ≈ 2e-10）
  - cover_blocks：28/39 → **8/39**（20 : 0，p ≈ 2e-6）
  - swap_T：40/40 → 39/40（这个任务对我们的模型来说不需要记忆）
  - → B 的分数里记忆的作用是实打实的。PPU job `dlc17xdloqd7p7i5`，结果 `outputs/eval_rmbench/jointB_final_anchoronly/`；为此临时从 OSS 拉回的 B 权重用完已删。

### 0.3 评测方式（两处都能评 qpos 模型，结果一致）

- **Pro5000**（子配额 302297，只用空卡、不排队，`jobs/pro5000_fill.py` 调度器 + `pro5000_fill_queue.txt`）：CPU 被别人占满，我们通常 2–3 个并发，一个 10 集分片 1–2.5 h。
- **PPU**（10-02 打通）：`jobs/eval_rmbench_ppu.sh`，一台 16 卡整机 12–16 个 worker；一个 10 集分片 8–12 h，但多台并行。前提：cuRobo 换桩、专家检查读 Pro5000 填好的缓存、open3d 用 CPU 版、空 libcuda 占位、每个 worker 自己的 XDG_RUNTIME_DIR。一致性对照（同种子 150 集）每任务差 0–2 集。
- 走过的坑（细节在 §8 对应日期）：专家缓存多 pod 同时追加被写坏；缓存缺口让 RMBench 静默换种子 / 无限扫种子；固定节点被别人占 CPU 排队 37 h；Mesa 临时目录竞争段错误；原地改正在执行的 bash 脚本。都已修，教训记在 memory `rmbench-ppu-eval`。

### 0.4 收尾待办

- [x] blocks_ranking_try s13（3/5）/ s15（5/5）跑完 → B 每任务 100 集齐了；Pro5000 调度器 10-04 20:57 UTC 停掉（队列全部完成）
- [x] 存储（用户 10-04 同意）：删了 16 个中间 ckpt（r32b step 4000、旧 16 卡 run step 2000、A/B/C step 5000/5250、eval_hold 里 8 个中间步硬链接）；r32b / A / B / C 最终权重整目录用 ossutil 传到 OSS（/mnt/oss 挂载断了），核对大小后删 CPFS 副本和 eval_hold 硬链接。`outputs/rmbench` 463 GB → 186 MB（只剩配置和日志）。脚本 `jobs/rmbench_ckpt_cleanup_20261004.sh`，日志同名 `.log`。要再评测时先用 ossutil 拉回本地或 pod 本地盘。评测录像（`outputs/eval_rmbench`，7.6 GB）保留。
- [x] 关掉记忆的对照（10-06，见 0.2）

## 1. 为什么是 RMBench、测什么

RMBench（RoboTwin 2.0 上的记忆任务集，ALOHA-AgileX 双臂）是 DESIGN.md §9 定的第二个验证集，
可以和 CoCo MemoryWAM 同口径比（同样 8 个任务、每个任务 50 条 clean 示教）。
训练用的 8 个任务：`battery_try, blocks_ranking_try, cover_blocks, press_button, put_back_block, rearrange_blocks, swap_T, swap_blocks`。
官方另有 4 个任务（classify_blocks, observe_and_pickup, place_block_mat, storage_blocks），数据也下了，这一版不训。

## 2. 决策

| 事项 | 选择 | 理由 |
| --- | --- | --- |
| 动作空间 | **eef 20 维绝对位姿**（每臂 xyz + rot6d + 夹爪），放到 80 维统一向量的 0:10 / 34:44 | OpenWAM 官方 RoboTwin 配方就是这个，评测客户端现成；foundation 预训练数据里没有 RoboTwin，关节 14 维也拿不到额外好处。CoCo MemoryWAM 用的是关节 14 维，所以和它比时动作空间不同 |
| 时间对齐 | 原始 HDF5 频率，33 步窗口 → 9 帧 + 32 动作；**1 latent = 16 步**；窗口只从 latent 边界起（`window_stride=16`） | 与 push_cube 相同的记忆写入节奏：部署时每重规划一次执行 16 步、写一个 gist |
| 画面 | 384×320 三相机 L 形拼图（头部在上，左右腕在下） | OpenWAM RoboTwin 配方 |
| 记忆长度 | `max_latents=64`：anchor + 最近 63 个 latent（约 1000 步） | episode 长度：battery_try ≤56 latent、cover_blocks ≤66、blocks_ranking_try 最长 153（中位 94）。64 能完整覆盖除 blocks_ranking_try 长尾外的所有 episode；再长算力吃不消（每个 latent 120+8 个 token） |
| 门 / 增强 / 动作历史 | 门初值 0；clean-context 加噪 0.5/0.3、memory dropout 0.1；不用动作历史 | push_cube 上门 −4 从没打开（0/100）、门 0 才起作用；动作历史在 push_cube 上有害；加噪参数与 CoCo MemoryWAM 的 RMBench 配置一致 |
| 学习率 | 5e-5 / 视频 2.5e-5 / 动作 5e-5 / 记忆 1e-3，余弦 | 与 push_cube 相同 |
| 训练量 | 16 PPU × **20 epoch**，每步 64 样本 | 用户指定 |

## 3. 数据

- 原始数据：`/mnt/cpfs/shared/datasets/rmbench/v1/`（HF `TianxingChen/RMBench`，12 任务 × 50 条 `demo_clean`，约 37 GB；见目录里的 MANIFEST.md）。
  **2,436 个文件逐个对过 hub 的 sha256，全部一致**（`verify_report.json`）。
  下载脚本 `memory-openwam/scripts/download_rmbench.py`（hf-mirror，走 HTTP 代理，要 unset ALL_PROXY），校验脚本 `scripts/verify_rmbench.py`（逐文件 sha256）。
- 8 个训练任务共 269,827 步、**每个 epoch 17,022 个窗口**（窗口起点每 16 步一个），20 epoch ≈ 5,300 步（每步 64 样本）。
- RoboTwin 布局的软链视图：`memory-openwam/cache/rmbench_view/<task>/aloha-agilex_clean_50 -> .../rmbench/v1/data/<task>/demo_clean`
  （`OpenWAM-rmbench/scripts/make_rmbench_view.py`）。8 个任务的 eef 归一化统计在 `rmbench_view/meta/robotwin_clean_50_normalization_stats.npy`。
- 记忆 latent 缓存：`memory-openwam/cache/rmbench_latents/<task>/episode<N>.pt`（`scripts/precompute_rmbench_latents.py`，本机 PPU 每条约 6 s）。

## 4. 代码（worktree `/mnt/cpfs/workspace/OpenWAM-rmbench`，分支 `memory-openwam-rmbench`）

| 文件 | 作用 |
| --- | --- |
| `openwam/dataloader/rmbench.py` | `RMBenchMemoryDataset`：在 `RoboTwinDataset` 上加记忆（latent 边界窗口、`memory_latents / memory_times / memory_context_index`，与 memmimic 同一契约）；`MultiTaskRMBenchDataset`：8 任务、共享统计 |
| `openwam/dataloader/robotwin.py` | 小改：多任务类可以指定子数据集类型（`_sub_dataset_cls`），`from_config` 拆出 `_kwargs_from_config` |
| `openwam/dataloader/registry.py` | 注册 `type: rmbench` |
| `configs/dataloader/rmbench.yaml`、`configs/train_rmbench.yaml` | 数据与训练配置 |
| `scripts/make_rmbench_view.py`、`scripts/precompute_rmbench_latents.py` | 视图、latent 缓存 |

worktree 共用 `OpenWAM/.venv`（软链）；venv 里的 editable 安装指向 `../OpenWAM`，所以**必须 `PYTHONPATH=/mnt/cpfs/workspace/OpenWAM-rmbench`**（入口脚本已设置）。

## 5. 训练

入口 `memory-openwam/jobs/train_rmbench.sh`（与 push_cube 入口同样的 batch 探测，探测用 c≥63 的最长记忆窗口），
job `jobs/train-rmbench8-gist8-20ep-16ppu.yaml`，输出 `memory-openwam/outputs/rmbench/<RUN_ID>/`。

| 日期 | run | job | 卡 × epoch | 状态 / 结果 |
| --- | --- | --- | --- | --- |
| 2026-09-27 | `rmbench8_gist8_20ep_r32b`（接着训，通信调优版） | `dlc14edcsqumolvz`（07:23 UTC 提交，2 pod × 16 PPU） | 同 r32（从 step 2000 接着训剩余 4320 步） | = r32 + 跨机通信调优：pod 环境变量 `NCCL_SOCKET_NTHREADS=4 NCCL_NSOCKS_PERTHREAD=4`（探针 2 GB allreduce 1.6 → 4.8 GB/s）、DeepSpeed `overlap_comm=true` + reduce/allgather bucket 1e9（`scripts/train.py` 新增可选键 `training.deepspeed_*`）。输出 `outputs/rmbench/rmbench8_gist8_20ep_r32b/` |
| 2026-09-27 | ~~`rmbench8_gist8_20ep_r32`~~ | ~~`dlc17zu13ezdlxd8`~~（06:41 提交，**07:21 在 step 55 停掉、无 ckpt**：单 socket TCP 跨机 30 s/步，只比 16 卡省 6 h；被 r32b 取代） | 32 PPU，从 `rmbench8_gist8_20ep` step 2000（优化器步 1000 / 5320）接着训剩余 4320 步 | 权重 warm-start + LR 调度快进（`+training.lr_total_opt_steps=5320 +training.lr_skip_opt_steps=1000`）；每卡 2 × 累积 1 = 64/步；`save_steps=500`（= 1.9 epoch）、keep 2、存完整状态；输出 `outputs/rmbench/rmbench8_gist8_20ep_r32/`；预计约 21 h |
| 2026-09-26 | `rmbench8_gist8_20ep` | `dlcu8getmqga34cr`（19:50 UTC 提交，当即调度；**2026-09-27 06:39 UTC 在约 micro-step 2180 停掉**，改 32 卡接着训，见上一行） | 16 PPU × 20 epoch（从 foundation） | 8 任务、eef 20 维、记忆 64 槽、门 0。batch 探测：每卡 4 OOM，**每卡 2 × 累积 2**（最长记忆窗口峰值 75 GB）。**17.4 s/micro-step（每步 32 样本），共 10,640 步 ≈ 51 h**，预计 09-28 23:00 UTC 左右结束。每 1000 micro-step（约 1.9 epoch）存一个、保留 4 个。输出 `outputs/rmbench/rmbench8_gist8_20ep/2026-09-27_04-05-55/training/` |

## 6. 评测

RMBench 仿真是 SAPIEN + cuRobo。DLC 容器里 NVIDIA 的 Vulkan 图形通道被挡住（团队实测），
SAPIEN 只能用 Mesa lavapipe（CPU 软件 Vulkan）渲染，GPU 只跑 cuRobo 和推理；**策略服务器和仿真客户端都放在同一个 Pro5000 pod 里**，
服务端用单独的 CUDA 版 venv `/mnt/cpfs/workspace/env/openwam-cuda`（PPU 的 venv 在 NVIDIA 上不能用）。完整记录见 [rmbench-eval-env.md](rmbench-eval-env.md)，要点：

- 已在 Pro5000 pod 验证：RMBench@`87e0498` + 资产、仿真 env（torch 2.7.1+cu128、cuRobo 为 sm_120 重编）、专家与 demo 回放、官方 `eval_policy()` 循环、
  **OpenWAM 原版 RoboTwin 客户端零改动接 RMBench**（假 server 走通）、OpenWAM CUDA venv。Pro5000 用 workspace **293248** / quota `quotam3rsay5sm3t`（16 卡，与别的评测共享）。
- 协议：seed 从 100000 起，专家先在该 seed 成功才计入，每任务 100 集；step_lim：battery_try 1000、blocks_ranking_try 3500、cover_blocks 1500、
  press_button 1500、put_back_block 500、rearrange_blocks 700、swap_T 600、swap_blocks 1000。ee 动作每步用 cuRobo 规划（约 0.11 s）。
- **瓶颈是 CPU 渲染：约 2 s/步**（默认 rt 8 spp + CPU 去噪，与官方帧 PSNR 36–39 dB）。原版客户端每步都渲染，8 任务 × 100 集是几百卡时。
  计划写 RMBench 专用 adapter：记忆模型只在每 4 步那一帧（和重规划时刻）用到图像，其余步复用上一帧、只取本体状态，渲染量降到约 1/4；再关掉不用的 front 相机（约 −20%）。

## 7. 进展

- 2026-09-26 上午：dataloader 本机冒烟通过（单卡、冻结 DiT、c≥40 的窗口，3 步，峰值 50.9 GB）；单测 `tests/test_rmbench_reader.py` 5 个全过。
- 2026-09-26 晚：数据 2,436 个文件 sha256 全部校验通过；8 任务统计与 400 条 latent 缓存完成；评测环境（Pro5000）验证完毕；
  19:50 UTC 提交 `rmbench8_gist8_20ep`（16 PPU × 20 epoch），20:09 开始正式训练，loss 正常下降。
- 省渲染 adapter 在 Pro5000 上用假服务端验证通过（`jobs/rmbench_adapter_smoke.sh`，job `dlcep4jyi7omspcr`）：put_back_block 跑满 500 步
  **360 s**（原版客户端 1002 s），去掉约 40 s 初始化后 **≈0.64 s/步，快约 3 倍**。
- 速度偏慢的原因：每个样本约 6k token（push_cube 约 2k），注意力随长度平方增长；每样本耗时约为 push_cube 的 7 倍。
  可选的提速：`max_latents` 64→32（记忆只保留约 500 步），或给历史 latent 做空间池化（设计改动）。先按用户指定的 20 epoch 跑。
- 评测：`jobs/eval_rmbench_5kpro.sh`（单 pod：server + client）、`jobs/submit_rmbench_eval.sh`（按任务 × seed 分片批量提交）。
  `jobs/wait_and_eval_rmbench.sh` 在后台等 step 1000 的 ckpt，写完后自动提交 2 任务 × 3 集的链路验证评测（`rmb8_s1000_pipe`）。
- 2026-09-27 01:00 step 1000 的 ckpt 自动触发链路验证 `rmb8_s1000_pipe`：put_back_block 3 集跑完，0/3（只训了约 1.9 epoch，不说明模型好坏；约 0.8 s/步）；
  swap_T 的仿真客户端在第 11/600 步段错误（rc=139，job `dlcerxp1m6clxtlb`），**由"总管"会话派的子代理在修**（改 `benchmarks_rmbench/`，修完 8 个任务各跑 1 集，结果写 §7 和 rmbench-eval-env §6）；本会话不重复排查。
- 2026-09-27 03:50–05:30 **swap_T 段错误查清并修复**（子代理）：不是模型 / adapter / cuRobo 的问题，是 SAPIEN rt 渲染器在 lavapipe 上的竞态——
  每个相机渲染都会重置、重录场景共用的一个 AS 更新命令缓冲且不等上一次执行完，RMBench 连着对 4 个相机 `take_picture()`，lavapipe 的提交线程读到被释放的命令链表就段错误（gdb 实测栈 + 反汇编，详见 [rmbench-eval-env.md](rmbench-eval-env.md) §6 第 17 条）。
  随机发生：修复前按评测条件跑了 8 次（含原始那次和 put_back_block 那次），崩 3 次（第 20、72、808 步），合计约 4,300 步；所有任务都有这个隐患。原始那次实际崩在第 20 步（不是 11）。
  修复后下表 7 个任务 + 回放 / put_back_block 调试共约 12,800 步 0 次崩溃（按修复前的频率应崩 8–9 次；前提是各任务崩溃频率相近，未验证）。
  修复：`benchmarks_rmbench/rmbench_render_patch.py` 让相机逐个渲染（`RMBENCH_SERIAL_RENDER=1`，`rmbench_env.sh` 默认开），get_obs 耗时不变；不改 RMBench 源码。
  评测入口顺带默认开 `PYTHONFAULTHANDLER=1`，`TRACE=1` 可开逐动作 trace。step 1000 ckpt 的链路验证（`RUN_TAG=rmb8_s1000_fix`，seed 0 起，输出 `outputs/eval_rmbench/rmb8_s1000_fix/<task>_s0/`）：

  | 任务 | job | 集数 | 结束状态 | 成功率 | 每步耗时 |
  | --- | --- | --- | --- | --- | --- |
  | swap_T | `dlc1jlztaies5htj` | 3 | 3 集各跑满 600 步，正常结束 | 0/3 | 0.89–0.93 s（get_obs 2.6–2.8 s / 4 步） |
  | battery_try | `dlc7m9amihmfx5cz` | 1（seed 100000） | 跑满 1000 步，正常结束 | 0/1 | 0.80 s（get_obs 2.0 s） |
  | blocks_ranking_try | `dlc1wdh4was2rsz5` | 1（seed 100000） | 跑满 3500 步，正常结束 | 0/1 | 1.03 s（get_obs 2.1 s） |
  | cover_blocks | `dlcrbc93er6n60yx` | 1（seed 100000） | 跑满 1500 步，正常结束 | 0/1 | 0.92 s（get_obs 2.2 s） |
  | press_button | `dlc11152buza5414` | 1（seed 100000） | 跑满 1500 步，正常结束 | 0/1 | 0.85 s（get_obs 2.0 s） |
  | rearrange_blocks | `dlc1b0nmyysi8pbj` | 1（seed 100000） | 跑满 700 步，正常结束 | 0/1 | 0.74 s（get_obs 2.0 s） |
  | swap_blocks | `dlcj9tn9mm4qtbir` | 1（seed 100001，100000 专家没过） | 跑满 1000 步，正常结束 | 0/1 | 0.95 s（get_obs 2.6 s） |

  7 个任务都没有段错误、都正常写出 `_result.txt`（成功率全 0：step 1000 只训了约 1.9 epoch，不说明模型好坏）。另有 put_back_block 1 集（调试 pod `dlc160xr7uvt5li7`，修复后）500 步正常结束 0/1。每步耗时 = 墙钟 / 步数（不含约 3 min 的 server 加载 + 专家过滤）。swap_T / swap_blocks 的 get_obs 比其他任务慢约 30%（2.6 vs 2.0 s），原因未查（同 pod 的 server 在 rollout 中 top 采样 ≈0% CPU，不是它抢的）。
  附带发现：server 日志里 `EpisodeMemoryBuffer: replan at control step 4 is not on a chunk boundary` 是误报——`WAMPolicy._build_conditions` 每步都调 `snapshot()`，第 4 步（非 replan）就触发；真正的 replan 在第 0/16/32… 步（swap_T 3×600 步 = 114 次去噪 = 3×38），是对齐的。没改。
- 存储规则（用户 2026-09-27）：这个 run 评测完以后，删中间 ckpt 和评测 rollout 数据，只留最终权重并移到 `/mnt/oss/PeterX/memory-openwam/outputs/rmbench/...`。
- **2026-09-27 05:05 UTC 用户指示：卡空出来后用 32 卡接着训**（总管会话执行）。原 run 没存优化器状态，做法 = 权重 warm-start（`finetune_ckpt_path` = step 2000）+ 学习率调度快进到原 run 的优化器步 1000（`training_utils.py::build_cosine_scheduler` 新增可选键 `lr_total_opt_steps=5320` / `lr_skip_opt_steps=1000`，默认关；小模型核对 LR 曲线逐点一致）。job `jobs/train-rmbench8-gist8-20ep-32ppu-resume.yaml`（2 pod × 16 PPU，入口 `jobs/train_rmbench_multipod.sh`，RUN_ID `rmbench8_gist8_20ep_r32`，每卡 2 × 累积 1 = 64/步，剩余 4320 步、每 500 步存 ckpt 和完整状态、keep 2）。触发条件：F-noise 训完腾出 8 卡 + step 2000 写出 + 本人占用（不含 RMBench）≤ 32 卡，届时停 `dlcu8getmqga34cr` 再提交。预计 32 卡后约 21 h 训完（原 16 卡还要 42 h）。 **06:39 UTC 已执行**：F-noise 06:35 训完、占用降到 44，停 `dlcu8getmqga34cr`（Stopped 06:39），06:41 提交 `dlc17zu13ezdlxd8`。丢掉的进度 = step 2000 之后约 180 micro-step（约 50 min 的 16 卡计算）。
- **07:00–07:25 UTC 跨机通信问题（实测）**：r32 只有 30 s/步（16 卡单机 17.4 s/micro-step；按优化器步算 30 s vs 34.7 s，仅快 13%）。所有 rank 报 `PCCL WARN ncclIbInitDevices res=0x3`；2 pod × 1 卡探针（`jobs/nccl_probe_2pod.sh`，`outputs/scratch/nccl_probe_20260927a/`）：pod 里 `ibv_devinfo` 无 IB 设备（`/dev/infiniband` 只有 uverbs0/rdma_cm/fic2_soe_ucmd0），平台预设 `NCCL_IB_DISABLE=1`、`NCCL_IB_HCA=` 空，PCCL 无网络插件 → `NET/Socket` over eth0，2 GB allreduce 约 1.6–3 GB/s（两次探针有波动）。**RDMA 在这类 pod 里不可用，是平台层面的，要找 ppu-infra。** 探针 B（`nccl_probe_2pod_sock.sh`，`nccl_probe_20260927b/`）：socket 线程 4×4 → **4.79 GB/s**（8×2 3.6、8×4 4.1）。→ 07:21 停 r32，07:23 提交 r32b（socket 4×4 + DeepSpeed overlap_comm + 1e9 bucket）。**实测（07:47 UTC，前 34 步）：27.5–28.7 s/步，只比 r32 的 30 s 快约 7%**——通信重叠和多 socket 在真实训练里几乎没兑现（探针里带宽 3 倍的收益没有转化，原因未查，`[推测]` 瓶颈不只是带宽）。结论：**32 卡 ≈ 28 s/步，剩余 4320 步 ≈ 33.6 h（预计 2026-09-28 ~17:00 UTC 训完）；16 卡单机是 34.7 s/优化器步 ≈ 41.6 h。32 卡只省约 8 h（20%），代价是占掉 64 卡上限里的 32 张。**是否保留 32 卡由用户定；未再重启。
- 2026-09-27 05:05 用户指示改用 32 卡接着训，**由"总管"会话执行**：step 2000 写出后停 16 卡 job，提交 2 pod × 16 PPU 的 `rmbench8_gist8_20ep_r32`（权重 warm-start + 学习率调度快进，剩余 4320 步约 21 h；`jobs/train_rmbench_multipod.sh`、`jobs/train-rmbench8-gist8-20ep-32ppu-resume.yaml`）。本会话不重复操作。
- 2026-09-27 swap_T 段错误由总管子代理修好（lavapipe 上 SAPIEN rt 渲染的竞态，`RMBENCH_SERIAL_RENDER=1` 逐相机串行渲染），8 任务链路全部通过，见 rmbench-eval-env §6 第 17 条。
- 2026-09-27 本会话修了部署侧的误报：`WAMPolicy` 以前每步都给记忆 buffer 拍快照，非重规划步也跑边界检查，日志里出现 "replan at control step 4 is not on a chunk boundary"（真正的重规划一直在 0/16/32 对齐）。现在只在同步执行器真要调用模型时才拍快照（`SyncInferenceExecutor.will_generate()`），行为不变、少了每步复制帧列表；新单测 `test_policy_snapshots_memory_only_at_replans`（worktree `tests/test_memory_buffer.py`，18 个相关测试全过）。
- 待查（不影响正确性）：swap_T / swap_blocks 的 get_obs 比其他任务慢约 30%。
- 2026-09-27 11:26 评 r32b 的 step 500（= 原 run 优化器步 1500，约 5.6 epoch）：8 任务各 5 集（shard 0，seed 从 100000 起），RUN_TAG `rmb8_r32b_s500`，job 列表 `jobs/evaljobs_rmbench_rmb8_r32b_s500.txt`。ckpt 硬链接到 `outputs/rmbench/eval_hold/r32b_step500/`（不额外占空间，防止 step 1500 轮转时被删），`jobs/collect_rmbench_eval.sh` 在后台等 8 个 job 结束、写 `outputs/eval_rmbench/rmb8_r32b_s500/SUMMARY.md`，然后删掉这个硬链接目录。
- 同时按存储规则删了旧 16 卡 run 已评测过的 step 1000（24.8 GB）；旧 run 的 step 2000（续训起点，没评过）留着，等用户定。
- **2026-09-27 18:40 UTC 用户决定：RMBench 保留 32 卡（2 pod × 16）跑完 r32b**，不切回 16 卡；后续 RMBench 续训 / 新 run 默认沿用 2 pod 配置（`train-rmbench8-gist8-20ep-32ppu-resume-b.yaml` 的通信设置）。
- **2026-09-28 17:45 UTC 总指挥会话：r32b（`dlc14edcsqumolvz`）训完**，Status Succeeded，4320/4320 步（从原 run step 2000 接着训，= 总优化器步 5320，20 epoch），34 h 14 min，平均 28.5 s/步；终点 `checkpoint_step_4320.safetensors`（= 最终权重）、`checkpoint_step_4000` 留在 CPFS（训练结束时两份 `accel_state` 已被脚本自动清掉，`outputs/rmbench` 从 275 GB 降到 70 GB），`TRAIN_DONE` 已写。终点评测由 rmbench 会话按其流水线提交；评完后按存储规则：删 step 4000、终点权重移 OSS；旧 16 卡 run 的 step 2000（续训起点，24 GB）是否删仍等用户定。
- 2026-09-27 step 500（约 5.6 epoch）8 任务 × 5 集：**1/40**（battery_try 1/5，其余 7 个任务 0/5），`outputs/eval_rmbench/rmb8_r32b_s500/SUMMARY.md`。
- 2026-09-28 17:42 r32b 训完（20 epoch，终点 `checkpoint_step_4320`）。17:49 开始评终点：**每任务 100 集**（与 MemoryWAM 同口径的集数），RUN_TAG `rmb8_r32b_final4320`，`jobs/run_rmbench_eval_campaign.sh` 限流提交（Pro5000 同时最多 16 个 job；blocks_ranking_try 切 20 片 × 5 集，其余 10 片 × 10 集，共 90 个 job；分片 k 从 seed 100000·(k+1) 起，分片 0 = 官方最前面的 seed）。全部结束后自动写 `outputs/eval_rmbench/rmb8_r32b_final4320/SUMMARY.md`；若全部 Succeeded，按存储规则删 step 4000、把 4320 移到 OSS（清单 `jobs/cleanup_rmb8_r32b_final.txt`）。最坏情况（全失败、跑满 step_lim）约 260 卡时，16 卡约 16 h。
- 2026-09-28 19:45 UTC 查终点评测进度 `[实测]`：已提交 16 个（blocks_ranking_try s0–s15），**只有 s14 在跑**（19:27 起），其余 15 个 Queuing。原因是 Pro5000 **账号级并发上限约 5 个 pod**（配额显示 24 卡空 16，但本账号 Used 5 / Submitted 25），另外 4 个位置被 Zeva 自进化复核（`RSS/zeva-selfevo`）的 B 条件 pod 占着，它的 C 条件 4 个 pod + 诊断 D 也在排队。s14 第 1 集（seed 1500000）**成功**（仅 1 集，不说明问题）。上文"16 卡约 16 h"的估算不成立：最坏约 260 卡时，5 并发全给 RMBench 也要约 2 天，和 Zeva 分着用会更久。两条线的优先级等用户定。
- 2026-09-28 20:10 UTC：终点评测 blocks_ranking_try s14（seed 1500000 起）前 2 集**都成功**（约 600、510 步），第 3 集进行到 1648/3500 步；约 0.9 s/步 `[实测]`。只有 2 集，不下结论。Pro5000 父子配额互相阻塞的情况（父级有排队就不放行子配额）已查清，见 memory `pro5000-entry-missing`；是否把排队中的 job 撤掉、改提到 302297 子配额，等用户定。
- **2026-09-28 20:14–20:17 UTC（用户在另一会话 a4431334 指示）：终点 4320 的评测从 Pro5000 共享配额（293248）挪到 main_5kpro 子配额（workspace 302297、quota `quotau0c7pmspzrt`），我们最多占 6 卡**（`jobs/pool_active.py` 限流）；原 campaign 被手动停，16 个 blocks_ranking_try 分片停了 15 个（s14 继续跑），由该会话用 `jobs/eval-rmbench-5kpro-main.yaml` 重跑，分片种子号与 PLAN（20×5 + 7×10×10）不变。rmbench 会话待命，SUMMARY.md 出来后负责清理（删 step 4000、4320 移 OSS）与写台账。总指挥会话 20:25 UTC 记录。
- **2026-09-28 20:12–20:31 UTC（用户指示）：终点评测改提到 main_5kpro 子配额** `[实测]`：293248 / `quotam3rsay5sm3t` 是父配额，24 卡全部分给了两个子配额（main_5kpro 16 卡 / workspace 302297 / `quotau0c7pmspzrt`；beijing_5kpro 8 卡），父级只能借空卡；父级只要有排队，子配额就一律不放行。撤掉父级排队的 15 个分片（s0–s13、s15；s14 `dlcayihai7cwqm0n` 在跑，不动、结果保留），提交脚本 `run_rmbench_eval_campaign.sh` 改成：`CONFIG=eval-rmbench-5kpro-main.yaml`（302297）、`RESUME=1` 接着台账跑（每个分片以台账最后一行为准，Succeeded 跳过、在跑的跟踪、Stopped/Failed 重提）、`POOL_CAP=6`（`jobs/pool_active.py` 统计我们在子配额的全部 DLC 占用，含 Zeva，用户定上限 6 卡）。PLAN、种子、RUN_TAG、台账不变；**不带 CLEANUP_LIST**（收尾由 rmbench 主会话在 SUMMARY 出来后做）。20:31 重启，pid 见 `jobs/campaign_rmb8_r32b_final4320.pid`。另：撤完后所有排队 job（包括别人的）仍报 CheckSelfQuotaFailed，整棵配额树已用量一直停在 8 卡，原因未明。
- 2026-09-28 22:16 UTC：**blocks_ranking_try s14（seed 1500000–1500004）跑完：3/5**（`outputs/eval_rmbench/rmb8_r32b_final4320/blocks_ranking_try_s14/success_rate.txt`）`[实测]`。提交脚本随即往子配额提了 s0（`dlc1ft9vre5xtf9k`，排队）。子配额现状 `[实测]`：约 21:45 UTC 起开始放行，但 job 刚调度上去几秒到两分钟就被驱逐（JobEvicted，"pod is being preempted/evicted"）：冒烟 job、Zeva C-kettle、C-toaster205 都是这样；整棵配额树已用量始终停在 8 卡。**跨工作空间挂载没问题**：C-toaster205 在 302297 的 pod 里读写了 `/mnt/cpfs/workspace`。提交脚本对被驱逐的分片不会自动重提（台账最后一行会是 Failed，`RESUME=1` 重启时补提）。
- **2026-09-29 04:05 UTC**：运维要求（用户转述、总管执行）**不再往父配额 293248 / `quotam3rsay5sm3t` 提交任何 DLC**，要跑先找运维协调；Zeva 在父级的最后两个 B pod 已被总管停掉。核对 `[实测，API]`：20:30 之后提交的 9 个分片（s0–s8）全部在 302297 / `quotau0c7pmspzrt`，提交脚本只用 `eval-rmbench-5kpro-main.yaml`；`eval-rmbench-5kpro.yaml`（父级）顶部已加禁用说明。子配额驱逐原因运维未答复，**并发不扩大**（仍 6）。blocks_ranking_try 已出结果：s14 3/5、s1 2/5、s3 3/5（合计 8/15）；s0 被驱逐（Failed，未重提）；s2/s4/s6 在跑，s5/s7/s8 排队。

## 8. 与 MemoryWAM 的差距排查与迭代（2026-09-29 起，用户授权自主迭代）

用户给的参照：MemoryWAM 论文 RMBench（每任务 100 集）observe_and_pickup 27% / rearrange 100 / put_back 100 / swap_blocks 100 / swap_T 94 / battery 41 / blocks_ranking 100 / cover 98 / press 87，平均 83.0%。目标是接近，不要求一模一样。

- 04:18 UTC 评测改成按分片轮流（`INTERLEAVE=1`，先给 8 个任务各跑第 1 片），先拿全貌；把排队中的 blocks_ranking_try s5/s7/s8 撤回，按新顺序重排。s2/s4/s6 在跑。
- 派两个只读子代理：(1) 逐项对比 MemoryWAM（`coco_pretrain_memory/memory_causal_wan`）和我们的训练、推理、评测配置；(2) 看 blocks_ranking_try 失败集的录像和日志，给失败原因分类。结果写在本节。

### 8.1 排查结论（两个只读子代理，报告在会话 scratchpad：rmbench_diff_report.md / rmbench_fail_report.md）

**配置对比** `[实测]`：
- MemoryWAM 和 Mem-0、π0.5 在 RMBench 上都用 14 维关节 qpos，走 TOPP。我们用 eef，每步做 cuRobo `plan_single`。规划失败时这只手臂当步不动，只有夹爪走 50 个子步，而且不报错（`RMBench/envs/_base_task.py:1626-1645`）。step 1000 的 trace：blocks_ranking_try 右臂 26% 的步没动，最长连续 255 步。
- 部署默认开 DiT velocity cache，每次 replan 实际只有 4 次前向（MemoryWAM 动作分支 50 步）。
- MemoryWAM 论文保留最近 4 个完整 latent 作短期记忆；我们的动作只看当前 latent 和历史 gist。
- 学习率：论文 2e-4，大概率每任务单独训 `[推测]`；我们是 5e-5、8 任务混训。
- MemoryWAM 的权重和代码都没公开；CoCo 的 `memory_causal_wan` 和论文有好几处不同，不能当真值。

**blocks_ranking_try 终点 15 集的失败分类** `[实测：从 seed 复现初始排列 + 录像追踪]`：
- 7 集失败都跑满 3500 步。其中 6 集是记忆 / 决策错误：交换顺序错、重复同一次交换、到了目标排列不按按钮；1 集顺序对，但被循环拖到超时。
- 抓取失败不是任何一集的主因。
- 成功率按需要的交换次数分层：1 次 4/4、2 次 3/4、3 次 1/3、4–5 次 0/4；第 1 次交换 15/15 都对。
- 两种循环病态：
  - 按钮连按：81% 的按压起点在"步号 mod 16 = 4"，即每个 chunk 开头重按。
  - 悬停 / 抓了又放：一次持续 300–700 步。
  → 模型记不住"刚按过""这次交换做到哪一步"。
- 两次 "LR→LR" 重复出现在记忆截断（64 latent，约 1000 步）之后，上一次交换已经滑出窗口 `[推测]`。

### 8.2 这一轮的决定（2026-09-29 05:00–06:00 UTC）

1. **改用关节 qpos 重训**。数据配置 `configs/dataloader/rmbench_joint.yaml`：14 维，臂关节放灵巧手槽 10–15 / 44–49，夹爪放 9 / 43；本体状态同一映射；归一化统计文件里本来就有 `joint` 一项。本机取样本检查过，槽位和 [-1, 1] 范围都对。
   - qpos 执行不需要 cuRobo，RMBench 可以在没有 CUDA 的机器上跑。**本机（PPU 机器）实测**：建环境 14 s，put_back_block 示教 qpos 回放 338 步成功。CPU 渲染：8 核时每次 get_obs 约 4 s，首次约 50 s。
   - 所以 qpos 模型能在 main_ppu 上评测，不再受 Pro5000（6 并发、10-02 到期）限制。
2. **两个 16 卡 run 同时训**，把"执行链路"和"短期记忆"两个因素分开。都从 r32b 4320 热启动，10 epoch，每卡 2 × 累积 2 = 64/步，每 250 步存一次，keep 3：
   - **A** `rmbench8_joint_ws4320_p16`（`dlc15ihoqdm5uttr`）：只改成 qpos。
   - **B** `rmbench8_joint_rkv_ws4320_p16`（`dlc1fi32iz63l7f8`）：qpos + `memory.recent_kv=true`，动作和未来帧额外看最近一个历史 latent 的完整 token。不加参数。
   - 先提交的 2 pod × 32 卡版 `dlc1ruqarumq3qeb` 跑了几分钟就停了，它的空目录 `outputs/rmbench/rmbench8_joint_ws4320/` 只有元数据。改用两个 16 卡 run 是因为：没有 RDMA 时 32 卡只比 16 卡快约 20%，两个变量同时测更值；64 卡上限里其他线占着 12 张，还要留约 20 张给 PPU 评测。
3. **Pro5000 上的诊断**（最终评测最多占 4 个名额，诊断占 2 个）：
   - `ceiling1`（`dlc9qt9fu4zsoiwb`）：8 任务各 2 条示教，分别按 qpos、ee、ee + 兜底开环回放，看执行链路的上限（`benchmarks_rmbench/rmbench_exec_ceiling.py`）。
   - `diag_fb1`（`dlca0sutmentam7a`）：终点 4320 + `EE_FALLBACK=screw,ik`，重跑 blocks_ranking_try s1（seed 200000 起 5 集，基线 2/5）。兜底逻辑：cuRobo 失败后先试 mplib 直线插值，再试 IK + TOPP（`benchmarks_rmbench/rmbench_ee_fallback_patch.py`）。
   - 诊断评测入口 `jobs/eval_rmbench_diag.sh`，支持 `SERVER_EXTRA` 和 `EE_FALLBACK`。另外写了关 DiT cache 的部署配置 `OpenWAM-rmbench/configs/deploy_nocache.yaml`，还没跑。
4. **PPU 评测管线**（在做）：
   - `rmbench_nocuda_patch.py`（`RMBENCH_NO_CUDA=1`）：cuRobo 换成桩。
   - `rmbench_expert_cache_patch.py`：专家检查结果缓存。CUDA 机器上用 write 记录 `plan_success`、`check_success` 和 `episode_info`；PPU 上用 read 回放。缓存里缺种子就报错，不会静默跳过。
   - `rmbench_expert_cache_build.py`：在 Pro5000 上预先填缓存。
   - 官方 `eval_policy()` 循环不改。
- 06:30 UTC A、B 正常训练 `[实测]`：17.3 s / micro-step，5320 micro-step（= 2660 优化器步，10 epoch），约 25 h，预计 09-30 07:00 UTC 训完。step ~100 时 loss 0.091 / 0.093（action 0.032），A 和 B 几乎相同。**`save_steps=250` 按 micro-step 计**，也就是每 0.47 epoch（约 72 min）存一次，keep 3 意味着约 3.6 h 后就被轮转删掉——要评的 ckpt 先硬链接到 `outputs/rmbench/eval_hold/`。
- PPU 评测管线本机联调 `[实测]`：OpenWAM `deploy.py` 在本机 PPU 上 2.5 min 加载完、开始监听；客户端设 `RMBENCH_NO_CUDA=1` 加专家缓存 read（手写一条 put_back_block seed 100000）连上服务端，put_back_block 正常逐步执行。用的是 eef 的 r32b 加 mplib 兜底，只测链路。在本机用 mplib 代替 cuRobo 跑专家不行：`play_once` 报 IndexError，种子全部失败。所以专家缓存只能在 Pro5000 上填：`expertcache1`（`dlc1u2vh8qi3w6am`），8 任务 × shard 0–1，06:20 开始跑。为此把 ceiling1、diag_fb1 从队列里撤了（还没开始），缓存填完再说。
- 07:10–07:25 UTC `[实测]`：
  - 本地联调跑完。eef r32b 在无 CUDA 下靠 mplib 直线插值兜底，1000 次 cuRobo 桩失败里 screw 接住 997 次，这一集 0/1，只是测链路。
  - A 的第一份权重（step 250 = 0.47 epoch）硬链接到 `outputs/rmbench/eval_hold/jointA_step250/`，在本机 PPU 上做 qpos 联调：服务端返回 14 维物理单位关节角，客户端按 14 维 qpos 发本体状态，专家检查从正式缓存读，take_action(qpos) 约 0.075 s/步。**qpos 链路全通。**
  - 专家缓存 `expertcache1`：每个 seed 约 20 s，8 任务 shard 0–1 基本填完，163 条。swap_blocks 的专家约一半 seed 解不了，其余任务几乎都能解。`expertcache2`（`dlc1sfolqisblmxh`）排队填剩下的分片：blocks 2–19、其余 2–9，够做 100 集。
  - 第一个 main_ppu 评测 pod：`dlcqfb1fu0khjqtt`，`submit_pai_8ppu.sh` 钉到部分占用的节点，RUN_TAG `jointA_s250`，8 任务 × shard 0（blocks 5 集、其余 10 集），8 个 worker。目的主要是在集群上验证管线；step 250 只训了半个 epoch，分数参考价值不大。
- 07:50–08:10 UTC：
  - main_ppu 上我们账号已经用满 64 卡：A、B 共 32，其余 32 是别的会话的 LIBERO Recovery / xep 训练。step 250 的评测 pod `dlcqfb1fu0khjqtt` 一直在排队（`roleMaximumResource`），已撤掉。
  - 新增 `jobs/submit_pai_nppu.sh`：`NPPU` 张卡，每卡 10 核 / 93 GiB，钉到部分占用的节点，4 卡 pod 更容易塞进空位。
  - 新增 `jobs/ppu_eval_when_ready.sh`：等某个 step 的 ckpt 出现，硬链接到 `eval_hold/`，再提交 pod，或者 `LOCAL=1` 在本机跑。已挂上：A、B 各在 step 1000 提一个 4 卡 pod，评 8 任务 × shard 0；本机 PPU 评 A step 500 的 put_back_block、swap_T、rearrange_blocks（shard 0，各 10 集）。
  - 本地 qpos 联调那一集（A step 250，put_back_block 0/1）看了录像：右臂先去按按钮，左臂去够红块、在蓝格附近操作，动作有目的性，qpos 输出和还原都对。
  - Pro5000 重新提交执行上限实验 `ceiling2`（8 任务 × 2 条示教 × qpos / ee / ee + 兜底）。
- **10:55 UTC Pro5000 被运维清理** `[实测，DLC ReasonMessage]`：
  - linhaifeng（用户 ID 208438780973836834）停了 3 个在跑的 job：blocks_ranking_try s6（06:14）、s0 重提（07:28）、`expertcache2`（07:30）。
  - s2、s4 在跑了几小时后被驱逐（06:06 / 06:38），结果都没了。
  - 于是暂停 r32b 终点评测的提交脚本，撤回排队中的 battery_try s0、press_button s0 和 `ceiling2`。Pro5000 上不再自动提交，等用户和运维协调。
  - r32b 终点到目前的结果：blocks_ranking_try 8/15（s1 2/5、s3 3/5、s14 3/5），**cover_blocks s0 5/10**。
  - 专家缓存 274 条，覆盖 8 任务 shard 0–1，外加 cache2 被停前多填的一点。PPU 上的迭代评测够用；100 集要的 shard 2–9 还缺。
- 10:50 UTC A、B 的 step 1000（1.9 epoch）已硬链接到 `eval_hold/jointA_s1000`、`jointB_s1000`，两个 4 卡评测 pod `dlc11krmkq70ao8h`、`dlc11krmkqhpmxk9` 提交到 main_ppu，8 任务 × shard 0。
- 本机 PPU 评 A step 500（0.94 epoch）：put_back_block 前 8 集全部失败，每集跑满 500 步。
- 11:00 UTC **A、B step 1000 的 PPU 评测没跑成** `[实测]`：两个 4 卡 pod 里 4 个服务端都在 2.5 min 内起来了，但所有客户端一启动就退出（rc=1）。原因是 PPU 训练镜像里没有 `libGL.so.1`，RMBench 导入 open3d 时要用它；本机 DSW 有这个库，所以联调没暴露。
  - 修复：把 open3d 依赖、conda 环境又没有的系统库（libGL、libGLX、libGLdispatch、libudev、libcap、libbsd、libmd）从 DSW 拷到 `/mnt/cpfs/workspace/tools/rmbench_sysdeps/`，`rmbench_env.sh` 把它追加到 `LD_LIBRARY_PATH` 末尾。
  - 验证：CPU-only 探针 pod `dlc1uzosuim3mb05`（0 卡 8 核，同一镜像，跑 `benchmarks_rmbench/rmbench_nocuda_selftest.py`）。结果出来后重提 A、B step 1000。
- 09-29 11:49 UTC A、B step 1000 的 PPU pod 重提后还是失败 `[实测]`：客户端 rc=139，崩在 `open3d/__init__.py:72`（`open3d_core_cuda_device_count()`，也就是 CUDA 探测）。在 PPU 训练镜像里，探测会加载 PPU SDK 的 `libcuda`，然后段错误；有卡的 pod 和 0 卡探针都一样，只有本机 DSW 不崩。我的后台等待条件写错了，到 09-30 01:05 UTC 才发现，**集群评测空转了约 13 h**。
- 本机评 A step 500（0.94 epoch）跑完：put_back_block 0/10、swap_T 0/10、rearrange_blocks 0/10。
- 09-30 01:05 UTC A、B 训练到 step 3750 / 5320（约 7 epoch），预计 07:30 UTC 训完。step 3750 已硬链接到 `eval_hold/jointA_s3750`、`jointB_s3750`，本机开始评 A（put_back_block、swap_T，各 10 集）。
- 用户转来团队群聊 `[他人实测]`：Pro5000 容器没有图形通道，SAPIEN 只能走 lavapipe；团队的做法是"PPU 训、Pro5000 测"，server 和 client 都放 Pro5000，和我们 r32b 的做法一样。张宸语说全量 96 个 episode 只要 25 min，比我们快很多，配置待问。
- **09-30 03:22–03:28 UTC Pro5000 一卡测试（用户要求"推一个看会不会排队"）** `[实测]`：子配额 302297 提交后**秒级调度、不排队**（当时 main_5kpro 6/16、一整台空闲）。
  - 前两次失败是我们自己的问题：09-29 为 PPU 镜像加的 `tools/rmbench_sysdeps`（从 DSW 拷的 libGL/libudev 等，需 glibc ≥ 2.38）被追加到 `LD_LIBRARY_PATH`——追加也优先于系统库目录——在 Pro5000 镜像（Ubuntu 22.04，glibc 2.35）上 `import open3d` 报 `GLIBC_2.38 not found`。也就是说 **09-29 11:00 之后任何 Pro5000 上的 RMBench 客户端都会起不来**。第二次是我修的时候写了 `ldd | head -1`，在 pipefail 下 SIGPIPE 退出 141。
  - 修法（`benchmarks_rmbench/rmbench_env.sh`）：只在"系统没有 libGL.so.1 且 glibc ≥ 2.38"时追加 sysdeps；不用会提前退出的管道读取。本机 `set -euo pipefail` 下三种情况（本机、假 2.35、假 2.39 无 libGL）都验证过。
  - 第三次 `dlccuwv7u0k5aku4`：jointA step 3750（qpos），put_back_block shard 0 × 10 集，与本机同一权重同一分片对照；服务端 2 min 起来，客户端约 0.6 s/步（本机 8 核约 4 s/次 get_obs）。输出 `outputs/eval_rmbench/jointA_s3750_5kpro/`。
  - **结果（04:26 UTC）**：Pro5000 **0/10**，本机同权重同种子（100000–100009）也是 **0/10**，20 集 max reward 全是 0、全部跑满 500 步 → 低分不是机器/渲染的问题。put_back_block 在我们所有评测里从没成功过（eef s500 0/5、s1000 0/3，joint s500/s3750 0/10），MemoryWAM 是 100%。待查：qpos 链路开环回放（训练示教经 server 反归一化 → 客户端执行，看能否复现示教）+ 看录像。
- **09-30 05:35 UTC 起 Pro5000 "填空卡"评测（用户："有空余的卡你就去评，不要排队，不跟别人抢"）**：`jobs/pro5000_fill.py`（nohup，日志 `jobs/pro5000_fill.log`，台账 `jobs/pro5000_fill_ledger.jsonl`，队列 `jobs/pro5000_fill_queue.txt` 每轮重读、可随时改）。
  - 只在 main_5kpro 子配额空 ≥ 1 卡、**任何人都没在排队**、我们占用 < 6 卡、且上一个提交已经 Running 时才提一个；我们的作业排队超过 10 min 就撤回并退避；被别人停掉（ReasonMessage "stopped by" 非我们 UID）→ 写 `jobs/pro5000_fill.PAUSE` 停止提交；非驱逐失败连续 2 次也 PAUSE。首次用某个权重时硬链接到 `eval_hold/<run_tag>/`。
  - 队列顺序：① A/B 最终权重（checkpoint_step_5320，等 run 根目录 `TRAIN_DONE`）8 任务 shard 0；② A/B step 4750（8.9 epoch）8 任务 shard 0（最终权重出来前先占空卡）；③ A/B 最终权重其余分片（每任务凑 100 集）。qpos 用 `policy_config_rmbench_qpos.yml`。
  - 05:45 UTC 补丁 `[实测]`：配额显示空 8 卡，但第 3 个作业一直排队（"resource limit or resource fragment"）。原因：有空卡的那台机器被别人一个 200 核、0 卡的 DSW 占着，只剩 23 核，放不下 16 核的 pod；另一台只剩 3 核。现在调度器还要求配额剩余 CPU / 内存够，并且至少有一台机器同时空出 1 卡、16+8 核、128 GiB 才提交。按这个条件，**目前只能同时跑我们 2 个**（A、B 的 blocks_ranking_try s0）。撤回过 2 次（dlc1e2j6yytszhap、dlcp3ny8aewvxvw1，都没被调度上）。
  - 06:25 UTC `[实测]`：A/B s4750 的 blocks_ranking_try s0 跑了 50 min 一集都没开始——客户端一直在做专家检查，种子扫到 100221（228 个全部"专家能解"）。原因是 `rmbench_expert_cache_patch.py` 的 **write 模式**：在 `play_once` 里先调一次真 `check_success()` 记缓存，`eval_policy()` 随后又调一次；blocks_ranking_try 的 `check_success()` 有副作用（`check_press_success` / `set_button_unpressed` 重置按钮和 `press_flag`），第二次恒为 False → 每个种子都被跳过、死循环。含 press_flag 的还有 rearrange_blocks、put_back_block、press_button、swap_blocks（put_back_block 那次能跑，说明不是每个都中招，但同一风险）。修法：write 模式也把第一次结果存进 `_cached_check`，与 read 模式一致（备份 `/tmp/claude-0/rmbench_expert_cache_patch.py.bak_20260930`）。两个空转作业已停（dlce9zklm1pkbis2、dlcw19l3ervzr2wu），日志挪到 `outputs/eval_rmbench/_spun_20260930/`，调度器会重提。**09-29 起 Pro5000 上带 write 模式的 blocks_ranking 等评测都可能受影响**；r32b 的 blocks_ranking 8/15 如果是 09-29 06:00 之前跑的则不受影响。
- **09-30 07:40 UTC A、B 训完** `[实测]`：两个 run 都写了 `TRAIN_DONE`，最终权重 `checkpoint_step_5320.safetensors`（10 epoch），与队列文件里写的一致 → 调度器下一个空位起优先评最终权重（8 任务 shard 0，A/B 交替）。step 4750 的 blocks_ranking s0 两个作业继续跑完。
- 09:31 UTC 第一批结果 `[实测，Pro5000，shard 0 = 种子 100000–100004]`：**B（qpos + 最近完整 latent）step 4750 blocks_ranking_try 3/5**；A step 4750 同分片跑到 1/4。→ qpos 链路能成功完成任务（put_back_block 0/10 不是链路整体坏了，待单独查）。参照：r32b（eef）终点 blocks_ranking 8/15（s1/s3/s14，不同种子），MemoryWAM 100%。随后调度器开始提最终权重（jointA_final blocks_ranking s0 → `dlcylclcavmeisub`）。
- 10:26 UTC `[实测]`：A step 4750 blocks_ranking_try s0 **1/5**（B 同分片 3/5）。空位接着给了 jointB_final blocks_ranking s0（`dlcnsaosqccu39ri`）。
- 13:28 UTC `[实测]`：**B 最终权重（5320）blocks_ranking_try s0 3/5**（B s4750 3/5、A s4750 1/5）；A 最终权重同分片在跑。空位给了 jointA_final cover_blocks s0（`dlc1wi4b9m106vu9`）。
- 13:35 UTC `[实测]`：A 最终权重 blocks_ranking_try s0 **1/5**。同 5 个种子汇总：A s4750 1/5、A final 1/5；B s4750 3/5、B final 3/5。
- 16:24 UTC `[实测]`：B 最终权重 cover_blocks s0 **4/10**（r32b eef 终点 cover s0 5/10）。
- 17:01 UTC `[实测]`：A 最终权重 cover_blocks s0 **0/10**（B final 4/10，r32b eef 5/10）。
- 17:07 UTC `[实测]`：A 最终权重 press_button s0 **0/10**（MemoryWAM 87%）。
- 18:49 UTC `[实测]`：B 最终权重 battery_try s0 **5/10**（MemoryWAM 41%）。
- 18:55 UTC `[实测]`：A 最终权重 battery_try s0 **6/10**（B final 5/10）。
- 19:43 UTC `[实测]`：B 最终权重 press_button s0 **0/10**（A 0/10，MemoryWAM 87%）。
  - press_button 两个模型都是 0/10（20 集 max reward 全 0）。任务：卡片写着次数（本集左 3、中 1），左按钮按 card_id_1 次、中按钮按 card_id_2 次，最后按右边的确认钮；成功 = 两个计数都对且确认钮被按。B 第 0 集录像抽帧（每 8 s 一帧，`/tmp/claude-0/pb/ep0_tile.png`）：右臂开局先去右边（确认钮）附近，之后到中间，左臂再去左按钮——动作有目的，`[推测]` 失败在顺序/计数（先按了确认钮或次数不对），要逐步 trace 按钮计数才能确认。这是纯计数记忆任务，MemoryWAM 87%。
- 20:40 UTC `[实测]`：A 最终权重 swap_blocks s0 **4/10**（MemoryWAM 100%）。
- 20:54 UTC `[实测]`：A 最终权重 rearrange_blocks s0 **3/10**（MemoryWAM 100%）。
- 21:36 UTC `[实测]`：A 最终权重 swap_T s0 **10/10**（MemoryWAM 94%）。
- 21:41 UTC `[实测]`：B 最终权重 rearrange_blocks s0 **6/10**（A 3/10，MemoryWAM 100%）。
- 22:07 UTC `[实测]`：B 最终权重 swap_blocks s0 **3/10**（A 4/10，MemoryWAM 100%）。
- 22:17 UTC `[实测]`：B 最终权重 swap_T s0 **10/10**（A 10/10，MemoryWAM 94%）。

### 8.3 A / B 最终权重（5320）Pro5000 汇总（2026-10-01 19:30 UTC，实测；A/B 同分片 = 同种子）

| 任务 | A（qpos） | B（qpos + 最近完整 latent） | MemoryWAM |
| --- | --- | --- | --- |
| blocks_ranking_try | 4/15（27%） | **10/15（67%）** | 100 |
| cover_blocks | 0/30（0%） | **18/30（60%）** | 98 |
| press_button | 0/20 | 0/20 | 87 |
| battery_try | 12/20（60%） | 13/20（65%） | 41 |
| swap_blocks | 6/20（30%） | 5/20（25%） | 100 |
| rearrange_blocks | 3/20（15%） | **11/20（55%）** | 100 |
| swap_T | 20/20 | 20/20 | 94 |
| put_back_block | 10/20（50%） | **20/20（100%）** | 100 |
| **8 任务平均** | **35%** | **59%** | 90（这 8 个；论文 9 任务平均 83） |

- B 明显好于 A：blocks / cover / rearrange / put_back 都高 30–60 点，其余持平 → "动作看最近一个完整 latent"是有效改动；只换 qpos（A）不够。put_back 早先的 0/10 是 A 配方的问题，不是 qpos 链路。
- 差距最大：press_button（两边 0/50 含在跑的）、swap_blocks（25–30%）、cover / rearrange / blocks_ranking（55–67%）。
- 队列 10-01 19:30 改为 B 的全部分片优先、A 其后（备份 `/tmp/claude-0/pro5000_fill_queue.bak_20261001`）；step 4750 那批因训练结束后被轮转删除从未合格，已从队列去掉（只有 blocks_ranking s0 做过：A 1/5、B 3/5）。
- 产能：Pro5000 子配额 CPU 受限，我们通常同时 2–3 个；约 24 h 完成 37 个分片。
- **10-01 19:40 UTC（用户："继续往下推进"）**：A 的剩余分片移到 `jobs/pro5000_fill_queue_A_deferred.txt`（90 行，想恢复就拼回队列文件），Pro5000 只评 B。
- press_button 诊断（本机 DSW PPU，读缓存，不占 Pro5000）：新增 `benchmarks_rmbench/rmbench_press_trace_patch.py`（`RMBENCH_PRESS_TRACE=<jsonl>` 时由 sitecustomize 安装，只读）：每次按钮下沉再弹起记一行（哪个钮、最深多少、是否计数 < −0.005、动作步、三个计数器）。跑 B final press_button s0 前 3 集，输出 `outputs/eval_rmbench/jointB_final_presstrace_local/press_trace.jsonl`。
  - 19:41–19:55 UTC：首跑撞上两个导入钩子互相递归（trace 与 expert-cache 补丁的 MetaPathFinder 互相调用）→ 加重入保护；第二跑发现 trace 在原 `check_success()` 之后读按钮会偏浅 0.002（原函数末尾把每个按钮抬高 0.002）→ 改成之前读，重跑（旧记录留作 `press_trace_v1_postread.jsonl`）。
  - **RMBench 自身的 bug `[读代码]`**：`press_button.check_success()` 复位确认钮用的是左按钮的值：`set_button_unpressed(self.check_button, target=min(0.0, self.get_current_button_value("button", self.button1)+0.002))` → 每个物理步确认钮被强制设到"左钮位置 + 0.002"。专家在同一 bug 下 check 全部通过，所以它未必是 0 分原因，但确认钮只能在单个物理步内被压过 −0.005 才计数。
  - 首跑片段（偏浅 0.002 的版本）：seed 100000 卡片 左 1 / 中 3；第 70 步时左钮已计 1 次（正确），确认钮有一次浅按。
- **press_button 诊断结果（10-01 22:21 UTC，B final，s0 前 3 集，按压逐步记录，实测）**：

  | 种子 | 卡片要求（左 / 中） | 模型实际按（左 / 中） | 之后 |
  | --- | --- | --- | --- |
  | 100000 | 1 / 3 | 3 / 0 | 连按确认钮 13 次直到 1500 步超时 |
  | 100001 | 2 / 5 | 1 / 1 | 连按确认钮 13 次 |
  | 100002 | 3 / 4 | 4 / 1 | 连按确认钮 14 次 |

  - 按压本身没问题：计数的按压都压到 −0.006（阈值 −0.005），执行链路和按钮判定正常。
  - **次数和卡片数字不对应**：左钮 3/1/4 次对要求 1/2/3，中钮只按 0–1 次（要求 3–5），然后转去反复按确认钮、停不下来。左钮按压间隔固定 48 步（= 3 个 chunk），像固定节奏而不是计数。
  - 数字在 head 相机里清楚可读（demo 首帧 320×240，卡片数字很大）→ `[推测]` 问题在"读数 → 计数"的记忆，不在看不清；训练数据每任务只有 50 条示教，数字组合覆盖很稀。
  - 确认钮按完后示教就结束了，模型没见过"按过确认钮之后"的状态 → 一直重复按 `[推测]`。
  - 候选下一步：① 从 B final 单任务微调 press_button（50 条，1 节点几小时）看能否学会计数——分辨"多任务容量/训练量不够"和"架构数不了"；② 像 MemoryWAM 一样保留最近 4 个完整 latent（现在 recent_kv 只有 1 个，要改代码）。
- **10-02 03:10 UTC B 最终权重 Pro5000 累计（实测，已完成分片；调度器仍只评 B，正常无 PAUSE）**：

  | 任务 | B 累计 | 分片 | MemoryWAM |
  | --- | --- | --- | --- |
  | blocks_ranking_try | 15/20（75%） | s0–s3 = 3、3、4、5 /5 | 100 |
  | cover_blocks | 28/40（70%） | 4、6、8、10 /10 | 98 |
  | press_button | 0/30（s3 在跑 0/7） | 0、0、0 | 87 |
  | battery_try | 27/40（68%） | 5、8、6、8 | 41 |
  | swap_blocks | 6/30（20%）（s3 在跑 2/9） | 3、2、1 | 100 |
  | rearrange_blocks | 16/30（53%）（s3 在跑 5/7） | 6、5、5 | 100 |
  | swap_T | 30/30 | 10、10、10 | 94 |
  | put_back_block | 30/30 | 10、10、10 | 100 |
  | **8 任务平均** | **61%**（250 集） | | 90 |

  - 和 19:30 的 59% 基本一致；差距仍集中在 press_button（0）和 swap_blocks（20%）。离每任务 100 集还差约 60 个分片，按目前 2–3 个并发约需 1.5–2 天。
- 10-02 03:16 UTC `[实测]`：B final swap_blocks s3 **2/10**、rearrange_blocks s3 **8/10** → 累计 swap_blocks 8/40（20%）、rearrange 24/40（60%）。
- **10-02 03:10 UTC Pro5000 并发上不去的原因（用户问"能否把并发拉上去"）** `[实测，ListNodes / GetQuota]`：子配额 main_5kpro 16 卡、**510 核**，已用 9 卡但 CPU 用了 484 核。cailvpan 的 0 卡 200 核 DSW + 1 卡 50 核 DSW、linhaifeng 4 卡 170 核 job 合计约 436 核；两台机器空闲 CPU 分别 3 核、23 核。我们每个 pod 16 核（lavapipe 渲染吃 CPU，16 核时 get_obs ≈ 1.9 s），所以 Pro5000 上最多同时 3–4 个。卡不是瓶颈，CPU 是。
  - 同时 main_ppu 几乎全空（216/256 卡、约 2560 核空闲，13 台整机空）→ 想把 qpos 评测搬到 PPU 集群（每台 16 PPU × ~11 核，一个 pod 16 个 worker；`jobs/eval_rmbench_ppu.sh` 本机已通）。阻塞：PPU 训练镜像里 RMBench 客户端段错误。
  - 0 卡探针（main_ppu，8 核）：`simprobe3` `dlca99oneg9ntqli` → open3d 的 CUDA 探测已绕过（`rmbench_nocuda_patch.py` 新增 `_block_open3d_cuda`：拒绝加载 open3d CUDA pybind，open3d 退回 CPU 版，本机验证 `__DEVICE_API__=cpu`；备份 `/tmp/claude-0/rmbench_nocuda_patch.py.bak_20261002`），但 **`sapien.render.RenderSystem()` 段错误**（09-29 的 simprobe2 也一样，只是当时先崩在 open3d）。`simprobe4` `dlc165yznuskmbur`：`rmbench_env.sh` 从 `LD_LIBRARY_PATH` 去掉 PPU_SDK 和镜像 torch/lib（备份 `/tmp/claude-0/rmbench_env.sh.bak_20261002`，pipefail 下空结果也安全）→ 仍崩；镜像 ldconfig 里有 PPU 的 `libcuda.so.1`，但 pysapien 本体不引用 libcuda（只有 OIDN 的 CUDA device 库引用）。镜像没有系统 libvulkan，SAPIEN 退回自带 libvulkan 1.3.224；本机 DSW 用系统 libvulkan 所以不崩 `[推测]`。`simprobe5` `dlc9fcb2i8lq7j4v`（`jobs/rmbench_ppu_vkprobe.sh`）：试 conda 的 libvulkan 1.4.357（`tools/rmbench_vk/` 软链放进 LD_LIBRARY_PATH）+ LD_DEBUG + gdb。
  - 另一前提：PPU 上跑不了 cuRobo，专家检查要读 Pro5000 填的缓存；现在缓存覆盖 shard 0–3（put_back、swap_T 0–2，s3 在跑会写入）。剩余分片要先在 Pro5000 填缓存：09-29 实测每分片 2.5–9 min（无策略、无渲染），全部剩余约 4 h 单 pod。
- **10-02 03:30 UTC PPU 镜像里 RMBench 客户端打通** `[实测]`：`simprobe5`（LD_DEBUG + gdb）显示 lavapipe 初始化之后有人去找 `libcuda.so.1`，命中镜像 ld.so 缓存里的 PPU SDK libcuda（连带 libhggc / libalippu）后段错误；换 conda 的 libvulkan 1.4.357 也一样崩。修法：`tools/rmbench_nocuda_lib/libcuda.so.1` = 一个不导出任何 CUDA 符号的空库（源码同目录 `libcuda_stub.c`），`rmbench_env.sh` 在 `RMBENCH_NO_CUDA=1` 时把它放到 `LD_LIBRARY_PATH` 最前 → CUDA runtime 找不到入口、按"没有驱动"处理，和 DSW 上一样。本机：`RenderSystem()` 正常。`simprobe6` `dlcjtiiyfb4cmfok`：**RENDER_OK、put_back_block 自检 rc=0**（setup 16.9 s，8 核首个 get_obs 22.3 s）。
  - `eval_rmbench_ppu.sh` 新增 `THR` 覆盖（nproc 可能报宿主机核数而不是 pod 上限；备份 `/tmp/claude-0/eval_rmbench_ppu.sh.bak_20261002`）。
  - **一致性对照** `dlcusmnt64dzq96n`（`mo-rmb-ppueval-jointB-final-consist`，16 PPU / 160 核整机，`NWORK=16 THR=10`）：B final 在 PPU 上重跑 Pro5000 已评的 8 任务 × shard 0–1（150 集，同种子），RUN_TAG `jointB_final_ppu`，日志 `outputs/eval_rmbench/jointB_final_ppu.pod.log`。对照 Pro5000 同分片：blocks 6/10、cover 10/20、press 0/20、battery 13/20、swap_blocks 5/20、rearrange 11/20、swap_T 20/20、put_back 20/20。一致才把剩余分片挪到 PPU。
  - **Pro5000 改填专家缓存**：`pro5000_fill.py` 新增 `cache` 类条目（`<tag> - - cache <task> <k0-k1> <eps>` → `rmbench_expert_cache.sh`，8 核 / 64 GiB 小 pod，按 pod 大小分别判断有没有空间；备份 `/tmp/claude-0/pro5000_fill.py.bak_20261002`，队列备份 `/tmp/claude-0/pro5000_fill_queue.bak_20261002`）。队首 8 条：swap_blocks 4–9、blocks_ranking 4–19（5 集/片）、press 4–9、cover 4–9、rearrange 4–9、battery 4–9、swap_T 3–9、put_back 3–9；B 的评测条目排在后面照常。03:35 重启后第一个 `dlc1vp3956aj07lx`（swap_blocks 4–9）。
- **10-02 03:45 UTC gist 数对照 run C** `rmbench8_joint_rkv_g16_ws4320_p16`（`dlc1z0zsay55w550`，16 PPU）：**B 的配方原样，只把 `memory.gist_tokens` 8 → 16**（同一热启动 r32b 4320、10 epoch、每卡 2 × 累积 2）。之前 179 个 run 全是 8 gist，DESIGN.md 消融 #8（2/4/8/16）从没做过。热启动：`base.load_checkpoint` 新增 `_widen_gist_tokens`——检查点的 8 个 gist 放进前 8 槽，后 8 槽保留新初始化（randn/√dim，与新模型一致，避免和已训练的 8 个对称）；gist 变少或别的形状变化仍报错。小模块单测通过（前 8 = 检查点、后 8 = 新初始化、其余参数一致、缩小报错）。代价：记忆行 64 × 8 → 64 × 16 个 gist token，相对每个 latent 的完整 token 只多一点。
- 10-02 03:46 UTC `[实测]`：第一个缓存 pod（8 核）排队 10 min 被调度器撤回。当时 qa64k 显示空 23 核 / 6 卡 / 514 GiB、配额空 26 核、父配额无排队，仍调度不上 → 09-30 16 核 pod 也是在"空 23 核"时排不上。真实可用比 API 显示少至少 15 核，原因未明 `[推测：节点有未计入的预留]`。`CPU_MARGIN` 8 → 16（默认值改在代码里）：评测 pod 要节点空 32 核、缓存 pod 要 24 核才提交。缓存条目在队首，我们任何一个评测 pod 结束释放 16 核后，空位优先给缓存。
- 10-02 03:55 UTC run C 已在训 `[实测]`：日志 `override model.architecture.memory.gist_tokens: 8 (ckpt) -> 16 (live)`，加载 r32b 4320 没有 size mismatch（扩宽生效；logger.info 那行没打印出来）。第 1 步 loss 0.618（video 0.101 / action 0.517；action 高是因为热启动点是 eef 模型、换成关节动作，A/B 起步同理）。B 训练末段约 17.4 s/步，C 预计相近（约 26 h）。
- 10-02 03:59 UTC run C step 34 `[实测]`：18.9 s/步（B 17.4 s/步，记忆行多 512 个 gist token），预计约 28 h 训完；loss 0.618 → 0.475（action 0.517 → 0.399，LR 还在 warmup），无报错。
- 10-02 04:02 UTC `[实测]`：B final swap_T s3 **10/10**、press_button s3 **0/10** → 累计 swap_T 40/40、press_button 0/40。空出来的位置给了缓存：`dlc045xm1hcx6ab8`（swap_blocks 4–9）、`dlchhel1mubswmcn`（blocks_ranking 4–19）、`dlcyyp05mxgyvmbq`（press_button 4–9）在跑；第 4 个（cover 4–9）排队 10 min 被撤回——加大 margin 后仍会偶尔排队，调度器撤回 + 退避 10 min，按设计处理。
- 04:15 UTC PPU 一致性对照进行中（启动约 30 min，16 个 worker 每个 10 线程）：put_back s0/s1、swap_T s0/s1、rearrange s0 各 2/2，battery s1 1/1，其余还在第一集。
- **10-02 04:30 UTC 录像为什么糊（用户问）** `[实测：代码 + 同一种子抽帧对比 scratchpad/rmbench_views_put_back_block_seed100000.png]`：RMBench 的 `episode<N>.mp4` 录的是 `third_view`——一台远处正对机器人的相机，只用于录像；我们 CPU 渲染 rt 8 spp，CPU OIDN 只对模型用的 head / 左右腕相机做（`RMBENCH_CPU_DENOISE_THIRD_VIEW` 默认 0），所以录像满屏椒盐噪点；再加上 320×240（RMBench LargeView）、libx264 crf 23 @10 fps、画面每 4 步才刷新。**模型看到的 head 相机是去噪过的，和数据集示教帧（GPU 32 spp + OIDN）几乎一样**，所以录像糊不影响评测。
  - 指令：8 个任务各只有 1 条 instruction（`description/task_instruction/<task>.json` seen = unseen，无占位符），评测用 unseen = 训练用的 seen，同一句；客户端再包成 "A video recorded from a robot's point of view executing the following instruction: <instruction>"（与训练 `format_prompt_for_inference` 一致）。RMBench 选指令用的 Python `random` 没设种子，但只有一条候选，所以每集的 prompt 是确定的。
  - 改动：`openwam2rmbench_interface.py`（备份 `/tmp/claude-0/openwam2rmbench_interface.py.bak_20261002`）每集额外写 `episode<N>_model_view.mp4`（head | 左腕 | 右腕，送给服务端的原图，2.5 fps 与 RMBench 视频同速，crf 18；出错只关视频不影响评测，`RMBENCH_MODEL_VIEW_VIDEO=0` 可关），并在 client.log 打印每集 instruction。假 env 单测通过（帧数、帧率、拼图尺寸）；本机端到端（B final swap_T s0 × 1 集，RUN_TAG `jointB_final_mvtest_local`）在跑。PPU 一致性 pod 与 put_back s3 在改动前已启动，不受影响。
- 10-02 04:42 UTC 本机端到端 `[实测]`：B final swap_T s0 第 1 集成功（1/1），client.log 打出 instruction，`episode0_model_view.mp4` 960×240、76 帧、2.5 fps（30.4 s，与 RMBench 原录像同长），随结果目录一起被复制。之后所有新起的评测客户端都会带模型视角视频。
- **10-02 13:00 UTC 进展汇总** `[实测]`：
  - **PPU 一致性对照**（`dlcusmnt64dzq96n`，B final，s0+s1 同种子，13/16 项完成）：blocks 6/10 vs Pro5000 6/10；cover 12/20 vs 10/20；rearrange 11/20 vs 11/20；swap_blocks 4/20 vs 5/20；swap_T 20/20 vs 20/20；put_back 20/20 vs 20/20；battery 15/19（在跑）vs 13/20；press 0/18（在跑）vs 0/20 → **一致**（差异都在几集以内）。cover s0 PPU 用到种子 100010、Pro5000 到 100009：有 1 个种子专家结果不同（缓存里最后一条为准），影响 1 集。**PPU 慢**：16 个 worker × 10 线程，一个 10 集分片约 8–9 h（Pro5000 16 核 pod 1–2.5 h）；单节点吞吐约 1.8 分片/h，Pro5000 我们约 1.1 分片/h。慢的原因未查（同节点 16 个服务端 + 渲染抢 CPU？`[推测]`）。
  - **专家缓存撕裂**：05:04 多个 pod 同时往共享 `cache/rmbench_expert_cache.jsonl` 追加（CPFS 上跨主机 O_APPEND 不原子），出现残行 ` {}}`；之后所有严格加载都抛 JSONDecodeError → battery（停在 shard 5）、rearrange（6）、swap_T（5）、put_back（未开始）4 个补缓存任务 rc=1（脚本最后 echo 成功，调度器记为 Succeeded，没自动重试）。修：`rmbench_expert_cache_patch.py` 加载跳过坏行并告警、读主文件 + `<cache>.d/*.jsonl`，写入改为每进程 `<cache>.d/<host>_<pid>.jsonl`；build 脚本同改（备份 `/tmp/claude-0/rmbench_expert_cache_{patch,build}.py.bak_20261002`）。主文件删掉那一行（备份 `/tmp/claude-0/rmbench_expert_cache.jsonl.bak_20261002`，1831 → 1830 行，1014 个 (task, seed)）。
  - **Pro5000 反复排队**：battery s5 从 10:59 到 12:46 每 20 min 排队 10 min 再撤回，共 6 次。调度器改为：撤回一次后，**直到我们自己有作业结束才再提交**（最多等 2 h，`HOLD_MAX_S`；备份 `/tmp/claude-0/pro5000_fill.py.bak2_20261002`）。队列：队首 `cachefill2`（battery 7–9、rearrange 8–9、swap_T 7–9、put_back 5–9），然后是这 13 个分片和在飞的 4 个（blocks s5、press s5、battery s5、swap_blocks s5）。
  - **已有缓存的 32 个 B 分片挪到 PPU**（从 Pro5000 队列删掉，列表 `jobs/ppu_B_rest_items.txt`，队列备份 `/tmp/claude-0/pro5000_fill_queue.bak2_20261002`）：两台 16 卡整机 `dlco028eilw0jzyi`（rest-a）、`dlcp40lxmllgo9hj`（rest-b），RUN_TAG 直接写 `jointB_final`，日志 `outputs/eval_rmbench/jointB_final_ppu_rest_{a,b}.pod.log`。我们 PPU 占用：C 训练 16 + 一致性 16（快结束）+ 32 = 64（上限）。
  - **B final 累计（Pro5000，385 集）**：blocks 18/25（72%）、cover 43/60（72%）、press 0/50、battery 35/50（70%）、swap_blocks 9/50（18%）、rearrange 32/50（64%）、swap_T 50/50、put_back 50/50 → **平均 62.0%**（MemoryWAM 这 8 个 90）。
  - **run C（gist 16）**：step 1749/5320（epoch 3），18.9 s/步，loss 0.066（video 0.064 / action 0.0027），预计 10-03 约 07:45 UTC 训完；已存 checkpoint_step_1750。
- **10-04 02:40 UTC 复查（距上次 37 h）** `[实测]`：
  - **两个事故，37 h 没被发现**（我没给 PPU pod 挂监视）：① rest-b `dlcp40lxmllgo9hj` 固定在节点 alkinjn 上，那台 0 卡被别人的 0-GPU pod 占着 CPU，排队 37 h 一直没起来；② rest-a 的 swap_T s6：缓存在 700003 起有缺口（05:04 撕裂那次丢的），读模式 `KeyError` 被 `eval_policy()` 当成"专家失败"接住、换下一个种子 → 一直扫到 1238699，client.log 317 MB（已移到 `_spun_20261004/` 并 gzip）。另：PPU 一致性的 battery s1 也撞到缺口（200012 起），扫到 300000 才凑满第 10 集 → 那一集种子和 Pro5000 不同；cover s0 差 1 个种子则是缓存里同一种子的专家结果和 Pro5000 那次不一致（最后一条为准）。两个 pod 已停。
  - 修：读模式缺条目改为打印 FATAL 后 `os._exit(3)`（异常会被 RMBench 吞掉），本机用 swap_T 700003 验证 rc=3（备份 `/tmp/claude-0/rmbench_expert_cache_patch.py.bak2_20261004`）；分片"有缓存"改为严格判断（从起始种子逐个连续有条目，直到第 eps 个可解种子）——之前只看分片里有没有条目，把半截的 swap_T s6 当成了完整。新增 `jobs/ppu_eval_watch.sh`（排队 > 15 min、任一作业结束、client.log > 50 MB 即报警），提交时不再用 `list_quota_nodes --pick`（它不看 CPU），手动挑 GPU 16 空、CPU 184 空、无其他 pod 的节点。
  - **B final 累计 660 集**（Pro5000 + PPU）：blocks 51/70（73%）、cover 52/70（74%）、press 0/90、battery 68/90（76%）、swap_blocks 14/80（18%）、rearrange 55/80（69%）、swap_T 80/80、put_back 100/100 → **平均 63.6%**。Pro5000 已按队列评完它那部分（10-02 20:16 最后一个）。
  - **剩余 B**：严格有缓存的 14 个分片 → PPU `dlc1y2w4ju4a2sfi`（rest2，节点 olq0rc0，NWORK 14 × THR 11）；缓存有缺口的 battery 6、rearrange 7、swap_T 6 → Pro5000 队首（写模式，顺便补缓存），另加 `cachefill3` battery s1。
  - **run C（gist 16）训完**：10-03 07:47 UTC，5320 步，28 h，末步 loss 0.055（video 0.053 / action 0.0016）。权重硬链接到 `eval_hold/jointC_g16_final`。评测与 B 同种子：blocks s0–7（5 集/片）、其余 7 任务 4 个分片（battery 用 s0/2/3/4，s1 缓存有缺口），共 36 项 / 320 集，3 个 PPU 整机 `dlc1ymvbbemj74x0`、`dlc1ywuwp6nwktyc`、`dlcfrg22a2vgp5pd`（节点 mvoi2t8 / m18au9k / jyqa9l9，NWORK 12 × THR 13），RUN_TAG `jointC_g16_final`。我们 PPU 占用 64 卡（上限）。预计 9–10 h。
- **10-04 03:20 UTC 新事故：Mesa 临时目录竞争** `[实测]`：4 个新 PPU pod 里 7 个客户端在 02:49 同时启动时段错误（rc 139）：`MESA: error: get_or_create_user_temp_dir: mkdir /tmp/xdg-runtime-mesa-0 failed: File exists` → `Failed to create anonymous file for memory allocations` → SAPIEN `RenderSystem` 段错误。10-02 的一致性 pod 各 worker 启动时间错开，没撞上。修：`eval_rmbench_ppu.sh` 每个 worker 先建自己的 `XDG_RUNTIME_DIR=/tmp/xdg-rt-w<i>`（备份 `/tmp/claude-0/eval_rmbench_ppu.sh.bak2_20261004`），本机 6 个渲染进程并发验证通过。只对之后的新 pod 生效。
  - 7 个失败项（C：cover 1/2/3、battery 0；B：blocks 11/13/15）的目录移到 `_spun_20261004/`，改到 Pro5000 队列（在 3 个 B 缺口分片之后）。其余 C 32 项、B 11 项在 PPU 上正常跑。
- **10-04 11:00 UTC run C（gist 16）结果（36 项里 34 项完成，blocks s0/s7 还在跑）** `[实测，按种子配对，B 与 C 同种子；C 多数在 PPU、B 多数在 Pro5000，一致性对照差 0–2 集/任务]`：

  | 任务 | 配对集数 | B（8 gist） | C（16 gist） | 只有 B 成功 / 只有 C 成功 | 符号检验 p |
  | --- | --- | --- | --- | --- | --- |
  | blocks_ranking_try | 26 | 20 | 20 | 2 / 2 | 1.00 |
  | cover_blocks | 39 | 28 | 20 | 8 / 0 | **0.008** |
  | press_button | 40 | 0 | 0 | 0 / 0 | — |
  | battery_try | 38 | 27 | 28 | 6 / 7 | 1.00 |
  | swap_blocks | 40 | 8 | 12 | 2 / 6 | 0.29 |
  | rearrange_blocks | 40 | 24 | 22 | 4 / 2 | 0.69 |
  | swap_T | 40 | 40 | 39 | 1 / 0 | 1.00 |
  | put_back_block | 40 | 40 | 30 | 10 / 0 | **0.002** |
  | 合计 | 303 | 187 | 171 | 33 / 17 | **0.033** |

  - **结论：gist 8 → 16 没有帮助，整体略差**（put_back、cover 显著变差；press_button 仍 0）。`[推测]` 新增的 8 个 gist 从随机初始化开始、和 B 同样只训 10 epoch，可能没训到位；也可能 gist 容量本来就不是瓶颈。用户 10-04 已表示 RMBench 不再追分，此线不再深挖，B 作为最终配置。
  - **事故：在脚本运行中原地改了 `eval_rmbench_ppu.sh`**（03:20 加 XDG，Python `open(p,'w')` 原地重写同一 inode）→ 正在跑的 bash 从新内容的偏移继续读，结尾报语法错误（第 68 行），p0 作业状态 Failed；结果文件不受影响（worker 函数早已解析进内存），p1 / p2 / rest2 结束时也会同样报 Failed。以后改正在被执行的脚本一律写临时文件再 `mv` 替换（换 inode）。
- **10-04 12:00 UTC run C 评完（36/36 项，320 集）** `[实测，按种子配对]`：加上 blocks s0（C 2/5）、s7（C 2/5）后，blocks 配对 31 集 B 23 / C 22；合计配对 308 集 **B 190 / C 173，只有 B 成功 34、只有 C 成功 17，p = 0.024**。其余各任务同上表。结论不变：16 gist 不如 8 gist，最终用 B。
- **B final 每任务 100 集基本完成（785 集）**：blocks 64/85（75%，还差 s7 在 PPU、s13/s15 在 Pro5000）、cover 68/100、press 0/100、battery 74/100、swap_blocks 20/100、rearrange 66/100、swap_T 100/100、put_back 100/100 → **平均 62.9%**（MemoryWAM 这 8 个任务 90）。
- 10-04 12:04 UTC `[实测]`：B blocks s7（PPU）3/5 → blocks 67/90；PPU 上我们的作业全部结束（rest2 也是脚本被改导致的 Failed 状态，结果正常），现在占 0 卡。只剩 Pro5000 上 blocks s13、s15。
