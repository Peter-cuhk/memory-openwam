# 06 · RMBench 支线

用户 2026-09-26：把 RMBench 下载到 shared data，**另拨 16 卡训一版 Memory-OpenWAM、20 epoch**，看效果。
这条支线和 push_cube 主线（01–05，另一个会话在推进）分开：**代码在独立 worktree、输出在独立目录**，互不影响。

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
| 2026-09-26 | `rmbench8_gist8_20ep` | `dlcu8getmqga34cr`（19:50 UTC 提交，当即调度） | 16 PPU × 20 epoch（从 foundation） | 8 任务、eef 20 维、记忆 64 槽、门 0；`BATCH_CANDIDATES="4 2 1"`；每 1000 步存、保留 4 个（workspace 配额紧张） |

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
  19:50 UTC 提交 `rmbench8_gist8_20ep`（16 PPU × 20 epoch）。省渲染 adapter `benchmarks_rmbench/openwam2rmbench_interface.py` 已写，等 ckpt 再实测。
