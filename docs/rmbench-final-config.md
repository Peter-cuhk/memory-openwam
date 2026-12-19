# RMBench 最终配置（B）

RMBench 支线的最终版本 B 的完整配置：训练分两段、评测怎么跑、权重在哪。
数值都取自 run 目录里存下来的 `training/config.yaml`、`.hydra/overrides.yaml` 和 job 文件（2026-10-21 整理），不是凭记忆写的。
来龙去脉和对照实验见 [06-rmbench.md](06-rmbench.md) §0。

## 1. 一句话

OpenWAM-α foundation → **第 1 段**：末端位姿动作（eef 20 维）训 20 epoch（r32b）→ **第 2 段**：动作换成关节角（qpos 14 维）、打开 `memory.recent_kv`，再训 10 epoch（B）。
在 RMBench 上一共训了 30 epoch；8 任务 × 100 集，平均 **62.9%**。
**只训、只评了 8 个任务**：RMBench 官方 12 个任务里，observe_and_pickup、place_block_mat、classify_blocks、storage_blocks 的数据下好了，但没进训练集，也没评测。

## 2. 实验配置速览

| 项 | 值 |
| --- | --- |
| global batch size | **64**（第 1 段：16 卡 × 2 × 累积 2，后换 32 卡 × 2 × 累积 1；第 2 段：16 卡 × 2 × 累积 2） |
| 学习率 | 基础 **5e-5**，视频主干 2.5e-5，动作主干 5e-5，记忆参数（gist + 门）1e-3；余弦，warmup 5%，最低到 1% |
| 训练步数（优化器步） | 第 1 段 **5320**（20 epoch）+ 第 2 段 **2660**（10 epoch）= 7980 步，约 51 万样本 |
| 时间基准 | 数据 1 步 = 15 个物理步 × 1/250 s = **0.06 s**（约 16.7 Hz；RMBench `demo_clean.yml` 的 `save_freq: 15`，仿真步长 1/250 s） |
| 1 个 latent | 4 帧（每 4 步取 1 帧）= 16 步 = **0.96 s** |
| history 长度 | `max_latents=64` = 首帧 + 最近 **63 个 latent = 1008 步 ≈ 60 s** |
| 当前窗口 | 1 帧干净观测 + 预测未来 8 帧（33 步，约 2 s）+ 32 步动作；每次执行 16 步再重规划 |

各任务示教长度（latent 数 × 0.96 s）：battery_try ≤ 56 个（约 54 s），cover_blocks ≤ 66 个（约 63 s），都基本在 60 s 记忆范围内；
blocks_ranking_try 中位 94 个（约 90 s）、最长 153 个（约 147 s），超出部分只剩首帧和最近 60 s。

### 压缩方式和输入 token 数

画面是 384×320 的三相机拼图。经过 Wan2.2 VAE（空间 16 倍、时间 4 倍压缩）和 DiT patch（1×2×2），**每个 latent = 12×10 = 120 个 token**。

压缩方式：每个历史 latent 后面跟 **8 个可学习的 gist token**（所有槽共用同一组 embedding，靠时间 RoPE 区分）。
gist 和历史 latent 在同一个 DiT 里做 self-attention，gist 只能看 anchor、本段 F_k、上一段 F_(k-1) 和之前的 gist，于是把这 1 s 的 120 个 token 压成 8 个（15 倍）。
预测未来帧和动作的 token（reader）**只能看到压缩后的 gist，看不到历史的完整 token**。例外是 anchor（首帧）和 B 新加的最近一段 F_c。
读 gist 的 attention logit 上每层加一个标量门（初值 0）。没有新增的压缩网络，新参数只有 gist embedding（8 × 3072）和每层的门。

| 部分 | 帧数 | DiT 要算的 token | reader（未来帧、动作）能看到的 |
| --- | --- | --- | --- |
| anchor（episode 首帧） | 1 | 120 | 120（完整） |
| 历史 F_1..F_63 | 63 × 4 = 252 帧（每 0.24 s 一帧） | 63 × 120 = 7,560 | 只看 gist |
| gist G_0..G_63 | — | 64 × 8 = 512 | 512 |
| 最近一段 F_c（`recent_kv`，只有 B 有） | 4 | 已含在上面的 7,560 里 | 120（完整） |
| **记忆合计** | 253 帧 ≈ 60 s | **8,192** | **752**（不压缩是 64 × 120 = 7,680） |
| 当前干净帧 F_cur | 1 | 120 | 120 |
| 未来帧 N_1、N_2（要去噪的） | 8 | 240 | 240 |
| 动作 | 32 步 | 32（每步 1 个，在动作 DiT 里） | — |
| 本体状态 | — | 1 个，拼在文本 context 里（cross-attn；记忆行看不到） | — |

记忆只在填满时达到上表的数（episode 前 60 s 里历史段数 c 少于 63，按实际段数算）。
训练时整个记忆前缀（最多 8,192 个 token）和当前窗口一起前向，显存峰值约 75 GB/卡，这是记忆长度停在 64 的原因。
部署（`scripts/deploy.py` + `openwam/deploy/memory_buffer.py`）每 16 步重规划一次，每次都用 episode 里存下的真实观测重建整段记忆前缀，和训练是同一个布局；跨重规划不缓存 KV（push_cube 服务端的 streaming / KV 模式没接到 RMBench）。

## 3. 两段训练

| | 第 1 段 r32b | 第 2 段 B（最终） |
| --- | --- | --- |
| 起点 | foundation `OpenWAM-Alpha-Pretrain-Foundation-Model/checkpoint_step_154000` | r32b `checkpoint_step_4320` |
| 动作空间（`dataloader.action_mode`） | `eef`：每臂 xyz + rot6d + 夹爪 = 20 维 | `joint`：每臂 6 关节 + 夹爪 = 14 维 |
| 放进 80 维统一向量（`unify_action_map`） | `0-9`、`34-43` | `10-15, 9, 44-49, 43`（关节放在本机器人用不到的灵巧手槽位，夹爪放夹爪槽位） |
| `memory.recent_kv` | false | **true**（再读最近一段历史的完整 token；不加参数，所以热启动是精确的） |
| 训练量 | 20 epoch = 5320 个优化器步 | 10 epoch = 2660 个优化器步 |
| 每步样本 | 64 | 64（16 卡 × 每卡 2 × 累积 2） |
| 学习率调度 | 余弦，按 5320 步 | 余弦，按 2660 步，warmup 133 步 |
| 存 ckpt | 每 500 步，保留 2 个，存完整状态 | 每 250 个 micro-step，保留 3 个，只存权重 |
| 硬件 / 用时 | 见下 | 16 PPU（main_ppu），17.3 s / micro-step，约 25 h |
| run 目录 | `outputs/rmbench/rmbench8_gist8_20ep_r32b/2026-09-27_15-23-45/` | `outputs/rmbench/rmbench8_joint_rkv_ws4320_p16/2026-09-29_13-51-31/` |
| job 文件 | `jobs/train-rmbench8-gist8-20ep-32ppu-resume-b.yaml` | `jobs/train-rmbench8-joint-rkv-ws4320-16ppu.yaml` |

第 1 段中途换过一次机器，所以分两截：
1. `rmbench8_gist8_20ep`：16 PPU，每卡 2 × 累积 2，训到 micro-step 2000（= 优化器步 1000）后停掉。
2. `rmbench8_gist8_20ep_r32b`：32 PPU，每卡 2 × 累积 1，从上一截 step 2000 的权重接着训剩下的 4320 步。学习率调度用 `+training.lr_total_opt_steps=5320 +training.lr_skip_opt_steps=1000` 快进，接上原来的曲线。用时 34 h 14 min，平均 28.5 s/步。

epoch 怎么算：8 个任务共 17,022 个训练窗口（窗口起点每 16 步一个）。5320 × 64 / 17,022 = 20.0；2660 × 64 / 17,022 = 10.0。

## 4. 两段相同的配置

### 模型

| 项 | 值 |
| --- | --- |
| 视频主干 | Wan2.2-TI2V-5B（DiT 30 层，dim 3072，24 头），`shift_video=5.0` |
| 动作主干 | dim 1024，ffn 4096，`shift_action=5.0` |
| 架构 | `dual_system` / `joint_self_attn`，`attention_mask_mode=mutual`，`video_attention_mask_mode=first_frame_causal`，`idm_video_cond_noise_prob=0.5` |
| 本体状态 | 用（`use_proprioception=true`，`state_dim=80`，和动作同一套映射） |
| 冻结 | text_encoder、VAE（以及 reason1 / image_encoder / video_encoder） |

### 记忆

| 项 | 值 | 说明 |
| --- | --- | --- |
| `gist_tokens` | 8 | 每段历史压成 8 个摘要 token；加到 16 反而更差（C） |
| `max_latents` | 64 | 首帧 + 最近 63 个 latent，约 1000 步；只有 blocks_ranking_try 的长 episode 盖不全 |
| `use_gist_gate` / `gate_init` | true / 0.0 | push_cube 上门初值 −4 一直没打开 |
| `memory_dropout` | 0.1 | |
| `clean_noise_prob` / `clean_noise_scale` | 0.5 / 0.3 | 与 CoCo MemoryWAM 的 RMBench 配置一致 |
| `f_cur_reads_memory` | false | |
| `action_history` | false | push_cube 上有害 |

### 数据

| 项 | 值 |
| --- | --- |
| 任务 | battery_try、blocks_ranking_try、cover_blocks、press_button、put_back_block、rearrange_blocks、swap_T、swap_blocks，每个 50 条 `demo_clean` 示教 |
| 数据目录 | `cache/rmbench_view`（软链到 `/mnt/cpfs/shared/datasets/rmbench/v1/`） |
| 时间对齐 | 33 步窗口 → 9 帧 + 32 动作（`num_frames=33`，`video_stride=4`），1 个 latent = 16 步，窗口只从 latent 边界起（`window_stride=16`） |
| 画面 | 384×320，三相机 L 形拼图（头部在上，左右腕在下），不做颜色抖动 |
| 归一化 | min-max，8 个任务共用一份统计 `cache/rmbench_view/meta/robotwin_clean_50_normalization_stats.npy` |
| 记忆 latent 缓存 | `cache/rmbench_latents/<task>/episode<N>.pt` |

### 优化

| 项 | 值 |
| --- | --- |
| 学习率 | 基础 5e-5，视频 2.5e-5，动作 5e-5，记忆 1e-3 |
| 调度 | 余弦，`warmup_ratio=0.05`，`lr_min_ratio=0.01` |
| AdamW | betas (0.9, 0.95)，weight_decay 0.01，梯度裁剪 1.0 |
| 损失 | `lambda_video=1.0`，`lambda_action=1.0` |
| 精度 / 并行 | bf16，ZeRO-2，gradient checkpointing 开 |
| 种子 | 42 |

## 5. 评测配置

| 项 | 值 |
| --- | --- |
| 服务端 | `scripts/deploy.py --inference-horizon 16 --compile-enabled false`，`configs/deploy.yaml` 默认值：去噪 10 步、sync，DiT velocity cache 开（阈值 0.99，最多连跳 3 次） |
| 客户端 | `--policy_name openwam2rmbench_interface`（每 4 个动作渲染一次，和 `video_stride` 一致）；`benchmarks_rmbench/policy_config_rmbench_qpos.yml`：`action_type: qpos`，`state_dim: 14` |
| 执行 | `take_action(qpos)` → mplib TOPP，不走 cuRobo，所以 PPU 机器上也能跑 |
| 集数 / 种子 | 每任务 100 集。blocks_ranking_try 切 20 片 × 5 集，其余任务 10 片 × 10 集；分片 k 从 seed 100000·(k+1) 起 |
| 结果 | `outputs/eval_rmbench/jointB_final/<task>_s<k>/success_rate.txt` |

两处都能评，同种子结果一致：Pro5000（`jobs/eval_rmbench_5kpro.sh`）和 PPU（`jobs/eval_rmbench_ppu.sh`）。环境细节见 [rmbench-eval-env.md](rmbench-eval-env.md)。

## 6. 结果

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
| **8 任务平均** | **62.9%** | 90 |

## 7. 权重和复现

- **权重**（2026-10-04 起只在 OSS 上，CPFS 上已删）：`oss://ali-pai-oss-ppu/PeterX/memory-openwam/outputs/rmbench/rmbench8_joint_rkv_ws4320_p16/2026-09-29_13-51-31/training/`，内含 `checkpoint_step_5320.safetensors`、`config.yaml`、`normalization_stats.npy` 和 tokenizer。要评测先用 ossutil 拉回本地或 pod 本地盘（`/mnt/oss` 挂载断过）。第 1 段的 r32b 权重在同一个前缀下的 `rmbench8_gist8_20ep_r32b/2026-09-27_15-23-45/training/`。
- **代码**：worktree `/mnt/cpfs/workspace/OpenWAM-rmbench`，基于 commit `35060c0`，RMBench 相关改动**都还没提交**。训练时的 diff 存在 run 目录的 `openwam_dirty.diff` 里。
- **第 2 段复现命令**（就是 job 文件里的 `user_command`；需要先把 r32b 权重放回 `finetune_ckpt_path` 指向的位置）：

```bash
RUN_ID=<新的 run 名> bash /mnt/cpfs/workspace/memory-openwam/jobs/train_rmbench.sh \
  dataloader=rmbench_joint model.architecture.memory.recent_kv=true \
  training.finetune_ckpt_path=/mnt/cpfs/workspace/memory-openwam/outputs/rmbench/rmbench8_gist8_20ep_r32b/2026-09-27_15-23-45/training/checkpoint_step_4320.safetensors \
  training.batch_size=2 training.gradient_accumulation_steps=2 \
  training.num_epochs=10 \
  training.save_steps=250 training.keep_last_k_ckpts=3 training.save_full_states_for_resume=false
```

基础配置是 `configs/train_rmbench.yaml` + `configs/dataloader/rmbench_joint.yaml`，B 和它们的区别只有上面这几个命令行覆盖项。
