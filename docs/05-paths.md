# 05 · 路径

## 代码

| 什么 | 路径 |
| --- | --- |
| OpenWAM（分支 `memory-openwam`） | `/mnt/cpfs/workspace/OpenWAM` |
| OpenWAM venv（PPU） | `/mnt/cpfs/workspace/OpenWAM/.venv`，先 `source scripts/env.sh` |
| 工作目录（设计、job、输出、缓存） | `/mnt/cpfs/workspace/memory-openwam` |
| 设计全文 | `/mnt/cpfs/workspace/memory-openwam/DESIGN.md` |
| CoCo MemoryWAM（只作 oracle） | `/mnt/cpfs/workspace/coco_pretrain_memory/memory_causal_wan` |
| GMP（仿真 + 参照） | `/mnt/cpfs/workspace/RSS/gated-memory-policy`（分支 `gmp-ppu-push-cube`） |
| GMP 仿真 conda env | `/mnt/cpfs/workspace/tools/miniforge3/envs/mujoco-env` |
| OSMesa 及依赖（DLC 评测 pod 用，镜像里没有） | `/mnt/cpfs/workspace/tools/osmesa-libs`（加进 `LD_LIBRARY_PATH`） |
| 团队 PAI 自助工具（指定节点提交） | `/mnt/cpfs/pai-self-service/pai.py` |

## 数据与权重

| 什么 | 路径 |
| --- | --- |
| push_cube 数据（500 条，zarr） | `/mnt/cpfs/shared/datasets/memmimic/v1/push_cube/episode_data.zarr` |
| 归一化统计（绝对动作） | `/mnt/cpfs/shared/datasets/memmimic/v1/push_cube/openwam_normalization_stats.npy` |
| 归一化统计（增量动作，`action_repr=delta`） | `/mnt/cpfs/shared/datasets/memmimic/v1/push_cube/openwam_normalization_stats_delta.npy`（全 500 条生成） |
| latent 缓存 | `/mnt/cpfs/workspace/memory-openwam/cache/push_cube_latents/`（由 `scripts/precompute_memmimic_latents.py` 生成，本机约 25 min） |
| OpenWAM-α foundation | `/mnt/cpfs/shared/models/base/OpenWAM-Alpha-Pretrain-Foundation-Model/checkpoint_step_154000.safetensors`（来源见目录里的 SOURCE.md） |
| Wan2.2-TI2V-5B | `/mnt/cpfs/shared/models/base/Wan2.2-TI2V-5B` |

## 输出

| 什么 | 路径 |
| --- | --- |
| 训练输出 | `/mnt/cpfs/workspace/memory-openwam/outputs/push_cube/<RUN_ID>/<时间戳>/training/checkpoint_step_*.safetensors` |
| 评测输出 | `/mnt/cpfs/workspace/memory-openwam/outputs/eval/<run>/{policy_server.log,rollout.log,rollout/}` |
| 评测输出（DLC） | 同上；run 名 `<RUN_ID>_100ep_step<N>`（逐 ckpt）、`_r2`（重跑）、`_final_s0..s3`（4 分片） |
| **已挪到 OSS 的权重** | `/mnt/oss/PeterX/<与 /mnt/cpfs/workspace 相同的相对路径>`，例如 `/mnt/oss/PeterX/memory-openwam/outputs/push_cube/...`（用户规则 2026-09-26：已评测、暂时不用的权重挪过去） |
| 被 ENOSPC 写坏的 ckpt | 原位改名为 `checkpoint_step_N.safetensors.corrupt`（大小正常、内容全空，不能用） |
| job YAML、入口脚本、台账 | `/mnt/cpfs/workspace/memory-openwam/jobs/`（`RUNS.md`；训练入口 `train_push_cube_16ppu.sh`） |
| pai.py 提交用的 YAML、钉节点记录 | `/mnt/cpfs/workspace/memory-openwam/jobs/pai_yaml/`（`pinned_nodes.txt`：节点 时间戳 名字 钉之前的空卡数） |
| 诊断脚本 | `/mnt/cpfs/workspace/memory-openwam/scripts/`（`binary_search_audit.py`、`compare_feedback.py`、`acthist_deploy_check.py`、`dump_vs_data.py`、`push1_seed_sweep.py`、`rollout_history_probe.py`、`check_safetensors.py`） |
| W&B | https://wandb.ai/124090742-chinese-university-of-hong-kong-shenzhen/memory-openwam （本地缓存 `/mnt/cpfs/workspace/OpenWAM/outputs/wandb`） |

## 常用脚本（`memory-openwam/jobs/`）

| 做什么 | 脚本 |
| --- | --- |
| 提交 8 卡训练（钉到半占节点） | `submit_pai_8ppu.sh <名字> '<命令>' [--dry\|--node N]`（团队 `pai.py` + `scheduling.node_names`） |
| 看各节点空卡 / 挑节点 | `uv run list_quota_nodes.py [--pick 8]` |
| 提交一个 DLC 评测（1 PPU） | `submit_dlc_eval.sh <ckpt_dir> <ckpt_name> <eval_run> [集数] [种子] [server_args]` |
| 边训边评 | `eval_new_ckpts.sh <RUN_ID>`；训完再评所有 ckpt：`wait_and_eval.sh <RUN_ID>`；盯一批评测：`watch_dlc_evals.sh <jobs 文件>` |
| 挪权重到 OSS | `move_ckpts_to_oss.sh <清单>`（先拷贝、核对大小和 safetensors 头，再删 CPFS 源文件） |
| 训练时控制 CPFS 占用 | `s9d_ckpt_janitor.sh`（只挪已评测的）/ `mo_ckpt_janitor.sh`（按个数） |

## 凭据（只记路径，不写内容；都已 chmod 600）

| 什么 | 路径 |
| --- | --- |
| W&B key | `/mnt/cpfs/workspace/env/wandb.env` |
| 阿里云 AK（DLC 提交） | `/mnt/cpfs/workspace/env/aliyun.env` |
| OSS | `/mnt/cpfs/workspace/env/ossutil.cfg` |
| DLC 提交工具 | `/mnt/cpfs/shared/skills/coco-skills/skills/cloud/aliyun/coco-submit-aliyun-dlc-job/scripts/dlc.py` |
