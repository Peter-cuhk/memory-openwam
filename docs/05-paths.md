# 05 · 路径

## 代码

| 什么 | 路径 |
| --- | --- |
| OpenWAM（分支 `memory-openwam`） | `/mnt/cpfs/workspace/OpenWAM` |
| OpenWAM 流式推理 worktree（Phase 2，分支 `memory-openwam-stream`） | `/mnt/cpfs/workspace/OpenWAM-stream`——**2026-09-27 已合并进主分支 `memory-openwam`（merge `2306f38`），之后直接用主 checkout**；worktree 只留作历史，见 [07](07-streaming-inference.md) §10 |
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
| 流式推理对比（V0–V2） | `/mnt/cpfs/workspace/memory-openwam/outputs/stream/<名字>/{records.jsonl,summary.json}` |
| 评测输出（DLC） | 同上；run 名 `<RUN_ID>_100ep_step<N>`（逐 ckpt）、`_r2`（重跑）、`_final_s0..s3`（4 分片） |
| **已挪到 OSS 的权重** | `/mnt/oss/PeterX/<与 /mnt/cpfs/workspace 相同的相对路径>`，例如 `/mnt/oss/PeterX/memory-openwam/outputs/push_cube/...`（用户规则 2026-09-26：已评测、暂时不用的权重挪过去） |
| 被 ENOSPC 写坏的 ckpt | 原位改名为 `checkpoint_step_N.safetensors.corrupt`（大小正常、内容全空，不能用） |
| job YAML、入口脚本、台账 | `/mnt/cpfs/workspace/memory-openwam/jobs/`（`RUNS.md`；训练入口 `train_push_cube_16ppu.sh`） |
| pai.py 提交用的 YAML、钉节点记录 | `/mnt/cpfs/workspace/memory-openwam/jobs/pai_yaml/`（`pinned_nodes.txt`：节点 时间戳 名字 钉之前的空卡数） |
| 诊断脚本 | `/mnt/cpfs/workspace/memory-openwam/scripts/`（`binary_search_audit.py`、`compare_feedback.py`、`acthist_deploy_check.py`、`acthist_offset_probe.py`（动作历史偏移测试，DLC 入口 `jobs/acthist_offset_probe_dlc.sh`，结果 `outputs/probe/acthist_offset/`）、`acthist_gripfix_replay.py`（F 自己的历史重放 2×2，同一 DLC 入口 `PROBE_SCRIPT=`）、`acthist_attribution_probe.py`（实验 A 归因探针：历史/画面的信号量级、输入梯度灵敏度、交换对照、MLP 权重；同一 DLC 入口 `PROBE_SCRIPT=` + `PROBE_CK=`，结果 `outputs/probe/acthist_attribution/`）、`jobs/eval_push_cube_dlc_oss.sh`（权重已移到 OSS 时的评测入口：pod 内拉到本地盘）、`dump_vs_data.py`、`push1_seed_sweep.py`、`rollout_history_probe.py`、`check_safetensors.py`） |
| W&B | https://wandb.ai/124090742-chinese-university-of-hong-kong-shenzhen/memory-openwam （本地缓存 `/mnt/cpfs/workspace/OpenWAM/outputs/wandb`） |

## 常用脚本（`memory-openwam/jobs/`）

| 做什么 | 脚本 |
| --- | --- |
| 提交 8 卡训练（钉到半占节点） | `submit_pai_8ppu.sh <名字> '<命令>' [--dry\|--node N]`（团队 `pai.py` + `scheduling.node_names`） |
| 看各节点空卡 / 挑节点 | `uv run list_quota_nodes.py [--pick 8]` |
| 提交一个 DLC 评测（1 PPU） | `submit_dlc_eval.sh <ckpt_dir> <ckpt_name> <eval_run> [集数] [种子] [server_args]` |
| 边训边评 | `[SERVER_ARGS="..."] eval_new_ckpts.sh <RUN_ID>`（增量 + 动作历史的 run 要带 `--history-fixed-dims 0=0.1,2=0.365,9=0.08`）；训完再评所有 ckpt：`wait_and_eval.sh <RUN_ID>`；盯一批评测：`watch_dlc_evals.sh <jobs 文件>` |
| 挪权重到 OSS | `move_ckpts_to_oss.sh <清单>`（先拷贝、核对大小和 safetensors 头，再删 CPFS 源文件） |
| 训练时控制 CPFS 占用 | `s9d_ckpt_janitor.sh`（只挪已评测的）/ `mo_ckpt_janitor.sh`（按个数） |

## RMBench（2026-10-04 补）

| 什么 | 路径 |
| --- | --- |
| 代码 worktree | `/mnt/cpfs/workspace/OpenWAM-rmbench`（分支 `memory-openwam-rmbench`，未提交；运行时 `PYTHONPATH=` 这个目录） |
| 仿真 / 评测补丁 | `memory-openwam/benchmarks_rmbench/`（`sitecustomize.py` 按环境变量装：渲染、cuRobo 桩 + open3d CPU、专家缓存、按钮 trace；`openwam2rmbench_interface.py` 客户端：每 4 步渲染一次、模型视角视频、打印指令；`rmbench_env.sh` 环境） |
| 训练输出 | `memory-openwam/outputs/rmbench/<RUN_ID>/`（r32b `rmbench8_gist8_20ep_r32b`、A `rmbench8_joint_ws4320_p16`、B `rmbench8_joint_rkv_ws4320_p16`、C `rmbench8_joint_rkv_g16_ws4320_p16`） |
| 最终权重（10-04 起只在 OSS） | `oss://ali-pai-oss-ppu/PeterX/memory-openwam/outputs/rmbench/<run>/<时间戳>/training/`（r32b、A、B=`rmbench8_joint_rkv_ws4320_p16`、C；含 config / 归一化 / tokenizer）；`/mnt/oss` 挂载断了时用 `/home/pai/bin/ossutil -c /mnt/cpfs/workspace/env/ossutil.cfg`。CPFS 上 `outputs/rmbench/` 只剩配置和日志，`eval_hold/` 已清空 |
| 评测结果 | `memory-openwam/outputs/eval_rmbench/<RUN_TAG>/<task>_s<分片>/{success_rate.txt,client.log,result/<时间>/{eval_log.txt,episode<N>.mp4,episode<N>_model_view.mp4}}`；分片 k 从种子 100000·(k+1) 起；PPU pod 日志 `outputs/eval_rmbench/<名字>.pod.log` |
| 专家检查缓存 | `memory-openwam/cache/rmbench_expert_cache.jsonl` + `rmbench_expert_cache.jsonl.d/<host>_<pid>.jsonl`（写入一律写自己的文件） |
| PPU 用的空 libcuda | `/mnt/cpfs/workspace/tools/rmbench_nocuda_lib/`（`libcuda_stub.c` 源码在同目录） |
| Pro5000 调度器 | `jobs/pro5000_fill.py`（日志 `pro5000_fill.log`、台账 `pro5000_fill_ledger.jsonl`、队列 `pro5000_fill_queue.txt`，每轮重读；`cache` 条目 = 填专家缓存） |
| PPU 评测 | `jobs/eval_rmbench_ppu.sh`（`ITEMS NWORK THR`）；提交 `NPPU=16 submit_pai_nppu.sh <名字> '<命令>' --node <节点>`（自己挑 GPU、CPU 都整台空闲的节点）；监视 `jobs/ppu_eval_watch.sh <job>...` |
| Pro5000 评测（单分片 pod） | `jobs/eval_rmbench_5kpro.sh` + `jobs/eval-rmbench-5kpro-main.yaml`（子配额 302297；父配额 293248 禁用） |
| 数据 / 缓存 | 原始 `/mnt/cpfs/shared/datasets/rmbench/v1/`；软链视图 `memory-openwam/cache/rmbench_view/`；latent 缓存 `memory-openwam/cache/rmbench_latents/` |

## 凭据（只记路径，不写内容；都已 chmod 600）

| 什么 | 路径 |
| --- | --- |
| W&B key | `/mnt/cpfs/workspace/env/wandb.env` |
| 阿里云 AK（DLC 提交） | `/mnt/cpfs/workspace/env/aliyun.env` |
| OSS | `/mnt/cpfs/workspace/env/ossutil.cfg` |
| DLC 提交工具 | `/mnt/cpfs/shared/skills/coco-skills/skills/cloud/aliyun/coco-submit-aliyun-dlc-job/scripts/dlc.py` |

## 2026-10-25 清理（CPFS 个人空间 2 TiB 配额写满）

用户定的规则：push_cube 只保留最好的权重，librecov 删自训权重（官方权重和数据集挪到 shared），eval 只保留最好权重对应的结果。
- push_cube / librecov 的 `checkpoint_step_*.safetensors(.corrupt)` 已从 CPFS 删除（39 个，清单见 `outputs/CLEANUP_20261025.log`）。最好的 E12 `push_cube_gate0_delta_fp32_ft12ep` step 3000（93/100）以及其他 run 的权重都在 OSS：`oss://ali-pai-oss-ppu/PeterX/memory-openwam/outputs/push_cube/…`。
- `outputs/eval/*/rollout/episode_data.zarr` 只保留 E12 `…_100ep_step3000` 和 `…_step3000_r2` 两份，其他的已删除；日志和 mp4 都保留。
- 已挪走（原路径改成软链接）：`/mnt/cpfs/workspace/models/openwam/OpenWAM-Alpha-Sim-LIBERO` → `/mnt/cpfs/shared/models/base/OpenWAM-Alpha-Sim-LIBERO`；`memory-openwam/data/librecov` → `/mnt/cpfs/shared/datasets/librecov`。每个目录里都有一份 `SHA256SUMS.moved`。
