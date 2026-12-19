# 02 · 训练

## 1. 固定约定

| 项 | 约定 |
| --- | --- |
| W&B | key 放在 `/mnt/cpfs/workspace/env/wandb.env`（`export WANDB_API_KEY=...`，**不要写进仓库**），`scripts/env.sh` 会自动 source。project `memory-openwam`，run_name = `RUN_ID` |
| W&B 模式 | **一律 online**（用户定，2026-09-24）。DLC pod 能连上 W&B，之前的 run 也都在线上传了（`scripts/env.sh` 先设了 online，入口里旧的 offline 默认值并没有生效）。入口会先 curl 检查一下，连不上时退回 offline 并打印警告，事后用 `wandb sync` 补传 |
| W&B 项目 | https://wandb.ai/124090742-chinese-university-of-hong-kong-shenzhen/memory-openwam ；run 名是 `<RUN_ID>+<时间戳>` |
| 卡数 | **优先 1 节点 8 PPU**。每个训练 job 1 节点 8 PPU。**2026-09-25 起最多可同时用 64 卡（用户授权）**：多条 8 卡线并行，评测走 1 卡 DLC 分片。**64 也是系统硬上限**（账号每人同时占用 ≤ 64 张 GPU，见 §2.1）。2026-09-25～26 那几个"16 卡整机一直排队"的 job，事后查排队原因全是撞了这个上限，不是 GPU 碎片化 |
| batch | 每卡 `batch_size=2`；16 卡配 `gradient_accumulation_steps=2`，8 卡配 4，**每步有效样本数固定为 64** |
| epoch | push_cube 用 **8 epoch**（3 epoch 太少，门来不及打开） |
| 显存 / 利用率 | **原则：尽量把显卡打满**（用户定，2026-09-24）。8 卡实测（`push_cube_acthist_8ep`，最坏情况 c≥30）：**每卡 batch 4 时峰值 54 GB**，平常训练约 53 GB。batch 翻倍后每步时间也翻倍（4.4 → 8.8 s），总时长不变（约 10.5 h / 8 epoch），说明算力之前已经满了，这次多用的是显存。**每卡 batch 8 实测可行：最坏情况峰值 74.4 GB（77%）**（`push_cube_gate0_crit5_ft4ep`），以后默认 `BATCH_CANDIDATES="8 4 2"` |
| 精度 / 并行 | bf16，DeepSpeed ZeRO-2，开 gradient checkpointing，不 offload |
| LR | `learning_rate 5e-5`，`video_lr 2.5e-5`，`action_lr 5e-5`，`memory_lr 1e-3` |
| 起点 | OpenWAM-α foundation（`checkpoint_step_154000`），全参 |
| 保存 | 每 1000 步存一次，保留最近 5 个；单个 ckpt 24.8 GB |
| 速度参考 | 16 卡约 4.7 s/step；8 卡 + 记忆约 4.4 s/step；8 卡无记忆约 1.1 s/step（没有记忆前缀，快 4 倍） |

## 2. 集群

| 项 | 值 |
| --- | --- |
| region | `cn-wulanchabu` |
| workspace / quota | `300724`（main_ppu）/ `quota17z1v62yqp0`（256 卡，Lingjun） |
| 镜像 | `ai-acr-ppu-registry-vpc.cn-wulanchabu.cr.aliyuncs.com/ai-repo/mmld:ppu15-sdk22-0922-wam-keke-v1`（torch 2.11，1 卡 preflight 已通过） |
| 挂载 | `d-rcbq9hd85aldg0fliz` → `/mnt/cpfs/workspace`；`d-gayc6iwf2oi9o261l6` → `/mnt/cpfs/shared` |
| 16 卡资源 | cpu 160 / memory 1500Gi / gpu 16 |
| 8 卡资源 | cpu 80 / memory 750Gi / gpu 8 |
| priority | 3 |

### 2.1 每人 GPU 上限（2026-09-26 查实）

main_ppu 给 `PAI.AlgoDeveloper` 角色设了资源上限：**每人同时占用的 GPU ≤ 64 张**。账号 yxxie 只有这个角色。

- **限卡数，不限 job 数**：同时在跑 14 个 job（6 个训练 + 8 个 1 卡评测）没被拦，卡住的是 GPU 总数。1 卡评测也算在 64 里。
- **按人算**，不是整个角色共用 64 张：同角色的其他人同时各占 16～32 张，合计远超 64。
- **coco-push-cube 用的是同一个账号**，那边的 16 张也算在这 64 里。
- 占满 64 后，新 job 在 PAI 队列里一直是 `Enqueued`，哪怕集群有空整机。排队原因是
  `roleMaximumResource: Current Limit is GPU: 64 limited by Role PAI.AlgoDeveloper.`；
  `dlc.py status` 只显示 `JobEnqueued`，看不到这个原因。
- 要提额只能找 workspace 管理员（wkwang / zfang / ygao / shengpingyue / linhaifeng，owner Cocomatrix），改角色上限或者换角色。
  workspace 里另有两个自定义角色 `CocoNormalDeveloper`、`CocoAdvancedDeveloper`（2026-09-20 建），它们的额度用我们的账号查不到。

**查占用和排队原因**：

```bash
/mnt/cpfs/workspace/tools/uv run -q /mnt/cpfs/workspace/tools/pai_quota_status.py
```

输出每台机器的 `RequestGPU/16`、每人 Used / Submitted（Submitted = 在跑 + 排队）、排队 job 的位置和原因。
底层是 paistudio SDK 的 `ListNodes`、`ListQuotaActiveUserUsages`、`ListQuotaWorkloads`（`dlc.py` 没有这几个子命令）。

## 3. 提交

**选节点的做法（本会话，2026-09-26）**：`jobs/list_quota_nodes.py` 列出每个节点的空卡（PAI ListNodes，verbose），`--pick 8` 选"已被占用、
剩余 ≥8 卡里最少"的节点；`jobs/submit_pai_8ppu.sh <名字> '<命令>' [--dry|--node N]` 用团队的 `pai.py`（`scheduling.node_names`）把 8 卡 job 钉到该节点，
钉完在 `jobs/pai_yaml/pinned_nodes.txt` 记一行 `节点 时间戳 名字 钉之前的空卡数`；挑选时对 20 分钟内钉过的节点用
"min(报告的空卡, 钉之前的空卡 − 8 × 次数)" 作为有效空卡（刚提交的 job 占用还没反映到节点上），
所以刚被钉了一个 8 卡 job 的空整机会被当作"剩 8 卡的半占节点"，下一个 8 卡 job 优先配对进去（2026-09-26 修，另一会话反馈）。`dlc.py` 不支持指定节点，8 卡 job 不再用它提交。
注意：这个 quota 不接受 `gpu_type` 字段。

**控制 CPFS 占用（2026-09-26）**：训练时后台跑 checkpoint 清理脚本，只在 CPFS 上保留最新几个 ckpt，更早的（带头校验）挪到 OSS：
另一会话的 `jobs/mo_ckpt_janitor.sh`（按个数保留）；本会话的 `jobs/s9d_ckpt_janitor.sh`（**只挪已经评测出结果的 ckpt**，避免边训边评排队时 ckpt 已被挪走；
`KEEP=2 bash s9d_ckpt_janitor.sh <RUN_ID...>`）。两者都在遇到坏 ckpt（ENOSPC 空洞文件）时退出报警。

**选节点**：一次提交占不满整机时，指定已经有占用、还剩空卡的节点（例如还剩 8 张卡）直接提交，不要自动选节点——自动选会占掉整机空节点，多节点训练排不进去，资源利用率也差。

入口脚本是 `memory-openwam/jobs/train_push_cube_16ppu.sh`，8 卡和 16 卡通用。它会检查前置条件、
设置 `TMPDIR=/tmp`、记录 commit 和 dirty 状态，训练正常结束后写 `$OUT/TRAIN_DONE`。
job YAML 放在 `memory-openwam/jobs/*.yaml`，以 `train-push-cube-gate0-8ep-8ppu.yaml` 为模板。

```bash
SKILL=/mnt/cpfs/shared/skills/coco-skills/skills/cloud/aliyun/coco-submit-aliyun-dlc-job/scripts/dlc.py
ENV="--env_path /mnt/cpfs/workspace/env/aliyun.env --region_id cn-wulanchabu"
cd /mnt/cpfs/workspace/memory-openwam/jobs
uv run $SKILL submit --config_path <job>.yaml $ENV                  # 默认 dry-run
uv run $SKILL submit --config_path <job>.yaml $ENV --dry_run false  # 真提交
uv run $SKILL status <job_id> $ENV
uv run $SKILL logs   <job_id> $ENV
```

**接着训**：`training.finetune_ckpt_path=<训练目录>/checkpoint_step_N.safetensors`（直接写文件路径，就用这个 step；
同目录的 config.yaml 作为基础配置，本次命令行覆盖其上）。**推的步加权**：`dataloader.critical_step_weight=5.0`。

**空洞 ckpt 警告（2026-09-26）**：配额满时写出的 ckpt 大小正常（24.8 GB）但内容全空，只核对大小查不出来；空间不足从 08:30 一直持续到 15:11 UTC。
检查：`python3 scripts/check_safetensors.py <ckpt...>`（读 safetensors 头，并打印实际占用）。训练中用 **`KEEP=2 jobs/s9d_ckpt_janitor.sh <RUN_ID...>`**（分叉会话版，取代 `mo_ckpt_janitor.sh`）：
每 10 分钟把各 run 除最新 KEEP 个以外、且**边训边评已出成功率**的 ckpt 挪到 OSS（先校验头），发现头坏的 ckpt 就退出报警。

**关掉 gradient checkpointing 不可行**（2026-09-26 在 N / K2n 开训前实测，最坏情况窗口 c≥30）：每卡 8、4 都 OOM，只有每卡 2 能跑、峰值 86 GB。

**权重存放（用户规则 2026-09-27，取代 09-26 的）**：CPFS 分两块——`/mnt/cpfs/workspace`（= CPFS `/users/yxxie`，**有配额**，主要放代码）和 `/mnt/cpfs/shared`（下载的基座权重和数据集）。权重训练时可以先写进个人目录；**一个 run 评测完以后：评测的 rollout 数据（`outputs/eval/<run>*/rollout/episode_data.zarr`）和中间权重直接删，只保留最终权重，并把最终权重移到 OSS** `/mnt/oss/PeterX/<与 /mnt/cpfs/workspace 相同的相对路径>`（`jobs/move_ckpts_to_oss.sh <清单>`：先拷贝、核对大小并解析 safetensors 头、再删源）。正在接着训、正在调试的 ckpt 除外。09-26 的旧规则是把评测完的中间 ckpt 也搬 OSS；提点1 / 提点2 会话在用户本人向它们确认之前，各自线（D16 / F-noise、N / K2n）的中间 ckpt 仍按旧规则搬 OSS 不删（2026-09-27 04:20 UTC 会话消息）；总管会话对已收尾的 run 按新规则执行。新线 `keep_last_k_ckpts=4`。
**2026-09-27 04:17 UTC（总管会话）已移到 OSS 的最终权重**：gate0_8ep step 8560、cont8ep step 2144、E（gate0_delta_fp32_ft4ep）step 1072、L（gate0_delta_noaug_fp32_ft4ep）step 1072、nomem_8ep step 8560，各 24.8 GB、头校验 OK，CPFS 源已删（`jobs/move_ckpts_to_oss_zg_20260927_finals.log`）。**E12 step 3216 留在 CPFS**（消融 / 冒烟评测在用）。评测完的 rollout zarr 清理（48 个、约 123 GB，`jobs/cleanup_eval_zarr_20260927.sh`，清单 `logs/cleanup_20260927/zarr_candidates.txt`）auto 模式不让跑，等用户执行。G / H 各剩一个未评测的 step 1000（停掉的线），不在规则内，等用户定。

**提交方式（2026-09-26 起）**：8 卡 job 一律用 `jobs/submit_pai_8ppu.sh <名字> '<命令>' [--node N]`（分叉会话写的，走团队 pai.py，钉节点）。
用户规则：不拆空闲的 16 卡整机，优先钉到已被占用、还剩空卡的节点；要用空整机，就让两个 8 卡 job 配对占满。注意工具会排除 20 分钟内钉过的节点，
连续提交时要手动用 `--node` 把第二个 job 配到同一台（2026-09-26 我第一次提交时 4 个 job 各占一台空机，已手动改成两两配对）。
**batch 与 gradient checkpointing 自动选择**：`BATCH_CANDIDATES="8:false 4:false 2:false 8:true" PROBE_ALL=1`，每个候选实跑 6 步，
选每卡吞吐最高且不 OOM 的那个（`$OUT/batch_probe_summary.txt`、`batch_chosen.txt`）。每卡 batch 16 在 8 卡上会让每步超过 64 个样本，不作为候选；
已知每卡吞吐在 batch 2/4/8（开 checkpointing）时都是约 0.45 样本/s（算力已满），关掉 checkpointing 是唯一可能提速的方向。

**打满显卡**：在 `user_command` 前加 `BATCH_CANDIDATES="8 6 4"`（可选 `EFFECTIVE_BATCH=64`）。入口会先用最长记忆的窗口
（`dataloader.min_window_offset=480`，c≥30）每档跑 6 步，选第一个不 OOM 的每卡 batch，并自动算出累积步数；
探测日志在 `$OUT/batch_probe_b*.log`，选中的值写在 `$OUT/batch_chosen.txt`。此时 `"$@"` 里不要再传 batch 和累积步数。
训练进度条里的 `mem=` 和 W&B 的 `performance/max_mem_gib` 是显存峰值。

`RUN_ID` 必须唯一：输出目录已存在时，脚本会直接退出（exit 4）。hydra 覆盖参数写在 `user_command` 末尾。

训完自动评测：`nohup bash jobs/wait_and_eval.sh <run1> <run2> > jobs/wait_and_eval.log 2>&1 &`。
脚本看到 `TRAIN_DONE` 后，会在本机用最新的 ckpt 跑 100 集。

## 4. 坑

- DataLoader worker 必须设 `TMPDIR=/tmp`：CPFS 上建不了 Unix socket，会报 `Errno 95`。
- 入口脚本里**不要 source ai-proxy bootstrap**：它内部会 `exit`，直接把 job 带走（`dlc1nz9ziiz0hhna` 就是这样挂的）。
- 单卡 PPU 装不下 6B 全参 ZeRO-2；CPU offload 会被 OOM killer 杀掉。单卡 smoke 只能冻结 `video_backbone.dit`。
- 镜像路径 `dsw-registry-vpc/pai/ppu-training` 会 404；`pai-image-manage-registry-vpc` 从 PPU VPC 访问不到。用上面那个团队 ACR 镜像。
- 训练前必须先准备好 latent 缓存（见 [05](05-paths.md)）。在线 VAE 编码约 10 s/样本，太慢。

## 5. Run 台账

最新的在最上面。完整记录（包括失败的 job）见 `memory-openwam/jobs/RUNS.md`。

| 日期 | run | job | 卡 × epoch | 关键改动 | 状态 / 结果 |
| --- | --- | --- | --- | --- | --- |
| 2026-10-02 | `rmbench8_joint_rkv_g16_ws4320_p16`（RMBench **C**：B + gist 16，见 [06](06-rmbench.md) §0） | `dlc1z0zsay55w550`（16 PPU，钉 …27h98284） | 16 × 10 | B 的配方 + `model.architecture.memory.gist_tokens=16`；热启动 r32b 4320，`base._widen_gist_tokens` 把 8 个 gist 放进前 8 槽、后 8 槽新初始化 | 10-03 07:47 UTC 训完（5320 步，28 h，18.9 s/步，末步 loss 0.055）；评测比 B 差（配对 p=0.024） |
| 2026-09-29 | `rmbench8_joint_rkv_ws4320_p16`（RMBench **B**，最终配置） | `dlc1fi32iz63l7f8`（16 PPU） | 16 × 10 | 关节 qpos（`dataloader=rmbench_joint`）+ `memory.recent_kv=true`；热启动 r32b 4320 | 09-30 07:40 UTC 训完（5320 步，约 17.4 s/步）；8 任务平均约 63% |
| 2026-09-29 | `rmbench8_joint_ws4320_p16`（RMBench **A**） | `dlc15ihoqdm5uttr`（16 PPU） | 16 × 10 | 只把动作换成关节 qpos；热启动 r32b 4320 | 09-30 07:40 UTC 训完；同种子平均 35%（B 59%） |
| 2026-09-27 | `push_cube_gate0_delta_acthist_hnoise_blindvid_fp32_ft8ep`（**实验 B，blind video**，总管派的子会话） | `dlccherukfx3k89a`（19:07 UTC，未钉节点） | **16** × 8（gate0 8560 接着训） | = F-noise 配方（增量 + 动作历史 + 历史扰动 0.02 / 0.04 / 0.2、float32、save 500、keep 4），只多 `+model.architecture.memory.history_video_blind=true`：历史槽画面 latent 换成首帧（detach），槽 / 时间 / 动作历史不变；每卡 4 × 累积 1（= F-noise 8 卡 × 8 的等效 batch 64，同样 2144 步）；yaml `jobs/train-push-cube-gate0-delta-acthist-hnoise-blindvid-fp32-ft8ep-16ppu.yaml`；代码是主 checkout 的未提交改动（见 01 §3 实验 B） | 训练中：batch probe 每卡 4 过（18 s/步、49 GB），19:19 UTC 出第 1 步（loss 0.74，与 F-noise 同阶段 0.90 同量级：动作表示从绝对换成增量），约 18–20 s/步，预计 2026-09-28 06:30–07:30 UTC 训完；W&B online `ww4ukh1k`；保存的 `config.yaml` 里 `history_video_blind: true`，finetune 合并日志多出 1 个 live-only 键（F-noise 4 个，B 5 个）。边训边评 PID 2353570、终点 4 分片 PID 2353571（都带 `--history-fixed-dims`，见 04 §5.2）。gate0 8560 从 OSS 拉回 CPFS 原路径（19:03 UTC），**B 已于 19:19 UTC 加载完，gate0 8560 的 CPFS 副本可删（先别删，OSS 上有原件）** | **权重：2144 已移 OSS（2026-09-28 03:19 UTC，24.8 GB，同名目录），中间 1000 / 1500 / 2000 已评测、待用户删。**
| 2026-09-27 | `rmbench8_gist8_20ep_r32`（RMBench，见 [06](06-rmbench.md) §5） | ~~`dlc17zu13ezdlxd8`~~（07:21 停，30 s/步）→ **`dlc14edcsqumolvz`**（r32b，07:23，2 pod × 16 PPU，+ `NCCL_SOCKET_NTHREADS=4 NCCL_NSOCKS_PERTHREAD=4` + DeepSpeed `overlap_comm`） | 32 × 剩余 16.2 epoch | 从 `rmbench8_gist8_20ep` step 2000 权重 warm-start，LR 调度快进到原优化器步 1000（`training_utils.py` 新键 `lr_total_opt_steps` / `lr_skip_opt_steps`，OpenWAM-rmbench worktree）；入口 `jobs/train_rmbench_multipod.sh`；存完整状态 | 06:41 UTC 提交（用户 05:05 指示：卡空了用 32 卡接着训）；原 16 卡 job `dlcu8getmqga34cr` 06:39 停掉 |
| 2026-09-26 | `push_cube_nomem_delta_fp32_ft12ep`（E12 的无记忆对照） | `dlcatd1qito0j8na`（钉 …gx5vuw3，半占节点） | 8 × 12（从 nomem_8ep 8560 接着训） | = E12 配方（增量、12 epoch、save 500），但 `memory.enabled=false`、`dataloader.memory_enabled=false`；keep_last_k=2 | 已提交（20:40 UTC）；**21:45 UTC 仍在排队**：64 卡上限占满（训练 56 = D16 / F-noise / cont8ep-lowlr / N / K2n 各 8 + RMBench 16；评测 pod 8），节点 …gx5vuw3 本身还有 11 张空卡，等评测 pod 结束就能起；**22:10 UTC 提点1 停掉 cont8ep-lowlr 让出 8 卡 → EnvPreparing**；00:33 UTC 训完（3216 步，约 2.3 h，每卡 8、1.08 样本/s/卡）；终点 1/100；step 3000 / 3216 已移到 `/mnt/oss/PeterX/memory-openwam/outputs/push_cube/push_cube_nomem_delta_fp32_ft12ep/`（01:13 UTC，头校验 OK），CPFS 上不留权重 |
| 2026-09-26 | `push_cube_delta_acthist_hnoise_fp32_16ep` (**K2n**，取代 K2) | ~~`dlc1cluvbed1ne33`~~ → ~~`dlcdnbfnu0i4e9dv`~~（08:29 写日志撞上 ENOSPC 失败）→ **`dlcvm5ybuh4bjd83`**（钉 …27bkhwa2，与 N 同机）；K2 的 `dlcswdv62qfbapr1` / `dlc9783ka0yyivk5` 都已停，RUN_ID 作废 | **8** × 16（从 foundation，约 22 h） | = N + 动作历史 + **历史扰动**（offset 0.02 / drift 0.04 / dropout 0.2，原为对治 copycat；copycat 已被偏移测试否定，见 01）；每 500 步存 ckpt | 训练中（19:53 UTC 起）。**评测一律带 `--history-fixed-dims 0=0.1,2=0.365,9=0.08`**（部署端 bug，见 01 / 04 第 7 条）：边训边评 21:34 UTC 起带开关（提点1，run 名不变）；最终评测等待脚本 21:40 UTC 重启带开关，run `…_100ep_final_histfix_s{0..3}`。**保留**：F 修复后 57/100（未修 11、E 43，同种子）→ K2n 检验训够之后动作历史还能否再加分。**2026-09-27 17:36 UTC 训完**；step 3500 = 15†（同步数 N 81）；终点 4288 = 34†；step 4000 = 27†、置零 1/100；step 4000 已移 OSS（18:49 UTC）；4288 在重放拆分和探针 A 用完后已移 OSS（23:38 UTC，头校验 OK），CPFS 上不留 K2n 权重；单次评测 step 4288 = 33†、`--history-smooth 0.2` = 38† |
| 2026-09-26 | `push_cube_delta_fp32_32ep` (O) | ~~`dlc1pmgvt67qlcfg` / `dlc8x8i6ia6kussg` / `dlc11ib40an5of1h`~~ **05:40 撤销**（64 卡上限；先看 E12 / cont8ep-delta） | **8** × **32**（从 foundation，约 44 h） | = N 训 32 epoch（一次学习率周期），每 500 步存 ckpt、保留 10 个 | 已提交（03:10 UTC），预计约 21 h |
| 2026-09-26 | `push_cube_delta_fp32_16ep` (N) | ~~`dlcdlheyy8vto2jg` / `dlc8n8wsqu61zl4p` / `dlc1c1vojuejhecx`~~（最后这次 08:46 写日志撞上 ENOSPC）→ **`dlc1vop62yn08ph1`**（钉 …27bkhwa2，与 K2n 同机，keep_last_k=4，19:30 提交） | **8** × 16（从 foundation，约 22 h） | 门 0 + 增量 + float32，默认记忆增强，16 epoch 一次周期；**save_steps=1000**（K2n 是 500）；01:15 UTC 起逐 ckpt 边训边评（`eval_new_ckpts.sh`，会话 522648，无开关）；04:10 UTC 起评测入口默认 `--memory-inference auto` → N 的新评测走流式（E12 流式 84 vs 原路径 85，等价），K2n 有动作历史自动走原路径，评完由 s9d janitor 移 OSS；01:15 UTC 在 step ~1050 / 4288，19 s/步，**2026-09-27 17:35 UTC 训完**（4288 步）；step 4000 = 81/100，**终点 4288 = 84/100**；step 4000 已移 OSS（17:56 UTC），终点留 CPFS（与 E12 终点并列的最好权重） | 已提交（02:20 UTC） |
| 2026-09-25 | `push_cube_delta_noaug_fp32_16ep` (M) | ~~`dlc3u5te2h03vuen` / `dlc839q162m31tv2` / `dlczudjpmr2jlg1a`~~ **05:40 撤销**（64 卡硬上限下排队；I 表明关增强效果在噪声内） | **8** × 16（从 foundation，约 22 h） | = K 去掉动作历史 | 已提交（23:10 UTC） |
| 2026-09-25 | `push_cube_gate0_delta_noaug_fp32_ft4ep` (L) | `dlc3k680a3mveujr` | 8 × 4（接着训） | = E + 关掉记忆增强（无动作历史） | 完成；**评测 44/100**（= E） |
| 2026-09-25 | `push_cube_delta_acthist_noaug_fp32_16ep` (K) | `dlc1sl81e2625dpm` | **16** × 16（从 foundation） | 一次完整学习率周期 16 epoch（不重启）：门 0 + 增量 + 动作历史 + 关增强 + float32；每卡 4 × 累积 1 | **02:18 UTC 停掉**（动作历史有害；M 是它去掉动作历史的版本） |
| 2026-09-25 | `push_cube_gate0_delta_acthist_noaug_fp32_ft4ep` (J) | `dlc8tc16ydryuwcq` | 8 × 4（接着训） | = F，另 `clean_noise_prob=0`、`memory_dropout=0` | 已提交（22:00 UTC） |
| 2026-09-25 | `push_cube_gate0_noaug_fp32_ft4ep` (I) | `dlc8jcft6yko3vxl` | 8 × 4（接着训） | gate0 起；`clean_noise_prob=0`、`memory_dropout=0`；float32 | 已提交（22:00 UTC） |
| 2026-09-25 | `push_cube_delta_acthist_fp32_8ep` (H) | `dlc1h6a496c2grto` | 8 × 8（从 foundation） | 门初值 0 + 增量动作 + 动作历史 + float32 | **02:18 UTC 停掉**（动作历史有害） |
| 2026-09-25 | `push_cube_gate0_delta_acthist_fp32_ft8ep` (G) | `dlc1gwaiveohki75` | 8 × 8（接着训） | 同 F，8 epoch | **02:18 UTC 停掉**（动作历史有害，见 01） |
| 2026-09-25 | `push_cube_gate0_delta_acthist_fp32_ft4ep` (F) | `dlcgjrpqiwds6hs7` | 8 × 4（接着训） | gate0 起；增量动作 + 动作历史 + float32 | 完成；**评测 11/100** |
| 2026-09-26 | `push_cube_cont8ep_lowlr_fp32_ft4ep`（cont8ep-lowlr，本会话） | `dlc1fvdpu2vr6470`（钉在 28wevl1o，和 F-noise 配对） | 8 × 4（接着训） | 从 cont8ep 最终（49%）起，配方不变但**峰值学习率降到约 1/5**（lr / action_lr 1e-5、video_lr 5e-6、memory_lr 2e-4）；`save_steps=250`、`keep_last_k=4` → 检验能否避开"重启学习率先掉"的坑（对照 cont16ep） | **22:10 UTC 停掉**（到 step 250 左右；把 8 卡让给无记忆对照，见 01 §4）；step 250 已提交评测；`s9d_ckpt_janitor.sh` KEEP=2 管 ckpt |
| 2026-09-26 | `push_cube_gate0_delta_acthist_hnoise_fp32_ft8ep`（F-noise，本会话） | `dlc17jpwcqbbe9bs`（r3，19:35 UTC，钉在 28wevl1o；r2 `dlc1ifkxsa8s3fs7` 08:51 撞 ENOSPC 失败，目录改名 `_failed_enospc_0850`） | 8 × 8（接着训） | gate0 起；增量 + 动作历史 + 训练时历史扰动（offset 0.02、drift 0.04、dropout 0.2）；`save_steps=500`；逐 ckpt 边训边评 | **完成**（r3，2144 步，TRAIN_DONE 约 06:30 UTC）；评测带 `--history-fixed-dims`：500 / 1000 / 1500 / 2000 / 终 2144 = 2 / 17 / 53 / 70 / **77**；`s9d_ckpt_janitor.sh` KEEP=2 |
| 2026-09-26 | `push_cube_gate0_acthist_fp32_ft16ep`（D16，本会话，用户要求） | `dlc16pr47ed7f5oh`（r3，19:35 UTC，钉在 26w9avel；r2 `dlch91xxmltcljw6` 08:43 撞 ENOSPC 失败，目录改名 `_failed_enospc_0850`；之前 16 卡 `dlcyg1j4asvt9tcz`、未钉节点的 8 卡 `dlc1mb6tqizqo1aj` 都在排队时停掉） | 8 × 16（接着训） | gate0 起，绝对动作 + 动作历史，float32；`save_steps=500`；逐 ckpt 边训边评；约 22 h | **完成**（TRAIN_DONE 约 17:30 UTC，4288 步）：500→4000 每 500 步 = 7 / 5 / 14 / 21 / 24 / 26 / 45 / 56，**终 4288 = 51**；4000 已移到 OSS，4288 留在 CPFS |
| 2026-09-26 | `push_cube_gate0_cont16ep_fp32`（cont16ep，本会话） | `dlc1doyccq313mmo`（04:05 UTC） | 8 × 8（接着训） | 从 cont8ep 最终 ckpt（49%）起，配方不变（绝对动作）；`save_steps=500`；逐 ckpt 边训边评 | 训完 2144 步但 job Failed（ENOSPC）；**1500 / 2000 / 2144 被写坏**（.corrupt）；500 / 1000 已挪 OSS；step 1000 评测 16%（学习率重启低谷） |
| 2026-09-26 | `push_cube_cont8ep_delta_fp32_ft8ep`（cont8ep-delta，本会话） | `dlcopxhcacgyd5mt`（03:57 UTC） | 8 × 8（接着训） | 从 cont8ep 最终 ckpt（step 2144，绝对动作训满约 16 epoch）起，改成增量动作训 8 epoch；`save_steps=500`；逐 ckpt 边训边评 | 训完 2144 步，但最后写 TRAIN_DONE 撞 ENOSPC → job Failed；**1000 / 2000 / 2144 被写坏**（.corrupt），500 已挪 OSS，**1500 完好**（中途评测 13/18 = 72%）；需要重跑拿最终 ckpt |
| 2026-09-26 | `push_cube_gate0_delta_fp32_ft12ep`（E12，本会话） | `dlclmszreaduudia`（01:37 UTC） | **16** × 12（接着训） | E 的配方（gate0 起 + 增量动作 + float32）训 12 epoch；`save_steps=500`、`keep_last_k_ckpts=8`；逐 ckpt 边训边评 | **完成**（01:37–10:44 UTC，3216 步，16 卡）；ckpt 500–3216 完好，**2500 被 ENOSPC 写坏**（已改名 .corrupt）；500 / 1000 已挪 OSS；评测见 04：step 3000 中途 94%、终 86%；**21:55 UTC 评测全部完成**：`_r2` 100 集 step 3000 93、终 3216 85 → **500 / 1000 / 1500 / 2000 / 3000 已移到 OSS**（`/mnt/oss/PeterX/memory-openwam/outputs/push_cube/push_cube_gate0_delta_fp32_ft12ep/2026-09-26_10-23-11/training/`），**3216 留在 CPFS**（消融评测在用） |
| 2026-09-25 | `push_cube_gate0_cont8ep_fp32` | `dlczf2wwa0d0soi2` | **16** × 8（接着训） | gate0 step 8560 起，配方不变（float32 目标），`BATCH_CANDIDATES="4 2"` → 干净的"只多训"对照 | 完成；逐 ckpt：step 1000 **22%**（学习率刚重新拉高）、2000 **41%**、2144（终）**49%** |
| 2026-09-25 | `push_cube_gate0_delta_fp32_ft4ep` | `dlc1gapqtmg3h3id` | 8 × 4（接着训） | gate0 step 8560 起；`dataloader.action_repr=delta`、`dataloader.action_mode=memmimic_delta10`；float32 目标 | 完成；**评测 43/100** |
| 2026-09-25 | `push_cube_gate0_acthist_fp32_ft4ep` | `dlc1lt8oayyk1sxl` | 8 × 4（接着训） | gate0 step 8560 起；`memory.action_history=true`（MLP 零初始化，起点 = gate0）；float32 目标；推的步不加权 | 完成；**评测 24/100** |
| 2026-09-25 | `push_cube_gate0_crit5_fp32_ft4ep` | `dlcq3y96yubpdj3z` | 8 × 4（接着训） | 与 crit5 相同，但动作训练目标为 float32（修复 bf16 量化后的代码） | 完成（15:30 UTC，1072 步）；评测排队中 |
| 2026-09-25 | `push_cube_gate0_crit10_la2_ft4ep` | `dlc3ken7uj1t7ae1` | 8 × 4（接着训） | 同上，`critical_step_weight=10.0`、`training.lambda_action=2.0` | 完成（每卡 batch 8，1072 步）；**评测 23/100**（旧代码 bf16） |
| 2026-09-25 | `push_cube_gate0_crit5_ft4ep` | `dlc1hg8avelfj5zr` | 8 × 4（接着训） | `training.finetune_ckpt_path=<gate0>/checkpoint_step_8560.safetensors`、`dataloader.critical_step_weight=5.0`；`BATCH_CANDIDATES="8 4 2"` | 完成（每卡 batch 8 × 累积 1，最坏情况峰值 74.4 GB，1072 步，18.5 s/step，约 5.5 h）；**评测 26/100**（bf16 量化下） |
| 2026-09-24 | `push_cube_acthist_8ep` | `dlcy3mtxmpqm5sxw` | 8 × 8 | gate0 配方 + `memory.action_history=true`、`dataloader.memory_action_history=true`；`BATCH_CANDIDATES="4 2"` | 完成（每卡 4 × 累积 2，4280 步，8.8 s/step，W&B `i153tcqz`）；**评测 20/100** |
| 2026-09-23 | `push_cube_nomem_8ep` | `dlc158mbu9uipyzz` | 8 × 8 | `memory.enabled=false` | 完成（step 8560）；评测 1/100 |
| 2026-09-23 | `push_cube_gate0_8ep` | `dlc01a8sqqu7jkjv` | 8 × 8 | `gate_init=0.0` | 完成（step 8560，约 11 h，4.4 s/step）；**评测 29/100** |
| 2026-09-23 | `push_cube_gist8_v1` | `dlc1g7o5xm8utczn` | 16 × 3 | 基线配置（gist 8，门 −4） | 完成；loss 0.003；门没打开；评测 0/100 |
