# 04 · 评测

## 1. 协议（push_cube）

- 仿真：GMP `mujoco-env`，任务 `push_cube`。每集推 6 次，**最后 3 次都停在目标 ±5 cm 以内**才算成功。
- 口径：**100 集，seed 从 10005 开始，6 个并行 env**，和 GMP 台账一致。
- 参照：GMP gated **97/100**，GMP 无记忆 DP **0/100**。
- 指标：总成功率。另外用 `analyze_push_cube.py` 看逐推行为：末 3 推的落点误差、落在 ±5 cm 内的比例、失误后调速方向是否正确，以及是否收敛。
- 记忆消融的判据：打乱或清零 gist 后，成功率应掉回 0 附近。

## 2. 评测桥

`benchmarks/memmimic/robotmq_policy_server.py` 通过 robotmq 回答仿真的 `policy_config / policy_inference / policy_reset`，
背后直接挂 `JointInferenceEngine`。每次 replan 时，用仿真渲染的 stride-4 帧重建记忆前缀（`s_0..s_{4c}`）。

- 策略跑在 PPU 上，仿真跑在 CPU + OSMesa 上，**本机就能跑完整套评测**
- `action_execution_horizon=16` 与 `+task.render_image_indices=[-13,-9,-5,-1]` 配合，保证每次请求正好追加一个 latent

## 3. 怎么跑

```bash
cd /mnt/cpfs/workspace/OpenWAM
# <ckpt_dir> = 含 config.yaml / checkpoint_step_*.safetensors / normalization_stats.npy 的 training/ 目录
bash benchmarks/memmimic/run_push_cube_eval.sh <ckpt_dir> <run_name> [episodes=100] [env_num=6]
grep "Success rate" /mnt/cpfs/workspace/memory-openwam/outputs/eval/<run_name>/rollout.log
python benchmarks/memmimic/analyze_push_cube.py ...     # 逐推分析

# 桥自检：用训练 episode 回放。过拟合的 ckpt 必须能复现示教（y MAE ≈ 5 mm），否则先怀疑桥有问题
python benchmarks/memmimic/replay_check.py --ckpt-dir <ckpt_dir> --episodes 0 250
```

# 记忆是否起作用（离线，约 5 min）：在训练 episode 上把历史换成摩擦相反的 episode，看预测推速是否跟着走
python benchmarks/memmimic/memory_swap_probe.py --ckpt-dir <ckpt_dir> --ckpt-name <ckpt>   # 末行 slope：1 = 完全跟历史
# rollout 失败时，把 rollout 的历史原样重放进模型
python /mnt/cpfs/workspace/memory-openwam/scripts/rollout_history_probe.py --ckpt-dir ... --ckpt-name ... --rollout <eval>/rollout/episode_data.zarr --episodes 30 7
```

# 对照专家的二分规则审计（在策略自己的历史下，每推的方向 / 步长 / 档位）
python /mnt/cpfs/workspace/memory-openwam/scripts/binary_search_audit.py <eval>/rollout/episode_data.zarr [...]
# 逐推与同摩擦示教对比 + 按摩擦段成功率
python /mnt/cpfs/workspace/memory-openwam/scripts/compare_feedback.py <run_100ep> [...]
```

专家规则（`mujoco-env/env/modules/tasks/push_cube.py`）：15 档推速 0.247–0.435；第 1 推第 7 档；之后 ±4、±2、±1 档，方向朝上一推落点偏的一侧；
落点离目标 < 2 cm 或第 4 推之后保持不变。**注意**：这条路径是按真实摩擦预先算好的，专家并不看落点在线纠错。

```bash
注意：rollout zarr 里的相机只存渲染出来的帧，`camera[j]` 对应控制步 `4(j+1)`，不是逐步存的。

```bash
调试：`SERVER_ARGS="--dump-dir <dir>"` 会存下 episode 0–2 前 12 个请求的输入和输出（历史画面、当前帧、proprio、c、预测动作）；
`memory-openwam/scripts/dump_vs_data.py <dump> <ckpt_dir> <ckpt>` 拿它和训练数据同一时刻对比，并交换画面 / proprio 重算。

**2026-09-25 之前的评测结果都受动作 bf16 量化影响**（见 03 "动作数值精度"），修复后的结果带 `_fp32` 后缀。

**评测协议注意**：GMP push_cube 默认开着动作平滑 `smoothen_action_weight: 0.2`（`mujoco-env/config/task/push_cube.yaml`），会把推速峰值削低 0.25–0.75 档。
GMP 的 97/100 也是在这个设置下测的，**我们保持不变**，不在服务器里反向抵消。

评测端降噪：`SERVER_ARGS="--action-samples K"`，每个请求采样 K 次取平均（推理时间 ×K）。
本机评测会通过 `flock /tmp/memory_openwam_push_cube_eval.lock` 排队，多个 watcher 同时触发也会依次跑。

**DLC 评测入口（两个会话共用）**：`jobs/eval_push_cube_dlc.sh`，接口 `EVAL_CKPT_DIR / EVAL_CKPT_NAME / EVAL_RUN / EVAL_EPISODES / EVAL_START_SEED / SERVER_ARGS`，
OSMesa 走 `LD_LIBRARY_PATH=tools/osmesa-libs`（PyOpenGL 直接 dlopen，可用）。逐 ckpt 单 pod 评测：`jobs/submit_dlc_eval.sh` + 新版 `jobs/wait_and_eval.sh`（分叉会话）；
最终 ckpt 4 分片快速评测：`jobs/mo_eval_shards.sh` + `jobs/mo_eval_after_train.sh`（原会话），结果 `eval_collect.py <run>_100ep_final`。

**DLC 分片评测（2026-09-25 起，主力；下面的 eval_submit.sh / eval_after_train.sh 是旧接口，已被 mo_* 取代）**：本机只有一张 PPU、评测要排队，所以每个 100 集评测拆成 4 个 1 卡 DLC job（每片 25 集，
种子 10005 起顺延，和原协议逐集一致），约 40 分钟出结果。
- `jobs/eval_submit.sh <run> <ckpt_dir> <ckpt_name> [shards=4] [total=100]`（`SERVER_ARGS` 透传）；分片输出 `outputs/eval/<run>_s<i>/`，完成标记 `EVAL_DONE`
- `jobs/eval_collect.py <run>` 汇总；`jobs/eval_after_train.sh <RUN_ID>` = 等 TRAIN_DONE → 提交分片 → 等齐 → 汇总
- 预检（2026-09-25，`dlc19elhjerd8285`，gate0 3 集）：通过，1/3，含模型加载约 7 分钟
- pod 镜像里没有 OSMesa：入口 `jobs/eval_push_cube_dlc.sh` 把 CPFS 上打包的 `/mnt/cpfs/workspace/tools/osmesa-libs`（libOSMesa + LLVM 等依赖）注册进 ldconfig

评测时的记忆消融：`SERVER_ARGS="--memory-ablation anchor_only|shuffle|zero_actions"`
（只留 anchor、打乱历史块的顺序、把动作历史清零）。gate0 的两组消融用的是 `memory-openwam/jobs/eval_gate0_ablations.sh`。

环境变量：`CKPT_NAME`、`PORT`、`DEVICE`、`START_SEED`、`OUT_ROOT`、`SERVER_ARGS`、`POLICY_INFERENCE_TIMEOUT_S`、`MEMORY_INFERENCE`。
**2026-09-27 起默认 `MEMORY_INFERENCE=auto`**（流式推理已合并进主分支，见 [07](07-streaming-inference.md) §10）：没有动作历史、没有消融的 ckpt 自动走流式 KV 路径，100 集约 35 min（原路径约 2.1 h）；带动作历史（D16 / F-noise / K2n）和 `--memory-ablation` 的评测自动退回原路径，数值和以前完全一样。每个评测目录里多一个 `timing.jsonl`（逐请求耗时）。
100 集在本机原路径约需 2 h。

### 在 DLC 上并行评测（2026-09-25 起默认）

本机一次只能跑一个评测（约 2 h / 100 集），所以评测改到 DLC：每个评测一个 1 PPU + 16 CPU 的 pod（`jobs/eval-push-cube-1ppu.yaml`），
入口 `jobs/eval_push_cube_dlc.sh`。训练镜像里没有 OSMesa，本机的 `libOSMesa.so.8` 及其依赖（含 libLLVM）已打包到
`/mnt/cpfs/workspace/tools/osmesa-libs`，入口脚本会加进 `LD_LIBRARY_PATH`（PyOpenGL 直接 `dlopen("libOSMesa.so")`）。2 集冒烟约 6 分钟。

```bash
cd /mnt/cpfs/workspace/memory-openwam/jobs
bash submit_dlc_eval.sh <ckpt_dir> checkpoint_step_N.safetensors <eval_run> [episodes=100] [start_seed=10005] [server_args]   # 打印 job id
bash watch_dlc_evals.sh <jobs_file>          # 每行 "<eval_run> <job_id>"，出一个结果写一行 "<eval_run> eval: ..."
nohup setsid bash wait_and_eval.sh <run> > wait_and_eval_dlc_<run>.log 2>&1 &   # 训完后把保留的每个 ckpt 都提交评测
```

结果照旧写在 `outputs/eval/<eval_run>/rollout.log`。**以后每条线都扫多个 ckpt，不只测最后一个。**

## 4. 坑

1. GMP 的 rot6d 取 R 的前两**行**，OpenWAM 取前两**列**；服务器里做了双向换算。
2. mujoco-env 的 hydra 是 struct 模式，新键要写成 `+task.xxx`。
3. 仿真默认只渲染每个 chunk 的最后一帧，要加 `+task.render_image_indices=[-13,-9,-5,-1]`。
4. 并行 agent 的请求超时原本硬编码为 5 s，已改为读 `POLICY_INFERENCE_TIMEOUT_S`（GMP 仓库本地改动）。
5. conda env 里硬编码了旧前缀，需要软链 `/mnt/cpfs/PeterX -> /mnt/cpfs/workspace`（launcher 会自动补）。
6. 部署 normalizer 要求 npy 里有 `memmimic_pose10` 和 `memmimic_pose10_state` 两个 key，并且 config 里写 `action_mode: memmimic_pose10`。老 ckpt 需要手工补上。
7. **增量 + 动作历史**的 ckpt（F / F-noise / G / H / J / K / K2n，即 `action_repr=delta` 且 `memory.action_history=true`）评测**必须**加
   `SERVER_ARGS='--history-fixed-dims 0=0.1,2=0.365,9=0.08'`。原因：增量模型的动作历史用 state 统计量归一化，state 里 x / z / 夹爪的范围只有亚毫米，
   服务器把模型原始输出写进历史时，夹爪 ±2 mm 的抖动会被裁成 ±1（训练时这一维恒为 0.363）；F 重放误差 own 4.15 mm → 修后 1.02 mm（2026-09-26，见 01"动作历史偏移测试"）。
   默认关；绝对动作 + 动作历史（D / D16 / acthist，用 action 统计量）和不带动作历史的线（gist8_v1 / gate0 / nomem / E / E12 / cont*）不受影响。

## 5. 结果

> **2026-09-26 清理（用户批准）**：24 组 24 小时前的评测（gate0 / acthist / crit5 / crit10 / gist8_v1 / nomem 及其 anchor_only、shuffle、seed20005 等变体，外加几个 smoke/debug）删掉了原始 rollout `rollout/episode_data.zarr`（约 55 GiB）；`rollout.log`、`policy_server.log`、配置和视频都在，成功率见下表。依赖 zarr 的分析脚本（`analyze_push_cube.py`、`binary_search_audit.py`、`rollout_history_probe.py`）对这些 run 需要重跑评测。清单：`memory-openwam/logs/cleanup_20260926/mow_eval_zarr.txt`。

### 5.1 成功率汇总（2026-09-27 03:40 UTC，会话 2bd51ed9）

全部 100 集、种子 10005 起（另注的除外）。同一 ckpt 重复评测相差 5–8 个点属正常，**10 个点以内不下结论**。
参照：GMP gated **97**，GMP 无记忆 DP **0**。"累计 epoch"是从 foundation 算起的总训练量；接着训的线中途学习率会重新拉高，要看退火后的点。

**① 主线：记忆 + 动作表示 + 训练量**

| 配方 | run | 累计 epoch | 成功率 |
| --- | --- | --- | --- |
| 门初值 −4（门没打开） | `push_cube_gist8_v1` | 3 | 0 |
| 门初值 0，绝对动作 | gate0 | 8 | **29–30**（换种子 27）；ckpt 扫描 step 5000 / 6000 / 7000 / 8000 = 4 / 15 / 13 / 24 |
| + 多训（绝对） | cont8ep | 16 | step 1000 / 2000 / 2144 = 22 / 41 / **49** |
| + 再多训（绝对） | cont16ep | 24 | step 1000 = 16；之后的 ckpt 被 ENOSPC 写坏，没有结果 |
| 从 49% 起低学习率（绝对） | cont8ep-lowlr | 16 + 1 | step 250 = 43；已停（把卡让给无记忆对照） |
| + 增量动作 | E | 12 | **43–46** |
| + 增量、关记忆增强 | L | 12 | 44 |
| **+ 增量 + 多训** | **E12** | **20** | step 500 / 1000 / 1500 / 2000 = 3 / 0 / 28 / 23；**step 3000 = 93，终点 3216 = 85** |
| 增量，从 49% 的模型起 | cont8ep-delta | 16 + 6 | step 1500（未退火完）= 64；之后的 ckpt 被写坏 |
| **增量，从 foundation 一次训 16 epoch** | **N** | 16 | step 1000 / 2000 / 3000 / **4000** = 0 / 11 / 24 / **81**，**终 4288 = 84**（4 分片，流式推理，17:54 UTC）；同一 ckpt 原路径单次评测 86（18:19 UTC） |

**② 功劳在记忆**

| 对照 | 成功率 | 对应的有记忆模型 |
| --- | --- | --- |
| 无记忆，绝对，8 epoch（`push_cube_nomem_8ep`） | 1 | gate0 29–30 |
| **无记忆，E12 同配方**（增量、再训 12 epoch，`push_cube_nomem_delta_fp32_ft12ep`） | step 500 / 1000 / 1500 / 2000 / 2500 / 3000 = 3 / 0 / 0 / 0 / 0 / 0，**终点 1**（4 分片合计 1/100） | E12 85–93 |
| E12 终点，评测时只留首帧（anchor_only） | **0** | 85 |
| E12 终点，评测时打乱历史顺序（shuffle） | **0** | 85 |
| gate0，只留首帧 / 打乱顺序 | 8 / 1 | 29 |

**③ 动作历史**（带 † 的是加了部署端修复 `--history-fixed-dims` 的评测）

| 配方 | run | 成功率 |
| --- | --- | --- |
| 绝对 + 动作历史，从 foundation 8 epoch | acthist_8ep | 20（ckpt 扫描 0 / 7 / 8 / 16 / 20） |
| 绝对 + 动作历史，gate0 再训 4 epoch | D | 24–31（≈ gate0） |
| 绝对 + 动作历史，gate0 再训 16 epoch | D16 | step 500 / 1000 / 1500 / 2000 / 2500 / 3000 / 3500 = 7 / 5 / 14 / 21 / 24 / 26 / 45 / 56 / **终 4288 = 51**（19:47 UTC） → 绝对动作线的天花板，和 cont8ep（无动作历史）49 持平 |
| 增量 + 动作历史，gate0 再训 4 epoch | F | 未修复 11–19；**修复后 57†**（同种子 E 43） |
| F + 关记忆增强 | J | 11（未修复） |
| 增量 + 动作历史 + 历史扰动，gate0 再训 8 epoch | F-noise | step 500 / 1000 / 1500 / 2000 / 终 2144 = 2† / 17† / 53† / 70† / **77†** |
| F-noise 配方，**历史槽画面换成首帧**（只留动作历史，实验 B） | B `push_cube_gate0_delta_acthist_hnoise_blindvid_fp32_ft8ep` | step 500 / 1000 / 1500 / 2000 = 3† / 3† / 2† / 8†；**终 2144 = 9†**（4 分片 `_final_histfix_s0–3` = 2 / 3 / 3 / 1，01:40 UTC；同 ckpt 单次 100 集 = 11†，04:00 UTC；训完 00:51 UTC）→ 落在"个位数"判据：只靠动作历史扛不起任务（同配方带画面的 F-noise 77†，无记忆 1）；全部评完；判据：≥ 60 历史路径能单独扛起，个位数不够 / 有偏（见 01 §3） |
| N + 动作历史 + 历史扰动 | K2n | step 500 / 1000 / 1500 / 2000 / 2500 / 3000 / 3500 = 1† / 0† / 5† / 2† / 6† / 6† / **15†**；step 4000 = **27†**（本会话边训边评，18:33 UTC）；**终 4288 = 34†**（4 分片 `_final_histfix_s0–3` = 6 / 10 / 9 / 9，18:19 UTC）；**同终点的 N 是 84** → 从 foundation 起带动作历史差 50 个点（诊断见 01）；step 4000 = 27†（单次跑满），历史置零（`zero_actions`）**1/100**（18:23 UTC）→ K2n 主要靠动作历史；偏移测试（动作历史会话，step 4288）：读历史推速的斜率 **0.29 ± 0.05**（D、F ≈ 0），但对历史形状很敏感（上一推 +2 档整段预测变 9.1 mm，换种子 2.5 mm）；历史按仿真平滑后记（`--history-smooth 0.2`）终点 **38/100**（6 / 12 / 12 / 8；未平滑 34）→ **平滑不是主因**；训练 episode 上用自己的历史重放也复现不出推快（动作历史会话）。**终点其实不是"系统性推快"**（那是 step 3500 的现象）：按落点模型 L = −0.508 + 0.0539 v²/μ（残差 1.1 cm）算每推的理想推速，K2n 终点第 3–6 推推速误差均值 −0.2 ~ +0.5 档（N +0.1 ~ +0.25），但**离散 ±1.3–1.5 档（N ±0.5–0.8）**；±5 cm 容差约等于 ±1 档 → 落点在容差内的比例 K2n 约 0.5、N 约 0.92。第 2 推的大步（±4 档）两者一样（K2n +3.7 / −3.7，N +3.8 / −3.3），第 3 推的细调 K2n 做不好：第 2 推落短之后只加 +0.5 档（N +1.5，专家 +2）→ **K2n 的问题是二分查找后段收敛不了，不是整体偏快**。zero_actions（step 4000）逐推：第 1–2 推与完整历史几乎一样（推速误差 +0.45 / +0.24 档），第 3 推起离散从 ±1.6–1.7 涨到 **±3.0–3.6 档**（≈ 完全没信息）→ 闭环里 K2n 第 3 推起的推速只靠动作历史，与探针 A 一致（第 2 推跟画面、第 3 推起跟动作历史） |

**④ 没有帮助的改动**

| 改动 | 成功率 |
| --- | --- |
| 推的步 loss ×5（crit5；bf16 / 修复后重评） | 26 / 24；float32 训练版 C 19–21 |
| 推的步 ×10 + `lambda_action=2` | 23 |
| 关记忆增强（绝对，I） | 29 |
| 修复动作 bf16 量化（gate0 重评） | 29 → 30 |

**⑤ 推理（Phase 2，见 [07](07-streaming-inference.md)）**

| 配置 | 成功率 | 备注 |
| --- | --- | --- |
| E12 终点，原路径（`_r2`） | 85 | 100 集约 2.1 h |
| E12 终点，流式推理 `--memory-inference streaming` | 84 | 逐集成败一致 89/100；100 集 35 min |

**读法**

- 起作用的是**增量动作**和**足够的训练量**（完整退火）：各自 +13–19 个点，叠在一起（E12）到 85–93%，超过 70% 的目标，接近 GMP 的 97。
- **功劳在记忆**：同配方无记忆 1%，评测时去掉或打乱记忆 0%。
- 接着训时学习率重新拉高，中途的 ckpt 会大跌（E12 step 1000 是 0%，cont8ep step 1000 是 22%）；N / K2n / D16 / F-noise 现在的低分都在这个阶段，**要等退火后再下结论**。
- 动作历史：之前"有害"的结论来自部署端的历史归一化 bug；修复后 F 57 高于同种子的 E 43（差 14 个点，超过噪声），可能有帮助，要看 F-noise / K2n 训完。

### 5.2 逐次记录

> **2026-09-27 清理（用户规则：评测完的 rollout 数据可删）**：评测完成超过 6 小时的 48 组 rollout zarr（约 123 GB）列在 `memory-openwam/logs/cleanup_20260927/zarr_candidates.txt`，删除脚本 `jobs/cleanup_eval_zarr_20260927.sh`（保留 E12 step 3000 / 3216 `_r2` 两组头条 rollout）——auto 模式拦下了 `rm -rf`，**等用户执行**。执行后依赖 zarr 的分析脚本对这些 run 要重跑评测（现在流式 35 min / 100 集）。

最新的在最上面。

| 日期 | ckpt | 集数 | 成功率 | 备注 |
| --- | --- | --- | --- | --- |
| 2026-09-28 | **实验 B 终点 2144 `_final_histfix_s{0..3}`**（历史槽画面换首帧、只留动作历史；带 `--history-fixed-dims`；总指挥会话汇总 01:40 UTC） | 4 × 25 | **9/100†**（2 / 3 / 3 / 1） | 同配方带画面记忆的 F-noise 77†、只有画面的 E12 / N 84–93、无记忆 1。**只靠动作历史这条路扛不起 push_cube**（实测）；与实验 A（F-noise 对历史不敏感、对画面迁移率 1.36）合起来：接力模型不看历史是合理的，历史在这个模型/配方下信息不够。保留：B 从已依赖画面的 gate0 起步只再训 8 ep，K2n 从零起步第 3 推后只靠历史也到过 34，所以"历史路径上限"随起点和训练量变，9 不是绝对上限（推测）。step 1500 / 2000 / 2144 单次在评 |
| 2026-09-27 | **实验 B `push_cube_gate0_delta_acthist_hnoise_blindvid_fp32_ft8ep`**（F-noise 配方 + `memory.history_video_blind`：历史槽画面 latent 换成首帧，槽 / 时间 / 动作历史不变；训练 `dlccherukfx3k89a`，16 PPU，2144 步） | 100（终点 4 × 25） | **在跑** | 边训边评 `eval_new_ckpts.sh`（每个 ckpt 单 job 100 集，种子 10005 起），终点 `mo_eval_after_train.sh` 4 分片 `…_100ep_final_histfix_s{0..3}`；两者都带 `SERVER_ARGS="--history-fixed-dims 0=0.1,2=0.365,9=0.08"`。开关在 ckpt 的 config 里，服务器不用加参数。对照 F-noise 77†。边训边评 PID **2353570**（`jobs/wait_and_eval_dlc_live_push_cube_gate0_delta_acthist_hnoise_blindvid_fp32_ft8ep.log`，提交记录 `jobs/evaljobs_live_push_cube_gate0_delta_acthist_hnoise_blindvid_fp32_ft8ep.txt`），终点 4 分片 PID **2353571**（`jobs/wait_and_eval_final_shards_push_cube_gate0_delta_acthist_hnoise_blindvid_fp32_ft8ep.log`，run 名 `push_cube_gate0_delta_acthist_hnoise_blindvid_fp32_ft8ep_100ep_final_histfix_s{0..3}`）；19:20 UTC 用 setsid 起，`/proc/<pid>/environ` 核实带 `SERVER_ARGS`（终点那个另有 `EVAL_TAG=_histfix`）。终点的单 job 100 集也会被边训边评提交一次，等于同一 ckpt 评两遍（和 K2n 一样）。训练 19:19 UTC 出第 1 步、约 18–20 s/步，预计 2026-09-28 06:30–07:30 UTC 训完 |
| 2026-09-27 | **K2n 终点 4288 `_final_histfix_s{0..3}`**（带 `--history-fixed-dims`；总指挥会话汇总，18:19 UTC）；同时出的还有 **N step 4288 原路径单次评测**、**D16 step 4000** | 4 × 25；100；100 | **K2n 终 = 34/100†**（6 / 10 / 9 / 9）；**N 4288 原路径 = 86**（流式 4 分片 84，两条路径一致）；**D16 step 4000 = 56** | K2n 与同终点的 N（84）差 50 个点、与 gate0 起的 F-noise（77†）差 43 个点。~~学偏 = 推快 2 档、冲过目标~~ → 提点2 终点分析（19:05 UTC）：**"推快 2 档"只是 step 3500 的现象，终点第 3–6 推的均值误差只有 −0.2 到 +0.5 档；差别在离散度（K2n ±1.3–1.5 档，N ±0.5–0.8）和第 3 推的细调（第 2 推落短后 K2n 只加 0.5 档，N 加 1.5，专家加 2）**；history-smooth 0.2 终点 38（6/12/12/8）与 34 差在噪声内，平滑假设不成立（实测，详见 01 §3 K2n 段）。**zero_actions 诊断 4 分片 = 1/100†**（0 / 0 / 1 / 0，18:24 UTC）：清零历史直接崩，和 F-noise 清零只掉 4 个点（77 → 73）相反 → K2n 的 34 全靠动作历史撑着，没有学到视觉记忆那条路（实测）；解释（推测）：从 foundation 起带历史训会走"抄历史"的捷径。**K2n step 4000 单次 100 集 = 27†**（18:55 UTC）、**K2n 4288 单次 = 33†**（与 4 分片 34 一致）；**D16 终 4288 = 51**（step 4000 = 56）。三条动作历史线全部收官：F-noise 77† / K2n 34† / D16 51，无一超过不带历史的 E12 85 / N 84 |
| 2026-09-27 | **N `push_cube_delta_fp32_16ep` 与 K2n `push_cube_delta_acthist_hnoise_fp32_16ep` 训完（17:35 UTC，会话 522648 汇总）** | 各 100 | **N step 4000 = 81、终 4288 = 84**（落点误差 0.022 m）；K2n step 3500 = 15†、4000 中途 24/85†、**终 4288 = 34†**（落点误差 0.064 m） | N 第 4–6 推落点误差 0.025 m、推速与摩擦相关 0.99（与 E12 一样）；K2n 也按摩擦调速（相关 0.8），但第 2 推起**系统性推快**：平均推速 0.359 vs N 0.330（约 +2 档），落点 +0.31 m（目标 0.15）。诊断评测：K2n step 4000 `--memory-ablation zero_actions`（训练时 20% 样本整段历史置零，所以在分布内）4 分片 `…_step4000_zeroact_s{0..3}` **1/100**（18:23 UTC；同 ckpt 完整历史 25/90）→ K2n 主要靠动作历史（F-noise 置零 73 vs 77，不靠）。**新假设：仿真端动作平滑造成历史与实际执行对不上**——GMP 评测 `smoothen_action_weight=0.2` 在仿真端把指令平滑后才执行，服务器记进历史的是平滑前的原始指令；而专家示教用 heuristic agent 采集、没有平滑，训练时历史 = 实际推方块的动作。新开关 `--history-smooth 0.2`（服务器照 GMP `ManipulationPolicyParallelAgent` 的公式重放平滑，逐元素与 GMP 参考实现一致）：K2n 终点 `…_final_histfix_smooth_s{0..3}` 在跑（18:21 UTC） |
| 2026-09-27 | **F-noise 终 step 2144，评测时清零动作历史**（`--memory-ablation zero_actions` + `--history-fixed-dims`，总管会话，`dlckg2way172srt5`） | 100 | **73** | 完整动作历史 77（同种子）→ 差 4 个点，在噪声内：**部署时动作历史几乎没被用到**，77 来自训练配方（增量 + 再训 8 ep，可能还有历史扰动/dropout 的正则），不是推理时读历史。与偏移测试（D/F 不看历史推速）一致。要分清"训练时有历史"的作用，需要同 epoch 无历史对照 E8 |
| 2026-09-27 | **F-noise `push_cube_gate0_delta_acthist_hnoise_fp32_ft8ep`**（gate0 起，增量 + 动作历史 + 历史扰动，再训 8 epoch；带 `--history-fixed-dims`，服务器日志核实；本会话边训边评）step 500 / 1000 / 1500 / 2000 / 终 2144 | 各 100 | **2 / 17 / 53 / 70 / 77** | 终点 08:55 UTC 跑满。和 E12 同阶段（3 / 0 / 28）比，学习率重启的低谷之后回升得更早；要看终点才知道动作历史是否在 E12 之上 |
| 2026-09-27 | **D16 `push_cube_gate0_acthist_fp32_ft16ep`**（gate0 起，绝对动作 + 动作历史，再训 16 epoch；本会话边训边评）step 500 → 3500（每 500 步） | 各 100 | **7 / 5 / 14 / 21 / 24 / 26 / 45**；step 4000 **56**；**终 4288 = 51** | 退火段回升，终点 19:47 UTC 跑满。绝对动作的同类：cont8ep（无动作历史、再训 8 epoch）49 |
| 2026-09-27 | **N / K2n / F-noise / D16 的 step 1000**（DLC，边训边评，会话 522648 等提交；汇总见 §5.1） | 各 100 | **0 / 0 / 17 / 5** | 服务器日志核实：K2n、F-noise 带 `--history-fixed-dims`，N、D16 不带（没有动作历史 / 绝对动作）。都在学习率高位（N、K2n 从 foundation 起才约 4 epoch），同阶段 E12 为 0–3%，不下结论；step 1500 已在评 |
| 2026-09-27 | **K2n `push_cube_delta_acthist_hnoise_fp32_16ep`**（从 foundation 训 16 epoch：增量 + 动作历史 + 历史扰动；边训边评带 `--history-fixed-dims`，服务器日志已核实）step 500 | 100 | **1/100** | 从 foundation 起才训约 2 epoch（学习率还在高位；gate0 训满 8 epoch 也才 29%），不说明问题；step 1000 在评（01:17 UTC）；共 4288 步，预计 2026-09-27 18:30 UTC 训完 |
| 2026-09-26 | **F `push_cube_gate0_delta_acthist_fp32_ft4ep` step 1072 + `--history-fixed-dims 0=0.1,2=0.365,9=0.08`**（DLC 4 分片，权重从 OSS 拉，会话 ccf52b11） | 100 | **57** | 分片 12 / 15 / 14 / 16；同种子同分片：同一 ckpt 不加开关 11（2 / 3 / 4 / 2）、E 43（7 / 13 / 14 / 9）→ F 的低分是部署端历史归一化 bug，不是动作历史本身有害；见 01"动作历史偏移测试" |
| 2026-09-26 | **E12 step 3216，流式推理 `--memory-inference streaming`**（本机，worktree `OpenWAM-stream`，见 [07](07-streaming-inference.md)） | 100 | **84** | 原路径 `_r2` 同 ckpt 同种子 85；逐集一致 89/100；100 集 35 min（原路径约 2.1 h） |
| 2026-09-27 | **nomem_delta `push_cube_nomem_delta_fp32_ft12ep`**（E12 的无记忆对照：增量、从 nomem_8ep 起再训 12 epoch；本会话边训边评）step 500 / 1000 / 1500 / 2000 / 2500 | 各 100 | **3 / 0 / 0 / 0 / 0**；**终 3216：1/100**（4 分片，00:49 UTC，会话 522648；提点1 单 pod 复核也是 1/100） | step 3000 **0/100**（01:00 UTC）；E12 同阶段 3 / 0 / 28 / 23 / —，终点 85–93 → **没有记忆，同样的训练量也推不中**。行为核对（step 2500 vs E12 终，会话 522648，00:50 UTC）：对照第 1 推速度 0.349 ± 0.074（E12 0.330 ± 0.002，专家恒为第 7 档），第 5 推速度与摩擦的相关 −0.26（E12 **0.987**），第 4–6 推落点误差 0.28 m（E12 0.02 m）→ 部署链路正常（推速都在专家范围内），只是不知道自己推到第几次、上次落在哪，没法按摩擦调速 |
| 2026-09-26 | **cont8ep-lowlr** step 250（从 cont8ep 49% 起、峰值学习率约 1/5、接着训约 1 epoch；训练 22:10 UTC 停掉，本会话） | 100 | **43/100** | 起点 49%，在评测噪声内；对比满学习率重启：E12 step 500 3%、cont16ep step 1000 16% → **低学习率接着训基本不掉点**。以后从已训好的模型接着训，优先用低学习率 |
| 2026-09-26 | **E12 终 step 3216，评测时打乱历史顺序**（`--memory-ablation shuffle`，本会话，22:02 UTC 跑满） | 100 | **0/100** | 历史帧都在、只是顺序乱了也归零 → 模型读的是历史的时间结构，不是"有没有历史帧" |
| 2026-09-26 | **E12 终 step 3216，评测时只留 anchor**（`--memory-ablation anchor_only`，本会话） | 100 | **0/100** | 有完整记忆时 86–94%（中途数）→ **拿掉历史直接归零，成功完全依赖记忆**；shuffle 消融在跑 |
| 2026-09-26 | **E12 重跑 `_r2`**（会话 9d17b55d 提交；21:42 UTC 跑满 100 集，会话 522648 记录）：step 1500 / 2000 / 3000 / 3216 | 100 × 4 | **28/100 / 23/100 / 93/100 / 85/100** | **70% 目标达成**（最终 ckpt 85%，最好 ckpt 93%）。与第一轮一致：学习率重启低谷后，退火段大涨；step 2500 的 ckpt 被 ENOSPC 写坏，不评 |
| 2026-09-26 | **cont8ep-delta** step 1500（本会话；该 run 还没退火完；21:42 UTC 跑满） | 100 | **64/100** | 最终 ckpt 被写坏，要重跑 |
| 2026-09-26 | **cont16ep** step 1000（接着训约 3.7 epoch，学习率重启低谷；本会话） | 100 | **16** | 1500 / 2000 / 2144 被 ENOSPC 写坏，最终结果缺失 |
| 2026-09-26 | **E12 `push_cube_gate0_delta_fp32_ft12ep`** step 3000 / 3216（第一轮，ENOSPC 中断前的中途数） | 66 / 42 | **62/66 / 36/42** | 同样种子上 E 27/66、cont8ep 29/66 → 不是种子偏易；`_r2` 重跑中；中途 ckpt step 500 3%、1000 0%、1500 19/72。见 01 |
| 2026-09-26 | 评测噪声核对：同一 ckpt、同样种子评两次，逐集对比 | 100 | — | E 46 vs 43（逐集一致 67%）；D 30 vs 24（82%）；F 19 vs 11（86%）→ 10 个点以内不下结论 |
| 2026-09-24 | 换记忆诊断（训练 ep，48 次） | — | — | v1 1605 跟随斜率 0.57；gate0 4000 为 0.91；结果在 `memory-openwam/outputs/probe/` |
| 2026-09-24 | `push_cube_nomem_8ep` step 8560 | 100 | **1/100** | 首推误差 0.340 m；末 3 推误差 0.214 m，16% 落在 ±5 cm 内；低摩擦时总是推过头（落点 +0.7 m 左右）且不纠正；本机 26 min |
| 2026-09-26 | **cont8ep 最终 step 2144**（接着训 8 epoch 退火完，累计约 16 epoch；DLC，本会话） | 100 | **49** | **目前最好**；绝对动作、配方不变：30 → 41 → 49 |
| 2026-09-26 | **F** 最终 step 1072（DLC，本会话） | 100 | **19** | 另一会话 4 分片得 11；动作历史有害 |
| 2026-09-26 | **cont8ep** step 2000（接着训约 7.5 epoch，累计约 15.5 epoch，学习率已退火；DLC，本会话） | 100 | **41** | **只多训、配方不变（绝对动作）就从 30% 到 41%** → 训练确实不够 |
| 2026-09-26 | **F `push_cube_gate0_delta_acthist_fp32_ft4ep`** step 1000（DLC，本会话） | 100 | **26** | 另一会话评最终 ckpt 得 11 |
| 2026-09-26 | **cont8ep `push_cube_gate0_cont8ep_fp32`** step 1000（接着训约 3.7 epoch，学习率仍高；DLC，本会话） | 100 | **22** | 低于 gate0 的 30%：重启学习率先把模型打乱；最终 ckpt 待评 |
| 2026-09-26 | **E `push_cube_gate0_delta_fp32_ft4ep`** step 1000 / 1072（DLC，本会话） | 各 100 | **37 / 46** | 另一会话 4 分片评最终 ckpt 得 43 → E ≈ 43–46%，第一次明显超过 gate0；step 1000→1072 仍在涨 |
| 2026-09-25 | **C `push_cube_gate0_crit5_fp32_ft4ep`** step 1072（DLC 重评，本会话） | 100 | **21** | 与另一会话合并的 19/100 一致 → 推的步加权 + float32 训练无提升 |
| 2026-09-25 | **D `push_cube_gate0_acthist_fp32_ft4ep`** step 1000 / 1072（DLC，本会话） | 各 100 | **31 / 30** | 同一最终 ckpt、同样种子（10005 起），另一会话 4 分片评测得 24 → 100 集评测本身的波动约 ±6 个百分点；D ≈ gate0 |
| 2026-09-25 | **acthist ckpt 扫描**（DLC，本会话）：step 1000 / 2000 / 3000 / 4000 / 4280(终) | 各 100 | **0 / 7 / 8 / 16 / 20** | 单调上升，训练结束时仍没到顶 |
| 2026-09-25 | **gate0 ckpt 扫描**（DLC，本会话）：step 5000 / 6000 / 7000 / 8000 | 各 100 | **4 / 15 / 13 / 24** | 加上 8560 的 29–30%，到训练结束仍在上升 → 训练不够 |
| 2026-09-25 | **C `push_cube_gate0_crit5_fp32_ft4ep` step 1072**（本机，本会话） | 58/100 后中断 | **10/58 = 17%** | 本机 Ray worker 在约 62 集时异常退出（SYSTEM_ERROR）；step 1000 / 1072 已改到 DLC 各重评 100 集（`dlc10jciyyz10fb8` / `dlc10tc4cqjh6h34`） |
| 2026-09-26 | **L `push_cube_gate0_delta_noaug_fp32_ft4ep` step 1072**（增量 + 关增强） | 100 | **44/100** | 与 E（43）持平；按摩擦段 8/29、8/22、15/28、8/11、5/10 → 记忆增强对结果没有影响 |
| 2026-09-26 | **I `push_cube_gate0_noaug_fp32_ft4ep` step 1072**（绝对 + 关增强） | 100 | **29/100** | 按摩擦段 1/29、5/22、11/28、7/11、5/10；同为 ft4ep 的绝对动作线里最高（C 19 / D 24），但和 gate0 30% 相当，关增强的作用在评测噪声内 |
| 2026-09-26 | **J `push_cube_gate0_delta_acthist_noaug_fp32_ft4ep` step 1072**（增量 + 动作历史 + 关增强） | 100 | **11/100** | 与 F 一样差（按摩擦段恰好也相同，已核对是不同 ckpt、不同轨迹）→ 关增强救不回动作历史 |
| 2026-09-26 | **F `push_cube_gate0_delta_acthist_fp32_ft4ep` step 1072**（增量 + 动作历史） | 100 | **11/100** | 按摩擦段 2/29、0/22、7/28、2/11、0/10；后几推落点误差 8.2 cm（E 是 4.3 cm）→ 动作历史有害 |
| 2026-09-25 | **E `push_cube_gate0_delta_fp32_ft4ep` step 1072**（DLC 4 分片，**增量动作**） | 100 | **43/100** ⬆ | 目前最好。后几推落点误差 3.5–4.8 cm；按摩擦段 8/29、6/22、14/28、7/11、8/10（低摩擦最难）；失败的 57 集里 24 集末 3 推有 2 推进框 |
| 2026-09-25 | **D `push_cube_gate0_acthist_fp32_ft4ep` step 1072**（DLC 4 分片） | 100 | **24/100** | 分片 7/6/7/4；后几推误差仍约 1.0–1.3 档；第 1 推 −0.47 档（平滑） |
| 2026-09-25 | **C `push_cube_gate0_crit5_fp32_ft4ep` step 1072** | 100 | **19/100** | 本机前 58 集 10/58（开发机 OOM 中断）+ DLC 补跑 42 集 9/42；推的步加权没有帮助 |
| 2026-09-25 | **acthist step 4280，修复 bf16 后**（`_fp32`） | 100 | **20/100** | 与修复前相同；后几推误差仍约 0.7–1.0 档 |
| 2026-09-25 | **crit5 step 1072，修复 bf16 后**（`_fp32`） | 100 | **24/100** | 档位审计与 gate0 几乎一样（第 1 推 −0.48 档；后几推误差约 0.8 档） |
| 2026-09-25 | **gate0 step 8560，修复 bf16 后**（`_fp32`） | 100 | **30/100** | 审计：第 1 推 −0.65 档，第 4–6 推落在正确档位 36–45%，误差约 0.8 档 |
| 2026-09-25 | **`push_cube_gate0_crit10_la2_ft4ep` step 1072**（bf16 代码训练和评测） | 100 | **23/100** | 第 1 推只有 12% 落在正确档位（−0.87 档），推的步加权太重反而更偏 |
| 2026-09-25 | 参照：**GMP gated 自己的 rollout** 审计 | 100 | 97/100 | 第 1 推 −0.34 档（平滑削慢），第 4–6 推落在正确档位 71–85%，误差约 0.38 档 |
| 2026-09-25 | **`push_cube_gate0_crit5_ft4ep` step 1072**（bf16 量化下） | 100 | **26/100** | 和 gate0 持平；档位审计几乎不变（第 1 推差 −0.49 档，离档位 0.25 档） |
| 2026-09-25 | gate0 step 8560，**换一批种子**（`START_SEED=20005`） | 100 | **27/100** | 与 seed 10005 的 29/100 一致 → gate0 ≈ 28%，100 集评测的波动约 ±4–5 个百分点 |
| 2026-09-25 | acthist step 4280，**评测时把动作历史清零**（`zero_actions`） | 100 | **8/100** | 20 → 8：模型确实在用动作历史；按摩擦段 0/29、2/22、1/28、5/11、0/10 |
| 2026-09-25 | **`push_cube_acthist_8ep` step 4280** | 100 | **20/100** | 末 3 推误差 0.066 m，49% 落在 ±5 cm 内；按摩擦段 3/29、1/22、9/28、5/11、2/10；纠错斜率 −0.095；对照专家规则的审计与 gate0 类似（方向基本都对，推速平均差 0.5–1 档）；本机 2h17m |
| 2026-09-24 | gate0 step 8560，**评测时只留 anchor**（`--memory-ablation anchor_only`） | 100 | **8/100** | 末 3 推误差 0.149 m，22% 落在 ±5 cm 内；本机 32 min（不编码历史） |
| 2026-09-24 | gate0 step 8560，**评测时打乱历史顺序**（`--memory-ablation shuffle`） | 100 | **1/100** | 末 3 推误差 0.458 m，9% 落在 ±5 cm 内：错乱的历史比没有历史更糟 |
| 2026-09-24 | **`push_cube_gate0_8ep` step 8560** | 100 | **29/100** | 末 3 推误差 0.055 m，57% 落在 ±5 cm 内；按摩擦调速，方向正确；收敛推速平均偏低 0.009（约 2/3 档）；成功率按摩擦段：0.005–0.007 3/29，0.007–0.009 9/22，0.009–0.011 10/28，0.011–0.013 3/11，0.013–0.015 4/10；本机 2h12m |
| 2026-09-23 | `push_cube_gist8_v1` step 1605 | 100 | **0/100** | 末 3 推误差 0.165 m（示教 0.013 m），只有 19% 落在 ±5 cm 内；失误后调速方向正确 63%，但不累积；表现等同无记忆 |
| 2026-09-23 | 同上（replay_check） | ep 0 / 250 | — | y MAE ≈ 5 mm，桥正确；推理 0.5 s（c=1）到 3.9 s（c=36） |
| 2026-09-23 | 同上（smoke） | 2 | 0/2 | 落点忽远忽近，不收敛 |
