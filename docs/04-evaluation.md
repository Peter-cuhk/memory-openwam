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

环境变量：`CKPT_NAME`、`PORT`、`DEVICE`、`START_SEED`、`OUT_ROOT`、`SERVER_ARGS`、`POLICY_INFERENCE_TIMEOUT_S`。
100 集在本机约需 2 h。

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

## 5. 结果

最新的在最上面。

| 日期 | ckpt | 集数 | 成功率 | 备注 |
| --- | --- | --- | --- | --- |
| 2026-09-26 | **E12 重跑 `_r2`**（本会话，进行中，20:05 UTC 时的中途数）：step 1500 / 2000 / 3000 / 3216 | 各 18 | **4/18 / 3/18 / 18/18 / 15/18** | 与第一轮一致：学习率重启低谷后，退火段大涨；step 2500 的 ckpt 被 ENOSPC 写坏，不评 |
| 2026-09-26 | **cont8ep-delta** step 1500（本会话，进行中；该 run 还没退火完） | 18 | **13/18 = 72%** | 最终 ckpt 被写坏，要重跑 |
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
