# 11 · 跨 episode 的 push_cube：从上一集的失败里学（2026-10-06 起）

用户 2026-10-04 定：RMBench 收尾，主线转向"从失败里学"；10-06 让我"继续往下推进"，按 [01](01-plan-and-decisions.md) §0 提的第一步做。

## 1. 要证明什么

- LIBERO-Recovery 上跨 episode 失败记忆没有收益（[10](10-cross-episode-memory.md)）：失败后的状态在当前画面里就看得到，上一集没带来新信息。
- push_cube 的桌面摩擦力是**隐藏**的，只有推了才知道。单集内记忆已经证明有用（E12 85–93% vs 无记忆 1%）：专家在 15 档推速里二分搜索，记忆里有"上一推推多快、停在哪"。
- 这里问的是：**上一集的经过（包括推过头 / 推不够）能不能让下一集一开始就推对？** 这就是用户推管子"一开始推太猛"的同类问题，信息只存在于跨 reset 的历史里。

## 2. 数据

- **session = 同一摩擦力的两集**。
  - 第 1 集 = 原 MemMimic push_cube 第 i 集（二分搜索，500 集，`/mnt/cpfs/shared/datasets/memmimic/v1/push_cube`）。
  - 第 2 集 = 新生成：GMP 仿真、同一摩擦力、新种子 `100000+i`，**专家已知摩擦力，第一推就用最接近的推速**（不再二分）。改动：`RSS/gated-memory-policy/mujoco-env/env/modules/tasks/push_cube.py` 的 `known_friction` 开关（备份 `/tmp/claude-0/gmp_push_cube.py.bak_20261006`），采集脚本 `scripts/collect_push_cube_sessions.py`（读 JSON 的逐集配置）。
  - 为什么第 2 集的专家要换：原专家每集都从头二分，不会用上一集的信息；模仿它学不到"用上一集"。
- 实测（2 集试跑）：已知摩擦力的专家一次就推对，3 推连续进目标区成功，约 558 步。
- 生成：本机 7 进程，约 9 集/分钟（`data/push_cube_xep/gen/ep2_known_friction/`，日志 `data/push_cube_xep/gen_ep2_known_friction.log`）。
- 合并视图 `data/push_cube_xep/view/`（`scripts/build_push_cube_xep_view.py`）：`episode_<i>` = 原第 i 集，`episode_<1000+i>` = session i 第 2 集，`prior_map.json` 记配对；归一化统计沿用原数据集（= E12 的）。只链接成功的第 2 集。
- latent 缓存 `data/push_cube_xep/latents/`：原 500 集软链到 `cache/push_cube_latents/`，第 2 集用 `scripts/precompute_memmimic_latents.py` 现算。

## 3. 模型与训练

- 代码：worktree `OpenWAM-xep`（分支 `memory-openwam-xep`，跨 episode 的 mask / episode age / 结构化注意力早已实现，见 [10](10-cross-episode-memory.md) §2.1）。新增 `openwam/dataloader/memmimic_xep.py` + `configs/dataloader/memmimic_xep.yaml`：
  - 第 2 集的窗口：记忆 = `[本集 anchor | 第 1 集 anchor + 最后 15 个 latent（约 240 步，正是推对的最后几推） | 本集历史]`，第 1 集 age = 1，复用 `libero_xep.assemble_xep_memory`；
  - 原 500 集照常当单集样本（保住单集内二分搜索的能力）。
- 训练：从 **E12 终点（step 3216，85/100）** 接着训，加 `memory.episode_embed=4`（零初始化）、`memory.structured_attention=true`；E12 配方（增量动作、gate 已训开）不变。入口 `jobs/xep/train_push_cube_xep.sh`。

## 4. 评测设计

- 第 1 集（先验）：新种子另生成的标准二分搜索集（不用训练数据）。
- 第 2 集只给 **3 推预算**（judge `total_trial_num=3`，3 推都要进目标区才成功）：不靠先验几乎不可能（要第一推就猜中 15 档中的一档）。
- 三种条件 × 同一批第 2 集：**给同摩擦力的第 1 集 / 不给 / 给摩擦力差很远的第 1 集**。对照模型：E12 本身（没做跨 episode 训练）。
- 预期（假设）：xep 模型"给同摩擦力"远高于"不给"，"给错的"更差；E12 三种条件都接近"不给"。
- 另外：单集 6 推协议（原 push_cube 评测）上 xep 模型不能比 E12 退步。
- 实现：`OpenWAM-xep/benchmarks/memmimic/robotmq_policy_server.py` 新增 `--prior-map`（env episode → 先验 latent 文件，需 `--memory-inference recompute`），GMP `scripts/rollout_policy_parallel.py` 新增 `episode_config_file`（逐集指定摩擦力）。

## 5. 进展

- 10-06 04:40 UTC 开始生成 500 个第 2 集；04:55 数据加载器、配置、训练入口、评测侧注入写完（未测）。
- 05:15 读取器测试 `[实测]`：第 2 集窗口记忆 = 1（本集 anchor）+ 16（第 1 集 anchor + 末尾 15 个）+ 本集历史，age 标记、流时间轴、第 1 集 latent 与缓存逐位一致；原单集样本不变。第 2 集窗口最多 49 个记忆槽（E12 最多 40）。
- `scripts/precompute_memmimic_latents.py`：已有缓存的集先判断再读帧（之前会把 500 集原始画面全读一遍再跳过，本机 CPU 被采集占满时几乎卡住；备份 `/tmp/claude-0/precompute_memmimic_latents.py.bak_20261006`）。
- 05:40 单卡冒烟 `[实测]`：只含第 2 集的小视图 `data/push_cube_xep/view_smoke`，从 E12 3216 接着训、冻结 DiT、`episode_embed=4` + `structured_attention`，3 步正常（loss 0.005–0.11，峰值 44 GB）。
- 评测侧：`scripts/build_push_cube_xep_eval.py`（60 个评测 session：第 1 集种子 200000+j 标准二分专家，第 2 集种子 300000+j 同摩擦力；"给错的"= 最佳推速差 ≥ 4 档的第 1 集）、`jobs/xep/eval_push_cube_xep.sh`（`COND=matched|none|mismatched`，judge `total_trial_num=3`）。
- 06:10 `[实测]`：500 个第 2 集全部生成，**500/500 成功**（已知摩擦力的专家每集 3 推连续进目标区）；视频转换那步用不着，停掉省 CPU。合并视图 1000 集（500 原 + 500 第 2 集）。
- 06:12 评测链路端到端试跑 `[实测]`（E12、2 个 session、给同摩擦力的第 1 集）：3 推预算生效（每集 3 推后结束），先验注入日志正常；E12 两集都失败（推到 y = −0.13 / 0.08 / −0.14 …，目标 0.15），符合"没做跨 episode 训练就不会用上一集"的预期（2 集，不下结论）。GMP 顶层配置没有 `task.env`，judge 覆盖要写成 `+task.env.judge.total_trial_num=3`。
- 单集回归评测集 `data/push_cube_xep/eval_std/`（原 push_cube 协议：100 集、种子 10005 起、6 推）：`EV=.../eval_std COND=none TRIALS=6`。DLC 入口 `jobs/xep/submit_eval_push_cube_xep.sh <ckpt_dir> <ckpt> <run> <cond>`（1 PPU / 16 核）。
- **10-06 06:35 UTC 中断点（额度用完）**，在跑：本机第 2 集 latent 预计算（198/500，`scripts/precompute_memmimic_latents.py` 写 `data/push_cube_xep/latents/`，完成后出 `manifest.json`）；本机评测用第 1 集生成（42/60，`gen/eval_ep1/`，日志 `gen_eval_ep1.log`）；PPU 上 RMBench B 关掉记忆对照 `dlc17xdloqd7p7i5`。**接着做**：
  1. latent 齐了（有 `manifest.json`）→ 提交训练：`NPPU=16 bash jobs/submit_pai_nppu.sh mo-push-cube-xep-s2-ft4ep "RUN_ID=push_cube_xep_s2_ft4ep NGPU=16 bash /mnt/cpfs/workspace/memory-openwam/jobs/xep/train_push_cube_xep.sh training.num_epochs=4 training.batch_size=2 training.gradient_accumulation_steps=2 training.save_steps=250 training.keep_last_k_ckpts=8" --node <GPU/CPU 整台空闲的节点>`。
  2. 评测第 1 集齐了 → 给 `gen/eval_ep1` 软链两份归一化统计、用同一脚本算 latent 到 `data/push_cube_xep/eval_latents/` → `python3 scripts/build_push_cube_xep_eval.py` → E12 基线三种条件：`jobs/xep/submit_eval_push_cube_xep.sh <E12 dir> checkpoint_step_3216.safetensors E12_3216 matched|none|mismatched`。
  3. 训练出 ckpt 后同样三种条件 + 单集回归（`eval_std`，`TRIALS=6`）。
- 06:53 第 2 集 latent 全部算完（manifest 1000 集）；评测用第 1 集 60/60 成功、latent 算完（`data/push_cube_xep/eval_latents/`），`build_push_cube_xep_eval.py` 出 60 个评测 session（第 1 集最佳推速覆盖 14/15 档）。
- **09:20 UTC 训练提交**：`push_cube_xep_s2_ft2ep`（`dlceb5r7u4dlb8ln`，16 PPU，节点 plook89），从 E12 3216 接着训 **2 epoch**（剩余时间不够 4 epoch），每卡 2 × 累积 2 = 64，每 200 步存一次、keep 8；出一个 ckpt 评一个。
- **09:25 E12 基线评测**（3 推预算，60 个 session）：matched `dlc1ur10ju283vhl`、none `dlc1vb07be52c173`、mismatched `dlc1vkzsp61oj6jb`（1 PPU / 16 核，结果 `outputs/eval_xep_pc/E12_3216/<cond>/`，台账 `jobs/xep/evaljobs_push_cube_xep.txt`）。
- 09:22 训练开跑 `[实测]`：1000 集（500 带上一集），2134 步 × 约 5.0 s/步 ≈ 3 h，预计 12:20 UTC 训完；首步 loss 0.033（video 0.031 / action 0.0015）。
- 自动评测：`jobs/xep/eval_new_ckpts_xep.sh push_cube_xep_s2_ft2ep`（每个新 ckpt 硬链接到 `outputs/push_cube_xep/eval_hold/<run>/`，三种条件各一个 1-PPU pod）；汇总 `scripts/summarize_xep_pc_eval.py`（成功率 + 第一推进目标区比例 + 第一推 |y−0.15|）。
- 坑：GMP rollout 走 ray，ray 默认把相同前缀的日志行合并成 "[repeated 2x across cluster]"，按推统计会少算 → 评测脚本加 `RAY_DEDUP_LOGS=0`（E12 基线三个 pod 已在跑，按推统计偏少，成功率不受影响）。
- **09:58 UTC 中间结果** `[实测，评测未跑完]`：第一推进目标区（|y−0.15|<0.05）/ 第一推平均 |y−0.15|：
  - xep step 200（训了约 20 min）：给同摩擦力的第 1 集 **12/24（50%）/ 0.068 m**；不给 6/32（19%）/ 0.152；给差很远的第 1 集 **0/24 / 0.236**。
  - E12（对照）：给同摩擦力 6% / 0.230；不给 4% / 0.198（3 推全中 3/60 = 5%，已跑完）；给错 14% / 0.183。
  - → xep 模型在用上一集：给对的第一推明显更准，给错的推得更偏；E12 没有这种差别。（第一推统计 E12 因 ray 日志去重偏少，比例仍可参考。）
- **10:20 UTC step 200 完整结果** `[实测，60 个 session]`：3 推全中 matched **4/60** / none 0/60 / mismatched 0/60；第一推进目标区 42% / 13% / 3%。E12 基线 3 推全中 0/60 / 3/60 / 0/60。
  - 逐推拆开（第 k 推进区 / 推短 / 推长）：matched 第 1 推 42% 进区，但第 2、3 推 63% 推短 → 第一推对了以后模型又改速度（还带着单集二分的习惯，`[推测]`）；step 400 第 2 推进区升到 50%。none：第 3 推 42–62% 进区（单集内二分能力还在）。**mismatched：三推都跟着错的先验走（进区 0–14%），不用本集已看到的结果纠正**——训练里只有"上一集摩擦力相同"，模型学成了照抄。
- **第二版数据（10:05 起生成）**：再加 500 个"上一集摩擦力不同"的 session：第 2 集摩擦力取另一集（推速档位差 ≥ 2），专家第一推按上一集的档位推，看到推短 / 推长后在那一侧二分到正确档位（GMP `push_cube.py` 的 `prior_gear`，最多 5 推找到、平均 3.6；生成时 judge 放宽到 8 推）。配置 `data/push_cube_xep/ep2_wrongprior_configs.json`，输出 `gen/ep2_wrong_prior/`。视图 `view_v2/`（`build_push_cube_xep_view.py --with-wrong-prior`：原 500 + 相同摩擦力 500（1000+i）+ 摩擦力不同 500（2000+i））。计划从 v1 终点接着训 1 epoch（`FINETUNE=<v1 ckpt>`），看 mismatched 能否学会"先验错了就纠正"。
- 坑：GMP 多个 ray worker 同时 `zarr.open(mode="a")` 新建根组会撞 `ContainsGroupError`，整个采集退出 → 先手动建根组再起（第一次 7 进程没撞上是运气）。`pkill -f` 的模式不要出现在同一条命令里，否则把自己的 shell 也杀了。
- **v1 逐 checkpoint 结果（3 推预算，60 个 session，实测）**：

  | ckpt | matched 3 推全中 | matched 第一推进区 | none 3 推全中 | mismatched 3 推全中 / 第一推进区 |
  | --- | --- | --- | --- | --- |
  | E12（对照） | 0/60 | 5% | 3/60 | 0/60 / 14% |
  | s200 | 4/60 | 42% | 0/60 | 0/60 / 3% |
  | s400 | 8/60 | 53% | 0/60 | 0/60 / 0% |
  | s600 | 11/60 | 70% | 0/60 | 0/60 / 0% |
  | s800 | 20/60 | 52% | 0/60 | 0/60 / 0% |

- 11:20 第二版数据 500/500 成功（平均 770 步，比同摩擦力的第 2 集长：要纠正）；latent 11:42 齐（manifest 1500）。另提 E12 的 6 推对照（none `dlcc4dqmipbpgbm2`、mismatched `dlccocxe2ie87hib`，run `E12_3216_t6`）。
- **11:45 v2 训练**：`push_cube_xep_v2_wrongprior_ft1ep`（`dlcpq0v7up4524wo`，16 PPU，节点 m18au9k），从 v1 step 1400 接着训 1 epoch，`view_v2`（原 500 + 同摩擦力 500 + 摩擦力不同 500）。自动评测 `SPECS="matched:3 none:6 mismatched:6"`：给错的上一集用 6 推预算（最后 3 推进区算成功）看能不能纠正，none 6 推作单集基线。
- v1 续表（3 推预算，实测）：s1000 matched 22/60（第一推进区 62%）、s1200 26/60（73%）、**s1400 34/60（57%，72%）**；none 0/60、0/60、4/60；mismatched 全 0/60。
- 12:27 v1 训完（2134 步，3 h 05 min）。补交：v1 终点 6 推 none / mismatched（`push_cube_xep_s2_ft2ep_s2134_t6`）；**单集回归**（原 push_cube 协议 100 集、种子 10005 起、6 推、不给上一集，同一评测脚本）`std_v1_s2134` 与 `std_E12_3216`。
- **13:05 UTC 中间结论** `[实测]`：
  - v1 s1600 / s1800 / **s2000** matched 3 推全中 27/60、35/60、**44/60（73%）**，第一推进区 80% / 90% / 97%；E12 同条件 0/60。
  - 6 推预算逐推进区（第 1–6 推）：E12 none 4/22/45/58/57/57（/60，3 推全中→6 推成功 90%）；**E12 mismatched 10/2/9/4/1/0**（注入一个没见过的"上一集"后连二分都乱了：分布外输入）；v1 终点 none 5/5/18/17/23/24（/24–30，单集二分能力还在）；**v1 终点 mismatched 0/0/0/0/0/0（/18）——完全被错的先验锁死，不纠正**；**v2 s200 mismatched 0/6/10/10/9/7（/30）、s400 0/4/4/4/11/6（/18）——开始纠正**（第一推仍按先验，之后逐步进区）。
  - 代价：v2 刚开始 matched 掉了（s200 全中 11/60，v1 s1400 起点 34/60），模型对先验更"犹豫"；看后续 ckpt 能否两头兼顾。
- **v1 终点 step 2134（3 推预算，60 个 session，实测）**：matched **48/60（80%）**、第一推进区 92%；none 2/60；mismatched 0/60（E12：0/60、3/60、0/60）。**主结果：模型能从上一集（同摩擦力）推断出隐藏的摩擦力，下一集一开始就推对。**
- v2 的疑点 `[实测，未跑完]`：matched 第一推进区 s200 55% → s400 53% → s600 22%（36 推）。两类数据里第 2 集第一推都按上一集的档位推，监督一致，按理不该掉；可能是从 v1 中途接着训时学习率重新热身造成的暂时遗忘，或 wrong-prior 集更长（平均 770 步，本集记忆被截断到 40 槽）带来的干扰 `[推测]`。看后续 ckpt。
- **14:25 UTC 6 推预算结果（实测，60 个 session，逐推进区）**：
  - none（单集二分）：E12 成功 **54/60（90%）**；v1 终点 **44/60（73%）**——单集能力有退步；v2 s200 / s400 / s800 都是 26/60（43%）、s600 9/60，s1200 第 4 推进区 25/30（还在跑）。
  - mismatched（给错的上一集，最后 3 推进区算成功）：E12 0/60；**v1 终点 0/60（6 推一推都没进区，被错的先验锁死）**；v2 s200 7/60、s400 11/60；s1000 / s1200 第 4–6 推进区 13–17/30、13–16/≈20（还在跑）→ **v2 学会了"先验错了就纠正"，并随训练变好**。
  - 代价：v2 的 matched（3 推全中）s800 / s1000 / s1200 都是 21/60（35%）、19/60，远低于 v1 终点 48/60；单集二分也比 E12 差。
- **单集回归（原 push_cube 协议：100 集、种子 10005 起、6 推、不给上一集，同一评测脚本，实测）**：E12 **85/100**（与 9 月测的 85 一致，评测脚本可信）；**v1 终点 68/100（−17）**——跨 episode 训练让单集二分能力退步。v2 终点 `std_v2_1795` 在跑。
- 14:50 v2 训完（1795 步，约 3 h）；终点三种条件自动提交（`push_cube_xep_v2_wrongprior_ft1ep_s1795`、`_t6`）。
- **14:45 CPFS 个人配额写满（ENOSPC）**：今天新增约 680 GB（两次训练的 ckpt 463 GB、评测导出 90 GB、生成数据 124 GB）。按"评完删中间 ckpt 和 rollout"规则清理：删 v1 除终点 2134 外全部 ckpt、v2 的 200–1200（共 28 个文件，含 eval_hold 硬链接）；已结束评测的 `rollout/` 导出目录（只留 rollout.log / policy_server.log）。写满期间（约 14:40–14:55）结束的评测可能没写全，收尾时核对。

## 6. 小结（10-06 16:35 UTC，实测；60 个评测 session，种子与训练无重叠）

| 模型 | 给同摩擦力的上一集，3 推全中 | 不给上一集，3 推全中 | 不给上一集，6 推成功（单集二分） | 给摩擦力差很远的上一集，6 推成功 | 原 push_cube 协议 100 集 |
| --- | --- | --- | --- | --- | --- |
| E12（对照，没做跨 episode 训练） | 0/60 | 3/60 | 54/60（90%） | 0/60 | 85/100 |
| **v1**（+ 同摩擦力 session，2 epoch） | **48/60（80%）** | 2/60 | 44/60（73%） | **0/60** | 68/100 |
| **v2**（v1 中途 + 摩擦力不同 session，1 epoch） | 33/60（55%） | — | 32/60（53%） | **27/60（45%）** | 48/100 |

- **能从上一集学到隐藏信息**：v1 给同摩擦力的上一集，第 2 集 3 推全中 80%、第一推进区 92%；不给 / 给错几乎为 0；E12 三种条件都 ≈ 0。这是"失败上下文跨 reset 带来新信息"的第一个干净正例（LIBERO-Recovery 上没有，因为那里失败状态当前画面里就看得到）。
- **只用同摩擦力数据会学成照抄**：v1 给错的上一集时 6 推一推都不进区；E12 被注入陌生的上一集也会乱（10/2/9/4/1/0）。
- **加"先验错了就纠正"的数据能学会纠错**：v2 给错的上一集时第一推照先验推偏，第 3–4 推纠正回来（逐推进区 0/17/30/43/46/44），6 推成功 0 → 45%。
- **代价**：v2 的同摩擦力 3 推成功从 80% 掉到 55%；单集二分能力 v1 / v2 都比 E12 差（6 推 90% → 73% / 53%，原协议 85 → 68 / 48）。`[推测]` 训练量不够（v2 只从 v1 中途接着训 1 epoch）、两类 session 比例、以及原 500 单集样本占比被稀释都可能有关。
- 下一步候选：① 从 E12 起一次性用三类数据（单集 + 同摩擦力 + 摩擦力不同）训足，看能否三项兼顾；② 单集样本加权或保持比例；③ 上一集用"策略自己跑的第 1 集"代替专家第 1 集，接近真实部署。
- 存储（16:55 UTC）：v2 中间 ckpt 1400 / 1600 已删。**v1 终点移 OSS 失败**：ossutil 写 `oss://ali-pai-oss-ppu/PeterX/...` 返回 403 AccessDenied（"bucket acl"），10-04 同一凭据还能写 → 权限可能被改，待用户确认；v1 终点（2134）和 v2 终点（1795）都还在 CPFS，未删除。
