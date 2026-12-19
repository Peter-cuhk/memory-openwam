# 09 · LIBERO-Recover：失败上下文 → 恢复（librecov 线）

用户 2026-09-29 定的目标：先不做花哨的方法，训一版最直接的 Memory-OpenWAM——**同一次 rollout 里，0~T 的失败过程写进记忆，
T 之后接人类恢复**，看有没有这段失败上下文会不会影响恢复。只做单 episode 记忆，跨 episode 的是另一个会话（`OpenWAM-xep`）。

## 1. 决策（2026-09-29，用户授权"你帮我决定"）

| 项 | 决定 | 理由 |
| --- | --- | --- |
| 起点 | 官方 `OpenWAM-Alpha-Sim-LIBERO`（step 10690） | 已经会做 LIBERO；个人目录 `/mnt/cpfs/workspace/models/openwam/OpenWAM-Alpha-Sim-LIBERO`（hf-mirror，revision 110b07e4） |
| 表示 | 官方 `native_delta_eef10`（α 槽 0:10，官方 min-max 统计） | 在 v3 LIBERO 数据上复算，10 维的 10/50/90 分位与官方统计差 1e-8（实测）；主分支现在的 libero.py 是另一种表示，不能用 |
| 画面 | 384×320 L 形：agentview 上、wrist 左下、右下黑 | 与官方 LIBERO 配置一致 |
| suite | spatial + object | 只有这两个 suite 的失败录像已下载（`RSS/data/LIBERO_10_LL`） |
| 数据 | 正常示范 + 仅恢复 + 拼接（失败历史 + 恢复） | 每条恢复出现两次（有/无历史），评测时两种输入都是见过的，比较公平；正常示范防止"有历史就进恢复模式"的捷径 |
| 失败段 | 动作 loss 权重 0（`action_step_weight`），纯失败历史的窗口直接跳过 | 失败段动作是别的模型犯错的动作 |
| 切分 | `libero_recovery_pairing/splits.json` 的 balanced 版训练侧 | 没有训练样本的起点或所属失败 rollout 落在测试场景上 |
| 对照 | 同数据同步数的无记忆模型 | 评测三组：无记忆 / 有记忆但从 T 开始 / 有记忆 + 注入 0~T |
| 记忆 | gist 8、`max_latents 64`（最长 37 个 latent，不截断）、`gate_init 0`（push_cube gate0 配方） | |

## 2. 数据（实测）

`/mnt/cpfs/workspace/memory-openwam/data/librecov`（15 GB，`manifest.jsonl` + HDF5 段：JPEG 帧 + 8 维状态 + 7 维动作）。
构建：`OpenWAM-librecov/scripts/build_librecov_data.py`。

| 类型 | spatial | object |
| --- | --- | --- |
| 正常示范（v3 no_noops，与官方权重训练数据同一份） | 432 | 454 |
| 仅恢复（清洗后的 Expert，balanced 训练侧） | 762 | 889 |
| 拼接（接缝：末端 <3 mm 且夹爪开度差 <1 cm） | 349 | 277 |

- 接缝对齐：`LIBERO_10_LL` raw 第 s+1 帧 = `assets_times` 快照 step_s（末端误差中位数 0.4 mm）。
- **拼接的 626 条只来自 44 条不同的失败 rollout**（同一失败状态多次示范 + 切分拿走了一部分），失败历史多样性偏低。
- 训练窗口 27,445 个（正常 6141 / 仅恢复 15323 / 拼接 5981）。
- 记忆 latent 缓存：`memory-openwam/cache/librecov/<episode id>.pt`，4 个 1-PPU DLC 分片各约 13 分钟（`jobs/librecov/cache_latents_dlc.sh`）。

## 3. 代码（worktree `/mnt/cpfs/workspace/OpenWAM-librecov`，分支 `memory-openwam-librecov`，从 0da7014 开，未提交）

- `openwam/dataloader/libero_recovery_memory.py`（type `librecov`，注册在 registry.py）
- `configs/dataloader/librecov.yaml`、`configs/train_librecov.yaml`
- `scripts/build_librecov_data.py`、`scripts/precompute_librecov_latents.py`
- worktree 的 venv 是主仓库的软链接，运行时必须 `export PYTHONPATH=/mnt/cpfs/workspace/OpenWAM-librecov`（否则 import 到主仓库的 openwam）。
- 入口 `jobs/librecov/train_librecov.sh`（`MEMORY=0` 为无记忆对照；每个 run 把改过/新增的文件打包成 `code_snapshot.tgz`）。
- 本机 1 PPU 冒烟（冻结 DiT、长记忆窗口 c≥20）通过：官方权重加载 OK，合并配置只覆盖了 freeze 和 Wan 路径。

## 4. 训练台账

| RUN_ID | job | 记忆 | 提交 | 状态 |
| --- | --- | --- | --- | --- |
| `librecov_mem_gate0_8ep` | `dlc1r0vqbukfbnnt` | 有 | 05:48 UTC | **已停止**（接缝未对齐 latent 边界，见下；输出目录改名 `_aborted_unaligned`） |
| `librecov_nomem_8ep` | `dlc1t8she24xrobw` | 无 | 05:48 UTC | **已停止**（同上） |
| `librecov_mem_gate0_8ep_v2` | `dlc1wustmywmewxi` | 有 | 06:17 UTC | **09-30 00:01 UTC 训完**（每卡 batch 4 × 累积 2，约 9 s/micro-step，6800 micro-step = 3400 优化步；保留 micro 3500–6800 共 8 个权重） |
| `librecov_nomem_8ep_v2` | `dlc01mxaifvu8xxl` | 无 | 06:17 UTC | **09:04 UTC 训完**（3400 步，每卡 batch 8，约 3.1 s/步；权重 500–3400 共 7 个） |

**v1 停掉的原因（2026-09-29 06:00 UTC）**：训练窗口和部署时的重规划都只在第 16 的整数倍步发生，而拼接的接缝 t* 是任意的，
模型几乎见不到"当前帧 = 恢复第一帧、记忆 = 完整失败历史"这个评测时恰好要面对的情形。修法：失败历史从第 `t* mod 16` 帧开始切
（最多丢 15 帧开头的等待帧），接缝落在 latent 边界上；拼接部分的缓存重算（4 片各约 5 分钟）。评测注入历史时做同样的裁剪。
v1 的 manifest 留作 `data/librecov/manifest_unaligned_20260929.jsonl`。另：试 batch 的窗口起点从 560 改成 448（560 只剩 7 个窗口，凑不满一步）。

8 PPU、有效 batch 64、8 epoch（约 3430 步）、lr 5e-5 / video 2.5e-5 / action 5e-5 / memory 1e-3，每 500 步存 ckpt。
输出 `memory-openwam/outputs/librecov/<RUN_ID>/`。

## 5. 评测

**代码**（worktree `benchmarks/librecov/`）：`policy_server.py`（websocket + msgpack，OpenWAM venv，流式记忆 K/V；`observe` 注入历史）、
`eval_client.py`（libero-cpu 环境，OSMesa）。DLC 入口 `jobs/librecov/eval_librecov_dlc.sh`，提交 `jobs/librecov/submit_eval.sh`，
汇总 `jobs/librecov/summarize_eval.py <eval_run>`；输出 `memory-openwam/outputs/eval_librecov/<eval_run>/`。

**协议**：从失败快照直接开始（不扰动物体、不预置夹爪，否则注入的历史和当前场景对不上）；每 16 步重规划、执行 32 步里的前 16 步；
每 4 步取一帧；最多 400 步；每场景 2 个种子。测试场景：balanced 切分 spatial 116（含 50 个 fallback）+ object 40
（`RSS/data/recovery_eval_splits/balanced/`）。注入历史 = 录像第 `(s+1) mod 16` 到第 s 帧、每 4 步一帧（与训练同样的裁剪）。

三组：① 无记忆模型、无历史；② 有记忆模型、无历史（记忆从失败状态起）；③ 有记忆模型、先注入 0~T 的失败录像。

**校准（2026-09-29，实测）**：官方 OpenWAM-Alpha-Sim-LIBERO 经本服务端/客户端在干净 LIBERO 起始状态上（`clean_scenes_from_recovery`，
等 10 步、最多 300 步，每 6 个取 1 个）**26/26**（spatial 14/14，object 12/12），与官方公布一致 → 表示转换与评测链正确。

**基线**：官方权重不经恢复训练、直接从失败状态开始（`official_libero_zeroshot`）。DLC 4 片 06:50 UTC 提交，一直因账号 64 卡上限排队，**08:34 UTC 在排队中被停掉（Stopped，不是本会话停的）**，从未运行；12:55 UTC 改到本机 PPU 重跑。

**已提交的评测**：无记忆 step 3400 ①（`nomem_v2_step3400`，DLC 4 片）；无记忆 step 1500 ①（`nomem_v2_step1500`，本机 PPU 2 对服务端/客户端，`jobs/librecov/eval_local.sh`，不占配额）。

**注入历史这条路已跑通（2026-09-29 07:35 UTC，实测）**：有记忆模型 micro-step 500（≈250 个优化步）本机冒烟，
step_0180 的快照注入 44 帧历史（(180+1) mod 16 = 5 帧被裁，176 步 / 4），接手时 context = 11，落在 latent 边界上，服务端无报错；
带历史的请求约 5 秒一次（160 步约 55 秒）。该权重太早，1–3 条的成败不作任何结论。
注意：`save_steps` 按 micro-step 计，有记忆的 run（batch 4 × 累积 2）每 250 个优化步存一次，共 13 个，保留最近 8 个（每个 24.8 GB）。

**计划扫的权重**：无记忆 step 1500 / 3000 / 终点跑①；有记忆 中点 / 3/4 / 终点跑②③。评完的中间权重按规矩挪 OSS。

**本机评测的坑（2026-09-29 12:55 UTC 修）**：`eval_local.sh` 收尾只杀了子 shell，Python 服务端存活并继续占着端口；下一轮新服务端绑不上端口，
新客户端就会连到旧模型上。已改为 `exec` 启动（PID 即 Python 进程）、启动前检查端口、服务端 `ping` 报出权重路径、客户端
`--expect-ckpt` 核对不符即退出。核实：`nomem_v2_step1500` 的两路服务端加载的正是 step 1500，结果有效；基线第一次本机启动时
被拦下（0 条结果，未污染）后重跑。

## 6. 结果（每场景 2 个种子，最多 400 步，实测）

| 模型 / 组 | 权重 | 总计 | object（80） | spatial（232） |
| --- | --- | --- | --- | --- |
| 无记忆 ① | step 1500 | 50.0%（156/312，CI 44.5–55.5） | 60.0% | 46.6% |
| 无记忆 ① | step 3400（终点） | **55.1%**（172/312，CI 49.6–60.6） | 66.2% | 51.3% |
| 官方权重（未做恢复训练） | step 10690 | **63.1%**（197/312，CI 57.7–68.3） | 65.0% | 62.5% |
| 官方权重，**800 步** | step 10690 | **68.9%**（215/312，CI 63.6–73.8） | 68.8% | 69.0% |

**恢复微调后反而掉 8 个点（400 步口径）——诊断（2026-09-29 16:00 UTC，实测）**：
- 不是动作语义错：单位动作对应的末端位移，LIBERO 示范 1.05/1.21/1.12 cm，Expert 恢复 0.99/1.24/1.14 cm，隔一步生效，拟合优度相当。
- 是**变慢了、被 400 步卡住**：成功所需步数中位数 官方 101 → nomem 1500 为 129 → nomem 3400 为 175；累计成功率曲线官方 250 步就到顶
  （最后 100 步 +0.3 点），nomem 3400 最后 100 步还在 +8.3 点；前 50 步内官方已成功 24%，nomem 只有 9%（容易的场景也要先走一套恢复动作，学的是人类恢复的节奏）。
- 掉分集中在 spatial 的 `top_drawer`（36→21）和 `on_the_ramekin`（41→28，这 48 个是 fallback 场景），object 反而略升。
- 配对：官方成功而 nomem 失败 66 例，反过来 41 例。
- **决定**：之后所有评测上限提到 800 步（结果带步数，400 步口径可以从同一批数据截出）；nomem 3400 与官方基线都按 800 步重跑
  （`nomem_v2_step3400_max800` DLC 4 片、`official_libero_zeroshot_max800` 本机）。

**又一次白跑（2026-09-29 15:51 UTC）**：`nomem_v2_step3400_max800` 的 4 片提交一分钟内全部 Failed——我给本机脚本加 `--expect-ckpt "$CK_DIR/$CK"` 的 sed
同时改了 DLC 脚本，而 DLC 脚本的变量叫 `CKPT_DIR/CKPT_NAME`，`set -u` 下直接退出。已修；以后改 DLC 入口后先在本机用 1 个场景完整跑一遍（`SHARD=0 NUM_SHARDS=156 SEEDS=0 MAX_STEPS=48`）再提交。

**终点三组评测已提交（2026-09-30 00:20 UTC，都按 800 步）**：`nomem_v2_step3400_max800`（①）、`mem_v2_step6800_max800` 的 nohistory（②）和 history（③），各 4 片 DLC。
有记忆的 micro 6800 = 3400 个优化步，与无记忆终点对齐。

**终点评测提前停止（2026-09-30 01:41 UTC，用户指示"现在就停"）**：20 个 `mow-lrc-eval-*` pod 全部 Stopped（原定 02:00 UTC 的 `jobs/xep/stop_lrc_evals_at_0200utc.sh` 到点只会看到已停）。
只评到 spatial，object 一集都没有。部分结果（`jobs/librecov/paired_eval.py`，四组都跑完的 182 个 spatial episode，实测）：

| 组 | ≤800 步 | ≤400 步 |
| --- | --- | --- |
| 官方权重（未做恢复训练） | 70.9% | 63.7% |
| ① 无记忆 step 3400 | 72.0% | 53.8% |
| ② 有记忆 micro 6800，不注入 | 51.6% | 44.5% |
| ③ 有记忆 micro 6800，注入 0~T 失败 | 61.0% | 51.1% |

- ③ vs ②：独赢 24 : 7，p=0.003 → 在这个模型上注入失败历史有用。
- ③ vs ①：10 : 30，p=0.002 → 有记忆模型整体仍明显差于无记忆。
- 中间权重 micro 3500：注入 72.1% vs 不注入 72.6%（201 集，p=1.0），与无记忆持平 → 终点权重相对中点掉分，`[推测]` 后半程过拟合（拼接数据只来自 44 条失败 rollout），未验证。
- ① vs 官方（252 集）：800 步 68.7 vs 69.0（p=1.0），400 步 52.8 vs 63.1（p=0.007）。

## 7. 三组对比（**部分结果**，2026-09-30 02:00 UTC 按用户要求停在北京时间 10 点）

用户经「Memory OpenWAM 跨集问题」会话转达：评测跑到 02:00 UTC 就停、不重提，用已完成的集数出结果。20 个 job 02:00 UTC 被停。
各分片按 spatial→object 的顺序跑，**完成的全是 spatial，object 一条都没有**；下表只统计四组都跑完的同一批 182 个 (scene, seed)，
配对比较（`jobs/librecov/paired_eval.py`），800 步上限，400 步口径由同一批数据截出。

| 组 | ≤800 步 | ≤400 步 |
| --- | --- | --- |
| 官方权重（未做恢复训练） | 70.9% | 63.7% |
| ① 无记忆（3400 步） | 72.0% | 53.8% |
| ② 有记忆终点（micro 6800），不注入历史 | 51.6% | 44.5% |
| ③ 有记忆终点，注入失败历史 | 61.0% | 51.1% |

配对（各自两组都跑完的集合；只一方成功的对数；双侧符号检验）：
- **③ vs ②（终点）**：800 步 61.0 vs 51.6（24 : 7，p=0.003）；400 步 51.1 vs 44.5（20 : 8，p=0.036）。
- **③' vs ②'（中途 micro 3500）**：800 步 72.1 vs 72.6（16 : 17，p=1.0）；400 步 60.2 vs 57.2（25 : 19，p=0.45）。
- ② vs ①：800 步 49.8 vs 67.3（12 : 48，p<0.001）；③ vs ①：61.0 vs 72.0（10 : 30，p=0.002）。
- ① vs 官方：800 步 68.7 vs 69.0（持平）；400 步 52.8 vs 63.1（p=0.007，微调后变慢）。

**实测结论**：
1. 终点权重上，注入失败历史比不注入高约 9 个点（显著）；中途权重上两者没差别。
2. 但有记忆模型的终点整体比无记忆差很多（不注入 −17、注入 −11 个点）；中途权重的有记忆模型与无记忆持平。**有记忆模型训到后半段退化了。**
3. 只做恢复微调（无记忆）在 800 步口径下与官方权重持平，400 步口径下更差（变慢）。

**未验证的解释**（下一步要做对照才能区分）：
- 退化原因候选：(a) 渲染域差——训练里的画面全来自作者的渲染器，评测实时画面来自我们的 OSMesa；模型越依赖记忆里的几十帧，越受影响。
  这同时能解释 ③>②：注入的历史是作者渲染的原始帧（分布内），② 的记忆全是我们渲染的。(b) 失败历史只来自 44 条 rollout，记忆过拟合
  （训练末期两个模型的动作 loss 相近，约 0.009，暂无证据）。
- **所以 ③>② 目前不能直接算作"失败上下文被用上了"**。需要的对照：③-错配（注入同任务另一条失败 rollout 的历史，画面同样分布内，但内容不对应）；
  若 ③-错配 ≈ ③，增益来自"分布内的画面/长度"而不是失败内容；若明显低于 ③，才是失败内容在起作用。以及 micro 4500 / 5500 的扫描，定位退化从哪开始。
