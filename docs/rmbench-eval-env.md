# RMBench 评测环境（仿真 / 评测侧）

> 维护：memory-openwam 线。训练侧不在本文范围。最后更新 2026-09-27（§6 第 17 条）。
> 结论先行：见 §0；一键复现见 §3；协议细节见 §4；已知问题见 §6。

> **2026-10-04 更新**：本篇写于 09-27，只讲 Pro5000。之后的变化：
> - 最终模型改用**关节 qpos 动作**，评测不再需要每步 cuRobo；**PPU 集群也能评**（10-02 打通，同种子一致性对照每任务差 0–2 集）：cuRobo 换桩、专家检查读 Pro5000 填好的缓存、open3d 用 CPU 版、空 libcuda 占位、每个 worker 自己的 `XDG_RUNTIME_DIR`。做法和坑见 [06-rmbench.md](06-rmbench.md) §0.3 和 §8。
> - Pro5000 改用子配额 302297（父配额 293248 禁用），由 `jobs/pro5000_fill.py` 只用空卡、不排队地调度。
> - 客户端多录一份模型视角视频 `episode<N>_model_view.mp4`（头部 | 左腕 | 右腕，去噪后的原图），并在 client.log 打印每集指令；RMBench 自带的 `episode<N>.mp4` 是未去噪的远处第三视角，看起来很糊，不代表模型看到的画面。

## 0. 结论（TL;DR）

- **能用**：RMBench@`87e0498` checkout + 资产（86+260 文件，同事的 asset 检查通过）+ Python 3.10 仿真 env + 为 sm_120 编好的 cuRobo，都在 CPFS 上，Pro5000 pod 直接用。Pod 里验证过：渲染（lavapipe）、物理、cuRobo 规划（3 个任务的专家 `play_once` 在 seed 100000 全部成功，复跑两次一致）、qpos / ee 两种动作、官方 `eval_policy()` 主循环（dummy 策略跑满 step_lim 判失败；demo 回放判成功 1/1）、以及 **OpenWAM 原版 RoboTwin 客户端零改动接 RMBench**（假 server，ws 协议、3 路图像、20D eef↔16D ee 转换、结果/视频落盘全部走通）。
- **OpenWAM CUDA venv**（`/mnt/cpfs/workspace/env/openwam-cuda`，torch 2.7.1+cu128）在 Pro5000 上验证过：sm_120、bf16 matmul、SDPA（flash/efficient/cuDNN）、torch.compile、`import openwam(.deploy.server …)`。还没有用真 RMBench ckpt 起过 server（训练侧还没有 ckpt）。
- **GPU**：NVIDIA RTX PRO 5000 72GB **Blackwell（sm_120）**，driver 580.126.09 / CUDA 13.0。因此偏离 OpenWAM 验证栈：torch 2.4.1 → **2.7.1+cu128**，warp 1.8.0 → **1.8.1**，cuRobo 用 CUDA 12.8 nvcc 重编。
- **最大的问题是渲染**：pod 里只能用 CPU lavapipe；RMBench 写死的 GPU OIDN 去噪在 lavapipe 下直接报错，必须换掉。现在默认 rt 8 spp + CPU OIDN（`rmbench_render_patch.py`，不改 RMBench 源码），与官方 demo 帧 PSNR 36–39 dB，一个评测步 **≈2 s**（几乎全是渲染），是整个评测的瓶颈（见 §5.3 的吞吐估算和提速建议）。
- 用的是 workspace **293248** / quota `quotam3rsay5sm3t`（brief 写的 302297 下面没有任何 job/dataset，293248 是 2026-09-22 recovery eval 实际跑通的组合）。我开的 job 都已结束或停掉，清单见 `jobs/rmbench_jobs.txt`。
- **2026-09-26 08:23 `/mnt/cpfs/workspace`（CPFS `/users/yxxie/` 配额）写满**（`No space left on device`，`df` 看整卷还有 26T，是用户目录配额），把最后一次 smoke 的输出和本文件截成 0 字节；我删掉了自己的 conda 包缓存 `miniforge3/pkgs_rmbench`（3.9 GB）腾出空间，本文件已重写。见 §6 第 16 条。

## 1. 路径

| 件 | 路径 |
| --- | --- |
| RMBench checkout | `/mnt/cpfs/workspace/RMBench` @ `87e0498891073d483d330195c0f160709bd92ff5`（同事 pin 的 commit，2026-07-14；HEAD `7d1cdfc` 已把 `script/`→`scripts/`、`task_config/`→`env_cfg/task_config/` 并改成 XPolicyLab 布局，与 v1 数据的 `episode{N}.hdf5` 命名不一致，所以用 pin）。源码未改（只生成了 gitignored 的 `assets/`、`envs/curobo`、`eval_result/`） |
| 仿真资产 | `RMBench/assets/{embodiments,objects}`（HF `TianxingChen/RMBench` 的 embodiments/** + objects/**，86 + 260 个文件，约 1.3 GiB；`_hf_file_list.json` 是清单）。`curobo_{left,right}.yml` 已用 `script/update_embodiment_config_path.py` 改成绝对路径 `/mnt/cpfs/workspace/RMBench/assets/...`（pod 里同一路径） |
| cuRobo 源码 | `RMBench/envs/curobo`（NVlabs/curobo `v0.7.8`，commit `d64c4b0`，editable 安装） |
| 仿真 conda env | `/mnt/cpfs/workspace/tools/miniforge3/envs/rmbench`（Python 3.10，9 GB） |
| OpenWAM CUDA venv（策略 server 用） | `/mnt/cpfs/workspace/env/openwam-cuda`（Python 3.12，7.5 GB，按 `OpenWAM-rmbench/docker/requirements-cu128.txt` 锁定；openwam 本身不安装，用 `PYTHONPATH=/mnt/cpfs/workspace/OpenWAM-rmbench`） |
| 脚本 | `/mnt/cpfs/workspace/memory-openwam/benchmarks_rmbench/`（见 §3） |
| DLC 入口 / YAML | `memory-openwam/jobs/rmbench_env_smoke.sh`、`jobs/rmbench-env-smoke-5kpro.yaml`；OpenWAM venv 单独检查 `jobs/openwam_cuda_check.sh`；pod 环境探针 `jobs/rmbench_pod_probe.sh` |
| smoke 输出 | `memory-openwam/outputs/rmbench_smoke/<run_tag>/`（`pod.log`、`smoke_report.json`、`frames/*.png`、`openwam_client.log`）。有效的几次：`probe_*`（GPU/镜像探针）、`smoke2a`（渲染/专家/回放/ee）、`smoke3r`（渲染基准）、`smoke4c`（OpenWAM 客户端）、`smoke5r`（官方循环 + 回放 = 1/1）、`smoke_final`（全流程复跑，`pod.log` 到 replay 为止有效，之后被 CPFS 配额截断） |
| 我提交过的 job | `memory-openwam/jobs/rmbench_jobs.txt` |
| demo 数据（只读，别人在下载） | `/mnt/cpfs/shared/datasets/rmbench/v1/data/<task>/demo_clean/{data/episode{N}.hdf5,seed.txt,...}`（episode N 的采集 seed = `seed.txt` 第 N 个） |

## 2. 版本（实际使用的）与 GPU

**GPU（Pro5000 pod 里 `nvidia-smi` 实测）**：`NVIDIA RTX PRO 5000 72GB Blackwell`，compute capability **12.0（sm_120）**，driver **580.126.09（CUDA 13.0）**，73415 MiB。
Pod：Ubuntu 22.04.4 / glibc 2.35 / 16 vCPU / 125 GiB；镜像 `registry.cn-wulanchabu.aliyuncs.com/pai-dlc/pytorch-training:2.4.0-gpu-py3.10-cu12.5-ngc24.06-ubuntu22.04`（只提供驱动注入和 shell，Python 全部来自 CPFS 上的 env）。
`NVIDIA_DRIVER_CAPABILITIES=compute,utility,video`，**没有 `/dev/dri`、没有 Vulkan ICD** → NVIDIA Vulkan 不可用，SAPIEN 走 CPU lavapipe（与团队结论一致）。Pod 能直连阿里云 PyPI / pypi.org / github。

仿真 env（`tools/miniforge3/envs/rmbench`）：

| 组件 | 版本 | 与 OpenWAM RoboTwin 验证栈 / RMBench pin 的差异 |
| --- | --- | --- |
| Python | 3.10.21（conda-forge） | 同 |
| torch / torchvision | **2.7.1+cu128 / 0.22.1+cu128** | 偏离 2.4.1：2.4.1 没有 sm_120 kernel；2.7.1 与 OpenWAM 自己的 cu128 lock 同版本 |
| cuRobo | v0.7.8（`d64c4b0`），用 conda-forge `cuda-nvcc 12.8.93` 在本机编译，`TORCH_CUDA_ARCH_LIST="8.9;9.0;12.0"`（.so 里确认有 sm_120） | 同版本，重编 |
| warp-lang | **1.8.1** | RMBench/同事 pin 1.8.0：1.8.0 向驱动要 `cuDeviceGetUuid` 时版本号写成 110400（笔误），在 CUDA-13 驱动 580 上 `cuda_init` 失败；1.8.1 修了。仍自带 `warp.torch`，不需要 OpenWAM 的 shim |
| SAPIEN | 3.0.0b1（已按 `script/_install.sh` 打 urdf_loader encoding 补丁） | 同 |
| mplib | 0.2.1（已按 `_install.sh` 去掉 screw plan 的 `or collide`） | 同 |
| numpy / scipy / open3d / trimesh / transforms3d / toppra | 1.26.4 / 1.10.1 / 0.18.0 / 4.4.3 / 0.4.2 / 0.6.3 | 同同事 pin（toppra 用 0.6.3） |
| Vulkan | conda-forge `mesa-lavapipe 26.2.3`（LLVM 23）+ `libvulkan-loader 1.4.357`；`libstdcxx 16.2`（LD_PRELOAD，Ubuntu 22.04 自带的太旧） | 新增 |
| 去噪 | `pyoidn 2.5.0.1`（CPU Intel OIDN） | 新增（替代 SAPIEN 的 CUDA-only OIDN，见 §5.3 / §6） |
| ffmpeg | imageio-ffmpeg 自带的静态 7.0.2，软链到 `envs/rmbench/bin/ffmpeg` | — |
| 客户端依赖 | websockets 15.0.1、msgpack、msgpack-numpy、Pillow、opencv-python 4.11 | — |
| 未装 | pytorch3d（只用于点云 FPS，demo_clean 关了点云；import 时打印 `missing pytorch3d`，无影响） | — |

OpenWAM CUDA venv（`/mnt/cpfs/workspace/env/openwam-cuda`，策略 server 用）：Python 3.12.13，**torch 2.7.1+cu128**、triton 3.3.1、cuDNN 9.7.1、transformers 5.16.1、diffusers 0.40.0、deepspeed 0.18.9（`DS_BUILD_OPS=0`）、numpy 2.5.3、websockets 16.1.1 —— 完全按 `OpenWAM-rmbench/docker/requirements-cu128.txt` 锁定版本（该 lock 本来就是 cu128/torch 2.7.1，不需要偏离）。没有 flash-attn / sage / xformers，OpenWAM 自动回落到 `torch` SDPA（Pro5000 上 SDPA flash / mem-efficient / cuDNN 三个后端都可用）。
Pod 实测（`jobs/openwam_cuda_check.sh`，两次）：sm_120 在 arch list 里、bf16 matmul 4096³ ≈ 33 TFLOPS（含 warmup）、SDPA 各后端对 float64 参考的相对误差 ≈2e-3、`torch.compile` 正常、`import openwam / openwam.deploy.server / policy / model_loader` 全部成功。

## 3. 怎么跑

```bash
# 0) 本机（或任意 x86 机器）准备/重建环境 —— 不需要 GPU
bash /mnt/cpfs/workspace/memory-openwam/benchmarks_rmbench/setup_rmbench_sim_env.sh base     # conda env + pip + 补丁
bash /mnt/cpfs/workspace/memory-openwam/benchmarks_rmbench/setup_rmbench_sim_env.sh curobo   # 编 cuRobo（sm_89/90/120）
bash /mnt/cpfs/workspace/memory-openwam/benchmarks_rmbench/setup_openwam_cuda_venv.sh         # OpenWAM CUDA venv
env -u ALL_PROXY -u all_proxy python3 /mnt/cpfs/workspace/memory-openwam/benchmarks_rmbench/download_rmbench_assets.py \
    --dest /mnt/cpfs/workspace/RMBench/assets && (cd /mnt/cpfs/workspace/RMBench && python3 script/update_embodiment_config_path.py)

# 1) 在 Pro5000 pod 里跑 smoke（先 dry-run，再加 --dry_run false）
SK=/mnt/cpfs/shared/skills/coco-skills/skills/cloud/aliyun/coco-submit-aliyun-dlc-job
cd /mnt/cpfs/workspace/memory-openwam
/mnt/cpfs/workspace/tools/uv run $SK/scripts/dlc.py submit --config_path jobs/rmbench-env-smoke-5kpro.yaml \
    --region_id cn-wulanchabu --env_path /mnt/cpfs/workspace/env/aliyun.env \
    --user_command "RUN_TAG=mytest bash /mnt/cpfs/workspace/memory-openwam/jobs/rmbench_env_smoke.sh" [--dry_run false]
#   默认：info,assets,render,expert,eval,eval_replay,replay,ee + OpenWAM 客户端(ee, put_back_block 1 集) + OpenWAM venv 检查，约 50 min
#   可选 env：SMOKE_ARGS='--stages info,assets,expert --expert-tasks swap_T'  OPENWAM_CLIENT=0|1  CLIENT_TASK=put_back_block
#            CLIENT_ACTION_TYPE=ee|qpos  OPENWAM_CHECK=0|1  BUILD_CUROBO=1  RMBENCH_RT_SPP=4 ...
#   输出：outputs/rmbench_smoke/<RUN_TAG>/{pod.log,smoke_report.json,frames/,openwam_client.log,fake_server.jsonl}
/mnt/cpfs/workspace/tools/uv run $SK/scripts/dlc.py status|logs|stop <job> --region_id cn-wulanchabu --env_path /mnt/cpfs/workspace/env/aliyun.env

# 2) 任何 RMBench 侧进程（pod 或本机）之前都先
source /mnt/cpfs/workspace/memory-openwam/benchmarks_rmbench/rmbench_env.sh
#    = conda env 的 PATH、lavapipe ICD（VK_ICD_FILENAMES/VK_DRIVER_FILES）、LD_PRELOAD libstdc++、去掉镜像里 CUDA-12.5 compat
#      libcuda、PYTHONPATH（RMBench + benchmarks_rmbench，后者带 sitecustomize → 渲染补丁）、渲染默认值、/tmp 缓存

# 3) OpenWAM（未改动的 RoboTwin 客户端）评 RMBench 的一个任务：先在同一个 pod 里起 server
PYTHONPATH=/mnt/cpfs/workspace/OpenWAM-rmbench /mnt/cpfs/workspace/env/openwam-cuda/bin/python \
    /mnt/cpfs/workspace/OpenWAM-rmbench/scripts/deploy.py --ckpt-dir <ckpt_dir> --port 8848 &   # openwam-cuda venv，不 source rmbench_env.sh
RMBENCH_TEST_NUM=100 bash /mnt/cpfs/workspace/memory-openwam/benchmarks_rmbench/openwam_rmbench_eval.sh put_back_block 8848
#    结果：RMBench/eval_result/<task>/openwam2robotwin_interface/demo_clean/<ckpt_setting>/<time>/{_result.txt,eval_log.txt,episode*.mp4}
```

本机（PPU 机器，没有 NVIDIA）只能跑到 SAPIEN 渲染和导入；`envs.*` 一 import 就会因为 cuRobo 需要 CUDA 而失败（`CuroboPlanner` 缺失），这是预期的。

脚本清单（`benchmarks_rmbench/`）：`setup_rmbench_sim_env.sh`、`requirements_rmbench_sim_cu128.txt`、`setup_openwam_cuda_venv.sh`、`download_rmbench_assets.py`（HF 清单 + ModelScope 优先下载）、`rmbench_env.sh`、`sitecustomize.py` + `rmbench_render_patch.py`（渲染补丁）、`rmbench_smoke.py`、`rmbench_dummy_policy.py`、`rmbench_replay_policy.py`、`fake_openwam_server.py`、`openwam_rmbench_eval.sh` + `policy_config_rmbench.yml`（OpenWAM 接 RMBench 草稿）、`openwam_cuda_check.py`。

## 4. RMBench 评测协议（策略必须满足的接口）

来源：`RMBench/script/eval_policy.py`（进程内策略）与 `script/eval_policy_client.py` + `script/policy_model_server.py`（双进程 socket 版），`envs/_base_task.py`（`get_obs` / `take_action`），`task_config/*.yml`。
与 RoboTwin 2.0 的 `script/eval_policy.py` 结构一致（RMBench 就是在 RoboTwin 2.0 上建的）。

### 4.1 调用方式

- 进程内版（`eval_policy.py`，OpenWAM wrapper 走这条）：`--policy_name <module>`，模块从 `PYTHONPATH`/`./policy` import，必须提供
  - `get_model(usr_args) -> model`（`usr_args` = deploy yml + `--overrides`，额外塞了 `left_arm_dim=6`、`right_arm_dim=6`）
  - `reset_model(model)`：每个 episode 开始前调一次
  - `eval(TASK_ENV, model, observation)`：主循环 `while TASK_ENV.take_action_cnt < TASK_ENV.step_lim: obs = TASK_ENV.get_obs(); eval(TASK_ENV, model, obs); if TASK_ENV.eval_success: break`。
    `eval` 里自己调 `TASK_ENV.take_action(action, action_type=...)`，一次调用可以执行一个 chunk（多次 take_action，需要图像时自己 `get_obs()`）。语言指令用 `TASK_ENV.get_instruction()`。
- socket 版（`eval_policy_client.py --port P` + `policy_model_server.py --port P`）：4 字节大端长度 + JSON（numpy 数组 base64 编码）。客户端每集发 `{"cmd":"reset_model"}`，`eval` 函数里用 `model.call(func_name=..., obs=...)` 调 server 端模型对象的任意方法。同事的 `run_rmbench_eval.py` 走的是这条。
- 注意：`eval_policy.py` 的 `__main__` 会先跑 `test_render.Sapien_TEST()`；OpenWAM 的 `eval_policy_wrapper.py` 直接调 `main()` 跳过了它。

### 4.2 observation（`TASK_ENV.get_obs()`，demo_clean 配置）

| key | 内容 |
| --- | --- |
| `observation[cam]["rgb"]` | `cam ∈ {head_camera, front_camera, left_camera, right_camera}`，**240×320×3 uint8 RGB**。head/wrist = `LargeView`（320×240，fovy 50°），front = D435（320×240，fovy 37°）。另有 `intrinsic_cv (3,3)`、`extrinsic_cv (3,4)`、`cam2world_gl (4,4)` |
| `third_view_rgb` | 240×320×3，第三人称相机（只用于录像） |
| `joint_action` | `left_arm (6)`、`left_gripper`、`right_arm (6)`、`right_gripper`、`vector (14)` = `[l_j1..6, l_grip, r_j1..6, r_grip]` |
| `endpose` | `left_endpose`/`right_endpose` = 7 维 `[x, y, z, qw, qx, qy, qz]`（世界系，transforms3d **wxyz** 四元数；位置是 link6 法兰处，TCP/夹爪中心在其局部 +x 方向 0.12 m），`left_gripper`/`right_gripper` ∈ [0,1]（1 开 0 合） |
| `pointcloud` | demo_clean 关掉（`[]`） |

HDF5 demo（`data/<task>/demo_clean/data/episode{N}.hdf5`）里是同样的键：`joint_action/*`、`endpose/*`、`observation/<cam>/rgb`（`cv2.imencode('.jpg', rgb)` 的字节串，所以 `cv2.imdecode` 直接得到 RGB）、`third_view_rgb`。每帧 = 采集时 `save_freq=15` 个物理步（250 Hz）取一次。

### 4.3 action（`TASK_ENV.take_action(action, action_type)`）

- `qpos`（默认）：14 维绝对关节目标 `[l_j×6, l_grip, r_j×6, r_grip]`。当前 qpos→目标用 mplib TOPP 按 1/250 s 插值后逐步下发；夹爪线性插值。TOPP 失败或路径长度为 0（目标=当前）时手臂不动、只跑 50 个物理步。
- `ee`：16 维 `[l_xyz, l_qw,qx,qy,qz, l_grip, r_xyz, r_q(wxyz), r_grip]`，与 obs 里的 `endpose` 同一坐标系/约定。每次调用对左右臂各跑一次 **cuRobo `MotionGen.plan_single`**（`max_attempts=10`，含桌面碰撞），成功就执行插值轨迹，**失败则该臂本步不动**（只动夹爪 50 步）。
- `delta_ee`：模板注释里提到，但此 commit 的 `take_action` **没有实现**。
- 一次 `take_action` = 一个 step（计入 `take_action_cnt`）。每个物理子步后都调一次 `check_success()`，一旦为真置 `eval_success=True` 并立即返回；之后的 `take_action` 直接 return。

### 4.4 step limit、seed、条数、成功判定

- step limit（`task_config/_eval_step_limit.yml`，按 take_action 次数计；不在表里的任务=1000）。旁边是 v1 demo 的帧数（min/mean/max），用来感受余量：

  | task | step_lim | demo 帧数 min/mean/max |
  | --- | ---: | --- |
  | battery_try | 1000 | 457 / 671 / 890 |
  | blocks_ranking_try | 3500 | 554 / 1475 / 2436 |
  | cover_blocks | 1500 | 999 / 1022 / 1054 |
  | press_button | 1500 | 284 / 527 / 630 |
  | put_back_block | 500 | 343 / 352 / 364 |
  | rearrange_blocks | 700 | 397 / 402 / 409 |
  | swap_T | 600 | 332 / 343 / 359 |
  | swap_blocks | 1000 | 586 / 601 / 644 |
  | observe_and_pickup | 250 | 148 / 150 / 155 |

- seed：`st_seed = 100000 * (1 + seed)`，官方 `seed=0` → 从 **100000** 开始逐个 +1（demo 采集用的是 1、2、5… 这类小 seed，评测场景与训练场景不重叠）。
- **专家先过滤**：每个候选 seed 先 `setup_demo(seed)` + `play_once()`（脚本专家 + cuRobo），只有 `plan_success and check_success()` 才算有效 seed；`UnStableError`（物体初始不稳）或任何异常都直接跳过该 seed。然后用**同一 seed 重新 `setup_demo`** 给策略跑。
- 条数：`test_num = 100` 个有效 seed（写死在 `main()` 里；OpenWAM wrapper 可用 `ROBOTWIN_TEST_NUM` 覆盖）。
- 指令：`generate_episode_descriptions(task, [play_once 返回的 info], ...)` 里随机选一条 `instruction_type="unseen"`；RMBench 每个任务的 seen/unseen 各只有 1 条固定模板（8 个任务的 info 都是空 dict），所以实际就是固定英文指令。
- 成功率 = 成功集数 / 100，写到 `eval_result/<task>/<policy>/<task_config>/<ckpt_setting>/<time>/_result.txt`（另有逐集 `eval_log.txt`）；`demo_clean.yml` 里 `eval_video_log: true`，每集第三视角 mp4 也写在那里（需要 PATH 上有 `ffmpeg`）。`clear_cache_freq: 5`。
- demo_clean：无随机背景/杂物/光照/桌高/相机扰动。

## 5. OpenWAM 客户端接 RMBench

### 5.1 能不能直接用 OpenWAM 的 RoboTwin 客户端？——能，零改动

RMBench@87e0498 的 `script/eval_policy.py` 与 RoboTwin 2.0 的同构（`class_decorator` / `get_embodiment_config` / `eval_policy(task, TASK_ENV, args, model, st_seed, test_num=..., video_size=..., instruction_type=...)` / `parse_args_and_config` / `main`），obs 键和 `take_action(qpos|ee)` 也一样。所以 OpenWAM 的
`benchmarks/robotwin/eval_policy_wrapper.py` + `openwam2robotwin_interface.py`（`OpenWAM` 与 `OpenWAM-rmbench` 两个 checkout 里这两个文件完全相同）只要 `ROBOTWIN_PATH=/mnt/cpfs/workspace/RMBench` 就能跑。草稿启动器（不改 OpenWAM）：

- `benchmarks_rmbench/openwam_rmbench_eval.sh <task> [port] [host] [ckpt_setting]`：source `rmbench_env.sh`，设 `ROBOTWIN_PATH`、`ROBOTWIN_SKIP_VERSION_CHECK=1`（RMBench 不是 wrapper pin 的 RoboTwin commit）、`ROBOTWIN_TEST_NUM`←`RMBENCH_TEST_NUM`，policy 配置用 `policy_config_rmbench.yml`（`action_type: ee`、`state_dim: 20`，对应 `OpenWAM-rmbench/configs/dataloader/rmbench.yaml` 的 `action_mode: eef`）。
- `benchmarks_rmbench/fake_openwam_server.py`：同一 WebSocket 协议（ping/reset/obs→action）的假 server，把收到的 proprio 原样当 action 回（= 保持不动），用来在没有 ckpt 的情况下端到端验证 client↔RMBench。`smoke4c` 实测：server 收到的是 3 路 240×320×3 PNG（head / left_wrist / right_wrist）、20 维 state、OpenWAM prompt 模板包过的固定指令，单步负载 247 KB；RMBench 判 Fail（本来就不动）、写出 `_result.txt` 和 `episode0.mp4`。

wrapper 自带的两个 workaround 在 RMBench 上照样需要且生效：import SAPIEN 前先初始化 CUDA/cuRobo（日志 `prewarmed CUDA/Curobo before SAPIEN import`）；warp.torch shim（warp 1.8.1 自带 `warp.torch`，shim 不触发）。
渲染补丁通过 `benchmarks_rmbench/sitecustomize.py` 在 wrapper 进程里自动生效（日志里有 `[rmbench_render_patch] render settings: ...`）。

### 5.2 需要注意 / 以后要改的地方

1. **四元数约定**：RMBench `endpose` 和 `ee` 动作都是 transforms3d 的 **wxyz**。OpenWAM `action_conversion` / `openwam/dataloader/robotwin.py::_read_eef_actions` 把它当 xyzw 命名，但训练（HDF5 `endpose/*` → `quat_xyzw_to_rotation_6d`）、推理 proprio（`robotwin_endpose_to_eef20d`）、动作回写（`eef20d_to_ee16d`）用的是同一套互逆变换，所以数值自洽；hold 测试（proprio 原样回传，ee 执行后漂移 5 µm 量级）验证了往返一致。只有在和"真 xyzw"数据混训或手写旋转时才需要当心。
2. **ee 动作每步都要 cuRobo 规划**（两臂各一次 `plan_single`，Pro5000 上约 0.11 s/步；规划失败该臂本步不动，不报错）。qpos 动作走 TOPP，约 0.02–0.12 s/步。都远小于渲染成本。
3. **渲染是瓶颈**：每个 `eval()` 调用前主循环都会 `get_obs()` 一次，5 路相机（head/front/left/right/third_view）在 lavapipe 上默认设置约 1.9–2.2 s。OpenWAM RoboTwin 客户端是"一步一个 obs 一个 action"（server 内部 chunk），所以**每个 action 都要渲染一次**。给 RMBench 写专用 adapter 时建议：一次 `eval()` 执行整个 action chunk（模板 `policy/Your_Policy/deploy_policy.py` 就是这样），只在模型需要图像的步（例如训练的 `video_stride=4`：每 4 步一帧，再加 replan 时刻）调用 `TASK_ENV.get_obs()`，渲染开销可降 ~4×。OpenWAM 用 head/left/right 三路，`RMBENCH_SKIP_FRONT_CAMERA=1` 再省 ~20%；`demo_clean.yml` 的 `eval_video_log: true` 会每步把 third_view 写进 mp4（third_view 本来就每次 get_obs 都渲染）。
4. **记忆**：RMBench 一集最长 3500 步（blocks_ranking_try）。server 端记忆/历史缓冲要能撑满整集；`reset_model` 每集发一次 `reset`。
5. `step_limits.yml`（OpenWAM 的 override）为空时就用 RMBench 自己的 `_eval_step_limit.yml`（见 §4.4），不要把 RoboTwin 的值带过来。
6. 进程布局（团队建议）：策略 server（`env/openwam-cuda`）和仿真 client（`envs/rmbench`）放在**同一个 Pro5000 pod** 里，localhost WebSocket；server 进程不要 source `rmbench_env.sh`（LD_PRELOAD/sitecustomize 只给仿真用）。

### 5.3 实测时间（Pro5000 1 卡 / 16 vCPU pod，lavapipe `LP_NUM_THREADS=16`）

渲染（`smoke3r`，battery_try seed 1 的初始场景，一次 `get_obs()` = head/front/left/right/third_view 5 路 320×240；PSNR = 与 demo HDF5 同 seed 第 0 帧（官方 GPU 渲染：rt 32 spp + OIDN，再 JPEG）的逐相机 PSNR；`smoke_final` 复测 PSNR 完全一致，时间有 ±25% 波动）：

| 渲染设置 | get_obs 秒（稳态） | PSNR head / front / left / right (dB) |
| --- | ---: | --- |
| rt 32 spp，无去噪（RMBench 原样但去掉 GPU OIDN） | 6.7–8.4 | 32.2 / 31.9 / 33.2 / 32.9 |
| rt 8 spp，无去噪 | 1.8 | 26.8 / 26.4 / 27.5 / 27.3 |
| **rt 8 spp + CPU OIDN（默认）** | **1.9–2.4** | **36.4 / 37.8 / 38.6 / 38.3** |
| rt 4 spp + CPU OIDN | 1.0–1.2 | 33.5 / 34.5 / 35.4 / 34.6 |
| rt 2 spp + CPU OIDN | 0.5 | 30.7 / 31.6 / 32.2 / 31.8 |
| rt 1 spp + CPU OIDN | 0.3 | 27.9 / 29.1 / 29.7 / 29.3 |
| raster（`default` shader，8 线程） | 10.6 | 23.8 / 23.3 / 16.8 / 16.9 |

每个新 env 的第一次 `get_obs` 要 7–25 s（着色器编译 / BVH），`scene.update_render()` ≈ 0。8 线程时同设置约慢 1.9×。
对比图：`outputs/rmbench_smoke/smoke3r/frames/render_battery_try_seed1_*`（`DEMO` = HDF5 帧）。

其它环节：

| 环节 | 实测 |
| --- | --- |
| `setup_demo`（新 env 首次，含建 2 个 cuRobo MotionGen + warmup） | 20–25 s；同一 env 换 seed 再 setup ≈ 0.3 s |
| 专家 `play_once`（无渲染） | press_button 3.7–4.1 s、put_back_block 2.3–2.4 s、swap_T 1.7–1.9 s；seed 100000 三个都 `plan_success & check_success`（两次运行一致） |
| `take_action(qpos)`，正常的 demo 动作 | ≈0.10–0.12 s/步（battery_try 回放 574 步 56.6–70.6 s，不渲染） |
| `take_action(ee)`（cuRobo 双臂规划） | ≈0.11 s/步（hold 当前位姿，5 步 0.109–0.121 s，漂移 5 µm） |
| **OpenWAM 原版客户端 + 假 server，ee，put_back_block 1 集跑满 500 步**（`smoke4c`，默认渲染） | 整个进程 1002 s（含 env 初始化 + 专家过滤 ≈40 s）→ **≈1.9 s/步 ≈ 16 min/集** |
| **官方 `eval_policy()` + dummy "hold 当前 qpos"，put_back_block 1 集跑满 500 步**（`smoke_final`，默认渲染） | 专家过滤 2.9 s + rollout **1127 s ≈ 2.25 s/步 ≈ 19 min/集**；其中 `take_action` 合计只有 10.6 s（0.02 s/步），其余全是主循环里的 `get_obs()` 渲染。判 Fail、`next_seed=100001`，与协议一致 |
| 官方 `eval_policy()` + demo 回放策略（battery_try ep0，seed 1，rt 1 spp） | **Success rate 1/1**，574 步，265.6 / 299.3 s（两次，含专家过滤） |

粗算单卡吞吐（默认渲染、每步一次 get_obs）：失败的集要跑满 step_lim，≈ step_lim × 2 s；例如 put_back_block 500 步 ≈ 17 min、battery_try 1000 步 ≈ 35 min、blocks_ranking_try 3500 步 ≈ 2 h。**100 集 × 8 任务在单卡上是几百 GPU·小时量级**，所以：(a) 多 pod 并行分 seed（同事的 `run_rmbench_eval.py` 已支持 round-robin 分 seed / 断点续跑）；(b) adapter 只在需要图像的步渲染（§5.2 第 3 条，~4×）；(c) 调参/开发期用 rt 4 spp（1.0 s）或 `RMBENCH_SKIP_FRONT_CAMERA=1`，最终数字用默认 rt 8 + OIDN 并在报告里注明渲染设置。GPU 在这个过程中几乎是闲的（cuRobo 规划 + 策略推理），瓶颈是 pod 的 16 个 vCPU。

## 6. 已知问题 / 坑

1. **NVIDIA Vulkan 在 DLC pod 里不可用**（compute-only 容器，无 `/dev/dri`）→ SAPIEN 只能用 CPU lavapipe。渲染成本见 §5.3，是整个评测的吞吐瓶颈。
2. **SAPIEN 的 OIDN 去噪在 lavapipe 下直接报错**：`RuntimeError: Vulkan Device is not visible to CUDA`（每次 `take_picture`，第一个 smoke `smoke1` 就栽在这）。由 `rmbench_render_patch.py` 把 SAPIEN 去噪器设成 `none`，另用 CPU OIDN（pyoidn）对返回的 RGB 去噪。**这是相对官方渲染管线的一个偏差**：官方是对 HDR + albedo/normal 去噪后再 tonemap，这里是对 tonemap 后的 LDR 单独去噪；与 demo 帧（同一 seed、同一初始状态）的 PSNR 为 36–39 dB（rt 8 spp）。本地 PPU 机上没有 CUDA，SAPIEN 的 OIDN 只打一条 `Failed to initialize denoiser` 然后照常出图，所以本机复现不了这个错。补丁通过 import hook 生效，不改 RMBench 源码；`RMBENCH_RENDER_PATCH=0` 可关。
3. **raster 着色器在 lavapipe 上反而更慢更差**（10.6 s/obs、腕部相机 PSNR 17 dB，阴影/光照和 rt 差很多），不要用。
4. **warp-lang 1.8.0 + 驱动 580（CUDA 13）**：`Warp CUDA error: Failed to get driver entry point 'cuDeviceGetUuid'` → 升到 1.8.1（上游修复了 `get_driver_entry_point("cuDeviceGetUuid", 110400)` 的版本号笔误）。
5. **镜像的 LD_LIBRARY_PATH 带着 CUDA-12.5 compat libcuda（driver 555）和镜像自带 torch/lib**（`_CUDA_COMPAT_STATUS=... CUDA_ERROR_SYSTEM_DRIVER_MISMATCH`）；`rmbench_env.sh` / `openwam_cuda_check.sh` 把这些条目剔掉。
6. **lavapipe（LLVM 23）需要新 libstdc++**：env 里 conda-forge `libstdcxx 16.2` 通过 `LD_PRELOAD` 注入（Ubuntu 22.04 自带的只到 GLIBCXX_3.4.30）。SAPIEN 找不到系统 libvulkan 时会用自带的 1.3.224 loader（日志里的 `Failed to find system libvulkan` 警告无害）。
7. **SAPIEN import 时的 EGL 探测**会 `os.listdir('/usr/share/glvnd/egl_vendor.d')`，镜像里没有这个目录会直接抛 FileNotFoundError（本机就复现了）；`rmbench_env.sh` 在该目录缺失时把 `__EGL_VENDOR_LIBRARY_DIRS` 指到 env 里的空目录。
8. **CPFS 上的 miniforge `pkgs/` 缓存在迁机时丢了软链**（本该是软链的文件变成 0 字节文件，`conda create` 出来的 `bin/python` 是空文件）→ 用私有缓存 `miniforge3/pkgs_rmbench`（建完 env 后已删）。conda.anaconda.org 走代理极慢且会卡死；清华镜像对 conda 并发下载回 403；最终用南大镜像直连（`setup_rmbench_sim_env.sh` 里已写死）。pip 用 uv + 阿里云 PyPI + `mirrors.aliyun.com/pytorch-wheels/cu128`（直连 ~18 MB/s），HF 资产用 ModelScope 镜像直连（~45 MB/s；hf-mirror 走代理只有 0.1–0.6 MB/s）。
9. **workspace**：brief 里写的 302297 也叫 main_5kpro，但该 workspace 下没有任何 job/dataset；实际能用的是 **293248 + quota `quotam3rsay5sm3t`（ai_pai_quota_5kpro，24 卡）+ dataset `d-26zxhhdt3s59obma16`(/users/yxxie→/mnt/cpfs/workspace)、`d-gcmhi8q85whwmo7enk`(/shared→/mnt/cpfs/shared)**（与 2026-09-22 recovery eval 相同）。
10. `pytorch3d` 没装（`missing pytorch3d` 提示无害，demo_clean 不用点云）。
11. 评测结果目录 `RMBench/eval_result/` 写在 checkout 里（gitignored）；并行跑多个评测时 `ckpt_setting` 要区分，或设 `ROBOTWIN_RUNTIME_ROOT`。
12. OpenWAM wrapper 会检查 RoboTwin commit，RMBench 不是那个 commit → 启动器里设了 `ROBOTWIN_SKIP_VERSION_CHECK=1`。
13. RMBench HEAD（`7d1cdfc`，2026-09-20）已重构为 XPolicyLab 布局（`scripts/`、`env_cfg/task_config/`、`episode_0000000.hdf5`），与 v1 数据和同事代码都不兼容；本环境固定在 `87e0498`。
14. 同事的 `tools/check_rmbench_eval_env.py` 硬断言 `torch==2.4.1`、`warp==1.8.0`，在本 env（2.7.1 / 1.8.1，Blackwell 必需）上会直接失败；它的资产检查部分（`_check_assets`）我们照用且通过。同事的 `run_rmbench_sim_client.sh` 启动前会先跑这个检查，所以要用同事 runner 得跳过那一行（或直接调 `tools/run_rmbench_eval.py`）；另外那个 runner 需要它自己的 `memory_causal_wan.rmbench_policy` 策略模块和 `.venv`，不在本任务范围内，没试。
15. smoke 的 dummy 策略第一版每步多 `get_obs()` 了一次（`smoke4e` 测到 3.7 s/步，一半是这个），已修；表里用的是修正后 `smoke_final` 的数字。
16. **CPFS 用户目录配额**：2026-09-26 08:23 起 `/mnt/cpfs/workspace` 写入报 `No space left on device`（`df` 显示整卷 26T 可用，说明是 `/users/yxxie/` 的目录配额满了），同一时刻所有写 `/mnt/cpfs/workspace` 的进程（包括别的会话的训练/缓存）都会受影响。这条线新占的空间：`envs/rmbench` 9 GB、`env/openwam-cuda` 7.5 GB、`RMBench` 1.6 GB、`uv_cache` 增量若干 GB；已删 `miniforge3/pkgs_rmbench`（3.9 GB）。需要有人确认配额上限、清理大头（例如 `memory-openwam/cache/` 的 latent 缓存）或申请扩容。
17. **swap_T 评测客户端段错误（rc=139、无 Traceback）= SAPIEN rt 渲染器在 lavapipe 上的竞态；已修，`RMBENCH_SERIAL_RENDER=1`（默认）**（2026-09-27，子代理排查）。
    - **实测现象**：`rmb8_s1000_pipe` 的 swap_T（`dlcerxp1m6clxtlb`）client.log 最后一行是 `step: 20 / 600`（episode0.mp4 也是 20 帧；"第 11 步"的说法不对），server 只做了 2 次推理（第 0、16 步）。同一 ckpt / seed 100000 / 省渲染 adapter 复跑是**随机**的：崩在第 72 步（gdb 下，`swapT_dbgA`）、回放同一组动作 + 6 个占 CPU 进程时崩在第 2 集第 208 步（`swapT_rep_serial0_a`）；另有 server 模式 1 集 600 步、假 server 1 集、原版每步渲染客户端 217 步、回放 530+ 步都没崩。崩溃点都在 `get_obs()` 的渲染里，与 replan / 动作 chunk 边界、websocket、cuRobo、视频写盘无关。
    - **实测栈**（`outputs/rmbench_debug/swapT_dbgA/client.log`，gdb + faulthandler）：出错线程是 Mesa lavapipe 的提交线程 `vk_queue_submit_thread_func → vk_queue_submit_final → lvp_queue_submit → lvp_execute_cmds → lvp_execute_cmd_buffer+80`，指令 `mov 0x10(%r12),%eax` 即遍历命令缓冲的命令链表时读 `cmd->type`，节点指针已坏；主线程在 `get_obs → Camera.get_rgba → get_picture("Color") → SapienRenderCameraInternal::waitForRender` 等渲染（`swapT_rep_serial0_a` 那次主线程在 `update_picture → take_picture`）。另用 gdb 断点实测：lavapipe 26.2.3 在 `lvp_CreateDevice` 里就无条件 `vk_device_enable_threaded_submit` / `vk_queue_enable_submit_thread`，即**所有 vkQueueSubmit 都由提交线程异步执行**（`swapT_gdb_submitthread`）。Mesa 没有关掉它的环境变量（只有强制打开的 `MESA_VK_ENABLE_SUBMIT_THREAD`）。
    - **原因**（读 SAPIEN 3.0.0b1 自带 `sapien.libs/libsvulkan2.so` 的反汇编得出，没有源码对照）：rt 相机渲染时，只要场景的 render version 变了（每个物理步 `update_render` 后都会变），`RTRenderer::prepareRender → Scene::updateRTResources → Scene::updateTLAS` 就对**整个场景共用的一个** AS 更新命令缓冲（`mASUpdateCommandBuffer`）`vkResetCommandBuffer` → 重录 → `Queue::submit(cb, fence=null)`。`updateRTResources` 只在 `mAccessFences` 非空时等 fence，而 `registerAccessFence` 在 libsvulkan2 / libsapien 里没有任何调用者，所以什么都不等；render / postprocess 两次提交也不带 fence（相机自己的 timeline semaphore 只保护相机自己的命令缓冲）。RMBench `Camera.update_picture` 连着对 4 个相机 `take_picture()`：第 k+1 个相机重置、重录这个共用命令缓冲时，提交线程可能正在遍历第 k 个相机那次提交的同一个命令缓冲 → 读到被释放的链表节点 → 段错误。GPU 驱动上一般不暴露（推测：命令在 GPU 侧、AS 更新几微秒就完）。
    - **修复**：`benchmarks_rmbench/rmbench_render_patch.py` 包 `Camera.update_picture`：每个相机 `take_picture()` 后立刻 `get_picture("Color")`，等这个相机渲染完再渲染下一个。队列按提交顺序执行，等到相机 k 的 postprocess 完成就保证它之前的 AS 更新已执行完，下一次 reset 不会和它撞。`rmbench_env.sh` 默认 `RMBENCH_SERIAL_RENDER=1`（`=0` 回到上游行为，只用于对照）；渲染设置日志里多了 `'serial_render': True`。相机顺序、图像内容不变，只是多一次 320×240 下载。**实测代价可忽略**：server 同 pod 的 swap_T，get_obs 2.64–2.84 s（修复后 3 集）vs 2.83 s（修复前 `swapT_dbgB`）；回放 + 占 CPU 时 4.14 / 4.18 s vs 4.19 / 4.30 s。
    - **对照压测**（`jobs/rmbench_render_stress.sh`：swap_T seed 100000，每轮小幅摆动双臂 + 20 个物理子步 + 一次完整 `get_obs()`，rt 1 spp，6 个占 CPU 进程）：不加内存扰动时 `SERIAL=0` 跑满 2500 次 get_obs 也没崩（窗口很窄，这个压测循环在普通条件下复现不了；真实评测里崩得更频繁的原因没查清）；加 `MALLOC_PERTURB_=165`（glibc 释放内存时立刻填垃圾，让"读到已释放内存"更容易直接崩）后，`SERIAL=0` **2/2 段错误**（第 250–300 次、第 50–100 次 get_obs；后一次在 gdb 下，出错线程在 llvmpipe 的 JIT 着色器代码里、主线程同样在 `get_rgba → get_picture` 等渲染），`SERIAL=1` **跑满 2473 次 get_obs（1200 s 上限）没崩**。注意：MALLOC_PERTURB_ 下的出错帧与原始崩溃（`lvp_execute_cmd_buffer`）不同，"是同一个 use-after-free"是推断，没有直接证据；能确定的是串行化同时消除了两者。
    - **验证**（step 1000 ckpt，修复后，`RUN_TAG=rmb8_s1000_fix`）：swap_T 3 集 + 其余 6 个任务各 1 集全部跑满 step_lim、正常写出结果，0 次段错误；连同回放和 put_back_block 调试共约 12,800 步 / 3,200 次 get_obs 无崩溃（修复前同条件约 4,300 步崩 3 次）。明细表见 [06-rmbench.md](06-rmbench.md) §7。
    - **影响面**：所有任务都有这个隐患（eval 里只有 `update_picture` 会连续对多个相机 `take_picture`；third_view 前面 4 个相机已等完），put_back_block 375 次 get_obs 没崩只是没碰上（推测）。修复对所有任务生效，不改 RMBench 源码。
    - **调试工具**（都在本线目录）：`jobs/rmbench_client_debug.sh`（`MODE=server|fake|replay`、`GDB=1`、`HOG=N`、`EXTRA_ENV`，输出 `outputs/rmbench_debug/<tag>/`）；`benchmarks_rmbench/gdb_run.sh`（崩溃时打印原生栈 + 全部线程再把信号还给 faulthandler；`GDB_BREAK_FUNCS` 记录函数入口栈）；adapter 的 `RMBENCH_TRACE_FILE` 逐动作 trace + `rmbench_trace_replay_policy.py`（不起 server 回放 trace 里的动作）；`benchmarks_rmbench/rmbench_render_stress.py` + `jobs/rmbench_render_stress.sh`（渲染压测）；`openwam_rmbench_eval.sh` 的 `RMBENCH_PY_PREFIX`（给 python 加前缀，如 gdb）。评测入口 `jobs/eval_rmbench_5kpro.sh` 现在默认 `PYTHONFAULTHANDLER=1`（原生崩溃也会在 client.log 留 Python 栈），`TRACE=1` 打开逐动作 trace（约 0.5 KB/步，只在排查时开）。
