# 08 · 相关工作调研：机器人策略里的"动作历史"与"记忆"

2026-09-28，调研子会话（总指挥会话派发）。只做文献与竞品代码核实，没有改代码、没有提交 job。

**标注约定**（按 [实测与猜测分开写] 的规矩）：
- `[论文报告]`：论文正文 / 图表里的数字或原话，本轮打开 arXiv HTML 或图片核对过。
- `[本地代码]`：在本机竞品代码里读到的实现细节，附 `file:line`。
- `[我们实测]`：本项目 docs/01、04 与 `outputs/probe/acthist_attribution/summary.md` 里的数。
- `[推断]`：我的解释，未验证；尽量写出能证伪它的实验。
- `[待核实]`：只核实了题目 / 作者 / 年份 / arXiv 号，具体说法或数字本轮没打开原文，引用前要再查。

所有 arXiv 号都用 arxiv.org/abs 元数据核对过题目和作者（2026 年的论文有很多在我的知识截止之后，只以本轮读到的原文为准）。

---

## 0. 一页摘要

### 0.1 要点

1. **"动作历史"在记忆类策略里基本是配角，主流新工作只把画面放进记忆。** RoboMME（2603.04639）在 π0.5 上把过去动作拼进语言 token，16 任务均值 17.93 → 19.73，而视觉记忆 FrameSamp+Modul 是 44.51；它还在附录里说"加历史本体状态没有一致提升，所以记忆只放视觉 token"`[论文报告]`。MemoryWAM（2606.20562，我们 gist 设计的来源）除 Swap T 一个任务外都不用动作历史；MemoryVAM（2606.20679）、SimpleMemVLA 的记忆只有画面，MemER 是关键帧画面 + 语言子目标 `[论文报告]`；MemoryVLA 据称也只存感知 / 认知 token `[待核实]`。
2. **有控制变量的消融里，"只有动作"都比"只有画面"差，两者一起最多小幅提升。** MemBodied（2609.28256）三任务均值：画面+动作 46.7、只画面 42.7、只动作 34.7 `[论文报告]`。PTP（2505.09561）附录 A.3：扩散策略输入里再加过去 16 步动作，不加 PTP 辅助损失时"没有提升"`[论文报告]`。我们 push_cube 上只动作 9 vs 画面记忆 77–85 `[我们实测]`，差距比 MemBodied 大得多（原因见要点 6）。
3. **显式动作历史"开环更准、闭环更差"是 2026 年仍在被复现的 copycat 现象。** FIVE-VLA（2609.18623，驾驶 VLA）把过去 3 / 10 个自车位置经 MLP 送进模型：开环 ADE 0.549 → 0.373 / 0.358 变好，Bench2Drive 闭环成功率 73.03 → 64.39 / 70.00 变差，作者直接归因为 copycat 与协变量偏移 `[论文报告]`。经典谱系：de Haan 2019 因果混淆、Wen 2020 copycat、Seo 2023 过去动作泄漏、Swamy 2022 latching、Ortega 2021 自我暗示妄想 `[待核实细节]`。
4. **"低维、干净的输入会抢走学习信号"在机器人里有直接证据。** GAP（2602.12032，ICLR 2026）："策略天然偏向能更快降损失的简洁本体信号，它主导优化并压制视觉模态的学习"`[论文报告]`。这与多模态学习里的模态竞争 / 梯度饥饿（Wang 2019、Huang 2022、Pezeshki 2021）是同一类机制。它能同时解释我们的两个方向：接力模型里画面先学会 → 动作 MLP 学不到东西（迁移率 0.00）；从零联合训练时动作历史先学会 → 画面被压制（K2n 换画面迁移率 0.001）`[推断]`。
5. **分阶段加入 vs 从零联合训练，别人也看到了同样的差别。** CAMP（2606.21188）：记忆模块和动作头从零联合训练 66%，先预训练记忆再联合微调 94%，原因写的是"动作损失把隐状态拉向眼前的预测"；FIVE-VLA 也是先训无记忆模型、第二阶段再加 RAM `[论文报告]`。我们：接力的 F-noise 77、从零的 K2n 34（同终点无历史的 N 84）`[我们实测]`。
6. **push_cube 上"只给动作历史"注定不够，这点可以从任务定义推出来。** 专家推速是确定的二分查找：第 k+1 推的方向取决于第 k 推的落点，而动作历史里只有 v₁…v_k，最近一次落点不在里面，只能从画面得到；第 2 推前所有 episode 的动作历史逐位相同 `[我们实测]`。所以动作历史最多告诉模型"二分到了哪一步"，给不出"往哪边调"`[推断，可用"给落点 oracle"对照证伪，见 §5.2]`。这也解释了 K2n 为什么恰好是"二分后段收敛不了"。
7. **GMP 的动作历史能用，很可能靠的是"带噪"。** GMP 把每段历史动作按"比当前去噪步少一步噪声"注入，训练和推理一致；它自己的消融：历史动作不加噪 82、随机噪声级 83、Diffusion Forcing 式 84、它的做法 97（Iterative Pushing）`[论文报告]`，原话是不加噪"使策略过度依赖干净的历史动作"。去噪早期（决定推速这类粗粒度量的阶段）历史动作几乎是纯噪声，粗决策只能靠图像 token `[推断]`。GMP 论文**没有**"去掉动作 token / 去掉图像 token"的消融 `[论文报告：本轮通读全文未见]`。
8. **竞品里把动作历史当卖点的**：LingBot-VA（交错视频-动作 token，全历史 KV cache）、CAMP（以"机器人自己的动作历史"为核心记忆信号）、UniVLA（历史隐动作拼进 prompt，LIBERO-Long 88.1 → 92.0）、FIVE-VLA（隐式动作 token 循环记忆）、GMP（每段历史 8 个带噪动作 token）。**有意把动作从记忆内容里拿掉的**：Zeva——CTE 看执行动作，但存进 BIT / PIM 的 `effect_post` 只由画面算出，代码注释写明"把执行动作喂给这个头会让它照抄动作条件的编码，导致 v2 秩一坍缩"`[本地代码]`。
9. **我们结论的定位**：在"视觉记忆已经够用"的世界-动作模型里，显式动作历史是冗余通道——接力训练时被忽略，从零联合训练时成捷径，单独使用时信息不足。三个方向在文献里各有零散证据（RoboMME / PTP；FIVE-VLA / GAP / CAMP；MemBodied），但**同一任务、同一模型上把三种情况连同归因探针一起给出来的，本轮没找到**。最该补的对照：E8（同训练量无历史）、GMP 自己的"只图像 / 只动作"消融、落点 oracle 历史、闭环版交换探针（§5.2）。

### 0.2 总表：方法 × 历史形式 × 结论

| 方法（年份，arXiv） | 模型类型 | 记忆 / 历史里放什么 | 怎么喂 | 报告的结论 |
| --- | --- | --- | --- | --- |
| **我们**：Memory-OpenWAM | 视频世界模型 + ActionDiT | 每 16 帧 8 个 gist（画面）＋ 可选 MLP(该槽 16 步动作) 加到 gist 上 | 记忆槽 prefix，动作头经联合注意力读 | 无历史 N 84；接力 + 历史 F-noise 77（清零 73）；从零 + 历史 K2n 34（清零 1）；只动作 B 9；无记忆 1 `[我们实测]` |
| GMP（2026，2604.18933） | DiT 扩散策略 | 每段 8 个**带噪**动作 token + 1 个 SigLIP2 MAP 图像 token，push_cube 30 段 / 240 步 | 每层 cross-attn + 二值门 | Iterative Pushing 93.7；历史动作不加噪 82 vs 加噪 97；无去模态消融 `[论文报告]` |
| RoboMME（2026，2603.04639） | π0.5 | (1) 过去动作拼进语言 token；(2) 视觉 token 记忆 | 上下文 / 调制 / 专家 | 过去动作 17.93 → 19.73；视觉记忆 44.51；历史本体无一致提升 `[论文报告]` |
| MemBodied（2026，2609.28256） | π0 / π0.5 + 关联记忆 | 执行后的下一帧视觉（到 patch 处 stop-grad）⊕ 动作 chunk 求和 | 门控 delta rule 写，逐层读 | 两者 46.7 / 只视觉 42.7 / 只动作 34.7 `[论文报告]` |
| PTP（2025，2505.09561） | 扩散策略 | 过去观测；辅助预测过去动作 | 附录再加 16 步过去动作输入 | 扩散策略"低估"过去动作（与 copycat 相反）；只加过去动作输入不涨 `[论文报告]` |
| FIVE-VLA（2026，2609.18623） | 驾驶 VLA | 显式：过去 3 / 10 个自车位置；RAM：上一步的隐式动作 token | MLP → LLM token；RAM 两层注意力 | 显式：开环好、闭环 73.0 → 64.4 / 70.0；RAM 77.3 `[论文报告]` |
| CAMP（2026，2606.21188） | DP + LSTM 记忆 | 输入 (第三视角图像特征, proprio, 上一步动作)，目标 = 过去动作的 DCT 系数 | VQ 离散码拼进条件 | Multi-Goals 94；去 VQ 60；从零联合训 66 `[论文报告]` |
| UniVLA（2025，2505.06111） | VLA | 历史**隐动作**（由视频帧对推出） | 拼进指令 token | LIBERO-Long 88.1 → 92.0，R2R 30.6 → 47.1 `[论文报告]` |
| LingBot-VA（2026，2601.21998） | 自回归视频-动作模型 | 交错的视频 token 和动作 token（动作经 MLP），全历史 KV cache | 因果注意力 | 把动作历史当持久记忆的一部分；本轮未见去动作消融 `[论文报告 / 待核实]` |
| MemoryWAM（2026，2606.20562） | WAM（CoCo 同源） | anchor 帧 + 最近 4 帧 + 每帧 8 gist | 注意力 mask | 只在 Swap T 上为对齐 LingBot-VA 加了动作历史 `[论文报告]` |
| MemoryVAM（2026，2606.20679） | 视频策略（VPP / Cosmos） | 每帧 CLIP 特征 → Perceiver 记忆 token | 同时注入视频骨干和动作头 | LIBERO-Mem：无记忆 5.0，只注入动作头 7.5，只注入骨干 28.5，两处 42.5 `[论文报告]` |
| Zeva（2026，2608.30880） | Cosmos3 + 记忆 | CTE 吃 (画面, 执行动作, 状态变化)；BIT / PIM 存画面算出的 effect + phase | prompt prefix | 代码里有意不让动作进 effect 头（防照抄坍缩）`[本地代码]` |
| de Haan 2019 / Wen 2020 / Seo 2023 | BC | 观测历史（含过去动作信息） | — | copycat / 因果混淆；对策：干预、对抗信息瓶颈、条件独立正则 `[待核实细节]` |
| GAP（2026，2602.12032） | 视觉 + 本体策略 | 当前本体 | — | 本体主导优化、压制视觉；按阶段调低本体梯度 `[论文报告]` |
| TraceVLA / RT-Trajectory / LLARVA / HAMSTER | VLA | 末端或点轨迹画到图上 | 图像通道 | "画上去"是另一条路；具体增益 `[待核实]` |
| ACT / DP / π0 / π0.5 / OpenVLA / OpenWAM | BC / VLA / WAM | 当前（DP 为 2 帧）观测，不含动作历史 | — | 默认不用动作历史；是否给出理由 `[待核实]`（OpenWAM 只看当前 1 帧 clean latent：`[本地代码]`） |

---

## 1. 动作历史怎么喂

### 1.1 四种做法

| 类别 | 代表 | 本质 |
| --- | --- | --- |
| (a) 过去动作直接当 token / 经 MLP 加到特征 | GMP、LingBot-VA、CoCo 动作专家、RoboMME 的"π0.5 w/ past actions"、FIVE-VLA 显式基线、PTP 附录 A.3、ICRT、RMA、Decision Transformer、我们 | 把"我做过什么"当输入 |
| (a′) 过去动作当**监督目标**而非输入 | PTP（预测过去动作）、CAMP（记忆重建过去动作 DCT） | 逼表示保留历史，不给"照抄"的直接通道 |
| (b) 画到图上 | TraceVLA、RT-Trajectory、LLARVA、HAMSTER | 历史以图像空间里的轨迹出现 |
| (c) 只用本体 / 观测历史 | DP（To=2）、GMP 的 lh-DP 基线、robomimic BC-RNN、Octo、RT-1 | 不喂动作指令，喂状态或画面 |
| (d) 明确不用 | ACT、π0 / π0.5、OpenVLA、OpenWAM、MemoryWAM（多数任务）、MemoryVAM | 单帧或短窗口 |

### 1.2 (a) 过去动作当输入

**GMP**（Gao, Liu, Li, Song；2604.18933；代码 `RSS/gated-memory-policy`）——用户问的"它怎么编码历史"，本轮逐行核对：

| 维度 | GMP 的做法 | 出处 |
| --- | --- | --- |
| 放什么 | 每条历史 = 该段动作 chunk 的**前 8 步**（`history_action_num_per_chunk: 8`，即执行的部分）+ 该段 1 帧图像的 SigLIP2 特征（MAP 池化成 1 个 768 维 token） | `configs/workspace/policy/diffusion_memory_transformer.yaml`；论文 §III-B |
| 相对 / 绝对 | 和当前要预测的动作同一种表示（push_cube 是 10 维绝对位姿），经同一个 `action_decoder.encode` 归一化 | `policies/history_denoising_policy.py:571-583` `[本地代码]` |
| 编码 | 与当前带噪动作**共用** `action_projector`，再加当前动作 token 的位置编码和 sincos 历史时间编码；图像特征走单独的 projector | `models/denoising_networks/memory_transformer.py:420-450` `[本地代码]` |
| 噪声 | 训练：历史动作按"比当前去噪步少一步"加噪（`last_step`）；推理：缓存每一段在每个去噪步的中间结果，第 k 步用各历史段第 k 步的带噪版本 | `history_denoising_policy.py:280-300, 617-626` `[本地代码]`；论文 Finding 6 |
| 内容来源 | 训练用示教录制的动作；部署用策略自己的去噪中间结果（不是执行后的真实动作） | 同上 |
| 注入 | 每个 transformer block 一路 history cross-attention，经门控加回残差 | 论文 Fig. 2 |
| 长度 | push_cube `max_history_len: 30`；论文说 GMP 用 240 步（覆盖 2 次完整尝试），基线用 120 步（再长反而变差） | `configs/task/push_cube.yaml`；论文附录 T4 |
| 结果 | Iterative Pushing：nh-DP 2.0、mh-DP 3.7、mh-PTP 1.3、lh-DP 29.7、lh-PTP 56.7、BC-RNN 48.7、**GMP 93.7**；噪声消融 82 / 83 / 84 / **97**；门在 58% 的时间关着 | Fig. 8b、Fig. 15、Finding 3 `[论文报告]` |
| 没做的 | 去掉动作 token 或去掉图像 token 的消融 | 通读全文未见 |

GMP 论文里与本体历史有关的两句原话 `[论文报告]`：真机 Continuous Place Back 上"history proprioceptions readily go out of distribution, leading to a 0% success rate, thus we only keep the history images as input"；Iterative Casting 上长历史 DP"fails to include past proprioceptions due to real-world noise, leading to severe jittering with a 0% success rate"。——本体 / 动作类历史在部署时出分布，是 GMP 自己踩过的坑。

**LingBot-VA**（Li, Zhang, Luo 等；2601.21998）：自回归视频-动作模型，每帧视频 token 后面接 τ 个动作 token（动作经轻量 MLP 投到视频 token 维度），全序列因果注意力 + KV cache 当持久记忆；原文说"动作历史编码了本体的位形轨迹"，并在视频历史上加 flow-matching 同款噪声以便推理时只部分去噪 `[论文报告]`。本轮没找到它去掉动作历史的消融 `[待核实]`。

**CoCo / MemoryWAM 的动作专家**：代码里动作序列是 state token + 16 步动作历史 + 16 个带噪动作，`action_history_enabled` 默认 true（`coco_pretrain_memory/memory_causal_wan/config.py:50,59`）`[本地代码]`；但 MemoryWAM 论文说"除 Swap T 外都不用动作历史"，Swap T 上加它只是为了和 LingBot-VA 公平比 `[论文报告]`。CoCo push_cube 对照线也没开（`coco-push-cube/docs/01` 第 36 行）。

**RoboMME 的 "π0.5 w/ past actions"**（Dai 等；2603.04639）：把过去动作拼进语言 token（仿 UniVLA），16 任务 × 50 集、三次运行平均：π0.5 17.93 → 19.73；同一 benchmark 上视觉记忆 FrameSamp+Modul 44.51，MemER 42.38 `[论文报告]`。

**FIVE-VLA 的显式动作历史基线**（Oksuz 等；2609.18623）：过去 L ∈ {3, 10} 个二维自车位置（转到当前自车坐标系），每个经 MLP（2→256→512→896）变成一个 LLM token；训练和开环评测用录制的历史，闭环用模型自己开出来的历史。结果见 §0.1 第 3 条 `[论文报告]`。它最终用的 RAM 不喂原始动作，而是喂上一步的**隐式动作 token**。

**UniVLA**（Bu 等；2505.06111）：把历史**隐动作**（由相邻视频帧推出的 VQ 码，不是控制指令）映射进词表、拼在指令后。LIBERO-Goal 95.0 → 95.6、LIBERO-Long 88.1 → 92.0、R2R 30.6 → 47.1 `[论文报告]`。注意它的"动作"是从画面变化里抽出来的，更接近"效果"而不是"指令"`[推断]`。

**PTP 附录 A.3**（Torne, Tang, Liu, Finn；2505.09561）：在观测历史之外再给扩散策略输入过去 16 步动作，不加 PTP 时"adding past actions in the observation doesn't improve performance"`[论文报告；Fig. 14 的具体数字本轮没取到]`。

**ICRT**（Fu 等；2408.15980）、**RMA**（Kumar 等；2107.04034）、**Peng 2018**（1710.06537）、**Decision Transformer**（2106.01345）：分别是"提示轨迹里含动作 token"、"用过去状态-动作历史估计摩擦等外参"、"LSTM 策略吃过去动作做动力学随机化迁移"、"(回报, 状态, 动作) 序列建模"的代表 `[待核实细节]`。RMA / Peng 2018 是"动作历史用于系统辨识"的正面例子——但它们的历史是**状态-动作对**（含动作造成的结果），不是只有动作 `[推断]`。

**实时 chunking 一类**（RTC，Black 等；2506.07339）：用上一个 chunk 已承诺的动作做前缀条件，目的是 chunk 之间的连续性，不是记忆 `[待核实细节]`。

### 1.3 (a′) 过去动作当监督目标

- **PTP**：扩散策略从过去观测预测"过去 + 未来"动作。它用"动作可预测性比"（只用上一步动作预测当前动作的误差，策略 rollout 与专家之比）诊断：回归式策略 > 1（copycat），扩散策略显著 < 1，非 PTP 基线比专家弱约 10–100 倍；PTP 在长时程任务上接近满分，真机平均 70% vs 基线 15% / 近 0 `[论文报告]`。
- **反面意见**：Agarwal 等（2606.16447，"Training and Evaluating Diffusion Policies with Long Context Lengths"）重做后认为"朴素加长上下文没有文献说的那么脆"，UNet + cross-attention 条件方式下单任务长上下文也能高成功率，并且 PTP 的收益和"冻结观测编码器"互相纠缠 `[论文报告]`。
- **CAMP**（Wang 等；2606.21188）：LSTM 记忆吃（第三视角图像特征、proprio、上一步动作），目标是整段过去动作的前 K 个 DCT 系数，隐状态再 VQ 离散后给 DP 当条件。Multi-Goals 94%；去 VQ 60%（"动作头按轨迹身份取值，不泛化"），重建目标换原始航点 66%、DFT 64%，从零联合训练 66%，预训练后冻结 80% `[论文报告]`。

### 1.4 (b) 画到图上

TraceVLA（Zheng 等；2412.10345）在当前图像上叠加过去若干帧的点轨迹；RT-Trajectory（Gu 等；2311.01977）用手绘 / 回放的轨迹草图做条件；LLARVA（Niu 等；2406.11815）让模型预测 2D 视觉轨迹；HAMSTER（Li 等；2502.05485）由高层 VLM 画路径给低层策略 `[待核实：各自增益、轨迹长度、画的是末端还是物体点]`。RoboMME 把"点轨迹"归为符号记忆的一种（引 HistRISE）`[论文报告]`。

对 push_cube 的含义 `[推断]`：画动作轨迹没用（推的方向恒定，只有速度不同）；如果要"画"，应该画**效果**——把前几推的落点标到当前帧上。这是一个便宜又有说服力的对照（§5.2 第 6 条）。

### 1.5 (c) 只用本体 / 观测历史

- **Diffusion Policy**（Chi 等；2303.04137）默认观测步长 2 `[待核实：原文对更长观测历史的说法]`。
- **GMP 的基线**：mh-DP / lh-DP 输入 16 / 120 步 proprio + 图像；真机上本体历史出分布导致 0%，只能去掉 `[论文报告]`。
- **RoboMME**：附录脚注"试过加历史本体状态，没有一致提升，所以感知记忆只放视觉 token"`[论文报告]`。
- **Do You Need Proprioceptive States?**（Zhao 等；2509.18644）：本体输入让策略过度依赖状态、过拟合示教轨迹、空间泛化差，去掉本体（配合相对末端动作 + 广角腕相机）泛化显著更好 `[论文报告：摘要]`。
- **When Absolute State Fails**（Alvarez 等；2605.13067）：比较本体编码方式，"episode 内相对坐标系"在性能与鲁棒性之间最好 `[论文报告：摘要]`。与"动作历史用相对还是绝对"直接相关。
- robomimic BC-RNN（2108.03298）、Octo（2405.12213）、RT-1（2212.06817）、RoboVLMs（2412.14058）、CronusVLA（2506.19816）、ContextVLA（2510.04246）的多帧历史消融 `[待核实]`。

### 1.6 (d) 明确不用

- **OpenWAM-Alpha**：窗口里唯一的 clean 内容是当前一帧，推理无跨调用状态 `[本地代码：memory-openwam/DESIGN.md §1，引 policy.py:84-102]`。
- **ACT**（2304.13705）、**π0**（2410.24164）、**OpenVLA**（2406.09246）：只用当前观测（OpenVLA 不含本体）`[待核实：原文是否说明不用历史的理由]`。
- **MemoryWAM / MemoryVAM**：记忆只有画面（见 §0.2）。
- Workspace Models（Dashora 等；2609.20820）在引言里概括了"大模型不用历史"的通行理由：朴素加长观测历史会带来泛化误差，无关历史帧让行为锁定到与当前动作的伪相关上，并让模型遇到训练分布外的历史 `[论文报告]`。

### 1.7 设计维度对照：我们 vs 几个用到动作的系统

| | 我们（F-noise / K2n） | GMP | Zeva | MemBodied | FIVE-VLA 显式基线 | CAMP |
| --- | --- | --- | --- | --- | --- | --- |
| 动作内容 | 每槽 16 步执行指令（10 维位姿）+ 10× 逐步差分 | 每段前 8 步动作（策略自己的去噪中间结果） | 4 步一段的执行动作（主流右移一格；16 步用于 effect_pre） | 该 chunk 动作求和 | 过去 3 / 10 个自车位置 | 上一步动作（逐步喂 LSTM） |
| 相对 / 绝对 | 与动作表示一致（增量模型用 state 统计量归一化） | 与当前动作同表示 | 原始 8 维关节指令 | 原始 | 转到当前自车系（相对） | 绝对末端目标 |
| 和画面怎么结合 | MLP 输出**加到**同槽 8 个 gist 上 | 与图像 token 并列做 cross-attn 的 KV | 动作只进 CTE；存进记忆的 effect_post 只由画面算 | 下一帧视觉 ⊕ 动作和 | 单独的 LLM token | LSTM 输入里拼接 |
| 初始化 | 输出层零初始化 | xavier | — | — | — | — |
| 训练时扰动 | offset 0.02 + drift 0.04 + 整段 dropout 0.2 | 与去噪步对齐的扩散噪声（推理也加） | —（effect 头去掉动作） | 视觉路径 stop-grad | 无 | VQ 离散化 |
| 部署来源 | 服务器记录的执行指令 | 自己的去噪中间结果 | 执行动作 + 实际画面 | 执行动作 + 实际画面 | 闭环自车估计 | 执行动作 |
| 结论 | 接力：被忽略；从零：成捷径 | 可用（加噪后） | 刻意不存动作 | 动作有小幅补充 | 闭环变差 | 可用（强正则 + 分阶段） |

---

## 2. 已知失效模式与对策

### 2.1 现象谱系

| 名称 | 出处 | 要点 |
| --- | --- | --- |
| 因果混淆（causal confusion） | de Haan, Jayaraman, Levine 2019（1905.11979） | 输入里多了与专家动作相关但非原因的量（典型：上一步动作），BC 反而变差；对策是基于干预（专家查询或环境回报）挑出正确的因果图 `[待核实数字]` |
| copycat | Wen 等 2020（2010.14876） | 观测历史里泄漏了过去动作信息，策略学成"复制上一步动作"；对策：对抗式信息瓶颈，让历史表示预测不出上一步动作 `[待核实数字]` |
| 关键帧 / priming | Wen 等 2021（2106.06452）；Wen 等 2022（ICML，Fighting Fire with Fire） | 按"动作变化点"加权损失；用关键信息先"引导"网络避开捷径 `[待核实]` |
| 残差动作预测 | Chuang 等 2022（2207.09705） | 历史分支与单帧分支分工、预测残差动作，减少 copycat `[待核实细节]` |
| 过去动作泄漏正则（PALR） | Seo 等，NeurIPS 2023 | 用条件独立性正则阻止历史表示携带过去动作信息 `[论文报告：摘要]` |
| 时间相关噪声下的因果 IL | Swamy 等 2022（2202.01312） | 专家动作带时间相关噪声时 BC 学到伪相关；用工具变量（过去状态）纠正 `[待核实细节]` |
| latching（锁定） | Swamy 等 2022（2208.02225，Sequence Model IL with Unobserved Contexts） | 有未观测上下文（如摩擦）时，离线序列模型 BC 会锁定在自己的过去动作上；在线 / 交互式方法能避免 `[待核实：定义与条件]`。**设定与 push_cube 最像** |
| 自我暗示妄想（auto-suggestive delusion） | Ortega 等 2021（2110.10819，DeepMind） | 序列模型把**自己的**动作当成"知道隐变量的专家的动作"去推断隐变量；对策是把自己的动作当干预而非观测 `[待核实细节]` |
| 惯性问题 | Codevilla 等 2019（1904.08980） | 输入车速后模型学成"速度 0 就不动"`[待核实]` |
| past motion dropout | ChauffeurNet，Bansal 等 2018（1812.03079） | 训练时随机丢掉过去轨迹，防照抄 `[待核实：丢弃比例]` |
| 自车状态捷径 | Li 等 CVPR 2024（2312.03031）；PlanTF，Cheng 等（2309.10443，状态 dropout 编码器） | 开环规划指标可被自车状态单独刷高；对策是对状态做 dropout `[待核实细节]` |
| 本体主导 / 模态压制 | GAP，Lu 等 ICLR 2026（2602.12032） | 运动转换阶段视觉几乎不起作用；本体降损失快、主导优化；按阶段概率调低本体梯度 `[论文报告]` |
| 开环好、闭环差 | FIVE-VLA 2026（2609.18623） | 显式自车历史：开环 ADE 更好、闭环 SR 更差，作者称为 copycat 捷径 + 协变量偏移 `[论文报告]` |
| 反向：低估历史 | PTP 2025（2505.09561） | 扩散策略的动作时间依赖比专家弱 10–100 倍——不是抄太多，是用太少 `[论文报告]` |
| 历史本体出分布 | GMP 2026 | 真机长历史 DP 的本体历史出分布，0% `[论文报告]` |

### 2.2 为什么会"一个通道吃掉另一个"：ML 侧的机制文献

- 多模态网络更容易过拟合、一个模态压制另一个：Wang, Tran, Feiszli 2019（1905.12681）；Huang 等 ICML 2022 "Modality Competition"（2203.12221）给出可证明版本；Du 等 2023（2305.01233）的单模态特征学习不足；Peng 等 CVPR 2022（2203.15332）用 OGM-GE 按模态调梯度 `[待核实细节]`。
- 梯度饥饿 / 简单性偏置 / 捷径学习：Pezeshki 等 2021（2011.09468）、Shah 等 2020（2006.07710）、Geirhos 等 2020（2004.07780）、Hermann & Lampinen 2020（2006.12433，先学会的特征会压制后学的冗余特征）`[待核实细节]`。
- 机器人侧的直接证据就是 GAP（本体信号降损失更快 → 主导优化）`[论文报告]`。

用到我们身上 `[推断]`：动作历史 160 维、干净、对第 3–6 推几乎决定性（条件标准差 1.76 / 0.68 / 0 / 0），是典型的"易学特征"。谁先把损失降下去谁赢：
- 接力（F-noise、D16，从 gate0 起）：画面记忆已经能决定推速，动作 MLP 从零输出起步，梯度弱 → 学成近常数偏置（`‖MLP 随历史变化部分‖/‖gist‖` 1.1 / 0.6，换历史迁移率 0.00）。
- 从零（K2n）：两条通道同时从零学，动作历史先学会 → 画面被压制（该比值 31，换画面迁移率 0.001）。
- 可证伪的预测：K2n 配方里把动作 MLP 的梯度按 GAP / OGM-GE 的方式调低，或把历史 dropout 提到 0.5–0.8，应该回到 N 的水平；反之，在 N 上"延后加入"历史（CAMP 式分阶段）应该和 F-noise 一样被忽略。

### 2.3 对策清单 × 和我们做法的关系

| 对策 | 代表 | 与我们的关系 |
| --- | --- | --- |
| 整段历史 dropout | ChauffeurNet、PlanTF | **等价**于我们的 `action_history_dropout=0.2`（整段置零）。文献里常见的比例更高 `[待核实]`；K2n 在 0.2 下仍走了捷径 |
| 输入噪声（常数偏移 / 漂移） | 通用数据增强；GameNGen 的上下文帧加噪（2408.14837，`[待核实细节]`） | **等价**于我们的 offset 0.02 / drift 0.04。只让历史"不精确"，不让它"没信息"，挡不住以历史为主路 `[推断]` |
| 与去噪步对齐的历史噪声 | GMP（Diff Noising）；相关：Diffusion Forcing（2407.01392）、History-Guided Video Diffusion（2502.06764） | **不同**：噪声随流时间变化，训练和推理都加；去噪早期历史动作近乎纯噪声，粗决策被迫走图像。GMP 自测 82 → 97 `[论文报告]`。我们没试过，是最该补的一条（§5.2） |
| 残差 / 增量预测 | Chuang 2022 | 部分相关：我们的"增量动作"是输出表示的改变，目的不同（精度），且当初"历史与增量输出同构导致照抄"的假说已被偏移测试推翻 `[我们实测]` |
| 对抗信息瓶颈 / 条件独立正则 | Wen 2020、Seo 2023 PALR | **没做**。要求历史表示预测不出过去动作——对 push_cube 不合适，因为过去推速本身就是有用信息 `[推断]` |
| 关键帧加权 | Wen 2021 | 近似于我们试过的"推的步 loss ×5 / ×10"（crit5 / crit10，没帮助）`[我们实测]` |
| 在线 / DAgger / 自己的 rollout 训练 | Swamy 2022、Spencer 2021（2102.02872）；视频侧 Self Forcing（2506.08009） | **没做**。K2n 的问题恰好出在闭环自己的历史（开环清零无害、闭环清零 1%），这类对策最对症 `[推断]` |
| 把自己的动作当干预 | Ortega 2021 | 没做；落地方式可以是"历史只给执行后观测到的效果，不给指令"（Zeva 的做法） |
| 只给效果 / 状态，不给指令 | Zeva（effect_post 只由画面算）、MemBodied（下一帧视觉 ⊕ 动作）、IRP（2203.00663，动作变化 → 轨迹变化） | 与我们的"只要画面记忆"同方向 |
| 离散化 / 瓶颈 | CAMP 的 VQ（去掉 60 vs 94） | 没做；我们零初始化 MLP 的输出范数从零长到默认初始化量级（W₂ 19.9 / 43.0 / 22.4），没有瓶颈 `[我们实测]` |
| 分阶段：先视觉、后历史 | CAMP、FIVE-VLA | 我们的 F-noise（gate0 起）事实上就是分阶段，结果是历史被忽略 |
| 调低易学模态的梯度 | GAP、OGM-GE | 没做；是检验 §2.2 解释的直接实验 |
| action chunking 本身 | ACT、DP、BID（2408.17355）、Zhang & Simchowitz 等（2507.09061） | 常被说成"不用输入过去动作也能表达时间相关性"的替代方案 `[待核实：各文原话]`。我们一直用 chunk，这条不区分 |

---

## 3. 记忆机制

### 3.1 分类表

| 工作 | 记忆里放什么 | 压缩 / 长度 | 评测与"必须记忆"的证据 | 动作 vs 画面消融 |
| --- | --- | --- | --- | --- |
| GMP（2604.18933） | 带噪动作 + 1 图像 token / 段 | cross-attn 缓存，push_cube 30 段；Match Color 延迟版到 6000 帧 | Iterative Pushing nh-DP 2.0 vs 93.7 | 无 |
| MemoryWAM（2606.20562） | anchor 2 帧 + 最近 4 帧 + 每帧 8 gist（120 token → 8，压缩 15×） | 注意力 mask；gist KV 永不淘汰 | RMBench 83.0；去 gist 掉得最多 | 动作历史只用于 Swap T |
| **Memory-OpenWAM（我们）** | anchor + 每 latent 8 gist（+ 可选动作 MLP） | 最多 40 个 latent | 无记忆 1、只留 anchor 0、打乱 0 vs 85 | 有（本项目的 A / B / zero_actions） |
| MemoryVAM（2606.20679） | 每帧 CLIP 全局特征 → Perceiver 记忆 token；另有完成度门 | T_max 截断 | LIBERO-Mem 5.0 → 42.5 | 无动作；有注入位置消融 |
| MemBodied（2609.28256） | 关联矩阵存 (下一帧视觉, 动作和)；另有首帧 anchor | 固定大小，门控 delta rule | RMBench 5 任务 50.0，stateless 的 7.81 倍 | 有：46.7 / 42.7 / 34.7 |
| CAMP（2606.21188） | LSTM 隐状态（输入含图像、proprio、上一动作），VQ 离散 | 固定 | Multi-Goals DP 26–56 vs 94 | 记忆以重建过去动作为目标 |
| RoboMME（2603.04639） | 符号（语言子目标）/ 感知（帧采样、token 丢弃）/ 循环（TTT、RMT）三类 14 个变体 | — | 16 任务；无单一方案通吃 | 过去动作 19.73 vs 视觉 44.51 |
| SimpleMemVLA（2609.05533） | 最近 T_w 秒原始头相机视频，走骨干原生视频通道；子任务句子是到动作头的唯一通道 | 60 s ≈ 5.6k token | RMBench / RoboMME / MIKASA / RoboMemArena | 无动作（动作头只收当前本体） |
| MemER（2510.20328） | VLM 从近期帧里选关键帧 + 符号子目标 | 关键帧缓冲 | RoboMME 42.38 | 无动作 |
| MemoryVLA（2508.19236） | 感知 / 认知 token 记忆库，检索 + 门控融合 | 记忆库 | GMP 称在 MIKASA 上比它高 26.6 | 无动作 `[待核实]` |
| SAM2Act（2501.18564） | SAM2 式记忆库（热图） | — | MemoryBench | 无动作 `[待核实]` |
| LingBot-VA（2601.21998） | 全部历史视频 + 动作 token 的 KV | 不压缩 | 真机 + 仿真 | 未见 `[待核实]` |
| Zeva（2608.30880）/ Zeva-Ego（2609.24411） | BIT：最近 4 个 effect_post；PIM：(phase, effect) 原型，容量 64、top-4、合并阈值 0.85 `[本地代码]` | 非参数检索 | RoboCasa365-Atomic5 76.8（数字取自 RSS/PLAN_V2.md 的核实记录）；自进化案例 | 代码有意把动作挡在 effect 外 |
| Workspace Models（2609.20820） | 训练时用 VLM 选出显著图像块，蒸馏进"工作区 token" | 每个时间步一个 workspace token，动作头读其短历史 | 仿真 + 真机记忆任务 | 无动作 |
| DSSP（2605.14598）/ AEM（2606.12499） | SSM 压缩全部观测历史 / Mamba 压缩交错的视觉-动作历史 | 单向量 | RoboTwin2.0、RMBench | AEM 输入含动作 `[待核实：是否消融]` |
| Long-VLA（2508.19958）、RoboMemory（2508.01415）、HAMLET、EchoVLA（2511.18112）、Adaptive Working Memory Recoding（2512.24638） | — | — | — | `[待核实]` |

### 3.2 压缩式 / memory token

Gist tokens（Mu, Li, Goodman 2023；2304.08467）把 prompt 压成少量 gist token，后续 token 只能看 gist；Recurrent Memory Transformer（Bulatov 等 2022；2207.06881）用跨段传递的 memory token。MemoryWAM 的 gist 就是前者在视频上的用法：每帧 8 个 gist 读本帧和历史，之后的视频 / 动作 token 只看 gist `[论文报告]`。视频 LLM 的记忆 token 工作（MA-LMM、MovieChat、Flash-VStream 等）本轮没核实 `[待补]`。

### 3.3 世界模型策略里的历史帧

| 工作 | 历史用法 |
| --- | --- |
| OpenWAM（2609.07398） | 当前 1 帧 clean latent + 未来 noisy latent，无跨调用状态 `[本地代码]` |
| MemoryWAM | 滑窗 4 帧 + anchor + gist `[论文报告]` |
| LingBot-VA | 全历史视频 + 动作 KV；视频历史加噪以便部分去噪 `[论文报告]` |
| MemoryVAM | VPP（SVD UNet）/ Cosmos-RF 骨干，最近 4 帧观测上下文 + 记忆 token 双注入 `[论文报告]` |
| UVA（2503.00200）、UWM（2504.02792）、GR-1（2312.13139）、GR-2（2410.06158）、VPP（2412.14803）、Cosmos Policy、Genie Envisioner | 历史帧数与是否 mask `[待核实]` |

MemoryVAM 的注入位置消融对我们有直接参考价值：记忆只给动作头 7.5、只给视频骨干 28.5、两处都给 42.5（无记忆 5.0）`[论文报告]`。我们的 gist 在视频侧、动作头经联合注意力读，属于"两处都能用"的结构。

---

## 4. 与我们结论最接近的证据

### 4.1 我们的结论（回顾，`[我们实测]`）

| 配置 | 成功率（100 集） | 归因 |
| --- | --- | --- |
| N：从 foundation 起、增量、无动作历史、16 ep | 84（单次 86） | — |
| K2n：N + 动作历史 + 扰动 | 34；step 4000 置零历史 1 | 换历史迁移率 0.27（38% 窗口 > 0.25），换画面 0.001；‖MLP‖/‖gist‖ 45.6 |
| E12：gate0 起、增量、无历史、+12 ep | 85（step 3000 93） | — |
| F-noise：gate0 起、增量 + 动作历史 + 扰动、+8 ep | 77；置零 73 | 换画面迁移率 1.36，换历史 0.00 |
| D16：绝对 + 动作历史、+16 ep | 51（无历史的 cont8ep 49） | 换画面 1.37，换历史 0.00 |
| B：F-noise 配方，历史槽画面换首帧（只剩动作历史） | 9（单次 11） | — |
| 无记忆（同配方） | 1 | — |

同一 ckpt 重复评测相差 5–8 点，10 点以内不下结论。F-noise 77 vs E12 85 训练量不同（8 vs 12 ep），**缺 E8**。

### 4.2 "画面历史够用、动作历史几乎不加分"

| 证据 | 数字 | 与我们的对应 |
| --- | --- | --- |
| RoboMME | π0.5 17.93 → +过去动作 19.73；视觉记忆 44.51；历史本体无一致提升 | F-noise 置零 73 vs 77 |
| PTP 附录 A.3 | 加过去 16 步动作输入不涨 | 同上 |
| MemBodied | 画面 + 动作 46.7 vs 只画面 42.7（+4）；两个任务上动作只加 2、4 点 | 同上 |
| MemoryWAM / MemoryVAM / MemER / SimpleMemVLA | 记忆只放画面也能做到 SOTA | N 84 / E12 85–93 不用动作历史 |
| GMP | 真机本体历史出分布 → 0%，只留图像 | 部署端历史归一化 bug（F 11 → 57） |

### 4.3 "动作 / 本体历史成捷径、闭环崩"

| 证据 | 数字 / 原话 | 与我们的对应 |
| --- | --- | --- |
| FIVE-VLA | 显式历史：开环 ADE 0.549 → 0.358，闭环 SR 73.03 → 70.00 / 64.39 | K2n：开环清零无害、闭环清零 1% |
| GAP | 本体"降损失更快 → 主导优化、压制视觉" | K2n 换画面迁移率 0.001 |
| CAMP | 去 VQ 60 vs 94（"按轨迹身份取值"）；从零联合 66 vs 分阶段 94 | K2n 34 vs 接力 F-noise 77 |
| GMP 噪声消融 | 干净历史动作 82 vs 扩散噪声 97；"过度依赖干净历史动作" | 我们的扰动是固定幅度、非扩散对齐 |
| Zeva 代码注释 | effect 头喂执行动作 → 照抄动作条件编码 → 秩一坍缩 | 同一种"低维动作通道吃掉其余"的现象 |
| de Haan / Wen / Seo / Swamy / Ortega | 经典 copycat、latching、delusion | 理论框架 `[待核实细节]` |

### 4.4 归因方法：有没有人做过"换历史 / 换画面"

- **Counterfactual Memory Audit**（Zhang, Xiang, Chen；2609.27247，2026-09-23）：在"经核实完全相同的当前输入"上交叉两段合法历史，用同一随机性查询冻结策略，再把每个动作放到两种世界里打分，分出"敏感性 / 选对分支 / 匹配世界里的物理价值 / 逐对可靠性"四级。Mem-0 的 Put Back：每一对都改变动作，但只有 20/64 对完全可靠；Swap 决策点：动作都变了，两种记忆却选了同一个分支；替换历史库会把行为引向被替换的内容，恢复 4096 字节的受保护 anchor 能挽回 38.9 点 `[论文报告]`。**这是和我们交换探针最接近的方法论**；它的"敏感 ≠ 选对"正好对应我们"迁移率"（预测变化 / 专家差值）与"单纯档位变化"的区分。我们多了一样它没有的：两个输入通道（画面 vs 动作）的分别交换。
- 动作可预测性比（Wen 2020 提出，PTP 沿用）：只用上一步动作预测当前动作，策略 rollout 与专家的误差之比 `[论文报告]`。可以直接拿来在 K2n / N 的 rollout 上算，量化"抄历史"程度。
- Zeva 服务器自带 BIT `zero` / `shuffled` 两种消融开关（`action_policy_server_robocasa365_zeva_pim.py:986-991`）`[本地代码]`，和我们的 `zero_actions` / `shuffle` 同思路。
- 本轮没找到"画面通道 vs 动作通道分别交换"的已发表归因。

### 4.5 "只给动作历史"的上限

- 已发表：MemBodied 只动作 34.7（只视觉 42.7）`[论文报告]`；RoboMME 过去动作 19.73（无记忆 17.93）`[论文报告]`。
- 我们：B = 9（无记忆 1，画面 + 动作 77）`[我们实测]`。
- 为什么我们的差距大得多 `[推断]`：MemBodied / CAMP 的任务要记的是"我做过什么 / 进度到哪"（动作能直接编码），push_cube 要记的是"上次推完方块停在哪"（效果）。专家是确定的二分查找，v_{k+1} = v_k ± δ_k，符号由第 k 推的落点决定；动作历史 v₁…v_k 只间接编码到第 k−1 推的结果，**最近一推的结果永远不在里面**。实测旁证：第 2 推前所有 episode 的动作历史逐位相同（完全没信息）；给定前几推档位时，第 2 / 3 / 4 推的条件标准差 3.85 / 1.76 / 0.68 档，第 5、6 推为 0（只是重复第 4 推）。按这个分析，只看动作历史的模型第 3、4 推只能猜方向，而成功要求第 4–6 推都在 ±1 档内——个位数是意料之中。K2n 的"二分后段收敛不了"（第 3–6 推离散 ±1.3–1.5 档）也符合"读的是动作历史、缺最近一次落点"。
- 证伪办法：把每推的**落点**（标量，特权信息）当历史喂进去（oracle 效果历史），应接近上限；把"指令 + 落点"成对喂（IRP / Zeva / MemBodied 的思路）也应该好；只给指令则停在 B 的水平。

---

## 5. 对我们论文的启示

### 5.1 负结果怎么定位、引用谁

建议的写法（一句话版）：*在视觉记忆已经能解决任务的世界-动作模型里，显式动作历史是一个冗余但"易学"的通道：接在已训好的视觉记忆上它被忽略（交换历史迁移率 0.00），与视觉记忆从零联合训练时它成为捷径并压制视觉（清零 1%，闭环二分后段不收敛），单独使用时它缺少最近一次交互的结果（9%）。*

引用分工：

| 论点 | 引用 |
| --- | --- |
| 历史 / 过去动作会成捷径（经典） | de Haan 2019、Wen 2020、Seo 2023、Swamy 2022（latching，设定最像）、Ortega 2021 |
| VLA / 2026 年仍在发生 | FIVE-VLA（开环好闭环差）、GAP（本体主导优化）、Do You Need Proprioceptive States |
| 反向：不是抄太多而是用太少 | PTP（及 Agarwal 2026 的不同意见） |
| 动作历史增益小、视觉记忆才是主路 | RoboMME、MemBodied、MemoryWAM、MemoryVAM |
| 加噪 / 分阶段 / 离散化才能让动作历史可用 | GMP（82 → 97）、CAMP（66 → 94、60 → 94）、FIVE-VLA（隐式 RAM） |
| 只存效果、不存指令 | Zeva（代码级证据，需在论文里以其开源代码为据）、IRP |
| 机制 | 模态竞争（Huang 2022、Wang 2019）、梯度饥饿（Pezeshki 2021）、捷径学习（Geirhos 2020） |
| 归因方法 | CMA（2609.27247）、动作可预测性比（Wen 2020 / PTP） |

要避免的说法：不要说"动作历史有害"（D16 51 ≈ cont8ep 49，F-noise 置零 73 ≈ 77，都在噪声内）；也不要沿用早期"copycat 放大"的说法（偏移测试已推翻，F 掉点是部署端归一化 bug）。准确的说法是"冗余、在一种训练顺序下成捷径"。

### 5.2 该补的对照（按性价比排序）

| # | 对照 | 回答什么 | 成本 |
| --- | --- | --- | --- |
| 1 | **E8**：gate0 起、增量、无动作历史、+8 ep（与 F-noise 同步数） | F-noise 77 里有多少是动作历史、多少是训练量 / 正则；没有它，"接力时动作历史被忽略"只能靠归因探针支撑 | 一次训练 |
| 2 | **K2n 的方向复现**：换训练种子，或 dropout 0.5 / 0.8 | K2n 是单次运行；文献常用更高的历史 dropout，0.2 挡不住可能只是比例太低 | 一到两次训练 |
| 3 | **GMP 自己的"只图像 / 只动作 / 两者"消融**（GMP 代码 `include_action_history=False` 与 `history_img_features` 可分别关） | 若 GMP 只图像 ≈ 97、只动作很低，"视觉记忆够用、动作历史冗余"就跨架构成立，并直接回应 GMP 的动作 token 设计；GMP 论文正好缺这个消融 | GMP 模型小；四阶段流水线已有 |
| 4 | **GMP 式扩散对齐噪声的动作历史**：历史动作按当前流时间加噪，训练推理一致 | GMP 能用动作历史是不是靠这个（它自己 82 → 97） | 改 `perturb_action_history` + 部署端 |
| 5 | **落点 oracle 历史 / "指令 + 落点"成对历史** | 验证 §4.5 的解释：瓶颈是"缺最近结果"还是"学不到" | 小：dataloader 加一列 |
| 6 | **效果轨迹画到图上**（把前几推落点标在当前帧） | 用户提的 visual-trace 式历史；也是 TraceVLA 路线在本任务上的合理版本 | 小：只改图像 |
| 7 | **闭环交换探针**（CMA 式：在 rollout 状态上交叉两段历史） | 解释"开环清零无害、闭环清零 1%"的矛盾；也让归因和 CMA 对齐 | 探针脚本已有 |
| 8 | **开环 vs 闭环指标并列**：K2n 与 N 的训练窗口动作误差 vs 成功率 | 若 K2n 开环更准、闭环更差，就是 FIVE-VLA / Wen 2020 那种标准 copycat 特征 | 现有 ckpt 直接算 |
| 9 | **调低动作通道梯度**（GAP / OGM-GE 式）或 N 起延后加入历史 | 检验"模态竞争"解释 | 一次训练 |
| 10 | 主结论对比加评测种子（200 集或两组种子） | 5–8 点噪声下，77 vs 85、73 vs 77 这类差距需要更多集数 | 评测成本 |

### 5.3 竞品里谁把动作历史当卖点，我们的证据能不能回应

| 竞品 | 卖点 | 我们能说什么 | 还缺什么 |
| --- | --- | --- | --- |
| GMP | 记忆 = 带噪动作 + 图像，cross-attn "选对模态" | 同一任务上不用动作历史的视觉记忆就到 84–93；我们的动作历史在接力时被忽略、从零时成捷径 | 不能直接说 GMP 的动作 token 没用——需要 §5.2 第 3、4 条 |
| LingBot-VA | 交错视频-动作 token 的持久记忆 | MemoryWAM 只在 Swap T 上补了动作历史；我们的结果提示动作历史不是 WAM 记忆的必要成分 | 没有 LingBot-VA 的去动作消融 |
| CAMP | "机器人自己的动作历史是高信息量的自监督信号" | 在"要记效果"的任务上只有动作不够（B 9）；CAMP 的记忆输入其实也含图像 | 分清"要记做了什么"vs"要记发生了什么"两类任务 |
| UniVLA | 历史隐动作 | 它的隐动作由画面推出，更像效果而非指令，与我们不矛盾 | — |
| FIVE-VLA | 隐式动作记忆 RAM | 它自己证明了显式动作历史闭环更差，与 K2n 一致 | — |
| Zeva | CTE 吃动作、记忆存效果 | 与我们"画面 / 效果才是主路"一致，而且它的代码里有同类坍缩的记录 | 引用代码注释需谨慎，论文正文是否提到 `[待核实]` |
| CoCo / MemoryWAM | 动作专家带 16 步动作历史（代码默认开） | 我们在同一 gist 设计上测到它冗余或成捷径 | — |

---

## 6. 待补（本轮没查完的）

> 2026-09-28 补记：第 1–4 项的大部分已由**附录 A**（后台子检索）补上：RT-1 Table 13、PTP Table 3、AR-VLA 历史 dropout、Peng 2018 / RMA、DP 附录 B.1、TraceVLA 增益、ChauffeurNet / Chuang / Wen / de Haan 的数字、各基线不用历史的原文措辞。第 5–9 项的大部分已由**附录 B**（第二个后台子检索）补上：MemoryVLA / MemER / SAM2Act / HAMLET / SimpleMemVLA / RoboTTT / μVLA / MEM / VPWEM，GMP 细节与各基线读图值，RMBench / RoboMME / RoboMemArena / MEMOBench，LingBot-VA / MemoryWAM 消融表 / WorldTrace，gist / AutoCompressors / ICAE / 视频 LLM 记忆，OpenWAM-α 只看 1 帧（RoboDojo Memory 9.11）/ Cosmos Policy / UVA / WorldVLA 屏蔽过去动作 / HiMem-WAM / MaP-WAM，Zeva / Zeva-Ego 论文层面的 CTE 与记忆内容。第 1 项（含 Swamy 2022 latching 的精确条件与定理）已由**附录 C**（第三个后台子检索，经典论文全文核实）补上，并附『文献对策 × 我们做法』的逐条对照。仍未查的：Seo 2023 PALR 的 arXiv 号、UVA 论文与代码的矛盾、RoboTTT +23% 的具体指标、MIKASA 观测是否含过去动作、几篇的正式会议名。

1. 经典失效模式论文（de Haan 2019、Wen 2020 / 2021 / 2022、Chuang 2022、Swamy 2022 两篇、Ortega 2021、Codevilla 2019、ChauffeurNet、PlanTF、Ego Status）的具体数字与原文定义，尤其 Swamy 2022 "latching effect" 的精确条件——和 push_cube 最像，写论文前必须读原文。
2. ACT / DP / π0 / π0.5 / OpenVLA / RT-2 / RDT / GR00T 各自"为什么不用历史"的原文措辞；Octo、RT-1、RoboVLMs、ContextVLA、CronusVLA 的多帧历史消融数字；DP 关于观测步长的说法。
3. TraceVLA、RT-Trajectory、LLARVA、HAMSTER 的增益数字和"画的是什么、多长"；2025–2026 的 visual trace 后续工作。
4. ICRT、RMA、Peng 2018 的历史长度与归一化；RTC 与其训练时动作条件化续作（年份与 arXiv 号）。
5. 世界模型策略的历史帧用法：UVA、UWM、GR-1 / GR-2、VPP、Cosmos Policy、Genie Envisioner、WorldVLA（其"屏蔽先前动作的 attention mask"需核实）、Fast-WAM、DIM-WAM（2606.27677）、HiMem-WAM（2606.10363）。
6. 视频 LLM 的记忆 token 工作（MA-LMM、MovieChat、Flash-VStream 等）和流式 VLA / KV cache 工作（StreamVLA 类）。
7. MemoryVLA、SAM2Act、Long-VLA、RoboMemory、HAMLET、EchoVLA、LaMem-VLA（2607.07608）、EventVLA（2606.20092）、FM-VLA（2607.18231，力觉记忆）的记忆内容与"必须记忆"证据。
8. Zeva / Zeva-Ego 论文正文是否有"CTE 不输入动作"的消融；Zeva-Ego within-episode PIM 的存储内容（分支代码本地没有）。
9. PTP 附录 Fig. 14 的具体数字；LingBot-VA 有无去动作历史的消融。
10. Seo 2023 PALR 的 arXiv 号（本轮只核实了 NeurIPS 2023 会议页）。

---

## 7. 参考文献

（作者列到前 3–6 位；arXiv 号均用 arxiv.org/abs 元数据核对过题目与作者。）

**记忆策略与 benchmark**
- Gao, Liu, Li, Song. *Gated Memory Policy: In-Context Memorization and Adaptation.* 2026. arXiv:2604.18933
- Yang, Mu, Wei, Lu, Li, Xu 等. *MemoryWAM: Efficient World Action Modeling with Persistent Memory.* 2026. arXiv:2606.20562
- Jiang, Yu, Chen, Feng, Yang, Gite 等. *MemoryVAM: Integrating Memory into Video Action Model for Robot Manipulation.* 2026. arXiv:2606.20679
- Pala, Majumder, Goh, Yee, Yang, Chen 等. *MemBodied: Recurrent Associative Memory for Vision-Language-Action Models.* 2026. arXiv:2609.28256
- Wang, Yeom, Cao, Zhi, Shinde, Yip. *Remember what you did?: Learning Behavioral Memories for Partially Observable Object Manipulation*（CAMP）. 2026. arXiv:2606.21188
- Dai, Fu, Lee, Liu, Zhang, Yang 等. *RoboMME: Benchmarking and Understanding Memory for Robotic Generalist Policies.* 2026. arXiv:2603.04639
- Chen, Wang, Li, Qin, Shi, Li 等. *RMBench: Memory-Dependent Robotic Manipulation Benchmark with Insights into Policy Design.* 2026. arXiv:2603.01229
- Yin, Xu, Yang, Tam, Liu, Yao 等. *SimpleMemVLA: A Simple but Effective Native-Video Memory for Vision-Language-Action Models.* 2026. arXiv:2609.05533
- Sridhar, Pan, Sharma, Finn. *MemER: Scaling Up Memory for Robot Control via Experience Retrieval.* 2025. arXiv:2510.20328
- Shi, Xie, Liu, Sun, Liu, Wang 等. *MemoryVLA: Perceptual-Cognitive Memory in Vision-Language-Action Models for Robotic Manipulation.* 2025. arXiv:2508.19236
- Fang, Grotz, Pumacay, Wang, Fox, Krishna 等. *SAM2Act.* 2025. arXiv:2501.18564
- Cherepanov, Kachaev, Kovalev, Panov. *Memory, Benchmark & Robots: A Benchmark for Solving Complex Tasks with Reinforcement Learning*（MIKASA）. 2025. arXiv:2502.10550
- Fan, Ding, Bai 等. *Long-VLA.* 2025. arXiv:2508.19958
- Lei, Cai, Yang 等. *RoboMemory.* 2025. arXiv:2508.01415
- Dashora, Chen, Shenfeld, Marangola, Agrawal, Simchowitz. *Workspace Models: Lightweight Robotic Memory via Saliency-Driven Supervision.* 2026. arXiv:2609.20820
- Zhou, Liang, Zhuang 等. *Action-Effect Memory Pretraining for Robot Manipulation*（AEM）. 2026. arXiv:2606.12499
- Guan, Hu, Fang 等. *DSSP: Diffusion State Space Policy with Full-History Encoding.* 2026. arXiv:2605.14598
- Hu, Qiu, Xu 等. *Resolving State Ambiguity in Robot Manipulation via Adaptive Working Memory Recoding.* 2025. arXiv:2512.24638
- Lin, Liang, Lin 等. *EchoVLA.* 2025. arXiv:2511.18112
- Qu, Gao, Hu 等. *Dual Latent Memory in Vision-Language-Action Models for Robotic Manipulation*（LaMem-VLA）. 2026. arXiv:2607.07608
- Yang, Tu, Yang 等. *EventVLA.* 2026. arXiv:2606.20092
- Li, Li, Ma 等. *FM-VLA: Force-based Memory for Vision-Language-Action Models.* 2026. arXiv:2607.18231
- Wang, Gu, Chen 等. *DIM-WAM.* 2026. arXiv:2606.27677
- Sun, Zhang, Cao 等. *HiMem-WAM.* 2026. arXiv:2606.10363

**竞品（Zeva）**
- Chen, Ding, Huang, Li, Wang, He 等. *Zeva: In-Context Causal Learning for Generalizable Embodied Manipulation.* 2026. arXiv:2608.30880（代码：本地 `RSS/Zeva`）
- Huang, Ding, Chen 等. *Zeva-Ego: Egocentric Mid-Training with In-Context Causal Learning for Robot Manipulation.* 2026. arXiv:2609.24411

**动作 / 历史的输入方式**
- Torne, Tang, Liu, Finn. *Learning Long-Context Diffusion Policies via Past-Token Prediction*（PTP）. 2025. arXiv:2505.09561
- Agarwal, Wei, Kargin, Zeng, Becker, Dayi 等. *Training and Evaluating Diffusion Policies with Long Context Lengths.* 2026. arXiv:2606.16447
- Oksuz, Buburuzan, Yao, Dokania. *FIVE-VLA: Fast and EffectIVE Autonomous Driving with Recurrent Action Memory.* 2026. arXiv:2609.18623
- Bu, Yang, Cai, Gao, Ren, Yao 等. *UniVLA: Learning to Act Anywhere with Task-centric Latent Actions.* RSS 2025. arXiv:2505.06111
- Li, Zhang, Luo 等. *Causal World Modeling for Robot Control*（LingBot-VA）. 2026. arXiv:2601.21998
- Fu, Huang, Datta 等. *In-Context Imitation Learning via Next-Token Prediction*（ICRT）. 2024. arXiv:2408.15980
- Kumar, Fu, Pathak, Malik. *RMA: Rapid Motor Adaptation for Legged Robots.* 2021. arXiv:2107.04034
- Peng, Andrychowicz, Zaremba, Abbeel. *Sim-to-Real Transfer of Robotic Control with Dynamics Randomization.* 2017/2018. arXiv:1710.06537
- Chen, Lu, Rajeswaran 等. *Decision Transformer.* 2021. arXiv:2106.01345
- Black, Galliker, Levine. *Real-Time Execution of Action Chunking Flow Policies.* 2025. arXiv:2506.07339
- Zheng, Liang, Huang 等. *TraceVLA.* 2024. arXiv:2412.10345
- Gu, Kirmani, Wohlhart 等. *RT-Trajectory.* 2023. arXiv:2311.01977
- Niu, Sharma, Biamby 等. *LLARVA.* 2024. arXiv:2406.11815
- Li, Deng, Zhang 等. *HAMSTER.* 2025. arXiv:2502.05485
- Zhao, Lu, Zhang 等. *Do You Need Proprioceptive States in Visuomotor Policies?* 2025. arXiv:2509.18644
- Lu, Xia, Wu, Lu, Hu. *When would Vision-Proprioception Policies Fail in Robotic Manipulation?*（GAP）. ICLR 2026. arXiv:2602.12032
- Alvarez, Watanabe, Crook 等. *When Absolute State Fails: Evaluating Proprioceptive Encodings for Robust Manipulation.* 2026. arXiv:2605.13067
- Chi, Burchfiel, Cousineau, Feng, Song. *Iterative Residual Policy.* 2022. arXiv:2203.00663
- Lim, Huang, Chen 等. *Planar Robot Casting with Real2Sim2Real Self-Supervised Learning.* 2021. arXiv:2111.04814

**不用历史 / 多帧的基线模型**
- Zhao, Kumar, Levine, Finn. *Learning Fine-Grained Bimanual Manipulation with Low-Cost Hardware*（ACT）. 2023. arXiv:2304.13705
- Chi, Xu, Feng 等. *Diffusion Policy.* 2023. arXiv:2303.04137
- Black, Brown, Driess 等. *π0.* 2024. arXiv:2410.24164
- Kim, Pertsch, Karamcheti 等. *OpenVLA.* 2024. arXiv:2406.09246
- Kim, Finn, Liang. *Fine-Tuning Vision-Language-Action Models: Optimizing Speed and Success*（OpenVLA-OFT）. 2025. arXiv:2502.19645
- Octo Model Team. *Octo.* 2024. arXiv:2405.12213
- Brohan 等. *RT-1.* 2022. arXiv:2212.06817
- Li, Li, Qian 等. *What Matters in Building Vision-Language-Action Models for Generalist Robots*（RoboVLMs）. 2024. arXiv:2412.14058
- Mandlekar 等. *What Matters in Learning from Offline Human Demonstrations for Robot Manipulation*（robomimic）. 2021. arXiv:2108.03298
- Li, Yang, Chen 等. *CronusVLA.* 2025. arXiv:2506.19816
- Jang, Yu, Kwon 等. *ContextVLA.* 2025. arXiv:2510.04246
- Liu, Hamid, Xie 等. *Bidirectional Decoding.* 2024. arXiv:2408.17355
- Zhang, Pfrommer, Pan, Matni, Simchowitz. *Action Chunking and Exploratory Data Collection Yield Exponential Improvements in Behavior Cloning for Continuous Control.* 2025. arXiv:2507.09061

**世界模型策略**
- Wang, Huang, Li 等. *OpenWAM.* 2026. arXiv:2609.07398
- Li, Gao, Sadigh, Song. *Unified Video Action Model*（UVA）. 2025. arXiv:2503.00200
- Zhu, Yu, Feng 等. *Unified World Models*（UWM）. 2025. arXiv:2504.02792
- Wu, Jing, Cheang 等. *GR-1.* 2023. arXiv:2312.13139
- Cheang, Chen, Jing 等. *GR-2.* 2024. arXiv:2410.06158
- Hu, Guo, Wang 等. *Video Prediction Policy.* 2024. arXiv:2412.14803
- Chen, Monso, Du 等. *Diffusion Forcing.* 2024. arXiv:2407.01392
- Song, Chen, Simchowitz 等. *History-Guided Video Diffusion.* 2025. arXiv:2502.06764
- Valevski 等. *Diffusion Models Are Real-Time Game Engines*（GameNGen）. 2024. arXiv:2408.14837
- Huang, Li, He 等. *Self Forcing.* 2025. arXiv:2506.08009

**失效模式与机制**
- de Haan, Jayaraman, Levine. *Causal Confusion in Imitation Learning.* NeurIPS 2019. arXiv:1905.11979
- Wen, Lin, Darrell, Jayaraman, Gao. *Fighting Copycat Agents in Behavioral Cloning from Observation Histories.* NeurIPS 2020. arXiv:2010.14876
- Wen, Lin, Qian, Gao, Jayaraman. *Keyframe-Focused Visual Imitation Learning.* ICML 2021. arXiv:2106.06452
- Chuang, Yang, Wen, Gao. *Resolving Copycat Problems in Visual Imitation Learning via Residual Action Prediction.* ECCV 2022. arXiv:2207.09705
- Seo, Hwang, Yang, Kim. *Regularized Behavior Cloning for Blocking the Leakage of Past Action Information.* NeurIPS 2023.（arXiv 号待补）
- Swamy, Choudhury, Bagnell, Wu. *Causal Imitation Learning under Temporally Correlated Noise.* ICML 2022. arXiv:2202.01312
- Swamy, Choudhury, Bagnell, Wu. *Sequence Model Imitation Learning with Unobserved Contexts.* NeurIPS 2022. arXiv:2208.02225
- Ortega, Kunesch, Delétang 等. *Shaking the foundations: delusions in sequence models for interaction and control.* 2021. arXiv:2110.10819
- Codevilla, Santana, López, Gaidon. *Exploring the Limitations of Behavior Cloning for Autonomous Driving.* 2019. arXiv:1904.08980
- Bansal, Krizhevsky, Ogale. *ChauffeurNet.* 2018. arXiv:1812.03079
- Cheng, Chen, Mei 等. *Rethinking Imitation-based Planner for Autonomous Driving*（PlanTF）. 2023. arXiv:2309.10443
- Li, Yu, Lan 等. *Is Ego Status All You Need for Open-Loop End-to-End Autonomous Driving?* CVPR 2024. arXiv:2312.03031
- Park, Seo, Liu 等. *Object-Aware Regularization for Addressing Causal Confusion in Imitation Learning.* 2021. arXiv:2110.14118
- Spencer, Choudhury, Venkatraman 等. *Feedback in Imitation Learning: The Three Regimes of Covariate Shift.* 2021. arXiv:2102.02872
- Zhang, Xiang, Chen. *Memory That Changes Action Is Not Memory That Guides It: Counterfactual Auditing of History-Conditioned Robot Policies.* 2026. arXiv:2609.27247
- Vuong, Vu, An, Reid. *Action Tokenizer Matters in In-Context Imitation Learning.* 2025. arXiv:2503.01206
- Wang, Tran, Feiszli. *What Makes Training Multi-Modal Classification Networks Hard?* 2019. arXiv:1905.12681
- Huang, Lin, Zhou 等. *Modality Competition: What Makes Joint Training of Multi-modal Network Fail in Deep Learning? (Provably).* ICML 2022. arXiv:2203.12221
- Du, Teng, Li 等. *On Uni-Modal Feature Learning in Supervised Multi-Modal Learning.* 2023. arXiv:2305.01233
- Peng, Wei, Deng, Wang, Hu. *Balanced Multimodal Learning via On-the-fly Gradient Modulation.* CVPR 2022. arXiv:2203.15332
- Pezeshki, Kaba, Bengio 等. *Gradient Starvation.* 2020. arXiv:2011.09468
- Shah, Tamuly, Raghunathan 等. *The Pitfalls of Simplicity Bias in Neural Networks.* 2020. arXiv:2006.07710
- Geirhos 等. *Shortcut Learning in Deep Neural Networks.* 2020. arXiv:2004.07780
- Hermann, Lampinen. *What shapes feature representations? Exploring datasets, architectures, and training.* 2020. arXiv:2006.12433

**压缩式记忆**
- Mu, Li, Goodman. *Learning to Compress Prompts with Gist Tokens.* 2023. arXiv:2304.08467
- Bulatov, Kuratov, Burtsev. *Recurrent Memory Transformer.* 2022. arXiv:2207.06881

---

## 附录 A · 逐篇核查：动作历史 / 本体历史 / 多帧观测历史的输入方式（子检索，2026-09-28 完成于主文之后）

来源：调研会话派出的后台检索子代理，在主文写完后才交回；内容按其原报告整理，未再二次核对。它自述的核查方式：多数条目打开了 arxiv.org/html 或 ar5iv 全文逐项摘录，**经抓取工具转述、有少量误读风险**；RT-1 Table 13 和 Diffusion Policy 附录 B.1 是下载 PDF 抽文字逐字读的，最可靠；标"图读数"的是从图上估的。本附录覆盖了 §6 待补的第 1、2、3、4 项的大部分。

### A.1 对我们最有用的几条（论文报告）

| 论文 | 证据 | 与我们的对应 |
| --- | --- | --- |
| **RT-1**（2212.06817，Table 13 逐字） | 消融"自回归条件于动作"（仿 Gato / DT）：见过任务 97 → 85（−12）、干扰物 83 → 67（−16）、hard 档 64 → 43、推理慢 2 倍；作者结论"did not benefit performance"，最终弃用 | 大规模真机 BC 里"加过去动作反而变差"的实测；作者没归因 copycat，只说没收益 |
| **AR-VLA**（2603.10126） | 自回归动作专家用 FIFO KV cache 存状态-动作历史；历史 dropout 掩码率 0.0 → 验证误差最低但闭环成功率 **0%**；0.6 → 61.5%；1.0 → 28.1% | "动作历史成捷径"最直接的实测：开环最好、闭环归零；我们的 dropout 0.2 在它的表里对应 27.1% |
| **PTP**（2505.09561，Table 3） | 扩散策略：有观测历史但不加 PTP 时 Square .17 / ToolHang .00 / Transport .00 / ALOHA .20，无历史 .79 / .51 / .60 / .28，PTP .89 / .75 / .67 / .98；A.3 "even with access to past actions, the vanilla baseline performs poorly without PTP"；动作可预测性比：回归策略 > 1（抄）、扩散策略显著 < 1（不看） | 两种失败模式（不看 / 抄）在同一篇里都有实测，与我们接力 / 从零两个方向一一对应 |
| **Present but Not Remembered**（2607.03372） | 审计 Octo-Small 的 2 帧视觉历史：历史可解码（A1 = 0.389）但相对当前帧几乎无独有信息（A4 = +0.019），只在当前帧几乎缺失时才被因果使用；"History is present as redundancy and deployed … only as a fallback" | 与探针 A"F-noise 历史 MLP 训到了但不被用"同型；其"先测可解码性、再因果干预"的方法可借鉴 |
| **How Should VLA Use Proprioceptive State?**（2608.03052） | 8 帧本体历史放动作前缀 28.2 → 39.0，放 VLM 前缀 34.4 → 33.8；**把当前状态重复 8 次**只有 30.8（真实历史 39.0）；K > 8 退化 | "重复当前状态"这个对照能区分"历史真有用"和"只是多了几个 token 槽位"，值得在我们消融里加 |
| **Peng 2018**（1710.06537，推冰球、随机化摩擦） | 真机成功率：LSTM(s_t, a_{t−1}) 0.89；前馈拼 8 步状态+动作 0.70；无历史 0.67 | 与 push_cube 最像的任务：显式拼动作历史几乎无收益，递归记忆才有 |
| **RMA**（2107.04034） | 50 步状态+动作 → 1D CNN → 外参 z，**用特权 z 的 MSE 单独监督**；去掉适应模块 73.5 → 52.1 | 动作历史用于辨识摩擦的正面例子，关键是有独立的辨识目标，不是只靠 BC 损失 |
| **ChauffeurNet**（1812.03079） | 过去位姿画进图；50% 样本只留当前位置（past motion dropout）；理由："the net can learn to 'cheat' by just extrapolating from the past" | 历史 dropout 的出处 |
| **Chuang 2022**（2207.09705） | 记忆模块只预测残差 a_t − a_{t−1} 并 stop-gradient；CARLA：BC-SO 13.1、BC-OH 34.1、本文 52.0 | 结构上切断"照抄上一步"的通道 |
| **Wen 2020**（2010.14876，更正） | 部分可观测 MuJoCo 里 BC-OH（H=2）多数环境反而比单帧好（HalfCheetah −38 vs 820）；TCA 再提升（Hopper 293 → 1086）| 它不是"历史比单帧差"的证据，而是"历史的收益被 copycat 吃掉" |
| **de Haan 2019**（1905.11979） | "access to more information leads to worse generalization"；引用的 GTA-V 驾驶：带历史 perplexity 更好（0.834）但碰撞 6.49 vs 3.38（出处待核实） | 因果混淆原始出处 |
| **BPP**（2602.15010） | 真机平均：只当前 14.4、朴素历史 12.8、PTP 31.8、BPP 53.6；历史条件策略"effectively replaying demonstration sequences" | |
| **TraceVLA**（2412.10345） | 过去 6 帧的场景运动点轨迹画在当前帧：SimplerEnv 40.2 → 47.7；**直接用 6 帧原图微调 OpenVLA 反降 6%**；文本形式轨迹只 +2.4；N=12 略降 | "画上去"路线的增益数字（§6 第 3 项） |
| **FIVE-VLA**（2609.18623） | 无历史 SR 73.03 / ADE 0.549；3 个过去航点 64.39 / 0.373；10 个 70.00 / 0.358；RAM 77.27 / 0.402 | 开环好闭环差（主文已引，此处补全表） |
| **Diffusion Policy**（2303.04137，附录 B.1 逐字） | CNN 版所有任务 To = 2；"vision-based Diffusion Policy, in particular the variant with CNN backbone, see performance decrease with increasing observation horizon" | §6 第 2 项 |
| **Octo**（2405.12213） | 2 帧图像、不用本体；"Policies trained with proprioceptive observations seemed generally worse, potentially due to a strong correlation between states and future actions"（仅定性） | 本体捷径的原文陈述 |
| **robomimic**（2108.03298） | BC-RNN 默认序列长 10，"longer sequence length does not improve performance significantly"；低维观测里再加关节/速度等本体信息："49%–88% relative performance drop" | |
| **ICRT**（2408.15980） | 对 prompt 轨迹也算 loss → 79.2 → 22.5，模型"stop paying attention to the prompt" | 损失放在哪决定模型用不用上下文 |
| **UniVLA**（2505.06111） | 上一步自己输出的 latent action 放回 prompt：LIBERO-Long 88.1 → 92.0，R2R 30.6 → 47.1 | 喂的是离散 latent 输出，不是 GT 连续动作 |
| **RTC / Training-time RTC**（2506.07339 / 2512.05964） | 上一 chunk 的已承诺动作只做推理时约束或干净前缀（t=1、前缀不算 loss） | 前缀本就是要执行的动作，照抄是正确行为，与"历史动作"性质不同 |

### A.2 "明确不用历史"的原文措辞（§6 第 2 项）

- ACT（2304.13705）：当前图像 + 当前关节；未解释不用观测历史，只说 chunking 处理非马尔可夫性（"pauses in the middle of a demonstration"）；k=1 时 1%，k=100 时 44%。
- π0（2410.24164）：当前 2–3 张图 + q_t，未解释。π0.5（2504.16054）局限："uses a relatively modest context, and incorporating richer context and memory could make the model significantly more capable"，没说多帧有害。π0-FAST：本体 256 bin 文本输入，未提历史。
- OpenVLA（2406.09246）：局限里说支持"observation history is an important avenue for future work"，没做过历史实验。RT-2：未解释。GR00T N1（2503.14734）："a single frame of observations"，未解释。RDT-1B：其实用 2 帧图像，未解释。OpenVLA-OFT：当前本体 1 个 token，腕部图 + 本体 95.3 → 97.1，未拆开。
- PI 的 MEM（2603.03596）后来加历史时的理由是算力："encoding a sequence of observations one-by-one … quickly becomes infeasible"。

### A.3 观测历史型 VLA（不喂动作）的消融数字

- HAMLET（2510.00695）：moment token + 4 步因果 transformer；RoboCasa 62.6 → 65.4，真机 GR00T 29.2 / 朴素多帧 45.8 / HAMLET 76.4；图注称朴素多帧"merely copying action trajectories observed during training"。
- CronusVLA（2506.19816）：SimplerEnv 单帧 31.0、直接喂多帧 32.4（WidowX 10.4 → 4.2）、+解码器 67.2、+正则 70.9。
- ContextVLA（2510.04246）：DP 在 Square 上 1 → 8 帧明显下降（图读数约 70 → 30），π0 / GR00T 不降；π0 1 帧 94.6 / 41.8，8 帧 95.6 / 47.8，ContextVLA 96.5 / 56.2。
- HiF-VLA（2512.09928）：LIBERO-Long 基线 91.0，直接加历史帧 90.4，hindsight token 92.2，完整 94.4。
- MotionVLA（2606.08288）：朴素视觉历史 37% → 13%，完整方法 54%。
- RT-1 观测历史 6 帧：去掉后干扰物 −33。RoboVLMs（2412.14058）：policy-head 融合历史最好（CALVIN 5 连 .826 vs one-step .702）。

### A.4 其他（RMA 同族、序列模型）

Lee 2020 / Miki 2022（四足，本体+动作历史 TCN / GRU，老师-学生，记忆更长更鲁棒，无去动作消融）；DT（K=30 vs 1：Breakout 267.5 vs 73.9，离线 RL 设定）；Gato / VIMA / RoboCat（交错 (o, a) token，无历史消融）；Action Priors（2606.26095，状态-动作 → 1 个 z_hist token，每样本同时算有/无历史损失 = 50% dropout，+3.2）；Legato（2602.12978）、Real-Time Execution with AR Policies（2606.13355）属 chunk 续接。

### A.5 子检索自己的小结（其推断已标明）

1. PTP：两种失败模式都有实测——扩散策略"underuse of past action information"，回归策略可预测性比 > 1；直接输入过去 16 个动作救不回来，加过去 token 的辅助预测目标才有效。
2. AR-VLA：不做历史 dropout 时验证误差最低、闭环 0%；RT-1 的自回归动作条件（−12 / −16）和 FIVE-VLA 的航点历史是同一类现象。
3. 反捷径手段：ChauffeurNet / Action Priors 50% dropout；Chuang 残差 + stop-gradient；PALR 条件独立正则；Octo 定性陈述。
4. 正面例子 RMA 靠独立的 MSE 目标回归特权 z；Peng 2018 显示 8 步动作直接拼进输入真机几乎无收益。
5. 2608.03052 的"重复当前状态"对照、2607.03372 的"先可解码性再因果干预"诊断法可直接借鉴。
   子检索的推断（未验证）："我们的 MLP 加法方案缺少独立监督、dropout 偏低（0.2 vs 文献常用 0.5–0.6），正好落在上面 1、2 两种失败模式之间。"——注意我们 F-noise 有 dropout 0.2，K2n 也有；这条推断与 §5.2 第 2、9 条对应。

---

## 附录 B · 记忆机制 / benchmark / 世界模型策略 / Zeva 的逐篇核查（子检索，2026-09-28 完成于主文之后）

来源：调研会话派出的第二个后台检索子代理，主文写完后才交回；按其原报告整理，未再二次核对。它的核实方式分四档：**PDF 全文**（自己下载读正文附录，GMP 柱状图数值从 PDF 内嵌图片读出）、**HTML(工具摘要)**（WebFetch 打开 arxiv html 由工具模型摘要，部分附逐字引文）、**摘要页**、**搜索**。所有 arXiv 号都实际打开过。本附录覆盖 §6 待补的第 5–9 项的大部分。

### B.1 先知道的三件事

1. **MemoryWAM（2606.20562）与我们几乎同构**：Wan2.2-TI2V-5B + 独立 action DiT，每个历史 latent 帧压成 8 个 gist token，一个 latent 对应 16 步动作块；**持久记忆里不放动作**（原文："evicts the KV cache of f_i while preserving the KV cache of g_i"）；RMBench 83.0。这是最该对标的工作。
2. **OpenWAM-α 默认只看当前 1 帧**（PDF 原文核实："Conditioned on the current observation o₁ … jointly denoises the future frames … together with a continuous action chunk"）；RoboDojo Memory 子项 SR 只有 **9.11**（π0.5 4.56、Fast-WAM 3.44、DM0.5 47.44）。可作无记忆基线引用。
3. **GMP Iterative Pushing 各基线（读图）**：nh-DP 2.0、mh-DP 3.7、mh-PTP 1.3、lh-DP 29.7、lh-PTP 56.7、BC-RNN 48.7、GMP 93.7。论文**没有**"去掉动作历史 / 去掉图像历史"的消融。

### B.2 GMP 补充细节（PDF 全文）
- 每段历史 = 1 个图像 token（SigLIP2-B/16，MAP 池化）+ h=8 个动作 token（MLP）；去噪第 k 步时历史动作噪声取 k−1，训练推理一致；门控 MLP 输入是当前图像和本体。
- 默认历史 120 步动作 + 15 张图；**Iterative Pushing 扩到 240 步**（约 30 张图，覆盖两个完整 trial）；Match Color 超长记忆 6000 帧 + 6000 动作 99.0±1.0（冻结视觉编码器）。
- 门标签来自验证集校准（比较有/无记忆策略的动作误差）；gate 关闭占比 Match Color 73%、Iterative Pushing 58%。
- Iterative Pushing 设定：摩擦 0.005–0.015 均匀采样、每 episode 推 6 次、最后 3 次全进框才算成功；演示为二分调速启发式，4 次内到最优速度 0.247–0.435 m/s；10 Hz、只动 y、500 条演示。
- 噪声消融（图 14）：干净历史动作 82、随机噪声水平 83、Diffusion Forcing 84、按去噪步对齐 97（注意与图 7 的 93.7 不是同一批评测）。gate 正则权重 0 / 1e-5 / 1e-4 / 1e-3 → 约 94 / 32 / 3 / 1。
- 三任务表：Iterative Pushing 见上；Match Color nh-DP 15.3 … lh-DP 100、GMP 100；Iterative Flinging 61.3 … BC-RNN 75.3、GMP 77.3。真机（项目页，No-hist / Long-hist / GMP）：Continuous Place Back 10 / 62.5 / 85；Iterative Casting 5 / 20 / 95。MIKASA 五任务 98 / 83 / 80 / 61 / 17。

### B.3 VLA 记忆工作：记忆里放什么

| 工作 | 记忆内容 | 压缩 / 长度 | "必须记忆"证据与数字（论文报告） |
| --- | --- | --- | --- |
| MemoryVLA（2508.19236） | 画面 256 token + 1 个认知 token；不存动作 | 库 L=16 最优；相似合并 | 记忆类型消融：两者 71.9 / 只感知 64.6 / 只认知 63.5；真机长时序 +26 |
| MemoryVLA++（2606.09827） | 同上 + 世界模型想象 | | 真机 memory 任务 +26、imagination 任务 +28；MIKASA 44.4（转引） |
| MemER（2510.20328） | 高层选 ≤8 关键帧 + 最近 8 帧；低层 π0.5 只看当前；不存动作 | 时间索引聚类 | Object Search 32 → 59 件；Counting 错 61 → 1 勺；32 帧长历史基线比 MemER 差约 34%；只有"视觉 vs 文本"消融 |
| SAM2Act+（2501.18564） | **画面 + 动作热力图**（过去关键帧预测的末端目标位置） | SAM2 式记忆，窗口 10 关键帧 | MemoryBench 55.0 → 94.3；RoboMME 上仅 21.4 |
| HAMLET（2510.00695） | VLM moment token（4/步），不含动作和本体 | 2 层因果 Transformer，4 步 | 真机 29.2 → 76.4；LIBERO 95.6 → 97.6（朴素多帧掉到 86.8） |
| SimpleMemVLA（2609.05533，PDF） | **只放画面**（头部相机采样帧 + 明文时间戳，原生视频进 Qwen3.5-4B）；不放历史动作/本体 | 不压缩，60 s 约 120 帧 5.6k token；前缀 KV 预填 | RMBench 94.0、RoboMME 88.3、MIKASA 74.0；只给当前帧 / 打乱帧序都失败；同底座检索 31.5、token 压缩 22.6、循环 20.6 |
| RoboTTT（2607.15275） | **画面 register + 本体 + 带噪动作 token** 进 TTT 层 | fast weights，8K 步，TBPTT | 单步上下文 42% → 79%；**"Adding action tokens yields a 23% relative improvement"**——本轮找到的唯一"加动作有正增益"的消融（待核实指标） |
| μVLA（2606.12497） | 画面 / 本体 / 语言，**显式禁止 memory token 读动作区**（防"把预测动作抄进记忆"的退化解） | 64 memory token，RMT 式，TBPTT K=2 | MIKASA 0.42 → 0.84；held-out 0.07 → 0.23 |
| MEM（PI，2603.03596） | 短期视频 ≤18 帧 / 54 s + 历史本体线性投影 + 长期文本摘要；不含动作 | 时空分离注意力，token 数同单帧 | 优于 Pool Memory 和 Proprio Memory 基线（数字在图中） |
| VPWEM（2603.04910，PDF） | 画面 + 本体，不含动作 | working L 帧 + episodic 2+2 embedding，cache 8，**存入前 detach** | MIKASA 比 SOTA 高 20%+；MoMaRT 58.3 vs DP-PTP 40–50 |
| ContextVLA / CronusVLA / ReMem-VLA / EventVLA / Chameleon / AURA / StreamPI | 均只放画面（或 + 本体/语言） | | Chameleon 去掉记忆 80.8 → 20.4；EventVLA RMBench 67.8 |

### B.4 Benchmark

| Benchmark | 规模 | 关键数字（论文报告） | 动作历史相关 |
| --- | --- | --- | --- |
| MemMimic / GMP（2604.18933） | Iterative Pushing / Match Color / Iterative Flinging + 真机 | 见 B.2 | 无去模态消融 |
| MIKASA-Robo（2502.10550） | 32 任务 4 类记忆 | Octo / OpenVLA / π0 五任务多在 .1–.6 | 观测是否含过去动作待核实 |
| RMBench + Mem-0（2603.01229，PDF） | 9 任务，RoboTwin 2.0，100 rollout | DP 5.8、ACT 5.9、π0.5 10.4、X-VLA 9.8、**Mem-0 42.0**；真机 ACT 0 / π0.5 5.83 / Mem-0 22.5 | Mem-0 只放画面 + 子任务文本；消融去 Anchor 26.8、去 Sliding 40.4（完整 52.8） |
| RoboMME（2603.04639） | 16 任务，14 个 π0.5 变体，512 token 预算 | π0.5 17.93；FrameSamp+Modul 44.51；MemER 42.38；SAM2Act+ 21.37；oracle 84.08；TTT/RMT 循环 18–22 | **唯一"只加动作历史"直接对照：π0.5 w/ past actions 19.73** |
| RoboMemArena + PrediMem（2605.10921） | 26 任务，68.9% 子任务依赖记忆 | TSR π0.5 21.5、MemER 27.3、PrediMem 38.5、FrameSamp+Modul 46.2 | 不存动作 |
| MEMOBench（2609.07047） | 30 任务，Storage/Update/Compression | 最好记忆基线 31.9 | |
| RoboMME-Interference（2606.22338，PDF） | 插 0/1/3/7 段无关 session | FrameSamp-Modul 45.3 → 19.3；加检索稳定 44.7–44.9；TTT 无增益 | |
| MemoryBench（SAM2Act）、LIBERO-Mem（2511.11478） | | | |

### B.5 流式 / KV cache 与压缩 token
- **LingBot-VA**（2601.21998）：视频 latent 与动作块交错、整段 episode 留在 KV cache（每帧 192 token，τ=4）；Wipe Plate 约 85 vs π0.5 约 45（读图）；RMBench 77.1 / 78.2（他人转引）；无去动作消融。
- **MemoryWAM 消融**（Cover Blocks / Press Button）：完整 98 / 87；去 gist 75 / **5**；去 anchor 58 / 90；去滑窗 96 / 69；不压缩全注意力 96 / 87。每帧 120 视觉 token 压成 8（约 15×）；训练 teacher forcing、条件 latent 随机混噪；未提 detach。RMBench：MemoryWAM 83.0、LingBot-VA 78.2、Fast-WAM 滑窗 5.9、π0.5 10.4。
- **WorldTrace**（2608.07408）：Wan 系模型超过训练长度后时间 RoPE 越界、检索不到历史；免训练修补 +15.5 / +19.5。长记忆 WAM 要注意。
- WorldMem / Context as Memory / VMem / Self-Forcing：视频世界模型的帧记忆与检索，动作只作条件不存入记忆。VLA-Cache、StreamingVLA、Streaming Flow Policy 是加速不是记忆。
- 语言侧压缩：Gist tokens（2304.08467，26×）、AutoCompressors（2305.14788，每段 50 个 summary 向量，BPTT 两段后 stop-grad 不影响效果）、ICAE（2307.06945，4×）、RMT（2207.06881）。视频 LLM：MA-LMM（每帧 32 token，库 10–20 饱和，相似合并优于 FIFO）、MovieChat、Flash-VStream（681 token）、VideoStreaming（16 帧 → 64 token）。
- 机器人 memory token：RT-1 TokenLearner 每帧 81 → 8 token（"每帧 8 token"的早期先例）；DIM-WAM（2606.27677，8 bank × 12 slot = 96 事件 token，RMBench 34.8 → 69.8）；MemoryVAM（2606.20679，Perceiver 16/32 token，上限 600 帧，LIBERO-Mem 5.0 → 42.5）。

### B.6 RNN / SSM 式
robomimic BC-RNN（观测 LSTM，不含动作；GMP 里 Iterative Pushing 48.7）；MaIL（1 帧 vs 5 帧只在 LIBERO-Object 上 5 帧更好）；MTIL（Mamba 递推状态）；LRAM（xLSTM，序列是否含动作待核实）；"Recurrent Diffusion Policy" **没找到同名论文**。

### B.7 世界模型策略里的历史帧
| 工作 | 历史 | 备注 |
| --- | --- | --- |
| OpenWAM-α（2609.07398，PDF） | 只看当前 1 帧；Wan2.2-VAE 首帧单独编码、之后每 4 帧一个 latent；动作块 H=32；本体 1 个 context token | RoboDojo Memory 9.11 |
| Cosmos Policy（2601.16163） | "we do not use input history" | LIBERO 98.5、RoboCasa 67.1 |
| UWM（2504.02792） | 2 帧叠帧，不输入过去动作 | 无历史消融 |
| UVA（2503.00200） | 方法部分写"历史动作以更高频率编码成 action token 输入"；代码 PushT n_obs_steps=16 但 env_runner `past_action: false` | 与论文说法的关系待核实；PushT-M 上 DP 随历史变长退化、UVA 不退化 |
| GR-1 / GR-2 | 序列长 10 / o_{t−h:t}，不输入动作 | 无长度消融 |
| VPP / Fast-WAM / mimic-video | 当前帧 / 只留干净首帧 / 5 帧 context | Fast-WAM 滑窗版 RMBench 5.9 |
| Genie Envisioner（2508.05635） | 稀疏记忆帧：训练随机抽 4 帧，推理均匀采样 | |
| **WorldVLA**（2506.21539） | 默认 2 帧；**注意力 mask 显式"prohibiting access to prior actions"**，理由是前面动作的误差会沿序列传播 | 与 μVLA 同属"刻意不读动作" |
| HiMem-WAM（2606.10363） | 记忆 token = 状态 + skill latent + 光流导出的隐式动作块（非原始动作），只在技能边界写入 | RMBench 26.3 |
| MaP-WAM（2609.11561，PDF） | 每完成一段留 8 帧稀疏画面 + 语言；不含动作 | RMBench 83.3；去视觉记忆 Observe&PickUp 19 → 2、Swap T 96 → 14 |

### B.8 Zeva / Zeva-Ego（论文层面，与主文 §0.1 第 8 条的代码证据互补）
- **Zeva**（2608.30880）：CTE = GRU(B_{τ−1}, [s_τ; u_{τ−1}; d_τ])，**输入含视觉 latent、上一步执行动作、状态变化**；B_τ 投影出 phase token p_τ 和 effect 信号 e_τ；损失 = 效果预测 MSE + 任务身份对比 + phase 有序推进。**原始动作只进编码器，不进记忆**：BIT 存本次尝试内最近 K_b 个 e_j，PIM 跨尝试累积 (p, e) 并相似合并；记忆经 F_mem 生成 prompt token 注入 diffusion full-attention。底座 Cosmos3-Nano / Edge，部署冻结只更新记忆。RoboCasa365-Atomic5：第 1 次 26%、4 次内 73%；表 II 平均 Zeva 76.8 / Fast-WAM 72.4 / Cosmos3-Nano 64.8 / LingBot-VA 55.2；去 PIM 掉 10–20、去 BIT 掉 15–30。**没有"CTE 不输入动作"或去掉 d_τ 的消融**。
- **Zeva-Ego**（2609.24411v2）：π0.5 底座；CTE = GRU(B_{t−1}, [s_t; u_t; Δs_t])；新增 ACE 把动作与环境变化解耦再蒸馏成只看视觉的编码器。RoboTwin 63.8 → 75.3；多次尝试第 1 次 58%、第 4 次 89%。只有去 PIM 消融，无去 CTE 动作输入的消融。

### B.9 子检索的小结
1. 把动作历史当卖点的：GMP、RoboTTT（唯一有"加动作 +23% 相对"消融数字）、LingBot-VA、SAM2Act+、UVA。Zeva 的动作只进编码器不进记忆。
2. 明确只放画面（或 + 本体/语言）的：MemoryVLA、MemER、SimpleMemVLA、HAMLET、Mem-0、MemoryWAM、DIM-WAM、MaP-WAM、MemoryVAM、PrediMem、ContextVLA、VPWEM、MEM、Chameleon。μVLA 和 WorldVLA 用注意力 mask 显式禁止读过去动作。
3. "只加动作历史"的直接证据很弱：RoboMME 17.9 → 19.7；PTP 直接输入过去动作的基线仍差。
4. **没有任何工作在"跨尝试推断动力学"的任务上做过"去掉动作历史 vs 去掉图像历史"的对照**（GMP、Zeva 都没做）——这是我们能填的空白。
5. 最接近我们的是 MemoryWAM；OpenWAM-α 原版 RoboDojo Memory 9.11 可作无记忆基线。

---

## 附录 C · copycat / 因果混淆 / latching 的经典与新工作：全文核查 + 对策对照（子检索，2026-09-28 完成于主文之后）

来源：调研会话派出的第三个后台检索子代理，主文写完后才交回；按其原报告整理。它标注"核实：全文"= 读过 PDF 全文、数字来自正文或表格；"核实：HTML/摘要"= 经 WebFetch 转述或只看摘要，数字建议再核。"论文报告"= 原文数字，"推断"= 它对我们设定的推论、未验证。本附录覆盖 §6 待补第 1 项的全部（含 Swamy 2022）。

### C.1 经典谱系（全文核实）

| 论文 | 现象 / 设定 | 关键数字（论文报告） | 对策 | 与 dropout/加噪的关系 |
| --- | --- | --- | --- | --- |
| **de Haan 2019**（1905.11979） | 因果混淆：把 a_{t−1} 拼进状态（CONFOUNDED）vs 同槽位填噪声（ORIGINAL）；MountainCar / Hopper / Atari | 只有曲线；所有策略验证误差都趋零，Pong 里 CONFOUNDED 验证 loss 更低但回报更低；转引 GTA-V：HISTORY perplexity 0.834（更好）但碰撞 6.49 vs 3.38 | 因果图参数化混合策略 π_G(X)=f([X⊙G, G]) + 目标干预（查专家或按回报选图） | 其 DROPOUT 基线 = 训练同 Eq.1、测试 G 全 1；"有帮助但明显差于干预"；**纯 dropout 不够** |
| **Wen 2020**（2010.14876） | copycat = 因果混淆的具体形态，nuisance 就是 a_{t−1}；6 个 MuJoCo 部分可观测（去速度），H=2 | 动作可预测性：BC-OH rollout 的 MSE 全低于专家（Hopper 1.07e−3 vs 8.60e−3）；Table 2 BC-OH → 本文：Hopper 293 → 1086、Walker 592 → 1296、HalfCheetah 820 → 1250；**Dropout-BC 全面更差**（Hopper 223）；RNN 与 BC-OH 相当或更差 | 目标条件对抗器 TCA（D 由 [e_t, a_t] 预测 a_{t−1}）+ 变分信息瓶颈 | 否；RNN 隐状态不自动成瓶颈 |
| **Wen 2021 Keyframe**（2106.06452） | copycat 三成因：专家动作时间相关、MSE 与回报不一致、正解难学；理论：MSE_D(θ_R*) > ε_CP 时 BC 偏好 copycat | CARLA NoCrash-Dense：BC-SO 42.7 / BC-OH 33.0 / 本文 43.4 / HistoryDropout(p=0.5) 34.0；去速度输入后 9.2 / 25.7 / 36.8 / 25.3；MuJoCo-Image HalfCheetah BC-OH 615 / HD 96 / 本文 819 | 先训只看过去动作的 MLP（copycat 预测器），用其误差 APE 给样本加权 | 否（按样本重加权） |
| **Wen 2022 Priming**（2206.10816） | copycat 是 DNN 捷径的一种 | CARLA Dense：vanilla 34.1、只看关键输入 13.1、PrimeNet 49.3、History-Dropout 35.6、DAgger 42.7 | PrimeNet：先用关键输入训 priming 模块出粗估计，再与完整历史一起喂主模块（给优化器一个更好的捷径） | 否 |
| **Chuang 2022 Residual**（2207.09705） | 同 copycat | CARLA Dense：BCOH 34.1 / 本文 52.0 / DAgger 42.7 / HD 35.6；**消融：只用记忆流 0.0**；记忆流目标改 a_t 41.3、改 a_{t−1} 47.0；去 stop-grad 45.0；HalfCheetah BCOH 615 / 本文 914 / HD 96 | 记忆流预测残差 a_t − a_{t−1}，stop-grad 后拼进策略流 | 否 |
| **Swamy ICML 2022**（2202.01312） | 专家动作被时间相关噪声污染（真混杂） | 只有图 | 过去状态作工具变量的 IV 回归（DoubIL / ResiduIL） | 否；与"历史作输入"不是同一问题 |
| **Swamy NeurIPS 2022 latching**（2208.02225） | **latching = "a naive repetition of past actions"**；成因是 off-policy 学习器"treat their suboptimal past actions as though they came from the expert"。机制（§4）：off-policy 后验 p_off(c|h) ∝ ∏ π_E(a_i|c,s_i)·T(…)，on-policy 等价于 do(a)、只剩 T 项；差别在 π_E 项 → 从自己随机选的动作里"推断"上下文、后验过早塌缩。定理 5.4：on-policy 的模仿差距上界 ε_on(∞)·H，off-policy 是 Σ_off(∞)（早期错误一直记账）；5.5 说明紧。 | 设定：HalfCheetah 目标速度 c~U[0,3] 只给专家、学习器只看"高于/低于目标"指示；Ant 目标 t=200 才揭示；历史 = 最近 5 状态 + 4 动作，LSTM，25 条演示；结果只有柱状图：BC-SEQ 比 BC 更差、DAgger-SEQ 不下降；**附录：Ant 加 p=0.5 输入 dropout "helps uniformly" 但 BC-SEQ 仍比 BC 差** | on-policy（DAgger 需专家可查询；IRL / moment matching 只需模拟器） | 否；且用了 dropout 也没治好 |
| **Ortega 2021 自我妄想**（2110.10819） | 序列模型把自己生成的动作当作隐变量的证据（prize-or-frog）；与 de Haan 的观测混杂不是同一问题 | 理论 + toy | counterfactual teaching：采样并执行自己的动作，对"专家会做什么"算 log-loss，被采样动作 stop-grad；只用离线演示时是开放问题；**观测对隐变量足够有信息量时，条件在动作上的影响可忽略** | 否 |
| **Codevilla 2019 inertia**（1904.08980） | 车停下后"低速 → 不加速"虚假相关，数据越多 inertia 越多 | 只有图 | CILRS 从图像预测自车速度的辅助分支（"不是最终解"） | 否（辅助任务） |
| **ChauffeurNet**（1812.03079） | 过去位姿历史 → "从过去外推"作弊 | 无单独消融 | past motion dropout 50% 整段丢 + 轨迹扰动（执行扰动、标签是纠正反应，权重 1/10） | **与我们整段 dropout 同类**（它 50%，我们 20%）；轨迹扰动 ≠ 只在输入加噪 |
| **PlanTF**（2309.10443） | 带历史开环好、闭环差；只给位姿闭环最好 | Test14-random NR-CLS：带历史 56.50 / 61.02，state3 85.99，state6 83.32；**对历史模型加扰动 + 平滑 65.84 → 65.14 无改善**；state6 + SDE R-CLS 74.79 → 80.59 | 逐 token 状态 dropout（SDE）；结论"history motions are not necessary" | 逐 token 丢 |
| **Ego Status**（2312.03031） | 只用自车状态的 MLP 开环 L2 0.35 与 VAD / UniAD 相当；相机全置空规划只轻微变差；nuScenes 73.9% 直行 | | 新指标 + 无感知基线 | 否（评测层面） |
| **OREO**（2110.14118） | 27 个"混杂 Atari"（上一步动作画进图） | mean HNS：BC 73.2 / Dropout 79.0 / DropBlock 91.7 / RandomShift 88.1 / CCIL 71.7 / **OREO 105.6** | VQ-VAE 语义对象分组、整组 dropout | 结构化 dropout |
| **Spencer 2021**（2102.02872） | 反驳"因果混淆"提法：de Haan 实验全可观测、无真混杂，是反馈造成的协变量偏移；三种情形（EASY / GOLDILOCKS / HARD） | 25 条演示、强优化：BC vs BC+H（加 a_{t−1}）Walker 5349 vs 4451、Ant 3353 vs 2919、HalfCheetah 4388 vs 4338 → **全可观测下 BC+H 基本不崩** | 密度比重加权 / 模拟器纠偏 | 否；可作反例：动作历史的危害集中在部分可观测 + 隐上下文 |

### C.2 2023–2026 新工作（补主文与附录 A 未及的）

- **VLANeXt**（2602.18532，全文表格）：LIBERO Spatial 只当前帧 91.8，加时间观测历史 85.0；LIBERO-plus 56.2 → 50.2。
- **HAMLET**：朴素多帧 GR00T N1.5 RoboCasa 62.6 → 59.3、LIBERO 95.6 → 86.8（HTML 转述）。
- **BPP**（2602.15010）："金标准辅助任务"实验：让编码器预测真实历史状态，分布内验证准确率上升，但闭环历史理解 86% → 18%、成功率 56% → 19% → **直接用真值监督历史表征也可能分布内好看、闭环崩**。chunk 10 vs 50 的 OOD 泛化差距 7.2× vs 2.9×。
- **AR-VLA**（2603.10126，全文）：作者称 "causal confusion paradox"；掩码率 0.0 / 0.2 / 0.4 / 0.6 / 0.8 / 1.0 → 验证误差 2.7 / 3.1 / 3.5 / 4.2 / 5.7 / 2.9，成功率 0.0 / 27.1 / 47.9 / **61.5** / 49.0 / 28.1；历史长度 1 → 20：36.5 → 61.5；dropout 逐 token、逐目标位置采样，目的是"simulate execution noise and prevent parasitic over-reliance on history"。
- **GAP**（2602.12032，全文）：视觉 + 本体比纯视觉平均差 15.8%；Meta-World pick-place 纯视觉 91.8 / 拼接 78.4 / Mask 86.4 / GAP 94.2；固定概率随机遮挡本体"minimal improvement"；对策是按运动转换概率逐时间步缩小本体分支梯度。
- **ReViP**（2601.16667）：π0 真机"夹爪闭合但没夹到"：带状态 46/50 假完成、正常成功 70%；状态置零 17/50 假完成、正常成功降到 40% → 去掉本体减少"盲目按历史走"但损失正常性能。
- **Do You Need Proprioceptive States**（2509.18644，全文）：π0 换桌高时带状态 0/30、去状态 30/30；状态高度加 ±5 cm 噪声 24/30、11/30；附录高度泛化：去状态 0.983、随机噪声增强 0.633、多样化数据 0.117 → **噪声增强不如移除**。
- **WorldVLA**（2506.21539，全文）：自回归 chunk 内不加掩码 Spatial 36.7 / 平均 54.0，加"当前动作看不到之前动作"的掩码 81.8 / 76.6（屏蔽的是 chunk 内先生成的动作，不是跨步历史）。
- **RMA**：原文明确 φ 用 on-policy 数据训练（"similar to Ross et al. 2011"）。
- **Training-time RTC**（2512.05964）：前缀是干净真值、无 dropout、无 copycat 讨论；条件的是"已提交即将执行"的自身动作，性质接近干预。
- **action chunking 是不是对策**：ACT 原文说 chunking 处理"temporally correlated confounders [Swamy 2022] such as pauses"，k=1 1% → k=100 44%；DP 说动作序列预测缓解 idle 过拟合；BID（2408.17355）Prop 1：长 chunk 相当于条件在 chunk 内"自己的过去动作"、有利于推断隐变量但损失反应性，附录 Push-T 延长上下文 Δh ≤ −8 后明显变差；Zhang 2025（2507.09061）机制是开环稳定性、全可观测也有效；Simchowitz COLT 2025（2503.09722）光滑马尔可夫模仿策略必然指数误差累积；Lazzati 2026（2608.02547）主因是"隐式集成"。**推断：chunking 条件的是自己计划的未来动作，历史输入条件的是专家过去动作，两回事；跨推的摩擦推断 chunking 覆盖不到。**

### C.3 文献对策 × 我们的做法（子检索的推断，未验证）

我们：整段历史 dropout 0.2；每槽常数偏移 + 线性漂移噪声（归一化空间）；动作历史经零初始化 MLP 加到 gist 上。

| # | 对策 | 我们 | 文献证据 | 评价 |
| --- | --- | --- | --- | --- |
| 1 | 历史 dropout | 整段 20% | ChauffeurNet 50%；Wen 2020 Dropout-BC 全面失败；Keyframe / Residual 的 HD(0.5) ≈ BC-OH、HalfCheetah 615 → 96；GAP 称 Mask 收益小；Swamy 用 0.5 仍差；AR-VLA 0.2 → 27% vs 0.6 → 61.5%；de Haan：dropout = 训了混合策略，历史在场时捷径仍可用 | 与文献等价，但文献证明通常不够；**0.2 偏低** |
| 2 | 输入噪声 | 偏移 + 漂移 | PlanTF 扰动 + 平滑对历史模型无效；State-free 噪声 0.633 vs 去掉 0.983；DART / ChauffeurNet 是执行扰动 + 纠正标签（画面一致），我们只加在输入、画面和标签不变；Diffusion Forcing / GameNGen 把噪声水平告诉模型并训练去噪 | 只部分等价。**检查：噪声幅度 vs 后几推的二分步长 |v_{k+1} − v_k|**——小于步长分支信息仍泄漏，大于步长历史等于没用 |
| 3 | 残差 / Δ 预测 + stop-grad（Chuang） | 没做 | 只用记忆流 0.0 ↔ 我们 B 的 9 同构 | 可改：动作分支预测 Δv 并 stop-grad 注入 |
| 4 | 对抗信息瓶颈（Wen 2020 TCA） | 没做 | 零初始化 MLP 不是瓶颈；RNN / 压缩记忆也不自动是瓶颈 | 对口版本应是"去掉过去速度中不能被过去落点解释的信息" |
| 5 | 关键帧加权（Wen 2021 APE） | 没做 | | **成本最低、纯离线**：只看速度的 MLP 算 APE，放大"二分翻转"那一推 |
| 6 | Priming（Wen 2022） | **我们的接力训练事实上就是 priming**（视觉解先行） | | 动作历史被忽略与该文预期一致，不一定是坏事 |
| 7 | DAgger / on-policy（Swamy、de Haan、Ortega、RMA） | 没做 | 理论上唯一有保证的对策 | **我们的专家是脚本化二分、可随时查询，代价低**：用学习器实际执行的速度 + 实际落点跑二分规则打标签；离线替代是 DART 式采集（执行时扰动速度，专家按真实落点继续二分） |
| 8 | 屏蔽动作历史（WorldVLA、PlanTF、State-free） | = 我们 84 的纯视觉记忆基线 | | |
| 9 | 把自己的动作当干预（Ortega） | 没做，离线无法严格实现 | | 近似：动作只以 (v_i, 落点_i) 配对、置换不变集合编码进入，阻断"速度序列模式"通路；我们已配对但没阻断序列通路 |
| 10 | 只本体 / 只视觉（State-free、ReViP） | = B 与基线 | 去本体更鲁棒但可能损失正常性能（ReViP 70 → 40） | |
| 11 | 噪声水平匹配的历史（Diffusion Forcing、GameNGen、History Guidance） | 没做（GMP 做了） | History Guidance："CFG-style history dropout performs poorly" | 我们的噪声不告诉模型、不与去噪步对齐；这类方法更针对"视觉历史是自己生成的"，对动作捷径帮助有限 |
| 12 | 梯度调制（GAP）/ 辅助预测（Codevilla） | 没做；零初始化只在最初抑制动作分支 | | 可试：降低动作分支学习率，或让视觉记忆预测"上一推过冲/欠冲" |
| 13 | 诊断指标 | 部分（探针 A） | | **建议写进论文**：开环验证 loss vs 闭环成功率（de Haan / AR-VLA 签名：验证更好、闭环更差）；动作可预测性比（Wen 2020 / PTP）；反事实交换审计（CMA）；槽位匹配对照（2608.03052） |

### C.4 子检索的推断：三种结果各自对应的理论
- **接力 + 历史被忽略（F-noise 77）**：Ortega"观测信息足够时动作条件无害"+ Wen 2022 priming → 冗余且被忽略是**正确行为**。
- **从零 + 历史成捷径（K2n 34）**：Swamy 2022 latching——摩擦 = 隐上下文 c，"高于/低于目标"指示 ≈ 落点过冲/欠冲；专家速度序列本身编码了每推的过冲/欠冲，只看速度就能从 π_E 项解码分支；闭环时自己的速度偏离二分，解码就错、锁进错误区间。Prop 4.2：速度只有和对应落点配对、作为转移似然的输入时才携带摩擦信息。GAP 给出优化层面的解释。
- **只有历史（B 9）**：Ortega 纯 delusion——动作当作干预时对摩擦信息量为零；Chuang"只用记忆流 0.0"同构。
- 建议同时报告三种变体的开环验证 loss 和闭环成功率，预期 K2n 开环最好、闭环最差。

### C.5 最该引用的 5 篇（子检索意见）
1. Swamy NeurIPS 2022（2208.02225）——latching 的理论依据，设定与摩擦二分几乎同构。
2. Ortega 2021（2110.10819）——自我妄想；"观测足够时动作条件无害"解释接力模型忽略历史是对的。
3. de Haan 2019（1905.11979）——"信息越多越差"、验证 loss 与闭环脱钩、dropout 弱于干预。
4. Wen 2020（2010.14876）——copycat 命名、动作可预测性指标、Dropout-BC 失败。
5. PTP CoRL 2025（2505.09561）——扩散型 underuse 与回归型 copycat 并存。
备选：AR-VLA（2603.10126）掩码率扫描，与我们 dropout 超参最直接相关。

待核实（子检索自述）：Codevilla 2019 会议名、ChauffeurNet 正式会议、PlanTF 丢弃概率、PTP"CoRL 2025 最佳论文"说法、Zhang 2025 会议、Seo 2023 PALR 的 arXiv 号。
