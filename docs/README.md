# Memory-OpenWAM 文档

目标：把 CoCo MemoryWAM 的记忆设计（anchor + gist + 可选 recent）接进 OpenWAM-α，
先在 MemMimic Iterative Pushing（`push_cube`）上把成功率做高，证明记忆确实在起作用。

**各条线最新状态看 [01](01-plan-and-decisions.md) §0（2026-10-04 更新）**：push_cube 已达标（85–93%）、RMBench 已收尾（最终 B 约 63%）、
xep / librecov / Zeva 暂停，下一步（跨 episode"从失败里学"）待用户定。

分支 `memory-openwam`，维护者 yxxie（PeterX）。**每次改代码、跑实验或做决定，都要同步更新对应文档。**

| 文档 | 写什么 | 什么时候更新 |
| --- | --- | --- |
| [01-plan-and-decisions.md](01-plan-and-decisions.md) | 计划、当前进展、判断和决策记录、下一步；写给人看的，不讲代码细节 | 每次讨论完、每次有新结论 |
| [02-training.md](02-training.md) | 训练约定：W&B、卡数、batch、镜像、提交命令、run 台账 | 提交或结束一个训练 job 时 |
| [03-code-design.md](03-code-design.md) | 代码层面的设计：token 布局、mask、各文件职责、不变量、测试 | 改代码时 |
| [04-evaluation.md](04-evaluation.md) | 评测协议、评测桥、跑法、结果表 | 每次跑评测时 |
| [05-paths.md](05-paths.md) | 数据集、权重、缓存、输出、环境、凭据文件分别在哪 | 路径有变化时 |
| [06-rmbench.md](06-rmbench.md) | RMBench 支线：**§0 是现状摘要**（版本、最终结果、评测方式、收尾待办），§1–§8 是按时间的原始记录 | RMBench 支线有进展时 |
| [07-streaming-inference.md](07-streaming-inference.md) | Phase 2 流式推理（逐层 KV 缓存 + streaming VAE）：计划、改动、验证标准、实测结果 | 流式推理有进展时 |
| [08-related-work-action-history-memory.md](08-related-work-action-history-memory.md) | 文献调研：动作历史与记忆（怎么喂、失效模式、记忆机制、与我们结论最接近的证据、该补的对照） | 有新文献或新对照结果时 |
| [10-cross-episode-memory.md](10-cross-episode-memory.md) | 跨 episode 记忆（xep）：LIBERO dataloader、模型多 episode 支持、提速（分支 `memory-openwam-xep`） | xep 线有进展时 |
| [11-xep-push-cube.md](11-xep-push-cube.md) | 跨 episode 的 push_cube（同摩擦力的两集，第 2 集看第 1 集）：数据生成、数据加载、训练、3 推预算评测 | 这条线有进展时 |
| [09-librecov.md](09-librecov.md) | LIBERO-Recover 线：失败历史写进记忆再恢复（数据、代码、训练台账、评测） | 这条线有进展时 |
| [rmbench-final-config.md](rmbench-final-config.md) | RMBench 最终配置 B：batch / 学习率 / 步数、记忆长度（秒）、gist 压缩与输入 token 数、评测设置、权重位置和复现命令 | 要引用或复现 RMBench 配置时 |
| [rmbench-eval-env.md](rmbench-eval-env.md) | RMBench 仿真/评测环境（Pro5000）：路径、版本、启动、评测协议、渲染补丁、实测时间、坑 | 改评测环境或协议时 |
| [09-pro5000-quota-issue.md](09-pro5000-quota-issue.md) | Pro5000 父 / 子配额的排查记录（为什么只能提子配额 302297） | 配额规则有变化时 |

完整的设计推导（CoCo 和 OpenWAM 代码的逐项对照、实验矩阵、风险）在同级的
`../DESIGN.md`，这里不重复。代码在 `/mnt/cpfs/workspace/OpenWAM`（分支 `memory-openwam`）。
