# Pro5000（5kpro）配额问题描述（转运维用，2026-09-29 01:30 UTC 整理）

**账号 / 环境**
- 阿里云 PAI DLC，region cn-wulanchabu。提交账号 uid 200245584547022500（yxxie）。
- 配额结构（API 查到）：父配额 `quotam3rsay5sm3t`（ai_pai_quota_5kpro，3 台 × 8 卡 = 24 卡，绑 workspace 293248）；两个子配额把 24 卡全部分完：`quotau0c7pmspzrt`（main_5kpro，16 卡，绑 workspace 302297）和 `quota2roniip3565`（beijing_5kpro，8 卡）。
- 我们的 job 规格都很小：1 GPU / 16 CPU / 128 GiB，单 pod，镜像里是 CPU 渲染的仿真评测。

**症状（都是实测，带时间与 job id）**
1. **整棵配额树的已用量一直停在 8 卡，剩下 16 卡分不出去。** 控制台配额显示空 16 卡，三台机器各还空 6 / 4 / 6 卡、157–223 核、586–1214 GiB 内存，但所有排队 job 都报 `CheckSelfQuotaFailed`（"resource limit or resource fragment"），包括 beijing 子配额里别人的 1 卡 job（该子配额 8 卡一张没用）。2026-09-28 全天如此。
2. **父级一有排队，子配额一律不放行。** 我们在父配额 293248 排队时，子配额 302297 的 job 排队原因是 "dequeued fail limit by parent has pending items"。2026-09-28 20:12 UTC 我们把父级排队的 job 全部撤掉（例：dlc7wmy2y3s3eeie、dlc86mjgqju6vjym 等 15 个；dlc12vcsgapmitd0 等 5 个），子配额才开始放行，但症状 1 没有变化。
3. **子配额放行后的 pod 被系统性驱逐。** 21:45 UTC 起子配额 302297 陆续调度 pod，但每个 pod 调度上去几秒到十几分钟就被踢掉：`Status: Failed, SubStatus: Preempted/Evicted, ReasonCode: JobEvicted, ReasonMessage: "pod ...-master-0 is being preempted/evicted"`。例子：dlc1qbvc3ul1ydj9（22:17 起、22:18:25 被驱逐）、dlc1q1vqq2cw0d3n（22:15，日志都没写出来）、dlc1qluxhm9rw5ke（22:21 调度、跑了约 10 分钟被驱逐）、dlc1p7wykqq3s3o4（22:5x）、dlc1ft9vre5xtf9k（23:08 Failed）。被驱逐时配额树已用量仍是 8 卡，也就是说不是被更高优先级的任务挤掉的。
4. 排队 job 反复出现 `ReasonCode: JobEnqueued, ReasonMessage: "Rollback to queue"`（例 dlc1dvjqx6a23lqn，2026-09-29 01:24 UTC 仍在排队）。
5. 现状（2026-09-29 01:24 UTC）：302297 Running 3 / Queuing 4；293248 Running 2 / Queuing 0。总共只有 5 个 1 卡 job 在跑，与"8 卡上限"一致。

**我们这边已经排除的原因**
- 不是节点碎片或规格太大（见症状 1 的空闲资源）。
- 不是角色资源上限（撞角色上限时排队原因会写 "limited by Role …"；自定义角色只有模块权限，工作空间 ListResources 为空）。
- 不是跨工作空间挂载：302297 的 pod 已验证能读写注册在 293248 下的 CPFS 数据源。
- 不是我们提交太多：父级排队全撤掉后症状不变。
- 我们的 AK 查资源组节点被拒（403，pai:GetResourceGroup），看不到节点侧信息。

**请运维帮忙查**
1. 父配额 `quotam3rsay5sm3t` 是否有隐藏的总量或并发上限约 8 卡；或者 3 台机器里是否只有 8 张 GPU 处于健康可分配状态（另外 16 张是否被标记不可调度、或被别的资源组占用）。
2. 子配额 `quotau0c7pmspzrt` 下 pod 被 preempted/evicted 的触发方是谁：是配额超卖回收、节点驱逐（资源压力 / 健康检查），还是抢占策略；请给驱逐事件的节点侧原因。
3. "父级有排队则子配额不放行"是不是预期行为；如果是，我们以后只提子配额。

**影响**：两条评测线（RMBench 8 任务 90 个 job、Zeva 复核约 12 个 job）从 2026-09-28 下午起基本停滞，按现在的速度要拖一周以上。

---
**2026-09-29 04:05 UTC 处理**：运维回复（用户转述截图）：直接对父配额申请的 DLC 起不来，又压住 main 子配额的任务，要求先停掉；以后要跑先协调资源。已停父配额 293248 上最后两个在跑的 job：dlc13pbklm12bvcx（zeva B-kettle）、dlc135cdu2kz12jb（zeva B-microwave）；293248 上无排队。子配额 302297 上的 7 个 job（RMBench 6 片 + Zeva C-microwave）未动，等用户/运维定。规则：以后不再往 293248 提任务。

**2026-09-29 06:14–07:30 UTC**：linhaifeng（208438780973836834）手动停了我们在子配额 302297 里跑着的 3 个 job（blocks_ranking_try s6、s0 重提、expertcache2；ReasonMessage "Job is stopped by 208438780973836834"）；另有 s2、s4 两片跑了几小时后被驱逐（06:06 / 06:38）。10:54 UTC 我们自己（200245584547022500）撤回了剩下的 3 个排队/在跑 job，暂停 Pro5000 上的一切自动提交，等用户和运维协调。之后没有再提交。

**2026-09-30 00:59 UTC 快照（实测，`tools/pai_quota_status.py`）**：父配额 14/24 已用、空 10；main_5kpro 6/16 已用（linhaifeng 4、cailvpan 1、jingjunqi 1），**一整台 0/8 空闲，排队 0**；beijing 子配额有 2 个 4 卡 job 因 CPU 不足排队（与我们无关）。→ 症状 1（整棵树卡在 8 卡）已不存在；现在不跑纯粹是我们自己暂停、等协调。驱逐原因运维仍未答复；09-29 06:38 之后我们在子配额跑过的 job（cover_blocks s0，3.4 h）没有被驱逐。
