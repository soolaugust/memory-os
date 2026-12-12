# 认知与能力底座

> 共 8 条。只收高度抽象、能改变动作的认知；事实与日志不入此层。

## harness

### harness 活动量不是进展

- 触发：设计或评估任何自动化 loop / 看板 / 简报
- 判据：进度信号必须绑定'产出物状态的变化'（合入、发布、被引用），不能绑定'候选换了一个''跑了一轮'；否则 loop 会永远触发继续条件
- 证据：linux-dev 成长 loop：31,062 轮、唯一正文 13,573 条（重复 56.3%）、单段重复 2,231 次、最终 0 个 patch；progress_key 把候选 id 变化当进度，watchdog 永不触发
- 反例：探索性任务在早期只能以投入量计，但必须有到期升级到人的机制

## kernel

### kernel 平台差异靠跨实现对照发现

- 触发：审 vendor 调度/电源代码，或在单一平台上看不出问题时
- 判据：单看 diff 永远发现不了'另一侧有守卫、这一侧没有'，必须把同名函数在另一平台的实现拉出来并排比对
- 证据：2026 年 110 笔调度域 bugfix 里 20 笔属于平台差异类，典型是 qcom 有守卫、mtk 缺守卫（next-2/backend/review_cross_platform.py）
- 反例：两侧实现结构完全不同（如完全不同的框架）时，对照会制造假阳性

### kernel 先问原作者为什么没修

- 触发：看到 XXX / TODO / FIXME，或觉得某处'明显该修'
- 判据：先回答原作者为什么留着它：是不知道、知道但有代价、还是设计约束导致没有好解法；答不出来之前禁止动手
- 证据：2026-05-12：bpf_scx_check_member 的 XXX 是刻意设计，sched_ext_ops 与 _cid 的 offset 故意相同以复用 check_member（ext_internal.h:863），分开注册会破坏它
- 反例：原作者已离职或注释明确写了'暂时'，可以按新约束重估

### kernel selftest 必须能在坏内核上 FAIL

- 触发：设计或提交一个 selftest
- 判据：先回答'这个检测在 buggy 内核上会产生什么可观测错误'；答不出或存在补偿机制让它永远 PASS，这个测试等于没有
- 证据：init_task_cnt == exit_task_cnt 类陷阱：bpf_link__destroy 触发 scx_ops_disable 会补调 exit_task，坏内核也 PASS（linux-dev/CLAUDE.md 4b）
- 反例：纯覆盖率补充且有 maintainer 明确要求时可以不要求 FAIL 证明

### kernel 修复范围由根因抽象层决定

- 触发：确认一个 bug 后，动手写 fix 之前
- 判据：先判断根因在哪一层（状态机/锁粒度/不变量），再枚举同层还有哪些路径会因同一根因出错；修复范围由根因决定，不由已观察到的症状决定
- 证据：2026-05-06：修了已观察到的 NULL deref + 资源泄漏，Tejun 从状态机层加 SCX_TASK_INIT_BEGIN/DEAD，一次覆盖 root-enable + sub-sched + disable，范围大得多
- 反例：根因层缺少表达手段时，症状级修补可能是唯一可行解，但要标注为临时方案

### kernel 锁外可见性不对称

- 触发：看到 WRITE_ONCE/READ_ONCE，或审查并发路径上的共享字段
- 判据：同一表达式只在写侧有 WRITE_ONCE、读侧仍是裸访问，就是缺陷候选；WRITE_ONCE 只防撕裂，防不了顺序，顺序要靠 smp_mb 或成对屏障
- 证据：2026-03 sched_ext 有 6 个 READ_ONCE/WRITE_ONCE 补丁合入（7a84645/9adfcef/3f27958/0927780/2fcfe59 等）
- 反例：读写都在同一把锁内时，WRITE_ONCE 只是给锁外读者看的，不算不对称

## review

### review review 先找丢了什么，不是加了什么

- 触发：审查任何 diff
- 判据：先看它删掉、内联或绕过了哪些检查（affinity、cpu_active、锁、边界），再看新增逻辑；回归大多来自'被替换掉的旧路径原本有的保护'
- 证据：2026-12-11 Vincent v4 patch 12 把 move_queued_task() 内联后丢了 is_cpu_allowed()/cpu_active()，新 push 路径会把任务推到 affinity 外或 offline CPU，Sashiko 判 High×2
- 反例：纯新增文件或纯格式化 diff 没有'被删掉的保护'可看

## upstream

### upstream 批量机械修复会被当成 slop 回退

- 触发：准备提交一批 cleanup / selftest / 注释类改动
- 判据：先问每条改动是否被上游真正需要；机械改动若不能证明行为价值，即使 checkpatch 全绿也会被 revert，并损害后续提交的可信度
- 证据：2026-03-22 合入的 selftests/sched_ext SCX_ENQ_IMMED 测试，4 天后被 Tejun revert，理由原文 'superficial, likely AI-generated slop, and flaky'（c6f99d0ecc90）
- 反例：maintainer 明确在 TODO/邮件里要求过的清理，属于被需要
