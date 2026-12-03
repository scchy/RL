# AGENTS.md — 项目宪法与通用工程纪律

本文件为全仓库常驻规范。所有编码、分析与文档操作均须严格遵守。

---

## 1. 工程核心准则 (Karpathy's 4 Principles)

1. **Think Before Coding**：动手前显式陈述假设、边界条件与改动计划，存在歧义先澄清，绝不闷头猜。
2. **Simplicity First**：只写解决当前问题的最少代码，拒绝过度抽象与为假想需求预留扩展。
3. **Surgical Changes**：做外科手术式修改——只碰必须改动的文件与行，严格匹配现有代码风格，不顺手重写无关逻辑。
4. **Goal-Driven Execution**：先将任务转化为可验证的目标（单元测试、确定性断言、基准指标），再循环修改直至验证通过。

---

## 2. 反缝合怪纪律 (Anti-Frankenstein Laws)

多 Agent 接力开发必须守住以下四条底线：

- **Zero Duplicate Utils**：新增工具函数前必须先全局检索现有实现，严禁重复造轮子。
- **No Fear-Driven Wrappers**：禁止出于兼容恐惧增加无意义的透传封装、套娃类或多余适配层。
- **No Patch-on-Patch Boolean Flags**：禁止通过堆叠 `use_v2` / `enable_fix` 等布尔开关打补丁；需要变更逻辑时直接重构清晰路径。
- **Zero Dead Code Tolerance**：废弃函数、未用导入、注释掉的旧代码块必须同步清理，零容忍残留。

---

## 3. 真理来源与目录卫生

- **核心真理源**：`ROADMAP.md`（里程碑）、`DESIGN.md`（架构与关键设计）。重大改动前须先核对，变更后同步更新。
- **过程文档 (`docs/`)**：
  - `docs/todo_<topic>.md`：短期任务拆解；完成后将有效结论归档并**立即删除**该文件。
  - `docs/Progress.md`：记录阶段性进展；达成阶段目标后提炼里程碑回写至 `ROADMAP.md`。
- **临时隔离区（已配置 `.gitignore`）**：
  - `_tmp_code/`：所有一次性验证脚本、探查代码。
  - `_tmp_docs/`：所有临时草稿、中间分析笔记与备选方案。
  - 严禁将临时文件写入 `src/`、`docs/` 或仓库根目录。

---

## 4. Commit 规范

采用 Conventional Commits，格式：`<type>(<scope>): <subject>`

- **常用 Type**：`feat`（新功能）、`fix`（修复）、`refactor`（重构）、`perf`（性能优化）、`docs`（文档）、`test`（测试）、`chore`（构建/杂项）。
- **要求**：单次提交只做一件事；标题简洁直述改动意图；提交前确认核心验证通过且无 `_tmp_*` 污染。

---

## 5. 任务路由表 (Task Routing)

执行特定领域任务时，必须按需加载对应专业规范，勿凭直觉发挥：

| 任务类型 | 必载规范 / Skill | 说明 |
| :--- | :--- | :--- |
| **PyTorch 模型开发 / 训练 / 调优** | `fast-dl-training` Skill | 遵循训练加速、显存优化与实验规范 |
| **技术博客 / 深度复盘 / 文档写作与审稿** | `docs/AGENTS.md` | 遵循四阶段写作流程、真实性门禁与中文排版规范 |
| **数据分析 / 实验归因 / 业务报告** | `analysis/AGENTS.md`（或 `ana-report` Skill） | 遵循 ANA Struct 五章结构与数据门禁 |
