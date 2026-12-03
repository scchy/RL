# AstraRL 架构与关键设计

本文记录当前架构及兼容性决策，与 `ROADMAP.md` 的版本计划配套维护。

## 目录边界

- `src/RLAlgo/`：算法、网络和历史检查点适配，不依赖实验脚本。
- `src/RLUtils/`：配置、经验池、训练评估和环境工具，通过 `policy/update` 接口调用 Agent。
- `examples/`：面向新用户的最小可运行入口。
- `tests/`：单元、集成、文档、布局和历史权重测试。
- `docs/`：VitePress 教程与实验结果。
- `projects/`：独立算法实践。
- `experiments/`：课程、自学、日志和探索性内容，不进入核心 wheel。

## 核心依赖方向

官方示例调用 `RLAlgo` 与 `RLUtils`；算法实现保持独立，训练器不继承或包装 Agent。历史实验继续沿用现有导入路径，品牌变化不改变 Python API。

基础依赖仅包含 PyTorch、Gymnasium、NumPy、Cloudpickle 和 tqdm。Atari、EnvPool、W&B、离线数据与绘图能力通过可选依赖安装并延迟导入。

## 检查点兼容

历史权重以 `state_dict` 为主。兼容适配必须明确到具体参数或历史结构，禁止无条件 `strict=False`。

当前适配包括：旧 SAC 可选参数、PPO Normal 输出头、TD3 CNN LayerNorm、共享 PPO CNN 首层 MLP，以及 CQL 归一化参数形状。新结构变更必须同步更新 `tests/test_historical_checkpoints.py`。

## 验证设计

- 算法更新测试验证真实反向传播，而非仅检查导入。
- 历史权重测试验证真实文件加载与前向推理。
- CI 在 Python 3.10–3.12 执行 Ruff、pytest、覆盖率和发行包构建。
- CUDA 冒烟测试在本机 `sccRL` 环境执行，不作为公共 CI 的硬件前提。

## 发布边界

`v*` 标签触发测试、wheel/sdist 构建、GitHub Release 和 GHCR 镜像发布。容器只包含核心包与官方示例，使用 CPU 版 PyTorch；历史模型、课程实验和文档资产不进入镜像。

## 简化约束

新工具函数先检索现有实现；不为假想需求增加抽象、布尔开关或透传层。临时验证代码和文档分别放入 `_tmp_code/`、`_tmp_docs/`，不得进入核心源码或根目录。
