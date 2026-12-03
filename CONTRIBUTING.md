# 贡献指南

## 开发环境

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
pytest
ruff check src/RLAlgo src/RLUtils tests examples
```

核心测试不需要 GPU、Atari ROM 或外部服务。修改 CUDA 路径时，还应执行一次 `examples/quickstart_dqn.py --device cuda` 冒烟训练。

## 提交前检查

- 为 bug 修复添加能复现原问题的回归测试。
- 保持现有算法构造参数和 `policy/update/save_model` 接口兼容；不兼容变更必须在变更记录中说明。
- 运行 `pytest --cov=RLAlgo --cov=RLUtils --cov-report=term-missing --cov-fail-under=40`。
- 运行 Ruff 和 `python -m build`。
- 修改 README 链接时，确保 `tests/test_readme.py` 通过。
- 不提交 `runs/`、W&B 日志、缓存或新生成的大模型文件。

## 代码原则

- 优先修复算法正确性和可复现性，再进行接口美化。
- 可选能力使用延迟导入，并在错误信息中说明对应安装扩展。
- 不使用宽泛异常捕获隐藏训练错误；备用分支只捕获预期的具体异常。
- 新实验应记录环境 ID、种子、设备、依赖版本和评估方式。

## 提交与评审

建议按“核心修复、测试、文档、工程配置”拆分小提交。提交信息使用 `type: summary`，常见类型包括 `fix`、`feat`、`refactor`、`test`、`docs` 和 `build`。Pull Request 应说明行为变化、验证命令及未覆盖的风险。
