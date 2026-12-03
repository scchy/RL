## 变更说明

说明解决的问题、主要行为变化和关联 Issue。

## 验证

- [ ] `pytest --cov=RLAlgo --cov=RLUtils --cov-report=term-missing --cov-fail-under=40`
- [ ] `ruff check src/RLAlgo src/RLUtils tests examples`
- [ ] `python -m build`
- [ ] README 和变更记录已按需更新
- [ ] 未加入无关格式化、文件权限或实验产物变化

请粘贴实际执行的命令和结果，并说明未验证的风险。
