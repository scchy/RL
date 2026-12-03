---
layout: home
title: AstraRL · 从公式到智能体
titleTemplate: false
hero:
  name: AstraRL
  text: 从公式到智能体
  tagline: 能跑、能学、能复现的强化学习项目。PyTorch 算法实现、中文系统教程与真实实验回放，都在一个地方。
  image:
    src: /logo.svg
    alt: AstraRL
  actions:
    - theme: brand
      text: 跑通第一个智能体
      link: /quickstart
    - theme: alt
      text: 从基础开始学习
      link: /guide
    - theme: alt
      text: GitHub
      link: https://github.com/scchy/RL
features:
  - title: 10+ 核心算法
    details: DQN、PPO、SAC、TD3、CQL、Decision Transformer，覆盖价值、策略、连续控制与离线 RL。
    link: /guide
    linkText: 查看算法地图
  - title: 公式与代码互相对照
    details: 从 MDP 和贝尔曼方程出发，不只调用 API，也理解每一步为什么这样实现。
    link: /zh-cn/01-强化学习概述
    linkText: 从第一课开始
  - title: 23 组实验回放
    details: CartPole、Atari、MuJoCo 等环境的 GIF、实验入口与参数记录可集中查阅。
    link: /results
    linkText: 查看实验结果
  - title: 最小示例可直接运行
    details: 基于 PyTorch 与 Gymnasium，默认 CPU、固定随机种子，不需要先理解复杂框架。
    link: /quickstart
    linkText: 四行命令开始
  - title: 论文笔记形成路径
    details: 从 TD、Dyna 到 Decision Transformer，把经典论文放在算法演进中阅读。
    link: /zh-cn/15-paper
    linkText: 浏览论文索引
  - title: 历史权重仍可验证
    details: 真实检查点参与 CI，覆盖 MLP、CNN 和共享 CNN 的严格加载与前向推理。
    link: https://github.com/scchy/RL/blob/main/tests/test_historical_checkpoints.py
    linkText: 查看兼容性测试
---

<div class="home-demo">

## 不只讲原理，也让你看到智能体学会行动

每段回放都对应环境与历史实验入口。先看效果，再沿文档理解实现，最后运行自己的实验。

[![Dueling DQN 在 CartPole-v1 上的历史实验回放](./pic/duelingDQN_CartPole-v1.gif)](./results.md)

[探索全部 23 组实验 →](./results.md)

</div>
