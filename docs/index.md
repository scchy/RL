---
layout: home
title: AstraRL · 从公式到智能体
titleTemplate: false
hero:
  name: AstraRL
  text: 从第一段代码到真正会行动的智能体
  tagline: 一条能跑通的强化学习路径。先运行，再理解，最后复现——PyTorch 实现、中文图解教程与真实实验回放都在一个地方。
  image:
    src: /logo.svg
    alt: AstraRL
  actions:
    - theme: brand
      text: 四行命令跑起来
      link: /quickstart
    - theme: alt
      text: 按任务选算法
      link: /guide
    - theme: alt
      text: 看实验回放
      link: /results
features:
  - title: 先跑通，再读懂
    details: 从 CartPole 最小示例开始，逐步进入 DQN、PPO、SAC 与离线 RL。每一步都有代码和图解。
    link: /quickstart
    linkText: 开始第一个实验
  - title: 从公式回到实现
    details: 不只解释“是什么”，也解释为什么这样更新、哪里容易失效，以及对应源码在哪里。
    link: /zh-cn/01-强化学习概述
    linkText: 建立算法直觉
  - title: 用真实结果检验理解
    details: 23 组历史实验回放与检查点清单一一对应；19 组可用权重，4 组缺失项明确说明。
    link: /results
    linkText: 查看实验与权重
---

<div class="home-content">

<section class="home-section">
  <div class="section-heading">
    <span class="eyebrow">START HERE</span>
    <h2>你想先做什么？</h2>
    <p>不用按目录硬读。选择一条最适合当前目标的路径。</p>
  </div>
  <div class="path-grid">
    <a class="path-card" href="/RL/quickstart">
      <span class="path-number">01</span>
      <h3>跑通一个智能体</h3>
      <p>复制四行命令，在 CPU 上训练 Double DQN。知道会输出什么，也知道下一步改哪里。</p>
      <strong>快速开始 →</strong>
    </a>
    <a class="path-card" href="/RL/guide">
      <span class="path-number">02</span>
      <h3>读懂一个算法</h3>
      <p>先建立交互与价值直觉，再看 DQN、PPO、SAC 的更新路径、图解和实现。</p>
      <strong>按任务选算法 →</strong>
    </a>
    <a class="path-card" href="/RL/results">
      <span class="path-number">03</span>
      <h3>查一组实验</h3>
      <p>对照环境、算法、历史入口与权重。看智能体真实行动，而不是只看一段成功描述。</p>
      <strong>浏览 23 组回放 →</strong>
    </a>
  </div>
</section>

<section class="home-section">
  <div class="section-heading">
    <span class="eyebrow">LEARNING MAP</span>
    <h2>一张图看懂学习顺序</h2>
    <p>先理解交互，再选择价值方法、策略优化或离线 RL。每条路线都回到可运行代码。</p>
  </div>
  <div class="algorithm-grid">
    <a href="/RL/zh-cn/02-隐马尔可夫决策过程" class="algorithm-card foundation">
      <span>基础</span><h3>MDP 与贝尔曼方程</h3><p>状态、动作、奖励与价值</p>
    </a>
    <a href="/RL/zh-cn/07-基于价值的DQN_DoubleDQN_DuelingDQN" class="algorithm-card value">
      <span>价值方法</span><h3>DQN 家族</h3><p>Double 与 Dueling 分别解决什么</p>
    </a>
    <a href="/RL/zh-cn/09-基于策略的PPO" class="algorithm-card policy">
      <span>策略优化</span><h3>PPO / TD3 / SAC</h3><p>稳定更新与连续控制</p>
    </a>
    <a href="/RL/zh-cn/17-batchRL_CQL" class="algorithm-card offline">
      <span>离线 RL</span><h3>CQL 与分布外动作</h3><p>没有在线交互，如何避免高估</p>
    </a>
  </div>
</section>

<section class="home-section">
  <div class="section-heading">
    <span class="eyebrow">EXPERIMENTS IN ACTION</span>
    <h2>复杂环境，成果直接看得见</h2>
    <p>从图像输入到高维连续控制。每组回放都能追溯到历史实验入口。</p>
  </div>
  <div class="demo-grid">
    <figure>
      <a href="/RL/results"><img src="./pic/PPO2_Humanoid-v4-simple.gif" alt="PPO2 在 Humanoid-v4 上的历史实验回放" loading="lazy" /></a>
      <figcaption><strong>PPO2 · Humanoid-v4</strong><span>376 维状态 / 17 维连续动作</span></figcaption>
    </figure>
    <figure>
      <a href="/RL/results"><img src="./pic/PPO2_Breakout_v5.gif" alt="PPO2 在 ALE Breakout-v5 上的历史实验回放" loading="lazy" /></a>
      <figcaption><strong>PPO2 · ALE/Breakout-v5</strong><span>图像观测 / 共享 CNN 策略</span></figcaption>
    </figure>
  </div>
  <p class="section-link"><a href="/RL/results">查看全部 23 组实验与检查点清单 →</a></p>
</section>

</div>
