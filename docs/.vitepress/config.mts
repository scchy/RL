import mathjax3 from 'markdown-it-mathjax3'
import { withMermaid } from 'vitepress-plugin-mermaid'

export default withMermaid({
  lang: 'zh-CN',
  title: 'AstraRL',
  description: '从公式到智能体：PyTorch 强化学习算法、中文教程、论文笔记与可复现实验。',
  base: '/RL/',
  cleanUrls: true,
  lastUpdated: true,
  appearance: true,
  head: [
    ['link', { rel: 'icon', type: 'image/svg+xml', href: '/RL/logo.svg' }],
    ['meta', { property: 'og:type', content: 'website' }],
    ['meta', { property: 'og:locale', content: 'zh_CN' }],
    ['meta', { property: 'og:title', content: 'AstraRL · 从公式到智能体' }],
    ['meta', { property: 'og:description', content: '能跑、能学、能复现的强化学习项目。' }]
  ],
  mermaid: {
    theme: 'default'
  },
  markdown: {
    lineNumbers: true,
    image: { lazyLoading: true },
    config: (md) => {
      md.use(mathjax3)
    }
  },
  sitemap: {
    hostname: 'https://scchy.github.io/RL/'
  },
  themeConfig: {
    logo: '/logo.svg',
    siteTitle: 'AstraRL',
    nav: [
      { text: '首页', link: '/' },
      { text: '快速开始', link: '/quickstart' },
      { text: '学习路线', link: '/guide' },
      { text: '实验回放', link: '/results' },
      { text: '论文笔记', link: '/zh-cn/15-paper' }
    ],
    sidebar: [
      {
        text: '开始学习',
        items: [
          { text: '学习路线', link: '/guide' },
          { text: '快速开始', link: '/quickstart' },
          { text: '历史实验结果', link: '/results' }
        ]
      },
      {
        text: '基础理论',
        collapsed: false,
        items: [
          { text: '1. 强化学习概述', link: '/zh-cn/01-强化学习概述' },
          { text: '2. 马尔可夫决策过程', link: '/zh-cn/02-隐马尔可夫决策过程' },
          { text: '3. 贝尔曼方程', link: '/zh-cn/03-贝尔曼方程' },
          { text: '4. 基于价值的探索方法', link: '/zh-cn/04-基于价值的探索方法总结' },
          { text: '5. 传统表格方法', link: '/zh-cn/05-基于价值的传统表格方法总结' }
        ]
      },
      {
        text: '价值方法',
        collapsed: false,
        items: [
          { text: '6. 策略梯度', link: '/zh-cn/06-基于价值的策略梯度' },
          { text: '7. DQN、Double DQN 与 Dueling DQN', link: '/zh-cn/07-基于价值的DQN_DoubleDQN_DuelingDQN' },
          { text: '8. 深度强化学习方法总结', link: '/zh-cn/08-基于价值的DRL方法总结' }
        ]
      },
      {
        text: '策略优化',
        collapsed: true,
        items: [
          { text: '9. 置信域算法', link: '/zh-cn/09_1_置信域算法' },
          { text: '10. PPO 与 Actor-Critic', link: '/zh-cn/09-基于策略的PPO' },
          { text: '11. PPO2', link: '/zh-cn/10-基于策略的PPO2' },
          { text: '12. DDPG', link: '/zh-cn/11-基于策略的离线算法DDPG' },
          { text: '13. TD3', link: '/zh-cn/12-基于策略的离线算法TD3' },
          { text: '14. Soft Q-Learning', link: '/zh-cn/13pre_2017_softQ' },
          { text: '15. SAC', link: '/zh-cn/13-基于策略的离线算法SAC' },
          { text: '16. 策略方法总结', link: '/zh-cn/14-基于策略的方法总结' }
        ]
      },
      {
        text: '离线与前沿',
        collapsed: true,
        items: [
          { text: '17. Offline RL 与 CQL', link: '/zh-cn/17-batchRL_CQL' },
          { text: '18. Decision Transformer 选择时机', link: '/zh-cn/papers/2024_When_should_we_prefer_DECISION_TRANSFORMERS_FOR_offline-RL' },
          { text: '19. RLHF 与 DeepSeek-R1', link: '/zh-cn/16-RLHF_VS_deepseek-r1' }
        ]
      },
      {
        text: '论文笔记',
        collapsed: true,
        items: [
          { text: '论文索引', link: '/zh-cn/15-paper' },
          { text: '1983：Neuronlike Adaptive Elements', link: '/zh-cn/papers/1983_Neuronlike_adaptive_elements_that_can_solve_difficult_learning_control_problems' },
          { text: '1988：Temporal Differences', link: '/zh-cn/papers/1988_Learning_to_predict_by_the_methods_of_temporal_differences' },
          { text: '1990：Pavlovian Reinforcement', link: '/zh-cn/papers/1990_Time-derivative_models_of_Pavlovian_reinforcement' },
          { text: '1991：Dyna', link: '/zh-cn/papers/1991_Dyna_an_integrated_architecture_for_learning_planning_and_reacting' },
          { text: '1991：Direct Adaptive Optimal Control', link: '/zh-cn/papers/1991_RL_is_direct_daptive_optimal_control' },
          { text: '1992：Delta-Bar-Delta', link: '/zh-cn/papers/1992_Adapting_bias_by_gradient_descent_An_incremental_version_of_delta-bar-delta' },
          { text: '1992：Gain Adaptation', link: '/zh-cn/papers/1992_Gain_adaptation_beats_least_squares' },
          { text: '1996：Generalization in RL', link: '/zh-cn/papers/1996_Generalization_in_RL_' },
          { text: '1999：Policy Gradient Methods', link: '/zh-cn/papers/1999_Policy_gradient_methods_for_rl_with_function_approximation' },
          { text: '2000：Eligibility Traces', link: '/zh-cn/papers/2000_Eligibility_traces_for_off-policy_policy_evaluation' },
          { text: '2016：Decision Transformer', link: '/zh-cn/papers/2016-DT' },
          { text: '2017：ICM', link: '/zh-cn/papers/2017_ICM' }
        ]
      }
    ],
    search: {
      provider: 'local',
      options: {
        locales: {
          root: {
            translations: {
              button: { buttonText: '搜索文档', buttonAriaLabel: '搜索文档' },
              modal: {
                noResultsText: '没有找到相关内容',
                resetButtonTitle: '清除查询条件',
                backButtonTitle: '关闭搜索',
                displayDetails: '显示详细列表',
                footer: {
                  selectText: '选择',
                  navigateText: '切换',
                  closeText: '关闭'
                }
              }
            }
          }
        }
      }
    },
    outline: { level: [2, 3], label: '本页目录' },
    docFooter: { prev: '上一篇', next: '下一篇' },
    lastUpdated: { text: '最后更新' },
    editLink: {
      pattern: 'https://github.com/scchy/RL/edit/main/docs/:path',
      text: '在 GitHub 上编辑此页'
    },
    socialLinks: [
      { icon: 'github', link: 'https://github.com/scchy/RL', ariaLabel: 'GitHub 仓库' }
    ],
    footer: {
      message: '基于 MIT 许可发布',
      copyright: 'Copyright © Scc_hy · Built with VitePress'
    },
    sidebarMenuLabel: '文档目录',
    returnToTopLabel: '回到顶部',
    darkModeSwitchLabel: '外观',
    lightModeSwitchTitle: '切换到浅色模式',
    darkModeSwitchTitle: '切换到深色模式',
    externalLinkIcon: true
  }
})
