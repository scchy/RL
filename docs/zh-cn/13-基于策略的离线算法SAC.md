# SAC：在回报之外，保留恰到好处的探索

只追求当前估计的最高回报，策略可能过早变得确定，错过更好的动作。Soft Actor-Critic（SAC）把策略熵加入目标：既希望回报高，也希望保留合理随机性。

<DiagramView src="/diagrams/sac-entropy.svg" alt="SAC 最大熵目标与 Actor-Critic 更新路径" />

可以把 SAC 的更新理解成三件事同时发生：

1. 两个 Critic 取较小 Q 值，降低高估；
2. Actor 在价值目标中减去 $\alpha\log\pi$，让高价值与探索共同决定更新；
3. 自动调节温度 $\alpha$，让策略熵逐渐接近目标值，而不是手动固定探索强度。

**对照源码**：[`src/RLAlgo/SAC.py`](https://github.com/scchy/RL/blob/main/src/RLAlgo/SAC.py) 中的 `calc_target` 对应软价值目标，`update` 依次完成双 Critic、Actor、温度 $\alpha$ 和目标网络的更新。

## 13.1 简介

DDPG 训练非常不稳定，收敛性比较差，对超参数比较敏感，难以适应不同的复杂环境。一个更加稳定的离线策略算法 Soft Actor-Critic（SAC）在2018年被提出。SAC 的前身是 Soft Q-learning，它们都属于最大熵强化学习的范畴。Soft Q-learning 不存在一个显式的策略函数，而是使用一个函数的波尔兹曼分布，在连续空间下求解非常麻烦。于是 SAC 提出使用一个 Actor 表示策略函数（随机性策略），从而解决这个问题。

## 13.2 最大熵强化学习

在强化学习中，我们可以使用$H(\pi(.|s))$来表示策略$\pi$在状态`s`下的随机程度。

最大熵强化学习（maximum entropy RL）的思想就是除了要最大化累积奖励，还要使得策略更加随机。强化学习的目标中就加入了一项熵的正则项：  
$$\pi^*=argmax_\pi E_\pi[\sum_t(r(s_t, a_t) + \alpha H(\pi(a_t|s_t))]$$

熵正则化增加了强化学习算法的探索程度，$\alpha$越大，探索性就越强，有助于加速后续的策略学习，并减少策略陷入较差的局部最优的可能性（和UCB的探索方式有点像）。

## 13.3 SAC的优化

1. 避免V对动作空间进行积分，做了调整
   1. 初始(SQL)： $V^{\overline{\theta}}_{soft}(s_t)=\alpha log E_{q_{a^\prime}}[\frac{e^{\frac{1}{\alpha}Q^{\overline{\theta}}_{soft}(s_t, a^\prime )}}{q_{a^\prime}(a^\prime)}]$
   2. 调整后：$V(s_t) = E_{a_t \sim \pi}[Q(s_t, a_t) - \alpha log \pi(a_t|s_t)]$
   3. $Q_{tar} = r+\gamma * [Q(s_{t+1}, a_{t+1}) - \alpha log \pi(a_{t+1}|s_{t+1})]$
   4. 同时用2个critic网络+2个critic-target网络来解决高估和Bootstrapping问题
2. actor
   1. 将策略空间限制为某一类空间，并使用 `reparameterization trick`
   2. 原始：$J(\phi) = E_{s_t \sim D}[D_{KL}(\pi^\prime(.|s_t) || \frac{e^{Q^{\pi_{old}}(s_t, .)}}{Z} )]$
   3. 调整后: $J(\phi) = E_{s_t \sim D, \epsilon \sim N}[\alpha log \pi(f_\phi(\epsilon; s_t)|s_t) - Q(f_\phi(\epsilon; s_t), s_t)]$
      1. $f_\phi(\epsilon; s_t)$: $\epsilon$ 从高斯分布中采样（下列实现是用tanh_normal分布）
      2. 实际实现+蒙特卡洛：$J(\phi) = \alpha log \pi(a_t|s_t) - Q(a_t, s_t)$
3. 可变熵权重
   1. $min J(\alpha) = E_{a_t \sim \pi_t}[-\alpha log \pi_t(a_t, s_t) - \alpha H_0]$
      1. $H_0$: 可以设置为固定值，一般可以设置成<font color=darkred> -1*动作空间</font>

## 13.4 Pytorch实践

策略网络（`Actor`）直接输出确定性action, 和动作的熵

```python
class policyNet(nn.Module):
    def __init__(self, state_dim: int, hidden_layers_dim: typ.List, action_dim: int, action_bound: float=1.0):
        super(policyNet, self).__init__()
        self.action_bound = action_bound
        self.features = nn.ModuleList()
        for idx, h in enumerate(hidden_layers_dim):
            self.features.append(nn.ModuleDict({
                'linear': nn.Linear(hidden_layers_dim[idx-1] if idx else state_dim, h),
                'linear_action': nn.ReLU(inplace=True)
            }))
        self.fc_mu = nn.Linear(hidden_layers_dim[-1], action_dim)
        self.fc_std = nn.Linear(hidden_layers_dim[-1], action_dim)

    def forward(self, x):
        for layer in self.features:
            x = layer['linear_action'](layer['linear'](x))
        
        mean_ = self.fc_mu(x)
        std = F.softplus(self.fc_std(x)) + 3e-5
        dist = Normal(mean_, std)
        normal_sample = dist.rsample()
        log_prob = dist.log_prob(normal_sample)
        action = torch.tanh(normal_sample)
        # 计算tanh_normal分布的对数概率密度
        log_prob = log_prob - torch.log(1 - torch.tanh(action).pow(2) + 1e-5)
        return  action * self.action_bound, log_prob

```

DQN输入state返回所有action的价值，再用max选取action  
SAC和DDPG的ValueNet一样直接以state和action为入参，输出价值

```python
class valueNet(nn.Module):
    def __init__(self, state_action_dim: int, hidden_layers_dim: typ.List):
        super(valueNet, self).__init__()
        self.features = nn.ModuleList()
        for idx, h in enumerate(hidden_layers_dim):
            self.features.append(nn.ModuleDict({
                'linear': nn.Linear(hidden_layers_dim[idx-1] if idx else state_action_dim, h),
                'linear_activation': nn.ReLU(inplace=True)
            }))
        
        self.head = nn.Linear(hidden_layers_dim[-1] , 1)


    def forward(self, state, action):
        x = torch.cat([state, action], dim=1).float() # 拼接状态和动作
        for layer in self.features:
            x = layer['linear_activation'](layer['linear'](x))
        return self.head(x) 

```

### 13.3.1 构建智能体

同时在action直接输出，不加噪声

```python

class SAC:
    """
    一个策略网络
    两个价值网络
    两个目标网络
    """
    def __init__(
        self,
        state_dim: int,
        hidden_layers_dim: typ.List[int],
        action_dim: int,
        actor_lr: float,
        critic_lr: float,
        alpha_lr: float,
        gamma: float,
        SAC_kwargs: typ.Dict,
        device: torch.device   
    ):
        self.actor = policyNet(state_dim, hidden_layers_dim, action_dim, action_bound=SAC_kwargs.get('action_bound', 1.0)).to(device)
        self.critic_1 = valueNet(state_dim+action_dim, hidden_layers_dim)
        self.critic_2 = valueNet(state_dim+action_dim, hidden_layers_dim)
        # 令目标Q网络的初始参数和Q网络一样
        self.target_critic_1 = deepcopy(self.critic_1)
        self.target_critic_2 = deepcopy(self.critic_2)
        self._critic_to_device(device)
        
        # optim
        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=actor_lr)
        self.critic_1_opt = torch.optim.Adam(self.critic_1.parameters(), lr=critic_lr)
        self.critic_2_opt = torch.optim.Adam(self.critic_2.parameters(), lr=critic_lr)
        
        # 使用alpha的log值,可以使训练结果比较稳定
        self.log_alpha = torch.tensor(np.log(0.01), dtype=torch.float, requires_grad=True)
        self.log_alpha_opt = torch.optim.Adam([self.log_alpha], lr=alpha_lr)
        
        self.gamma = gamma
        self.device = device
        self.tau = SAC_kwargs.get('tau', 0.05)
        self.target_entropy = SAC_kwargs['target_entropy']
            
    def _critic_to_device(self, device):
        self.critic_1 = self.critic_1.to(device)
        self.critic_2 = self.critic_2.to(device)
        self.target_critic_1 = self.target_critic_1.to(device)
        self.target_critic_2 = self.target_critic_2.to(device)
    
    def policy(self, state):
        state = torch.FloatTensor([state]).to(self.device)
        action = self.actor(state)[0]
        return action.detach().numpy()[0]


    def calc_target(self, reward, next_state, dones):
        # 计算目标Q值
        next_actions, log_prob = self.actor(next_state)
        # entropy = -log_prob
        q1_v = self.target_critic_1(next_state, next_actions)
        q2_v = self.target_critic_2(next_state, next_actions)
        next_v = torch.min(q1_v, q2_v) - self.log_alpha.exp() * log_prob
        return reward + self.gamma * next_v * ( 1 - dones )


    def soft_update(self, net, target_net):
        for param_target, param in zip(target_net.parameters(), net.parameters()):
            param_target.data.copy_(
                param_target.data * (1 - self.tau) + param.data * self.tau
            )


    def update(self, samples):
        state, action, reward, next_state, done = zip(*samples)


        state = torch.FloatTensor(state).to(self.device)
        action = torch.tensor(action).to(self.device)
        reward = torch.tensor(reward).view(-1, 1).to(self.device)
        reward = (reward + 10.0) / 10.0  # 和TRPO一样,对奖励进行修改,方便训练
        next_state = torch.FloatTensor(next_state).to(self.device)
        done = torch.FloatTensor(done).view(-1, 1).to(self.device)
        
        td_target = self.calc_target(reward, next_state, done)
        # update critic net
        critic_1_loss = torch.mean(
            F.mse_loss(self.critic_1(state, action).float(), td_target.float().detach())
        )
        critic_2_loss = torch.mean(
            F.mse_loss(self.critic_2(state, action).float(), td_target.float().detach())
        )
        self.critic_1_opt.zero_grad()
        critic_1_loss.backward()
        self.critic_1_opt.step()
        self.critic_2_opt.zero_grad()
        critic_2_loss.backward()
        self.critic_2_opt.step()
        
        # update actor
        new_act, log_prob = self.actor(state)
        q1_v = self.target_critic_1(next_state, new_act)
        q2_v = self.target_critic_2(next_state, new_act)
        actor_loss = torch.mean(self.log_alpha.exp() * log_prob - torch.min(q1_v, q2_v))
        self.actor_opt.zero_grad()
        actor_loss.backward()
        self.actor_opt.step()
    
        # update alpha
        alpha_loss = torch.mean((-log_prob - self.target_entropy).detach() * self.log_alpha.exp())
        self.log_alpha_opt.zero_grad()
        alpha_loss.backward()
        self.log_alpha_opt.step()
        
        self.soft_update(self.critic_1, self.target_critic_1)
        self.soft_update(self.critic_2, self.target_critic_2)


```

### 13.3.2 智能体训练

注意设置`tau`要设置小一些

```python

class Config:
    num_episode = 230
    state_dim = None
    hidden_layers_dim = [ 64, 64 ]
    action_dim = 20
    actor_lr = 3e-5
    critic_lr = 5e-4
    alpha_lr = 5e-4
    SAC_kwargs = {
        'tau': 0.05, # soft update parameters
        'target_entropy': 0.01,
        'action_bound': 1.0
    }
    gamma = 0.95
    device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')
    buffer_size = 10240
    minimal_size = 1024
    batch_size = 128
    save_path = r'D:\tmp\SAC_ac_model.ckpt'
    # 回合停止控制
    max_episode_rewards = 204800
    max_episode_steps = 260


    def __init__(self, env):
        self.state_dim = env.observation_space.shape[0]
        try:
            self.action_dim = env.action_space.n
            self.SAC_kwargs['target_entropy'] = -env.action_space.shape[0]
        except Exception as e:
            self.action_dim = env.action_space.shape[0]
            self.SAC_kwargs['target_entropy'] = -env.action_space.shape[0]
        print(f'device={self.device} | env={str(env)}')


def train_agent(env, cfg):
    ac_agent = SAC(
        state_dim=cfg.state_dim,
        hidden_layers_dim=cfg.hidden_layers_dim,
        action_dim=cfg.action_dim,
        actor_lr=cfg.actor_lr,
        critic_lr=cfg.critic_lr,
        alpha_lr=cfg.alpha_lr,
        gamma=cfg.gamma,
        SAC_kwargs=cfg.SAC_kwargs,
        device=cfg.device
    )
    tq_bar = tqdm(range(cfg.num_episode))
    rewards_list = []
    now_reward = 0
    bf_reward = -np.inf
    buffer_ = replayBuffer(cfg.buffer_size)
    for i in tq_bar:
        tq_bar.set_description(f'Episode [ {i+1} / {cfg.num_episode} ]')
        s, _ = env.reset()
        done = False
        episode_rewards = 0
        steps = 0
        while not done:
            a = ac_agent.policy(s)
            n_s, r, done, _, _ = env.step(a)
            buffer_.add(s, a, r, n_s, done)
            s = n_s
            episode_rewards += r
            steps += 1
            # buffer update
            if len(buffer_) > cfg.minimal_size:
                samples = buffer_.sample(cfg.batch_size)
                ac_agent.update(samples)
            if (episode_rewards >= cfg.max_episode_rewards) or (steps >= cfg.max_episode_steps):
                break


        rewards_list.append(episode_rewards)
        now_reward = np.mean(rewards_list[-10:])
        if (bf_reward < now_reward) and (i >= 10):
            torch.save(ac_agent.actor.state_dict(), cfg.save_path)
            bf_reward = now_reward
        
        tq_bar.set_postfix({'lastMeanRewards': f'{now_reward:.2f}', 'BEST': f'{bf_reward:.2f}'})
    env.close()
    return ac_agent



if __name__ == '__main__':
    print('=='*35)
    print('Training Pendulum-v1')
    env = gym.make('Pendulum-v1')
    cfg = Config(env)
    ac_agent = train_agent(env, cfg)

```

### 13.3.3 训练出的智能体观测

最后将训练的最好的网络拿出来进行观察

```python
ac_agent.actor.load_state_dict(torch.load(cfg.save_path))
play(gym.make('Pendulum-v1', render_mode="human"), ac_agent, cfg)
```

![在这里插入图片描述](../pic/sac_perf_new.gif)
