import gymnasium as gym
import torch 
import copy 
import random 
import numpy as np 
from torch import nn 
from torch.nn import functional as F
from torch.distributions import Categorical, kl
from collections import deque
from tqdm.auto import tqdm
from argparse import Namespace


class PolicyNet(nn.Module):
    ''' 简单的离散动作策略网络
    '''
    def __init__(self, state_dim, hidden_dim, action_dim):
        super(PolicyNet, self).__init__()
        self.fc1 = torch.nn.Linear(state_dim, hidden_dim)
        self.fc2 = torch.nn.Linear(hidden_dim, action_dim)

    def forward(self, state, detach_flag=False):
        logits = self.fc2(F.relu(self.fc1(state)))
        # 截断极端值，数值稳，梯度安
        logits = torch.clamp(logits, min=-20, max=20) 
        return Categorical(logits=logits.detach() if detach_flag else logits)


class ValueNet(torch.nn.Module):
    def __init__(self, state_dim, hidden_dim):
        super(ValueNet, self).__init__()
        self.fc1 = torch.nn.Linear(state_dim, hidden_dim)
        self.fc2 = torch.nn.Linear(hidden_dim, 1)

    def forward(self, x):
        x = F.relu(self.fc1(x))
        return self.fc2(x)



class TRPO:
    """ TRPO算法 """
    def __init__(self, cfg, state_space, action_space):
        state_dim = state_space.shape[0]
        action_dim = action_space.n
        # 策略网络参数不需要优化器更新
        self.actor = PolicyNet(state_dim, cfg.hidden_dim, action_dim).to(cfg.device)
        self.critic = ValueNet(state_dim, cfg.hidden_dim).to(cfg.device)
        self.critic_optimizer = torch.optim.Adam(self.critic.parameters(), lr=cfg.critic_lr)

        self.gamma = cfg.gamma
        self.kl_constraint = cfg.kl_constraint  # KL距离最大限制
        self.alpha = cfg.alpha  # 线性搜索参数
        self.device = cfg.device

    @torch.no_grad()
    def policy(self, state):
        r"""
        \pi(a|s)
        """
        state = torch.as_tensor(
            np.asarray(state), dtype=torch.float32, device=self.device
        ).unsqueeze(0)
        action_dist = self.actor(state)
        action = action_dist.sample()
        return action.item()
    
    def compute_approx_L(self, states, actions, advantage, old_log_probs, actor):
        """ 
        计算近似目标函数
        L(\theta | \theta_{\text{old}})
        """
        dist = actor(states)
        log_probs = torch.log(dist.probs.gather(1, actions.long()))
        ratio = torch.exp(log_probs - old_log_probs) # \pi / \pi_{old}
        return torch.mean(ratio * advantage)
    
    def update(self, samples: deque):
        # sample -> tensor
        states, actions, rewards, next_states, done = zip(*samples)
        states = torch.FloatTensor(np.array(states)).to(self.device)
        actions = torch.Tensor(np.array(actions)).view(-1, 1).to(self.device)
        rewards = torch.Tensor(np.array(rewards)).view(-1, 1).to(self.device)
        next_states = torch.FloatTensor(np.array(next_states)).to(self.device)
        dones = torch.Tensor(np.array(done)).view(-1, 1).to(self.device)

        td_target = rewards + self.gamma * self.critic(next_states) * (1 - dones)
        # A = r + \gamma V_t+1 - V_t
        advantage = td_target - self.critic(states)

        old_action_dists = self.actor(states, detach_flag=True)
        old_log_probs = torch.log(old_action_dists.probs.gather(1, actions.long())).detach()

        critic_loss = torch.mean(F.mse_loss(self.critic(states), td_target.detach()))
        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        self.critic_optimizer.step()
        
        # 更新策略函数
        self.policy_learn(states, actions, old_action_dists, old_log_probs, advantage.detach())

    def policy_learn(self, states, actions, old_action_dists, old_log_probs, advantage):
        approx_obj = self.compute_approx_L(states, actions, advantage, old_log_probs, self.actor)
        # 1) 梯度g 
        grads = torch.autograd.grad(approx_obj, self.actor.parameters())
        obj_grad = torch.cat([grad.view(-1) for grad in grads]).detach()
        # 2) 用共轭梯度法计算 x = H^(-1)g
        descent_direction = self.conjugate_gradient(obj_grad, states, old_action_dists)
        Hd = self.hessian_matrix_vector_product(states, old_action_dists, descent_direction)

        # 3) 线性搜索
        max_coef = torch.sqrt(2 * self.kl_constraint / (torch.dot(descent_direction, Hd) + 1e-8))
        new_para = self.line_search(states, actions, advantage, old_log_probs,
                                    old_action_dists,
                                    descent_direction * max_coef) 
        # 用线性搜索后的参数更新策略
        torch.nn.utils.convert_parameters.vector_to_parameters(new_para, self.actor.parameters())  

    def hessian_matrix_vector_product(self, states, old_action_dists, vector):
        """
        Matrix-free Hessian-vector product  H · v
        H = ∇² KL(π_old || π_θ) ,  v ∈ ℝ^n
        """
        new_action_dists = self.actor(states) 
        kl_dis = kl.kl_divergence(old_action_dists, new_action_dists).mean()
        kl_grad = torch.autograd.grad(kl_dis, self.actor.parameters(), create_graph=True)
        # KL距离的梯度先和向量进行点积运算
        kl_grad_vector = torch.cat([grad.view(-1) for grad in kl_grad])
        kl_grad_vector_product = torch.dot(kl_grad_vector, vector)

        grad2 = torch.autograd.grad(kl_grad_vector_product, self.actor.parameters())
        grad2_vector = torch.cat([grad.view(-1) for grad in grad2])
        return grad2_vector

    def conjugate_gradient(self, grad, states, old_action_dists): 
        """共轭梯度法求解方程"""
        x = torch.zeros_like(grad)
        r = grad.clone()
        p = grad.clone()
        rdotr = torch.dot(r, r)
        for i in range(10):  # 共轭梯度主循环
            Hp = self.hessian_matrix_vector_product(states, old_action_dists, p)
            alpha = rdotr / torch.dot(p, Hp)
            x += alpha * p
            r -= alpha * Hp
            new_rdotr = torch.dot(r, r)
            if new_rdotr < 1e-10:
                break
            beta = new_rdotr / rdotr
            p = r + beta * p
            rdotr = new_rdotr
        return x

    def line_search(self, states, actions, advantage, old_log_probs, old_action_dists, max_vec):  # 线性搜索
        """
        矩阵-free 线性搜索：寻找满足 KL ≤ ε 的最大步长 α
        返回：α ∈ [0, 1] 及新参数向量
        """
        old_para = torch.nn.utils.parameters_to_vector(self.actor.parameters())
        obj_old = self.compute_approx_L(states, actions, advantage, old_log_probs, self.actor)

        for i in range(15): 
            coef = self.alpha**i
            new_para = old_para + coef * max_vec
            new_actor = copy.deepcopy(self.actor)
            torch.nn.utils.convert_parameters.vector_to_parameters(
                new_para, new_actor.parameters())

            # 4.1 计算新 KL 与近似目标
            new_dists = new_actor(states)

            kl_new = kl.kl_divergence(old_action_dists, new_dists).mean()
            obj_new = self.compute_approx_L(states, actions, advantage, old_log_probs, new_actor)

            # 4.2 接受条件
            if obj_new > obj_old and kl_new < self.kl_constraint:
                return new_para 
        return old_para



class replayBuffer:
    def __init__(self, capacity: int, np_save: bool=False):
        self.buffer = deque(maxlen=capacity)
        self.np_save = np_save
    
    def add(self, state, action, reward, next_state, done):
        if self.np_save:
            self.buffer.append( (np.array(state), np.array(action), np.array(reward), np.array(next_state), np.array(done)) )
        else:
            self.buffer.append( (state, action, reward, next_state, done) )

    def add_more(self, *args):
        self.buffer.append( args )

    def __len__(self):
        return len(self.buffer)
    
    def sample(self, batch_size: int) -> deque:
        samples = random.sample(self.buffer, batch_size)
        return samples



@torch.no_grad()
def play(env_in, env_agent, cfg, episode_count=2, play_without_seed=False, render=True):
    """
    对训练完成的Agent进行游戏
    """
    max_steps = cfg.max_episode_steps
    env = copy.deepcopy(env_in)
    ep_reward_record = []
    for e in range(episode_count):
        final_seed = np.random.randint(0, 999999) if play_without_seed else cfg.seed
        s, _ = env.reset(seed=final_seed)
        done = False
        episode_reward = 0
        episode_cnt = 0
        for i in range(max_steps):
            if render:
                env.render()
            
            a = env_agent.policy(s)
            n_state, reward, terminated, truncated, info = env.step(a)
            done = terminated or truncated 
            episode_reward += reward
            episode_cnt += 1
            s = n_state
            if done:
                break

        ep_reward_record.append(episode_reward)
        add_str = ''
        print(f'[ {add_str}seed={final_seed} ] Get reward {episode_reward:.2f}. Last {episode_cnt} times')
    
    if render:
        env.close()

    print(f'[ {add_str}PLAY ] Get reward {np.mean(ep_reward_record):.2f}.')
    return np.mean(ep_reward_record) # np.percentile(ep_reward_record, 50)


def train_on_policy(
        env, agent, cfg, 
        train_without_seed=False,
        test_episode_count=3
    ):
    tq_bar = tqdm(range(cfg.num_episodes))
    rewards_list = []
    now_reward = 0
    recent_best_reward = -np.inf
    best_ep_reward = -np.inf
    for i in tq_bar:
        buffer_ = replayBuffer(cfg.off_buffer_size)
        tq_bar.set_description(f'Episode [ {i+1} / {cfg.num_episodes} ]')    
        rand_seed = np.random.randint(0, 999999)
        final_seed = rand_seed if train_without_seed else cfg.seed
        s, _ = env.reset(seed=final_seed)
        done = False
        episode_rewards = 0
        steps = 0
        for stp in range(cfg.max_episode_steps):
            a = agent.policy(s)
            n_s, r, terminated, truncated, _ = env.step(a)
            done = terminated or truncated
            steps += 1
            buffer_.add(s, a, r, n_s, done)
            s = n_s
            episode_rewards += r
            if done:
                break
        
        rewards_list.append(episode_rewards)
        now_reward = np.mean(rewards_list[-10:])
        if (now_reward > recent_best_reward) and (i >= 10):
            # best 时也进行测试
            test_ep_reward = play(env, agent, cfg, episode_count=test_episode_count, play_without_seed=train_without_seed, render=False)
            if test_ep_reward > best_ep_reward:
                best_ep_reward = test_ep_reward
                # 模型保存

            recent_best_reward = now_reward

        agent.update(buffer_.buffer)
        tq_bar.set_postfix({
            "steps": steps,
            'lastMeanRewards': f'{now_reward:.2f}', 
            'BEST': f'{recent_best_reward:.2f}',
            "bestTestReward": f'{best_ep_reward:.2f}'
        })
        
    env.close()
    return rewards_list


def plot_result(return_list, n_smooth=10, title=None):
    import matplotlib.pyplot as plt

    plt.style.use('ggplot')
    smooth_avg = np.array([np.mean(return_list[max(0, e-n_smooth):e]) for e in range(1, len(return_list))])
    smooth_std = np.array([np.std(return_list[max(0, e-n_smooth):e]) for e in range(1, len(return_list))])

    plt.plot(smooth_avg)
    plt.fill_between(
        list(range(len(smooth_avg))), 
        y1=smooth_avg - smooth_std*1.2, 
        y2=smooth_avg + smooth_std*1.2,  
        color='green',
        alpha=0.2
    )
    if title is not None:
        plt.title(title)
    plt.show()



if __name__ == '__main__':
    config = Namespace(
        num_episodes = 500
        ,hidden_dim = 128
        ,gamma = 0.98
        ,critic_lr = 4.5e-2
        ,kl_constraint = 0.0005
        ,alpha = 0.5
        ,max_episode_steps=220
        ,off_buffer_size=500
        ,seed=202511
    )

    config.device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    env_name = 'CartPole-v0'
    env = gym.make(env_name)
    agent = TRPO(config, env.observation_space, env.action_space)
    return_list =  train_on_policy(
            env, agent, config, 
            train_without_seed=False,
            test_episode_count=5
    )
    plot_result(return_list, title=f'TRPO on {env_name}\ndemo')