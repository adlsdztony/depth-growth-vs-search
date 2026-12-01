"""Bounded CPU validation of native Tianshou PPO on two MuJoCo environments."""
import hashlib
import json
import gymnasium as gym
import numpy as np
import torch
from torch import nn
from torch.distributions import Independent, Normal
from tianshou.algorithm.algorithm_base import policy_within_training_step
from tianshou.algorithm.modelfree.ppo import PPO
from tianshou.algorithm.modelfree.reinforce import ProbabilisticActorPolicy
from tianshou.algorithm.optim import AdamOptimizerFactory
from tianshou.data import Collector, ReplayBuffer
from tianshou.utils.net.common import Net
from tianshou.utils.net.continuous import ContinuousActorProbabilistic, ContinuousCritic


class AuditEnv(gym.Wrapper):
    def __init__(self,env):
        super().__init__(env)
        self.step_outputs=[]
        self.reset_outputs=[]
    def reset(self,**kw):
        obs,info=self.env.reset(**kw)
        self.reset_outputs.append(obs.copy())
        return obs,info
    def step(self,action):
        obs,r,te,tr,i=self.env.step(action)
        self.step_outputs.append((obs.copy(),float(r),bool(te),bool(tr)))
        return obs,r,te,tr,i


def make_agent(env):
    d,a=env.observation_space.shape,env.action_space.shape
    net=lambda:Net(state_shape=d,hidden_sizes=(256,256),activation=nn.Tanh)
    actor=ContinuousActorProbabilistic(preprocess_net=net(),action_shape=a,unbounded=True)
    critic=ContinuousCritic(preprocess_net=net())
    policy=ProbabilisticActorPolicy(actor=actor,dist_fn=lambda v:Independent(Normal(*v),1),
          action_space=env.action_space,observation_space=env.observation_space,deterministic_eval=True)
    learner=PPO(policy=policy,critic=critic,optim=AdamOptimizerFactory(lr=.0003,eps=1e-5),
          advantage_normalization=True,ent_coef=0.,max_grad_norm=.5)
    return learner,actor,critic


def fixture(task,seed=47001):
    torch.manual_seed(seed)
    np.random.seed(seed)
    env=AuditEnv(gym.make(task,max_episode_steps=17))
    evaluator=gym.make(task,max_episode_steps=50)
    learner,actor,critic=make_agent(env)
    buffer=ReplayBuffer(256)
    collector=Collector(learner,env,buffer)
    before=[p.detach().clone() for p in learner.parameters()]
    try:
        collector.reset(gym_reset_kwargs={'seed':seed})
        with policy_within_training_step(learner.policy):
            info=collector.collect(n_step=256)
            batch,indices=buffer.sample(0)
            observed=np.stack([s[0] for s in env.step_outputs])
            np.testing.assert_array_equal(batch.obs_next, observed)
            rew=np.array([s[1] for s in env.step_outputs])
            te=np.array([s[2] for s in env.step_outputs])
            tr=np.array([s[3] for s in env.step_outputs])
            np.testing.assert_array_equal(batch.rew,rew)
            np.testing.assert_array_equal(batch.terminated,te)
            np.testing.assert_array_equal(batch.truncated,tr)
            assert np.sum(tr & ~te)>0
            with torch.no_grad():
                v=critic(batch.obs).squeeze(-1).numpy().astype(float)
                nv=critic(batch.obs_next).squeeze(-1).numpy().astype(float)
            _,native=learner.compute_episodic_return(batch,buffer,indices,nv,v)
            calc=np.zeros_like(v)
            future=0.
            for i in range(len(v)-1,-1,-1):
                td=rew[i]+.99*(0 if te[i] else nv[i])-v[i]
                future=td+(0 if te[i] or tr[i] else .99*.95*future)
                calc[i]=future
            np.testing.assert_allclose(native,calc,rtol=1e-8,atol=1e-8)
            learner.update(buffer=buffer,batch_size=64,repeat=2)
        delta=sum(float((x.detach()-y).abs().sum()) for x,y in zip(learner.parameters(),before,strict=True))
        assert delta>0 and np.isfinite(delta)
        learner.eval()
        def eval_once():
            obs,_=evaluator.reset(seed=seed+100_000)
            total=0.
            with torch.no_grad():
                for k in range(50):
                    ((mean,_),_)=actor(obs[None])
                    act=learner.policy.map_action(mean.numpy())[0]
                    obs,r,te,tr,_=evaluator.step(act)
                    total+=r
                    if te or tr: break
            return total,k+1
        score=eval_once()
        assert score==eval_once() and np.isfinite(score[0])
        return dict(task=task,steps=info.n_collected_steps,terminated=int(np.sum(te)),timeouts=int(np.sum(tr)),
             terminal_observation_parity=True,gae_max_error=float(np.max(np.abs(calc-native))),
             parameter_l1_delta=delta,eval_return=score[0],eval_steps=score[1],
             rollout_sha256=hashlib.sha256(observed.tobytes()).hexdigest())
    finally:
        env.close()
        evaluator.close()


if __name__=='__main__':
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    print(json.dumps({'scope':'CPU integration only, no baseline learning result',
        'rows':[fixture(task) for task in ('Walker2d-v5','Humanoid-v5')]},indent=2))
