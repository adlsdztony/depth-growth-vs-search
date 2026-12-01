"""Shared training-only observation and discounted-return moments."""
import gymnasium as gym
import numpy as np

class Moments:
    def __init__(self,shape):
        self.n=0
        self.mean=np.zeros(shape,np.float64)
        self.m2=np.zeros(shape,np.float64)
    def add(self,x):
        self.n+=1
        delta=x-self.mean
        self.mean+=delta/self.n
        self.m2+=delta*(x-self.mean)
    def var(self):
        if self.n<2:
            return np.ones_like(self.mean)
        return self.m2/self.n
    def snapshot(self):
        return dict(n=self.n,mean=self.mean.tolist(),m2=self.m2.tolist())

def norm_obs(obs,stats):
    return np.clip((obs-stats.mean)/np.sqrt(stats.var()+1e-8),-10.,10.).astype(np.float32)

class TrainingNorm(gym.Wrapper):
    def __init__(self,env,obs,ret):
        super().__init__(env)
        self.obs_stats,self.ret_stats=obs,ret
        self.discounted=0.
    def ob(self,x):
        self.obs_stats.add(x)
        return norm_obs(x,self.obs_stats)
    def reset(self,**kwargs):
        self.discounted=0.
        ob,info=self.env.reset(**kwargs)
        return self.ob(ob),info
    def step(self,act):
        ob,raw,term,trunc,info=self.env.step(act)
        self.discounted=.99*self.discounted+float(raw)
        self.ret_stats.add(self.discounted)
        reward=float(np.clip(raw/np.sqrt(self.ret_stats.var()+1e-8),-10.,10.))
        info={**info,'wtg_raw_reward':float(raw)}
        return self.ob(ob),reward,term,trunc,info

if __name__=='__main__':
    data=np.array([[1.,-5.],[-2.,1.],[4.,3.]])
    s=Moments((2,))
    for x in data:s.add(x)
    np.testing.assert_allclose(s.mean,data.mean(0));np.testing.assert_allclose(s.var(),data.var(0))
    before=s.snapshot();norm_obs(data[0],s);assert s.snapshot()==before
    print('PASS: pooled sample moments and read-only evaluation transform')
