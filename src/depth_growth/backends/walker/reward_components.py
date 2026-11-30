"""Native signed reward check for a direct, unwrapped-output evaluation loop."""
import hashlib
import json
import math
import numpy as np

COMMON=('reward_forward','reward_survive','reward_ctrl')

def episode(env, seed, action_for_obs):
    obs,_=env.reset(seed=seed)
    reset_obs_sha256=hashlib.sha256(np.ascontiguousarray(obs).tobytes()).hexdigest()
    keys=COMMON+('reward_contact',) if env.spec.id=='Humanoid-v5' else COMMON
    total=0.
    components={k:0. for k in keys}
    for i in range(env.spec.max_episode_steps):
        obs,reward,terminated,truncated,info=env.step(action_for_obs(obs))
        parts={k:float(info[k]) for k in keys}
        assert math.isclose(float(reward),sum(parts.values()),rel_tol=1e-10,abs_tol=1e-10)
        for k,v in parts.items():
            components[k]+=v
        total+=float(reward)
        if terminated or truncated:break
    assert terminated or truncated
    assert math.isclose(total,sum(components.values()),rel_tol=1e-10,abs_tol=1e-8)
    return {'seed':seed,'reset_obs_sha256':reset_obs_sha256,'return':total,'steps':i+1,
            'terminated':bool(terminated),'truncated':bool(truncated),'reward_terms':components}

if __name__=='__main__':
    import gymnasium as gym
    rows=[]
    for task in ('Walker2d-v5','Humanoid-v5'):
        for short in (False,True):
            env=gym.make(task,**({'max_episode_steps':2} if short else {}))
            try:
                action=lambda obs:np.zeros(env.action_space.shape,dtype=env.action_space.dtype)
                a=episode(env,47002,action)
                assert a==episode(env,47002,action)
                rows.append({'task':task,'forced_short_horizon':short,**a})
            finally:env.close()
    assert any(r['terminated'] for r in rows)
    assert all(r['truncated'] for r in rows if r['forced_short_horizon'])
    print(json.dumps({'scope':'CPU native reward-term contract only','rows':rows},indent=2))
