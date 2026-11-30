"""Walker2d matched-compute paid contraction after identical same-seed growth."""
from collections import Counter
import os, time
from budget import D, CAP, RUNGS, cost, choose_repeats
import argparse
import hashlib
import json
import math
from pathlib import Path
import numpy as np
import torch
from torch import nn
import gymnasium as gym
from tianshou.algorithm.algorithm_base import policy_within_training_step
from tianshou.data import Collector, VectorReplayBuffer
from tianshou.env import DummyVectorEnv
from native_ppo_fixture import make_agent
from branches import add_block, digest
from reward_components import episode
from normalization import Moments, TrainingNorm, norm_obs

class Ledger:
    def __init__(self, learner):
        self.count=Counter()
        self.phase='offline'
        for module in learner.modules():
            if isinstance(module,nn.Linear):
                module.register_forward_hook(self.count_linear)
    def count_linear(self,m,args,out):
        examples=args[0].numel()//m.in_features
        f=2*examples*m.in_features*m.out_features
        self.count[(self.phase,'forward')]+=f
        if out.requires_grad:
            phase=self.phase
            work=f*(int(m.weight.requires_grad)+int(args[0].requires_grad))
            def back(g): self.count[(phase,'backward')]+=work
            out.register_hook(back)
    def vals(self,phase):
        return {k:self.count[(phase,k)] for k in ('forward','backward')}

def main(args):
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    root=Path(args.out)
    root.mkdir(exist_ok=False)
    ev=gym.make(args.task)
    obs_stats=Moments(ev.observation_space.shape)
    ret_stats=Moments(())
    env=DummyVectorEnv([lambda:TrainingNorm(gym.make(args.task),obs_stats,ret_stats) for _ in range(8)])
    try:
        agent,actor,_=make_agent(ev)
        ledger=Ledger(agent)
        role=args.role
        cap=CAP[args.smoke] if args.cap is None else args.cap
        schedule=({1:1,2:1} if args.smoke else {32:1,96:1}) if args.arm=='staggered' else {0:D[args.arm]}
        pilot_spec=RUNGS[args.smoke][args.arm]
        boundaries={r:(i,q,f) for i,(r,q,f) in enumerate(pilot_spec,1)}
        assert (args.cap is not None)==(role=='replay')
        adam_steps=0
        carry_charges=0
        promoted=0
        pid=os.getpid()
        edits=[]
        pending=[]
        # Underlying distribution is a Normal over the real line, as is the model mean.
        # Metadata warning is keyed to max_action==1 regardless of unbounded=True.
        a=np.broadcast_to(np.array([[-1.25],[0.0],[1.25]],np.float32),(3,ev.action_space.shape[0]))
        clipped=np.clip(a,-1,1)
        np.testing.assert_array_equal(agent.policy.map_action(a),
            ev.action_space.low+(ev.action_space.high-ev.action_space.low)*(clipped+1)/2)
        data=VectorReplayBuffer(2048,8)
        c=Collector(agent,env,data)
        env.seed(args.seed)
        c.reset()
        eval_seeds=[args.seed*100+100000+i for i in range(10)]
        panels=[[args.seed*100+200000+10*j+i for i in range(10)] for j in range(2)]
        assert len(set(eval_seeds+panels[0]+panels[1]))==30
        manifest=dict(task=args.task,role=role,arm=args.arm,schedule=schedule,seed=args.seed,eval_seeds=eval_seeds,
                      learner_strategy_cap=cap,development_panels=panels,smoke=args.smoke,pilot_spec=pilot_spec,
                      pid=pid, batch_size=256,envs=8,horizon=ev.spec.max_episode_steps,
                      normalization="shared training-only observation and discounted return",
                      source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
        (root/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
        assert ev.spec.max_episode_steps==1000 and not agent.recompute_adv
        def write(row):
            with (root/'metrics.jsonl').open('a') as f:
                f.write(json.dumps(row,allow_nan=False)+'\n')
        def write_atomic(name,obj):
            p=root/(name+'.tmp')
            p.write_text(json.dumps(obj,allow_nan=False)+'\n')
            p.replace(root/name)
        def assess(r,seeds,stream):
            pre=obs_stats.snapshot(),ret_stats.snapshot(),digest([torch.get_rng_state()])
            agent.eval()
            ledger.phase='evaluation'
            outcomes=[]
            before=ledger.vals('evaluation')['forward']
            with torch.no_grad():
                def eval_action(obs):
                    (mean,_),_=actor(norm_obs(obs,obs_stats)[None])
                    return agent.policy.map_action(mean.numpy())[0]
                for seed in seeds:
                    outcomes.append(episode(ev,seed,eval_action))
            returns=[x["return"] for x in outcomes]; lengths=[x["steps"] for x in outcomes]
            assert pre==(obs_stats.snapshot(),ret_stats.snapshot(),digest([torch.get_rng_state()]))
            cost=ledger.vals('evaluation')['forward']-before
            assert cost%sum(lengths)==0
            row=dict(stream=stream,actor_flops_per_action=cost//sum(lengths),actions=sum(lengths),actor_forward_flops=cost,
                round=r,transitions=r*2048,returns=returns,lengths=lengths,episodes=outcomes,mean_return=float(np.mean(returns)),
                learner_flops=ledger.vals('learner'))
            write(row)
            return row
        def snapshot():
            opt=agent.optim._optim
            ps=tuple(agent.parameters())
            states=tuple(t for p in ps for t in opt.state.get(p,{}).values() if torch.is_tensor(t))
            env_states=[]
            for w in env.workers:
                e=w.env
                env_states.append(dict(qpos=e.unwrapped.data.qpos.tolist(),qvel=e.unwrapped.data.qvel.tolist(),
                                       time=e.unwrapped.data.time, elapsed_steps=e.env._elapsed_steps,
                                       discounted=e.discounted, reset_rng=e.unwrapped.np_random.bit_generator.state))
            def ndarray_sha(x):return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()
            obj=dict(model_adam_sha256=digest(ps+states),torch_rng=digest([torch.get_rng_state()]),
                numpy_rng=hashlib.sha256(repr(np.random.get_state()).encode()).hexdigest(),
                collector_obs=ndarray_sha(c._pre_collect_obs_RO),env_state=env_states,
                observation_moments=obs_stats.snapshot(),return_moments=ret_stats.snapshot(), adam_steps=adam_steps,
                n_collected=int(c.collect_step))
            return hashlib.sha256(json.dumps(obj,sort_keys=True).encode()).hexdigest()
        def birth(r,probe):
            for _ in range(schedule.get(r,0)):
                ledger.phase='edit'
                idx=len(edits)
                block,h=add_block(agent,actor,probe,ledger,args.seed+301000+idx,idx,'relu')
                pending.append(block); edits.append(h)
                write(dict(stream='edit',round=r,transitions=r*2048,branch_sha256=h,shapes=[list(p.shape) for p in block.parameters()],
                    edit_flops=ledger.vals('edit')))
        write(dict(stream='initial',round=0,unmodified_snapshot_sha256=snapshot()))
        birth(0,np.zeros((16,*ev.observation_space.shape),dtype=np.float32))
        r=0
        charged=0
        while (n:=choose_repeats(len(edits),cap-charged-carry_charges))>0:
            r+=1
            if r in boundaries:
                _,q,_=boundaries[r]
                assert n>=q
                n=q
            agent.train()
            with policy_within_training_step(agent.policy):
                ledger.phase='rollout'
                s=c.collect(n_step=2048)
                assert s.n_collected_steps==2048 and len(data)==2048
                batch=data.sample(0)[0]
                h=hashlib.sha256()
                for attr in ('obs','obs_next','act','rew','terminated','truncated'):
                    values=np.ascontiguousarray(getattr(batch,attr))
                    assert values.dtype!=object
                    h.update(str((values.shape,str(values.dtype))).encode())
                    h.update(values.tobytes())
                ledger.phase='learner'
                stats=agent.update(data,batch_size=256,repeat=n)
                assert stats.gradient_steps==8*n
                adam_steps+=8*n
                charged+=cost(len(edits),n)
                assert charged==sum(ledger.vals('learner').values())
                for b in pending:
                    assert torch.count_nonzero(b.up.weight)>0
                pending.clear()
                normal_probe=batch.obs[:16].copy() if r in schedule else None
                data.reset(keep_statistics=True)
            write(dict(stream='online',round=r,training_rows_sha256=h.hexdigest(),transitions=r*2048,
                repeats=n,adam_steps=adam_steps,normalized_returns=[float(x) for x in s.returns],lengths=[int(x) for x in s.lens],
                rollout_flops=ledger.vals('rollout'),learner_flops=ledger.vals('learner')))
            if r in schedule:birth(r,normal_probe)
            if r in boundaries:
                rung,_,f=boundaries[r]
                assert charged==f
                h0=snapshot()
                write(dict(stream='pilot_boundary',rung=rung,round=r,snapshot=h0,adam_steps=adam_steps,learner_flops=charged))
                if role=='pilot':
                    a=assess(r,panels[rung-1],f'selection_{rung}')
                    assert snapshot()==h0
                    write_atomic(f'pilot_{rung}.json',dict(rung=rung,pid=pid,boundary=h0,learner_flops=charged,selection=a,arm=args.arm,
                                    rounds=r,adam_steps=adam_steps))
                    # Intentionally retain collector, env vector, Torch and NumPy RNG, live Adam and agent:
                    # no object construction, buffer reset, optimizer or checkpoint reload during wait.
                    command=root/f'decision_{rung}.json'
                    while not command.is_file():time.sleep(.15)
                    d=json.loads(command.read_text())
                    assert os.getpid()==pid and snapshot()==h0 and d['pilot_snapshot']==h0
                    assert d['rung']==rung and type(d['continue'])==bool
                    if not d['continue']:
                        write_atomic('discarded.json',dict(rung=rung,pid=pid,snapshot=h0,learner_flops=charged))
                        return
                    assert d['charged_elsewhere']>=carry_charges
                    carry_charges=d['charged_elsewhere']
                    assert carry_charges>=a['actor_forward_flops']
                    assert charged+carry_charges<=cap
                    assert choose_repeats(len(edits),cap-charged-carry_charges)>0
                    promoted=rung
                    write(dict(stream='continued',rung=rung,round=r,pid=pid,snapshot=snapshot(),charged_elsewhere=carry_charges))
        assert r>0 and not pending and not choose_repeats(len(edits),cap-charged-carry_charges)
        assert role!='pilot' or promoted==2
        final_snapshot=snapshot()
        assess(r,eval_seeds,'heldout')
        assert snapshot()==final_snapshot
        tmp=root/'_final.tmp'
        torch.save(agent.state_dict(),tmp)
        saved,_a,_c=make_agent(ev)
        saved_ledger=Ledger(saved)
        for idx in range(len(edits)):
            add_block(saved,_a,np.zeros((16,*ev.observation_space.shape),dtype=np.float32),saved_ledger,args.seed+301000+idx,idx,'relu')
        saved.load_state_dict(torch.load(tmp,map_location='cpu',weights_only=True))
        assert all(torch.equal(p,q) for p,q in zip(agent.parameters(),saved.parameters(),strict=True))
        (root/'normalization.json').write_text(json.dumps(dict(observation=obs_stats.snapshot(),discounted_return=ret_stats.snapshot()),allow_nan=False)+'\n')
        tmp.rename(root/'checkpoint.pt')
        write_atomic('completed.json',dict(pid=pid,rounds=r,transitions=r*2048,learner_flops=charged,adam_steps=adam_steps,
            strategy_flops=charged+carry_charges,charged_elsewhere=carry_charges,under_cap=cap-charged-carry_charges,
            next_min_cost=cost(len(edits),1),final_snapshot=final_snapshot))
    finally:
        env.close();ev.close()

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--task',choices=['Walker2d-v5'],required=True)
    p.add_argument('--arm',choices=list(D),required=True)
    p.add_argument('--role',choices=['pilot','replay'],required=True)
    p.add_argument('--cap',type=int)
    p.add_argument('--seed',type=int,default=47005)
    p.add_argument('--smoke',action='store_true')
    p.add_argument('--out',required=True)
    main(p.parse_args())
