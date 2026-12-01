"""Online actor-depth decisions; no held-out goals used for decisions."""
import os,json
from collections import defaultdict
import numpy as np
import torch
from growth import append_layer

class Controller:
    def __init__(self, mode, total_seed, learner):
        assert mode in ('metric', 'kpg')
        self.mode, self.seed, self.learner = mode, total_seed, learner
        self.variant = os.environ.get('GKP_VARIANT', mode)
        self.series = []
        self.last_lag = set()
        self.task_ref = None
        if self.variant=='tasklag':
            with open(os.environ['WTG_TASK_REFERENCE']) as f:
                self.task_ref = json.load(f)
        self.episodes = defaultdict(list)
        self.obs = []
        self.cool_until = 0
        self.low_kl = 0
        self.grown = self.pruned = 0

    def record(self, batch):
        self.episodes[str(batch.info[-1]['task_name'])].append(int(np.max(batch.info['win'])))
        if len(self.obs) < 256:
            self.obs.append(np.asarray(batch.obs)[::31][:16].copy())

    @torch.no_grad()
    def ablation(self, state_array, expected_tasks):
        actor = self.learner.policy.actor
        tail = list(actor.actor_body.named_children())[-1]
        name, block = tail
        if not name.startswith('growth_'):
            return None, None
        weight = block[0].weight
        x = torch.as_tensor(state_array, device=weight.device, dtype=weight.dtype)
        m, s = actor(x)[0]
        actor.actor_body._modules[name] = torch.nn.Identity()
        try:
            n,t = actor(x)[0]
        finally:
            actor.actor_body._modules[name] = block
        v = torch.log(t/s)+ (s.square()+(m-n).square()) /(2*t.square()) -.5
        kl = v.sum(dim=-1).clamp_min(0)
        # Quantile alone could conceal failures concentrated in a hard task.
        task = x[..., -expected_tasks:].argmax(-1)
        by_task = [float(kl[task==j].quantile(.95)) for j in range(expected_tasks) if (task==j).any()]
        if len(by_task) != expected_tasks or not torch.isfinite(kl).all():
            return None,None
        return name, max(by_task)

    def prune(self, name):
        algo = self.learner
        actor = algo.policy.actor
        block = getattr(actor.actor_body,name)
        ids = {id(p) for p in block.parameters()}
        opt = algo._get_raw_optimizer()
        owners = [i for i,g in enumerate(opt.param_groups) if any(id(p) in ids for p in g['params'])]
        assert len(owners)==1 and {id(p) for p in opt.param_groups[owners[0]]['params']}==ids
        for p in block.parameters():
            opt.state.pop(p,None)
        del opt.param_groups[owners[0]]
        delattr(actor.actor_body,name)
        assert {id(p) for p in algo.parameters()} == {id(p) for g in opt.param_groups for p in g['params']}

    def decide(self, round_, depth, tasks):
        scores = {k: float(np.mean(v)) for k,v in self.episodes.items()}
        usable = len(scores)==tasks and all(len(v)>=5 for v in self.episodes.values())
        self.episodes.clear()
        obs,self.obs = self.obs,[]
        success = float(np.mean(list(scores.values()))) if usable else None
        self.series.append(success)
        delta = None
        if len(self.series)>=6 and all(s is not None for s in self.series[-6:]):
            delta = float(np.mean(self.series[-3:])-np.mean(self.series[-6:-3]))
        event = dict(action='keep', online_success=success, online_success_change=delta, task_success=scores,
                     tail_kl_p95_max=None, reason='warmup_or_no_trigger')
        if round_<8 or round_ < self.cool_until or not usable or not obs:
            return event
        window = np.concatenate(obs)
        if self.task_ref is not None:
            ref = self.task_ref.get(str(round_))
            if ref is None or ref.keys()!=scores.keys():
                self.last_lag.clear()
                return dict(event,reason='reference_unavailable')
            lag = {k for k,v in ref.items() if v>=.35 and v-scores[k]>=.25-1e-9}
            persistent = lag & self.last_lag
            self.last_lag = lag
            event.update(lagging_tasks=sorted(lag), persistent_lagging_tasks=sorted(persistent))
            if self.grown==0 and depth==2 and round_>=10 and len(persistent)>=3:
                change = append_layer(self.learner,'identity',self.seed+300_000+round_,window[:120])
                self.grown += 1
                return dict(event,**change) | dict(action='grow',reason='persistent_taskwise_depth_gap')
            return dict(event,reason='growth_complete' if self.grown else 'insufficient_persistent_task_gap')
        # Prune only a behaviorally redundant tail and only after early learning.
        if self.mode=='kpg' and depth>=3 and self.pruned==0 and round_%2==0:
            name, kl = self.ablation(window,tasks)
            event['tail_kl_p95_max'] = kl
            self.low_kl = self.low_kl+1 if kl is not None and kl<(0.0015 if self.variant=='kpg_conservative' else 0.005) and success>=.55 else 0
            if self.low_kl>=2:
                self.prune(name)
                self.pruned+=1
                self.cool_until=round_+5
                return dict(event,action='prune',reason='two_low_KL_probes',hidden_depth=depth-1)
        # Keep improving incumbents; add capacity only after the trailing task-average curve stalls.
        if self.grown==0 and round_>=10 and delta is not None and (-.015 if self.variant=='metric_strict' else -.04)<=delta<=(.012 if self.variant=='metric_strict' else .025) and .15<=success<.94:
            change = append_layer(self.learner, 'identity', self.seed+300_000+round_, window[:120])
            self.grown+=1
            self.cool_until=round_+5
            return dict(event,**change) | dict(action='grow',reason='online_success_plateau')
        return event
