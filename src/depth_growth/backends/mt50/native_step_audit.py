"""Observe one actual PPO step without changing the optimizer or its inputs."""
from contextlib import contextmanager
from functools import wraps
import torch
from growth import tensor_digest, optimizer_digest

def _l2(tensors):
    return float(sum(float(t.detach().float().square().sum()) for t in tensors) ** .5)

@contextmanager
def native_first_step(algorithm, incumbent_names, emit):
    actor = dict(algorithm.policy.actor.named_parameters())
    critic = dict(algorithm.critic.named_parameters())
    groups = dict(incumbent={k:v for k,v in actor.items() if k in incumbent_names},
                  newborn={k:v for k,v in actor.items() if k not in incumbent_names}, critic=critic)
    optim = algorithm._get_raw_optimizer()
    row = dict()
    orig_clip = torch.nn.utils.clip_grad_norm_
    orig_step = optim.step
    orig_batches = algorithm._iter_minibatches
    fields = ('obs', 'act', 'adv', 'returns', 'logp_old')
    def batches(*args, **kwargs):
        for batch in orig_batches(*args, **kwargs):
            if 'minibatch_sha256' not in row:
                values = {k:torch.as_tensor(batch[k]) for k in fields}
                row['minibatch_sha256'] = tensor_digest(values)
                row['batch_examples'] = len(batch)
            yield batch
    def clip(params, max_norm, *args, **kwargs):
        params = list(params)
        if 'clip_total_pre' in row:
            return orig_clip(params, max_norm, *args, **kwargs)
        assert {id(p) for p in params} == {id(p) for g in groups.values() for p in g.values()}
        row['grad_norm_pre'] = {k:_l2(p.grad for p in g.values() if p.grad is not None) for k,g in groups.items()}
        total = orig_clip(params, max_norm, *args, **kwargs)
        row.update(clip_total_pre=float(total), clip_max=float(max_norm),
                   clip_factor=min(1., float(max_norm)/(float(total)+1e-6)))
        row['grad_norm_post'] = {k:_l2(p.grad for p in g.values() if p.grad is not None) for k,g in groups.items()}
        return total
    @wraps(orig_step)
    def step(*args, **kwargs):
        if 'parameter_delta' in row:
            return orig_step(*args, **kwargs)
        assert 'minibatch_sha256' in row and 'clip_total_pre' in row
        row['before_step_params_sha256'] = {k:tensor_digest(g) for k,g in groups.items()}
        row['before_step_adam_sha256'] = {k:optimizer_digest(optim,list(g.values())) for k,g in groups.items()}
        earlier = {k:[p.detach().clone() for p in g.values()] for k,g in groups.items()}
        result = orig_step(*args, **kwargs)
        row['parameter_delta'] = {k:_l2(p.detach() - p0 for p,p0 in zip(g.values(),earlier[k])) for k,g in groups.items()}
        emit(row)
        return result
    algorithm._iter_minibatches = batches
    torch.nn.utils.clip_grad_norm_ = clip
    optim.step = step
    try:
        yield
        assert 'parameter_delta' in row
    finally:
        algorithm.__dict__.pop('_iter_minibatches')
        torch.nn.utils.clip_grad_norm_ = orig_clip
        optim.__dict__.pop('step')
