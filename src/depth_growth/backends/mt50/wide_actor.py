"""Function-preserving width edit: keep the old second layer and widen it by 198 channels."""
import torch
from torch import nn
from growth import optimizer_digest, tensor_digest

class WideSecondLayer(nn.Module):
    def __init__(self, original, down):
        super().__init__()
        self.original, self.down = original, down

    def forward(self, h):
        return torch.cat((self.original(h), self.down(h).relu()), dim=-1)

class WideMeanHead(nn.Module):
    def __init__(self, original, side, split=400):
        super().__init__()
        self.original, self.side, self.split = original, side, split
    def forward(self, h):
        return self.original(h[..., :self.split]) + self.side(h[..., self.split:])

def widen_second_layer(algorithm, seed, probe):
    actor=algorithm.policy.actor
    assert algorithm._actor_method==algorithm._critic_method=='default'
    assert not actor._conditioned_sigma and not actor._actor_head_hidden_sizes
    assert isinstance(actor.actor_body, nn.Sequential) and isinstance(actor.actor_output,nn.Linear)
    assert actor.actor_output.weight.shape==(4,400)
    name, old = list(actor.actor_body.named_children())[-1]
    assert isinstance(old,nn.Sequential) and len(old)==2 and isinstance(old[1],nn.ReLU)
    assert old[0].weight.shape==(400,400)
    head=actor.actor_output
    opt=algorithm._get_raw_optimizer()
    prior_parameters=list(algorithm.parameters())
    prior_state=optimizer_digest(opt,prior_parameters)
    critic_sha=tensor_digest(algorithm.critic.state_dict())
    device,dtype=head.weight.device,head.weight.dtype
    x=torch.as_tensor(probe,device=device,dtype=dtype)
    with torch.no_grad():
        before=[v.detach().clone() for v in actor(x)[0]]
        old_v=algorithm.critic(x).detach().clone()
    devices=[device.index if device.index is not None else torch.cuda.current_device()] if device.type=='cuda' else []
    rng=torch.get_rng_state().clone()
    cuda_rng=[v.clone() for v in torch.cuda.get_rng_state_all()] if devices else []
    with torch.random.fork_rng(devices=devices):
        torch.manual_seed(seed)
        down=nn.Linear(400,198,bias=False,device=device,dtype=dtype)
        side=nn.Linear(198,4,bias=False,device=device,dtype=dtype)
        with torch.no_grad(): side.weight.zero_()
    actor.actor_body.add_module(name,WideSecondLayer(old,down))
    actor.actor_output=WideMeanHead(head,side)
    extra=[*down.parameters(),*side.parameters()]
    opt.add_param_group(dict(params=extra,lr=opt.param_groups[0]['lr'],growth_index=2))
    ids=[id(p) for g in opt.param_groups for p in g['params']]
    assert len(ids)==len(set(ids)) and set(ids)=={id(p) for p in algorithm.parameters()}
    assert {id(p) for p in extra}<={id(p) for p in algorithm.optim._module.parameters()}
    assert optimizer_digest(opt,prior_parameters)==prior_state
    assert tensor_digest(algorithm.critic.state_dict())==critic_sha
    assert torch.equal(rng,torch.get_rng_state())
    assert all(torch.equal(a,b) for a,b in zip(cuda_rng,torch.cuda.get_rng_state_all() if devices else []))
    with torch.no_grad():
        after=actor(x)[0]
        mean_error=float((after[0]-before[0]).abs().max())
        assert mean_error<=1e-6 and torch.equal(after[1],before[1]) and torch.equal(algorithm.critic(x),old_v)
    added=sum(p.numel() for p in extra)
    assert added==79_992
    return dict(kind='widen198',hidden_depth=2,widened_second_width=598,added_parameters=added,
       actor_parameters=sum(p.numel() for p in actor.parameters()),mean_max_error=mean_error,
       std_max_error=0.,critic_max_error=0.,survivor_adam_preserved=True,
       critic_tensors_preserved=True,global_rng_preserved=True,new_parameters_clipped=True)
