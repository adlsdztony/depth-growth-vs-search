"""H=256, equal-rank function-preserving residual edits for native Tianshou PPO."""
import hashlib
import torch
from torch import nn

class Block(nn.Module):
    def __init__(self, activation):
        super().__init__()
        assert activation in ("linear", "relu")
        self.activation=activation
        self.down=nn.Linear(256,32,bias=False)
        self.up=nn.Linear(32,256,bias=False)
        nn.init.zeros_(self.up.weight)
    def forward(self,x):
        h=self.down(x)
        return x+self.up(h.relu() if self.activation=="relu" else h)

def digest(tensors):
    return hashlib.sha256(b''.join(t.detach().cpu().contiguous().numpy().tobytes() for t in tensors)).hexdigest()

def add_block(agent,actor,probe,ledger,seed,idx,activation):
    trunk=actor.preprocess.model.model
    opt=agent.optim._optim
    keys=tuple(p for pg in opt.param_groups for p in pg['params'])
    before=digest(keys)
    states=lambda:digest(t for p in keys for t in opt.state.get(p,{}).values() if torch.is_tensor(t))
    adam=states()
    rng=torch.get_rng_state().clone()
    with torch.no_grad():
        ((mu,sd),_)=actor(probe)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        b=Block(activation)
    trunk.add_module(f'grow_{idx}',b)
    opt.add_param_group({'params':list(b.parameters())})
    for module in (b.down,b.up):
        module.register_forward_hook(ledger.count_linear)
    assert torch.equal(torch.get_rng_state(),rng)
    assert before==digest(keys) and adam==states()
    assert len(opt.param_groups)==idx+2
    assert {id(p) for g in opt.param_groups for p in g['params']}=={id(p) for p in agent.parameters()}
    with torch.no_grad():
        ((new_mu,new_sd),_)=actor(probe)
    assert torch.equal(mu,new_mu) and torch.equal(sd,new_sd)
    return b,digest(b.parameters())
