"""Isolated ordered rank-50 append primitive for an MT50 400-wide actor."""
import torch
from torch import nn
from growth import optimizer_digest, tensor_digest
from learner_matmul_budget import (ACTOR_FWD, ACTOR_FWD_BWD, BLOCK_TRANSITIONS,
                                       CRITIC_FWD, CRITIC_FWD_BWD, MINIBATCH,
                                       UPDATES_PER_EPOCH, BlockCost)
from residual_tail import ResidualTail


def block_cost(rank_sum):
    if rank_sum not in (0, 50, 100):
        raise ValueError("the qualified costs apply only to 0, 1, or 2 rank-50 blocks")
    return BlockCost(BLOCK_TRANSITIONS * (ACTOR_FWD[2] + 1600 * rank_sum),
                     MINIBATCH * UPDATES_PER_EPOCH * (ACTOR_FWD_BWD[2] + 4800 * rank_sum
                                                     + CRITIC_FWD_BWD + CRITIC_FWD)
                     + 2 * BLOCK_TRANSITIONS * CRITIC_FWD)


def append_rank50(algorithm, *, index, seed, probe):
    actor = algorithm.policy.actor
    body = actor.actor_body
    assert algorithm._actor_method == algorithm._critic_method == 'default'
    assert isinstance(body, nn.Sequential) and index in (0, 1)
    named = list(body.named_children())
    assert [name for name, _ in named if name.startswith("repeat_growth_")] == [
        f"repeat_growth_{i}" for i in range(index)]
    if index:
        assert all(isinstance(module, ResidualTail) and module.down.out_features == 50
                   for _, module in named[-index:])
    else:
        assert isinstance(named[-1][1], (nn.ReLU, nn.Sequential))
    linears = [module for module in body.modules() if isinstance(module, nn.Linear)]
    assert len(linears) == 2 + 2 * index
    trunk_linear = linears[1]
    assert trunk_linear.out_features == 400
    device, dtype = trunk_linear.weight.device, trunk_linear.weight.dtype
    probe = torch.as_tensor(probe, device=device, dtype=dtype)
    opt = algorithm._get_raw_optimizer()
    survivors = list(algorithm.parameters())
    survivor_weights = tensor_digest({str(i): p for i, p in enumerate(survivors)})
    survivor_adam = optimizer_digest(opt, survivors)
    critic_digest = tensor_digest(algorithm.critic.state_dict())
    with torch.no_grad():
        prior = [t.clone() for t in actor(probe)[0]]
        prior_value = algorithm.critic(probe).clone()
    devices = [device.index] if device.type == "cuda" else []
    cpu_rng = torch.get_rng_state().clone()
    accelerator_rng = [torch.cuda.get_rng_state(i).clone() for i in devices]
    with torch.random.fork_rng(devices=devices):
        torch.random.default_generator.manual_seed(seed)
        for i in devices:
            with torch.cuda.device(i):
                torch.cuda.manual_seed(seed)
        new = ResidualTail(400, 50, device=device, dtype=dtype)
    name = f"repeat_growth_{index}"
    body.add_module(name, new)
    opt.add_param_group({"params": list(new.parameters()), "lr": opt.param_groups[0]["lr"],
                         "repeat_growth_index": index})
    assert all(not opt.state.get(p) for p in new.parameters())
    registered = [id(p) for group in opt.param_groups for p in group["params"]]
    assert len(registered) == len(set(registered))
    assert set(registered) == {id(p) for p in algorithm.parameters()}
    assert {id(p) for p in new.parameters()} <= {id(p) for p in algorithm.optim._module.parameters()}
    assert tensor_digest({str(i): p for i, p in enumerate(survivors)}) == survivor_weights
    assert optimizer_digest(opt, survivors) == survivor_adam
    assert tensor_digest(algorithm.critic.state_dict()) == critic_digest
    assert torch.equal(torch.get_rng_state(), cpu_rng)
    assert all(torch.equal(torch.cuda.get_rng_state(i), state) for i, state in zip(devices, accelerator_rng))
    with torch.no_grad():
        assert all(torch.equal(t, old) for t, old in zip(actor(probe)[0], prior, strict=True))
        assert torch.equal(algorithm.critic(probe), prior_value)
    return {"block": name, "seed": seed, "hidden_depth": 3 + index,
            "added_parameters": sum(p.numel() for p in new.parameters()),
            "actor_parameters": sum(p.numel() for p in actor.parameters()),
            "rank_sum": 50 * (index + 1), "exact_actor_critic_parity": True,
            "incumbent_adam_preserved": True, "rng_preserved": True,
            "birth_sha256": tensor_digest(new.state_dict())}
