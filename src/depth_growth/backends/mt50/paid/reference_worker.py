"""Native PPO under a parent-issued absolute wall-clock allocation.

Whole PPO repeats are admitted by a dense learner matmul FLOP cap. Both
arms use the same native collector/update path and one first-step audit. The parent must
timestamp the allocation before spawning Python and enforce its hard deadline.
"""
import argparse
import dataclasses
import datetime as dt
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import resource
import signal
import subprocess
import sys
import time
import traceback


def utc():
    return dt.datetime.now(dt.timezone.utc).isoformat()


def atomic(path, value):
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--campaign', required=True)
    parser.add_argument('--config', required=True)
    parser.add_argument('--uuid', required=True)
    parser.add_argument('--allocation-start-ns', type=int, required=True)
    parser.add_argument('--deadline-ns', type=int, required=True)
    parser.add_argument('--synthetic-fixture', action='store_true')
    args = parser.parse_args()
    # The clock's origin is supplied by the parent, not established here.
    assert 0 < args.allocation_start_ns < args.deadline_ns
    assert args.allocation_start_ns <= time.monotonic_ns()
    root = Path(args.campaign).resolve()
    config_path = Path(args.config)
    if not config_path.is_absolute():
        config_path = root / config_path
    cfg = json.loads(config_path.read_text())
    run = root / cfg.get('output_relative', 'runs/' + cfg['run_id'])
    run.mkdir(parents=True, exist_ok=True)
    assert not (run / 'state.json').exists(), 'Never silently resume an allocation'
    # Dependency copies live beside a frozen worker. Development fallback is
    # explicit and is recorded; the coordinator freezes all these bytes.
    here = Path(__file__).resolve().parent
    if not (here / 'engine.py').exists():
        sys.path[:0] = [str(here.parent / 'incumbent_adaptive'), str(here.parent / 'growth_ppo')]
    from budget import AllocationClock, BudgetExpired
    clock = AllocationClock(args.allocation_start_ns, args.deadline_ns,
                            cfg['final_assessment_reserve_s'], cfg['cleanup_reserve_s'])
    cpu = args.uuid == 'cpu'
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == ('' if cpu else args.uuid)
    if cpu:
        assert cfg['phase'] == 'validation'
    else:
        status = json.loads((root / 'status.json').read_text())
        assert args.uuid in status['verified_gpu_uuids']
    assert not args.synthetic_fixture or cpu
    assert cfg['method'] in ('fixed', 'scheduled', 'metric', 'kpg'), 'Protected arm requires its own admitted CUDA gate'
    cpu_cores = int(cfg.get('cpu_cores', 12))
    assert cpu_cores in (6, 12)
    affinity = sorted(os.sched_getaffinity(0))
    assert len(affinity) == cpu_cores, f'Expected {cpu_cores} logical CPUs; got {affinity}'
    state = dict(run_id=cfg['run_id'], method=cfg['method'], variant=cfg['variant'],
                 phase=cfg['phase'], seed=cfg['seed'], uuid=args.uuid, status='running',
                 pid=os.getpid(), started_utc=utc(), allocation_start_ns=args.allocation_start_ns,
                 deadline_ns=args.deadline_ns, allocated_s=(args.deadline_ns-args.allocation_start_ns)/1e9,
                 cpu_affinity=affinity, cpu_cores=cpu_cores, cpu_threads=2,
                 training_steps=0, monitor_steps=0, screening_steps=0, confirmation_steps=0,
                 final_assessment_steps=0, total_interactions=0, online_interactions=0,
                 round=0, depth=1, peak_depth=1, trials=0, accepted_grow=0, accepted_prune=0,
                 actor_parameter_transition_exposure=0, actor_plus_critic_parameter_transition_exposure=0,
                 worker_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                 config_sha256=hashlib.sha256(config_path.read_bytes()).hexdigest(),
                 assessment_protocol='seeded_known_MT50_goals_v1',
                 assessment_goals_per_task=cfg['assessment_goals_per_task'],
                 training_budget_basis='dense learner matmul FLOPs; wall time is a separate safety guard',
                 no_learner_step_cap=False, final_endpoint_available=False,
                 reset_protocol='seeded per-environment stream; pre-reset RNG hashes recorded',
                 simulator_resume=False, initial_assessment_performed=False,
                 unreturned_environment_attempts=[], actual_adam_steps=0)
    envs = []
    paths = []
    episodes = []
    algorithm = None
    torch = None
    stop = [False]
    for signum in (signal.SIGTERM, signal.SIGINT):
        signal.signal(signum, lambda a, b: stop.__setitem__(0, True))

    def append(filename, value):
        with (run / filename).open('a') as stream:
            stream.write(json.dumps(value, allow_nan=False) + '\n')

    def persist():
        state['elapsed_s'] = clock.elapsed_s
        state['remaining_s'] = clock.remaining_s
        state['allocation_clock'] = clock.report()
        state['updated_utc'] = utc()
        usage = resource.getrusage(resource.RUSAGE_SELF)
        children = resource.getrusage(resource.RUSAGE_CHILDREN)
        state['cpu_s'] = usage.ru_utime + usage.ru_stime
        state['simulation_cpu_s'] = children.ru_utime + children.ru_stime
        state['total_cpu_s'] = state['cpu_s'] + state['simulation_cpu_s']
        state['cpu_coverage'] = ('self plus reaped simulator children after cleanup' if 'ended_utc' in state
                                else 'self plus reaped simulator children; live-child CPU absent until cleanup')
        state['online_interactions'] = sum(state[k] for k in ('training_steps', 'monitor_steps', 'screening_steps', 'confirmation_steps'))
        state['total_interactions'] = state['online_interactions'] + state['final_assessment_steps']
        if torch is not None and not cpu and torch.cuda.is_initialized():
            state['cuda_peak_allocated_bytes'] = torch.cuda.max_memory_allocated()
            state['cuda_peak_reserved_bytes'] = torch.cuda.max_memory_reserved()
        atomic(run / 'state.json', state)

    def check_hard():
        if stop[0]:
            raise BudgetExpired('Parent requested stop')
        # Cooperative checks cannot preempt an unreturned blocking simulator RPC.
        clock.require('assessment')

    persist()
    try:
        clock.require('train')
        import numpy as np
        import torch as torch_module
        import gymnasium as gym
        torch = torch_module
        torch.set_num_threads(2)
        from engine import CostLedger, OnPolicyPath, count_vector_steps, StepTally
        from growth import append_layer, tensor_digest, block_diagnostics, optimizer_digest
        from contextlib import nullcontext
        from fixed_depth_budget import fixed_cost as cost_for_depth
        from native_step_audit import native_first_step
        from tianshou.data import Collector, VectorReplayBuffer
        author = root / 'reference/TOPPO_author'
        provenance = json.loads((author / 'source_provenance_complete.json').read_text())
        for record in provenance['files']:
            data = (author / record['path']).read_bytes()
            digest = hashlib.sha1(b'blob ' + str(len(data)).encode() + b'\0' + data).hexdigest()
            assert digest == record['git_blob_sha']
        state['author_commit'] = provenance['commit']
        author_root = author / 'experiments/metaworld_ppo'
        sys.path.insert(0, str(author_root))
        spec = importlib.util.spec_from_file_location('compute_native_author', author_root / 'train.py')
        native = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(native)
        from mtrl.utils.config import load_config
        from mtrl.utils.multitask_collector import MultiTaskCollector
        import mtrl.envs.metaworld_wrapper as wrapper
        native_config = Path(cfg['author_config'])
        if not native_config.is_absolute():
            native_config = root / native_config
        config = load_config(str(native_config), cli_args=[
            '--seed', str(cfg['seed']), '--device', 'cpu' if cpu else 'cuda',
            '--logging.no-use-wandb', '--logging.no-use-tensorboard'])
        assert config.network.actor == [400] and config.network.critic == [400]*3
        assert config.network.ln_critic and config.ppo.use_popart
        assert config.env.env_name == "MT50" and config.env.num_tasks == config.env.num_envs == 50
        assert config.training.step_per_collect == 500000 and config.training.repeat_per_collect == 16
        assert config.training.batch_size == 15625
        quantum = config.training.step_per_collect
        assert config.training.learning_rate == cfg['learning_rate']
        atomic(run / 'effective_author_config.json', dataclasses.asdict(config))
        native.set_seed(cfg['seed'])
        trainer_pid = os.getpid()
        original_factory = wrapper._make_single_env
        goals = int(cfg['assessment_goals_per_task'])
        assert goals in (1, 20, 50)
        assert goals != 1 or cfg['phase'] in ('validation','smoke')
        original_goal_init = wrapper.GoalIterationWrapper.__init__
        def goal_init(self, env, tasks):
            return original_goal_init(self, env, tasks[:goals])
        wrapper.GoalIterationWrapper.__init__ = goal_init

        class GoalMetadata(gym.Wrapper):
            def seed(self, seed):
                self.env.unwrapped.seed(seed)
                node = self.env
                while node is not None:
                    if isinstance(node, wrapper.GoalIterationWrapper):
                        node._task_idx = 0
                        break
                    node = getattr(node, 'env', None)
                return [seed]
            def reset(self, **kwargs):
                self.reset_hash = hashlib.sha256(json.dumps(self.env.unwrapped.np_random.bit_generator.state, sort_keys=True).encode()).hexdigest()
                obs, info = self.env.reset(**kwargs)
                node = self.env
                self.goal_index = -1
                while node is not None:
                    if isinstance(node, wrapper.GoalIterationWrapper):
                        self.goal_index = (node._task_idx-1) % len(node._tasks)
                        break
                    node = getattr(node, 'env', None)
                return obs, self.metadata(info)
            def metadata(self, info):
                info['reference_goal_index'] = self.goal_index
                info['reset_rng_hash'] = self.reset_hash
                info['simulator_cuda_hidden'] = os.environ.get('CUDA_VISIBLE_DEVICES') == ''
                info['simulator_pid'] = os.getpid()
                return info
            def step(self, action):
                obs, reward, terminated, truncated, info = self.env.step(action)
                return obs, reward, terminated, truncated, self.metadata(info)

        def factory(*args_, **kwargs):
            if os.getpid() != trainer_pid:
                os.environ['CUDA_VISIBLE_DEVICES'] = ''
            env = original_factory(*args_, **kwargs)
            task_id = kwargs.get('task_id', args_[3] if len(args_)>3 else 0)
            training = kwargs.get('randomize_goals', args_[8] if len(args_)>8 else False)
            env.unwrapped.seed(int(cfg['seed'])*100003+int(task_id)*1009+(0 if training else 50000001))
            return GoalMetadata(env)
        wrapper._make_single_env = factory
        # Construct all subprocess environments before CUDA allocation.
        clock.require('train')
        if args.synthetic_fixture:
            from fixture import make_synthetic_envs
            result = make_synthetic_envs(config, cfg['seed'], goals)
            state.update(environment_kind='synthetic_cpu_fixture', metaworld_interactions=0)
        else:
            from unittest.mock import patch
            from tianshou.env.venvs import ShmemVectorEnv
            from grouped_shmem import GroupedShmemVectorEnv
            kinds=[]
            evaluation_factories=[]
            def assessment_transport(fns):
                assert len(fns)==50 and len(kinds)<2
                if not kinds:
                    env=ShmemVectorEnv(fns)
                    kinds.append('native_train')
                else:
                    evaluation_factories.extend(fns)
                    env=GroupedShmemVectorEnv(fns,group_size=5)
                    kinds.append('grouped_assessment')
                return env
            with patch('tianshou.env.venvs.ShmemVectorEnv',assessment_transport):
                result = native.make_metaworld_envs(config, seed=cfg.get('benchmark_seed', 0))
            assert kinds==['native_train','grouped_assessment']
            assert isinstance(result[0],ShmemVectorEnv) and isinstance(result[1],GroupedShmemVectorEnv)
            state['assessment_transport']='grouped5_train_unchanged'
            state['environment_kind'] = 'MetaWorld_MT50'
        train_env, test_env, _, task_names, _, _ = result
        envs.extend([train_env, test_env])
        assert test_env is not None
        assert len(task_names) == len(set(task_names)) == 50
        hard = [next(name for name in task_names if name.rsplit('-v',1)[0]==key)
                for key in ('assembly','disassemble','hammer','push-back','stick-pull')]
        state['hard_tasks'] = hard
        state['task_names'] = task_names
        state['goal_counts'] = [goals]*len(task_names)
        observation_space = train_env.observation_space[0]
        action_space = train_env.action_space[0]
        algorithm = native.create_ppo_algorithm(config, task_names,
            int(np.prod(observation_space.shape)), int(np.prod(action_space.shape)),
            action_space, observation_space, 'cpu' if cpu else 'cuda')
        state['initial_common_actor_sha256'] = tensor_digest(algorithm.policy.actor.state_dict())
        state['initial_common_critic_sha256'] = tensor_digest(algorithm.critic.state_dict())
        initial_depth = cfg.get('initial_depth', 1)
        assert initial_depth in (2, 3, 5)
        n_tasks = len(task_names)
        state_dims = int(np.prod(observation_space.shape)) - n_tasks
        birth_probe = np.zeros((n_tasks, state_dims+n_tasks), dtype=np.float32)
        birth_probe[:, :state_dims] = np.linspace(-.2, .2, n_tasks*state_dims).reshape(n_tasks,state_dims)
        birth_probe[:, -n_tasks:] = np.eye(n_tasks, dtype=np.float32)
        for index in range(initial_depth-1):
            event = append_layer(algorithm, cfg.get('fixed_initialization', 'identity'),
                                 cfg['seed']+90001+index, birth_probe)
            append('initialization_events.jsonl', dict(utc=utc(), **event))
        state['depth'] = state['peak_depth'] = initial_depth
        state['actor_parameters'] = sum(p.numel() for p in algorithm.policy.actor.parameters())
        state['critic_parameters'] = sum(p.numel() for p in algorithm.critic.parameters())
        state['peak_actor_parameters'] = state['actor_parameters']
        if not cpu:
            assert torch.cuda.device_count() == 1
            state['cuda_name'] = torch.cuda.get_device_name(0)
            torch.empty(1, device='cuda')
            placement = subprocess.check_output(['nvidia-smi', '--query-compute-apps=pid,gpu_uuid,used_memory', '--format=csv,noheader'], text=True)
            state['actual_gpu_placement'] = [line for line in placement.splitlines() if line.split(',')[0].strip() == str(os.getpid())]
            assert state['actual_gpu_placement'] and all(args.uuid in line for line in state['actual_gpu_placement'])
        original_adam = torch.optim.Adam.step
        def adam_step(optimizer, *args_, **kwargs):
            value = original_adam(optimizer, *args_, **kwargs)
            state['actual_adam_steps'] += 1
            state['optimizer_param_example_proxy'] = state.get('optimizer_param_example_proxy', 0) + config.training.batch_size*(state['actor_parameters']+state['critic_parameters'])
            return value
        torch.optim.Adam.step = adam_step
        ledger = CostLedger(2**60, 2**60)  # accounting sentinel, never an online stopping rule
        controller = None
        train_hook = native.make_episode_hook(algorithm, mode='train')
        if cfg['method'] in ('metric','kpg'):
            from metric_depth import Controller
            controller = Controller(cfg['method'], cfg['seed'], algorithm)
        from collections import defaultdict
        online = defaultdict(list)
        def train_episode(batch):
            online[str(batch.info[-1]['task_name'])].append(int(np.max(batch.info['win'])))
            value = train_hook(batch)
            if controller is not None: controller.record(batch)
            return value
        train_collector = MultiTaskCollector(policy=algorithm, env=train_env,
            buffer=VectorReplayBuffer(total_size=quantum, buffer_num=n_tasks), exploration_noise=True,
            on_episode_done_hook=train_episode)
        train_collector.reset()
        path = OnPolicyPath('deployment', algorithm, train_collector, cfg['seed'], ledger, config.training.batch_size, config.training.repeat_per_collect,
                            hook_builder=lambda alg:native.make_episode_hook(alg, mode='train'))
        paths.append(path)
        episode_hook = native.make_episode_hook(algorithm, mode='test')
        def collect_episode(batch):
            value = episode_hook(batch)
            info = batch.info[-1]
            episodes.append(dict(task_name=str(info['task_name']), goal_index=int(info['reference_goal_index']),
                success=int(np.max(batch.info['win'])), length=len(batch), reset_rng_hash=str(info['reset_rng_hash']),
                simulator_cuda_hidden=bool(info['simulator_cuda_hidden']), simulator_pid=int(info['simulator_pid'])))
            return value
        test_collector = Collector(policy=algorithm, env=test_env, on_episode_done_hook=collect_episode)
        test_collector.reset()
        # Reset/init are paid setup. Fractions refer only to this available
        # training interval, excluding the two prespecified reserves.
        train_start_ns = time.monotonic_ns()
        train_deadline_ns = args.deadline_ns-int((cfg['final_assessment_reserve_s']+cfg['cleanup_reserve_s'])*1e9)
        state['training_interval_start_ns'] = train_start_ns
        state['training_interval_deadline_ns'] = train_deadline_ns
        fractions = cfg.get('growth_fractions', [])
        assert fractions == sorted(set(fractions)) and all(0 < value < 1 for value in fractions)
        assert cfg['method'] == 'scheduled' or not fractions
        milestones = [max(1,int(cfg['max_rounds']*fraction))*quantum for fraction in fractions]
        next_growth = 0
        durations = []

        class Observer:
            def __init__(self, category): self.category=category
            def __call__(self, count):
                state[self.category] += int(count)
                actor = state['actor_parameters']
                state['actor_parameter_transition_exposure'] += int(count)*actor
                state['actor_plus_critic_parameter_transition_exposure'] += int(count)*(actor+state['critic_parameters'])
                if state[self.category] % 10000 == 0: persist()
                check_hard()
            def unknown(self, upper, reason):
                state['unreturned_environment_attempts'].append(dict(category=self.category, upper_steps=int(upper), reason=reason))

        # Engine's own raw-return tally handles failure accounting; this outer
        # observer independently persists every completed vector batch.
        compute_cap = int(cfg['learner_matmul_cap'])
        assert compute_cap > 0 and quantum % n_tasks == 0
        largest_quota = (config.training.batch_size+n_tasks-1)//n_tasks
        steps_per_ppo_epoch = (quantum//n_tasks)//largest_quota
        assert steps_per_ppo_epoch == 31
        assert controller is None and not fractions
        state.update(minibatches_per_ppo_epoch=steps_per_ppo_epoch,
                     learner_matmul_flops=0, learner_matmul_cap=compute_cap)
        from scheduled import make_schedule
        from metric import Round, decide as metric_decide
        rule = cfg['edit_rule']
        assert rule in ('fixed', 'scheduled', 'metric')
        timing = make_schedule(compute_cap) if rule == 'scheduled' and cfg['phase'] != 'smoke' else None
        if timing:
            state['scheduled_plan'] = dataclasses.asdict(timing)
        history = []
        audit_round = None
        force_smoke = cfg['phase'] == 'smoke' and cfg.get('force_smoke_edit', False)
        assert not cfg.get('force_smoke_edit') or cfg['phase'] == 'smoke'

        pilot_cap = cfg.get('pilot_matmul_cap')
        pilot_target = None
        if pilot_cap is not None:
            from equal_pilot_plan import allocate
            assert rule == 'fixed' and not cfg.get('pilot_collects')
            pilot_target = allocate(state['depth'], pilot_cap)
            assert pilot_target.repeats and pilot_target.flops < compute_cap
        incumbent = set(dict(algorithm.policy.actor.named_parameters()))
        while not stop[0] and state['round']<cfg['max_rounds']:
            cost = cost_for_depth(state['depth'])
            local_cap = pilot_cap if pilot_target is not None and not state.get('search_decision') else compute_cap
            remaining = local_cap-state['learner_matmul_flops']
            path.repeat = cost.affordable_repeats(remaining)
            if path.repeat<1:
                state['training_stop_reason']='learner_matmul_cap'
                break
            before_adam = state['actual_adam_steps']
            estimate = max(durations, default=float(cfg.get('initial_quantum_upper_s', 90)))*1.25
            if not clock.can_start('train', estimate):
                raise BudgetExpired('Wall time guard reached before learner matmul cap')
            before = time.monotonic_ns()
            depth_during_training = state['depth']
            algorithm.train()
            audit = nullcontext()
            if state['round'] == audit_round:
                audit = native_first_step(algorithm, incumbent, lambda row: append(
                    'native_step_audit.jsonl', dict(round=state['round']+1,
                        depth=state['depth'], training_steps=state['training_steps'], **row)))
            with audit, count_vector_steps(train_env, Observer('training_steps')):
                path.train(quantum, 'learner')
            actual_updates = state['actual_adam_steps']-before_adam
            assert actual_updates == path.repeat*steps_per_ppo_epoch
            state['learner_matmul_flops'] += cost.charge(actual_updates//steps_per_ppo_epoch)
            assert state['learner_matmul_flops'] <= compute_cap
            duration = (time.monotonic_ns()-before)/1e9
            assert set(online) == set(task_names), sorted(online)
            task_success = {name: sum(online[name])/len(online[name]) for name in task_names}
            state['training_success'] = sum(task_success.values())/len(task_names)
            state['hard_training_success'] = sum(task_success[name] for name in hard)/len(hard)
            online_row = dict(utc=utc(), stream='online_train',
                round=state['round']+1, training_steps=state['training_steps'],
                depth=depth_during_training, next_depth=state['depth'], elapsed_s=clock.elapsed_s,
                success=state['training_success'], hard_success=state['hard_training_success'],
                per_task_success=task_success, episode_counts={name:len(online[name]) for name in task_names},
                actual_adam_steps=state['actual_adam_steps'], learner_matmul_flops=state['learner_matmul_flops'],
                optimizer_param_example_proxy=state.get('optimizer_param_example_proxy',0),
                rollout_param_transition_proxy=state['actor_plus_critic_parameter_transition_exposure'])
            # The metric sees actual outcomes through the verified current PPO block.
            history.append(Round.from_native(online_row))
            decision = dict(action='keep', reason='fixed_depth')
            if rule == 'metric':
                decision = dataclasses.asdict(metric_decide(history, cap_flops=compute_cap,
                    deep_block_flops=cost_for_depth(3).charge(16), already_grown=state['depth']==3))
            if rule == 'scheduled':
                grow = bool(timing and timing.should_grow(completed_blocks=state['round']+1,
                    spent_flops=state['learner_matmul_flops'], depth=state['depth']))
                decision = dict(action='grow' if grow else 'keep', reason='prespecified_runway')
            if force_smoke and state['round']==0 and state['depth']==2 and rule!='fixed':
                decision = dict(action='grow', reason='forced_smoke_edit_not_native_trigger')
            if decision['action']=='grow':
                assert state['depth']==2 and state['accepted_grow']==0
                audit_round=state['round']+1
                event = append_layer(algorithm, 'identity', cfg['seed']+300000+audit_round,
                    train_collector._pre_collect_obs_RO)
                state.update(depth=event['hidden_depth'],peak_depth=event['hidden_depth'],
                     actor_parameters=event['actor_parameters'],peak_actor_parameters=event['actor_parameters'],
                     accepted_grow=1)
                decision.update(event)
            append('depth_decisions.jsonl', dict(round=state['round']+1, training_steps=state['training_steps'],
                 estimated_learner_matmul_flops=state['learner_matmul_flops'], **decision))
            online_row['next_depth']=state['depth']
            append('learning_curve.jsonl',online_row)
            online.clear()
            durations.append(duration)
            state['round'] += 1
            state['quantum_durations_s'] = durations
            append('metrics.jsonl', dict(utc=utc(), round=state['round'], training_steps=state['training_steps'],
                elapsed_s=clock.elapsed_s, quantum_s=duration, actual_adam_steps=state['actual_adam_steps'], learner_matmul_flops=state['learner_matmul_flops'], depth=state['depth'], ppo_epochs=path.repeat))
            persist()
            interval = cfg.get('eval_interval', 4)
            selecting = (state['round'] == len(pilot_target.repeats) if pilot_target is not None
                         else cfg.get('pilot_collects') == state['round'])
            if selecting or (pilot_target is None and not cfg.get('pilot_collects') and state['round'] % interval == 0):
                mon_goals = cfg.get('monitor_goals_per_task', 5)
                if clock.can_start('train', cfg.get('monitor_upper_s', 75)):
                    assert mon_goals <= goals
                    before_mon = state['monitor_steps']
                    test_env.seed([cfg['seed']*100003+i*1009+800000001 for i in range(n_tasks)])
                    test_collector.reset()
                    episodes.clear()
                    algorithm.eval()
                    with path.eval_rng.activate(), torch.no_grad(), count_vector_steps(test_env, Observer('monitor_steps')):
                        stats = test_collector.collect(n_episode=mon_goals*n_tasks)
                    assert len(episodes)==mon_goals*n_tasks and stats.n_collected_steps==mon_goals*n_tasks*500
                    by = {name:[e for e in episodes if e['task_name']==name] for name in task_names}
                    assert all(sorted(e['goal_index'] for e in rows)==list(range(mon_goals)) for rows in by.values())
                    rate = {name:sum(e['success'] for e in rows)/mon_goals for name,rows in by.items()}
                    append('learning_curve.jsonl',dict(utc=utc(),stream='monitor_eval',
                       round=state['round'],training_steps=state['training_steps'],depth=state['depth'],
                       elapsed_s=clock.elapsed_s,success=sum(rate.values())/len(rate),
                       hard_success=sum(rate[name] for name in hard)/len(hard),per_task_success=rate,
                       goals_per_task=mon_goals,monitor_steps=state['monitor_steps']-before_mon,
                       actual_adam_steps=state['actual_adam_steps'], learner_matmul_flops=state['learner_matmul_flops'],
                       optimizer_param_example_proxy=state.get('optimizer_param_example_proxy',0)))
                    if selecting:
                        from pilot_handoff import await_decision, publish_pilot
                        if pilot_target is None:
                            assert state['learner_matmul_flops'] == cfg['pilot_collects'] * cost.charge(16)
                        else:
                            assert (state['training_steps'],state['actual_adam_steps'],state['learner_matmul_flops']) == (pilot_target.steps,pilot_target.adam,pilot_target.flops)
                        pilot = dict(depth=state['depth'], seed=cfg['seed'], run_id=cfg['run_id'],
                                     training_steps=state['training_steps'], adam_steps=state['actual_adam_steps'],
                                     learner_flops=state['learner_matmul_flops'], episodes=episodes)
                        from grouped_shmem import GroupedShmemVectorEnv
                        assert not args.synthetic_fixture and len(evaluation_factories)==50
                        groups=test_env._group_broker.groups
                        assert len(groups)==10
                        test_env.close()
                        assert all(not g.process.is_alive() for g in groups)
                        envs.remove(test_env)
                        test_collector = test_env = None
                        state['released_selection_workers']=[g.process.pid for g in groups]
                        persist()
                        publish_pilot(run, pilot)
                        receipt = await_decision(run, pilot, train_deadline_ns, stop)
                        state['search_decision'] = receipt
                        if receipt['decision'] == 'discard':
                            state['status'] = 'search_discarded'
                            state['training_stop_reason'] = 'paid_pilot_not_selected'
                            return
                        assert state['learner_matmul_flops'] < receipt['local_learner_cap'] <= compute_cap
                        compute_cap = state['learner_matmul_cap'] = receipt['local_learner_cap']
                        algorithm.train()
                    episodes.clear()
                    persist()
                else:
                    if selecting:
                        raise BudgetExpired('Selection panel does not fit wall guard')
                    append('monitor_skips.jsonl',dict(round=state['round'],reason='wall_time_guard'))
        assert state['training_stop_reason']=='learner_matmul_cap'
        assert state['learner_matmul_flops'] >= compute_cap*(.995 if cfg['phase']!='smoke' else .95)
        final_seeds = [int(cfg['seed'])*100003+i*1009+900000001 for i in range(len(task_names))]
        assert state.get('search_decision', {}).get('decision')=='continue'
        assert test_env is None and test_collector is None
        test_env=GroupedShmemVectorEnv(evaluation_factories,group_size=5)
        envs.append(test_env)
        test_collector=Collector(policy=algorithm,env=test_env,on_episode_done_hook=collect_episode)
        state['assessment_recreated_once']=True
        test_env.seed(final_seeds)
        test_collector.reset()
        state['final_assessment_reset_seeds'] = final_seeds
        state['scheduled_additions'] = next_growth
        state['training_finished_ns'] = time.monotonic_ns()
        clock.require('assessment')
        state['final_assessment_started_ns'] = time.monotonic_ns()
        state['assessment_remaining_s_at_start'] = clock.remaining_s
        algorithm.eval()
        with path.eval_rng.activate(), torch.no_grad(), count_vector_steps(test_env, Observer('final_assessment_steps')):
            stats = test_collector.collect(n_episode=goals*len(task_names))
        assert int(stats.n_collected_steps) == goals*len(task_names)*500
        assert len(episodes) == goals*len(task_names) and all(row['length']==500 for row in episodes)
        columns = [sorted([row for row in episodes if row['task_name']==name], key=lambda row:row['goal_index']) for name in task_names]
        assert all([row['goal_index'] for row in column]==list(range(goals)) for column in columns)
        matrix = np.asarray([[column[index]['success'] for column in columns] for index in range(goals)])
        clock.require('assessment')
        state['final_assessment_completed_ns'] = time.monotonic_ns()
        state['provisional_final_success'] = float(matrix.mean())
        state['provisional_final_per_task_success'] = matrix.mean(0).tolist()
        append('evaluations.jsonl', dict(utc=utc(), stream='final', success=float(matrix.mean()),
            per_task_success=matrix.mean(0).tolist(), episode_success=matrix.tolist(), episodes=episodes,
            goals_per_task=goals, training_steps=state['training_steps'], elapsed_s=clock.elapsed_s,
            optimizer_param_example_proxy=state.get('optimizer_param_example_proxy',0),
            depth=state['depth'], learner_matmul_flops=state['learner_matmul_flops'], role='deployment' if cfg['phase']=='fresh' else 'model_selection'))
        state['status'] = 'assessment_completed_pending_cleanup'
    except BudgetExpired as error:
        state.update(status='budget_interrupted', failure=str(error))
    except BaseException as error:
        state.update(status='failed', failure=repr(error), traceback=traceback.format_exc())
    finally:
        # Endpoint admission includes closing/reaping simulators and checkpoint
        # serialization. A completed assessment alone is not enough.
        for env in envs:
            try:
                if env is not None and not getattr(env, 'is_closed', False): env.close()
            except BaseException as error:
                state.setdefault('cleanup_errors', []).append(repr(error))
        if algorithm is not None and torch is not None:
            try:
                torch.save(dict(algorithm=algorithm.state_dict(), optimizer=algorithm._get_raw_optimizer().state_dict(),
                                config=cfg, state=state), run/'last_checkpoint.pt')
            except BaseException as error:
                state.setdefault('cleanup_errors', []).append(repr(error))
        state['cleanup_completed_ns'] = time.monotonic_ns()
        state['ended_utc'] = utc()
        state['deadline_overrun_s'] = max(0., (state['cleanup_completed_ns']-args.deadline_ns)/1e9)
        if state['status']=='assessment_completed_pending_cleanup' and not state.get('cleanup_errors') and state['deadline_overrun_s']==0:
            state['status'] = 'completed'
            state['final_endpoint_available'] = True
            state['final_success'] = state['provisional_final_success']
            state['final_per_task_success'] = state['provisional_final_per_task_success']
        else:
            state['final_endpoint_available'] = False
            if state['status']=='assessment_completed_pending_cleanup': state['status']='budget_interrupted'
        if args.synthetic_fixture:
            state['synthetic_environment_steps'] = state['training_steps']+state['final_assessment_steps']
        else:
            state['metaworld_interactions'] = state['training_steps']+state['monitor_steps']+state['final_assessment_steps']
        state['cpu_coverage'] = 'self plus reaped simulator children after cleanup'
        persist()
    if state['status'] == 'failed':
        raise SystemExit(1)


if __name__ == '__main__':
    main()
