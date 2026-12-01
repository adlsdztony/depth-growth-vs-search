"""Publish once via atomic links within an access-restricted experiment directory."""
import hashlib
import json
from pathlib import Path
import time
from fixed_depth_budget import CAP


def encode(row):
    return (json.dumps(row, sort_keys=True, separators=(',', ':'))+'\n').encode()


def atomic_once(path, data):
    tmp = path.with_name(path.name+'.tmp')
    with tmp.open('xb') as f:
        f.write(data)
    try:
        # An exclusive link reports duplicate publication rather than overwriting.
        _install(tmp, path)
    finally:
        tmp.unlink()


def _install(source, destination):
    import os
    os.link(source, destination)


def publish_pilot(directory, pilot):
    atomic_once(Path(directory)/'paid_pilot.json', encode(pilot))


def await_decision(directory, pilot, deadline_ns, stop):
    path = Path(directory)/'pilot_decision.json'
    digest = hashlib.sha256(encode(pilot)).hexdigest()
    while not stop[0] and time.monotonic_ns() < deadline_ns:
        if path.exists():
            r = json.loads(path.read_bytes())
            if r.get('pilot_sha256') != digest or r.get('run_id') != pilot['run_id']:
                raise ValueError('decision does not identify this exact pilot')
            if r.get('decision') not in ('continue', 'discard'):
                raise ValueError('invalid selection instruction')
            return r
        time.sleep(.5)
    raise TimeoutError('no selection decision before the worker deadline')


def decide_menu(directories, seed, *, depths, pilot_collects=4, goals_per_task=5, cap=CAP):
    from fixed_depth_budget import fixed_cost
    from select_fixed_depth import Pilot, worker_decisions

    depths = tuple(depths)
    if len(directories) != len(depths) or len(set(depths))!=len(depths):
        raise ValueError('expected one distinct pilot per fixed depth')
    pilots = []
    raw = {}
    for d, directory in zip(depths, map(Path, directories)):
        data = (directory/'paid_pilot.json').read_bytes()
        p = json.loads(data)
        if p['depth'] != d or p['seed'] != seed or p['run_id'] != directory.name:
            raise ValueError('pilot run identity mismatch')
        if p['learner_flops'] != pilot_collects * fixed_cost(d).charge(16):
            raise ValueError('pilot compute ledger mismatch')
        if any(r['length'] != 500 for r in p['episodes']):
            raise ValueError('unexpected evaluation length')
        values = {(r['task_name'], r['goal_index'], r['reset_rng_hash']):r['success'] for r in p['episodes']}
        if len(values) != len(p['episodes']):
            raise ValueError('repeated selection episode')
        pilots.append(Pilot(d,p['training_steps'],p['adam_steps'],values))
        raw[d] = (directory, data, p)
    selection = worker_decisions(depths, pilots, pilot_collects=pilot_collects,
                                 goals_per_task=goals_per_task, cap=cap)
    # Publish the loser order before granting any additional compute to the winner.
    for d, decision in sorted(selection['workers'].items(), key=lambda item: item[1]['decision']!='discard'):
        dir_, sealed, p = raw[d]
        allocation = dict(decision, run_id=p['run_id'], pilot_sha256=hashlib.sha256(sealed).hexdigest())
        atomic_once(dir_/'pilot_decision.json', encode(allocation))
    return selection

def decide_equal_menu(directories, seed, *, depths, pilot_cap, goals_per_task, cap, coverage):
    from equal_pilot_plan import allocate, select
    assert len(directories)==len(depths)==3
    raw={}
    for d,directory in zip(depths,map(Path,directories)):
        sealed=(directory/'paid_pilot.json').read_bytes()
        p=json.loads(sealed)
        assert (p['depth'],p['seed'],p['run_id'])==(d,seed,directory.name)
        raw[d]=directory,sealed,p
    sel=select({d:x[2] for d,x in raw.items()},pilot_cap=pilot_cap,total_cap=cap,
               goals=goals_per_task,coverage=coverage)
    winner=sel['winner']
    results={}
    for d,(directory,sealed,p) in sorted(raw.items(),key=lambda kv:kv[0]==winner):
        row=dict(decision='continue' if d==winner else 'discard',pilot_learner_flops=p['learner_flops'])
        if d==winner:
            row.update(local_learner_cap=sel['winner_local_learner_cap'],
                       expected_training_steps=sel['deployed_transitions'],
                       expected_adam_steps=allocate(d,pilot_cap).adam+sel['continuation'].adam)
        results[d]=row
        atomic_once(directory/'pilot_decision.json',encode(dict(row,run_id=p['run_id'],
                    pilot_sha256=hashlib.sha256(sealed).hexdigest())))
    return dict(winner=winner,scores=sel['scores'],workers=results,
                selection_actor_flops=sel['selection_actor_flops'],
                expected_combined_flops=sel['combined_flops'],unused_flops=sel['unused_flops'])
