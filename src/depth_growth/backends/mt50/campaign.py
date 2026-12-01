"""Portable launcher for the native paired MT50 timing control."""
import argparse
import collections
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time

SOURCE=Path(__file__).resolve().parent

CAP=1_035_875_400_000_000
ARMS=('static_two','staggered_early_secondary')
PIN='a764969079a05f4ce414fca538f58924052478f6'
from learner_matmul_budget import ACTOR_FWD, ACTOR_FWD_BWD, BLOCK_TRANSITIONS, CRITIC_FWD, CRITIC_FWD_BWD, MINIBATCH, UPDATES_PER_EPOCH, BlockCost

def cost(rank):
    return BlockCost(BLOCK_TRANSITIONS*(ACTOR_FWD[2]+1600*rank),
        MINIBATCH*UPDATES_PER_EPOCH*(ACTOR_FWD_BWD[2]+4800*rank+CRITIC_FWD_BWD+CRITIC_FWD)+2*BLOCK_TRANSITIONS*CRITIC_FWD)
SMOKE_CAP=cost(0).charge(16)+cost(50).charge(16)+cost(100).charge(4)

def plan(phase,arm):
    cap=SMOKE_CAP if phase=='smoke' else CAP
    b=([0,0] if arm=='static_two' else ([500_000,1_000_000] if phase=='smoke' else [4_000_000,6_000_000]))
    steps=spent=repeats=0
    while True:
        c=cost(50*sum(x<=steps for x in b))
        k=c.affordable_repeats(cap-spent)
        if not k: break
        steps+=BLOCK_TRANSITIONS
        repeats+=k
        spent+=c.charge(k)
    return b,steps,31*repeats,spent

def load(p): return json.loads(p.read_text())
def lines(p): return [json.loads(i) for i in p.read_text().splitlines()]
def save(p,x): p.write_text(json.dumps(x,indent=2)+'\n')

def verify(d,phase,arm,seed,uuid):
    s=load(d/'state.json')
    b,steps,updates,spent=plan(phase,arm)
    assert s['status']=='completed' and s['final_endpoint_available'] and not s.get('cleanup_errors') and not s.get('failure')
    assert s['training_stop_reason']=='learner_matmul_cap' and s['author_commit']==PIN and s['environment_kind']=='MetaWorld_MT50'
    assert (s['seed'],s['training_steps'],s['actual_adam_steps'],s['learner_matmul_flops'],s['depth'],s['rank_sum'],s['accepted_grow'])==(seed,steps,updates,spent,4,100,2)
    assert s['uuid']==uuid and s['actual_gpu_placement'][0].split(',')[1].strip()==uuid
    assert s['assessment_transport']=='grouped5_train_unchanged'
    bs=s['repeated_births']
    assert [x['training_steps'] for x in bs]==b and [x['seed'] for x in bs]==[seed+301000,seed+301001]
    assert [x['added_parameters'] for x in bs]==[40_000,40_000]
    assert all(all(x[k] for k in ('exact_actor_critic_parity','incumbent_adam_preserved','rng_preserved')) for x in bs)
    rows=lines(d/'learning_curve.jsonl')
    assert {r['stream'] for r in rows}=={'online_train','monitor_eval'} and all(len(r['per_task_success'])==50 for r in rows)
    assert sum(r['stream']=='online_train' for r in rows)==steps//BLOCK_TRANSITIONS
    a=lines(d/'native_step_audit.jsonl')
    depths=[4] if arm=='static_two' else ([2,3,4] if phase=='smoke' else [3,4])
    assert [x['depth'] for x in a]==depths and all(x['batch_examples']==15625 for x in a)
    assert all(x['parameter_delta']['newborn']>0 for x in a if x['depth']>2)
    ep=lines(d/'evaluations.jsonl')[-1]['episodes']
    keys=[(x['task_name'],x['goal_index'],x['reset_rng_hash']) for x in ep]
    n=1 if phase=='smoke' else 20
    assert len(keys)==len(set(keys))==50*n
    counts=collections.Counter(x[0] for x in keys)
    assert len(counts)==50 and set(counts.values())=={n}
    y=[int(row['success']) for row in ep]
    assert s['final_success']==sum(y)/len(y)
    return dict(arm=arm,seed=seed,steps=steps,updates=updates,learner_flops=spent,score=sum(y),keys=keys,y=y,
        birth_hashes=[x['birth_sha256'] for x in bs],actor_parameters=s['actor_parameters'],
        trunk=s['initial_common_actor_sha256'],critic=s['initial_common_critic_sha256'],first_minibatch=a[0]['minibatch_sha256'])

def run(R, phase, arm, seed, uuid, mask, wall_hours):
    name=f'{phase}_{arm}_{seed}'
    d=R/'runs'/name
    assert not d.exists()
    cfg=dict(phase='smoke' if phase=='smoke' else 'fresh',method='fixed',variant=arm,run_id=name,arm=arm,role='qualification' if phase=='smoke' else 'paired_confirmation',
        seed=seed,benchmark_seed=0,initial_depth=2,fixed_initialization='identity',growth_fractions=[],
        author_config='configs/learner.yaml',learning_rate=.0003,cpu_cores=8,max_rounds=32,edit_rule='repeat_rank50',
        repeat_mode=arm,force_smoke_edit=False,learner_matmul_cap=SMOKE_CAP if phase=='smoke' else CAP,
        eval_interval=1 if phase=='smoke' else 4,monitor_goals_per_task=1 if phase=='smoke' else 5,
        assessment_goals_per_task=1 if phase=='smoke' else 20,monitor_upper_s=210,
        final_assessment_reserve_s=900,cleanup_reserve_s=60,initial_quantum_upper_s=360)
    cfgpath=R/'configs'/f'{name}.json'
    save(cfgpath,cfg)
    st=time.monotonic_ns()
    seconds=int(wall_hours*3600)
    env=dict(os.environ,CUDA_VISIBLE_DEVICES=uuid,CUDA_DEVICE_ORDER='PCI_BUS_ID',
             OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',MKL_NUM_THREADS='2',
             MUJOCO_GL='disable',PYTHONNOUSERSITE='1',MPLCONFIGDIR=str(R/'mpl'))
    cmd=['taskset','-c',mask,sys.executable,'-B',str(SOURCE/'reference_worker.py'),
         '--campaign',str(R),'--config',str(cfgpath),'--uuid',uuid,
         '--allocation-start-ns',str(st),'--deadline-ns',str(st+seconds*10**9)]
    with (R/'logs'/f'{name}.log').open('x') as out:
        p=subprocess.Popen(cmd,cwd=R,env=env,start_new_session=True,stdout=out,stderr=subprocess.STDOUT)
        try:
            if p.wait(timeout=seconds):
                raise RuntimeError(f"MT50 worker failed; inspect {out.name}")
        finally:
            if p.poll() is None:
                try:
                    os.killpg(p.pid,signal.SIGTERM); p.wait(timeout=45)
                except subprocess.TimeoutExpired:
                    os.killpg(p.pid,signal.SIGKILL); p.wait()
    return verify(d,phase,arm,seed,uuid)

def paired(R,phase,seed,uuid,mask,wall_hours):
    rows={arm:run(R,phase,arm,seed,uuid,mask,wall_hours) for arm in ARMS}
    a,b=[rows[arm] for arm in ARMS]
    for k in ('keys','birth_hashes','actor_parameters','trunk','critic'):
        assert a[k]==b[k],k
    if phase=='smoke':
        assert a['first_minibatch']==b['first_minibatch'],'pre-edit first batch differs'
    pairs=collections.Counter(y-x for x,y in zip(a['y'],b['y'],strict=True))
    save(R/f'verified_{phase}.json',dict(status='verified',phase=phase,paired_keys=len(a['keys']),arms=rows,paired_stagger_minus_static=dict(pairs)))

def main():
    q=argparse.ArgumentParser(description=__doc__)
    q.add_argument('--out',required=True,type=Path)
    q.add_argument('--author',required=True,type=Path)
    q.add_argument('--uuid',required=True)
    q.add_argument('--mask',help='Eight reserved CPU cores, using taskset syntax')
    q.add_argument('--seed',required=True,type=int)
    q.add_argument('--wall-hours',type=float,default=24)
    q.add_argument('--smoke',action='store_true')
    a=q.parse_args()
    if (not a.uuid.startswith('GPU-') or a.wall_hours < 1):
        q.error('the native MT50 timing control requires a GPU UUID and at least one hour per arm')
    if not hasattr(os,'sched_getaffinity') or shutil.which('taskset') is None or shutil.which('nvidia-smi') is None:
        q.error('native MT50 requires Linux taskset and CUDA/nvidia-smi')
    cpus=sorted(os.sched_getaffinity(0))
    if len(cpus)<8:
        q.error('at least eight allowed CPU cores are required')
    mask=a.mask or ','.join(map(str,cpus[:8]))
    probe=subprocess.run(['taskset','-c',mask,sys.executable,'-c',
        'import os,sys; sys.exit(len(os.sched_getaffinity(0)) != 8)'],capture_output=True)
    if probe.returncode != 0:
        q.error('the CPU mask must resolve to exactly eight available CPU cores')
    probe=subprocess.run(['nvidia-smi','-i',a.uuid,'--query-gpu=uuid','--format=csv,noheader'],capture_output=True,text=True)
    if probe.returncode or probe.stdout.strip()!=a.uuid:
        q.error('the requested GPU UUID is not available')
    author=a.author.resolve()
    provenance=author/'source_provenance_complete.json'
    if not provenance.is_file() or load(provenance).get('commit')!=PIN:
        q.error('the sealed TOPPO checkout and complete commit manifest are required')
    R=a.out.resolve()
    R.mkdir(parents=True,exist_ok=False)
    for name in ('configs','logs','runs'):
        (R/name).mkdir()
    (R/'reference').mkdir()
    (R/'reference/TOPPO_author').symlink_to(author,target_is_directory=True)
    shutil.copy2(SOURCE/'learner.yaml',R/'configs/learner.yaml')
    save(R/'status.json',dict(verified_gpu_uuids=[a.uuid]))
    paired(R,'smoke' if a.smoke else 'screen',a.seed,a.uuid,mask,a.wall_hours)

if __name__=='__main__':
    main()
