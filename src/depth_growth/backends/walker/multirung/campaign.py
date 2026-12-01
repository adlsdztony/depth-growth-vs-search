"""Live 3→2→1 selector; only campaign-owned subprocesses and output files."""
import argparse
import sys
from pathlib import Path
import importlib.metadata as metadata
import json
import os
import subprocess
import time
from budget import D,CAP,RUNGS

SOURCE=Path(__file__).resolve().parent
R=None
ENV=dict(os.environ,PYTHONPATH=str(SOURCE.parent),OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',MKL_NUM_THREADS='2',MUJOCO_GL='disable')
owned={}
def load(p):return json.loads(p.read_text())
def save(p,x):
    q=p.with_suffix('.tmp')
    q.write_text(json.dumps(x,indent=2,allow_nan=False)+'\n');q.replace(p)
def rows(p):return [json.loads(line) for line in (p/'metrics.jsonl').read_text().splitlines()]
def one(r,s):x,=[k for k in r if k['stream']==s];return x
def keys(r):return [(x['seed'],x['reset_obs_sha256']) for x in r['episodes']]
def launch(seed,arm,role,mask,smoke,cap=None):
    tag=f'{"smoke" if smoke else "screen"}_{seed}_{role}_{arm}'
    path=R/tag
    assert not path.exists(),path
    cmd=(['taskset','-c',mask] if mask else [])+[sys.executable,str(SOURCE/'worker.py'),'--task','Walker2d-v5','--arm',arm,'--role',role,'--seed',str(seed),'--out',str(path)]
    if smoke:cmd+=['--smoke']
    if cap is not None:cmd+=['--cap',str(cap)]
    with (R/(tag+'.log')).open('x') as log:
        p=subprocess.Popen(cmd,env=ENV,stdout=log,stderr=subprocess.STDOUT)
    owned[p.pid]=p
    print('admitted',tag,p.pid,mask,flush=True)
    return path,p,mask
def await_pilot(job,rung):
    path,p,_=job
    f=path/f'pilot_{rung}.json'
    while not f.is_file():
        if p.poll() is not None:raise RuntimeError(f'{path.name} exited early {p.returncode}')
        time.sleep(.15)
    r=load(f)
    assert p.poll() is None and r['pid']==p.pid and r['rung']==rung
    return r
def collect(job):
    path,p,_=job
    if p.wait()!=0:raise RuntimeError(f'{path.name} worker exit {p.returncode}')
    comp=load(path/'completed.json')
    assert p.pid==comp['pid'] and (path/'checkpoint.pt').is_file()
    assert 0<=comp['under_cap']<comp['next_min_cost']
    trace=rows(path);final=one(trace,'heldout')
    assert sum(final['learner_flops'].values())==comp['learner_flops']
    assert final['actor_forward_flops']==final['actor_flops_per_action']*final['actions']
    return comp,trace,final
def once(seed,smoke,masks):
    jobs={}
    reports={}
    dropped_cost=score_flops=0
    for i in range(0,len(D),len(masks)):
        batch=list(D)[i:i+len(masks)]
        for arm,mask in zip(batch,masks):jobs[arm]=launch(seed,arm,'pilot',mask,smoke)
        for arm in batch:reports[arm]=await_pilot(jobs[arm],1)
    assert len({one(rows(j[0]),'initial')['unmodified_snapshot_sha256'] for j in jobs.values()})==1
    active=list(D)
    previous_panel=set()
    decisions=[]
    for rung in (1,2):
        if rung==2:reports={arm:await_pilot(jobs[arm],rung) for arm in active}
        panel=keys(reports[active[0]]['selection'])
        assert len(panel)==len(set(panel))==10
        pseed={k[0] for k in panel}
        assert len(pseed)==10 and not (previous_panel&pseed)
        previous_panel |= pseed
        for arm,v in reports.items():
            r,q,f=RUNGS[smoke][arm][rung-1]
            repeats=4*(r-1)+q
            if rung==2:repeats-=4-RUNGS[smoke][arm][0][1]
            assert (arm,r,8*repeats,f)==(v['arm'],v['rounds'],v['adam_steps'],v['learner_flops'])
            a=v['selection']
            assert keys(a)==panel
            assert sum(a['learner_flops'].values())==f
            assert a['actor_forward_flops']==a['actor_flops_per_action']*a['actions']
            score_flops+=a['actor_forward_flops']
        ranked=sorted(active,key=lambda k:(-reports[k]['selection']['mean_return'],D[k]))
        active,dropped=ranked[:-1],ranked[-1]
        dropped_cost+=reports[dropped]['learner_flops']
        other=score_flops+dropped_cost
        # Stagger the controller commands when two admitted workers share a mask:
        # let one reach the next boundary before allowing its sibling to move.
        def release(arm,keep):
            p,pr,m=jobs[arm]
            save(p/f'decision_{rung}.json',dict(rung=rung,pilot_snapshot=reports[arm]['boundary'],
                 **{'continue':keep},charged_elsewhere=other))
        release(dropped,False)
        p,pr,_=jobs[dropped]
        assert pr.wait()==0
        d=load(p/'discarded.json')
        assert (d['rung'],d['pid'],d['snapshot'],d['learner_flops'])==(
            rung,pr.pid,reports[dropped]['boundary'],reports[dropped]['learner_flops'])
        for i,arm in enumerate(active):
            release(arm,True)
            if rung==1 and any(jobs[x][2]==jobs[arm][2] for x in active[i+1:]):
                await_pilot(jobs[arm],2)
        decisions.append(dict(rung=rung,ranked=ranked,dropped=dropped,active=active,reported=reports,
            cumulative_discarded_learner_flops=dropped_cost,cumulative_selection_actor_flops=score_flops))
        save(R/f'decision_{seed}_{rung}.json',decisions[-1])
        print('rung_verified',seed,rung,active,'elsewhere',other,flush=True)
    winner,=active
    win=jobs[winner]
    W,wr,W_e=collect(win)
    for rung,decision in enumerate(decisions,1):
        resumed,=[x for x in wr if x['stream']=='continued' and x['rung']==rung]
        v=decision['reported'][winner]
        assert resumed['snapshot']==v['boundary'] and resumed['pid']==W['pid']==v['pid']
        assert resumed['charged_elsewhere']==decision['cumulative_discarded_learner_flops']+decision['cumulative_selection_actor_flops']
    assert W['charged_elsewhere']==other and W['strategy_flops']==W['learner_flops']+other
    assert W['strategy_flops']+W['under_cap']==CAP[smoke]
    assert len(keys(W_e))==len(set(keys(W_e)))==10 and previous_panel.isdisjoint(k[0] for k in keys(W_e))
    assert [k[0] for k in keys(W_e)]==[seed*100+100000+i for i in range(10)]
    replayed=False
    if smoke:
        replay=launch(seed,winner,'replay',masks[0],True,CAP[True]-other)
        done,replay_rows,replay_end=collect(replay)
        preserved={'initial','online','edit','pilot_boundary','heldout'}
        assert [x for x in wr if x['stream'] in preserved]==[x for x in replay_rows if x['stream'] in preserved]
        assert W['final_snapshot']==done['final_snapshot']
        assert W_e==replay_end
        replayed=True
    return dict(seed=seed,smoke=smoke,winner=winner,rungs=decisions,selection_actor_flops=score_flops,
        discarded_learner_flops=dropped_cost,paid_budget=W,heldout=W_e,exact_live_uninterrupted_replay=replayed)
def main():
    global R
    parser = argparse.ArgumentParser(description="Live Walker2d 3→2→1 paid selector")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--mask", action="append", help="Optional taskset mask; supply exactly two distinct masks")
    args = parser.parse_args()
    masks = tuple(args.mask or (None, None))
    if len(masks) != 2 or (args.mask and len(set(masks)) != 2):
        parser.error("expected two distinct taskset masks or neither")
    for name, expected in [('gymnasium','1.2.3'),('mujoco','3.7.0'),('tianshou','2.0.0'),('torch','2.10.0+cpu')]:
        try:
            installed = metadata.version(name)
        except metadata.PackageNotFoundError:
            installed = "not installed"
        if installed != expected:
            parser.error(f"{name}=={expected} required for this protocol (found {installed}); use the Walker2d lock")
    R = args.out.resolve()
    R.mkdir(parents=True, exist_ok=False)
    try:
        result = once(args.seed, args.smoke, masks)
        save(R/"verified.json", result)
        print("Verified Walker2d 3→2→1 selector continuation.")
    finally:
        for process in owned.values():
            if process.poll() is None:
                process.terminate()
        for process in owned.values():
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()

if __name__=='__main__':
    main()
