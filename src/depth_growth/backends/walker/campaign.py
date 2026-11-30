import argparse
import sys
from pathlib import Path
import importlib.metadata as metadata
import json
import os
import subprocess
import time
from budget import D,CAP,PILOTS

SOURCE=Path(__file__).resolve().parent
R=None
ENV=dict(os.environ,OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',MKL_NUM_THREADS='2',MUJOCO_GL='disable')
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
    cmd=(['taskset','-c',mask] if mask is not None and mask != "" else [])+[sys.executable,str(SOURCE/'worker.py'),'--task','Walker2d-v5','--arm',arm,'--role',role,'--seed',str(seed),'--out',str(path)]
    if smoke:cmd+=['--smoke']
    if cap is not None:cmd+=['--cap',str(cap)]
    with (R/(tag+'.log')).open('x') as log:
        p=subprocess.Popen(cmd,env=ENV,stdout=log,stderr=subprocess.STDOUT)
    owned[p.pid]=p
    print('admitted',tag,p.pid,mask,flush=True)
    return path,p,mask
def await_pilot(job):
    path,p,_=job
    f=path/'pilot.json'
    while not f.is_file():
        if p.poll() is not None:raise RuntimeError(f'{path.name} exited early {p.returncode}')
        time.sleep(.15)
    r=load(f)
    assert p.poll() is None and r['pid']==p.pid
    return r
def collect(job):
    path,p,_=job
    if p.wait()!=0:raise RuntimeError(f'{path.name} worker exit {p.returncode}')
    comp=load(path/'completed.json')
    assert p.pid==comp['pid']
    assert (path/'checkpoint.pt').is_file()
    assert comp['under_cap']<comp['next_min_cost'] and comp['under_cap']>=0
    trace=rows(path)
    final=one(trace,'heldout')
    assert sum(final['learner_flops'].values())==comp['learner_flops']
    assert final['actor_forward_flops']==final['actor_flops_per_action']*final['actions']
    return comp,trace,final
def once(seed,smoke,MASK):
    jobs={}
    both=zip(('shallow','static_one'),MASK,strict=True)
    for arm,mask in both:jobs[arm]=launch(seed,arm,'pilot',mask,smoke)
    a,b=(await_pilot(jobs[arm]) for arm in ('shallow','static_one'))
    jobs['static_two']=launch(seed,'static_two','pilot',MASK[0],smoke)
    c=await_pilot(jobs['static_two'])
    pilots=dict(zip(D,(a,b,c),strict=True))
    for k,v in pilots.items():
        assert k==v['arm']
        p,q,f=PILOTS[smoke][k]
        assert (v['rounds'],v['adam_steps'],v['learner_flops'])==(p,8*(4*(p-1)+q),f)
        assert v['selection']['actor_forward_flops']==v['selection']['actor_flops_per_action']*v['selection']['actions']
        assert len(keys(v['selection']))==len(set(keys(v['selection'])))==10
    assert all(keys(r['selection'])==keys(a['selection']) for r in pilots.values())
    assert len({one(rows(j[0]),'initial')['unmodified_snapshot_sha256'] for j in jobs.values()})==1
    winner=min(D,key=lambda k:(-pilots[k]['selection']['mean_return'],D[k]))
    score_flops=sum(v['selection']['actor_forward_flops'] for v in pilots.values())
    wasted=sum(v['learner_flops'] for k,v in pilots.items() if k!=winner)
    other=score_flops+wasted
    for k,(p,proc,_) in jobs.items():save(p/'decision.json',dict(pilot_snapshot=pilots[k]['boundary'],**{'continue':k==winner},
                                                           charged_elsewhere=other))
    save(R/f'decision_{seed}.json',dict(seed=seed,smoke=smoke,winner=winner,other_paid_flops=other,
         scores={k:v['selection']['mean_return'] for k,v in pilots.items()}))
    for k,(p,proc,_) in jobs.items():
        if k!=winner:
            assert proc.wait()==0
            d=load(p/'discarded.json');assert d['pid']==proc.pid and d['snapshot']==pilots[k]['boundary']
    w=jobs[winner]
    print('selected_live',seed,winner,w[1].pid,'discarded_and_score_flops',other,flush=True)
    wmask=w[2]; free=next(m for m in MASK if m!=wmask)
    stagger=launch(seed,'staggered','control',free,smoke)
    W,wr,W_e=collect(w)
    S,sr,S_e=collect(stagger)
    shallow=launch(seed,'shallow','control',wmask,smoke)
    A,ar,A_e=collect(shallow)
    resume=one(wr,'continued')
    assert resume['snapshot']==pilots[winner]['boundary'] and resume['pid']==W['pid']==pilots[winner]['pid']
    assert W['charged_elsewhere']==other and W['strategy_flops']==W['learner_flops']+other
    for x in (W,S,A):assert x['strategy_flops']+x['under_cap']==CAP[smoke]
    assert S['charged_elsewhere']==A['charged_elsewhere']==0
    first=1 if smoke else 32
    clean=lambda r:[x for x in r if x['stream'] in ('initial','online') and x['round']<=first]
    assert clean(sr)==clean(ar) and len(clean(ar))==first+1
    assert keys(W_e)==keys(S_e)==keys(A_e) and len(set(keys(W_e)))==10
    assert {k[0] for k in keys(W_e)}.isdisjoint(k[0] for k in keys(a['selection']))
    replayed=False
    if smoke:
        replay=launch(seed,winner,'replay',wmask,True,CAP[True]-other)
        replay_done,replay_rows,replay_end=collect(replay)
        # Pilot evaluation + indefinite pause + reading the selection decision
        # must equal the same deterministic PPO prefix without an eval or pause.
        keep={'initial','online','edit','pilot_boundary','heldout'}
        assert [x for x in wr if x['stream'] in keep]==[x for x in replay_rows if x['stream'] in keep]
        assert W['final_snapshot']==replay_done['final_snapshot']
        assert W_e==replay_end
        replayed=True
    return dict(seed=seed,smoke=smoke,winner=winner,pilots=pilots,selection_actor_flops=score_flops,discarded_learner_flops=wasted,
        budgets={'paid':W,'staggered':S,'shallow':A},heldout={'paid':W_e,'staggered':S_e,'shallow':A_e},
        exact_common_shallow_prefix_round=first,exact_live_uninterrupted_replay=(replayed if smoke else None))
def main():
    global R
    parser = argparse.ArgumentParser(description="Live Walker2d paid selector with paired controls")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--mask", action="append", help="Optional taskset mask; supply exactly two distinct masks")
    args = parser.parse_args()
    masks = tuple(args.mask or (None, ""))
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
        print("Verified Walker2d pilot continuation and paired controls.")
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
