"""One paid architecture/timing search and fresh deployment allocation."""
import argparse
import datetime as dt
import json
import os
from pathlib import Path
import resource
import signal
import subprocess
import time


def utc():return dt.datetime.now(dt.timezone.utc).isoformat()


def atomic(path,data):
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n');tmp.replace(path)


def group_live(pgid):
    # Zombies have no live simulator/CUDA resources and cannot be killed.
    live=[]
    for path in Path('/proc').iterdir():
        if not path.name.isdigit():continue
        try:
            text=(path/'stat').read_text();fields=text[text.rfind(')')+2:].split()
            if int(fields[2])==pgid and fields[0]!='Z':live.append(int(path.name))
        except (OSError,ValueError,IndexError):pass
    return live


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--campaign',required=True);parser.add_argument('--config',required=True)
    parser.add_argument('--uuid',required=True);parser.add_argument('--allocation-start-ns',type=int,required=True);parser.add_argument('--deadline-ns',type=int,required=True)
    args=parser.parse_args();root=Path(args.campaign).resolve();cfg=json.loads(Path(args.config).read_text())
    assert not (root/'manifest.json').exists()
    assert args.deadline_ns-args.allocation_start_ns==3600*10**9
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==args.uuid
    assert len(os.sched_getaffinity(0))==12
    folder=root/'families'/cfg['family_id']
    recovery_path=root/'configs/zero_step_recovery.json'
    recovery=json.loads(recovery_path.read_text()) if recovery_path.exists() else {}
    prior=next((r for r in recovery.get('rows',[]) if r['family_id']==cfg['family_id']),None)
    if prior:
        assert prior['allocation_start_ns']==args.allocation_start_ns and prior['deadline_ns']==args.deadline_ns
        previous=json.loads((folder/'state.json').read_text());assert not previous['children'] and previous['status']=='failed'
        assert not (folder/'runs').exists()
    else:folder.mkdir(exist_ok=False)
    state=dict(**cfg,status='running',uuid=args.uuid,pid=os.getpid(),pgid=os.getpgrp(),started_utc=utc(),
               allocation_start_ns=args.allocation_start_ns,deadline_ns=args.deadline_ns,allocated_s=3600,
               cpu_affinity=sorted(os.sched_getaffinity(0)),workers=[],children=[],selection=None,endpoint_available=False,
               prior_attempt_cpu_s=prior.get('prior_attempt_cpu_s',0) if prior else 0,
               prior_zero_step_attempt=prior,clock_reset=False)
    stopped=[False];active=[None]
    for signum in [signal.SIGTERM,signal.SIGINT]:signal.signal(signum,lambda a,b:stopped.__setitem__(0,True))
    def save():
        state['updated_utc']=utc();state['elapsed_s']=(time.monotonic_ns()-args.allocation_start_ns)/1e9
        own=resource.getrusage(resource.RUSAGE_SELF);children=resource.getrusage(resource.RUSAGE_CHILDREN)
        state.update(parent_cpu_s=own.ru_utime+own.ru_stime,reaped_children_cpu_s=children.ru_utime+children.ru_stime,
                     total_cpu_s=own.ru_utime+own.ru_stime+children.ru_utime+children.ru_stime+state['prior_attempt_cpu_s'],
                     cpu_coverage='supervisor self plus reaped child/descendant CPU plus recorded prior zero-step supervisor CPU; do not add worker totals again')
        atomic(folder/'state.json',state)
    def kill_group(p):
        if group_live(p.pid):
            try:os.killpg(p.pid,signal.SIGKILL)
            except ProcessLookupError:pass
        try:p.wait(timeout=2)
        except subprocess.TimeoutExpired:pass
    def run_child(config,seconds=None):
        rel='families/'+cfg['family_id']+'/configs/'+config['run_id']+'.json'
        path=root/rel;path.parent.mkdir(exist_ok=True);atomic(path,config)
        run=root/config['output_relative'];run.mkdir(parents=True,exist_ok=False)
        start=time.monotonic_ns();deadline=min(args.deadline_ns-2*10**9,start+int(seconds*1e9)) if seconds is not None else args.deadline_ns-2*10**9
        row=dict(run_id=config['run_id'],role=config['phase'],config=rel,allocation_start_ns=start,deadline_ns=deadline,
                 status='running',endpoint_eligible=False)
        command=[str(root/'.venv/bin/python'),str(Path(__file__).resolve().parent/'worker.py'),'--campaign',str(root),'--config',str(path),'--uuid',args.uuid,
                 '--allocation-start-ns',str(start),'--deadline-ns',str(deadline)]
        handle=(run/'stdout.log').open('w');p=subprocess.Popen(command,cwd=root,env=os.environ.copy(),stdout=handle,stderr=subprocess.STDOUT,start_new_session=True)
        active[0]=p;row.update(pid=p.pid,pgid=p.pid,command=command);state['children'].append(row);state['workers']=[dict(pid=p.pid,pgid=p.pid,run_id=config['run_id'])];save()
        termination=False;affinity_checks=0;affinity_violations=[];next_affinity_check=0
        try:
            while p.poll() is None:
                now=time.monotonic_ns()
                if now>=next_affinity_check:
                    allowed=set(state['cpu_affinity'])
                    for pid in group_live(p.pid):
                        try:
                            actual=set(os.sched_getaffinity(pid));affinity_checks+=1
                            if not actual<=allowed:affinity_violations.append(dict(pid=pid,actual=sorted(actual)))
                        except ProcessLookupError:pass
                    next_affinity_check=now+10*10**9
                    if affinity_violations:kill_group(p);termination=True
                if stopped[0] or now>=deadline-5*10**9:
                    if not termination:
                        try:os.killpg(p.pid,signal.SIGTERM)
                        except ProcessLookupError:pass
                        termination=True
                    if stopped[0] or now>=deadline-10**9:kill_group(p)
                if p.poll() is None:time.sleep(.2)
            exit_ns=time.monotonic_ns();left=group_live(p.pid)
            if left:kill_group(p)
            cleanup_ns=time.monotonic_ns();remaining=group_live(p.pid)
            saved=json.loads((run/'state.json').read_text()) if (run/'state.json').exists() else {}
            eligible=(p.returncode==0 and not termination and not left and not remaining and exit_ns<=deadline and cleanup_ns<=deadline
                      and saved.get('final_endpoint_available') is True and saved.get('status')=='completed')
            row.update(status=saved.get('status','failed'),exit_code=p.returncode,exit_ns=exit_ns,descendant_cleanup_ns=cleanup_ns,
                       lingering_descendants_at_exit=left,remaining_descendants=remaining,watchdog_stop=termination,
                       actual_elapsed_s=(cleanup_ns-start)/1e9,deadline_overrun_s=max(0,(cleanup_ns-deadline)/1e9),
                       descendant_affinity_checks=affinity_checks,descendant_affinity_violations=affinity_violations,
                       endpoint_eligible=eligible,final_success=saved.get('final_success') if eligible else None)
            return row
        finally:
            if p.poll() is None or group_live(p.pid):kill_group(p)
            handle.close();active[0]=None;state['workers']=[];save()
    try:
        common=dict(benchmark_seed=0,learning_rate=.0003,author_config='configs/learner.yaml',cpu_cores=12,fixed_initialization='identity')
        candidates=cfg['candidates'];assert len(candidates)==3
        for index,candidate in enumerate(candidates):
            if stopped[0]:break
            ident=cfg['family_id']+f'_hpo{index+1}'
            child=dict(common,**candidate,run_id=ident,phase='development',seed=cfg['dev_seed'],
                       assessment_goals_per_task=20,final_assessment_reserve_s=90,cleanup_reserve_s=20,
                       output_relative='families/'+cfg['family_id']+'/runs/'+ident)
            run_child(child,400)
        valid=[r for r in state['children'] if r['role']=='development' and r['endpoint_eligible']]
        if valid:
            best=max(r['final_success'] for r in valid);near=[r for r in valid if r['final_success']>=best-.01-1e-12]
            # Candidate order is shallow-to-deep or early-to-late.
            chosen=min(near,key=lambda r:r['run_id']) if cfg['arm']=='fixed_search' else max(near,key=lambda r:r['run_id'])
            selected=json.loads((root/chosen['config']).read_text())
            state['selection']=dict(fallback=False,run_id=chosen['run_id'],score=chosen['final_success'],best_score=best,
                                    within_best_margin=.01,valid_hpo_runs=[r['run_id'] for r in valid])
        else:
            selected=dict(common,**cfg['fallback']);state['selection']=dict(fallback=True,reason='No on-time complete HPO endpoint',prior_default=cfg['fallback'])
        state['selection_completed_ns']=time.monotonic_ns();save()
        if not stopped[0] and time.monotonic_ns()+300*10**9<args.deadline_ns:
            ident=cfg['family_id']+'_deployment'
            deployment=dict(**{k:v for k,v in selected.items() if k in ['method','variant','initial_depth','growth_fractions','fixed_initialization']},
                            **{k:v for k,v in common.items() if k!='fixed_initialization'},run_id=ident,phase='fresh',seed=cfg['deploy_seed'],
                            assessment_goals_per_task=50,final_assessment_reserve_s=210,cleanup_reserve_s=20,
                            output_relative='families/'+cfg['family_id']+'/runs/'+ident)
            deployed=run_child(deployment)
            state['endpoint_available']=deployed['endpoint_eligible'];state['final_success']=deployed['final_success']
        state['work_completed_ns']=time.monotonic_ns()
        state['unused_reserved_tail_s']=max(0,(args.deadline_ns-state['work_completed_ns'])/1e9)
        state['status']='holding_unused_allocation';save()
        # This resource bundle is not reassigned to another method/family early.
        while not stopped[0] and time.monotonic_ns()<args.deadline_ns-2*10**9:time.sleep(min(1,max(0,(args.deadline_ns-2*10**9-time.monotonic_ns())/1e9)))
        state['status']='completed' if state['endpoint_available'] and not stopped[0] else 'incomplete'
    except BaseException as error:
        state.update(status='failed',failure=repr(error));raise
    finally:
        if active[0] is not None:kill_group(active[0])
        state['workers']=[];state['actual_cleanup_end_ns']=time.monotonic_ns();state['ended_utc']=utc();save()


if __name__=='__main__':main()
