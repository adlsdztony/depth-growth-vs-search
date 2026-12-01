"""Portable controller for the sealed MT50 equal-FLOP depth-2/3/5 selector."""
import argparse
import itertools,json,os,shutil,signal,subprocess,sys,time
from pathlib import Path
from memory_guard import admission_floor, emergency, tree_pss

SOURCE=Path(__file__).resolve().parent
SHARED=SOURCE.parent
sys.path.insert(1,str(SHARED))
PIN='a764969079a05f4ce414fca538f58924052478f6'
DEPTHS=(2,3,5)

from fixed_depth_budget import CAP
from pilot_handoff import decide_equal_menu
from equal_pilot_plan import allocate, PILOT_CAP
def stop(*unused):
 for p,_ in active:
  if p.poll() is None:
   try: os.killpg(p.pid,signal.SIGTERM)
   except ProcessLookupError: pass
 raise SystemExit(130)
def write(p,data):
 q=p.with_suffix('.tmp');q.write_text(json.dumps(data,indent=2)+'\n');q.replace(p)
def devices():
 m=dict((line.split(':')[0],int(line.split()[1])) for line in Path('/proc/meminfo').read_text().splitlines() if line.startswith(('MemAvailable:','SwapTotal:')))
 assert m['MemAvailable']>=admission_floor(0) and m['SwapTotal']==0, m
 assert float(Path('/proc/pressure/memory').read_text().splitlines()[0].split()[1].split('=')[1])<1
 fmt=['--format=csv,noheader,nounits']
 rows=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,memory.free,utilization.gpu']+fmt,text=True)
 proc=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid,used_gpu_memory']+fmt,text=True)
 contexts={}
 for l in proc.splitlines():
  process_uuid,pid,mem=map(str.strip,l.split(','))
  contexts.setdefault(process_uuid,[]).append((int(pid),int(mem)))
 # Persistent sub-256 MiB allocations are tolerated only on otherwise idle cards.
 time.sleep(2)
 second=subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.used,utilization.gpu']+fmt,text=True)
 confirm={int(i):(int(m),int(u)) for i,m,u in (l.split(',') for l in second.splitlines())}
 out={}
 for row in rows.splitlines():
  i,uid,free,load=map(str.strip,row.split(','))
  if uid in GPU:
   assert int(free)>46000 and int(load)==0 and confirm[int(i)][0]<400 and confirm[int(i)][1]==0 and all(m<=256 for _,m in contexts.get(uid,[])), ('GPU not free:',row)
   out[uid]=uid
 assert set(out)==set(GPU)
 return out
def read(arm,seed):
 f=R/'runs'/f'{mode}_{arm}_{seed}'/'state.json'
 return json.loads(f.read_text()) if f.exists() else {}
def check_search(rows, selection):
 assert selection is not None
 for row in rows:
  depth=int(row['arm'][-1]); win=depth==selection['winner']
  d=R/'runs'/f"{mode}_{row['arm']}_{seed}"
  state=json.loads((d/'state.json').read_text())
  assert row['code']==0 and not state.get('failure') and not state.get('cleanup_errors') and state['deadline_overrun_s']==0, row
  assert state['depth']==depth and not state['accepted_grow']
  assert len(state['released_selection_workers'])==10
  assert bool(state.get('assessment_recreated_once'))==win
  history=[json.loads(l) for l in (d/'learning_curve.jsonl').read_text().splitlines()]
  assert {r['stream'] for r in history}=={'online_train','monitor_eval'}
  assert all(len(r['per_task_success'])==50 for r in history)
  assert state['monitor_steps']==50*goals*500
  assert state['search_decision']==json.loads((d/'pilot_decision.json').read_text())
  pilot=json.loads((d/'paid_pilot.json').read_text())
  plan=allocate(depth,pilot_cap)
  assert (pilot['training_steps'],pilot['adam_steps'],pilot['learner_flops'])==(plan.steps,plan.adam,plan.flops)
  timings=[json.loads(s) for s in (d/'metrics.jsonl').read_text().splitlines()]
  assert tuple(x['ppo_epochs'] for x in timings[:len(plan.repeats)])==plan.repeats
  if not win:
   assert len(timings)==len(plan.repeats)
   assert state['status']=='search_discarded' and not state['final_endpoint_available']
   assert not (d/'evaluations.jsonl').exists()
   assert state['learner_matmul_flops']==pilot['learner_flops']
   continue
  assert state['status']=='completed' and state['training_stop_reason']=='learner_matmul_cap' and state['final_endpoint_available']
  assert state['training_steps']==selection['workers'][depth]['expected_training_steps']>pilot['training_steps']
  assert state['actual_adam_steps']==selection['workers'][depth]['expected_adam_steps']>pilot['adam_steps']
  remaining=global_cap-sum(r['pilot_learner_flops'] for r in selection['workers'].values())-selection['selection_actor_flops']
  assert tuple(x['ppo_epochs'] for x in timings[len(plan.repeats):])==allocate(depth,remaining).repeats
  other_training=sum(x['pilot_learner_flops'] for other,x in selection['workers'].items() if other!=depth)
  assert state['learner_matmul_flops']+other_training+selection['selection_actor_flops']==selection['expected_combined_flops']<=global_cap
  ep=json.loads((d/'evaluations.jsonl').read_text())['episodes']
  key=lambda e:(e['task_name'],e['goal_index'],e['reset_rng_hash'])
  assert len({key(e) for e in ep})==len(ep)==(50 if mode=='smoke' else 1000)
  assert not ({key(e) for e in ep} & {key(e) for e in pilot['episodes']})
 write(R/f'search_verified_{mode}.json',dict(selection=selection, rows=rows, status='verified', global_cap=global_cap))
def launch():
 global pressure_since, search
 assert not (R/f'progress_{mode}.json').exists(), 'Do not reuse a run directory'
 history=[]
 peak_pss={}
 pressure_since=None
 for wave,panel in enumerate(schedule):
  g=devices()
  write(R/'status.json',dict(verified_gpu_uuids=list(g.values())))
  for i,(arm,seed) in enumerate(panel):
   if i:
    prior=R/'runs'/f'{mode}_{panel[i-1][0]}_{seed}'/'paid_pilot.json'
    until=min(d for _,d in active)/1e9-900
    stable=0
    gpu=GPU[i]
    while time.monotonic()<until:
     if any(p.poll() is not None for p,_ in active):stop()
     now=time.monotonic()
     m=dict((line.split(':')[0],int(line.split()[1])) for line in Path('/proc/meminfo').read_text().splitlines() if line.startswith(('MemAvailable:','SwapTotal:')))
     pressure=float(Path('/proc/pressure/memory').read_text().splitlines()[0].split()[1].split('=')[1])
     pressure_since=(pressure_since or now) if pressure>=2 and m["MemAvailable"]<24*1024**2 else None
     if emergency(m['MemAvailable'],now-pressure_since if pressure_since is not None else 0):
      print('Emergency memory stop during admission',m,pressure,flush=True);stop()
     for p,_ in active:
      peak_pss[p.pid]=max(peak_pss.get(p.pid,0),tree_pss(p.pid))
     floor=admission_floor(max(peak_pss.values(),default=0))
     gpu_ready=False
     if prior.is_file() and m['MemAvailable']>=floor and pressure<1:
      free,load=map(int,subprocess.check_output(['nvidia-smi','-i',str(gpu),'--query-gpu=memory.free,utilization.gpu','--format=csv,noheader,nounits'],text=True).strip().split(','))
      contexts=subprocess.check_output(['nvidia-smi','-i',str(gpu),'--query-compute-apps=pid,used_gpu_memory','--format=csv,noheader,nounits'],text=True)
      gpu_ready=free>41000 and load<=5 and not any(int(m)>256 and int(pid) not in {p.pid for p,_ in active} for pid,m in (row.split(',') for row in contexts.splitlines()))
     stable=stable+1 if gpu_ready else 0
     write(R/f'admission_{mode}.json',dict(next_arm=arm,prior_sealed=prior.is_file(),
       available_kib=m['MemAvailable'],pressure_avg10=pressure,admission_floor_kib=floor,
       measured_worker_peak_pss_kib=peak_pss,gpu_ready=gpu_ready,stable_samples=stable,
       live=[dict(arm=a,pid=p.pid,training_steps=read(a,seed).get('training_steps')) for (a,_),(p,_) in zip(panel,active)]))
     if stable>=3:break
     time.sleep(8)
    else:
     print('No safe additional admission before emergency allocation deadline',flush=True);stop()
   run=f'{mode}_{arm}_{seed}'; smoke=mode=='smoke'
   c=dict(phase='smoke' if smoke else 'fresh',method='fixed',
     variant=arm,run_id=run,arm=arm,role='integration' if smoke else 'budgeted_depth_selection',
     seed=seed,benchmark_seed=0,initial_depth=int(arm[-1]),pilot_matmul_cap=pilot_cap,
     fixed_initialization='identity',growth_fractions=[],
     author_config='configs/learner.yaml',learning_rate=.0003,cpu_cores=len(CORES[i]),
     max_rounds=32,edit_rule='fixed',force_smoke_edit=False,
     learner_matmul_cap=global_cap,eval_interval=4,monitor_goals_per_task=goals,
     monitor_upper_s=90,assessment_goals_per_task=1 if smoke else 20,
     final_assessment_reserve_s=120 if smoke else 750,cleanup_reserve_s=45,
     initial_quantum_upper_s=210,allocation_s=allocation_s)
   config=R/'configs'/f'{run}.json';write(config,c)
   st=time.monotonic_ns();deadline=st+c['allocation_s']*10**9
   env=dict(os.environ,CUDA_VISIBLE_DEVICES=g[GPU[i]],CUDA_DEVICE_ORDER='PCI_BUS_ID',
     OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',MKL_NUM_THREADS='2',
     MUJOCO_GL='disable',PYTHONNOUSERSITE='1',PYTHONPATH=str(SHARED),PYTHONDONTWRITEBYTECODE='1',MPLCONFIGDIR=str(R/'mpl'),)
   cmd=['taskset','-c',','.join(map(str,CORES[i])),sys.executable,str(SOURCE/'reference_worker.py'),
        '--campaign',str(R),'--config',str(config),'--uuid',g[GPU[i]],
        '--allocation-start-ns',str(st),'--deadline-ns',str(deadline)]
   f=(R/'logs'/f'{run}.log').open('x')
   p=subprocess.Popen(cmd,cwd=R,env=env,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
   active.append((p,deadline));f.close()
   print(run,p.pid,'GPU',GPU[i],flush=True)
  while True:
   now=time.monotonic()
   available=next(int(x.split()[1]) for x in Path('/proc/meminfo').read_text().splitlines() if x.startswith('MemAvailable:'))
   pressure=float(Path('/proc/pressure/memory').read_text().splitlines()[0].split()[1].split('=')[1])
   if pressure>=2 and available<24*1024**2:pressure_since=pressure_since or now
   else:pressure_since=None
   if emergency(available,now-pressure_since if pressure_since is not None else 0):
    print('host RAM protection stopped only the paid pilots',available,pressure,flush=True);stop()
   now=time.monotonic_ns()
   for p,e in active:
    if p.poll() is None and now>=e:
     try: os.killpg(p.pid,signal.SIGKILL if now>e+15*10**9 else signal.SIGTERM)
     except ProcessLookupError: pass
   if search is None:
    dirs=[R/'runs'/f'{mode}_{a}_{t}' for a,t in panel]
    if any(p.poll() is not None for p,_ in active):
     stop()
    if all((d/'paid_pilot.json').is_file() for d in dirs):
     try:
      search=decide_equal_menu(dirs, seed, depths=depths, pilot_cap=pilot_cap, goals_per_task=goals, cap=global_cap, coverage=coverage)
      write(R/f'search_selection_{mode}.json',search)
     except Exception:
      for p,_ in active:
       if p.poll() is None:
        try: os.killpg(p.pid,signal.SIGTERM)
        except ProcessLookupError: pass
      raise
   keys=('status','failure','training_steps','training_success','hard_training_success','depth','final_success','final_endpoint_available')
   rows=[{k:s.get(k) for k in keys}|dict(arm=a,seed=t,pid=p.pid,code=p.poll())
      for (p,_),(a,t) in zip(active,panel) for s in [read(a,t)]]
   write(R/f'progress_{mode}.json',dict(mode=mode,wave=wave,active=rows,finished=history))
   if all(p.poll() is not None for p,_ in active):break
   time.sleep(8)
  history.extend(rows);active.clear()
  print('all paid selector workers completed',flush=True)
  check_search(rows,search)
 write(R/f'progress_{mode}.json',dict(mode=mode,status='finished',active=[],finished=history))

def mask_ids(value):
 try:
  ids=tuple(int(x) for x in value.split(','))
 except ValueError as e:
  raise argparse.ArgumentTypeError('use comma-separated CPU IDs') from e
 if len(ids) not in (6,12) or len(set(ids))!=len(ids) or min(ids)<0:
  raise argparse.ArgumentTypeError('each mask needs six or twelve distinct nonnegative CPU IDs')
 return ids

def main():
 global R, uuid, GPU, CORES, mode, seed, depths, schedule
 global global_cap, pilot_cap, goals, coverage, search, active, peak_pss, pressure_since, allocation_s
 q=argparse.ArgumentParser(description=__doc__)
 q.add_argument('--out',required=True,type=Path)
 q.add_argument('--author',required=True,type=Path)
 q.add_argument('--uuid',required=True)
 q.add_argument('--mask',action='append',type=mask_ids,required=True,
                help='three disjoint masks of 6 or 12 reserved CPU IDs; one mask per pilot')
 q.add_argument('--seed',type=int,required=True)
 q.add_argument('--wall-hours',type=float)
 q.add_argument('--smoke',action='store_true')
 q.add_argument('--qualification',type=Path,help='a prior search_verified_smoke.json; required for full training')
 a=q.parse_args()
 if not hasattr(os,'sched_getaffinity') or not shutil.which('taskset') or not shutil.which('nvidia-smi'):
  q.error('native MT50 paid search requires Linux taskset and CUDA/nvidia-smi')
 if not a.uuid.startswith('GPU-'):
  q.error('supply a reserved NVIDIA GPU UUID')
 available=os.sched_getaffinity(0)
 assigned=list(itertools.chain.from_iterable(a.mask))
 if len(a.mask)!=3 or len(set(assigned))!=len(assigned) or not set(assigned)<=available:
  q.error('supply three disjoint masks using allowed CPU IDs')
 probe=subprocess.run(['nvidia-smi','-i',a.uuid,'--query-gpu=uuid','--format=csv,noheader'],capture_output=True,text=True)
 if probe.returncode or probe.stdout.strip()!=a.uuid:
  q.error('the requested GPU UUID is not available')
 author=a.author.resolve()
 provenance=author/'source_provenance_complete.json'
 if not provenance.is_file() or json.loads(provenance.read_text()).get('commit')!=PIN:
  q.error('the sealed TOPPO checkout and complete commit manifest are required')
 if not a.smoke:
  if not a.qualification or not a.qualification.is_file():
   q.error('for full training first qualify this runtime with --smoke, then pass its search_verified_smoke.json')
  qualification=json.loads(a.qualification.read_text())
  if qualification.get('status')!='verified' or qualification.get('global_cap')!=193_000_000_000_000:
   q.error('the qualification is not a successful paid-search smoke')
  if any(r.get('seed')==a.seed for r in qualification.get('rows', [])):
   q.error('use a fresh training seed, distinct from the smoke')
 wall_hours=a.wall_hours if a.wall_hours is not None else (1 if a.smoke else 24)
 if not 1<=wall_hours<=168:
  q.error('wall-clock safety allocation must be between one and 168 hours')
 allocation_s=int(wall_hours*3600)
 R=a.out.resolve()
 uuid=a.uuid
 GPU=[uuid]*3
 CORES=a.mask
 mode='smoke' if a.smoke else 'screen'
 seed=a.seed
 depths=DEPTHS
 schedule=[[(f'fixed{d}',seed) for d in depths]]
 global_cap=193_000_000_000_000 if a.smoke else CAP
 pilot_cap, goals, coverage=(40_000_000_000_000,1,0.9) if a.smoke else (PILOT_CAP,5,0.997)
 search=None
 active=[]
 R.mkdir(parents=True,exist_ok=False)
 for name in ('configs','logs','runs'):
  (R/name).mkdir()
 (R/'reference').mkdir()
 (R/'reference/TOPPO_author').symlink_to(author,target_is_directory=True)
 shutil.copy2(SHARED/'learner.yaml',R/'configs/learner.yaml')
 signal.signal(signal.SIGTERM,stop)
 signal.signal(signal.SIGINT,stop)
 try:
  launch()
 finally:
  for process,_ in active:
   if process.poll() is None:
    try: os.killpg(process.pid,signal.SIGTERM)
    except ProcessLookupError: pass
  for process,_ in active:
   try: process.wait(timeout=30)
   except subprocess.TimeoutExpired:
    try: os.killpg(process.pid,signal.SIGKILL)
    except ProcessLookupError: pass
    process.wait()

if __name__=='__main__':
 main()
