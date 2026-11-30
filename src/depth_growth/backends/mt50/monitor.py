"""Read-only samples of the two authorized GPUs; no foreign command lines saved."""
import argparse
import datetime as dt
import json
from pathlib import Path
import signal
import subprocess
import time


def main():
    p=argparse.ArgumentParser();p.add_argument('--campaign',required=True);args=p.parse_args();root=Path(args.campaign).resolve()
    status=json.loads((root/'status.json').read_text());allowed=set(status['verified_gpu_uuids'])
    cutoff=dt.datetime.fromisoformat(status['training_cutoff_utc']).timestamp();stopped=[False]
    for signum in [signal.SIGTERM,signal.SIGINT]:signal.signal(signum,lambda a,b:stopped.__setitem__(0,True))
    out=root/'environment/hardware_samples.jsonl'
    while not stopped[0] and time.time()<cutoff:
        value=dict(utc=dt.datetime.now(dt.timezone.utc).isoformat(),interval_seconds=30,scope='Only authorized GPU UUIDs; process classification reads cmdline transiently and stores counts only.')
        try:
            rows=subprocess.check_output(['nvidia-smi','-i',','.join(sorted(allowed)),'--query-gpu=uuid,utilization.gpu,memory.used,power.draw','--format=csv,noheader,nounits'],text=True)
            contexts=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader,nounits'],text=True)
            value['gpus']=[]
            for line in rows.splitlines():
                fields=[s.strip() for s in line.split(',')];assert fields[0] in allowed
                value['gpus'].append(dict(uuid=fields[0],utilization_percent=fields[1],memory_used_MiB=fields[2],power_W=fields[3]))
            own=foreign=unknown=0
            for line in contexts.splitlines():
                fields=[s.strip() for s in line.split(',')]
                if len(fields)!=2 or fields[0] not in allowed:continue
                try:cmd=(Path('/proc')/fields[1]/'cmdline').read_bytes()
                except OSError:unknown+=1;continue
                if str(root).encode() in cmd:own+=1
                else:foreign+=1
            value.update(own_compute_contexts=own,foreign_compute_contexts=foreign,unclassified_contexts=unknown)
        except BaseException as error:value['sample_error']=repr(error)
        with out.open('a') as f:f.write(json.dumps(value)+'\n')
        end=min(cutoff,time.time()+30)
        while not stopped[0] and time.time()<end:time.sleep(min(1,max(0,end-time.time())))


if __name__=='__main__':main()
