import subprocess
from pathlib import Path
GIB = 1024**2
EMERGENCY = 16*GIB

def admission_floor(measured_peak_kib):
    # Used only to admit another pilot. Scale with observed live process
    # footprints, allowing for unsampled peaks and selection/winner rebuild.
    return EMERGENCY + max(16*GIB, (3*measured_peak_kib+1)//2 + 4*GIB)

def emergency(available, pressure_age_seconds):
    return available < EMERGENCY or pressure_age_seconds >= 90

def tree_pss(root):
    family = {}
    for row in subprocess.check_output(['ps','-u',str(Path('/proc/self').stat().st_uid),'-o','pid=,ppid='],text=True).splitlines():
        pid, ppid = map(int,row.split())
        family.setdefault(ppid,[]).append(pid)
    todo=[root]
    total=0
    while todo:
        pid=todo.pop()
        todo.extend(family.get(pid, ()))
        try:
            rows=Path(f'/proc/{pid}/smaps_rollup').read_text().splitlines()
            total+=next(int(x.split()[1]) for x in rows if x.startswith('Pss:'))
        except (OSError, StopIteration):
            continue
    return total
