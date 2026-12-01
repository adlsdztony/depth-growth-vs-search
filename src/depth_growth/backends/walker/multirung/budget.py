"""Native dense matmuls: full 2,048-row collect, 1..4 native PPO repeats."""
MAIN_CAP=2_190_164_885_504
SMOKE_CAP=180_000_000_000
CAP={False:MAIN_CAP,True:SMOKE_CAP}
D={'shallow':0,'static_one':1,'static_two':2}
PRE=867_172_352
EPOCH=1_703_936_000
EXTRA_F=67_108_864
def cost(d,repeats):
    assert 0<=d<=2 and 1<=repeats<=4
    return PRE+d*EXTRA_F+repeats*(EPOCH+d*3*EXTRA_F)
def choose_repeats(d,remaining):
    return next((n for n in range(4,0,-1) if cost(d,n)<=remaining),0)
def predicted(depth,n,r):return (n-1)*cost(depth,4)+cost(depth,r)

# (absolute PPO round, whole repeats in boundary round, cumulative learner matmuls)
RUNGS={
 False:dict(zip(D,[
   ((19,1,140863602688),(37,2,275748225024)),
   ((17,2,141630111744),(33,3,276610154496)),
   ((15,4,141416202240),(30,1,276512636928))])),
 True:dict(zip(D,[
   ((3,2,19640877056),(6,3,40985690112)),
   ((3,1,19950206976),(6,1,39900413952)),
   ((2,4,18855493632),(5,1,40818966528))]))}
for smoke,spec in RUNGS.items():
    for arm,rungs in spec.items():
        r0=f0=0
        for r,q,f in rungs:
            assert r>r0 and f-f0==predicted(D[arm],r-r0,q)
            r0,f0=r,f
    for i in range(2):
        fs=[rungs[i][2] for rungs in spec.values()]
        assert (max(fs)-min(fs))/max(fs) < (.06 if smoke else .006)
