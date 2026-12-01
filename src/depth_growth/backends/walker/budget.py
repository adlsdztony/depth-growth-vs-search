"""Native dense matmuls: full 2,048-row collect, 1..4 native PPO repeats."""
MAIN_CAP=2_190_164_885_504
SMOKE_CAP=180_000_000_000
CAP={False:MAIN_CAP,True:SMOKE_CAP}
D={'shallow':0,'static_one':1,'static_two':2}
PRE=867_172_352
EPOCH=1_703_936_000
EXTRA_F=67_108_864
PILOTS={False:{
    'shallow':(36,4,276_584_988_672),'static_one':(33,1,276_610_154_496),
    'static_two':(30,1,276_512_636_928)},
    True:{'shallow':(6,1,40_985_690_112),'static_one':(5,3,40_871_395_328),
    'static_two':(5,1,40_818_966_528)}}
def cost(d,repeats):
    assert 0<=d<=2 and 1<=repeats<=4
    return PRE+d*EXTRA_F+repeats*(EPOCH+d*3*EXTRA_F)
def choose_repeats(d,remaining):
    return next((n for n in range(4,0,-1) if cost(d,n)<=remaining),0)
def predicted(depth,n,r):return (n-1)*cost(depth,4)+cost(depth,r)
for smoke,spec in PILOTS.items():
    cl=[]
    for arm,(n,r,f) in spec.items():
        assert f==predicted(D[arm],n,r)
        cl.append(f)
    assert (max(cl)-min(cl))/max(cl)<(.005 if smoke else .0004)
    assert sum(cl)+30*1_000*208_384+cost(2,1)<CAP[smoke]
