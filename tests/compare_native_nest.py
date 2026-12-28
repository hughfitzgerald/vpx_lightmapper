import ast, sys, random, time, copy, types, subprocess, logging
import numpy as np
import os; REPO=os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'addons', 'vpx_lightmapper')
sys.path.insert(0, REPO)
import vlm_nest_native

def load_fn(src):
    tree=ast.parse(src)
    fns={n.name:n for n in tree.body if isinstance(n, ast.FunctionDef)}
    mod=ast.Module(body=[fns['round_for_mimpaps'], fns['perform_nesting']], type_ignores=[])
    ns={'logger':logging.getLogger('x'), 'NestMap':lambda *a:a, 'vlm_nest_native':vlm_nest_native}
    exec(compile(mod,'vlm_nest','exec'), ns)
    return ns['perform_nesting']
orig=load_fn(subprocess.check_output(['git','-C',REPO,'show','HEAD:addons/vpx_lightmapper/vlm_nest.py'],text=True))
newsrc=open(REPO+'/vlm_nest.py').read().replace('from . import vlm_nest_native','import vlm_nest_native')
new=load_fn(newsrc)

class Obj: name='obj'
class BM:
    class loops:
        class layers: uv={'n':None}
def masks_of(m):
    h,w=m.shape  # m[y,x]
    def spans(line):
        out=[];ymin=-1
        for i,v in enumerate(line):
            if v:
                if ymin==-1: ymin=i
            elif ymin!=-1: out.append((ymin,i-1,i-ymin)); ymin=-1
        if ymin!=-1: out.append((ymin,len(line)-1,len(line)-ymin))
        return out
    hor=[spans(m[:,x]) for x in range(w)]; ver=[spans(m[y,:]) for y in range(h)]
    return [hor, list(reversed(ver)), list(reversed(hor)), ver], int(m.sum())
def make_islands(rng, n, maxs):
    isl=[]
    for _ in range(n):
        w=rng.integers(1,maxs); h=rng.integers(1,maxs)
        yy,xx=np.mgrid[0:h,0:w]
        kind=rng.integers(0,4)
        if kind==0: m=np.ones((h,w),bool)
        elif kind==1: m=((xx-w/2)/(w/2+.01))**2+((yy-h/2)/(h/2+.01))**2<=1
        elif kind==2: m=rng.random((h,w))<0.6
        else: m=(xx*h>=yy*w)|(rng.random((h,w))<.05)
        if not m.any(): m[0,0]=True
        masks,pc=masks_of(m)
        isl.append(dict(masks=masks,pixcount=pc,source=(Obj(),BM()),faces=[],min_i=(0,0),max_i=(w,h),src_w=w,src_h=h))
    return isl
def run(fn, isl, *a):
    isl=copy.deepcopy(isl); t=time.perf_counter(); r=fn(isl,'n',*a); return r,[i.get('place') for i in isl],time.perf_counter()-t
ok=True
for seed in range(int(sys.argv[1])):
    rng=np.random.default_rng(seed)
    tex=int(rng.choice([64,128,256])); tw=tex; th=int(rng.choice([tex,tex//2,tex*2]))
    isl=make_islands(rng,int(rng.integers(5,120)),max(2,int(min(tw,th)*rng.choice([.1,.3,.6]))))
    single=bool(rng.integers(0,2))
    ro,po,to=run(orig,isl,tw,th,2,single); rn,pn,tn=run(new,isl,tw,th,2,single)
    same = po==pn and ro[2]==rn[2] and ro[3]==rn[3]
    if not same: ok=False; print('MISMATCH seed',seed)
print('all identical' if ok else 'FAIL')
