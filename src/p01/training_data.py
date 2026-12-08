"""Read-only S3 inputs and reproducible S4 numerical training cache."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','VECLIB_MAXIMUM_THREADS','MKL_NUM_THREADS'):
    os.environ[k]='1'
os.environ['PYTHONDONTWRITEBYTECODE']='1'
import csv, hashlib, json, sys, time
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
import numpy as np
from .runtime import ROOT,WORK,verify_inputs
HERE=Path(__file__).resolve().parent
RED=WORK;BASE=WORK;RUN=WORK/'S4a_model'
S3=WORK/'S3b_dataset';P=ROOT/'data';CACHE=RUN/'cache'
ZONES=sorted(['FI','DE-LU','FR','NL','DK1','SE4'])
N=52608

def stamp(): return datetime.now(ZoneInfo('Europe/Helsinki')).isoformat()
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(2**20),b''): h.update(b)
    return h.hexdigest()
def dump(p,v):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    q=p.with_suffix(p.suffix+'.tmp');q.write_text(json.dumps(v,indent=2,allow_nan=False,default=lambda x:x.item() if isinstance(x,np.generic) else str(x))+'\n');q.replace(p)
def verify_methods():
    verify_inputs()

def prepare():
    start=time.process_time();verify_methods();CACHE.mkdir(exist_ok=True)
    if (CACHE/'COMPLETE.json').exists():
        c=json.loads((CACHE/'COMPLETE.json').read_text())
        for n,h in c['hashes'].items(): assert sha(CACHE/n)==h,n
        return
    # Cache contains exact uint8 teacher inventory, float32 training action
    # targets, float64 monthly labels. Original lossless dataset is untouched.
    shapes={'state':((2000,6,N+1),'uint8'),'action':((2000,6,N),'float32'),
            'bills':((2000,6,72,4),'float64'),'status':((2000,6,72,4),'uint8')}
    arrays={}
    for key,(shape,dtype) in shapes.items():
        path=CACHE/(key+'.npy')
        arrays[key]=np.lib.format.open_memmap(path,mode='r+' if path.exists() else 'w+',dtype=dtype,shape=shape)
    blocks=list(csv.DictReader((S3/'chunk_index.csv').open()))
    for b in blocks:
        mark=CACHE/(b['block']+'.json')
        if mark.exists():
            assert json.loads(mark.read_text())['input_sha256']==b['sha256'];continue
        path=BASE/b['path'];assert sha(path)==b['sha256']
        with np.load(path) as a:
            for i in range(int(b['first_plant_id']),int(b['last_plant_id'])+1):
                for z,zone in enumerate(ZONES):
                    pre=f'p{i:04d}_{zone}__'
                    status=a[pre+'mode_status'];arrays['status'][i,z]=status
                    arrays['bills'][i,z]=a[pre+'bills_EUR']
                    if (status[:,2]==0).all():
                        arrays['state'][i,z]=a[pre+'teacher__nominal_index']
                        arrays['action'][i,z]=a[pre+'teacher__action_target'].astype(np.float32)
                    else:
                        arrays['state'][i,z]=0;arrays['action'][i,z]=np.nan
        for a in arrays.values():a.flush()
        dump(mark,{'input_sha256':b['sha256'],'ended':stamp()})
        print('CACHE',b['block'],flush=True)
    hashes={n+'.npy':sha(CACHE/(n+'.npy')) for n in shapes}
    dump(CACHE/'COMPLETE.json',dict(ended=stamp(),hashes=hashes,cpu_seconds=time.process_time()-start,
        rows=864000,source_chunk_index_sha256=sha(S3/'chunk_index.csv'),
        convention='Float32 neural inputs/targets; float64 labels and original lossless files preserved'))

class Data:
    def __init__(self):
        self.arr={k:np.load(CACHE/(k+'.npy'),mmap_mode='r') for k in ('state','action','bills','status')}
        with np.load(P/'plants.npz') as a:self.plants=a['parameters'].copy()
        self.plants[:,7]=np.log(self.plants[:,7])
        self.ctx=[]
        for zone in ZONES:
            with np.load(P/'common'/f'{zone}.npz') as c:self.ctx.append({k:c[k] for k in c.files})
        self.month=np.stack([c['monthly_context'] for c in self.ctx])
        self.hour_context=np.zeros((6,N,2));self.hour_price=np.zeros((6,N,4))
        self.lower=np.empty((6,72),int);self.upper=np.empty((6,72),int)
        for z,c in enumerate(self.ctx):
            mask=c['hour_event_index']>=0
            self.hour_context[z,mask]=c['event_context'][c['hour_event_index'][mask]]
            self.hour_price[z,mask]=c['plan_price_features'][c['hour_plan_index'][mask]]
            self.lower[z]=np.maximum(c['month_starts'],c['event_start'][0])
            self.upper[z]=c['month_starts']+c['month_hours']
        bills=self.arr['bills']
        self.intensity=(bills[:,:,:,0]-bills[:,:,:,2])/(self.plants[:,None,None,0]*np.stack([c['month_hours'] for c in self.ctx])[None])
        self.valid=np.isfinite(self.intensity)&(self.arr['status'][:,:,:,2]==0)
        self.group_names=(P/'splits/zone_month_ids.txt').read_text().splitlines()
        assert self.group_names==[f'{z}:{y}-{m:02d}' for z in ZONES for y in range(2019,2025) for m in range(1,13)]
    def group_ids(self,fold,split):
        return np.array([self.group_names.index(n) for n in (P/'splits'/f'{fold}_{split}.txt').read_text().splitlines()])
    def rows(self,fold,split):
        ids=self.group_ids(fold,split);mask=np.zeros((6,72),bool);mask.reshape(-1)[ids]=True
        return np.flatnonzero((self.valid&mask[None]).reshape(-1))
    def decode(self,rows):return rows//432,(rows%432)//72,rows%72
    def scaler(self,fold):
        path=RUN/'scalers'/f'{fold}.npz'
        if path.exists():return dict(np.load(path))
        rows=self.rows(fold,'fit');p,z,m=self.decode(rows)
        # Equal mass for monthly saving and live-action views of every fitting
        # plant-month; action feature moments integrate all its eligible hours.
        sx=np.zeros(11);sxx=np.zeros(11);sh=np.zeros(5);shh=np.zeros(5);count=0
        for group in self.group_ids(fold,'fit'):
            zi,mi=divmod(int(group),72);ps=np.flatnonzero(self.valid[:,zi,mi]);n=len(ps)
            if not n:continue
            a,b=self.lower[zi,mi],self.upper[zi,mi];xp=self.plants[ps]
            c=self.month[zi,mi];live=self.hour_context[zi,a:b]
            sx[:9]+=2*xp.sum(0);sxx[:9]+=2*(xp*xp).sum(0)
            sx[9:]+=n*(c+live.mean(0));sxx[9:]+=n*(c*c+(live*live).mean(0))
            inv=np.asarray(self.arr['state'][ps,zi,a:b],dtype=np.float64)/80
            sh[0]+=inv.mean(1).sum();shh[0]+=(inv*inv).mean(1).sum()
            hp=self.hour_price[zi,a:b]
            sh[1:]+=n*hp.mean(0);shh[1:]+=n*(hp*hp).mean(0);count+=n
        xm=sx/(2*count);xs=np.sqrt(np.maximum(0,sxx/(2*count)-xm*xm));xs[xs==0]=1
        hm=sh/count;hs=np.sqrt(np.maximum(0,shh/count-hm*hm));hs[hs==0]=1
        y=self.intensity[p,z,m];ym=y.mean();ys=y.std();ys=1. if ys==0 else ys
        result=dict(xmean=xm,xscale=xs,hmean=hm,hscale=hs,ymean=np.array(ym),yscale=np.array(ys),fit_rows=np.array(count))
        path.parent.mkdir(exist_ok=True);np.savez(path,**result)
        dump(path.with_suffix('.json'),dict(fold=fold,fit_rows=count,fit_groups=self.group_ids(fold,'fit').tolist(),
            fit_only=True,standardisation='Pooled monthly and live trunk views with equal mass per plant-month per view; hourly moments integrate every eligible fitting hour with equal total month weight',sha256=sha(path)))
        return result
    def batch(self,rows,rng,sc):
        p,z,m=self.decode(rows)
        hour=self.lower[z,m]+rng.integers(self.upper[z,m]-self.lower[z,m])
        x=np.column_stack([self.plants[p],self.month[z,m]])
        live=np.column_stack([self.plants[p],self.hour_context[z,hour]])
        h=np.column_stack([self.arr['state'][p,z,hour]/80,self.hour_price[z,hour]])
        y=(self.intensity[p,z,m]-sc['ymean'])/sc['yscale'];t=self.arr['action'][p,z,hour]
        return tuple(np.asarray(v,dtype=np.float32) for v in ((x-sc['xmean'])/sc['xscale'],(live-sc['xmean'])/sc['xscale'],(h-sc['hmean'])/sc['hscale'],y,t))
if __name__=='__main__':prepare()
