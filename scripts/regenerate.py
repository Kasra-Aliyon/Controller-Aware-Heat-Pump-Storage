"""Explicit long-running reconstruction of the saved study design. No network access."""
from pathlib import Path
import argparse,sys,os
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS']:os.environ[k]='1'
import csv,itertools,json,resource,shutil,time,zipfile
from dataclasses import asdict,replace
import numpy as np
from p01.runtime import WORK,verify_inputs,sha,dump
from p01.model import Plant,UnsupportedCycle
from p01.chain import Engine,CycleTable,Market,schedule,simulate,accounts,ZONES
from p01.economics import capital,investment

def csvwrite(p,rows):
    rows=list(rows);p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)

class Budget:
    def __init__(self,stage,hours):
        self.path=WORK/(stage+'_resources.json');self.limit=hours*3600;self.start=self.cpu()
        self.old=json.loads(self.path.read_text())['cpu_seconds'] if self.path.exists() else 0
        self.spent=[]
    def cpu(self):
        c=resource.getrusage(resource.RUSAGE_CHILDREN);return time.process_time()+c.ru_utime+c.ru_stime
    def record(self):
        used=self.old+self.cpu()-self.start;dump(self.path,dict(cpu_seconds=used,ceiling_seconds=self.limit));return used
    def before(self):
        used=self.record();reserve=max(self.spent[-10:] or [300])*1.5+60
        if used+reserve>=self.limit:raise SystemExit('Saved progress: CPU allowance exhausted; obtain a new allowance before resuming.')
        if shutil.disk_usage(WORK).free<10*2**30:raise SystemExit('Saved progress: less than 10 GiB free.')

def simulate_case(engine,table,markets,plant,zone,mode,folder):
    folder.mkdir(parents=True,exist_ok=True);done=folder/'complete.json'
    if done.exists():
        old=json.loads(done.read_text());assert sha(folder/'hourly.npz')==old['sha256'];return old
    market=markets.setdefault(zone,Market.load(zone))
    try:
        plan=schedule(engine,plant,market,table,'rule' if mode=='fixed' else 'teacher',(4,4))
        replay,ck=simulate(engine,plant,market,plan,table)
        np.savez_compressed(folder/'hourly.npz',utc=market.utc,price_EUR_MWh=market.prices,nominal_kWh=plan['nominal_kWh'],**replay)
        old=dict(status='complete',plant=asdict(plant),zone=zone,mode=mode,economics=accounts(plant,market,replay),sha256=sha(folder/'hourly.npz'))
        dump(done,old);return old
    except Exception as e:
        physical=isinstance(e,UnsupportedCycle) or (isinstance(e,RuntimeError) and str(e).startswith('Replay failure 3 '))
        dump(folder/'unavailable.json',dict(status='physical_unavailability' if physical else 'numerical_error',reason=repr(e)))
        if not physical:raise
        return dict(status='physical_unavailability',plant=asdict(plant),zone=zone,mode=mode)

def s1(budget):
    engine=Engine(WORK/'build');table=CycleTable(ROOT/'data/cycle_table.npz');markets={};tasks=[]
    for z in ZONES:
        for mode,p in [('optimizer',Plant()),('fixed',Plant()),('no_tank',Plant(h=0)),('direct',Plant(h=0,r=1))]:tasks.append((f'{z}_base_{mode}',z,mode,p))
        for i,(r,h,b,f) in enumerate(itertools.product([1.1,1.5,2.],[1.4,4.,8.],[0.,1.],[.17,.30,.50])):tasks.append((f'{z}_grid_{i:02}',z,'optimizer',Plant(r=r,h=h,b=b,f=f)))
        for i,(r,b,f) in enumerate(itertools.product([1.1,1.5,2.],[0.,1.],[.17,.30,.50])):tasks.append((f'{z}_no_tank_{i:02}',z,'no_tank',Plant(r=r,h=0,b=b,f=f)))
        for i,(b,f) in enumerate(itertools.product([0.,1.],[.17,.30,.50])):tasks.append((f'{z}_direct_{i:02}',z,'direct',Plant(r=1,h=0,b=b,f=f)))
    rows=[]
    for name,z,mode,p in tasks:
        budget.before();t=budget.cpu();folder=WORK/'S1'/name;r=simulate_case(engine,table,markets,p,z,mode,folder);budget.spent.append(budget.cpu()-t);budget.record()
        if r['status']!='complete':continue
        with np.load(folder/'hourly.npz') as a:rep={k:a[k] for k in ['electric','direct_electric']}
        for hp,tk in itertools.product([200,300,400],[500,1250,2000]):
            rows.extend(dict(case=name,zone=z,mode=mode,HP_cost_EUR_kW=hp,tank_cost_USD_m3=tk,**v) for v in accounts(p,markets[z],rep,hp,tk))
    csvwrite(WORK/'S1/economics.csv',rows)

def s3(budget):
    from p01 import generation as g
    from p01.sampler import pack_mode as daily_pack
    g.RUN.mkdir(parents=True,exist_ok=True);(g.RUN/'blocks').mkdir(exist_ok=True)
    g.ENGINE=Engine(WORK/'build');g.CYCLE=CycleTable(ROOT/'data/cycle_table.npz')
    monthly_pack=g.pack_mode
    with np.load(ROOT/'data/plants.npz') as a:parameters=a['parameters'].copy()
    rows=[]
    for first in range(0,2000,20):
        last=first+19;name=f'block_{first:04d}_{last:04d}';path=g.RUN/'blocks'/(name+'.npz');mark=g.RUN/(name+'.json')
        if mark.exists():
            row=json.loads(mark.read_text());assert sha(path)==row['sha256'];rows.append(row);continue
        budget.before();g.STAGING=g.RUN/'staging'/name;g.RECORDS=g.RUN/'records'/name
        g.STAGING.mkdir(parents=True,exist_ok=True);g.RECORDS.mkdir(parents=True,exist_ok=True)
        g.pack_mode=daily_pack if first==0 else monthly_pack;records=[]
        for i in range(first,last+1):
            for z in ZONES:
                budget.before();rp=g.RECORDS/f'p{i:04d}_{z}.json';part=g.STAGING/f'p{i:04d}_{z}.npz'
                if rp.exists():
                    rec=json.loads(rp.read_text());assert sha(part)==rec['artifact_sha256']
                else:
                    if part.exists():raise RuntimeError('Interrupted trajectory artifact requires inspection: '+str(part))
                    t=budget.cpu();rec=g.run_case(dict(plant_id=i,zone=z,plant=dict(zip(asdict(Plant()),parameters[i],strict=True))))
                    budget.spent.append(budget.cpu()-t);budget.record()
                if rec['status']=='error':raise RuntimeError('Numerical error in trajectory; inspect saved record')
                records.append(rec)
        g.assemble(name,records)
        row=dict(block=name,first_plant_id=first,last_plant_id=last,path=str(path.relative_to(WORK)),sha256=sha(path));dump(mark,row);rows.append(row)
        csvwrite(g.RUN/'chunk_index.csv',rows)
        # Staging contains only this reconstruction's verified redundant members.
        for part in g.STAGING.glob('*.npz'):part.unlink()
        if first==20:
            required=path.stat().st_size*98
            if shutil.disk_usage(WORK).free-required<10*2**30:raise SystemExit('Saved progress: projected remaining blocks would leave less than 10 GiB free.')
    csvwrite(g.RUN/'chunk_index.csv',rows)

def s5a(budget):
    from p01.sizing import select
    run=WORK/'S5a';run.mkdir(exist_ok=True)
    if not (run/'selection.json').exists():
        choices,traces,candidates=select();dump(run/'selection.json',choices);csvwrite(run/'gradient_paths.csv',traces);csvwrite(run/'candidate_nodes.csv',candidates)
    engine=Engine(WORK/'build');table=CycleTable(ROOT/'data/cycle_table.npz');markets={};rows=[]
    for z,b,hi,ri in itertools.product(ZONES,[0,1],range(17),range(10)):
        budget.before();p=Plant(b=b,h=.5*hi,r=(11+ri)/10);name=f'{z}_b{b}_h{hi:02}_r{ri:02}';t=budget.cpu()
        result=simulate_case(engine,table,markets,p,z,'optimizer',run/name);budget.spent.append(budget.cpu()-t);budget.record()
        if result['status']=='complete':rows.extend(dict(zone=z,b=b,h=p.h,r=p.r,**v) for v in result['economics'])
    csvwrite(run/'grid_economics.csv',rows)

def s5b(budget):
    from p01.shapley import Network,shapley
    net=Network();run=WORK/'S5b';run.mkdir(exist_ok=True)
    bg=dict(np.load(ROOT/'data/models/backgrounds.npz'));receiving=dict(np.load(ROOT/'data/models/receiving_rows.npz'))
    # Explicit saved input keys are inspected by the caller; no background resampling.
    x=receiving['money_x'];hours=receiving['hours'];background=bg['money_x']
    for i,(xx,hh) in enumerate(zip(x,hours,strict=True)):
        path=run/f'month_{i:04d}.npz'
        if path.exists():continue
        budget.before();t=budget.cpu();v=net.coalition_money(xx,background,hh);phi=shapley(v,11)
        assert abs(v[-1]-v[0]-phi.sum())<1e-7
        np.savez(path,phi=phi,baseline=v[0],prediction=v[-1]);budget.spent.append(budget.cpu()-t);budget.record()

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('stage',choices=['S1','S3','S4-cache','S4-train','S5a','S5b']);a=p.parse_args()
    WORK.mkdir(parents=True,exist_ok=True);verify_inputs()
    if a.stage=='S4-cache':
        from p01.training_data import prepare,RUN
        index=WORK/'S3b_dataset/chunk_index.csv'
        if not index.exists() or len(list(csv.DictReader(index.open())))!=100:raise SystemExit('Complete all 100 dataset blocks before preparing training arrays.')
        # State/action cache is about 3 GiB; reserve space before allocating memmaps.
        if shutil.disk_usage(WORK).free<14*2**30:raise SystemExit('Insufficient space for the training cache plus 10 GiB reserve.')
        resource.setrlimit(resource.RLIMIT_CPU,(72000,72000))
        RUN.mkdir(exist_ok=True);prepare();return
    if a.stage=='S4-train':
        if shutil.disk_usage(WORK).free<10*2**30:raise SystemExit('Less than 10 GiB free.')
        from p01.training import main as train
        sys.argv=[sys.argv[0]];train();return
    budget=Budget(a.stage,20)
    {'S1':s1,'S3':s3,'S5a':s5a,'S5b':s5b}[a.stage](budget);budget.record()
if __name__=='__main__':main()
