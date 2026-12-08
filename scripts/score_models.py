"""Re-evaluate saved economic networks from monthly bills and plant/price inputs."""
from pathlib import Path
import argparse,sys,time
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
import numpy as np,pandas as pd,torch
from p01.inference import load_model
from p01.model import Plant
from p01.economics import capital,investment
from p01.runtime import verify_inputs,dump
torch.set_num_threads(1)
ZONES=sorted(['FI','DE-LU','FR','NL','DK1','SE4'])

def score(output,compare=True):
    start=time.perf_counter();verify_inputs()
    with np.load(ROOT/'data/economic_months.npz') as a:bills=a['bills'];status=a['status']
    with np.load(ROOT/'data/plants.npz') as a:plants=a['parameters']
    economic=[capital(Plant(**dict(zip(Plant.__dataclass_fields__,p,strict=True)))) for p in plants]
    hp,tank=np.array(economic).T
    F=float(np.sum(1.05**-np.arange(1,41,dtype=float)));HF=1+1.05**-25-.4*1.05**-40+.02*F;KF=1+.02*F
    summaries=[]
    for split in ['lozo','time']:
        for seed in [11,23,47]:
            parts=[]
            for zi,z in enumerate(ZONES):
                fold='lozo_'+z if split=='lozo' else 'time_2023_2024';net,sc=load_model(fold,seed)
                with np.load(ROOT/'data/common'/f'{z}.npz') as c:ctx=c['monthly_context'];hours=c['month_hours']
                p=plants.copy();p[:,7]=np.log(p[:,7])
                x=np.concatenate([np.broadcast_to(p[:,None],(2000,72,9)),np.broadcast_to(ctx[None],(2000,72,2))],axis=2)
                with torch.no_grad():y=net.money(torch.from_numpy((x-sc['xmean'])/sc['xscale'])).numpy()
                prediction=((y*sc['yscale'].item()+sc['ymean'].item())*plants[:,0,None]*hours).reshape(2000,6,12).sum(axis=2)
                annual=bills[:,zi].reshape(2000,6,12,4).sum(axis=2)
                for year in (range(2019,2025) if split=='lozo' else [2023,2024]):
                    j=year-2019;direct=annual[:,j,0];no_tank=direct-annual[:,j,1];sim=direct-annual[:,j,2];pred=prediction[:,j]
                    be_sim=(F*sim-HF*hp)/KF;be_pred=(F*pred-HF*hp)/KF
                    with np.errstate(divide='ignore',invalid='ignore'):
                        err=np.abs(pred-sim)/np.abs(sim);be_err=np.abs(be_pred-be_sim)/np.abs(be_sim)
                    err=np.where((sim==0)&(pred==0),0,err);be_err=np.where((be_sim==0)&(be_pred==0),0,be_err)
                    parts.append(pd.DataFrame(dict(split=split,seed=seed,zone=z,plant_id=np.arange(2000),year=year,D_MW=plants[:,0],
                        delta_hp_EUR=hp,tank_EUR=tank,saving_prediction=pred,saving_no_tank=no_tank,saving_simulated=sim,
                        storage_prediction=pred-no_tank,storage_simulated=sim-no_tank,breakeven_prediction=be_pred,breakeven_simulated=be_sim,
                        NPV_prediction=F*pred-HF*hp-KF*tank,NPV_simulated=F*sim-HF*hp-KF*tank,NPV_no_tank=F*no_tank-HF*hp,
                        saving_relative_error=err,breakeven_relative_error=be_err)))
            d=pd.concat(parts).sort_values(['zone','plant_id','year']).reset_index(drop=True)
            path=output/f'annual_{split}_seed{seed}.csv.gz';d.to_csv(path,index=False,compression={'method':'gzip','mtime':0})
            if compare:
                old=pd.read_csv(ROOT/'data/rows'/path.name).sort_values(['zone','plant_id','year']).reset_index(drop=True)
                for c in d.columns:
                    if c in ['split','zone']:assert old[c].equals(d[c])
                    else:np.testing.assert_allclose(d[c],old[c],rtol=1e-9,atol=1e-6,equal_nan=True,err_msg=c)
            summaries.append(dict(split=split,seed=seed,declared=len(d),scored=int(np.isfinite(d.NPV_simulated).sum())))
    dump(output/'scoring.json',dict(summaries=summaries,elapsed_seconds=time.perf_counter()-start,source='saved fitted coefficients and monthly economic bills'))
    print('Re-evaluated all 21 saved fits and compared six split/seed annual files.')
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    if a.output.exists():raise SystemExit('Choose a new output directory')
    a.output.mkdir(parents=True);score(a.output)
