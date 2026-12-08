import numpy as np
import torch
from dataclasses import asdict
from .model import Plant
from .runtime import ROOT
from .inference import load_model
ZONES=sorted(['FI','DE-LU','FR','NL','DK1','SE4'])
HG=np.arange(17,dtype=float)*.5
RG=np.arange(11,21,dtype=float)/10
F=float(np.sum(1.05**-np.arange(1,41,dtype=float)))
HF=1+1.05**-25-.4*1.05**-40+.02*F
KF=1+.02*F
def monthly(model,sc,ctx,b,h,r):
    """Autograd-preserving EUR prediction; same S4 float64 inference/scaling."""
    h=torch.as_tensor(h,dtype=torch.float64);r=torch.as_tensor(r,dtype=torch.float64)
    zero=h*0+r*0
    params=torch.stack([zero+1,r,h,zero+120,zero+60,zero+b,zero+.30,zero+np.log(1e-6),zero+1])
    x=torch.cat([params.expand(72,9),torch.from_numpy(ctx['monthly_context'])],dim=1)
    intensity=model.money((x-torch.from_numpy(sc['xmean']))/torch.from_numpy(sc['xscale']))
    intensity=intensity*float(sc['yscale'])+float(sc['ymean'])
    return intensity*torch.from_numpy(ctx['month_hours'].astype(float))

def objective(model,sc,ctx,b,year,z):
    h=8*z[0];r=1.1+.9*z[1]
    a=monthly(model,sc,ctx,b,h,r)[(year-2019)*12:(year-2018)*12].sum()
    tank=h*1000/68.9574537092*1125
    return F*a-HF*(r-1)*300000-KF*tank

def case_id(zone,b,hi,ri,mode='teacher'):
    return f'{zone}_b{int(b)}_{mode}_h{hi:02d}_r{ri:02d}'

def spec(zone,b,hi,ri,mode='teacher'):
    plant=Plant(b=float(b),h=float(HG[hi]),r=float(RG[ri]))
    if mode=='direct':plant=Plant(b=float(b),h=0.,r=1.)
    return dict(id=case_id(zone,b,hi,ri,mode),zone=zone,b=int(b),hi=int(hi),ri=int(ri),mode=mode,plant=asdict(plant))

def snap(value,grid):
    distances=np.abs(grid-value);best=float(distances.min())
    # Resolve numerical representation of exact midpoint ties downward (ULPs only).
    return int(np.flatnonzero(distances<=best+4*np.spacing(max(1.,abs(value))))[0])

def select():
    model_,sc=load_model()
    contexts={z:dict(np.load(ROOT/'data/common'/f'{z}.npz')) for z in ZONES}
    choices=[];traces=[];candidates=[]
    for zone in ZONES:
        ctx=contexts[zone]
        for b in [0,1]:
            for year in [2023,2024]:
                visited=[]
                for start_index,start in enumerate([[0,0],[0,1],[1,0],[1,1],[.5,.5]]):
                    x=torch.tensor(start,dtype=torch.float64,requires_grad=True)
                    opt=torch.optim.Adam([x],lr=.03)
                    for step in range(101):
                        value=objective(model_,sc,ctx,b,year,x)
                        assert torch.isfinite(value)
                        rec=dict(zone=zone,b=b,year=year,start=start_index,step=step,
                            h=float(x[0].detach())*8,r=1.1+.9*float(x[1].detach()),predicted_NPV_EUR=float(value.detach()))
                        visited.append(rec);traces.append(rec)
                        if step==100:break
                        opt.zero_grad(set_to_none=True);(-value/100000).backward()
                        assert torch.isfinite(x.grad).all();opt.step()
                        with torch.no_grad():x.clamp_(0,1)
                best=min(visited,key=lambda q:(-q['predicted_NPV_EUR'],q['h'],q['r']))
                hi,ri=snap(best['h'],HG),snap(best['r'],RG)
                nearby=[]
                for ih in range(max(0,hi-1),min(16,hi+1)+1):
                    for ir in range(max(0,ri-1),min(9,ri+1)+1):
                        coord=torch.tensor([HG[ih]/8,(RG[ir]-1.1)/.9],dtype=torch.float64)
                        nv=float(objective(model_,sc,ctx,b,year,coord))
                        row=dict(zone=zone,b=b,year=year,hi=ih,ri=ir,h=float(HG[ih]),r=float(RG[ir]),predicted_NPV_EUR=nv)
                        nearby.append(row);candidates.append(row)
                chosen=dict(min(nearby,key=lambda q:(-q['predicted_NPV_EUR'],q['h'],q['r'])))
                chosen.update(best_continuous=best,snapped_hi=hi,snapped_ri=ri,
                    predicted_monthly_saving_EUR=monthly(model_,sc,ctx,b,chosen['h'],chosen['r']).detach().numpy().tolist())
                choices.append(chosen)
    assert len(choices)==24 and len(traces)==24*5*101
    return choices,traces,candidates
