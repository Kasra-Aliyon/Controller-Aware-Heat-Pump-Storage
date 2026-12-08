"""Economic inference from the saved jointly trained network."""
import numpy as np
import torch
from .network import Net
from .runtime import ROOT
def load_model(fold='time_2023_2024',seed=11):
    with np.load(ROOT/'data/models'/f'{fold}_seed{seed}.npz') as a:
        net=Net();net.load_state_dict({k:torch.from_numpy(a[k].copy()) for k in a.files if not k.startswith('scaler__')})
        sc={k[len('scaler__'):]:a[k].copy() for k in a.files if k.startswith('scaler__')}
    for k in ['yscale','ymean','fit_rows']:sc[k]=sc[k].reshape(())
    net=net.double().eval()
    for p in net.parameters():p.requires_grad_(False)
    return net,sc
def savings(net,sc,plant_rows,monthly_descriptors,month_hours):
    """Rows: D,r,h,T,S,b,f,alpha,u in physical units; prices in EUR/MWh."""
    p=np.asarray(plant_rows,dtype=float).copy();p[...,7]=np.log(p[...,7])
    x=np.concatenate([p,np.asarray(monthly_descriptors)],axis=-1)
    with torch.no_grad():y=net.money(torch.from_numpy((x-sc['xmean'])/sc['xscale'])).numpy()
    return (y*float(sc['yscale'].item())+float(sc['ymean'].item()))*p[...,0]*month_hours

