from pathlib import Path
import math
import numpy as np
RUN=Path(__file__).resolve().parents[2]/"data/models"
def load_npz(p):
 with np.load(p) as a:return {k:a[k].copy() for k in a.files}

def masks(d):return ((np.arange(2**d,dtype=np.uint32)[:,None]>>np.arange(d,dtype=np.uint32))&1).astype(bool)

def shapley(v,d):
 ids=np.arange(2**d,dtype=np.uint32);counts=np.array([i.bit_count() for i in range(2**d)])
 w=np.array([1/(d*math.comb(d-1,k)) for k in range(d)])
 return np.array([np.sum(w[counts[ids&(1<<j)==0]]*(v[ids[ids&(1<<j)==0]|(1<<j)]-v[ids&(1<<j)==0])) for j in range(d)])

class Network:
 def __init__(self):
  self.w=load_npz(RUN/'network.npz');self.sc=load_npz(RUN/'scaler.npz');self.m11=masks(11);self.m5=masks(5)
 def trunk(self,x):
  w=self.w;sc=self.sc;x=(x-sc['xmean'])/sc['xscale']
  return np.tanh(np.tanh(x@w['trunk.0.weight'].T+w['trunk.0.bias'])@w['trunk.2.weight'].T+w['trunk.2.bias'])
 def money(self,x,hours):
  return ((self.trunk(x)@self.w['saving.weight'].T)[...,0]+self.w['saving.bias'][0])*self.sc['yscale']*x[...,0]*hours+self.sc['ymean']*x[...,0]*hours
 def action(self,x,h):
  t=self.trunk(x);hh=(h-self.sc['hmean'])/self.sc['hscale']
  v=np.concatenate([t,hh],axis=-1)@self.w['action_hidden.weight'].T+self.w['action_hidden.bias']
  return (np.tanh(v)@self.w['action_out.weight'].T)[...,0]+self.w['action_out.bias'][0]
 def coalition_money(self,x,bg,hours):
  hybrid=np.where(self.m11[:,None,:],x,bg[None]);return self.money(hybrid,hours).mean(axis=1)
 def coalition_action(self,x,h,bgx,bgh):
  # Exactly all 2^16 coalitions × all 64 joint background rows. Reuse shared
  # trunk results across 32 hourly coalitions; preserve background pairing.
  hybrid=np.where(self.m11[:,None,:],x,bgx[None]);t=self.trunk(hybrid)
  base=t@self.w['action_hidden.weight'][:,:32].T+self.w['action_hidden.bias']
  hybrid_h=np.where(self.m5[:,None,:],h,bgh[None]);scaled=(hybrid_h-self.sc['hmean'])/self.sc['hscale']
  hour=scaled@self.w['action_hidden.weight'][:,32:].T
  out=np.empty((32,2048))
  for start in range(0,2048,64):
   v=np.tanh(base[None,start:start+64]+hour[:,None])
   out[:,start:start+64]=(v@self.w['action_out.weight'].ravel()+self.w['action_out.bias'][0]).mean(axis=-1)
  return out.reshape(-1)
