import numpy as np
import torch
from torch import nn
class Net(nn.Module):
    def __init__(self):
        super().__init__();self.trunk=nn.Sequential(nn.Linear(11,32),nn.Tanh(),nn.Linear(32,32),nn.Tanh())
        self.saving=nn.Linear(32,1);self.action_hidden=nn.Linear(37,16);self.action_out=nn.Linear(16,1)
    def money(self,x):return self.saving(self.trunk(x)).squeeze(-1)
    def action(self,x,h):return self.action_out(torch.tanh(self.action_hidden(torch.cat([self.trunk(x),h],dim=-1)))).squeeze(-1)

def tensor(a):return torch.from_numpy(np.asarray(a,dtype=np.float32))
