"""Frozen S4 imitation training. No test-label scoring; resumable epoch state."""
from .training_data import *
import argparse, fcntl, resource, platform, traceback
import torch
from torch import nn

torch.set_num_threads(1);torch.set_num_interop_threads(1)
torch.use_deterministic_algorithms(True)
FOLDS=[f'lozo_{z}' for z in ZONES]+['time_2023_2024'];SEEDS=[11,23,47]
class Net(nn.Module):
    def __init__(self):
        super().__init__();self.trunk=nn.Sequential(nn.Linear(11,32),nn.Tanh(),nn.Linear(32,32),nn.Tanh())
        self.saving=nn.Linear(32,1);self.action_hidden=nn.Linear(37,16);self.action_out=nn.Linear(16,1)
    def money(self,x):return self.saving(self.trunk(x)).squeeze(-1)
    def action(self,x,h):return self.action_out(torch.tanh(self.action_hidden(torch.cat([self.trunk(x),h],dim=-1)))).squeeze(-1)

def tensor(a):return torch.from_numpy(np.asarray(a,dtype=np.float32))
def atomic_save(obj,path):
    path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix('.tmp');torch.save(obj,tmp);tmp.replace(path)

@torch.no_grad()
def validation(model,data,fold,sc,split='validation',only_groups=None,only_plants=None):
    """All eligible executed hours, each plant-month receives total weight one.

    Factor the first action affine map into the shared event-trunk contribution
    and hourly contribution. This is the same network, with no hour subsampling.
    """
    model.eval();save_loss=0.;action_loss=0.;count=0;hours=0
    groups=data.group_ids(fold,split) if only_groups is None else only_groups
    for group in groups:
        z,m=divmod(int(group),72);ps=np.flatnonzero(data.valid[:,z,m])
        if only_plants is not None:ps=ps[:only_plants]
        if not len(ps):continue
        a,b=data.lower[z,m],data.upper[z,m];ctx=data.ctx[z]
        events,ev_index=np.unique(ctx['hour_event_index'][a:b],return_inverse=True)
        hp=data.hour_price[z,a:b]
        normalized_hp=(hp-sc['hmean'][1:])/sc['hscale'][1:]
        price_aff=tensor(normalized_hp) @ model.action_hidden.weight[:,33:].T
        event_idx=torch.from_numpy(ev_index.astype(np.int64))
        for start in range(0,len(ps),64):
            pp=ps[start:start+64];n=len(pp)
            xm=np.column_stack([data.plants[pp],np.broadcast_to(data.month[z,m],(n,2))])
            yp=model.money(tensor((xm-sc['xmean'])/sc['xscale']))
            yt=tensor((data.intensity[pp,z,m]-sc['ymean'])/sc['yscale'])
            save_loss+=float(((yp-yt)**2).double().sum())
            x=np.concatenate([np.broadcast_to(data.plants[pp,None,:],(n,len(events),9)),np.broadcast_to(ctx['event_context'][events][None],(n,len(events),2))],axis=2)
            trunk=model.trunk(tensor((x-sc['xmean'])/sc['xscale']))
            bias=trunk @ model.action_hidden.weight[:,:32].T+model.action_hidden.bias
            inv=tensor((np.asarray(data.arr['state'][pp,z,a:b],dtype=np.float64)/80-sc['hmean'][0])/sc['hscale'][0])
            hidden=bias[:,event_idx,:]+price_aff[None]+inv[:,:,None]*model.action_hidden.weight[:,32]
            pred=model.action_out(torch.tanh(hidden)).squeeze(-1)
            target=tensor(data.arr['action'][pp,z,a:b])
            action_loss+=float(((pred-target)**2).double().mean(1).sum())
            count+=n;hours+=n*(b-a)
    assert count>0
    return dict(loss=(save_loss+action_loss)/count,savings_loss=save_loss/count,action_loss=action_loss/count,rows=int(count),hours=int(hours))

def correctness(model,data,fold,sc):
    group=int(data.group_ids(fold,'fit')[0]);z,m=divmod(group,72);pp=np.flatnonzero(data.valid[:,z,m])[:3]
    # Direct graph comparison to the factored all-hour validation path.
    a,b=data.lower[z,m],data.upper[z,m];n=len(pp);H=b-a
    x=np.concatenate([np.broadcast_to(data.plants[pp,None,:],(n,H,9)),np.broadcast_to(data.hour_context[z,a:b][None],(n,H,2))],axis=2)
    h=np.concatenate([np.asarray(data.arr['state'][pp,z,a:b],dtype=np.float64)[:,:,None]/80,np.broadcast_to(data.hour_price[z,a:b][None],(n,H,4))],axis=2)
    with torch.no_grad():
        y=model.action(tensor((x-sc['xmean'])/sc['xscale']),tensor((h-sc['hmean'])/sc['hscale']))
        direct=float(((y-tensor(data.arr['action'][pp,z,a:b]))**2).double().mean())
    v=validation(model,data,fold,sc,only_groups=[group],only_plants=3)
    assert abs(direct-v['action_loss'])<1e-6,(direct,v)
    assert sum(p.numel() for p in model.parameters())==2098
    # Every sampled hourly example follows its delivery group, including first
    # month initial-service exclusion; all relevant targets are finite.
    rng=np.random.default_rng(11);rows=data.rows(fold,'fit')[:256]
    for arr in data.batch(rows,rng,sc):assert np.isfinite(arr).all()
    return dict(status='PASS',parameter_count=2098,direct_graph_action_mse=direct,
        factored_action_mse=v['action_loss'],absolute_difference=abs(direct-v['action_loss']),
        checked_fitting_group=group,checked_plants=pp.tolist(),test_labels_scored=False)

def freeze():
    verify_methods()
    dump(RUN/'TRAINING_SPEC.json',dict(seeds=SEEDS,folds=FOLDS,epochs=100,patience=10,batch=256,learning_rate=.001,parameters=2098))

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--one-epoch',action='store_true');args=parser.parse_args()
    RUN.mkdir(exist_ok=True)
    with (RUN/'training.lock').open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        verify_methods();assert (CACHE/'COMPLETE.json').exists();freeze()
        ledger=RUN/'training_state.json'
        state=json.loads(ledger.read_text()) if ledger.exists() else dict(status='starting',cpu_seconds=0.,completed=[],started=stamp())
        previous_cpu=state['cpu_seconds'];start=time.process_time()
        prep_cpu=json.loads((CACHE/'COMPLETE.json').read_text())['cpu_seconds']
        budget=72000-prep_cpu
        resource.setrlimit(resource.RLIMIT_CPU,(int(budget-previous_cpu),int(budget-previous_cpu)))
        def save_status(status,**kw):
            if status!='error':
                state.pop('error',None);state.pop('traceback',None)
            state.update(status=status,cpu_seconds=previous_cpu+time.process_time()-start,pid=os.getpid(),updated=stamp(),**kw);dump(ledger,state)
        data=Data()
        try:
            for fold in FOLDS:
                sc=data.scaler(fold);rows=data.rows(fold,'fit')
                assert not set(data.group_ids(fold,'fit'))&set(data.group_ids(fold,'validation'))
                for seed in SEEDS:
                    name=f'{fold}_seed{seed}';out=RUN/'fits'/name
                    if (out/'COMPLETE.json').exists():continue
                    out.mkdir(parents=True,exist_ok=True);torch.manual_seed(seed);rng=np.random.default_rng(seed)
                    model=Net();optimizer=torch.optim.Adam(model.parameters(),lr=.001)
                    checkpoint=out/'last.pt';history=[];best=float('inf');bad=0;first=0
                    if checkpoint.exists():
                        cp=torch.load(checkpoint,map_location='cpu',weights_only=False)
                        model.load_state_dict(cp['model']);optimizer.load_state_dict(cp['optimizer']);rng.bit_generator.state=cp['rng'];torch.set_rng_state(cp['torch_rng'])
                        history=cp['history'];best=cp['best'];bad=cp['bad'];first=cp['epoch']+1
                    if not (RUN/'IMPLEMENTATION_CHECK.json').exists():dump(RUN/'IMPLEMENTATION_CHECK.json',correctness(model,data,fold,sc))
                    for epoch in range(first,100 if bad<10 else first):
                        reserve=max([h['cpu_seconds'] for h in history] or [120.])*1.5+30
                        if previous_cpu+time.process_time()-start+reserve>budget:
                            save_status('stopped_cpu_budget',fold=fold,seed=seed,next_epoch=epoch+1);return
                        save_status('training',fold=fold,seed=seed,epoch=epoch+1)
                        tick=time.process_time();wall=time.monotonic();model.train();order=rng.permutation(rows);loss_sum=0.
                        for at in range(0,len(order),256):
                            batch=order[at:at+256];xm,xl,h,y,t=[tensor(a) for a in data.batch(batch,rng,sc)]
                            optimizer.zero_grad(set_to_none=True)
                            loss=((model.money(xm)-y)**2).mean()+((model.action(xl,h)-t)**2).mean()
                            if not torch.isfinite(loss):raise RuntimeError('Nonfinite training loss')
                            loss.backward();optimizer.step();loss_sum+=float(loss.detach())*len(batch)
                        save_status('validating_all_hours',fold=fold,seed=seed,epoch=epoch+1)
                        val=validation(model,data,fold,sc)
                        if not np.isfinite(val['loss']):raise RuntimeError('Nonfinite validation loss')
                        improved=val['loss']<best
                        if improved:
                            best=val['loss'];bad=0
                            atomic_save({'model':model.state_dict(),'fold':fold,'seed':seed,'epoch':epoch+1,'validation':val,'scaler':{k:torch.from_numpy(np.atleast_1d(v)) for k,v in sc.items()}},out/'best.pt')
                        else:bad+=1
                        rec=dict(epoch=epoch+1,training_loss=loss_sum/len(rows),validation=val,best=best,improved=improved,bad_epochs=bad,cpu_seconds=time.process_time()-tick,wall_seconds=time.monotonic()-wall)
                        history.append(rec);dump(out/'history.json',history)
                        atomic_save(dict(model=model.state_dict(),optimizer=optimizer.state_dict(),rng=rng.bit_generator.state,torch_rng=torch.get_rng_state(),epoch=epoch,history=history,best=best,bad=bad),checkpoint)
                        save_status('epoch_complete',fold=fold,seed=seed,epoch=epoch+1,last_epoch=rec)
                        print(json.dumps(dict(fit=name,**rec),default=lambda x:x.item()),flush=True)
                        if args.one_epoch:return
                        if bad>=10:break
                    cp=torch.load(out/'best.pt',map_location='cpu',weights_only=False)
                    dump(out/'COMPLETE.json',dict(fold=fold,seed=seed,ended=stamp(),epochs=len(history),best_epoch=cp['epoch'],validation=cp['validation'],model_sha256=sha(out/'best.pt'),scaler_sha256=sha(RUN/'scalers'/f'{fold}.npz'),parameter_count=sum(p.numel() for p in model.parameters()),fit_rows=len(rows)))
                    state['completed'].append(name);save_status('fit_complete')
            save_status('trained_pending_replay_and_tests')
        except Exception as exc:
            save_status('error',error=repr(exc),traceback=traceback.format_exc());raise
if __name__=='__main__':main()
