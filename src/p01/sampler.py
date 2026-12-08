"""Protocol v2+A1+A2 dataset representation; no fitting or test scoring."""
from dataclasses import asdict
from datetime import datetime, time, timedelta
from zoneinfo import ZoneInfo
import math
import numpy as np
from scipy.stats import qmc
from .model import Plant
from .chain import ZONES

MODES=('direct','oversized_no_tank','teacher','fixed')
MONTH_FIELDS=('hours','heat_kWh','bill_EUR','electric_kWh','hp_heat_kWh','hp_electric_kWh',
              'tank_trim_kWh','hp_trim_kWh','wall_loss_kWh','rejected_heat_kWh',
              'extended_hours','interpolated_hours','max_closure_kWh')

def sample():
    unit=qmc.LatinHypercube(d=9,scramble=True,seed=20261207).random(2000)
    lo=np.array([.5,1.1,0,100,40,0,.17,np.log10(1.5e-7),1])
    hi=np.array([5,2,8,130,70,1,.50,np.log10(1e-5),2])
    values=lo+unit*(hi-lo);values[:,7]=10**values[:,7]
    return unit,values,list(asdict(Plant()))

def groups():
    return [f'{z}:{y:04d}-{m:02d}' for z in sorted(ZONES) for y in range(2019,2025) for m in range(1,13)]

def splits():
    ids=groups();result={}
    for name in [f'lozo_{z}' for z in sorted(ZONES)]+['time_2023_2024']:
        test=[g for g in ids if (int(g.split(':')[1][:4])>=2023 if name=='time_2023_2024' else g.split(':')[0]==name[5:])]
        eligible=sorted(set(ids)-set(test))
        selected=np.random.default_rng(20261212).choice(len(eligible),math.ceil(.15*len(eligible)),replace=False)
        validation=sorted(eligible[i] for i in selected)
        result[name]=dict(fit=sorted(set(eligible)-set(validation)),validation=validation,test=test)
        assert len(set(result[name]['fit'])|set(validation)|set(test))==432
        assert not set(result[name]['fit'])&set(validation)
    return result

def context(market):
    """Store price-only information once per zone, including unexecuted tails.

    Action examples use delivery_month_index; losses only on executed hours
    assigned to the requested split. Initial direct-service hours have event=-1.
    Rank is one-based with earlier UTC breaking ties; remaining hours include
    the current hour, as does the remaining price mean.
    """
    n=len(market.utc);events=market.windows();dates=market.dates
    day_names,day_starts,day_counts=np.unique(dates,return_index=True,return_counts=True)
    tz=ZoneInfo(ZONES[market.zone]);day_end=day_starts+day_counts
    complete=[]
    for d,a,b in zip(day_names,day_starts,day_end,strict=True):
        date=datetime.fromisoformat(d).date()
        left=int(datetime.combine(date,time(0),tz).timestamp())
        right=int(datetime.combine(date+timedelta(days=1),time(0),tz).timestamp())
        complete.append(int(market.utc[a])==left and int(market.utc[b-1])+3600==right)
    complete=np.array(complete)
    assert complete.all(),'No incomplete local delivery day permitted in descriptors'
    day_price_sum=np.add.reduceat(market.prices,day_starts)
    day_spread=np.maximum.reduceat(market.prices,day_starts)-np.minimum.reduceat(market.prices,day_starts)
    months=dates.astype('U7');month_names,month_starts,month_counts=np.unique(months,return_index=True,return_counts=True)
    ids=groups();month_group=np.array([ids.index(f'{market.zone}:{m}') for m in month_names],dtype=np.int16)
    delivery_month=np.repeat(np.arange(72,dtype=np.int8),month_counts)
    def descriptor(mask):
        return [float(day_price_sum[mask].sum()/day_counts[mask].sum()),float(day_spread[mask].mean())]
    monthly_context=np.array([descriptor(np.char.startswith(day_names,m)) for m in month_names])
    starts=np.array([e['start'] for e in events],dtype=np.int32)
    ends=np.array([e['end'] for e in events],dtype=np.int32)
    executes=np.array([e['execute_end'] for e in events],dtype=np.int32)
    offsets=np.r_[0,np.cumsum(ends-starts)].astype(np.int32)
    hourly=np.empty((offsets[-1],4));event_context=np.empty((len(events),2));context_bounds=[]
    hour_event=np.full(n,-1,dtype=np.int16);hour_plan=np.full(n,-1,dtype=np.int32)
    for j,e in enumerate(events):
        a,b,x=e['start'],e['end'],e['execute_end'];price=market.prices[a:b];L=b-a
        rank=np.empty(L,dtype=np.int16);rank[np.argsort(price,kind='stable')]=np.arange(1,L+1)
        remaining=np.arange(L,0,-1)
        hourly[offsets[j]:offsets[j+1]]=np.column_stack([price,rank/L,remaining,np.cumsum(price[::-1])[::-1]/remaining])
        event_month=dates[a][:7]
        mask=(day_names>=event_month+'-01')&(day_end<=b)
        assert mask.any()
        first=int(day_starts[mask][0]);last=int(day_end[mask][-1])
        assert np.all(market.publication_cutoff[first:last]<=e['event_utc'])
        event_context[j]=descriptor(mask);context_bounds.append([first,last])
        hour_event[a:x]=j;hour_plan[a:x]=offsets[j]+np.arange(x-a)
    assert np.all(hour_event[starts[0]:]>=0)
    return dict(utc=market.utc,price_EUR_MWh=market.prices,publication_cutoff_utc=market.publication_cutoff,
        month_names=month_names,month_starts=month_starts.astype(np.int32),month_hours=month_counts.astype(np.int16),
        month_group_id=month_group,delivery_month_index=delivery_month,monthly_context=monthly_context,
        event_start=starts,event_end=ends,event_execute_end=executes,event_utc=market.utc[starts],
        event_end_utc=np.array([e['end_utc'] for e in events],dtype=np.int64),event_offsets=offsets,
        event_context=event_context,event_context_bounds=np.array(context_bounds,dtype=np.int32),
        plan_price_features=hourly,hour_event_index=hour_event,hour_plan_index=hour_plan)

def pack_mode(plant,market,plan,replay,checkpoints,ctx):
    """Lossless compact hourly policy labels, monthly bills and carry-over."""
    n=len(market.utc);demand=1000*plant.D
    levels=plan['levels'];idx=np.searchsorted(levels,plan['nominal_kWh']).astype(np.uint8)
    assert np.array_equal(levels[idx],plan['nominal_kWh'])
    lengths=ctx['event_end']-ctx['event_start'];paths=[];last=[]
    for j,e in enumerate(plan['events']):
        p=np.array(e['planned_indices'],dtype=np.uint8);a,x=e['start'],e['execute_end']
        assert p[-1]==0
        assert np.array_equal(idx[a:x+1],p[:x-a+1])
        assert e['event_utc']==ctx['event_utc'][j]
        assert np.max(market.publication_cutoff[a:e['end']])<=e['event_utc']
        heat=demand+np.diff(levels[p])
        assert heat.min()>=-1e-8 and heat.max()<=plant.capacity_kW+1e-8
        assert not np.any((heat>1e-8)&(heat<plant.f*plant.capacity_kW-1e-8))
        paths.append(p[:-1]);last.append(p[-1])
    planned=np.concatenate(paths)
    action=np.diff(plan['nominal_kWh'])/demand
    assigned=ctx['hour_plan_index']>=0
    assert np.array_equal(idx[:-1][assigned],planned[ctx['hour_plan_index'][assigned]])
    assert not np.any((replay['command_kW']>1e-8)&(replay['command_kW']<plant.f*plant.capacity_kW-1e-8))
    rows=[]
    for a,h in zip(ctx['month_starts'],ctx['month_hours'],strict=True):
        sl=slice(a,a+h)
        rows.append([h,float(replay['heat_delivered'][sl].sum()),float(np.dot(market.prices[sl],replay['electric'][sl])/1000),
            *[float(replay[k][sl].sum()) for k in ('electric','hp_heat','hp_electric','tank_trim','hp_trim','wall_loss','rejected_heat','extended','interpolated')],
            max(float(np.max(np.abs(replay[k][sl]))) for k in ('system_residual','tank_residual','service_residual'))])
    monthly=np.array(rows);assert monthly.shape==(72,len(MONTH_FIELDS))
    assert np.allclose(monthly[:,1],ctx['month_hours']*demand,rtol=0,atol=1e-7*plant.D)
    return dict(monthly=monthly,electric_kWh=replay['electric'],nominal_index=idx,
        planned_inventory_index=planned,planned_terminal_index=np.array(last,dtype=np.uint8),
        action_target=action,checkpoint_hour=checkpoints['indices'],checkpoint_layers=checkpoints['layers'],
        final_layers=checkpoints['final_layers'],levels_kWh=levels)
