"""P01 v2+A1 rolling dispatch, guarded cycle interpolation and stratified replay.

All prices are delivery-hour EUR/MWh; thermal/electric time-integrated outputs
are kWh. No forecast, terminal inventory cash credit or physical-state reset.
"""
from dataclasses import dataclass
from datetime import datetime, time, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo
import ctypes
import math
import subprocess
import numpy as np
from .model import Plant, PartLoad, UnsupportedCycle
from .economics import capital, report_periods

HERE = Path(__file__).resolve().parent
ZONES = {'FI':'Europe/Helsinki','DE-LU':'Europe/Berlin','FR':'Europe/Paris',
         'NL':'Europe/Amsterdam','DK1':'Europe/Copenhagen','SE4':'Europe/Stockholm'}
BRUSSELS = ZoneInfo('Europe/Brussels')
NAMES = ('hp_heat','hp_electric','source_heat','tank_trim','hp_trim','rejected_heat',
         'wall_loss','tank_in','tank_out','stored','heat_delivered','energy_error',
         'service_error','backup_peak','return_mean','return_min','return_max','draw_min')


def ptr(value):
    return ctypes.c_void_p(value.ctypes.data) if value is not None else None


class Engine:
    def __init__(self, build_directory):
        build = Path(build_directory); build.mkdir(parents=True, exist_ok=True)
        self.command = ['/usr/bin/cc','-O3','-shared','-fPIC',str(HERE/'engine.c'),'-o',str(build/'engine.so')]
        subprocess.run(self.command, check=True, capture_output=True)
        self.lib = ctypes.CDLL(str(build/'engine.so'))
        self.lib.plan_window.argtypes = [ctypes.c_int]*3 + [ctypes.c_void_p]*3
        self.lib.rule_window.argtypes = [ctypes.c_int]*3 + [ctypes.c_void_p]*3
        self.lib.replay_tank.argtypes = [ctypes.c_int]*5 + [ctypes.c_double]*10 + [ctypes.c_void_p]*8


class CycleTable:
    def __init__(self, path):
        self.path = Path(path)
        with np.load(path) as a:
            self.axes = [a[k].copy() for k in ('T','S','R')]
            self.cop = a['COP'].copy(); self.feasible = a['feasible'].copy()
            self.computed = a['computed'].copy()
        self.anchor = self.at(120.,60.,60.)

    @staticmethod
    def weights(axis, x):
        if not np.isfinite(x) or x < axis[0] or x > axis[-1]:
            raise ValueError(f'Temperature {x} outside table axis [{axis[0]}, {axis[-1]}]')
        i = min(int(np.searchsorted(axis,x,side='right')-1),len(axis)-1)
        if x == axis[i]:
            return [(i,1.)]
        w = (x-axis[i])/(axis[i+1]-axis[i])
        return [(i,1-w),(i+1,w)]

    def at(self,T,S,R):
        value = 0.
        for i,wi in self.weights(self.axes[0],T):
            for j,wj in self.weights(self.axes[1],S):
                for k,wk in self.weights(self.axes[2],R):
                    if not self.computed[i,j,k] or not self.feasible[i,j,k] or not np.isfinite(self.cop[i,j,k]):
                        raise UnsupportedCycle(dict(T=T,S=S,R=R,violated=['infeasible_or_missing_interpolation_corner'],
                                                    constraints={'corner': [float(self.axes[0][i]),float(self.axes[1][j]),float(self.axes[2][k])]}))
                    value += wi*wj*wk*self.cop[i,j,k]
        return float(value)

    def return_slice(self,T,S):
        result = np.full(len(self.axes[2]),np.nan)
        for i,R in enumerate(self.axes[2]):
            try: result[i] = self.at(T,S,float(R))/self.anchor
            except UnsupportedCycle: pass
        return np.ascontiguousarray(result)


@dataclass
class Market:
    zone: str
    utc: np.ndarray
    prices: np.ndarray
    dates: np.ndarray
    publication_cutoff: np.ndarray

    @classmethod
    def load(cls,zone):
        data = np.loadtxt(HERE.parents[1]/'data/prices'/f'{zone}.csv.gz',delimiter=',',skiprows=1)
        utc = data[:,0].astype(np.int64)
        if not np.all(np.diff(utc)==3600):raise ValueError('Non-hourly or missing price timestamps')
        tz = ZoneInfo(ZONES[zone])
        local = [datetime.fromtimestamp(int(t),tz) for t in utc]
        dates = np.array([t.date().isoformat() for t in local])
        # Conservative information cutoff assumed by the protocol, not an
        # assertion of an observed exchange publication timestamp in the CSV.
        cutoff = {d:int(datetime.combine(datetime.fromisoformat(d).date()-timedelta(days=1),
                                         time(13),BRUSSELS).timestamp()) for d in np.unique(dates)}
        published = np.array([cutoff[d] for d in dates],dtype=np.int64)
        return cls(zone,utc,np.ascontiguousarray(data[:,1]),dates,published)

    def windows(self):
        end_of_record = int(self.utc[-1])+3600
        starts = [i for i,t in enumerate(self.utc) if datetime.fromtimestamp(int(t),BRUSSELS).hour==13]
        events = []
        tz = ZoneInfo(ZONES[self.zone])
        for i in starts:
            event = datetime.fromtimestamp(int(self.utc[i]),BRUSSELS)
            local_date = event.astimezone(tz).date()
            end_utc = int(datetime.combine(local_date+timedelta(days=2),time(0),tz).timestamp())
            if end_utc > end_of_record:continue
            end = int(np.searchsorted(self.utc,end_utc))
            if end_utc != (int(self.utc[end]) if end<len(self.utc) else end_of_record):
                raise ValueError('Planning endpoint not an hourly delivery boundary')
            events.append(dict(start=i,end=end,event_utc=int(self.utc[i]),end_utc=end_utc))
        if not events or events[-1]['end'] != len(self.utc):
            raise ValueError('Record does not end at a complete published-window boundary')
        for j,event in enumerate(events):
            event['execute_end'] = events[j+1]['start'] if j+1<len(events) else event['end']
            if event['execute_end']>event['end']:raise ValueError('Prefix exceeds available plan')
            if np.any(self.publication_cutoff[event['start']:event['end']]>event['event_utc']):
                raise ValueError('Plan requires unpublished prices')
        return events


def transitions(plant,table,shape):
    demand = 1000*plant.D
    levels = np.linspace(0,1000*plant.D*plant.h,81) if plant.h>0 else np.array([0.])
    move = levels[None,:]-levels[:,None]
    heat = demand+move
    heat[np.abs(heat)<1e-10*demand] = 0
    ok = (heat==0)|((heat>=plant.f*plant.capacity_kW-1e-8)&(heat<=plant.capacity_kW+1e-8))
    energy = np.full(move.shape,-1.)
    active = ok & (heat>0)
    fractions = np.clip(heat[active]/plant.capacity_kW,0,1)
    cop,_,_ = shape.measured_shape(fractions,plant.b)
    lift = table.at(plant.T,plant.S,60)/table.anchor
    energy[active] = heat[active]/(cop*lift)+.02*np.maximum(-move[active],0)
    energy[ok & (heat==0)] = .02*np.maximum(-move[ok & (heat==0)],0)
    if not np.all(np.diag(energy)>=0):raise ValueError('Standstill at demand is unavailable')
    return levels,np.ascontiguousarray(energy)


def window_plan(engine,prices,energy,opening,controller='teacher',pair=(4,4)):
    prices = np.ascontiguousarray(prices/1000,dtype=np.float64)
    n = energy.shape[0]; path = np.full(len(prices)+1,-1,dtype=np.int32)
    if controller == 'teacher':
        status = engine.lib.plan_window(n,len(prices),int(opening),ptr(prices),ptr(energy),ptr(path))
    elif controller == 'rule':
        k,m = pair
        if (k,m) not in [(0,0)]+[(k,m) for k in (2,4,8) for m in (2,4,8)]:raise ValueError('Undeclared rule')
        direction = np.zeros(len(prices),dtype=np.int32)
        order = np.argsort(prices,kind='stable')
        if k:direction[order[:k]] = 1
        if m:direction[order[-m:]] = -1
        status = engine.lib.rule_window(n,len(prices),int(opening),ptr(direction),ptr(energy),ptr(path))
    else:raise ValueError('Unknown controller')
    if status:raise ValueError(f'No feasible {controller} window, code={status}, opening={opening}, pair={pair}')
    if path[-1]!=0 or np.any(path<0):raise RuntimeError('Invalid terminal path')
    return path


def schedule(engine,plant,market,table,controller='teacher',pair=(4,4)):
    shape = PartLoad(); levels,energy = transitions(plant,table,shape)
    events = market.windows()
    path = np.zeros(len(market.utc)+1,dtype=np.int32)
    for event in events:
        a,b,e = event['start'],event['end'],event['execute_end']
        proposed = window_plan(engine,market.prices[a:b],energy,path[a],controller,pair)
        path[a:e+1] = proposed[:e-a+1]
        event.update(opening_index=int(proposed[0]),prefix_end_index=int(proposed[e-a]),
                     terminal_index=int(proposed[-1]),planned_indices=proposed.tolist())
    nominal = levels[path]
    return dict(nominal_kWh=nominal,move_kW=np.diff(nominal),events=events,
                controller=controller,pair=pair,levels=levels)


def geometry(volume):
    if volume==0:return 0.,0.,0.
    diameter=(4*volume/(math.pi*1.5))**(1/3)
    height=1.5*diameter
    return height,diameter,math.pi*diameter*(height+diameter/2)


def simulate(engine,plant,market,plan,table,initial_state=None):
    move = np.ascontiguousarray(plan['move_kW'],dtype=np.float64)
    demand = 1000*plant.D;heat = demand+move
    heat[np.abs(heat)<1e-10*demand] = 0
    shape,extended,interpolated = PartLoad().measured_shape(np.clip(heat/plant.capacity_kW,0,1),plant.b)
    shape = np.ascontiguousarray(shape)
    ratio = table.return_slice(plant.T,plant.S)
    n = 128;state = np.full(n,60.) if initial_state is None else np.array(initial_state,dtype=np.float64,copy=True)
    if state.shape!=(n,):raise ValueError('128 tank layers required')
    month_starts = np.flatnonzero(np.r_[True,market.dates[1:].astype('U7')!=market.dates[:-1].astype('U7')])
    checkpoints = np.array(sorted({0,len(move),*month_starts,*[e[k] for e in plan['events'] for k in ('start','execute_end')]}),dtype=np.int32)
    snapshots = np.empty((len(checkpoints),n));raw = np.full((len(move),len(NAMES)),np.nan)
    failed = np.full(2,-1,dtype=np.int32)
    height,diameter,_ = geometry(plant.volume_m3)
    U = 2/geometry(.5)[2]*plant.u
    opening_store = (state.sum()-60*n)*(1000*plant.D*plant.h)/((plant.T-60)*n)
    status = engine.lib.replay_tank(len(move),n,24,len(ratio),len(checkpoints),
        demand,plant.T,1000*plant.D*plant.h,height,diameter,U,plant.alpha,
        float(table.axes[2][0]),plant.f*plant.capacity_kW,plant.capacity_kW,
        *(ptr(a) for a in (move,shape,ratio,checkpoints,state,raw,snapshots,failed)))
    if status:
        error = RuntimeError(f'Replay failure {status} at hour/substep {failed.tolist()}, plant={plant}')
        error.failed_hour=int(failed[0]);error.partial_raw=raw;error.final_state=state
        raise error
    out = dict(zip(NAMES,raw.T))
    out['electric'] = out['hp_electric']+out['tank_trim']+out['hp_trim']
    out['command_kW'] = heat;out['extended'] = extended;out['interpolated'] = interpolated
    # Independent first-law residual from metered source, electric and heat flows.
    change = np.diff(np.r_[opening_store,out['stored']])
    out['system_residual'] = out['source_heat']+out['electric']-out['heat_delivered']-change-out['wall_loss']-out['rejected_heat']
    out['tank_residual'] = change-out['tank_in']+out['tank_out']+out['wall_loss']
    out['service_residual'] = out['heat_delivered']-demand
    tolerance = 1e-7*plant.D
    for key in ('system_residual','tank_residual','service_residual'):
        if not np.isfinite(out[key]).all() or np.max(np.abs(out[key]))>tolerance:
            raise RuntimeError(f'{key} exceeds protocol closure tolerance')
    direct_cop = float(PartLoad().measured_shape(1.,plant.b)[0])*table.at(plant.T,plant.S,60)/table.anchor
    out['direct_electric'] = np.full(len(move),demand/direct_cop)
    return out,dict(indices=checkpoints,layers=snapshots,final_layers=state,opening_store=opening_store)


def accounts(plant,market,replay,hp_EUR_kW=300.,tank_USD_m3=1250.):
    starts = np.flatnonzero(np.r_[True,market.dates[1:].astype('U4')!=market.dates[:-1].astype('U4')])
    years = market.dates[starts].astype('U4').astype(int)
    direct = np.add.reduceat(market.prices*replay['direct_electric']/1000,starts)
    project = np.add.reduceat(market.prices*replay['electric']/1000,starts)
    delta,tank = capital(plant,hp_EUR_kW,tank_USD_m3)
    return report_periods(years,direct,project,delta,tank)
