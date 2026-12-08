from dataclasses import asdict,replace
from pathlib import Path
import numpy as np
import time,json,hashlib,traceback,zipfile,os
from .model import Plant,UnsupportedCycle
from .chain import Engine,CycleTable,Market,schedule,simulate,ZONES
from .sampler import pack_mode as original_pack,MODES,MONTH_FIELDS
from .runtime import ROOT,WORK,stamp,sha,dump
PILOT=ROOT/'data';RUN=WORK/'S3b_dataset'
ENGINE=None;CYCLE=None;MARKETS={};CONTEXTS={}
def pack_mode(plant,market,plan,replay,checkpoints,ctx):
    original=original_pack(plant,market,plan,replay,checkpoints,ctx)
    result=original.copy()
    wanted=np.r_[ctx['month_starts'],len(market.utc)].astype(np.int32)
    indices=np.searchsorted(original['checkpoint_hour'],wanted)
    assert np.array_equal(original['checkpoint_hour'][indices],wanted)
    result['checkpoint_hour']=original['checkpoint_hour'][indices]
    result['checkpoint_layers']=original['checkpoint_layers'][indices]
    assert result['checkpoint_layers'].shape==(73,128)
    assert np.array_equal(result['checkpoint_layers'][-1],original['final_layers'])
    # All other arrays are the exact original objects, with unchanged values/dtypes.
    for key in original:
        if key not in ('checkpoint_hour','checkpoint_layers'):assert result[key] is original[key]
    return result

def run_case(spec):
    cpu=time.process_time();wall=time.monotonic();plant=Plant(**spec['plant']);zone=spec['zone'];prefix=f'p{spec["plant_id"]:04d}_{zone}'
    folder=STAGING;path=folder/(prefix+'.npz');assert not path.exists()
    result=dict(**spec,started=stamp(),modes={},pid=os.getpid());arrays={};status=np.full((72,4),2,dtype=np.uint8)
    if zone not in MARKETS:
        MARKETS[zone]=Market.load(zone)
        with np.load(PILOT/'common'/f'{zone}.npz') as f:CONTEXTS[zone]={k:f[k] for k in f.files}
    market,ctx=MARKETS[zone],CONTEXTS[zone]
    for index,mode in enumerate(MODES):
        p=replace(plant,r=1,h=0) if mode=='direct' else replace(plant,h=0) if mode=='oversized_no_tank' else plant
        record=dict(mode=mode,plant=asdict(p));t0=time.process_time()
        try:
            plan=schedule(ENGINE,p,market,CYCLE,'rule' if mode=='fixed' else 'teacher',(4,4))
            replay,checkpoints=simulate(ENGINE,p,market,plan,CYCLE)
            packed=pack_mode(p,market,plan,replay,checkpoints,ctx)
            arrays.update({mode+'__'+k:v for k,v in packed.items()})
            status[:,index]=0
            record.update(status='complete',hours=len(market.utc),replans=len(plan['events']),
                max_closure_kWh=float(packed['monthly'][:,-1].max()),subminimum_hours=0,publication_violations=0)
        except Exception as exc:
            infeasible=isinstance(exc,UnsupportedCycle) or (isinstance(exc,RuntimeError) and str(exc).startswith('Replay failure 3 '))
            record.update(status='infeasible' if infeasible else 'error',error=repr(exc),traceback=traceback.format_exc())
            status[:,index]=1 if infeasible else 2
            arrays[mode+'__monthly']=np.full((72,len(MONTH_FIELDS)),np.nan)
            if isinstance(exc,UnsupportedCycle):record['cycle_failure']=exc.record
            if hasattr(exc,'partial_raw'):
                arrays[mode+'__failed_partial_raw']=exc.partial_raw;arrays[mode+'__failed_state']=exc.final_state
                record['failed_hour']=exc.failed_hour
        record['cpu_seconds']=time.process_time()-t0;result['modes'][mode]=record
    arrays['mode_status']=status
    bills=np.column_stack([arrays[m+'__monthly'][:,2] for m in MODES])
    # Keep signed amounts; no ratio or fitted/held-out performance selection.
    arrays['bills_EUR']=bills
    arrays['saving_EUR']=bills[:,0,None]-bills
    arrays['oversizing_EUR']=bills[:,0]-bills[:,1]
    arrays['storage_EUR']=bills[:,1,None]-bills
    arrays['parameters']=np.array(list(asdict(plant).values()))
    arrays['row_id']=spec['plant_id']*432+ctx['month_group_id'].astype(np.int32)
    temporary=path.with_suffix('.partial')
    with temporary.open('wb') as stream:np.savez_compressed(stream,**arrays)
    temporary.replace(path)
    result.update(status='error' if np.any(status==2) else 'complete',cpu_seconds=time.process_time()-cpu,
        wall_seconds=time.monotonic()-wall,ended=stamp(),artifact_sha256=sha(path),artifact_bytes=path.stat().st_size)
    dump(RECORDS/(prefix+'.json'),result)
    return result

def assemble(block,results):
    path=RUN/'blocks'/(block+'.npz');tmp=path.with_suffix('.partial')
    # A complete block with no final record after interruption is verified against
    # intact staging before it is accepted. Never overwrite an existing chunk.
    if not path.exists():
        with zipfile.ZipFile(tmp,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6,allowZip64=True) as out:
            for record in sorted(results,key=lambda r:(r['plant_id'],r['zone'])):
                prefix=f'p{record["plant_id"]:04d}_{record["zone"]}'
                part=RUN/'staging'/block/(prefix+'.npz');assert sha(part)==record['artifact_sha256']
                with zipfile.ZipFile(part) as source:
                    for name in sorted(source.namelist()):out.writestr(prefix+'__'+name,source.read(name))
        tmp.replace(path)
    with zipfile.ZipFile(path) as combined:
        assert combined.testzip() is None
        for record in results:
            prefix=f'p{record["plant_id"]:04d}_{record["zone"]}'
            part=RUN/'staging'/block/(prefix+'.npz');assert sha(part)==record['artifact_sha256']
            with zipfile.ZipFile(part) as source:
                for name in source.namelist():
                    assert hashlib.sha256(source.read(name)).digest()==hashlib.sha256(combined.read(prefix+'__'+name)).digest()
    return path
