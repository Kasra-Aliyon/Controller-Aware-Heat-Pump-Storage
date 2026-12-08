"""Recompute publication summaries from the included saved observations."""
from pathlib import Path
import argparse, json, shutil, sys, time
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
import numpy as np
import pandas as pd
from p01.economics import investment

def s1(out):
    d=pd.read_csv(ROOT/'data/rows/base_comparison.csv')
    rows=[]
    for (zone,period),g in d.groupby(['zone','period'],sort=False):
        a=g[g['mode']=='teacher'].iloc[0];b=g[g['mode']=='fixed-4/4'].iloc[0]
        rows.append(dict(zone=zone,period=period,controller_tank_increment_EUR=a.NPV_EUR-a.no_tank_NPV_EUR,
                         fixed_tank_increment_EUR=b.NPV_EUR-b.no_tank_NPV_EUR,
                         total_saving_EUR=a.annual_saving_EUR,oversizing_EUR=a.oversizing_saving_EUR,storage_EUR=a.storage_saving_EUR))
        assert np.isclose(a.annual_saving_EUR,a.oversizing_saving_EUR+a.storage_saving_EUR,atol=1e-8)
    result=pd.DataFrame(rows);result.to_csv(out/'base_economics.csv',index=False)
    # Table 2 uses the already rounded Table S2 cells, as recorded in its provenance.
    t=pd.read_csv(ROOT/'results/tables/Table_S2.csv',keep_default_na=False)
    summary=result[result.period.isin(['full_sequence','without_2022'])]
    assert len(summary)==12 and (summary.controller_tank_increment_EUR>0).all()
    return {'zone_periods':len(result),'positive_tank_increments_in_combined_periods':int((summary.controller_tank_increment_EUR>0).sum())}

def s3(out):
    from p01.sampler import sample,splits
    unit,values,names=sample()
    with np.load(ROOT/'data/plants.npz') as a:
        np.testing.assert_array_equal(values,a['parameters'])
    for fold,ss in splits().items():
        for kind,ids in ss.items():
            assert ids==(ROOT/'data/splits'/f'{fold}_{kind}.txt').read_text().splitlines()
    pd.DataFrame(values,columns=names).to_csv(out/'plants.csv',index=False)
    coverage=json.loads((ROOT/'data/rows/coverage.json').read_text())
    assert sum(coverage['category_counts'].values())*72==coverage['unavailable_monthly_labels']
    return {'plants':len(values),'declared_monthly_observations':len(values)*432,'available_monthly_observations':len(values)*432-coverage['unavailable_monthly_labels']}

def s4(out):
    errors=[];decisions=[];dist=[]
    for p in sorted((ROOT/'data/rows').glob('annual_*.csv.gz')):
        g=pd.read_csv(p);split=g['split'].iloc[0];seed=int(g.seed.iloc[0])
        valid=np.isfinite(g[['NPV_prediction','NPV_simulated','NPV_no_tank']]).all(axis=1)
        old=np.isfinite(g.saving_relative_error)&np.isfinite(g.breakeven_relative_error)
        np.testing.assert_array_equal(valid,old)
        v=g[valid];s=v[v.storage_simulated>0]
        delta=(s.storage_prediction-s.storage_simulated)/s.storage_simulated
        row=dict(split=split,seed=seed,declared=len(g),total_scored=len(v),total_unavailable=len(g)-len(v),
                 tank_positive_scored=len(s),storage_nonpositive=int((v.storage_simulated<=0).sum()),storage_unavailable=len(g)-len(v),
                 median_total_relative_error=float(v.saving_relative_error.median()),median_breakeven_relative_error=float(v.breakeven_relative_error.median()),
                 median_tank_relative_error=float(delta.abs().median()),median_tank_signed_relative_bias=float(delta.median()),
                 median_tank_share_total_saving=float((v.storage_simulated/v.saving_simulated).median()),tank_share_n=len(v))
        errors.append(row)
        a=np.sign(v.NPV_prediction-v.NPV_no_tank);b=np.sign(v.NPV_simulated-v.NPV_no_tank)
        c=np.sign(v.NPV_prediction);d=np.sign(v.NPV_simulated)
        decisions.append(dict(split=split,seed=seed,scored=len(v),tank_agree=int((a==b).sum()),tank_disagree=int((a!=b).sum()),
            tank_positive=int((b>0).sum()),project_agree=int((c==d).sum()),project_disagree=int((c!=d).sum()),
            tank_decision_agreement_percent=100*float((a==b).mean()),tank_always_yes_percent=100*float((b>0).mean()),project_sign_agreement_percent=100*float((c==d).mean())))
        for label,x in [('total',v.saving_relative_error),('break_even',v.breakeven_relative_error),('tank',delta.abs())]:
            dist.append(dict(split=split,seed=seed,quantity=label,**dict(zip(['p10','median','p90'],x.quantile([.1,.5,.9]).tolist()))))
    for rows,name in [(errors,'prediction_summary'),(decisions,'decision_agreement')]:
        got=pd.DataFrame(rows).sort_values(['split','seed']).reset_index(drop=True)
        expected=pd.read_csv(ROOT/'results'/f'{name}.csv').sort_values(['split','seed']).reset_index(drop=True)
        for c in got:
            if c=='split':assert got[c].equals(expected[c])
            else:np.testing.assert_allclose(got[c],expected[c],rtol=1e-12,atol=1e-12)
        got.to_csv(out/f'{name}.csv',index=False)
    # All distribution summaries are kept together in the supplementary output.
    pd.DataFrame(dist).to_csv(out/'Table_S3_recomputed.csv',index=False)
    return {'split_seed_summaries':len(errors),'economic_observations_per_seed':{r['split']:r['scored'] for r in decisions}}

def s5a(out):
    d=pd.read_csv(ROOT/'data/rows/sizing.csv')
    ratio=d.simulated_selected_NPV_EUR/d.simulated_best_grid_NPV_EUR
    d.assign(design_NPV_fraction=ratio).to_csv(out/'sizing.csv',index=False)
    return dict(cases=len(d),positive_proposed=int((d.simulated_selected_NPV_EUR>0).sum()),median_NPV_fraction=float(ratio.median()),grid_optima_at_8h=int((d.simulated_best_h==8).sum()))

def s5b(out):
    d=pd.read_csv(ROOT/'data/rows/annual_shap.csv');features=[c[4:] for c in d if c.startswith('phi_')]
    residual=d.prediction_EUR-d.baseline_EUR-d[['phi_'+c for c in features]].sum(axis=1)
    assert np.abs(residual).max()<1e-7
    rows=[dict(feature=c,mean_absolute_attribution=float(d['phi_'+c].abs().mean())) for c in features]
    ranking=pd.DataFrame(rows).sort_values('mean_absolute_attribution',ascending=False).reset_index(drop=True)
    ranking['rank']=np.arange(1,len(ranking)+1)
    old=pd.read_csv(ROOT/'results/shap_ranking.csv');old=old[old.period=='all_held_out'].sort_values('rank').reset_index(drop=True)
    assert list(ranking.feature)==list(old.feature)
    np.testing.assert_allclose(ranking.mean_absolute_attribution,old.mean_absolute_attribution,rtol=1e-12,atol=1e-8)
    ranking.to_csv(out/'economic_shap_ranking.csv',index=False)
    return dict(annual_observations=len(d),features=len(features),leading_feature=ranking.feature.iloc[0])

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('stage',choices=['S1','S3','S4','S5a','S5b','all']);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    if a.output.exists():raise SystemExit('Choose a new output directory to preserve previous reproductions.')
    a.output.mkdir(parents=True);start=time.perf_counter();records={}
    for name,fn in [('S1',s1),('S3',s3),('S4',s4),('S5a',s5a),('S5b',s5b)]:
        if a.stage in [name,'all']:records[name]=fn(a.output)
    # Published tables retain their audited text, precision and order.
    shutil.copytree(ROOT/'results/tables',a.output/'tables')
    records['elapsed_seconds']=time.perf_counter()-start
    (a.output/'reproduction.json').write_text(json.dumps(records,indent=2)+'\n');print(json.dumps(records,indent=2))
if __name__=='__main__':main()
