from pathlib import Path
import sys,tempfile,unittest
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
import numpy as np
import pandas as pd
from p01.runtime import verify_inputs
from p01.model import Plant,UnsupportedCycle,PartLoad
from p01.chain import Engine,CycleTable,Market,schedule,simulate,accounts
from p01.economics import investment

class PackageTests(unittest.TestCase):
    def test_input_hashes(self):verify_inputs()
    def test_sampler_and_splits(self):
        from p01.sampler import sample,splits
        _,p,_=sample()
        with np.load(ROOT/'data/plants.npz') as a:np.testing.assert_array_equal(p,a['parameters'])
        for name,s in splits().items():
            self.assertFalse(set(s['fit'])&set(s['validation']))
            self.assertFalse(set(s['fit'])&set(s['test']))
            for kind,ids in s.items():self.assertEqual(ids,(ROOT/'data/splits'/f'{name}_{kind}.txt').read_text().splitlines())
    def test_clock(self):
        m=Market.load('FI');events=m.windows();lengths=np.diff([e['event_utc'] for e in events])/3600
        self.assertIn(23,lengths);self.assertIn(25,lengths)
        for e in events:self.assertLessEqual(m.publication_cutoff[e['start']:e['end']].max(),e['event_utc'])
    def test_cycle_guards(self):
        t=CycleTable(ROOT/'data/cycle_table.npz');self.assertGreater(t.at(120,60,60),0)
        with self.assertRaises((UnsupportedCycle,ValueError)):t.at(130,40,60)
        with self.assertRaises(ValueError):PartLoad().power(Plant(),1)
    def test_economics_independent(self):
        annual=np.array([10000.,-5000.,22000.]);hp=150000.;tank=22840.170500522276
        discounted=sum((annual[(year-1)%3]-.02*(hp+tank)-(hp if year==25 else 0)+(.4*hp if year==40 else 0))/1.05**year for year in range(1,41))-hp-tank
        self.assertAlmostEqual(investment(annual,hp,tank)['NPV_EUR'],discounted,places=7)
    def test_saved_model_implementations(self):
        import torch
        from p01.inference import load_model
        from p01.shapley import Network
        net,sc=load_model();other=Network()
        with np.load(ROOT/'data/models/receiving_rows.npz') as a:x=a['money_x'][:12];hours=a['hours'][:12]
        with torch.no_grad():y=net.money(torch.from_numpy((x-sc['xmean'])/sc['xscale'])).numpy()
        y=(y*sc['yscale'].item()+sc['ymean'].item())*x[:,0]*hours
        np.testing.assert_allclose(y,other.money(x,hours),rtol=1e-12,atol=1e-8)
        self.assertEqual(sum(p.numel() for p in net.parameters()),2098)
    def test_exact_shapley_saved_row(self):
        from p01.shapley import Network,shapley
        n=Network()
        with np.load(ROOT/'data/models/receiving_rows.npz') as a:x=a['money_x'][0];hours=a['hours'][0]
        with np.load(ROOT/'data/models/backgrounds.npz') as a:bg=a['money_x']
        self.assertEqual(bg.shape,(64,11));v=n.coalition_money(x,bg,hours);phi=shapley(v,11)
        self.assertEqual(len(v),2048);self.assertLess(abs(v[-1]-v[0]-phi.sum()),1e-7)
    def test_saved_base_physics(self):
        # Replay an existing complete FI base trajectory; no added scientific case.
        m=Market.load('FI');table=CycleTable(ROOT/'data/cycle_table.npz');plant=Plant()
        with tempfile.TemporaryDirectory() as tmp:
            e=Engine(tmp);plan=schedule(e,plant,m,table);out,ck=simulate(e,plant,m,plan,table)
        saved=pd.read_csv(ROOT/'data/rows/base_comparison.csv');saved=saved[(saved.zone=='FI')&(saved['mode']=='teacher')].set_index('period')
        for row in accounts(plant,m,out):
            self.assertAlmostEqual(row['NPV_EUR'],float(saved.loc[row['period'],'NPV_EUR']),places=5)
        for event in plan['events']:self.assertEqual(event['planned_indices'][-1],0)
        self.assertLess(np.abs(out['system_residual']).max(),1e-7)

if __name__=='__main__':unittest.main()
