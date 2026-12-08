from pathlib import Path
import argparse,sys,os
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);a=p.parse_args();OUT=a.output
if OUT.exists():raise SystemExit('Choose a new figure directory')
OUT.mkdir(parents=True);os.environ.setdefault('MPLCONFIGDIR',str(OUT/'mplcache'))
os.environ.setdefault('XDG_CACHE_HOME',str(OUT/'cache'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch,FancyArrowPatch
from matplotlib.colors import TwoSlopeNorm
from matplotlib.ticker import FuncFormatter
import numpy as np,pandas as pd
from p01.figstyle import apply,save,panel,WIDTH,INK,MUTED,GRID,BLUE,ORANGE,GREEN,PURPLE
apply()
ZONES=['FI','DE-LU','FR','NL','DK1','SE4']
def moneyaxis(ax,axis='y'):getattr(ax,axis+'axis').set_major_formatter(FuncFormatter(lambda x,pos:f'{x:,.0f}'))
def grid(ax):ax.grid(axis='y',zorder=0);ax.set_axisbelow(True)
DATA=ROOT/'results/plot_data'
base=pd.read_csv(DATA/'Figure_2.csv');inc=pd.read_csv(DATA/'Figure_2_tank_increment.csv')
sz=pd.read_csv(ROOT/'data/rows/sizing.csv');ranks=pd.read_csv(ROOT/'results/shap_ranking.csv');shap=pd.read_csv(ROOT/'data/rows/annual_shap.csv')
# Figure 1: study chain and rolling information clock. Schematic spacing is not a duration scale.
fig=plt.figure(figsize=(WIDTH['double'],4.9));ax=fig.add_axes([.035,.34,.93,.61]);ax.axis('off');panel(ax,'a','Controller-aware economic screening')
labels=['Real day-ahead prices\n6 zones · 2019–2024','Heat-pump physics\nMeasured part-load shapes','Stratified hot-water tank\nMixing, losses and\nelectric trim','Daily rolling optimizer\nHourly charge, hold\nor discharge','Hourly bills and economics\nOversizing + storage saving','2,000-plant dataset\nContinuous simulated\noperation','Light neural model\n11 economic inputs','Economic answers\nSaving, NPV, rough size\nand value drivers']
pos=[(.005,.62),(.265,.62),(.525,.62),(.785,.62),(.785,.09),(.525,.09),(.265,.09),(.005,.09)]
for i,((x,y),label) in enumerate(zip(pos,labels)):
 color=GREEN if i in [3,4] else BLUE if i in [6,7] else MUTED
 ax.add_patch(FancyBboxPatch((x,y),.21,.26,boxstyle='round,pad=0.006',lw=1,edgecolor=color,facecolor='white'))
 ax.text(x+.105,y+.13,label,ha='center',va='center',fontsize=8)
 if i<7:
  if i<3:start=(x+.218,y+.13);end=(pos[i+1][0]-.008,y+.13)
  elif i==3:start=(x+.105,y-.012);end=(x+.105,.37)
  else:start=(x-.008,y+.13);end=(pos[i+1][0]+.218,y+.13)
  ax.add_patch(FancyArrowPatch(start,end,arrowstyle='-|>',mutation_scale=9,color=MUTED,lw=1,clip_on=False))
ax.set_xlim(-.015,1.015);ax.set_ylim(-.02,1.02)
ax=fig.add_axes([.10,.08,.82,.20]);panel(ax,'b','Rolling plan and continuous tank state');ax.axis('off');ax.set_xlim(-.02,1.02);ax.set_ylim(-.45,1.4)
ax.plot([0,1],[.8,.8],color=MUTED,lw=2);ax.plot([0,.66],[.8,.8],color=GREEN,lw=5,solid_capstyle='butt')
for x,text in [(0,'Today, 13:00'),(.66,'Next day, 13:00'),(1,'Next delivery-day end')]:
 ax.plot([x,x],[.67,.93],color=INK,lw=.8);ax.text(x,.48,text,ha='center',va='top',fontsize=8)
ax.text(.33,1.04,'Execute this prefix',ha='center',fontsize=8,color=GREEN);ax.text(.84,1.04,'Planned tail',ha='center',fontsize=8)
ax.text(.5,-.05,'Replan at 13:00 Europe/Brussels local time; use already published prices.',ha='center',fontsize=8)
ax.text(.5,-.38,'Tank state carries over. Empty nominal inventory is required only at the planning endpoint.',ha='center',fontsize=8)
save(fig,OUT/'Figure_1')
# Figure 2: signed base economics, including every individual year.
fig,axs=plt.subplots(2,2,figsize=(WIDTH['double'],6.3));fig.subplots_adjust(left=.095,right=.985,bottom=.10,top=.95,wspace=.31,hspace=.46)
opt=base[base['mode']=='Daily rolling optimizer'];years=[str(y) for y in range(2019,2025)]
for ax,col,letter,title in [(axs[0,0],'annual_saving_EUR','a','Annual electricity saving (EUR/year)')]:
 vals=np.array([[float(opt[(opt.zone==z)&(opt.period==yr)].iloc[0][col]) for yr in years] for z in ZONES])
 norm=TwoSlopeNorm(vcenter=0,vmin=vals.min(),vmax=vals.max()) if vals.min()<0 else None
 im=ax.imshow(vals,aspect='auto',cmap='RdBu' if norm else 'viridis',norm=norm)
 ax.set_xticks(range(6),years);ax.set_yticks(range(6),ZONES);ax.tick_params(length=0);panel(ax,letter,title)
 for i in range(6):
  for j in range(6):
   rgba=im.cmap(im.norm(vals[i,j]));lum=.2126*rgba[0]+.7152*rgba[1]+.0722*rgba[2]
   ax.text(j,i,f'{vals[i,j]:,.0f}',ha='center',va='center',fontsize=7.2,color='white' if lum<.52 else INK)
ax=axs[0,1]; x=np.arange(6)
for j,(key,color,marker) in enumerate([('optimizer_tank_increment_EUR',GREEN,'o'),('fixed_tank_increment_EUR',ORANGE,'s')]):
 for k,period in enumerate(['2019–2024','Without 2022']):
  vv=inc[inc.period==period].set_index('zone').loc[ZONES,key].astype(float)/1000
  ax.scatter(x+(j-.5)*.24+(k-.5)*.08,vv,s=24,marker=marker,edgecolor=color,facecolor=color if k==0 else 'white',linewidth=.9,zorder=3)
ax.axhline(0,color=INK,lw=.7);ax.set_xticks(x,ZONES,rotation=35,ha='right');ax.set_ylabel('Added tank NPV (EUR 1,000)');panel(ax,'b','Tank investment increment');grid(ax);ax.set_ylim(-6,150)
ax.text(.98,.98,'Filled: 2019–2024\nOpen: without 2022',transform=ax.transAxes,ha='right',va='top',fontsize=7.2)
ax=axs[1,0];x=np.arange(6);w=.32
for j,period in enumerate(['full_sequence','without_2022']):
 rows=opt[opt.period==period].set_index('zone').loc[ZONES];xx=x+(j-.5)*.37
 ax.bar(xx,rows.oversizing_saving_EUR,w,color=MUTED,hatch='' if j==0 else '///',edgecolor='white',linewidth=.5,label='Oversizing' if j==0 else None,zorder=3)
 ax.bar(xx,rows.storage_saving_EUR,w,bottom=rows.oversizing_saving_EUR,color=GREEN,hatch='' if j==0 else '///',edgecolor='white',linewidth=.5,label='Storage' if j==0 else None,zorder=3)
ax.set_xticks(x,ZONES,rotation=35,ha='right');ax.set_ylabel('Annual saving (EUR/year)');ax.set_ylim(0,float(opt[opt.period.isin(['full_sequence','without_2022'])].annual_saving_EUR.max())*1.25);moneyaxis(ax);grid(ax);panel(ax,'c','Saving components');ax.legend(loc='upper left',fontsize=7.5);ax.text(.98,.98,'Solid: 2019–2024\nHatched: without 2022',transform=ax.transAxes,ha='right',va='top',fontsize=7.2)
ax=axs[1,1]
for j,(mode,color,marker) in enumerate([('Daily rolling optimizer',GREEN,'o'),('Fixed 4/4',ORANGE,'s'),('Oversized, no tank',MUTED,'^')]):
 for k,period in enumerate(['full_sequence','without_2022']):
  v=base[(base['mode']==mode)&(base.period==period)].set_index('zone').loc[ZONES,'NPV_EUR'].astype(float)
  xx=x+(j-1)*.19+(k-.5)*.055
  ax.scatter(xx,v,s=19,marker=marker,edgecolor=color,facecolor=color if k==0 else 'white',linewidth=.8,label=mode if k==0 else None,zorder=3)
ax.axhline(0,color=INK,lw=.7);ax.set_xticks(x,ZONES,rotation=35,ha='right');ax.set_ylabel('Project NPV (EUR)');moneyaxis(ax);grid(ax);panel(ax,'d','Investment context');handles,names=ax.get_legend_handles_labels();fig.legend(handles,names,loc='lower center',bbox_to_anchor=(.54,.005),ncol=3,fontsize=7.5);ax.text(.98,.98,'Filled: 2019–2024\nOpen: without 2022',transform=ax.transAxes,ha='right',va='top',fontsize=7.2)
save(fig,OUT/'Figure_2')
sz['order']=sz.zone.map({z:i for i,z in enumerate(ZONES)});sz=sz.sort_values(['order','b','year']).reset_index(drop=True);xx=np.arange(24)
fig,axs=plt.subplots(2,2,figsize=(WIDTH['double'],5.7));fig.subplots_adjust(left=.09,right=.985,top=.90,bottom=.11,wspace=.32,hspace=.43)
for ax,col,best,letter,title,ylab in [(axs[0,0],'selected_h','simulated_best_h','a','Tank capacity','Hours of demand (h)'),(axs[0,1],'selected_r','simulated_best_r','b','Heat-pump capacity','Installed capacity / demand')]:
 ax.plot(xx,sz[best],ls='none',marker='D',ms=4,color=GREEN,label='Simulated grid best');ax.plot(xx,sz[col],ls='none',marker='o',ms=4,color=BLUE,label='Model proposed')
 for i in range(24):ax.plot([i,i],[float(sz.iloc[i][col]),float(sz.iloc[i][best])],color=GRID,lw=.8,zorder=0)
 ax.set_xticks(np.arange(6)*4+1.5,ZONES,rotation=30,ha='right');ax.set_ylabel(ylab);panel(ax,letter,title);grid(ax)
handles,names=axs[0,0].get_legend_handles_labels();fig.legend(handles,names,loc='upper center',bbox_to_anchor=(.52,.995),ncol=2,fontsize=8)
ax=axs[1,0]
for (b,year),rr in sz.groupby(['b','year']):
 marker={ (0,2023):'o',(0,2024):'s',(1,2023):'^',(1,2024):'D'}[(int(b),int(year))]
 ax.scatter(rr.simulated_best_grid_NPV_EUR,rr.simulated_selected_NPV_EUR,c=BLUE,marker=marker,s=22,label=f'b={int(b)}, {int(year)}')
 lim=float(sz.simulated_best_grid_NPV_EUR.max())*1.04;ax.plot([0,lim],[0,lim],ls=':',lw=.8,color=MUTED);ax.set_xlim(0,lim);ax.set_ylim(0,lim);moneyaxis(ax,'x');moneyaxis(ax);ax.tick_params(axis='x',labelrotation=25)
ax.set_xlabel('Best-grid project NPV (EUR)');ax.set_ylabel('Proposed-design project NPV (EUR)');panel(ax,'c','Simulated investment value');ax.legend(fontsize=7,loc='upper left')
ax=axs[1,1];ratio=100*sz.simulated_selected_NPV_EUR/sz.simulated_best_grid_NPV_EUR;ax.scatter(xx,ratio,color=BLUE,s=20);ax.axhline(float(ratio.median()),color=MUTED,ls='--',lw=.8);ax.text(.03,.10,'Median 84% (range 56–97%)',transform=ax.transAxes,va='top',fontsize=8);ax.set_xticks(np.arange(6)*4+1.5,ZONES,rotation=30,ha='right');ax.set_ylim(0,105);ax.set_ylabel('Proposed / best-grid project NPV (%)');panel(ax,'d','Value of the proposed design');grid(ax)
save(fig,OUT/'Figure_5')
labels={'D':'Heat demand, D','mean_price':'Mean price','r':'Capacity ratio, r','S':'Source temperature, S','b':'Part-load shape, b','T':'Supply temperature, T','price_spread':'Daily price spread','h':'Storage hours, h','f':'Minimum load, f','alpha':'Mixing diffusivity, α','u':'Wall-loss multiplier, u'}
fig,axs=plt.subplots(2,2,figsize=(WIDTH['double'],6.0));fig.subplots_adjust(left=.21,right=.98,top=.94,bottom=.10,wspace=.42,hspace=.42)
rr=ranks[ranks.period=='all_held_out'].sort_values('rank');ax=axs[0,0];ax.barh(np.arange(len(rr)),rr.mean_absolute_attribution.astype(float),color=BLUE,height=.65);ax.set_yticks(range(len(rr)),[labels[f] for f in rr.feature],fontsize=7.5);ax.invert_yaxis();ax.set_xlabel('Mean absolute attribution (EUR/year)');moneyaxis(ax,'x');panel(ax,'a','Global annual-saving ranking');ax.grid(axis='x',color=GRID,lw=.6);ax.set_axisbelow(True)
for ax,f,letter,title,xlabel in [(axs[0,1],'price_spread','b','Price-spread dependence','Daily price spread (EUR/MWh)'),(axs[1,0],'u','c','Wall-loss dependence','Wall-loss multiplier'),(axs[1,1],'alpha','d','Mixing dependence','Effective diffusivity (m²/s)')]:
 for yr,mark in [(2023,'o'),(2024,'^')]:
  v=shap[shap.year==yr];ax.scatter(v['x_'+f],v['phi_'+f],s=13,marker=mark,color=BLUE if yr==2023 else PURPLE,label=str(yr),linewidth=.3)
 if f=='alpha':ax.set_xscale('log')
 ax.axhline(0,color=MUTED,ls=':',lw=.7);ax.set_xlabel(xlabel);ax.set_ylabel('Attribution (EUR/year)');moneyaxis(ax);panel(ax,letter,title)
 if f=='price_spread':ax.legend(fontsize=7.5,loc='upper left')
save(fig,OUT/'Figure_6')

# Figure 3: the exact saved display windows, with no simulation restart.
import matplotlib.dates as mdates
from matplotlib.lines import Line2D
trace=pd.read_csv(DATA/'Figure_3.csv')
fig,axs=plt.subplots(3,2,figsize=(WIDTH['double'],6.3),sharex='col')
fig.subplots_adjust(left=.10,right=.985,top=.88,bottom=.15,wspace=.3,hspace=.2)
for j,(name,g) in enumerate(trace.groupby('window',sort=False)):
    t=pd.to_datetime(g.utc,unit='s',utc=True).dt.tz_convert('Europe/Helsinki')
    end=t+pd.Timedelta(hours=1)
    axs[0,j].step(t,g.price_EUR_MWh,where='post',color=PURPLE,lw=.8)
    axs[1,j].plot(end,g.physical_heat_kWh_end,color=GREEN,lw=.8,label='Physical tank energy')
    axs[1,j].step(t,g.nominal_kWh_start,where='post',color=BLUE,lw=.8,label='Nominal inventory')
    axs[2,j].step(t,g.hp_command_kW,where='post',color=ORANGE,lw=.8,label='Heat-pump command')
    panel(axs[0,j],chr(ord('a')+j),'Representative week' if j==0 else 'Two consecutive days')
    for ax,label in zip(axs[:,j],['Price (EUR/MWh)','Tank energy (kWh)','Heat output (kW)']):
        ax.set_ylabel(label);ax.xaxis.set_major_formatter(mdates.DateFormatter('%d %b\n%H:%M',tz=t.dt.tz))
        ax.xaxis.set_major_locator(mdates.DayLocator(interval=2,tz=t.dt.tz) if j==0 else mdates.HourLocator(byhour=[0,12],tz=t.dt.tz))
        for at in t[t.dt.tz_convert('Europe/Brussels').dt.hour==13]:ax.axvline(at,color=MUTED,lw=.4,ls=':')
    for at,kind in zip(t,g.action):
        axs[2,j].axvspan(at,at+pd.Timedelta(hours=1),ymin=0,ymax=.035,color={'charge':BLUE,'discharge':ORANGE,'hold':MUTED}[kind.lower()])
handles,labels=axs[1,0].get_legend_handles_labels();fig.legend(handles,labels,ncol=2,loc='upper center',fontsize=8)
fig.legend([Line2D([0],[0],color=c,lw=3) for c in [BLUE,ORANGE,MUTED]],['Charge','Discharge','Hold'],loc='lower center',ncol=3,fontsize=8)
save(fig,OUT/'Figure_3')

# Figure 4: RD-Q25 identity line; no panel label.
density=pd.read_csv(DATA/'Figure_4.csv')
fig,ax=plt.subplots(figsize=(WIDTH['double'],4.1));fig.subplots_adjust(left=.12,right=.91,bottom=.18,top=.88)
x=density.simulated_annual_saving_EUR/1000;y=density.predicted_annual_saving_EUR/1000
hb=ax.hexbin(x,y,gridsize=55,mincnt=1,bins='log',cmap='viridis',linewidths=0,rasterized=True)
lim=[float(min(x.min(),y.min())),float(max(x.max(),y.max()))]
ax.plot(lim,lim,color=INK,linestyle='--',linewidth=.9,label='1:1',zorder=4)
ax.set_xlabel('Simulated annual saving (EUR 1,000/year)');ax.set_ylabel('Predicted annual saving (EUR 1,000/year)')
ax.set_title('Unseen years · seed 11',loc='left');ax.legend(loc='upper left',fontsize=8)
moneyaxis(ax);moneyaxis(ax,'x');cb=fig.colorbar(hb,ax=ax,pad=.035,fraction=.04);cb.set_label('Observations per hexagon');cb.ax.tick_params(labelsize=8)
save(fig,OUT/'Figure_4')
print('Rendered six figures from the included saved observations.')
