/* P01 v2: conservative tank operators copied unchanged from v11.
   New dispatch windows and generalized thermal/electrical accounting follow v2+A1. */
#include <math.h>
#include <stdlib.h>
#include <string.h>
#define MAX_LAYERS 256
/* All windows have an explicit length; terminal inventory is exactly zero. */
int plan_window(int n,int hours,int opening,const double *price,const double *energy,int *path){
    double *v=malloc(n*sizeof(double)),*w=malloc(n*sizeof(double));
    int *policy=malloc((size_t)hours*n*sizeof(int));
    if(!v||!w||!policy){free(v);free(w);free(policy);return 1;}
    for(int j=0;j<n;j++)v[j]=j==0?0:INFINITY;
    for(int t=hours-1;t>=0;t--){
        for(int i=0;i<n;i++){
            double best=INFINITY;int next=-1;
            for(int j=0;j<n;j++)if(energy[i*n+j]>=0){
                double cost=price[t]*energy[i*n+j]+v[j];
                if(cost<best){best=cost;next=j;}
            }
            w[i]=best;policy[t*n+i]=next;
        }
        double *swap=v;v=w;w=swap;
    }
    int result=0;path[0]=opening;
    for(int t=0;t<hours;t++){
        int next=policy[t*n+path[t]];
        if(next<0){result=2;break;}path[t+1]=next;
    }
    free(v);free(w);free(policy);return result;
}

/* Backward reachability makes greedy k/m actions terminal-feasible. */
int rule_window(int n,int hours,int opening,const int *direction,const double *energy,int *path){
    unsigned char *reachable=calloc((size_t)(hours+1)*n,sizeof(unsigned char));
    if(!reachable)return 1;reachable[hours*n]=1;
    for(int t=hours-1;t>=0;t--)for(int i=0;i<n;i++)for(int j=0;j<n;j++){
        int ok=j==i || (direction[t]>0 && j>i) || (direction[t]<0 && j<i);
        if(ok && energy[i*n+j]>=0 && reachable[(t+1)*n+j]){reachable[t*n+i]=1;break;}
    }
    if(!reachable[opening]){free(reachable);return 2;}
    path[0]=opening;
    for(int t=0;t<hours;t++){
        int i=path[t],best=-1,mag=-1;
        for(int j=0;j<n;j++){
            int ok=j==i || (direction[t]>0 && j>i) || (direction[t]<0 && j<i);
            if(ok && energy[i*n+j]>=0 && reachable[(t+1)*n+j] && abs(j-i)>mag){best=j;mag=abs(j-i);}
        }
        path[t+1]=best;
    }
    free(reachable);return 0;
}
static double sum(const double *a,int n){double out=0;for(int j=0;j<n;j++)out+=a[j];return out;}
static double displacement(double *t,int n,double fraction,double inlet,int reverse){
    if(fraction<=0)return inlet;
    double v[MAX_LAYERS],s[MAX_LAYERS]={0};
    for(int i=0;i<n;i++)v[i]=t[reverse?n-1-i:i];
    for(int i=1;i<n-1;i++){
        double a=v[i]-v[i-1],b=v[i+1]-v[i];
        if(a*b>0)s[i]=copysign(fmin(fabs(a),fabs(b)),a);
    }
    const double moved=fraction*n;
    int k=(int)floor(moved);double r=moved-k;
    double exported=0;
    for(int j=n-k;j<n;j++)exported+=v[j];
    if(r>0)exported+=r*(v[n-k-1]+.5*(1-r)*s[n-k-1]);
    for(int j=0;j<n;j++){
        int i=j-k;
        double a=i<0?inlet:v[i],b=i<1?inlet:v[i-1];
        double sa=i<0?0:s[i],sb=i<1?0:s[i-1];
        t[reverse?n-1-j:j]=(1-r)*a+r*b+.5*r*(1-r)*(sb-sa);
    }
    return exported/moved;
}
/* Convective adjustment conserves equal-volume enthalpy in each merged block. */
static void stable(double *t,int n){
    int inversion=0;
    for(int j=1;j<n;j++)if(t[j]>t[j-1]+1e-11){inversion=1;break;}
    if(!inversion)return;
    double value[MAX_LAYERS];int count[MAX_LAYERS],blocks=0;
    for(int j=0;j<n;j++){
        value[blocks]=t[j];count[blocks++]=1;
        while(blocks>1 && value[blocks-1]>value[blocks-2]){
            int b=blocks-2,w=count[b]+count[b+1];
            value[b]=(value[b]*count[b]+value[b+1]*count[b+1])/w;
            count[b]=w;blocks--;
        }
    }
    int j=0;for(int b=0;b<blocks;b++)for(int k=0;k<count[b];k++)t[j++]=value[b];
}

enum {HP_HEAT,HP_ELECTRIC,SOURCE_HEAT,TANK_TRIM,HP_TRIM,SPILL,LOSS,TANK_IN,TANK_OUT,
      STORED,SERVICE,ENERGY_ERROR,SERVICE_ERROR,MAX_BACKUP,RETURN_MEAN,RETURN_MIN,
      RETURN_MAX,DRAW_MIN,COLS};

/* ratio[] holds the guarded 1 K return-axis slice of the trilinear cycle table.
   A NaN knot/cell is a hard failure, never extrapolated or filled. */
static double lift_ratio(double r,int nr,double r0,const double *ratio){
    double pos=r-r0;
    if(pos<0 || pos>nr-1)return NAN;
    int i=(int)floor(pos);double w=pos-i;
    if(w==0 || i==nr-1)return ratio[i];
    if(!isfinite(ratio[i])||!isfinite(ratio[i+1]))return NAN;
    return ratio[i]*(1-w)+ratio[i+1]*w;
}

int replay_tank(int hours,int n,int ticks,int nr,int n_snap,
    double demand,double supply,double cap,double height,double diameter,double u,double alpha,
    double r0,double minimum,double nameplate,
    const double *move,const double *shape,const double *ratio,const int *snap_index,
    double *state,double *result,double *snapshots,int *failed){
    if(n<2||n>MAX_LAYERS||ticks<1||demand<=0||supply<=60||cap<0)return 1;
    double temp[MAX_LAYERS],factor[MAX_LAYERS];
    const double cell=cap>0?cap/((supply-60)*n):0;
    const double dz=cap>0?height/n:1;
    const double side=M_PI*diameter*dz,lid=M_PI*diameter*diameter/4;
    double previous=cap>0?(sum(state,n)-60*n)*cell:0;
    int snapshot=0;
    if(n_snap && snap_index[0]==0){memcpy(snapshots,state,n*sizeof(double));snapshot++;}
    for(int h=0;h<hours;h++){
        failed[0]=h;failed[1]=-1;
        double *a=result+h*COLS;memset(a,0,COLS*sizeof(double));
        a[RETURN_MIN]=INFINITY;a[RETURN_MAX]=-INFINITY;a[DRAW_MIN]=NAN;
        double ch=fmax(move[h],0),dis=fmax(-move[h],0),hp=demand+move[h];
        if(fabs(hp)<1e-10*demand)hp=0;
        if(dis>demand+1e-8 || ch>nameplate-demand+1e-8 || hp<0 ||
           (hp>0 && hp<minimum-1e-8) || hp>nameplate+1e-8 || (cap==0 && move[h]!=0))return 2;
        int steps=ticks;
        if(cap>0){int need=(int)floor((ch+dis)/cap)+1;if(need>steps)steps=need;}
        double dt=1.0/steps,frac=cap>0?(ch+dis)*dt/cap:0;
        double diffusion=alpha*3600*dt/(dz*dz);
        int dsteps=(int)ceil(diffusion/.42);if(dsteps<1)dsteps=1;
        if(cap>0)for(int j=0;j<n;j++)factor[j]=exp(-u*(side+((j==0||j==n-1)?lid:0))*dt/(1000*cell));
        for(int k=0;k<steps;k++){
            failed[1]=k;
            double outlet=60,loss=0;
            if(cap>0){
                if(ch>0||dis>0)outlet=displacement(state,n,frac,ch>0?supply:60,dis>0);
                for(int j=0;j<n;j++){
                    double cool=20+(state[j]-20)*factor[j];
                    loss+=(state[j]-cool)*cell;state[j]=cool;
                }
                for(int d=0;d<dsteps;d++){
                    for(int j=0;j<n;j++)temp[j]=state[j]+(diffusion/dsteps)*
                        ((j>0?state[j-1]-state[j]:0)+(j+1<n?state[j+1]-state[j]:0));
                    memcpy(state,temp,n*sizeof(double));
                }
                stable(state,n);
            }
            double inlet=ch>0?(demand*60+ch*outlet)/(demand+ch):60;
            double ratio_at_return=hp>0?lift_ratio(inlet,nr,r0,ratio):1;
            if(!isfinite(ratio_at_return)||ratio_at_return<=0|| (hp>0 && (!isfinite(shape[h])||shape[h]<=0)))return 3;
            double pel=hp>0?hp/(shape[h]*ratio_at_return):0;
            double tankin=ch*(supply-outlet)/(supply-60),tankout=dis*(outlet-60)/(supply-60);
            double target=demand-dis+tankin;
            double correct=fmax(0,target-hp),spill=fmax(0,hp-target);
            double trim=dis*(supply-outlet)/(supply-60);
            double delivered=hp+correct-spill-tankin+tankout+trim;
            double stored=cap>0?(sum(state,n)-60*n)*cell:0;
            double energy=stored-previous-(tankin-tankout)*dt+loss;
            previous=stored;
            a[HP_HEAT]+=hp*dt;a[HP_ELECTRIC]+=pel*dt;a[SOURCE_HEAT]+=(hp-pel)*dt;
            a[TANK_TRIM]+=trim*dt;a[HP_TRIM]+=correct*dt;a[SPILL]+=spill*dt;
            a[LOSS]+=loss;a[TANK_IN]+=tankin*dt;a[TANK_OUT]+=tankout*dt;
            a[STORED]=stored;a[SERVICE]+=delivered*dt;
            a[ENERGY_ERROR]+=energy;a[SERVICE_ERROR]+=(delivered-demand)*dt;
            a[MAX_BACKUP]=fmax(a[MAX_BACKUP],trim+correct);
            a[RETURN_MEAN]+=inlet*dt;a[RETURN_MIN]=fmin(a[RETURN_MIN],inlet);a[RETURN_MAX]=fmax(a[RETURN_MAX],inlet);
            if(dis>0)a[DRAW_MIN]=isnan(a[DRAW_MIN])?outlet:fmin(a[DRAW_MIN],outlet);
            if(!isfinite(stored)||!isfinite(delivered)||!isfinite(pel))return 4;
        }
        if(snapshot<n_snap && snap_index[snapshot]==h+1){
            memcpy(snapshots+snapshot*n,state,n*sizeof(double));snapshot++;
        }
    }
    failed[0]=-1;failed[1]=-1;return 0;
}
