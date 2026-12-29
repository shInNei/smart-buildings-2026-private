"""Layer 4 inputs, the hand-over of prices to Layers 5 and 6, and the policy loop. Units: K, W, m3/s, Pa; one step = 300 s.
Every step: filter the sensors (Layers 2 and 3), renew the 36-hour plan (Layer 4), and run every air handler at the setting that is cheapest at the plan's prices (Layers 5 and 6)."""
import math,re
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from dispatch import *
from planner import optimise
from encoder import *
from estimator import Filter,PERSON
from tariffs import weights
from memory import Memory,Recall,MatCache
FAR=1e6; COLD,HOT=294.,297.; COMFORT=.12      # comfort band (K); COMFORT: loss per K outside the band, divided over the people present
P_STAY=35/36.                                 # published occupancy process: arrival and departure probability 1/36 per step
_GL_X,_GL_W=np.polynomial.legendre.leggauss(32); _GL_U=.5*(_GL_X+1.); _GL_WU=.5*_GL_W
CFG=dict(background=True,                                                               # renew the plan for the next step while the simulator works on the present one
         steps=8640,                                                                    # scored steps of an episode
         frost=0.,                                                                      # K, lowest temperature allowed in empty rooms (0: the published score has no such limit)
         horizon=432,every=1,near=96,warm=200,cold=800,lr=.015,lr_end=.05,lr_cold=.1,   # plan: look-ahead, steps between plans, office hours within `near` steps ask for a new plan every step, iterations, step sizes
         run=.1,                                                                        # m3/s the largest zone of a handler asks for from which on the plan lets it run all the time (as the equipment step does)
         theta=1.,                                                                      # K, extra warmth after which stored heat has lost the value of its gas
         margin=.003,arrivals=.5,bias=.15,                                              # K, distance to the comfort limits; people per zone who may have come in unseen; gain of the one-step forecast correction
         id_seconds=12.,                                                                # s one step may spend on the estimate of the materials
         holiday_monday=.12,holiday_other=.022,holiday_odds=5.,                         # share of holidays among Mondays and other weekdays; odds from which on an empty building is given up for the day
         fix_rebuild=False,fix_bias=False,fix_air=False,fix_band=False,fix_gas=False,
         empty_w_morn=1.,open_shift_h=0.,
         recourse=False,rec_lag=2.,rec_beta=1.,rec_blend=0.,
         adam_decay_occ=1.,adam_lr_mult=1.,adam_jitter=0.,fine_prestart=False)
def _nat(t): return [int(p) if p.isdigit() else p for p in re.split(r'(\d+)',str(t))]
def reheat_limit(water,air):
    """net heat (W) one zone can get through its coil with air of temperature `air` in front of it; the supply air is never warmer than TD.
    An empty building in the desert gets hotter than TD: there the limit is the one of the coil alone"""
    return UMAX*.98*np.maximum(water-air,5.)*np.minimum(1.,(TD-292.)/np.maximum(TD-air,1.))
def shrink(M,x,shifts=(.3,.02,.001,.0001)):
    """second-stage Krylov reduction for the planner; the present state x is part of the basis, so that a plan starts from the true temperatures.
    Returns (V,lam,se,ap,uq,am)"""
    lam=1/M.lam1-1; B=np.column_stack([M.uq.T,M.am/np.linalg.norm(M.am)]); X=np.hstack([B/(lam+a)[:,None] for a in shifts]); X/=np.linalg.norm(X,axis=0)
    U,S,_=np.linalg.svd(X,full_matrices=False); U=U[:,S>1e-5*S[0]]; r=x-U@(U.T@x); r-=U@(U.T@r); n=np.linalg.norm(r)
    if n>1e-9*np.linalg.norm(x): U=np.column_stack([U,r/n])
    l,R=np.linalg.eigh((U.T*lam)@U); V=U@R; f=lambda a:np.ascontiguousarray(a,dtype=np.float32)
    return f(V),l,f(M.se@V),f(M.ap@V),f(M.uq@V),f(M.am@V)
class Controller:
    worker=ThreadPoolExecutor(1)      # one planning thread for the whole evaluation
    lost=0      # background plans that failed
    waited=0    # steps at which the plan had to be made while the simulator waited
    renew=0     # how often the planner's small model had to be renewed because it no longer held the present state
    # samples at which the six material values are re-estimated (fewer when the episode opens on an empty building)
    IDENTIFY_AT={True:(3,8,20,60,140,262),False:(3,20,100,262)}
    def __init__(s,md,action_spec=None,cfg=None):
        s.cfg={**CFG,**(cfg or {})}; f=[str(q) for q in md['observation_field_names']]; ix={q:i for i,q in enumerate(f)}
        za=md['zone_action_indices']; s.zones=sorted(za,key=_nat); nz=len(s.zones); asg=md['ahu_zone_assignments']; ah=sorted(asg,key=_nat); na=len(ah); no=lambda t:int(re.search(r'(\d+)$',str(t)).group(1))
        num={no(z):i for i,z in enumerate(s.zones)}; Z=np.zeros(nz,np.int64)
        for a,h in enumerate(ah):
            for r in asg[h]: Z[num[no(r)]]=a
        s.nz,s.na,s.Z=nz,na,Z
        s.di=np.array([za[z]['supply_air_damper_percentage_command'] for z in s.zones]); s.vi=np.array([za[z]['reheat_valve_percentage_command'] for z in s.zones])
        s.ti=np.array(md['temp_indices']); pi=list(md['pressure_indices']); s.pi=np.array(pi[:na]); s.dpi=pi[na] if len(pi)>na else list(md['water_indices'])[1]; s.ri=np.array(md['recirculation_indices']); s.wi=list(md['water_indices'])[0]
        s.nc=int(md['n_continuous_action']); s.nd=int(md['n_discrete_action'])
        s.oT=np.array([ix[f'{z}_zone_air_temperature_sensor'] for z in s.zones]); s.oO=ix[f'ahs_{ah[0]}_outside_air_temperature_sensor']; s.oW=ix['hws_supply_water_temperature_sensor']; s.oN=ix['num_occupants']; s.oh=(ix['hod_sin_000'],ix['hod_cos_000'],ix['dow_sin_000'],ix['dow_cos_000'])
        nm=md.get('observation_normalization_metadata',{}).get('zone_air_temperature_sensor',{}); s.tm,s.ts=float(nm.get('sample_mean',295.)),float(nm.get('sample_std',5.))
        # Layer 1: the heat equations of this floor plan on a coarse basis for every admissible material; the estimator refines it once the materials are known
        cached=MatCache.get(Memory.key(md))
        if cached is not None:
            th5,b=cached; MatCache.hits+=1
            s.F=Filter(b,Z,na,FMAX,np.array([no(z)-1 for z in s.zones])); th_init=np.sqrt(LO*HI); th_init[:5]=th5; s.F.set_theta(th_init); s.F.cached_th5=th5.copy(); s.F.rebuilt=4; s.F.near=th_init.copy()
        else:
            g=Geometry(np.asarray(md['floor_plan']),np.asarray(md['zone_map'])); gm=np.sqrt(LO*HI); corner=lambda q:gm*(HI/LO)**(q*.38)
            b=ParamBasis(g,[corner(-1.),corner(1.)],(1.,.1,.01),tol=3e-4); b.slim()
            s.F=Filter(b,Z,na,FMAX,np.array([no(z)-1 for z in s.zones]))
        s.F.fix_rebuild=bool(s.cfg['fix_rebuild']); s.area=s.F.area; s.k=0; s.known=0; s.job=None; s.ver=-1; s.zero=0; s.redo=0; s.hour=None; s.plan=None; s.pk=-99; s.planned_ver=-2; s.bias=np.zeros(nz); s.prev_pred=None; s.last_pred=None; s.prev_cnt=None; s.prev_replan_occ=None; s.unlock_count=0; s.max_J=0; s.mem=Recall(md); Memory.source=s if Memory.fresh else None; Memory.fresh=False; s.F.who=s.who
        if cached is not None or getattr(b,'longest',0.)<15.: s.F.plan=(np.asarray(md['floor_plan']),np.asarray(md['zone_map']))      # the refinement runs inside ordinary steps (60 s limit): only where its longest uninterrupted portion is short on this machine
    # ---- calendar, people and weather
    def _refresh_weights(s):
        gp=float(np.interp(s.toa[:s.known+1].mean(),[278.,295.],[8.75,6.80])) if s.known>=24 else 7.55
        s.wE,s.wG=weights(s.hour+1e-6,s.work,s.na,gas_price=gp)
        e=s.cfg['steps']; s.wE[e+1:]*=1e-3; s.wG[e+1:]*=1e-3
    def calendar(s,h,d):
        s.first=int(round(h*12))%288; s.dow0=d; q=s.first+np.arange(20000); s.hour=(q%288)/12.; s.dow=(d+q//288)%7; s.work=s.dow<5; s.open=(s.hour>=6.-s.cfg['open_shift_h'])&(s.hour<19)
        s.office=s.work&s.open      # office hours by the calendar: equipment and lights run in them on holidays too. `work` also knows holidays, once they are found out: people come when work and open
        s.wE,s.wG=weights(s.hour+1e-6,s.work,s.na,gas_price=7.55) if s.cfg['fix_gas'] else weights(s.hour+1e-6,s.work,s.na); s.toa=np.zeros(len(q))
        e=s.cfg['steps']; s.work[e+1:]=False; s.office[e+1:]=False; s.wE[e+1:]*=1e-3; s.wG[e+1:]*=1e-3      # nothing after the last scored state counts
    def people(s,ts):
        """expected head count of every zone at the steps ts and the probability that anybody is in"""
        E,p=s.guess(ts)
        if s.mem.on:        # known from an earlier scenario of this building
            R,ok=s.mem.rooms(s,ts); ok&=(s.work&s.open)[ts]; E=np.where(ok[:,None],R,E); p=np.where(ok,R.sum(1)>0,p)
        return E,p
    def certain(s,k): return s.mem.on and bool(s.mem.rooms(s,[k])[1][0])
    def who(s,j): return s.mem.rooms(s,[j])[0][0] if s.certain(j) else s.F.n
    def guess(s,ts):
        """the same without a memory. Published process: from 6:00 to 13:00 an absent person comes in with probability 1/36
        per step, afterwards a present person leaves with the same probability. Known: the rooms of everybody two steps ago and the head count of the whole building one step ago"""
        ts=np.asarray(ts); day=ts-np.round((s.hour[ts]-6)*12).astype(int); noon=day+84; inside=(s.work&s.open)[ts]; q=P_STAY; N=s.nz*s.perz; k1=max(s.known-1,0); today=k1-int(round((s.hour[k1]-6)*12)); seen=day==today
        c,n,known=(s.F.cnt[-1],s.n,s.n.sum()) if s.F.cnt and k1>=today else (0.,0*s.n,0.); at=np.where(seen,np.maximum(k1,day-1),day-1)
        here=min(c/known,1.) if known else 1.; new=max(c-known,0)/max(N-known,1)          # somebody seen in a room is still there; an empty place was taken in the last step
        A=np.maximum(np.minimum(ts,noon-1)-at,0); D=np.maximum(ts-np.maximum(noon-1,at),0); there=lambda p:(1-(1-p)*q**A)*q**D; n,c=np.where(seen[:,None],n,0.),np.where(seen,c,0.)
        E=n*there(here)[:,None]+(s.perz-n)*there(np.where(seen,new,0.))[:,None]
        return E*inside[:,None],inside*(1-(1-q**D)**c*(1-(1-q**A)*q**D)**(N-c))
    def band(s,ts):
        """comfort band at the steps ts and the expected loss per K outside of it. The score divides by the people present: a zone counts by its share of them"""
        if s.cfg['fix_band'] and not s.mem.on:
            ts=np.asarray(ts); day=ts-np.round((s.hour[ts]-6)*12).astype(int); noon=day+84; inside_cal=(s.work&s.open)[ts]; q=P_STAY; N=s.nz*s.perz; k1=max(s.known-1,0); today=k1-int(round((s.hour[k1]-6)*12)); seen=day==today
            c,n_vec,known=(s.F.cnt[-1],s.n,s.n.sum()) if s.F.cnt and k1>=today else (0.,0*s.n,0.); at=np.where(seen,np.maximum(k1,day-1),day-1)
            here=min(c/known,1.) if known else 1.; new=max(c-known,0)/max(N-known,1)
            A=np.maximum(np.minimum(ts,noon-1)-at,0); D=np.maximum(ts-np.maximum(noon-1,at),0); there=lambda p:(1-(1-p)*q**A)*q**D
            pa=there(here); pb=there(np.where(seen,new,0.))
            c_arr=np.where(seen,c,0.); anybody=inside_cal*(1-(1-q**D)**c_arr*(1-(1-q**A)*q**D)**(N-c_arr)); inside=anybody>0
            n_cur=np.where(seen[:,None],np.clip(n_vec,0.,s.perz),0.); n_a=int(round(np.clip(n_vec,0.,s.perz).sum())); n_b=max(N-n_a,0)
            W=np.zeros((len(ts),s.nz))
            # Unseen future days: symmetric i.i.d. slots -> exact weight = COMFORT * anybody / nz
            uns=inside&(~seen)
            if uns.any(): W[uns]=(COMFORT*anybody[uns]/s.nz)[:,None]
            # Today (seen): exact two-group PGF Gauss-Legendre quadrature
            sn=inside&seen
            if sn.any():
                pa_s=pa[sn,None]; pb_s=pb[sn,None]; fa=1.-pa_s+pa_s*_GL_U[None,:]; fb=1.-pb_s+pb_s*_GL_U[None,:]
                Ia=(np.power(fa,max(n_a-1,0))*np.power(fb,n_b))@_GL_WU if n_a>0 else np.zeros(sn.sum())
                Ib=(np.power(fa,n_a)*np.power(fb,max(n_b-1,0)))@_GL_WU if n_b>0 else np.zeros(sn.sum())
                W[sn]=COMFORT*(n_cur[sn]*(pa[sn]*Ia)[:,None]+(s.perz-n_cur[sn])*(pb[sn]*Ib)[:,None])
            W[~inside]=COMFORT/s.nz*(s.cfg['frost']>0)
            return np.where(inside,COLD,s.cfg['frost'] or -FAR),np.where(inside,HOT,FAR),W
        E,anybody=s.people(ts)
        if s.cfg['empty_w_morn']!=1. and not s.mem.on:
            ts_a=np.asarray(ts); day=ts_a-np.round((s.hour[ts_a]-6)*12).astype(int); noon=day+84; inside_cal=(s.work&s.open)[ts_a]; q=P_STAY; N=s.nz*s.perz; k1=max(s.known-1,0); today=k1-int(round((s.hour[k1]-6)*12)); seen=day==today
            c,n_vec,known=(s.F.cnt[-1],s.n,s.n.sum()) if s.F.cnt and k1>=today else (0.,0*s.n,0.); at=np.where(seen,np.maximum(k1,day-1),day-1)
            here=min(c/known,1.) if known else 1.; new=max(c-known,0)/max(N-known,1)
            A=np.maximum(np.minimum(ts_a,noon-1)-at,0); D=np.maximum(ts_a-np.maximum(noon-1,at),0); there=lambda p:(1-(1-p)*q**A)*q**D
            n_cur=np.where(seen[:,None],n_vec,0.)
            E_occ=(n_cur*there(here)[:,None])*inside_cal[:,None]
            E_emp=((s.perz-n_cur)*there(np.where(seen,new,0.))[:,None])*inside_cal[:,None]
            scale=(COMFORT*anybody/np.maximum(E.sum(1),1e-9))[:,None]
            morn=((s.hour[ts_a]>=6.)&(s.hour[ts_a]<13.))[:,None]
            W=scale*(E_occ+np.where(morn,s.cfg['empty_w_morn'],1.)*E_emp)
        else:
            W=COMFORT*E*(anybody/np.maximum(E.sum(1),1e-9))[:,None]
        inside=anybody>0; W[~inside]=COMFORT/s.nz*(s.cfg['frost']>0)
        return np.where(inside,COLD,s.cfg['frost'] or -FAR),np.where(inside,HOT,FAR),W
    def band_recourse(s,ts):
        """two-stage recourse comfort weights (W_lo, W_hi, Wq_lo, Wq_hi) for empty morning zones"""
        Lo,Hi,W_v5=s.band(ts)
        if not s.cfg['recourse'] or s.mem.on:
            z=np.zeros_like(W_v5); return Lo,Hi,W_v5,W_v5,z,z
        ts_a=np.asarray(ts); E,anybody=s.people(ts_a)
        day=ts_a-np.round((s.hour[ts_a]-6)*12).astype(int); noon=day+84; q=P_STAY; N=s.nz*s.perz
        k1=max(s.known-1,0); today=k1-int(round((s.hour[k1]-6)*12)); seen=day==today
        c,n_vec,known=(s.F.cnt[-1],s.n,s.n.sum()) if s.F.cnt and k1>=today else (0.,0*s.n,0.)
        at=np.where(seen,np.maximum(k1,day-1),day-1)
        p_new=np.where(seen,max(c-known,0.)/max(N-known,1.),0.)
        A=np.maximum(np.minimum(ts_a,noon-1)-at,0)
        morn_work=s.work[ts_a]&(s.hour[ts_a]>=6.)&(s.hour[ts_a]<13.)
        p_empty_before=np.power(np.maximum(1.-p_new,0.)*(q**A),s.perz)
        lam_t=np.where(morn_work,p_empty_before*(1.-q**s.perz),0.)
        W_unloc=COMFORT*(s.perz*p_new)[:,None]*(anybody/np.maximum(E.sum(1),1e-9))[:,None]
        alpha_t=COMFORT/np.maximum(1.+(E.sum(1)[:,None]-E),1.)
        S_h=np.maximum(np.diag(s.M.heat),1e-9); S_c=np.maximum(np.diag(s.M.air),1e-9)
        c_e_h=s.wG[ts_a,None]/S_h[None,:]; c_e_c=s.wE[ts_a,None]/(COP*S_c[None,:])
        L_lag=s.cfg['rec_lag']; beta=s.cfg['rec_beta']; blend=s.cfg['rec_blend']
        w_lin_h=lam_t[:,None]*(alpha_t*L_lag+beta*c_e_h); w_lin_c=lam_t[:,None]*(alpha_t*L_lag+beta*c_e_c)
        qcap_ref=reheat_limit(340.,285.); r_h=np.maximum(S_h*qcap_ref,.15); r_c=np.maximum(S_c*(2.*RA*10.),.15)
        wq_h=lam_t[:,None]*alpha_t/r_h[None,:]; wq_c=lam_t[:,None]*alpha_t/r_c[None,:]
        n_cur=np.where(seen[:,None],n_vec,0.); emp_mask=morn_work[:,None]&(n_cur<.5)
        W_lo=np.where(emp_mask,(1.-blend)*(W_unloc+w_lin_h)+blend*W_v5,W_v5)
        W_hi=np.where(emp_mask,(1.-blend)*(W_unloc+w_lin_c)+blend*W_v5,W_v5)
        Wq_lo=np.where(emp_mask,(1.-blend)*wq_h,0.)
        Wq_hi=np.where(emp_mask,(1.-blend)*wq_c,0.)
        return Lo,Hi,W_lo,W_hi,Wq_lo,Wq_hi
    def forecast(s,ts):
        """outdoor temperature at the steps ts: what the same clock hours did over the last ten days of this episode, with a plain day-night wave of 4 K as one more day.
        The difference of the present reading to these days fades with a time constant of 36 hours"""
        k=s.known; ts=np.asarray(ts); wave=lambda q:4*np.cos(2*np.pi*(s.hour[0]+q/12.-15.)/24); d=wave(ts)-wave(k); lag=(ts-k)%288
        past=k-288*np.arange(1,min(k//288,10)+1); n=len(past)
        if n: d=(d+(s.toa[past[:,None]+lag]-s.toa[past][:,None]).sum(0))/(n+1)-(s.toa[k]-s.toa[past].mean())*(1-np.exp(-(ts-k)/432.))*n/(n+1)
        return s.toa[k]+d
    def gains(s,ts):
        """internal heat of every zone during the steps ts: equipment and lights at 10 W/m2 in office hours and a fifth of it otherwise, 70 W per person"""
        return 10*s.area*np.where(s.office[ts],1.,.2)[:,None]+PERSON*s.people(ts)[0]
    # ---- Layer 4: inputs of the plan. Every input of a block is the mean over its steps
    def replan(s,x,toa,wat,k):
        """plan from the start of step k with zone state x; k is the present step, or the next one when the plan is made in the background"""
        M=s.M; cfg=s.cfg; nz=s.nz; na=s.na; t=[k]; f32=lambda a:np.ascontiguousarray(a,dtype=np.float32); old=s.plan; s.plan=None; s.pk=k; s.planned_ver=s.ver
        while t[-1]<k+cfg['horizon']:
            o=t[-1]-k; z=1 if o<6 else 3 if o<36 else 6 if o<84 else 12 if o<144 else 24
            if cfg['fine_prestart'] and s.work[t[-1]] and 2.<=s.hour[t[-1]]<6.5: z=min(z,3)
            t.append(((t[-1]+s.first)//z+1)*z-s.first)      # blocks follow the clock and grow with the distance
        t=np.array(t); i=np.arange(k+1,t[-1]); c=s.office; t=np.union1d(t,i[(c[i]&~c[i+1])|(c[i]&~c[i-1])]); n=np.diff(t); b=n.astype(float); J=len(b); step=np.arange(k,t[-1]); mean=lambda a:(np.add.reduceat(a,t[:-1]-k,0).T/b).T
        if J>s.max_J: s.max_J=J
        if cfg['recourse']:
            Lo,Hi,w_lo,w_hi,wq_lo,wq_hi=s.band_recourse(step+1)
            if not (w_lo.any() or w_hi.any() or wq_lo.any() or wq_hi.any()): return
            Lo=np.maximum.reduceat(Lo,t[:-1]-k); Hi=np.minimum.reduceat(Hi,t[:-1]-k); part=((step+1-np.repeat(t[:-1],n))/np.repeat(b,n))[:,None]
            def _agg(w_arr):
                Wa=mean(w_arr*part); Wa[:-1]+=(mean(w_arr*(1-part))*b[:,None])[1:]/b[:-1,None]; return Wa
            W=_agg(w_lo); W_hi=_agg(w_hi); Wq_lo=_agg(wq_lo); Wq_hi=_agg(wq_hi)
        else:
            Lo,Hi,w=s.band(step+1)
            if not w.any(): return
            Lo=np.maximum.reduceat(Lo,t[:-1]-k); Hi=np.minimum.reduceat(Hi,t[:-1]-k); part=((step+1-np.repeat(t[:-1],n))/np.repeat(b,n))[:,None]
            W=mean(w*part); W[:-1]+=(mean(w*(1-part))*b[:,None])[1:]/b[:-1,None]; W_hi=Wq_lo=Wq_hi=None
        out=mean(s.forecast(step)); heat=mean(s.gains(step)); wE=mean(s.wE[step+1]); wG=mean(s.wG[step+1])
        mid=.5*(t[1:]+t[:-1]); Q=np.zeros((J,nz)); mo=ve=np.zeros((J,nz),np.float32); go=(cfg['cold'],cfg['lr_cold'],.03,0)
        if old is not None: i=np.clip(np.searchsorted(old[1],mid,side='right')-1,0,len(old[0])-1); Q=old[0][i]; mo,ve=s.mom[0][i],s.mom[1][i]; go=(cfg['warm'],cfg['lr'],cfg['lr_end'],100000)
        c_cur=float(s.F.cnt[-1]) if s.F.cnt else 0.; n_cur_sum=float(s.n.sum())
        occ_inc=s.prev_replan_occ is not None and (c_cur>s.prev_replan_occ[0]+.5 or n_cur_sum>s.prev_replan_occ[1]+.5)
        s.prev_replan_occ=(c_cur,n_cur_sum)
        unlock_now=old is not None and occ_inc and s.work[k] and 5.5<=s.hour[k]<13. and (cfg['adam_decay_occ']<1. or cfg['adam_lr_mult']!=1. or cfg['adam_jitter']>0.)
        if unlock_now:
            s.unlock_count+=1
            mo=mo*np.float32(cfg['adam_decay_occ']); ve=ve*np.float32(cfg['adam_decay_occ'])
            go=(go[0],go[1]*cfg['adam_lr_mult'],go[2],0 if cfg['adam_decay_occ']==0. else go[3])
        if np.abs(s.red[2]@f32(s.red[0].T@x)-M.se@x).max()>.02: s.red=shrink(M,x); s.renew+=1      # the small model of the planner no longer holds the present state
        V,lr,se,ap,uq,am=s.red; l1=1/(1+lr); lb=f32(l1**b[:,None]); geo=f32((1-l1**b[:,None])/np.maximum(lr,1e-9)); xr=f32(V.T@x)
        water=np.minimum(349.,wat+HEATUP*np.maximum(mid-s.known-1,0))
        if cfg['fix_air']:
            T_blk=old[4][i].mean(1) if old is not None else np.full(J,float((se@xr).mean()))
            air=.7*np.maximum(T_blk,250.)+.3*out
            rho_vec=f32(np.maximum((TD-.7*COLD-.3*out)/(TD-COLD),1.))
            qcap=reheat_limit(water,air)
            if unlock_now and cfg['adam_jitter']>0.:
                rng=np.random.default_rng(100003+k); q_sc=np.maximum(np.abs(Q),(s.area*60.)[None,:]); Q=np.minimum(Q+rng.normal(0.,cfg['adam_jitter'],Q.shape)*q_sc,qcap[:,None])
            Q,T,_,mu,own,mo,ve=optimise(xr,lb,geo,se,ap,uq,f32(np.outer(out,am)+heat@uq),f32(Q),out,wE,wG,W,Lo,Hi,M.zahu,na,b,go[0],qcap,go[1],s.area*60.,mo,ve,go[3],np.full(J,cfg['run']),4,go[2],rho_vec=rho_vec,W_hi=W_hi,Wq_lo=Wq_lo,Wq_hi=Wq_hi)
        else:
            rho=(TD-.7*COLD-.3*toa)/(TD-COLD); ah=f32(rho*uq-(rho-1)*ap) if rho>1 else ap        # reheat spreads over the zone, supply air cools at the diffusers
            air=.7*max((se@xr).mean(),289.)+.3*out        # what the coils can bring with water that warms up as fast as it can
            qcap=reheat_limit(water,air)
            if unlock_now and cfg['adam_jitter']>0.:
                rng=np.random.default_rng(100003+k); q_sc=np.maximum(np.abs(Q),(s.area*60.)[None,:]); Q=np.minimum(Q+rng.normal(0.,cfg['adam_jitter'],Q.shape)*q_sc,qcap[:,None])
            Q,T,_,mu,own,mo,ve=optimise(xr,lb,geo,se,ap,ah,f32(np.outer(out,am)+heat@uq),f32(Q),out,wE,wG,W,Lo,Hi,M.zahu,na,b,go[0],qcap,go[1],s.area*60.,mo,ve,go[3],np.full(J,cfg['run']),4,go[2],W_hi=W_hi,Wq_lo=Wq_lo,Wq_hi=Wq_hi)
        s.mom=(mo,ve); s.air=air; s.plan=(Q,t,mu,own,T)
    def due(s,k): return k-s.pk>=(s.cfg['every'] if s.office[k:k+s.cfg['near']].any() else 12)
    @property
    def busy(s): return s.job is not None or s.pk==s.k-1      # this step costs a plan, in the background or not
    def prepare(s,x,T,toa,wat):
        """start the plan of the next step now, from the state the model predicts for it. It knows people and weather up to the present step"""
        if s.cfg['background'] and s.ver==s.planned_ver and s.due(s.k): s.job=s.worker.submit(s.replan,s.F.ahead(x,T),toa,wat,s.k)
    def collect(s):
        """always wait for a running plan: the actions never depend on how fast the machine is"""
        job,s.job=s.job,None
        if job is not None:
            try: job.result()
            except Exception: s.lost+=1; s.pk=-99      # plan again in this step
    # ---- Layers 5 and 6: one step at the plan's prices
    def decide(s,x,T,wat,toa,toa1):
        k=s.k; M=s.M; cfg=s.cfg; qs=mu=np.zeros(s.nz); ahead=None
        if s.ver!=s.planned_ver or s.due(k): s.waited+=1; s.replan(x,toa,wat,k)
        if cfg['recourse']:
            (Lo,),(Hi,),(W_lo,),(W_hi,),(Wq_lo,),(Wq_hi,)=s.band_recourse([k+1]); Lo=Lo+cfg['margin']-np.minimum(s.bias,0); Hi=Hi-cfg['margin']-np.maximum(s.bias,0)
            if s.work[k+1] and 6<=s.hour[k+1]<13 and not s.certain(k): Hi=Hi-cfg['arrivals']*PERSON*np.diag(M.heat)*(s.people([k])[0][0]<s.perz-.2)
            d_lo=np.maximum(0.,Lo-T); d_hi=np.maximum(0.,T-Hi); W=np.minimum(np.where(d_lo>=d_hi,W_lo+Wq_lo*d_lo,W_hi+Wq_hi*d_hi),COMFORT)
        else:
            (Lo,),(Hi,),(W,)=s.band([k+1]); Lo=Lo+cfg['margin']-np.minimum(s.bias,0); Hi=Hi-cfg['margin']-np.maximum(s.bias,0)
            if s.work[k+1] and 6<=s.hour[k+1]<13 and not s.certain(k): Hi=Hi-cfg['arrivals']*PERSON*np.diag(M.heat)*(s.people([k])[0][0]<s.perz-.2)
        if s.plan is not None:      # planned heat and its price. What this step itself does to comfort and airflow is counted below, so that its part of the price is left out
            Q,t,m,own,_=s.plan; j=np.searchsorted(t,k+1)-1; qs=Q[j].astype(float); mu=(m[j]-(own[j]/(t[j+1]-t[j]) if j<len(own) else 0)).astype(float)
            i=slice(j,max(np.searchsorted(t,k+288),j+1)); ahead=(np.maximum(Q[i],0)*(np.maximum(TD-s.air[i],0)/(TD-COLD))[:,None],s.air[i],np.diff(t)[i]*1.,t[i]<k+16)      # duty of the reheat coils in the next 24 hours: they also warm the supply air up to the room
        return s.E.act(x,T,wat,toa,toa1,s.gains([k])[0],Lo,Hi,W,s.wE[k+1],s.wG[k+1],qs,mu,s.wG[k+1]*M.own/cfg['theta'],ahead)
    # ---- one policy step
    def get_action(s,obs):
        s.collect(); s.known=s.k; o=np.asarray(obs,float); T=o[s.oT]; T=np.where((T>150)&(T<450),T,T*s.ts+s.tm); toa=float(o[s.oO]); wat=float(o[s.oW]); cnt=float(round(o[s.oN]))
        if s.hour is None:
            h=(math.atan2(o[s.oh[0]],o[s.oh[1]])%(2*math.pi))*12/math.pi; d=int(round((math.atan2(o[s.oh[2]],o[s.oh[3]])%(2*math.pi))*7/(2*math.pi)))%7; s.start=(h,d); s.calendar(h,d)
        elif s.k>=s.cfg['steps']: s.cfg['steps']=10**9; seen=s.toa; s.calendar(*s.start); s.toa=seen      # the episode is longer than published: carry on as if it had no end
        k=s.k; F=s.F; F.push(T,toa,wat,cnt,10*s.area*(1. if s.office[k] else .2))
        if s.cfg['fix_bias']:
            if k>=2 and s.prev_pred is not None and s.office[k] and s.office[k-1] and F.err<.005 and cnt==s.prev_cnt:
                s.bias+=s.cfg['bias']*np.clip(T-s.prev_pred-s.bias,-.005,.005)
        elif k and s.office[k] and s.office[k-1]: s.bias+=s.cfg['bias']*np.clip(T-s.E.pred-s.bias,-.005,.005)      # what the one-step forecast of a zone misses on average
        if k>=2 and (len(F.T)-1 in s.IDENTIFY_AT[bool(s.work[0])] or (k%72==0 and F.err>.004 and s.redo<6)):
            s.redo+=k%72==0 and k>262; F.begin()    # scheduled, or because the model stopped explaining the sensors
        F.work(s.cfg['id_seconds'])     # a long estimate continues over the next steps, so that no step gets near the server's 60 s limit
        work=s.work[k]; mem=s.mem.on; empty=s.mem.check(s,k,cnt); s.holiday(k,cnt,empty); s.pk=s.pk if mem==s.mem.on else -99; s.pk=s.pk if s.work[k]==work or not s.cfg['background'] else -99; x,Tn=F.now(); s.toa[k]=toa; s.n=F.n; s.perz=max(F.perz,int(s.mem.p.rooms.max())) if s.mem.on else F.perz
        if s.cfg['fix_gas'] and k in (24,144,288,720,1440): s._refresh_weights()
        if F.ver!=s.ver:   # new material estimate: rebuild the control model
            m=F.m; s.M=Model(m['lam1'],m['ap'],m['uq'],m['se'],m['am'],s.area,s.Z); s.red=shrink(s.M,x); s.E=Equipment(s.M); s.plan=None; s.ver=F.ver
        A=s.decide(x,Tn,wat,toa,toa+(toa-s.toa[k-1] if k else 0.)); s.prev_pred=s.last_pred; s.last_pred=s.E.pred.copy(); s.prev_cnt=cnt; a=s.encode(A); s.prepare(x,Tn,toa,wat); return a
    def holiday(s,k,cnt,empty=False):
        """a weekday on which nobody turns up after opening. The odds of a holiday start from the calendar (11 US federal holidays, more than half of them on Mondays) and
        every empty step multiplies them by exp(people/36). The building is given up until the midnight cycle ends once the odds pass `holiday_odds`: a wrong stop lets the
        air cool by several degrees and costs about 4.5 steps of normal running (measured), a correct one saves every further step. One arrival cancels it"""
        if k==0: return
        s.zero=s.zero+1 if s.work[k-1] and 6<=s.hour[k-1]<13 and cnt==0 else 0; i=max(k-int(round(s.hour[k]*12)),0)
        if empty: s.work[k:i+288]=False; s.zero=0; (s._refresh_weights() if s.cfg['fix_gas'] else None); return
        if cnt>0 and s.dow[k]<5 and not s.work[k]: s.work[i:i+288]=True; (s._refresh_weights() if s.cfg['fix_gas'] else None)
        if s.zero:
            p=s.cfg['holiday_monday'] if s.dow[k]==0 else s.cfg['holiday_other']; people=s.nz*s.F.perz
            if p/(1-p)*math.exp(min(s.zero*people/36.,50.))>s.cfg['holiday_odds']: s.work[k:i+288]=False; s.zero=0; (s._refresh_weights() if s.cfg['fix_gas'] else None)
    def encode(s,A):
        c=np.zeros(s.nc); d=np.zeros(s.nd,np.int32); c[s.ti]=(A['sat']-285)/10-1; c[s.pi]=A['pr']/1000-1; c[s.ri]=2*A['rec']-1; c[s.wi]=(A['tws']-310)/20-1; c[s.dpi]=A['dp']/10-1; c[s.di]=2*A['dam']-1; c[s.vi]=2*A['val']-1
        if not np.isfinite(c).all(): raise ValueError('non-finite action')
        c=np.clip(c,-1,1).astype(np.float32); d[:s.na]=A['on']; d[s.na]=1 if A['dp']>0 else 0; u=(c.astype(float)+1)/2
        s.F.A.append(dict(on=A['on'].copy(),sat=285+20*u[s.ti],pr=2000*u[s.pi],rec=u[s.ri],dp=20*u[s.dpi]*(d[s.na]==1),dam=u[s.di],val=u[s.vi])); s.k+=1
        return {'continuous_action':c,'discrete_action':d}
