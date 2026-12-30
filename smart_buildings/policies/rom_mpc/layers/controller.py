"""Layer 4 inputs, the hand-over of prices to Layers 5 and 6, and the policy loop. Units: K, W, m3/s, Pa; one step = 300 s.
Every step: filter the sensors (Layers 2 and 3), renew the 36-hour plan (Layer 4), and run every air handler at the setting that is cheapest at the plan's prices (Layers 5 and 6)."""
import math,re
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from dispatch import *
from planner import optimise,optimise_tree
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
         recourse=False,rec_lag=2.,rec_beta=1.,rec_blend=0.,rec_jensen=False,
         st_mpc=False,st_k=3,st_shared=1,st_hol=True,st_keep_lag=False)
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
        s.F.fix_rebuild=bool(s.cfg['fix_rebuild']); s.area=s.F.area; s.k=0; s.known=0; s.job=None; s.ver=-1; s.zero=0; s.redo=0; s.hour=None; s.plan=None; s.pk=-99; s.planned_ver=-2; s.bias=np.zeros(nz); s.prev_pred=None; s.last_pred=None; s.prev_cnt=None; s.tree_plan=None; s.tree_mom=None; s.last_tree_Q=None; s.mem=Recall(md); Memory.source=s if Memory.fresh else None; Memory.fresh=False; s.F.who=s.who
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
        if s.cfg['rec_jensen']:
            a_arr=np.where(seen,int(round(known)),0); M_arr=np.maximum(N-s.perz-a_arr,0)
            p_oth=np.where(seen,1.-(1.-p_new)*(q**A),1.-(q**A)); u_row=_GL_U[None,:]
            inv_E=(np.power(u_row,a_arr[:,None])*np.power(1.-p_oth[:,None]+p_oth[:,None]*u_row,M_arr[:,None]))@_GL_WU
            alpha_t=(COMFORT*inv_E)[:,None]
        else:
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
    def _tree_scenarios(s,step,k,t,n,b,mean):
        """Build deterministic quantile + optional holiday scenario tree when building-wide occupancy uncertainty exists.
        Returns None when K=1 fallback should be used (afternoons, weekends, or memory active)."""
        cfg=s.cfg
        if not cfg['st_mpc'] or s.mem.on: return None
        N_cap=s.nz*s.perz; k1=max(s.known-1,0); today=k1-int(round((s.hour[k1]-6)*12))
        c_obs,n_vec,known=(s.F.cnt[-1],s.n,s.n.sum()) if s.F.cnt and k1>=today else (0.,0*s.n,0.)
        empty_slots=max(N_cap-int(round(known)),0)
        in_work_morn=bool(s.work[k]) and (s.hour[k]<13.)
        in_prestart=(not bool(s.office[k])) and bool(s.work[k:min(k+96,len(s.work))].any())
        # Exact Bayesian holiday posterior for current/upcoming workday
        p_hol=0.; target_day=-1
        if in_work_morn:
            target_day=today
            if c_obs<=0 and s.hour[k]>=6.:
                p0=cfg['holiday_monday'] if s.dow[k]==0 else cfg['holiday_other']
                odds=(p0/(1.-p0))*math.exp(min(s.zero*N_cap/36.,50.)); p_hol=odds/(1.+odds)
            elif c_obs<=0 and s.hour[k]<6.:
                p_hol=cfg['holiday_monday'] if s.dow[k]==0 else cfg['holiday_other']
        elif in_prestart:
            nxt=np.flatnonzero(s.work[k:min(k+96,len(s.work))])
            if len(nxt)>0:
                kn=k+int(nxt[0]); target_day=kn-int(round((s.hour[kn]-6)*12))
                p_hol=cfg['holiday_monday'] if s.dow[kn]==0 else cfg['holiday_other']
        if not ((in_work_morn and (p_hol>0.005 or empty_slots>0)) or in_prestart): return None
        # Stratification quantiles (exact normal z-scores, pure NumPy)
        K_base=int(cfg['st_k'])
        if K_base==3:
            z_qs=np.array([-1.03643339,0.0,1.03643339]); w_base=np.array([0.25,0.50,0.25])
        elif K_base==4:
            z_qs=np.array([-1.15034938,-0.31863936,0.31863936,1.15034938]); w_base=np.full(4,0.25)
        else:
            from scipy.special import ndtri
            u_q=(np.arange(K_base)+0.5)/K_base; z_qs=ndtri(u_q); w_base=np.full(K_base,1.0/K_base)
        add_hol=bool(cfg['st_hol']) and (p_hol>0.005) and (target_day>=0)
        pk=np.concatenate([w_base*(1.-p_hol),[p_hol]]) if add_hol else w_base.copy()
        K_eff=len(pk)
        ts=step+1; day=ts-np.round((s.hour[ts]-6)*12).astype(int); noon=day+84; inside=(s.work&s.open)[ts]
        q=P_STAY; seen=day==today; at=np.where(seen,np.maximum(k1,day-1),day-1)
        here=min(c_obs/known,1.) if known else 1.; p_new=max(c_obs-known,0.)/max(N_cap-known,1.)
        A=np.maximum(np.minimum(ts,noon-1)-at,0); D=np.maximum(ts-np.maximum(noon-1,at),0)
        p_vac=np.where(seen,(1.-(1.-p_new)*q**A)*q**D,(1.-q**A)*q**D)
        M_vac=np.where(seen,float(empty_slots),float(N_cap))
        E_stay=np.where(seen,known*here*(q**D),0.)
        n_cur=np.where(seen[:,None],n_vec,0.); E_occ_z=n_cur*(here*(q**D))[:,None]
        emp_slot_z=np.maximum(s.perz-n_cur,0.)
        # Also prepare optional lag recourse arrays if st_keep_lag=True
        if cfg['st_keep_lag']:
            Lo_r,Hi_r,wl_r,wh_r,wql_r,wqh_r=s.band_recourse(ts)
        else:
            Lo_r=np.where(inside,COLD,cfg['frost'] or -FAR); Hi_r=np.where(inside,HOT,FAR)
        Lo=np.maximum.reduceat(Lo_r,t[:-1]-k); Hi=np.minimum.reduceat(Hi_r,t[:-1]-k)
        part=((step+1-np.repeat(t[:-1],n))/np.repeat(b,n))[:,None]
        def _agg(w_arr):
            Wa=mean(w_arr*part); Wa[:-1]+=(mean(w_arr*(1-part))*b[:,None])[1:]/b[:-1,None]; return Wa
        J=len(b); nz=s.nz; base_eq=10*s.area*np.where(s.office[step],1.,.2)[:,None]
        W_k=np.zeros((K_eff,J,nz)); Wh_k=np.zeros((K_eff,J,nz)); Wql_k=np.zeros((K_eff,J,nz)); Wqh_k=np.zeros((K_eff,J,nz)); heat_k=np.zeros((K_eff,J,nz))
        mu_v=M_vac*p_vac; sig_v=np.sqrt(np.maximum(M_vac*p_vac*(1.-p_vac),0.))
        for bi in range(K_eff):
            is_hol=add_hol and (bi==K_eff-1)
            if is_hol:
                dN=mu_v.copy(); hol_mask=(day==target_day)
                dN[hol_mask]=0.; E_occ_b=np.where(hol_mask[:,None],0.,E_occ_z); E_stay_b=np.where(hol_mask,0.,E_stay); ins_b=inside&(~hol_mask)
            else:
                dN=np.clip(mu_v+z_qs[bi]*sig_v,0.,M_vac); E_occ_b=E_occ_z; E_stay_b=E_stay; ins_b=inside
            N_b=(E_stay_b+dN)*ins_b
            E_emp_b=emp_slot_z*(dN/np.maximum(M_vac,1.))[:,None]
            E_b=(E_occ_b+E_emp_b)*ins_b[:,None]
            # Exact coupled branch comfort denominator: COMFORT / max(N_b, 1)
            w_b=E_b*(COMFORT*ins_b*(N_b>1e-6)/np.maximum(N_b,1.))[:,None]
            if cfg['frost']>0: w_b[~ins_b]=COMFORT/nz
            if cfg['st_keep_lag'] and not is_hol:
                # Blend Stage-1 / empty morning zones with 3-step lag recourse weights
                morn_emp=ins_b[:,None]&(s.hour[ts]<13.)[:,None]&(n_cur<.5)
                wl_b=np.where(morn_emp,wl_r,w_b); wh_b=np.where(morn_emp,wh_r,w_b)
                wql_b=np.where(morn_emp,wql_r,0.); wqh_b=np.where(morn_emp,wqh_r,0.)
                W_k[bi]=_agg(wl_b); Wh_k[bi]=_agg(wh_b); Wql_k[bi]=_agg(wql_b); Wqh_k[bi]=_agg(wqh_b)
            else:
                Wa=_agg(w_b); W_k[bi]=Wa; Wh_k[bi]=Wa
            heat_k[bi]=mean(base_eq+PERSON*E_b)
        if not (W_k.any() or Wh_k.any() or Wql_k.any() or Wqh_k.any()): return None
        return pk,W_k,Wh_k,Wql_k,Wqh_k,heat_k,Lo,Hi
    # ---- Layer 4: inputs of the plan. Every input of a block is the mean over its steps
    def replan(s,x,toa,wat,k):
        """plan from the start of step k with zone state x; k is the present step, or the next one when the plan is made in the background"""
        M=s.M; cfg=s.cfg; nz=s.nz; na=s.na; t=[k]; f32=lambda a:np.ascontiguousarray(a,dtype=np.float32); old=s.plan; s.plan=None; s.pk=k; s.planned_ver=s.ver
        while t[-1]<k+cfg['horizon']: o=t[-1]-k; z=1 if o<6 else 3 if o<36 else 6 if o<84 else 12 if o<144 else 24; t.append(((t[-1]+s.first)//z+1)*z-s.first)      # blocks follow the clock and grow with the distance
        t=np.array(t); i=np.arange(k+1,t[-1]); c=s.office; t=np.union1d(t,i[(c[i]&~c[i+1])|(c[i]&~c[i-1])]); n=np.diff(t); b=n.astype(float); J=len(b); step=np.arange(k,t[-1]); mean=lambda a:(np.add.reduceat(a,t[:-1]-k,0).T/b).T
        tree=s._tree_scenarios(step,k,t,n,b,mean) if cfg['st_mpc'] else None
        if tree is not None:
            pk,W_k,Wh_k,Wql_k,Wqh_k,heat_k,Lo,Hi=tree; K_eff=len(pk)
            out=mean(s.forecast(step)); wE=mean(s.wE[step+1]); wG=mean(s.wG[step+1])
            mid=.5*(t[1:]+t[:-1]); Q_k=np.zeros((K_eff,J,nz),np.float32); mo_k=np.zeros((K_eff,J,nz),np.float32); ve_k=np.zeros((K_eff,J,nz),np.float32)
            go=(cfg['cold'],cfg['lr_cold'],.03,0)
            if s.tree_plan is not None and s.tree_plan[0].shape[0]==K_eff:
                ti=np.clip(np.searchsorted(s.tree_plan[1],mid,side='right')-1,0,s.tree_plan[0].shape[1]-1)
                Q_k=s.tree_plan[0][:,ti].copy(); mo_k=s.tree_mom[0][:,ti].copy(); ve_k=s.tree_mom[1][:,ti].copy(); go=(cfg['warm'],cfg['lr'],cfg['lr_end'],100000)
            elif old is not None:
                ti=np.clip(np.searchsorted(old[1],mid,side='right')-1,0,len(old[0])-1)
                Q_k=np.broadcast_to(f32(old[0][ti])[None,:,:],(K_eff,J,nz)).copy()
                mo_k=np.broadcast_to(f32(s.mom[0][ti])[None,:,:],(K_eff,J,nz)).copy()
                ve_k=np.broadcast_to(f32(s.mom[1][ti])[None,:,:],(K_eff,J,nz)).copy()
                go=(cfg['warm'],cfg['lr'],cfg['lr_end'],100000)
            if np.abs(s.red[2]@f32(s.red[0].T@x)-M.se@x).max()>.02: s.red=shrink(M,x); s.renew+=1
            V,lr,se,ap,uq,am=s.red; l1=1/(1+lr); lb=f32(l1**b[:,None]); geo=f32((1-l1**b[:,None])/np.maximum(lr,1e-9)); xr=f32(V.T@x)
            water=np.minimum(349.,wat+HEATUP*np.maximum(mid-s.known-1,0))
            rho=(TD-.7*COLD-.3*toa)/(TD-COLD); ah=f32(rho*uq-(rho-1)*ap) if rho>1 else ap
            air=.7*max((se@xr).mean(),289.)+.3*out; qcap=reheat_limit(water,air)
            F0_k=f32(np.outer(out,am)[None,:,:]+np.einsum('kjz,zm->kjm',heat_k,uq))
            iters_tree=max(60,int(round(go[0]/math.sqrt(K_eff))))
            Qb_k,Tb_k,_,mu,own,mo_k,ve_k=optimise_tree(xr,lb,geo,se,ap,ah,F0_k,Q_k,pk,out,wE,wG,W_k,Lo,Hi,M.zahu,na,b,iters_tree,qcap,go[1],s.area*60.,mo_k,ve_k,go[3],np.full(J,cfg['run']),4,go[2],W_hi_k=Wh_k,Wq_lo_k=Wql_k,Wq_hi_k=Wqh_k,n_shared=cfg['st_shared'])
            s.tree_plan=(Qb_k,t); s.tree_mom=(mo_k,ve_k); s.last_tree_Q=Qb_k
            # Weighted average trajectory for dispatch ahead tank lookahead & warm-start handoff
            Q_nom=np.tensordot(pk,Qb_k,axes=(0,0)).astype(np.float32); T_nom=np.tensordot(pk,Tb_k,axes=(0,0)).astype(np.float32)
            mo_nom=np.tensordot(pk,mo_k,axes=(0,0)).astype(np.float32); ve_nom=np.tensordot(pk,ve_k,axes=(0,0)).astype(np.float32)
            s.mom=(mo_nom,ve_nom); s.air=air; s.plan=(Q_nom,t,mu,own,T_nom)
            return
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
        if np.abs(s.red[2]@f32(s.red[0].T@x)-M.se@x).max()>.02: s.red=shrink(M,x); s.renew+=1      # the small model of the planner no longer holds the present state
        V,lr,se,ap,uq,am=s.red; l1=1/(1+lr); lb=f32(l1**b[:,None]); geo=f32((1-l1**b[:,None])/np.maximum(lr,1e-9)); xr=f32(V.T@x)
        water=np.minimum(349.,wat+HEATUP*np.maximum(mid-s.known-1,0))
        if cfg['fix_air']:
            T_blk=old[4][i].mean(1) if old is not None else np.full(J,float((se@xr).mean()))
            air=.7*np.maximum(T_blk,250.)+.3*out
            rho_vec=f32(np.maximum((TD-.7*COLD-.3*out)/(TD-COLD),1.))
            qcap=reheat_limit(water,air)
            Q,T,_,mu,own,mo,ve=optimise(xr,lb,geo,se,ap,uq,f32(np.outer(out,am)+heat@uq),f32(Q),out,wE,wG,W,Lo,Hi,M.zahu,na,b,go[0],qcap,go[1],s.area*60.,mo,ve,go[3],np.full(J,cfg['run']),4,go[2],rho_vec=rho_vec,W_hi=W_hi,Wq_lo=Wq_lo,Wq_hi=Wq_hi)
        else:
            rho=(TD-.7*COLD-.3*toa)/(TD-COLD); ah=f32(rho*uq-(rho-1)*ap) if rho>1 else ap        # reheat spreads over the zone, supply air cools at the diffusers
            air=.7*max((se@xr).mean(),289.)+.3*out        # what the coils can bring with water that warms up as fast as it can
            qcap=reheat_limit(water,air)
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
