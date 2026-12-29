"""Layer 7: action validation and fallback. The model-based controller is primary; a model-free thermostat takes over if it
raises, returns a malformed action, or if its own state estimate stops agreeing with the sensors."""
import math,re,time,traceback
import numpy as np
from controller import Controller,_nat
from memory import Memory
class Thermostat:
    """proportional zone control on sensors only; needs no model, keeps no state"""
    def __init__(s,md):
        ix={str(q):i for i,q in enumerate(md['observation_field_names'])}; za=md['zone_action_indices']; s.zones=sorted(za,key=_nat); asg=md['ahu_zone_assignments']; ah=sorted(asg,key=_nat); s.na=len(ah)
        num={int(re.search(r'(\d+)$',z).group(1)):i for i,z in enumerate(s.zones)}; s.Z=np.zeros(len(s.zones),int)
        for a,h in enumerate(ah):
            for r in asg[h]: s.Z[num[int(re.search(r'(\d+)$',str(r)).group(1))]]=a
        s.di=np.array([za[z]['supply_air_damper_percentage_command'] for z in s.zones]); s.vi=np.array([za[z]['reheat_valve_percentage_command'] for z in s.zones])
        s.ti=np.array(md['temp_indices']); pi=list(md['pressure_indices']); s.pi=np.array(pi[:s.na]); s.dpi=pi[s.na] if len(pi)>s.na else list(md['water_indices'])[1]; s.ri=np.array(md['recirculation_indices']); s.wi=list(md['water_indices'])[0]
        s.nc=int(md['n_continuous_action']); s.nd=int(md['n_discrete_action']); s.oT=np.array([ix[f'{z}_zone_air_temperature_sensor'] for z in s.zones]); s.oO=ix[f'ahs_{ah[0]}_outside_air_temperature_sensor']; s.oh=(ix['hod_sin_000'],ix['hod_cos_000'],ix['dow_sin_000'],ix['dow_cos_000'])
        nm=md.get('observation_normalization_metadata',{}).get('zone_air_temperature_sensor',{}); s.tm,s.ts=float(nm.get('sample_mean',295.)),float(nm.get('sample_std',5.))
    def get_action(s,obs):
        o=np.nan_to_num(np.asarray(obs,float),nan=0.,posinf=0.,neginf=0.); T=o[s.oT]; T=np.where((T>150)&(T<450),T,T*s.ts+s.tm); toa=o[s.oO] if 150<o[s.oO]<400 else 283.
        h=(math.atan2(o[s.oh[0]],o[s.oh[1]])%(2*math.pi))*12/math.pi; d=int(round((math.atan2(o[s.oh[2]],o[s.oh[3]])%(2*math.pi))*7/(2*math.pi)))%7
        lead=max(0.,min(3.,.25*max(np.max(294.-T),np.max(T-297.),0.))); act=d<5 and 6-lead<=h<19
        c=np.zeros(s.nc); dd=np.zeros(s.nd,np.int32); c[s.ti]=1.; c[s.pi]=-.8; c[s.ri]=.4; c[s.wi]=-1.; c[s.dpi]=-1.; c[s.di]=-1.; c[s.vi]=-1.
        if act:
            eh=np.clip(294.3-T,0,None); ec=np.clip(T-296.7,0,None); mh,mc=np.zeros(s.na),np.zeros(s.na); np.maximum.at(mh,s.Z,eh); np.maximum.at(mc,s.Z,ec); on=(mh>0)|(mc>0); heat=mh>=mc
            dd[:s.na]=on; pr=np.clip(300+900*np.maximum(mh,mc),300,1600); c[s.pi]=pr/1000-1; c[s.ti]=np.where(heat,1.,-1.); hz=heat[s.Z]
            c[s.di]=2*np.clip(np.where(hz,.1+.8*eh,.1+.9*ec),.1,1)-1; c[s.vi]=2*np.where(hz,np.clip(.8*eh,0,1),0.)-1
            if (eh>0).any(): dd[s.na]=1; c[s.wi]=1.; c[s.dpi]=0.
        return {'continuous_action':np.clip(c,-1,1).astype(np.float32),'discrete_action':dd}
class Budget:
    """wall-clock governor: no building data, only elapsed time. Kaggle allows 9 hours for 30 scenarios. It projects the end of the whole evaluation for every rung of the
    ladder below, from the measured time of steps without a plan, with a short plan and with a full plan, and takes the highest rung that still ends inside LIMIT"""
    LADDER=((1,200),(1,100),(2,100),(3,100),(6,100),(12,100))      # steps between plans, iterations per plan
    LIMIT=8.4*3600; EPISODE=8640; TOTAL=30*EPISODE; WORK=.625; clock=time.time      # WORK: share of the steps near office hours, the only ones the ladder applies to
    start=time.time(); steps=0; rung=0; used=[0]*6; last=None; planned=0
    sums=[[0.,0] for _ in range(3)]; here=[[0.,0] for _ in range(3)]      # time and number of steps without a plan, with a short and with a full one: whole run, present scenario
    @classmethod
    def scenario(b): b.here=[[0.,0] for _ in range(3)]; b.last=None
    @classmethod
    def cost(b,q,back):
        """ms-scale means of the three kinds of steps; a kind that was not measured yet comes from `back` or, for the short plan, counts half of the full plan's extra time"""
        c=[h[0]/h[1] if h[1]>200 else w for h,w in zip(q,back)]
        if c[1] is None and None not in (c[0],c[2]): c[1]=.5*(c[0]+c[2])
        return c
    @classmethod
    def choose(b):
        now=b.clock(); b.steps+=1; b.used[b.rung]+=1
        if b.last is not None and now-b.last<1.:      # longer steps (identification of the building) are part of the set-up
            for q in (b.sums[b.planned],b.here[b.planned]): q[0]+=now-b.last; q[1]+=1
        b.last=now
        if b.steps%12==0 and b.steps>3000:
            whole=b.cost(b.sums,[None]*3); own=b.cost(b.here,whole)
            if None not in whole:
                gone=now-b.start; setup=max(gone-sum(q[0] for q in b.sums),0.)/math.ceil(b.steps/b.EPISODE); left=max(b.EPISODE-(b.steps-1)%b.EPISODE-1,0); later=max(b.TOTAL-b.steps-left,0)
                for b.rung,(m,n) in enumerate(b.LADDER):
                    f=b.WORK/m+(1-b.WORK)/12; i=2 if n==200 else 1
                    if gone+left*(own[0]+f*(own[i]-own[0]))+later*(whole[0]+f*(whole[i]-whole[0]))+setup*later/b.EPISODE<=b.LIMIT: break
        return b.LADDER[b.rung]
class Guarded:
    def __init__(s,md,action_spec=None,cfg=None):
        s.safe=Thermostat(md); s.main=None; s.fail=0; s.steps=0; s.err=None; s.spec=action_spec; s.args=(md,cfg); s.retry=0; s.last=None; Budget.scenario(); Memory.begin()
        s._make()
    def _make(s):
        try: s.main=Controller(s.args[0],None,s.args[1])
        except Exception: s.err=traceback.format_exc(); s.main=None
    def ok(s,a):
        c,d=a['continuous_action'],a['discrete_action']; return c.shape==(s.safe.nc,) and d.shape==(s.safe.nd,) and np.isfinite(c).all() and np.abs(c).max()<=1. and np.isin(d,(0,1)).all()
    def get_action(s,obs):
        s.steps+=1; a=None; obs=np.asarray(obs); bad=~np.isfinite(obs)
        if bad.any() and s.last is not None: obs=np.where(bad,s.last,obs)     # a missing reading keeps its last good value
        s.last=obs
        if s.main is not None:
            try:
                s.main.cfg['every'],s.main.cfg['warm']=Budget.choose(); a=s.main.get_action(obs); Budget.planned=(1+(s.main.cfg['warm']==200))*s.main.busy
                if not s.ok(a): raise ValueError('malformed action')
            except Exception:
                s.err=traceback.format_exc(); s.fail+=1; a=None; s.main=None; s.retry=s.steps+12
        elif s.fail<4 and s.steps>=s.retry and s.fail>0: s._make()   # restart: the filter re-identifies the building from scratch
        return a if a is not None else s.safe.get_action(obs)
