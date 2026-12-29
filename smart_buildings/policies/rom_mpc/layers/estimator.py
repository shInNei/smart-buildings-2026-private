"""Layers 2 and 3: online identification of the six hidden material values, state filter and per-zone head count."""
import time
import numpy as np
from encoder import *
from memory import MatCache
RW=4180e3; KV=4180e3*.108/3600.; TD=308.15; PERSON=70.
def air_side(T,toa,wat,A,Z,na,maxf):
    """airflow conductance G, supply temperature ts and coil duty rh of one step, from the published plant equations"""
    on=A['on']; P=np.where(on,np.maximum(A['pr'],200.),0.); r=np.clip(A['rec'],0,.7); d=np.clip(A['dam'],.1,1); v=np.clip(A['val'],0,1)
    f=np.maximum(d*2.*np.sqrt(P[Z]/2000.),1e-5); fl=np.bincount(Z,f,na); mix=r*np.bincount(Z,f*T,na)/fl+(1-r)*toa; ts=np.where(on,np.minimum(mix,A['sat']),mix)
    G=f*np.minimum(1.,maxf/fl)[Z]*RA; t=ts[Z]; gap=wat-t; rh=np.zeros(len(T))
    eff=np.minimum(1.,KV*v*np.sqrt(max(A['dp'],0.))/G); hr=TD-t; pos=gap>0; eff=np.where(pos,np.where(hr<=0,0.,np.minimum(eff,hr/np.where(pos,gap,1.))),eff); rh=eff*G*gap
    return G,t,np.where(v*max(A['dp'],0.)>0,rh,0.)
RA=1.2*1006.
class Filter:
    def __init__(s,basis,Z,na,maxf,perm):
        s.b=basis; s.Z=Z; s.na=na; s.maxf=maxf; s.perm=perm; s.area=basis.g.area[perm]; s.nz=len(perm)
        s.th=np.sqrt(LO*HI); s.T=[]; s.toa=[]; s.wat=[]; s.A=[]; s.gain=[]; s.cnt=[]; s.n=np.zeros(s.nz); s.nh=[]; s.cap=2; s.F=[]; s.err=1.; s.set_theta(s.th); s.peak=0; s.idlog=[]; s.plan=None; s.near=None; s.rebuilt=0; s.perz=1; s.full=False; s.fault=None; s.fix_rebuild=False; s.rebuilt_at=[]; s.cached_th5=None
    def mats(s,th,light=False):
        r=s.b.rom(th,(1.,.1,.01,.001),(1.,)) if light else s.b.rom(th); p=s.perm; c=np.ascontiguousarray
        return dict(lam1=1/(1+r['lam']),ap=c(r['applied'][p]),uq=c(r['uniform'][p]),se=c(r['sensed'][p]),am=r['amb'],one=r['ones'])
    def set_theta(s,th,m=None):
        s.th=th; s.m=m=m or s.mats(th); s.S0=(m['se']*m['lam1'])@m['uq'].T; s.Si=np.linalg.inv(s.S0); s.Rp=(m['se']*m['lam1'])@m['ap'].T; s.L=m['se'].T@np.linalg.inv(m['se']@m['se'].T); s.ver=getattr(s,'ver',0)+1
    # -- data in: called once per decision k with the newest readings
    def push(s,Tprev,toa,wat,count,gain):
        """Tprev=T(k-1) (T(0) on first call), toa/wat at k, count during step k-1, gain[z] W internal gains that apply in step k"""
        k=len(s.toa); s.toa.append(toa); s.wat.append(wat); s.gain.append(gain)
        if k==0: s.T.append(Tprev); s.x=s.m['one']*Tprev.mean(); s.kx=0; return
        s.cnt.append(count); s.peak=max(s.peak,count); s.perz=max(1,int(np.ceil(s.peak/s.nz-1e-9)))
        s.full|=count==0 and s.peak>0; s.cap=s.perz if s.full else 2      # one or two people per zone: certain once a whole working day has been seen
        if k>=2: s.T.append(Tprev); s.advance()
    def forced(s,j):
        """known forcing of step j; needs T(j)"""
        while len(s.F)<=j: i=len(s.F); s.F.append(air_side(s.T[i],s.toa[i],s.wat[i],s.A[i],s.Z,s.na,s.maxf))
        return s.F[j]
    def advance(s):
        """filter step j=kx -> state at j+1, using the measured T(j+1)"""
        j=s.kx; m=s.m; G,ts,rh=s.forced(j); Tn=s.T[j+1]
        xp=(s.x+m['am']*s.toa[j]+(rh+s.gain[j]+PERSON*s.n)@m['uq']+(G*(ts-Tn))@m['ap'])*m['lam1']; e=Tn-m['se']@xp
        d=s.Si@e/PERSON; tot=int(round(s.cnt[j]-s.n.sum())); dn=np.zeros(s.nz)
        if s.cnt[j]==0: dn=-s.n
        elif tot!=0 or np.abs(d).max()>.6:
            dn=np.clip(np.round(d),-s.n,s.cap-s.n) if s.err<.02 else dn; g=int(round(dn.sum()-tot))
            for _ in range(200):
                if g==0: break
                sg=-np.sign(g); ok=(s.n+dn+sg>=0)&(s.n+dn+sg<=s.cap); c=np.where(ok,np.abs(d-dn-sg)-np.abs(d-dn),1e9); z=c.argmin()
                if c[z]>1e8: break
                dn[z]+=sg; g+=sg
        s.n=s.n+dn; e2=e-PERSON*s.S0@dn; x=xp+(PERSON*dn@m['uq'])*m['lam1']; s.err=.9*s.err+.1*min(1.,np.sqrt((e2**2).mean())); s.last=(e,e2,dn)
        s.x=x+.7*(s.L@e2); s.nh.append(s.n.copy()); s.kx=j+1
    def now(s):
        """state at the present decision k (one more step, implicit in the unseen temperature); returns x,T"""
        k=len(s.toa)-1
        if k==0: return s.x,s.T[0].copy()
        return s.predict(s.x,k-1,*s.forced(k-1))
    def ahead(s,x,T):
        """state at the next decision, predicted with the action that was just chosen"""
        return s.predict(x,len(s.toa)-1,*air_side(T,s.toa[-1],s.wat[-1],s.A[-1],s.Z,s.na,s.maxf))[0]
    def predict(s,x,j,G,ts,rh):
        """state after step j, implicit in the zone temperatures"""
        m=s.m; y=(x+m['am']*s.toa[j]+(rh+s.gain[j]+PERSON*(s.who(j) if s.who else s.n))@m['uq'])*m['lam1']
        pw=np.linalg.solve(np.eye(s.nz)+G[:,None]*s.Rp,G*(ts-m['se']@y)); x=y+(pw@m['ap'])*m['lam1']; return x,m['se']@x
    # -- layer 3: Gauss-Newton on the six material values, using every reading so far
    def begin(s): s.job=s.job or s.identify()
    def work(s,seconds):
        """advance a running estimate for at most about this long (it stops between search iterations)"""
        end=time.time()+seconds
        while s.job is not None and time.time()<end:
            try: r=next(s.job,'done')
            except (MemoryError,RuntimeError,np.linalg.LinAlgError) as e: r='done'; s.fault=repr(e)      # the model in use stays in place
            if r=='done': s.job=None
    job=None
    who=None      # people per zone at a step, if somebody knows better than the last sighting
    def identify(s,Nmax=600):
        """re-estimate the six material values from all readings so far. A fit that does not reach sensor-level error is restarted
        from the prior, then in stages, from the first few readings to the full record; short records have a far simpler error surface"""
        N=min(len(s.T)-1,Nmax)
        if N<2: return
        p0=np.zeros(6)
        if s.cached_th5 is not None:
            pref=s.enc(np.concatenate([s.cached_th5,[Filter.MID[5]]])); pr_t=np.array([.01,.01,.01,.01,.01,.6])
            best=yield from s._fit(N,s.enc(s.th),pref,pr_override=pr_t)
            if best[0]<=.005:
                s.set_theta(s.dec(best[1]),best[2]); s.idlog.append((N,best[0],s.th.copy())); s.replay(); return
            # Cached materials did not explain sensors (e.g. randomized materials): fall back cleanly to full 6D fit
            MatCache.fallbacks+=1; s.cached_th5=None; s.rebuilt=0; s.near=None; s.floor=0.; s.th=Filter.MID.copy()
            if s.plan is not None:
                gm=Filter.MID; corner=lambda q:gm*(HI/LO)**(q*.38); b=ParamBasis.__new__(ParamBasis)
                yield from b.build(Geometry(*s.plan),[corner(-1.),corner(1.)],(1.,.1,.01),3e-4); b.slim(); yield; s.b=b
        best=yield from s._fit(N,s.enc(s.th),p0); first=best[0]; good=max(s.GOOD,s.floor)
        if first>good:
            r=yield from s._fit(N,p0,p0); best=min(best,r,key=lambda q:q[0]); p=p0
        if best[0]>good:
            for n in [q for q in (3,8,20,60,140) if q<N]+[N]: r=yield from s._fit(n,p,p0); p=r[1]
            if r[0]<best[0]: best=r
            if best[0]>.95*first: s.floor=min(1.3*best[0],3e-3)   # a full restart found nothing better: this is the error floor of this building
        s.set_theta(s.dec(best[1]),best[2]); s.idlog.append((N,best[0],s.th.copy())); s.replay()
        # the coarse basis cannot follow the slow heat flows of every building exactly: rebuild it around the materials found, then fit again
        if s.fix_rebuild:
            if s.plan is not None and N>=60 and s.rebuilt<4 and (s.rebuilt==0 or N>=120) and (s.near is None or np.abs(np.log(s.th/s.near)).max()>.05):
                at=s.th.copy(); b=ParamBasis.__new__(ParamBasis); yield from b.build(Geometry(*s.plan),[at],(1.,.25,.05,.01,.001),1e-4); b.slim(); yield
                s.b=b; s.near=at; s.rebuilt+=1; s.rebuilt_at.append(N); s.floor=0.; r=yield from s._fit(N,s.enc(at),p0); s.set_theta(s.dec(r[1]),r[2]); s.idlog.append((N,r[0],s.th.copy())); s.replay()
        else:
            while s.plan is not None and N>=60 and s.rebuilt<4 and (s.near is None or np.abs(np.log(s.th/s.near)).max()>.02):
                at=s.th.copy(); b=ParamBasis.__new__(ParamBasis); yield from b.build(Geometry(*s.plan),[at],(1.,.25,.05,.01,.001),1e-4); b.slim(); yield
                s.b=b; s.near=at; s.rebuilt+=1; s.rebuilt_at.append(N); s.floor=0.; r=yield from s._fit(N,s.enc(at),p0); s.set_theta(s.dec(r[1]),r[2]); s.idlog.append((N,r[0],s.th.copy())); s.replay()
    GOOD=1e-3    # K rms
    floor=0.     # raised when a full restart cannot beat the present error
    MID=np.sqrt(LO*HI)
    @staticmethod
    def enc(th):
        """search coordinates: wall and surface resistances (1/k, 1/h) add up in series, so they are searched as resistances; the rest as logs"""
        z=np.log(th/Filter.MID); z[[0,5]]=(Filter.MID/th)[[0,5]]-1; return z
    @staticmethod
    def dec(z):
        th=np.exp(z)*Filter.MID; th[[0,5]]=(Filter.MID/(1+z))[[0,5]]; return th
    def _fit(s,N,p,p0,iters=12,pr_override=None):
        """Gauss-Newton with prior and step control; returns (rms error, search coordinates, model)"""
        s.forced(N-1); nh=s.nh+[s.n]*(N-len(s.nh)); T1=np.array(s.T[1:N+1]); G=np.array([f[0] for f in s.F[:N]]); ts=np.array([f[1] for f in s.F[:N]]); toa=np.asarray(s.toa[:N])[:,None]
        U=np.array([s.F[j][2]+s.gain[j]+PERSON*nh[j] for j in range(N)]); W=G*(ts-T1); za,zb=s.enc(LO),s.enc(HI); lo,hi=np.minimum(za,zb),np.maximum(za,zb); pr=pr_override if pr_override is not None else np.array([.5,.6,.1,.6,.45,.6]); s2=(3e-4)**2*N**.5
        def res(q,light=False):
            m=s.mats(s.dec(q),light); f=U@m['uq']+W@m['ap']+toa*m['am']; x=m['one']*s.T[0].mean(); X=np.empty((N,len(x)))
            for j in range(N): x=(x+f[j])*m['lam1']; X[j]=x
            return X@m['se'].T-T1,m
        obj=lambda r,q: (r**2).sum()/s2+(((q-p0)/pr)**2).sum()
        r,m=res(p)
        for it in range(iters):
            yield
            r0=res(p,True)[0]; J=np.stack([((res(p+.02*np.eye(6)[i],True)[0]-r0)/.02).ravel() for i in range(6)],1)   # sensitivities on a lighter model
            H=J.T@J/s2+np.diag(1/pr**2); g=J.T@r.ravel()/s2+(p-p0)/pr**2; f0=obj(r,p); ok=False
            for damp in (0.,.03,.3,3.):
                q=np.clip(p-np.linalg.solve(H+damp*np.diag(np.diag(H)),g),lo,hi); rn,mn=res(q); f1=obj(rn,q)
                if f1<f0: ok=True; break
            if not ok: break
            st=np.abs(q-p).max(); p,r,m=q,rn,mn
            if st<1e-3 or f0-f1<1e-4*f0: break
        return np.sqrt((r**2).mean()),p,m
    def replay(s):
        n=len(s.T)-1; s.x=s.m['one']*s.T[0].mean(); s.n=np.zeros(s.nz); s.nh=[]; s.kx=0; s.err=.01
        for _ in range(n): s.advance()
