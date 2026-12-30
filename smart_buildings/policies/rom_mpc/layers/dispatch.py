"""Layers 5 and 6: what every zone wants at the plan's prices, and the cheapest setting of the shared air handlers for these wishes.
The building model is linear in the net heat of its zones, so that one step of a zone reads T(end) = Tf + Sd*Q: Tf without any HVAC, Sd in K per W."""
import numpy as np, numba as nb
RA=1.2*1006.; KV=4180e3*.108/3600.; TD=308.15; COP=3.5; FAN=.9
UMAX=KV*np.sqrt(20.)*.99                 # W/K, reheat coil with an open valve at full pump pressure
LEAST=.0632                              # m3/s through a closed damper at the lowest duct pressure of 200 Pa
HEATUP=2.4                               # K the hot water warms up in one step at full burner power
FMAX=20.                                 # m3/s per air handler
SUPPLY=np.array([285.,286.,287.,288.,289.,290.,291.,292.,293.,294.,295.,296.,298.,305.])      # first grid of the search
RECIRC=np.array([.7,.6,.5,.4,.3,.2,.1,0.])
SHARE=np.array([1.,.8,.62,.48,.36,.27,.2])
@nb.njit(cache=True)
def cheapest(Gmin,ts,Tf,Sd,mu,qs,ka,a,wG):
    """net heat of one zone that minimises  air + gas - mu*Q + ka/2*(Q-qs)^2  with supply air of temperature ts and at least the airflow Gmin (W/K).
    mu: value of one more watt now, qs: heat the plan wants, ka: how fast that value falls with extra heat, a: cost of one W/K of supply air, wG: cost of a watt of gas"""
    least=Gmin*(ts-Tf)/(1+Gmin*Sd); drop=Tf+Sd*least-ts      # what the minimum airflow does by itself
    if drop>.5:
        Q=qs+(mu+a/drop)/ka
        if Q<least: return min(least,qs+(mu+a*(Tf-ts)/max(Tf+Sd*Q-ts,.5*drop)**2)/ka)      # cooling: more air than the minimum; the zone gets colder with it
    Q=qs+(mu-wG)/ka; cap=Gmin*(TD-Tf)/(1+Gmin*Sd)            # reheat of the minimum airflow
    if Q>cap:                                                # beyond the hottest supply air, more air is needed as well
        lift=TD-Tf-Sd*cap; Q=qs+(mu-(wG*(TD-ts)+a)/max(lift,1.))/ka; Q=max(cap,qs+(mu-(wG*(TD-ts)+a)*(TD-Tf)/max(TD-Tf-Sd*Q,.5*lift,1.)**2)/ka) if Q>cap else cap
    return max(least,Q)
@nb.njit(cache=True)
def wish(Gmin,ts,Tf,Sd,lo,hi,w,mu,qs,ka,a,wG):
    """the same with the comfort band lo..hi (as net heat): it holds as long as keeping it costs less than the expected loss w per watt outside"""
    Q=cheapest(Gmin,ts,Tf,Sd,mu,qs,ka,a,wG)
    if Q<lo: return min(lo,cheapest(Gmin,ts,Tf,Sd,mu+w,qs,ka,a,wG))
    if Q>hi: return max(hi,cheapest(Gmin,ts,Tf,Sd,mu-w,qs,ka,a,wG))
    return Q
@nb.njit(cache=True)
def deliver(Gmin,Gmax,ts,Tf,Sd,q,wat):
    """airflow (W/K) and reheat (W) that bring the net heat q to a zone, and what they really bring inside the limits of the plant"""
    Q=Gmin*(ts-Tf)/(1+Gmin*Sd); G=Gmin; R=0.
    if q>Q:
        if q>0:
            lift=TD-Tf-Sd*q; G=max(Gmin,q/lift) if lift>1e-3 else Gmax
            G=min(G,max(Gmin,min(Gmax,UMAX*max(wat-ts,.1)/max(TD-ts,1.))))
        Q=min(q,G*(TD-Tf)/(1+G*Sd)); R=max(0.,Q-G*(ts-Tf-Sd*Q))
    elif q<0 and ts<Tf+Sd*q-1e-3: G=min(Gmax,max(Gmin,q/(ts-Tf-Sd*q))); Q=G*(ts-Tf)/(1+G*Sd)
    return G,R,Q
@nb.njit(cache=True)
def setting(zs,share,r,s,mix,zone,site,T0,G,R,Q,K):
    """cost of one step of a handler with recirculation r and supply temperature limit s, at the lowest duct pressure that gives its most demanding zone `share` of the air it asks for.
    Fills airflow G, reheat R, net heat Q and the wish K of its zones; returns cost, pressure and return air temperature"""
    Tf,Sd,lo,hi,w,mu,qs,ka=zone; toa0,toa1,wE,wG,wat=site; ts=min(mix,s); chill=wE*max(mix-s,0.)/COP; g=0.; a=wE*200/FAN*(2-r)/RA+chill
    for z in zs: g=max(g,deliver(LEAST*RA,2*RA,ts,Tf[z],Sd[z],wish(LEAST*RA,ts,Tf[z],Sd[z],lo[z],hi[z],w[z],mu[z],qs[z],ka[z],a,wG),wat)[0])
    P=min(max(200.,2000*(g/RA/2)**2*1.0002*share),2000.); Gmax=2*np.sqrt(P/2000)*RA; Gmin=.1*Gmax; a=wE*P/FAN*(2-r)/RA+chill; gas=0.; air=0.; warm=0.; back=0.; c=0.
    for z in zs:
        K[z]=wish(Gmin,ts,Tf[z],Sd[z],lo[z],hi[z],w[z],mu[z],qs[z],ka[z],a,wG); G[z],R[z],Q[z]=deliver(Gmin,Gmax,ts,Tf[z],Sd[z],K[z],wat)
        gas+=R[z]; air+=G[z]; warm+=G[z]*(Tf[z]+Sd[z]*Q[z]); back+=G[z]*T0[z]
        c+=.5*ka[z]*(Q[z]-qs[z])**2-mu[z]*Q[z]+w[z]*max(0.,lo[z]-Q[z],Q[z]-hi[z])
    c+=wG*gas+wE*air/RA*P/FAN*(2-r)+wE*air*max(0.,r*warm/air+(1-r)*toa1-s)/COP+max(0.,air/RA/FMAX-1)
    return c,P,back/air
@nb.njit(cache=True)
def dispatch(zone,site,T0,members,ptr,on,sat,pr,rec,G,R,Q,K,ka_off,refine):
    """cheapest setting of every air handler for this step. Zones start at T0; fills the handler settings on, sat, pr, rec and the zone arrays G, R, Q, K"""
    Tf,Sd,lo,hi,w,mu,qs,ka=zone; toa0=site[0]
    for h in range(len(ptr)-1):
        zs=members[ptr[h]:ptr[h+1]]; off=0.; Tr=T0[zs].mean(); hot=toa0>Tr+15; best=1e18; share,r,s=1.,.7,305.
        for z in zs: off+=.5*ka_off[z]*qs[z]**2+w[z]*max(0.,lo[z],-hi[z])
        for r1 in RECIRC:
            if r1<.7 and hot: continue
            mix=r1*Tr+(1-r1)*toa0
            for i in range(len(SUPPLY)):
                if 0<i<len(SUPPLY)-1 and mix<=SUPPLY[i-1]: break
                for f1 in SHARE:
                    c,P,_=setting(zs,f1,r1,SUPPLY[i],mix,zone,site,T0,G,R,Q,K)
                    if c<best: best=c; share,r,s=f1,r1,SUPPLY[i]
                    if P<=200.: break
        if refine:
            r0,s0,f0=r,s,share
            for dr in (-0.05,-0.025,0.0,0.025,0.05):
                r1=min(0.7,max(0.0,r0+dr))
                if r1<.7 and hot: continue
                mix=r1*Tr+(1-r1)*toa0
                for ds in (-0.8,-0.4,0.0,0.4,0.8):
                    s1=min(305.0,max(285.0,s0+ds))
                    for fm in (0.85,1.0,1.15):
                        f1=min(1.0,max(0.15,f0*fm))
                        c,P,_=setting(zs,f1,r1,s1,mix,zone,site,T0,G,R,Q,K)
                        if c<best: best=c; share,r,s=f1,r1,s1
                        if P<=200.: break
        on[h]=best<off
        if not on[h]:
            for z in zs: G[z]=0.; R[z]=0.; Q[z]=0.; K[z]=0.
            continue
        d=1.
        for it in range(5):        # the grid finds the right valley, a pattern search finds its lowest point
            mix=r*Tr+(1-r)*toa0; best,P,back=setting(zs,share,r,s,mix,zone,site,T0,G,R,Q,K)
            for move in range(6):
                for again in range(3):
                    f1,r1,s1=share,r,s
                    if move==0: f1=share*(1-.05*d)
                    elif move==1: f1=min(1.,share*(1+.05*d))
                    elif move==2: s1=min(305.,min(s,mix)+.5*d)
                    elif move==3: s1=max(285.,min(s,mix)-.5*d)
                    elif move==4: r1=max(0.,r-.05*d)
                    else: r1=min(.7,r+.05*d)
                    if (r1<.7 and hot) or (f1==share and r1==r and s1==s): break
                    m1=r1*Tr+(1-r1)*toa0; c,P,b1=setting(zs,f1,r1,s1,m1,zone,site,T0,G,R,Q,K)
                    if c>=best-1e-12: break
                    best=c; share,r,s,mix,back=f1,r1,s1,m1,b1
            Tr=back; d*=.5
        for it in range(3): mix=r*Tr+(1-r)*toa0; best,P,Tr=setting(zs,share,r,s,mix,zone,site,T0,G,R,Q,K)
        pr[h]=P; rec[h]=r; sat[h]=s if mix>s else 305.
class Model:
    """one step of the reduced heat model, as the equipment step sees it: modal state x, zone heats spread over the diffusers (ap) or over the whole zone (uq)"""
    def __init__(s,lam1,ap,uq,se,am,area,zahu):
        s.lam1,s.ap,s.uq,s.se,s.am,s.area,s.zahu=lam1,ap,uq,se,am,area,zahu; s.nz=len(area); s.na=zahu.max()+1
        s.air=(se*lam1)@ap.T; s.heat=(se*lam1)@uq.T; s.own=np.diag(s.air).copy(); s.members=np.argsort(zahu,kind='stable'); s.ptr=np.concatenate([[0],np.cumsum(np.bincount(zahu))])
    def free(s,x,toa,q):
        """zone temperatures at the end of the step without any HVAC, with internal gains q"""
        return s.se@((x+s.am*toa+q@s.uq)*s.lam1)
    def respond(s,G,ts,R,Tf):
        """exact temperatures at the end of the step with airflow G, supply temperature ts and reheat R; all zones exchange heat with each other"""
        base=Tf+s.heat@R; return base+s.air@np.linalg.solve(np.eye(s.nz)+G[:,None]*s.air,G*(ts-base))
class Equipment:
    """one step of the plant: the search above, then a Newton correction on the exact coupled response of the building"""
    def __init__(s,M): s.M=M; s.last_cpwm_sup=0; s.last_hpwm_sup=0; s.last_mu_sup=0; s.last_cpwm_hi_fm=0
    def act(s,x,T,wat,toa0,toa1,gains,Lo,Hi,W,wE,wG,qs,mu,ka,ahead,cpwm_cfg=None,hpwm_cfg=None,ka_off_cfg=None,mu_db_cfg=None,disp_refine=False):
        """Lo..Hi: comfort band at the end of the step, W: expected loss per K outside of it, qs, mu, ka: planned heat, its price and the slope of that price,
        ahead: reheat duty of the next 24 hours per block and zone, supply air temperature, steps of the block, block within the next hour and a half"""
        M=s.M; nz,na,Z=M.nz,M.na,M.zahu; Tf=M.free(x,toa0,gains); Te=Tf; c=np.ascontiguousarray; site=(float(toa0),float(toa1),float(wE),float(wG),float(wat))
        on=np.zeros(na,bool); sat=np.full(na,298.); pr=np.full(na,200.); rec=np.full(na,.7); G,R,Q,K=np.zeros((4,nz))
        ka_off=ka
        if ka_off_cfg is not None:
            ka_off_scale,cur_hr_k=ka_off_cfg
            if ka_off_scale<1. and (7.<=cur_hr_k<20.):
                in_db=(Tf>=Lo)&(Tf<=Hi); ka_off=c(np.where(in_db,ka*ka_off_scale,ka))
        def supply():
            F=np.bincount(Z,G,na); mix=np.where(F>0,rec*np.bincount(Z,G*T,na)/np.maximum(F,1e-9)+(1-rec)*toa0,280.); return mix,np.where(on,np.minimum(mix,sat),mix)[Z]
        for again in range(3):       # zones exchange heat with each other: search again with what the first search does to the neighbours
            lo=(Lo-Te)/M.own; hi=np.maximum(lo,(Hi-Te)/M.own); dispatch((c(Te),M.own,lo,hi,W*M.own,mu,qs,ka),site,T,M.members,M.ptr,on,sat,pr,rec,G,R,Q,K,ka_off,bool(disp_refine)); mix,ts=supply()
            if again==2 or not on.any(): break
            Te=M.respond(G,ts,R,Tf)-M.own*Q
        if on.any():
            Lo=np.where(K<lo-1.,-1e6,Lo); Hi=np.where(K>hi+1.,1e6,Hi)      # a limit that is not worth its price stays given up
            run=on[Z]; Gmax=2*np.sqrt(pr[Z]/2000)*RA; coil=lambda:np.minimum(G*np.maximum(TD-ts,0),UMAX*np.maximum(wat-ts,.1)); per_watt=np.diag(M.heat); warm=R>0; cap=coil()
            for _ in range(4):
                Tp=M.respond(G,ts,R,Tf); f=(1+G*M.own)/per_watt; low=(Lo-Tp)*f; high=(Hi-Tp)*f; need=R+low-cap
                G=np.where(run&(need>1.)&(cap<UMAX*np.maximum(wat-ts,.1)*.999),np.minimum(Gmax,G+need/np.maximum(TD-Tp,3.)),G); cap=coil()       # the lower limit needs more warm air
                keep=np.where(warm,np.clip(Q+G*(Tp-ts),0,cap),0.); R=np.where(run,np.maximum(keep,np.where((low>0)|(R>keep),np.clip(R+low,0,cap),0.)),R)
                G=np.where(run&(R<=0)&(high<0)&(ts<Tp-1),np.clip(G+high/(ts-Tp-1e-9),.1*Gmax,Gmax),G); mix,ts=supply()                          # the upper limit needs more cool air
            # lowest duct pressure that still gives the largest zone its air: same flows, wider open dampers, less fan power
            g=np.zeros(na); np.maximum.at(g,Z,G); least=G<=.1*Gmax*1.001; pr=np.where(on,np.clip(2000*(g/RA/2)**2*1.0002,200.,pr),pr); Gmax=2*np.sqrt(pr[Z]/2000)*RA
            G=np.where(run,np.where(least,.1*Gmax,np.minimum(G,Gmax)),0.); mix,ts=supply(); R=np.minimum(R,coil())
        s.last_cpwm_sup=0; s.last_hpwm_sup=0; s.last_mu_sup=0; s.last_cpwm_hi_fm=0
        if cpwm_cfg is not None and on.any():
            cpwm_fm_lo,cpwm_margin_k,cpwm_emp_tol_k,cpwm_cg_max,cpwm_cg_ratio,cpwm_econ,cur_hr,n_obs,is_work,emp_w_hi=cpwm_cfg
            changed=False
            for h in range(na):
                if not on[h]: continue
                zm=(Z==h)
                Fm_h=float(G[zm].max())/RA
                if not (0.<Fm_h<cpwm_fm_lo): continue
                if not ((cpwm_econ or toa0>float(T[zm].mean())+.5) and float(Q[zm].sum())<-10. and float(R[zm].sum())<=1.): continue
                occ_m=zm&(n_obs>.5)
                if cpwm_cg_max>0.:
                    if occ_m.any():
                        if bool(np.any(Tf[occ_m]>Hi[occ_m]+cpwm_cg_max)): continue
                        dC=float(np.sum(W[occ_m]*np.maximum(Tf[occ_m]-Hi[occ_m],0.)))
                        if dC>0.:
                            air_h=float(G[zm].sum())
                            fan_w=(air_h/RA)*float(pr[h])/FAN*(2.-float(rec[h]))
                            chill_w=air_h*max(float(mix[h])-float(sat[h]),0.)/COP
                            saved_EG=wE*(fan_w+chill_w)+wG*float(R[zm].sum())
                            if dC>=cpwm_cg_ratio*saved_EG: continue
                else:
                    if occ_m.any() and bool(np.any(Tf[occ_m]>Hi[occ_m]-cpwm_margin_k)): continue
                emp_m=zm&(n_obs<=.5)&emp_w_hi
                if emp_m.any() and bool(np.any(Tf[emp_m]>Hi[emp_m]+cpwm_emp_tol_k)): continue
                if is_work and (5.75<=cur_hr<6.25) and bool(np.any(Tf[zm]>Hi[zm]-cpwm_margin_k)): continue
                on[h]=False; G[zm]=0.; R[zm]=0.; Q[zm]=0.; s.last_cpwm_sup+=1; changed=True
                if Fm_h>=0.632: s.last_cpwm_hi_fm+=1
            if changed: mix,ts=supply()
        if hpwm_cfg is not None and on.any():
            hpwm_fm_lo,hpwm_margin_k,hpwm_emp_tol_k,hpwm_all_day,cur_hr,n_obs,emp_w_lo=hpwm_cfg
            hr_ok=(not (5.5<=cur_hr<6.25)) if hpwm_all_day else (7.<=cur_hr<20.)
            if hr_ok:
                changed=False
                for h in range(na):
                    if not on[h]: continue
                    zm=(Z==h)
                    Fm_h=float(G[zm].max())/RA
                    if not (0.<Fm_h<hpwm_fm_lo): continue
                    if not (toa0<float(T[zm].mean())-.5 and float(R[zm].sum())>1. and float(Q[zm].sum())>10.): continue
                    if bool(np.any(T[zm]<Lo[zm])): continue
                    if hpwm_all_day and cur_hr<5.5 and bool(np.any(Tf[zm]<294.)): continue
                    occ_m=zm&(n_obs>.5)
                    if occ_m.any() and bool(np.any(Tf[occ_m]<Lo[occ_m]+hpwm_margin_k)): continue
                    emp_m=zm&(n_obs<=.5)&emp_w_lo
                    if emp_m.any() and bool(np.any(Tf[emp_m]<Lo[emp_m]-hpwm_emp_tol_k)): continue
                    on[h]=False; G[zm]=0.; R[zm]=0.; Q[zm]=0.; s.last_hpwm_sup+=1; changed=True
                if changed: mix,ts=supply()
        if mu_db_cfg is not None and on.any():
            mu_db_scale,mu_db_mode,cur_hr,n_obs=mu_db_cfg
            if mu_db_scale<1. and not (5.5<=cur_hr<6.25):
                changed=False
                lo_q=(Lo-Tf)/M.own; hi_q=np.maximum(lo_q,(Hi-Tf)/M.own)
                for h in range(na):
                    if not on[h]: continue
                    zm=(Z==h)
                    if mu_db_mode=='heat' and not (float(Q[zm].sum())>10. or float(R[zm].sum())>1.): continue
                    if mu_db_mode=='cool' and not (float(Q[zm].sum())<-10. and float(R[zm].sum())<=1.): continue
                    Fm_h=float(G[zm].max())/RA
                    if not (0.<Fm_h<0.6325): continue
                    occ_m=zm&(n_obs>.5)
                    if occ_m.any():
                        if bool(np.any(Tf[occ_m]<Lo[occ_m]+.05)) or bool(np.any(Tf[occ_m]>Hi[occ_m]-.05)): continue
                    else:
                        if bool(np.any((Lo[zm]>200.)&(Tf[zm]<Lo[zm]+.05))) or bool(np.any((Hi[zm]<400.)&(Tf[zm]>Hi[zm]-.05))): continue
                    air_h=float(G[zm].sum())
                    if air_h<=1e-9: continue
                    eg_h=wE*((air_h/RA)*float(pr[h])/FAN*(2.-float(rec[h]))+air_h*max(float(mix[h])-float(sat[h]),0.)/COP)+wG*float(R[zm].sum())
                    best_sc=eg_h+float(.5*np.sum(ka[zm]*(Q[zm]-qs[zm])**2))+mu_db_scale*float(np.sum(-mu[zm]*Q[zm]))+float(np.sum(W[zm]*M.own[zm]*np.maximum(0.,np.maximum(lo_q[zm]-Q[zm],Q[zm]-hi_q[zm]))))
                    off_v=float(.5*np.sum(ka_off[zm]*(qs[zm]**2)))+float(np.sum(W[zm]*M.own[zm]*np.maximum(0.,np.maximum(lo_q[zm],-hi_q[zm]))))
                    if best_sc>=off_v:
                        on[h]=False; G[zm]=0.; R[zm]=0.; Q[zm]=0.; s.last_mu_sup+=1; changed=True
                if changed: mix,ts=supply()
        s.pred=M.respond(G,ts,R,Tf)
        # hot water: lowest pump pressure that serves every coil now
        u=R/np.maximum(wat-ts,1.)/KV; dp=np.clip(u.max()**2*1.0001,.02,20.); valve=np.clip(u/np.sqrt(dp),0,1); tank=310.
        if ahead is not None and max(ahead[0].max(),R.max())>0:      # tank temperature: pump power of the coming day against the standing loss of a hotter tank; the peaks of the next hour and a half have to be possible
            q,air,b,near=ahead; t=np.arange(310.,350.1,2.); U=q[None]/(KV*np.maximum(t[:,None]-air,1.))[:,:,None]; d=np.maximum(U.max(2)**2,.02); pump=(3.06*U.sum(2)*d*b).sum(1)/b.sum()
            peak=np.maximum((R/(KV*np.maximum(t[:,None]-ts,1.))).max(1)**2,d[:,near].max(1)); tank=t[(wE*pump+wG*6.25*t+np.maximum(peak-14.,0)).argmin()]
            use=q.sum(1); start=np.append(np.cumsum(b)-b,1e9)[np.append(use>.02*use.max(),True).argmax()]
            if R.max()<=0 and start>(tank-wat)/HEATUP+2: tank=310.      # nobody needs hot water yet, and there is time left to heat it
        damper=np.where(on[Z],np.clip(G/RA/(2*np.sqrt(pr[Z]/2000)),.1,1),.1)
        return dict(on=on,sat=sat,pr=pr,rec=rec,tws=tank,dp=dp if R.max()>0 else 0.,dam=damper,val=valve)
