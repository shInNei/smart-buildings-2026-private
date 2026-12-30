"""Layer 4: trajectory optimiser.
Decision: net heat Q[j,z] (W, positive heats, negative cools) of every zone in every block of the next 36 hours.
Equipment cost uses the damper law: with a largest zone flow Fm the handler runs at the duct pressure P=2000(Fm/2)^2, at least 200 Pa, and only a share of the time when Fm is very small;
every other zone receives at least a tenth of what an open damper would give. All zones of a handler share its recirculation (at most 70%, so at least 30% outside air) and its supply
temperature; both are the cheapest pair for the block (free cooling, chiller, reheat).
Besides the plan the optimiser returns prices: the value of one more watt of heat in every zone, taken from the exact adjoint. Layers 5 and 6 work with these prices.
Zones are kept in handler order inside the optimiser, so that every handler is one contiguous slice."""
import numpy as np, numba as nb
RA=1.2*1006.; TD=308.15; COP=3.5; FAN=.9
FULL=.632; LEAST=.0632                    # m3/s through a fully open and a closed damper at the lowest duct pressure of 200 Pa
SAT=np.array([285.,286.,287.,288.,289.,290.,291.,292.,293.,294.,295.,296.,310.])      # supply temperature limits; the last one means no chiller
NEAR=10                                   # blocks for which the part of the price that comes from the block itself is returned as well

@nb.njit(cache=True,fastmath=True)
def floor(Fm,f0):
    """air every other zone of a running handler receives at least, averaged over time. A handler whose largest zone asks for f0 or more runs all the time,
    below that a share Fm/f0 of the time"""
    return .1*Fm if Fm>=FULL else LEAST*min(1.,Fm/f0)

@nb.njit(cache=True,fastmath=True)
def flow(q,T,ts):
    """airflow (m3/s) that brings the net heat q to a zone at temperature T, and its slopes against q, T and the supply temperature ts.
    Cooling takes supply air as it is, heating reheats it to TD"""
    if q<0:
        d=T-ts
        if d<=.5: return -q/(.5*RA),-1/(.5*RA),0.,0.
        F=-q/(d*RA); return F,-1/(d*RA),-F/d,F/d
    l=max(TD-T,3.); F=q/(l*RA); return F,1/(l*RA),(F/l if TD-T>3. else 0.),0.

@nb.njit(cache=True,fastmath=True)
def setting(q,T,Tr,toa,wE,wG,f0,i,mixing,F,passive,value):
    """cost of one handler with supply temperature limit SAT[i], at the highest recirculation or (mixing) with outside air mixed to that temperature.
    passive[z]: the cooling of this zone is only a by-product of the minimum airflow; it may be given up at its price value[z]. Returns cost and recirculation"""
    if not mixing: r=.7
    elif toa<Tr-.2: r=0. if i==len(SAT)-1 else min(.7,max(0.,(SAT[i]-toa)/(Tr-toa)))
    else: return 1e30,.7
    mix=r*Tr+(1-r)*toa; ts=min(mix,SAT[i]); Fm=0.; bad=0.; air=0.; gas=0.; missed=0.
    for z in range(len(q)):
        F[z]=0. if q[z]<0 and passive[z] and T[z]-ts<.5 else flow(q[z],T[z],ts)[0]; Fm=max(Fm,F[z])
    least=floor(Fm,f0)
    for z in range(len(q)):
        f=max(F[z],least); air+=f
        if q[z]>=0 or T[z]-ts>=.5: gas+=max(q[z]+f*RA*(T[z]-ts),0.)
        elif passive[z]: missed+=value[z]*max(-q[z]-f*RA*max(T[z]-ts,0.),0.)
        else: bad+=1.
    return missed+wG*(gas+1e12*bad)+wE*(air*RA/COP*(mix-ts)+air*max(200.,500*Fm**2)/FAN*(2-r))+.5*max(Fm-2.,0.)**2+.05*max(air-20.,0.)**2,r

@nb.njit(cache=True,fastmath=True)
def equip(q,T,toa,wE,wG,f0,i0,F,Tr,passive,value):
    """cheapest recirculation and supply temperature of one handler for the zone heats q at outdoor temperature toa; i0>=0: only the neighbours of that supply temperature"""
    best=1e30; br=.7; bi=0
    for i in range(0 if i0<0 else max(i0-1,0),len(SAT) if i0<0 else min(i0+2,len(SAT))):
        for mixing in (False,True):
            c,r=setting(q,T,Tr,toa,wE,wG,f0,i,mixing,F,passive,value)
            if c<best: best=c; br=r; bi=i
    return br,bi

@nb.njit(cache=True,fastmath=True)
def cost_grad(q,T,Tb,toa,wE,wG,qcap,rec,sat,gQ,gT,gR,f0,F,Tr):
    """cost of one handler in one block (per step) and its gradient against the zone heats q and temperatures, for given recirculation and supply temperature limit.
    T: temperature the supply air meets (end of each step), Tb: temperature of the air that returns (start of each step), Tr: return air temperature of the previous pass.
    gT, gR: gradients against T and Tb; air from warm zones warms the supply of all others.
    Returns cost, largest zone airflow and the new return air temperature"""
    n=len(q); Fm=0.; peaks=0.; air=0.; gm=0.; c=0.; ST=0.; cts=0.; D=0.; low=0.
    m=rec*Tr+(1-rec)*toa; chill=m>sat+.3; ts=min(m,sat)
    for z in range(n): F[z]=flow(q[z],T[z],ts)[0]; Fm=max(Fm,F[z])
    least=floor(Fm,f0); dleast=.1 if Fm>=FULL else (LEAST/f0 if Fm<f0 else 0.)      # the exact largest flow; its gradient is shared by the zones close to it, the shares add up to one
    if Fm>0:
        for z in range(n): r=F[z]/Fm; r2=r*r; r4=r2*r2; r8=r4*r4; peaks+=r8*r8*r4
    for z in range(n): f=max(F[z],least); air+=f; ST+=f*Tb[z]
    P=max(200.,500*Fm**2); k=wE*(2-rec)/FAN; c+=k*air*P; gA=k*P
    if P>200: gm+=k*air*1000*Fm
    if Fm>2.: c+=.5*(Fm-2)**2; gm+=(Fm-2)
    if air>20.: c+=.05*(air-20)**2; gA+=.1*(air-20)
    wc=wE*RA/COP if chill else 0.
    for z in range(n):
        idle=F[z]<least; f=least if idle else F[z]; g=gA; t=0.; u=0.; _,fq,fT,fs=flow(q[z],T[z],ts)
        d=rec*T[z]+(1-rec)*toa-ts; c+=wc*f*d; g+=wc*d; t+=wc*f*rec            # chiller: mixed air down to the supply temperature
        d=RA*(T[z]-ts); H=q[z]+f*d
        if H>0 and (q[z]>=0 or idle): c+=wG*H; u+=wG; g+=wG*d; t+=wG*f*RA; cts-=wG*f*RA        # gas: lifts the supply air to what the zone needs
        if q[z]>qcap: e=(q[z]-qcap)/1e4; c+=.02*e*e; u+=.04*e/1e4
        if idle: gm+=dleast*g; low+=Tb[z]-Tr
        else: u+=g*fq; t+=g*fT; cts+=g*fs; D+=(Tb[z]-Tr)*fs
        gQ[z]=u; gT[z]=t; gR[z]=0.
    if not chill and air>1e-9:
        if Fm>0:        # a warmer supply also makes the largest cooled zone need more air
            for z in range(n): r=F[z]/Fm; r2=r*r; r4=r2*r2; r8=r4*r4; cts+=gm*r8*r8*r4/peaks*flow(q[z],T[z],ts)[3]
        lam=rec*cts/max(air-rec*D,.3*air); gm+=lam*dleast*low      # value of a warmer return air per unit of air and kelvin
        for z in range(n):
            if F[z]<least: gR[z]=lam*least
            else: _,fq,fT,fs=flow(q[z],T[z],ts); gQ[z]+=lam*(Tb[z]-Tr)*fq; gT[z]+=lam*(Tb[z]-Tr)*fT; gR[z]=lam*F[z]
    if Fm>0:
        for z in range(n): r=F[z]/Fm; r2=r*r; r4=r2*r2; r8=r4*r4; g=gm*r8*r8*r4/peaks; _,fq,fT,fs=flow(q[z],T[z],ts); gQ[z]+=g*fq; gT[z]+=g*fT
    return c,Fm,(ST/air if air>1e-6 else Tr)

@nb.njit(cache=True,fastmath=True,nogil=True)      # lets the simulator's connection run while a plan is made
def descend(x0,lamb,geo,se,ap,ah,F0,Q,toa,wE,wG,W,W_hi,Wq_lo,Wq_hi,Lo,Hi,ptr,b,iters,qcap,lr0,sc,mo,ve,n0,f0,every,end,b1,b2,rho_vec):
    """Adam on the block plan with the exact adjoint of the building model (see optimise)"""
    f=np.float32; J,nz=Q.shape; m=len(x0); na=len(ptr)-1; near=min(J,NEAR); half=f(.5); best=1e18; use_rho=len(rho_vec)==J
    X=np.empty((J,m),f); L=np.empty((J,m),f); GL=np.empty((J,m),f); gQ=np.zeros((J,nz),f); gT=np.zeros((J,nz),f); gC=np.zeros((near,nz),f); mu=np.zeros((J,nz),f); own=np.zeros((near,nz),f)
    T0=se@x0; Qb=Q.copy(); Tb=np.zeros((J,nz),f); rec=np.full((J,na),.7); si=np.zeros((J,na),np.int64); peak=np.zeros((J,na)); ret=np.empty((J,na)); passive=np.zeros((J,nz),np.bool_); value=np.zeros((J,nz))
    Fw=np.empty(nz); Tm=np.empty(nz); Tb0=np.empty(nz); gq=np.empty(nz); gm=np.empty(nz); gr=np.empty(nz); qd=np.empty(nz); sT=np.ascontiguousarray(se.T); aT=np.ascontiguousarray(ap.T); hT=np.ascontiguousarray(ah.T)
    for a in range(na): ret[:,a]=T0[ptr[a]:ptr[a+1]].mean()
    for it in range(iters):
        neg=False
        for j in range(J):
            for z in range(nz):
                if Q[j,z]<0: neg=True
        Qp=np.maximum(Q,f(0.))
        if use_rho: U=rho_vec[:,None]*(Qp@ah)-(rho_vec[:,None]-f(1.))*(Qp@ap)
        else: U=Qp@ah
        if neg: U+=np.minimum(Q,f(0.))@ap
        for i in range(m): X[0,i]=lamb[0,i]*x0[i]+geo[0,i]*(F0[0,i]+U[0,i])
        for j in range(1,J):
            for i in range(m): X[j,i]=lamb[j,i]*X[j-1,i]+geo[j,i]*(F0[j,i]+U[j,i])
        T=X@sT; c=0.; gT[:]=0; gC[:]=0
        for j in range(J):
            bj=b[j]
            e1=(bj+1)/(2*bj)        # mean over the steps of a block of the end-of-step temperatures: this share of its end value
            for z in range(nz): old=T[j-1,z] if j>0 else T0[z]; Tm[z]=e1*T[j,z]+(1-e1)*old; Tb0[z]=e1*old+(1-e1)*T[j,z]; qd[z]=Q[j,z]
            for a in range(na):
                p,e=ptr[a],ptr[a+1]
                if it%every==0: rec[j,a],si[j,a]=equip(qd[p:e],Tm[p:e],toa[j],wE[j],wG[j],f0[j],-1 if it%48==0 else si[j,a],Fw[p:e],ret[j,a],passive[j,p:e],value[j,p:e])
                h,peak[j,a],ret[j,a]=cost_grad(qd[p:e],Tm[p:e],Tb0[p:e],toa[j],wE[j],wG[j],qcap[j],rec[j,a],SAT[si[j,a]],gq[p:e],gm[p:e],gr[p:e],f0[j],Fw[p:e],ret[j,a]); c+=bj*h
                ts=min(rec[j,a]*ret[j,a]+(1-rec[j,a])*toa[j],SAT[si[j,a]]); least=floor(peak[j,a],f0[j])
                for z in range(p,e):        # cooling below what the minimum airflow brings is not a wish of the plan: it follows the supply temperature
                    passive[j,z]=qd[z]<0 and Fw[z]<=least*1.001 or (passive[j,z] and qd[z]<0 and Tm[z]-ts<.5)
                    if passive[j,z] and Tm[z]-ts<.5: Q[j,z]=max(Q[j,z],f(-least*RA*max(Tm[z]-ts,0.))); mo[j,z]=0.
            for z in range(nz):
                gT[j,z]+=f(bj*(e1*gm[z]+(1-e1)*gr[z])); gQ[j,z]=f(bj*gq[z])
                if j<near: gC[j,z]+=f(e1*bj*gm[z])      # a warmer zone takes up less heat from the same air: the equipment step counts that for its own step
                if j>0: gT[j-1,z]+=f(bj*((1-e1)*gm[z]+e1*gr[z]))
                if W[j,z]>0 or W_hi[j,z]>0 or Wq_lo[j,z]>0 or Wq_hi[j,z]>0:        # comfort at the end of the block, rounded off over the first 0.04 K (+ optional quadratic recourse)
                    for side in (-1.,1.):
                        d=Lo[j]-T[j,z] if side<0 else T[j,z]-Hi[j]
                        if d>0:
                            wl=W[j,z] if side<0 else W_hi[j,z]
                            wq=Wq_lo[j,z] if side<0 else Wq_hi[j,z]
                            g=f(0.)
                            if wl>0:
                                c+=bj*wl*(d-.02 if d>.04 else d*d/.08); g+=f(side*bj*wl*(1. if d>.04 else d/.04))
                            if wq>0:
                                c+=bj*.5*wq*d*d; g+=f(side*bj*wq*d)
                            gT[j,z]+=g
                            if j<near: gC[j,z]+=g
        if c<best: best=c; Qb[:]=Q; Tb[:]=T
        S=gT@se
        for i in range(m): L[J-1,i]=S[J-1,i]; GL[J-1,i]=geo[J-1,i]*S[J-1,i]
        for j in range(J-2,-1,-1):       # adjoint sweep: L carries the future
            for i in range(m): L[j,i]=S[j,i]+lamb[j+1,i]*L[j+1,i]; GL[j,i]=geo[j,i]*L[j,i]
        if use_rho:
            MH_u=GL@hT; MH_a=GL@aT; MH=rho_vec[:,None]*MH_u-(rho_vec[:,None]-f(1.))*MH_a; MC=MH_a if neg else MH
        else:
            MH=GL@hT; MC=GL@aT if neg else MH
        lr=lr0*(.5*(1+np.cos(np.pi*it/iters))+end); c1=1/(1-b1**(n0+it+1)); c2=1/(1-b2**(n0+it+1)); late=it>=iters//2; nl=iters-iters//2
        if late:        # prices are averages over the second half of the descent
            Sc=gC@se
            for j in range(near):
                for i in range(m): Sc[j,i]*=geo[j,i]
            Cc=Sc@aT
            if use_rho: Ch=rho_vec[:near,None]*(Sc@hT)-(rho_vec[:near,None]-f(1.))*Cc
            else: Ch=Sc@hT
            for j in range(near):
                for z in range(nz): own[j,z]-=(Cc[j,z] if Q[j,z]<0 else Ch[j,z])/f(b[j])/nl
        for j in range(J):
            ib=f(1/b[j]); qc=f(qcap[j])
            for z in range(nz):
                q=Q[j,z]; mj=MC[j,z] if q<0 else MH[j,z]; g=(gQ[j,z]+mj)*ib; value[j,z]=max(mj*ib,f(0.))
                if late: mu[j,z]-=mj*ib/nl
                mo[j,z]=b1*mo[j,z]+(1-b1)*g; ve[j,z]=b2*ve[j,z]+(1-b2)*g*g; n=f(q-lr*sc[z]*mo[j,z]*c1/(np.sqrt(ve[j,z]*c2)+1e-12))
                if q*n<0: n=f(0.)        # never cross from heating to cooling in one move
                Q[j,z]=min(n,qc)
    return Qb,Tb,best,mu,own,mo,ve

def optimise(x0,lamb,geo,se,ap,ah,F0,Q,toa,wE,wG,W,Lo,Hi,Z,na,b,iters,qcap,lr0,sc,mo,ve,n0,f0,every=4,end=.03,b1=.9,b2=.98,rho_vec=None,W_hi=None,Wq_lo=None,Wq_hi=None):
    """minimise energy, carbon and comfort cost over the block plan Q with Adam and the exact adjoint.
    Building: x_{j+1}=lamb*x_j+geo*(F0[j]+ah'max(Q_j,0)+ap'min(Q_j,0)), zone temperatures T=se x. W[j,z]: comfort weight at the end of block j for the band Lo[j]..Hi[j].
    mo/ve: gradient averages of the previous plan (n0 iterations old), so that a warm start continues the descent instead of kicking every block by a full step.
    Returns the best plan, its temperatures and cost; the price of heat mu[j,z] (loss saved by one more watt during one step of the block); for the first
    blocks, the part of that price which comes from the block itself (its comfort limits and its airflow, which the equipment step sees with its own eyes); and the gradient averages"""
    o=np.argsort(Z,kind='stable'); i=np.argsort(o,kind='stable'); ptr=np.concatenate([[0],np.cumsum(np.bincount(Z,minlength=na))]).astype(np.int64); c=np.ascontiguousarray
    rv=np.empty(0,dtype=np.float32) if rho_vec is None else np.ascontiguousarray(rho_vec,dtype=np.float32)
    Wh=W if W_hi is None else W_hi; Wql=np.zeros_like(W) if Wq_lo is None else Wq_lo; Wqh=np.zeros_like(W) if Wq_hi is None else Wq_hi
    Qb,Tb,best,mu,own,mo,ve=descend(x0,lamb,geo,c(se[o]),c(ap[o]),c(ah[o]),F0,c(Q[:,o]),toa,wE,wG,c(W[:,o]),c(Wh[:,o]),c(Wql[:,o]),c(Wqh[:,o]),Lo,Hi,ptr,b,iters,qcap,lr0,c(sc[o]),c(mo[:,o]),c(ve[:,o]),n0,f0,every,end,b1,b2,rv)
    return c(Qb[:,i]),c(Tb[:,i]),best,c(mu[:,i]),c(own[:,i]),c(mo[:,i]),c(ve[:,i])

@nb.njit(cache=True,fastmath=True,nogil=True)
def descend_tree(x0,lamb,geo,se,ap,ah,F0_k,Q_k,pk,toa,wE,wG,W_k,W_hi_k,Wq_lo_k,Wq_hi_k,Lo,Hi,ptr,b,iters,qcap,lr0,sc,mo_k,ve_k,n0,f0,every,end,b1,b2,rv,n_shared):
    """Multi-stage Scenario-Tree Adam solver with exact non-anticipativity on blocks 0..n_shared-1
    and independent wait-and-see recourse trajectories on blocks n_shared..J-1."""
    f=np.float32; K,J,nz=Q_k.shape; m=len(x0); na=len(ptr)-1; near=min(J,NEAR); best=1e18; use_rho=len(rv)==J
    S_blk=min(max(n_shared,1),J)
    X=np.empty((J,m),f); L=np.empty((J,m),f); GL=np.empty((J,m),f)
    gQ=np.zeros((J,nz),f); gT=np.zeros((J,nz),f); gC=np.zeros((near,nz),f)
    grad_k=np.empty((K,J,nz),f); mu=np.zeros((J,nz),f); own=np.zeros((near,nz),f)
    T0=se@x0; Qb_k=Q_k.copy(); Tb_k=np.zeros((K,J,nz),f)
    rec=np.full((K,J,na),.7); si=np.zeros((K,J,na),np.int64); peak=np.zeros((J,na))
    ret=np.empty((K,J,na)); passive=np.zeros((K,J,nz),np.bool_); value=np.zeros((K,J,nz))
    Fw=np.empty(nz); Tm=np.empty(nz); Tb0=np.empty(nz); gq=np.empty(nz); gm=np.empty(nz); gr=np.empty(nz); qd=np.empty(nz)
    sT=np.ascontiguousarray(se.T); aT=np.ascontiguousarray(ap.T); hT=np.ascontiguousarray(ah.T)
    T_cur=np.empty((K,J,nz),f)
    for k in range(K):
        for a in range(na): ret[k,:,a]=T0[ptr[a]:ptr[a+1]].mean()
        # Ensure exact initial non-anticipativity on shared blocks
        if k>0:
            for j in range(S_blk):
                for z in range(nz):
                    Q_k[k,j,z]=Q_k[0,j,z]; mo_k[k,j,z]=mo_k[0,j,z]; ve_k[k,j,z]=ve_k[0,j,z]
    for it in range(iters):
        c_tot=0.; late=it>=iters//2; nl=iters-iters//2
        for k in range(K):
            wk=pk[k]; Q=Q_k[k]; F0=F0_k[k]; W=W_k[k]; Wh=W_hi_k[k]; Wql=Wq_lo_k[k]; Wqh=Wq_hi_k[k]
            neg=False
            for j in range(J):
                for z in range(nz):
                    if Q[j,z]<0: neg=True
            Qp=np.maximum(Q,f(0.))
            if use_rho: U=rv[:,None]*(Qp@ah)-(rv[:,None]-f(1.))*(Qp@ap)
            else: U=Qp@ah
            if neg: U+=np.minimum(Q,f(0.))@ap
            for i in range(m): X[0,i]=lamb[0,i]*x0[i]+geo[0,i]*(F0[0,i]+U[0,i])
            for j in range(1,J):
                for i in range(m): X[j,i]=lamb[j,i]*X[j-1,i]+geo[j,i]*(F0[j,i]+U[j,i])
            T=X@sT; T_cur[k]=T; ck=0.; gT[:]=0; gC[:]=0
            for j in range(J):
                bj=b[j]; e1=(bj+1)/(2*bj)
                for z in range(nz): old=T[j-1,z] if j>0 else T0[z]; Tm[z]=e1*T[j,z]+(1-e1)*old; Tb0[z]=e1*old+(1-e1)*T[j,z]; qd[z]=Q[j,z]
                for a in range(na):
                    p,e=ptr[a],ptr[a+1]
                    if it%every==0: rec[k,j,a],si[k,j,a]=equip(qd[p:e],Tm[p:e],toa[j],wE[j],wG[j],f0[j],-1 if it%48==0 else si[k,j,a],Fw[p:e],ret[k,j,a],passive[k,j,p:e],value[k,j,p:e])
                    h,peak[j,a],ret[k,j,a]=cost_grad(qd[p:e],Tm[p:e],Tb0[p:e],toa[j],wE[j],wG[j],qcap[j],rec[k,j,a],SAT[si[k,j,a]],gq[p:e],gm[p:e],gr[p:e],f0[j],Fw[p:e],ret[k,j,a]); ck+=bj*h
                    ts=min(rec[k,j,a]*ret[k,j,a]+(1-rec[k,j,a])*toa[j],SAT[si[k,j,a]]); least=floor(peak[j,a],f0[j])
                    for z in range(p,e):
                        passive[k,j,z]=qd[z]<0 and Fw[z]<=least*1.001 or (passive[k,j,z] and qd[z]<0 and Tm[z]-ts<.5)
                        if passive[k,j,z] and Tm[z]-ts<.5 and j>=S_blk: Q[j,z]=max(Q[j,z],f(-least*RA*max(Tm[z]-ts,0.))); mo_k[k,j,z]=0.
                for z in range(nz):
                    gT[j,z]+=f(bj*(e1*gm[z]+(1-e1)*gr[z])); gQ[j,z]=f(bj*gq[z])
                    if j<near: gC[j,z]+=f(e1*bj*gm[z])
                    if j>0: gT[j-1,z]+=f(bj*((1-e1)*gm[z]+e1*gr[z]))
                    if W[j,z]>0 or Wh[j,z]>0 or Wql[j,z]>0 or Wqh[j,z]>0:
                        for side in (-1.,1.):
                            d=Lo[j]-T[j,z] if side<0 else T[j,z]-Hi[j]
                            if d>0:
                                wl=W[j,z] if side<0 else Wh[j,z]
                                wq=Wql[j,z] if side<0 else Wqh[j,z]
                                g=f(0.)
                                if wl>0:
                                    ck+=bj*wl*(d-.02 if d>.04 else d*d/.08); g+=f(side*bj*wl*(1. if d>.04 else d/.04))
                                if wq>0:
                                    ck+=bj*.5*wq*d*d; g+=f(side*bj*wq*d)
                                gT[j,z]+=g
                                if j<near: gC[j,z]+=g
            c_tot+=wk*ck
            S=gT@se
            for i in range(m): L[J-1,i]=S[J-1,i]; GL[J-1,i]=geo[J-1,i]*S[J-1,i]
            for j in range(J-2,-1,-1):
                for i in range(m): L[j,i]=S[j,i]+lamb[j+1,i]*L[j+1,i]; GL[j,i]=geo[j,i]*L[j,i]
            if use_rho:
                MH_u=GL@hT; MH_a=GL@aT; MH=rv[:,None]*MH_u-(rv[:,None]-f(1.))*MH_a; MC=MH_a if neg else MH
            else:
                MH=GL@hT; MC=GL@aT if neg else MH
            if late:
                Sc=gC@se
                for j in range(near):
                    for i in range(m): Sc[j,i]*=geo[j,i]
                Cc=Sc@aT
                if use_rho: Ch=rv[:near,None]*(Sc@hT)-(rv[:near,None]-f(1.))*Cc
                else: Ch=Sc@hT
                for j in range(near):
                    for z in range(nz): own[j,z]-=f(wk)*(Cc[j,z] if Q[j,z]<0 else Ch[j,z])/f(b[j])/nl
            for j in range(J):
                ib=f(1/b[j])
                for z in range(nz):
                    q=Q[j,z]; mj=MC[j,z] if q<0 else MH[j,z]; grad_k[k,j,z]=(gQ[j,z]+mj)*ib; value[k,j,z]=max(mj*ib,f(0.))
                    if late: mu[j,z]-=f(wk)*mj*ib/nl
        if c_tot<best:
            best=c_tot; Qb_k[:]=Q_k; Tb_k[:]=T_cur
        lr=lr0*(.5*(1+np.cos(np.pi*it/iters))+end); c1=1/(1-b1**(n0+it+1)); c2=1/(1-b2**(n0+it+1))
        # Stage-1 shared blocks: probability-weighted gradient, identical update across all branches
        for j in range(S_blk):
            qc=f(qcap[j])
            for z in range(nz):
                g_sh=f(0.)
                for k in range(K): g_sh+=f(pk[k])*grad_k[k,j,z]
                q=Q_k[0,j,z]; mo_k[0,j,z]=b1*mo_k[0,j,z]+(1-b1)*g_sh; ve_k[0,j,z]=b2*ve_k[0,j,z]+(1-b2)*g_sh*g_sh
                n=f(q-lr*sc[z]*mo_k[0,j,z]*c1/(np.sqrt(ve_k[0,j,z]*c2)+1e-12))
                if q*n<0: n=f(0.)
                nv=min(n,qc)
                for k in range(K): Q_k[k,j,z]=nv; mo_k[k,j,z]=mo_k[0,j,z]; ve_k[k,j,z]=ve_k[0,j,z]
        # Stage-2 independent blocks: each branch adapts freely to its own occupancy realization
        for k in range(K):
            for j in range(S_blk,J):
                qc=f(qcap[j])
                for z in range(nz):
                    g=grad_k[k,j,z]; q=Q_k[k,j,z]; mo_k[k,j,z]=b1*mo_k[k,j,z]+(1-b1)*g; ve_k[k,j,z]=b2*ve_k[k,j,z]+(1-b2)*g*g
                    n=f(q-lr*sc[z]*mo_k[k,j,z]*c1/(np.sqrt(ve_k[k,j,z]*c2)+1e-12))
                    if q*n<0: n=f(0.)
                    Q_k[k,j,z]=min(n,qc)
    return Qb_k,Tb_k,best,mu,own,mo_k,ve_k

def optimise_tree(x0,lamb,geo,se,ap,ah,F0_k,Q_k,pk,toa,wE,wG,W_k,Lo,Hi,Z,na,b,iters,qcap,lr0,sc,mo_k,ve_k,n0,f0,every=4,end=.03,b1=.9,b2=.98,rho_vec=None,W_hi_k=None,Wq_lo_k=None,Wq_hi_k=None,n_shared=1):
    """Multi-stage Scenario-Tree wrapper around descend_tree."""
    o=np.argsort(Z,kind='stable'); i=np.argsort(o,kind='stable'); ptr=np.concatenate([[0],np.cumsum(np.bincount(Z,minlength=na))]).astype(np.int64); c=np.ascontiguousarray
    rv=np.empty(0,dtype=np.float32) if rho_vec is None else np.ascontiguousarray(rho_vec,dtype=np.float32)
    Wh=W_k if W_hi_k is None else W_hi_k; Wql=np.zeros_like(W_k) if Wq_lo_k is None else Wq_lo_k; Wqh=np.zeros_like(W_k) if Wq_hi_k is None else Wq_hi_k
    Qb_k,Tb_k,best,mu,own,mo_k,ve_k=descend_tree(x0,lamb,geo,c(se[o]),c(ap[o]),c(ah[o]),c(F0_k),c(Q_k[:,:,o]),np.ascontiguousarray(pk,dtype=np.float64),toa,wE,wG,c(W_k[:,:,o]),c(Wh[:,:,o]),c(Wql[:,:,o]),c(Wqh[:,:,o]),Lo,Hi,ptr,b,iters,qcap,lr0,c(sc[o]),c(mo_k[:,:,o]),c(ve_k[:,:,o]),n0,f0,every,end,b1,b2,rv,int(n_shared))
    return c(Qb_k[:,:,i]),c(Tb_k[:,:,i]),best,c(mu[:,i]),c(own[:,i]),c(mo_k[:,:,i]),c(ve_k[:,:,i])
