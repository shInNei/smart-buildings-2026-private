"""Layer 1: physics encoder. Finite-volume thermal model assembled from the public floor plan / zone map, affine in unknown materials,
projected on a small parametric Krylov basis.  theta = [k_ext, rc_ext(rho*c), k_iw, rho_iw, rho_mass, h]"""
import numpy as np, scipy.sparse as sp, scipy.sparse.linalg as spl, scipy.linalg as sl, scipy.ndimage as ndi, math, time
CV=.2; HT=3.; DT=300.; KA=50.; CA=1.2*1005.; KM=15.; CPM=1000.; CIW=900.
LO=np.array([.15,350*840.,.45,110.,10.,4.]); HI=np.array([.55,2400*1000.,.60,700.,40.,40.])
def _pad(p):
    p=np.asarray(p).astype(int)
    r0=(p[0]==1).any(); 
    if r0: p=np.vstack([np.full((1,p.shape[1]),2),p])
    if (p[:,0]==1).any(): p=np.hstack([np.full((p.shape[0],1),2),p])
    if (p[-1]==1).any(): p=np.vstack([p,np.full((1,p.shape[1]),2)])
    if (p[:,-1]==1).any(): p=np.hstack([p,np.full((p.shape[0],1),2)])
    return p
def _even(a,b,sp_=10):
    L=b-a
    if L==0: return [a]
    n=max(1,np.round(L/sp_)); return [int(math.ceil(i)) for i in np.arange(a,b,L/(n+1))[1:]]
class Geometry:
    def __init__(g,floor_plan,zone_map):
        fp=_pad(floor_plan); zm=_pad(zone_map); out=fp==2; solid=~out; S=ndi.generate_binary_structure(2,1)
        shell=ndi.binary_dilation(out,S)&solid; iw0=(fp==1)&~shell
        near=ndi.binary_dilation(shell,S,iterations=2); ext=shell|(near&iw0); iw=iw0&~ext
        mat=np.where(ext,1,np.where(iw,2,0)); idx=-np.ones(fp.shape,int); idx[solid]=np.arange(solid.sum()); g.n=n=int(solid.sum())
        s=np.pad(solid,1); up,dn,lf,rt=s[:-2,1:-1],s[2:,1:-1],s[1:-1,:-2],s[1:-1,2:]; cnt=up*1+dn+lf+rt
        g.odd=int((solid&(cnt<2)).sum())
        dx=np.where(lf&rt,CV,CV/2); dy=np.where(up&dn,CV,CV/2)
        # faces
        def faces(a,b,ta,tb,L):
            m=solid[a]&solid[b]; return idx[a][m],idx[b][m],mat[a][m],mat[b][m],ta[a][m],tb[b][m],np.minimum(L[a],L[b])[m]*HT
        f1=faces((slice(None),slice(None,-1)),(slice(None),slice(1,None)),dx,dx,dy); f2=faces((slice(None,-1),slice(None)),(slice(1,None),slice(None)),dy,dy,dx)
        ia,ib,ma,mb,ta,tb,A=[np.concatenate(q) for q in zip(f1,f2)]
        sw=ma>mb; ma,mb=np.where(sw,mb,ma),np.where(sw,ma,mb); ta,tb=np.where(sw,tb,ta),np.where(sw,ta,tb)
        key=np.round(np.stack([ma,mb,ta*10,tb*10],1)).astype(int); g.cls,inv=np.unique(key,axis=0,return_inverse=True); g.ia,g.ib,g.A,g.fc=ia,ib,A,inv.ravel()
        g.mat=mat[solid]; g.dx,g.dy=dx[solid],dy[solid]; g.vol=HT*g.dx*g.dy
        # exposed faces -> ambient conductance classes by thickness
        ex=((~lf).astype(int)+(~rt))[solid]; ey=((~up).astype(int)+(~dn))[solid]; g.exA=ex*HT*g.dy; g.eyA=ey*HT*g.dx
        air=g.mat==0; g.Cair=np.where(air,CA*g.vol,0)/DT; g.Cext=np.where(g.mat==1,g.vol,0)/DT; g.Ciw=np.where(g.mat==2,CIW*g.vol,0)/DT
        g.mass=air; g.Gm=np.where(air,KM*g.dx*g.dy/HT,0); g.Cm=np.where(air,CPM*g.vol,0)/DT
        lab,nr=ndi.label(np.where(zm==0,1,0)); first=ndi.minimum(np.arange(lab.size).reshape(lab.shape),lab,np.arange(1,nr+1)); o=np.argsort(first); g.nr=nr
        lb=lab.ravel()[np.flatnonzero(solid)]; Q=[];P=[];g.area=[]
        rr,cc=np.nonzero(solid)
        for k in o:
            c=np.flatnonzero(lb==k+1); g.area.append(len(c)*CV*CV); q=sp.csc_matrix((np.full(len(c),1/len(c)),(c,np.zeros(len(c),int))),shape=(n,1)); Q.append(q)
            r,l=rr[c],cc[c]; a,b=r.min(),r.max(); e,f=l.min(),l.max()
            if b-a>6: a,b=a+3,b-3
            X=set(_even(a,b)); Y=set(_even(e,f)); sel=np.array([i for i,(u,v) in enumerate(zip(r,l)) if u in X and v in Y],int); sel=sel[iw0[r[sel],l[sel]]==0] if len(sel) else sel
            if len(sel)==0: P.append(q); continue
            P.append(sp.csc_matrix((np.full(len(sel),1/len(sel)),(c[sel],np.zeros(len(sel),int))),shape=(n,1)))
        g.Q=sp.hstack(Q).tocsc(); g.P=sp.hstack(P).tocsc(); g.area=np.array(g.area)
    def kval(g,th): return np.array([KA,th[0],th[2]])
    def ccoef(g,th):
        k=g.kval(th); return 1/(g.cls[:,2]/20./k[g.cls[:,0]]+g.cls[:,3]/20./k[g.cls[:,1]])
    def amb(g,th):
        k=th[0];h=th[5]; return h*g.exA/(1+h*g.dx/(2*k))+h*g.eyA/(1+h*g.dy/(2*k))
    def cap(g,th): return g.Cair+g.Cext*th[1]+g.Ciw*th[3]
    def K(g,th):
        c=g.ccoef(th)[g.fc]*g.A; M=sp.csr_matrix((np.concatenate([c,c]),(np.concatenate([g.ia,g.ib]),np.concatenate([g.ib,g.ia]))),shape=(g.n,g.n))
        return sp.diags(np.asarray(M.sum(1)).ravel()+g.amb(th))-M
class ParamBasis:
    """spatial basis from the responses at the given materials (POD of snapshots), plus projected affine operators. Two far apart sets of materials give a
    coarse basis for the whole admissible range, one set close to the truth a basis that is exact for this building"""
    def __init__(b,g,thetas,shifts,tol=1e-5):
        t=time.time(); b.longest=0.      # longest uninterrupted portion on this machine: tells whether a later rebuild fits into the time limit of a step
        for _ in b.build(g,thetas,shifts,tol): b.longest=max(b.longest,time.time()-t); t=time.time()
    def build(b,g,thetas,shifts,tol=1e-5,pdiff=(1.0,)):
        """generator: yields between portions of a few seconds"""
        b.g=g; Q=g.Q.toarray(order='F'); P=g.P.toarray(order='F'); n=g.n; nz=Q.shape[1]; W=np.sqrt(g.vol)[:,None]
        U=np.empty((n,1+len(thetas)*sum(nz+1+(nz if a in pdiff else 0) for a in shifts)),order='F'); U[:,:1]=W/np.sqrt(g.vol.sum()); m=1      # one buffer, filled column by column
        for th in thetas:
            K=g.K(th); am=g.amb(th); C=g.cap(th)
            for a in shifts:
                cm=g.Cm*th[4]; ce=a*cm*g.Gm/np.maximum(a*cm+g.Gm,1e-300)
                yield
                lu=spl.splu((K+sp.diags(a*C+ce)).tocsc(),permc_spec='MMD_AT_PLUS_A',options=dict(SymmetricMode=True),diag_pivot_thresh=0.)
                R=np.column_stack([Q,am/am.sum()]+([P] if a in pdiff else [])); X=np.empty_like(R,order='F')
                for j in range(0,R.shape[1],8):
                    if j%32==0: yield
                    X[:,j:j+8]=lu.solve(R[:,j:j+8])
                del lu; X*=W; X/=np.linalg.norm(X,axis=0)
                for r in range(3):
                    yield
                    X-=U[:,:m]@(U[:,:m].T@X); w,E=np.linalg.eigh(X.T@X); k=w>(tol**2 if r==0 else .5); X=X@(E[:,k]/np.sqrt(w[k]))
                U[:,m:m+X.shape[1]]=X; m+=X.shape[1]; del X
        yield
        b.V=U[:,:m]; b.V/=W; b.m=m; del Q,P,R; yield from b.project()
    def project(b):
        g,V=b.g,b.V; m=b.m; b.Kc=np.zeros((len(g.cls),m,m)); o=np.argsort(g.fc,kind='stable'); cnt=np.bincount(g.fc); s0=0
        for c in range(len(cnt)):
            for s in range(s0,s0+cnt[c],40000):
                yield
                i=o[s:min(s+40000,s0+cnt[c])]; D=(V[g.ia[i]]-V[g.ib[i]])*np.sqrt(g.A[i])[:,None]; b.Kc[c]+=D.T@D
            s0+=cnt[c]
        def f(d):
            i=np.flatnonzero(d); S=np.zeros((m,m))
            for s in range(0,len(i),40000): j=i[s:s+40000]; B=V[j]; S+=(B.T*d[j])@B
            return S
        M=[]
        for d in (g.Cair,g.Cext,g.Ciw,g.Gm,g.Cm): yield; M.append(f(d))
        b.Ma,b.Me,b.Mw,b.Mg,b.Mm=M; b.bx=[]; yield
        for A,d in ((g.exA,g.dx),(g.eyA,g.dy)):
            for th in np.unique(d[A>0]): w=np.where((A>0)&(d==th),A,0); b.bx.append((th,f(w),V.T@w))
        b.Qr=np.asarray(g.Q.T@V); b.Pr=np.asarray(g.P.T@V); b.one=V.T@g.vol/g.vol.sum(); b.onev=V.T@(np.sqrt(1)*g.vol)
    def ops(b,th):
        cc=b.g.ccoef(th); K=np.tensordot(cc,b.Kc,1); am=np.zeros(b.m)
        for t,M,v in b.bx: c=th[5]/(1+th[5]*t/(2*th[0])); K=K+c*M; am=am+c*v
        return K,b.Ma+th[1]*b.Me+th[3]*b.Mw,am
    def rom(b,th,shifts=(1.,.25,.05,.01,.001),psh=(1.,.05),tol=1e-9):
        """modal ROM (same format as the reference one) at a given theta"""
        K,C,am=b.ops(th); G=b.Mg; Cm=th[4]*b.Mm; m=b.m; r=G[0,0]/Cm[0,0]
        Vs=[]
        for a in shifts:
            mr=r/(a+r); L=sl.cho_factor(K+a*C+G*(1-mr)); R=np.column_stack([b.Qr.T,am/np.linalg.norm(am)]+([b.Pr.T] if a in psh else [])); X=sl.cho_solve(L,R); Vs.append(np.vstack([X,mr*X]))
        one=np.linalg.solve(b.Ma+b.Me+b.Mw,(b.V.T@(b.g.Cair+b.g.Cext+b.g.Ciw))) if not hasattr(b,'_one') else b._one; b._one=one
        V=np.hstack(Vs+[np.concatenate([one,one])[:,None]]); 
        def MM(X): return np.vstack([C@X[:m],Cm@X[m:]])
        V/=np.sqrt((V*MM(V)).sum(0)); w,E=np.linalg.eigh(V.T@MM(V)); k=w>tol*w[-1]; V=V@(E[:,k]/np.sqrt(w[k]))
        Va,Vm=V[:m],V[m:]; D=Va-Vm; Kr=Va.T@K@Va+D.T@G@D; Mr=V.T@MM(V); lam,Rr=sl.eigh((Kr+Kr.T)/2,(Mr+Mr.T)/2); V=V@Rr; Va=V[:m]
        return dict(lam=lam,applied=b.Pr@Va,uniform=b.Qr@Va,sensed=b.Qr@Va,amb=Va.T@am,ones=V.T@MM(np.concatenate([one,one])[:,None])[:,0])
    def slim(b):
        """keep only the projected operators"""
        b._one=np.linalg.solve(b.Ma+b.Me+b.Mw,b.V.T@(b.g.Cair+b.g.Cext+b.g.Ciw)); a=b.g.area; c=b.g.cls; g=b.g; b.V=None
        for k in list(g.__dict__):
            if k not in('area','cls'): delattr(g,k)
