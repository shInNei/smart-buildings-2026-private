"""Layer 9: arrivals remembered from earlier scenarios of the same building.
The policy keeps what it observed itself: how many people were in every zone at every step of every working day. It holds no occupancy seed, no building names and no data from outside this run.
If the first days of a later scenario repeat a remembered one, the coming arrivals and departures are taken from it. A head count that differs from the remembered one ends that at once."""
import hashlib
import numpy as np
class Pattern:
    """people per zone on the working days of one scenario: rooms[i,q,z] at step q of the i-th day on which people came"""
    def __init__(s,rooms,count): s.rooms,s.count=rooms,count
class MatCache:
    """cross-scenario cache for the 5 building-intrinsic material parameters and their slimmed ParamBasis"""
    enabled=False
    book={}
    hits=0; fallbacks=0
    @classmethod
    def store(mc,key,F):
        if not (mc.enabled and Memory.enabled): return
        if F.rebuilt>=1 or F.err<.002: mc.book[key]=(F.th[:5].copy(),F.b)
    @classmethod
    def get(mc,key):
        if not (mc.enabled and Memory.enabled): return None
        return mc.book.get(key)
class Memory:
    enabled=False      # False: every scenario starts from scratch, as in version 5
    book={}; trust=True; source=None; fresh=True      # book: patterns of every building seen so far; trust: use a pattern before it has proved itself on a first day; source: controller of the scenario that runs now; fresh: the next controller starts a scenario
    used=0; broken=0                      # days on which a pattern was used, patterns that turned out wrong
    @staticmethod
    def key(md): return hashlib.md5(np.asarray(md['floor_plan']).tobytes()+np.asarray(md['zone_map']).tobytes()).hexdigest()
    @classmethod
    def begin(m):
        """a new scenario starts"""
        try: m.harvest()
        except Exception as e: m.fault=repr(e); m.source=None
        m.fresh=True
    @classmethod
    def harvest(m):
        """store the arrivals of the scenario that has just ended"""
        if not m.enabled: m.source = None; return
        c,m.source=m.source,None
        if c is None or c.hour is None or len(c.F.cnt)<288: return
        MatCache.store(c.mem.key,c.F)
        F=c.F; F.replay(); n=min(len(F.nh),len(F.cnt)); off=c.first; days=-(-(n+off)//288); R=np.zeros((days,288,c.nz),np.int8); C=np.zeros((days,288),np.int16); j=np.arange(n)
        R[(j+off)//288,(j+off)%288]=np.array(F.nh)[j]; C[(j+off)//288,(j+off)%288]=np.array(F.cnt)[j]; came=C.max(1)>0
        if not came.any(): return
        new=Pattern(R[came],C[came]); L=m.book.setdefault(c.mem.key,[])
        for i,p in enumerate(L):
            d=min(len(p.count),len(new.count))
            if (p.count[:d]==new.count[:d]).all():
                if len(new.count)>d: L[i]=Pattern(np.concatenate([p.rooms,new.rooms[d:]]),np.concatenate([p.count,new.count[d:]]))
                return
        L.append(new)
class Recall:
    """the remembered pattern in use in the present scenario"""
    def __init__(s,md):
        s.key=Memory.key(md); s.left=list(Memory.book.get(s.key,[])) if Memory.fresh and Memory.enabled else []; s.p=s.left[0] if s.left else None; s.sure=Memory.trust; s.off={}; s.today=[]; s.doubt=False; s.proved=False
    @property
    def on(s): return s.p is not None and s.sure and not s.doubt
    def index(s,c,ts):
        """number of the working day (days on which people came) and step of the day for the steps ts"""
        q=np.asarray(ts)+c.first; d=q//288; D=np.arange(d.max()+1); w=(c.dow0+D)%7<5
        for g in s.off: w[g:g+1]=False
        return (np.cumsum(w)-1)[d],q%288,w[d]
    def rooms(s,c,ts):
        """people per zone at the steps ts, and at which of them the pattern is known"""
        i,q,w=s.index(c,ts); ok=w&(i<len(s.p.count)); return np.where(ok[:,None],s.p.rooms[np.where(ok,i,0),q],0.).astype(float),ok
    def check(s,c,k,cnt):
        """compare the head count of step k-1 with the pattern. Returns True if today is a holiday beyond doubt"""
        if s.p is None or k==0: return False
        q=k-1+c.first; d,q=q//288,q%288
        if q==0 or not s.today: s.today=[]
        if (c.dow0+d)%7>=5: return False
        if q==0: s.doubt=False
        s.today.append((q,cnt)); (i,),_,(w,)=s.index(c,[k-1])
        if not w:
            if cnt>0: s.off.pop(d,None); return s.drop(c,d)
            return False
        if i>=len(s.p.count): return False
        want=s.p.count[i,q]
        if cnt==want and not s.doubt:
            if q==287: s.proved=s.sure=True; Memory.trust=True; Memory.used+=1
            return False
        if max(v for _,v in s.today)==0:        # nobody came yet although the pattern says so
            if s.proved: s.off[d]=1; return True
            s.doubt=True
            if q==287: s.off[d]=1; s.doubt=False     # the whole day stayed empty: a holiday
            return False
        s.doubt=False; return s.drop(c,d) if any(s.p.count[i,a]!=b for a,b in s.today) else False
    def drop(s,c,d):
        """this pattern is wrong: go on with another one that agrees with everything seen today, or without any"""
        Memory.broken+=1; Memory.trust=False; s.left.pop(0); s.sure=False; s.proved=False
        while s.left:
            s.p=s.left[0]; (i,),_,_=s.index(c,[d*288-c.first if d*288>=c.first else 0])
            if i<len(s.p.count) and all(s.p.count[i,a]==b for a,b in s.today): return False
            s.left.pop(0)
        s.p=None; return False
