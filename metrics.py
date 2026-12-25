"""Paper IV-C and equations (22)-(26). Distances in km, logs natural."""
from collections import Counter
import math
import numpy as np
from scipy.spatial.distance import directed_hausdorff
from sklearn.metrics import roc_auc_score
from config import LENGTH_BIN_KM

class Metrics:
    def __init__(self,road):
        self.xy=[np.asarray(s["xy"],dtype=float)/1000 for s in road["segments"]]
        self.length=np.array([s["length"]/1000 for s in road["segments"]])
        self.neighbors=[set(n) for n in road["neighbors"]]
    def points(self,s): return np.concatenate([self.xy[i] for i in s])
    @staticmethod
    def hd_points(a,b):
        # Symmetric maximum of the directed nearest-point discrepancies.
        return float(max(directed_hausdorff(a,b)[0],directed_hausdorff(b,a)[0]))
    def hd(self,a,b):return self.hd_points(self.points(a),self.points(b))
    def itr(self,seqs):
        total=sum(len(s)-1 for s in seqs)
        invalid=sum(j not in self.neighbors[i] for s in seqs for i,j in zip(s,s[1:]))
        return 100*invalid/total if total else None
    def evaluate(self,real,fake):
        if not real or len(real)!=len(fake):raise ValueError("Equal nonempty paired trajectories required")
        if any(not s or min(s)<0 or max(s)>=len(self.xy) for s in real+fake):raise ValueError("Invalid segment ID")
        return {"pairs":len(real),"HD_km":float(np.mean([self.hd(a,b) for a,b in zip(real,fake)])),
                "Segment_JSD":jsd(Counter(i for s in real for i in s),Counter(i for s in fake for i in s)),
                "Length_JSD":jsd(Counter(int(self.length[s].sum()/LENGTH_BIN_KM) for s in real),Counter(int(self.length[s].sum()/LENGTH_BIN_KM) for s in fake)),
                "MI":mutual_information(real,fake),"ITR_percent":self.itr(fake)}
    def mia(self,members,nonmembers,pool):
        if not members or len(members)!=len(nonmembers) or not pool:raise ValueError("Balanced candidates and nonempty pool required")
        pool=[self.points(s) for s in pool]
        scores=[]
        for s in members+nonmembers:
            p=self.points(s)
            scores.append(-min(self.hd_points(p,q) for q in pool))
        return float(roc_auc_score([1]*len(members)+[0]*len(nonmembers),scores))

def jsd(a,b):
    keys=set(a)|set(b)
    p=np.array([a[k] for k in keys],dtype=float);q=np.array([b[k] for k in keys],dtype=float)
    p/=p.sum();q/=q.sum();m=(p+q)/2
    return float(.5*sum((r[r>0]*np.log(r[r>0]/m[r>0])).sum() for r in (p,q)))

def mutual_information(real,fake):
    joint=Counter((i,j) for a,b in zip(real,fake) for i,j in zip(a,b))
    px=Counter();py=Counter();n=sum(joint.values())
    for (i,j),c in joint.items():px[i]+=c;py[j]+=c
    return sum(c/n*math.log(c*n/(px[i]*py[j])) for (i,j),c in joint.items())
