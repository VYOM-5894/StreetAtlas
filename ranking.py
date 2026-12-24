"""Street Atlas 2.1. All distances in kilometres, inputs in degrees."""
import numpy as np

def unit(p):
    a,b=np.radians(p).T
    return np.c_[np.cos(a)*np.cos(b),np.cos(a)*np.sin(b),np.sin(a)]

def angles(v):
    x,y,z=v.T
    return np.degrees(np.c_[np.arctan2(z,np.hypot(x,y)),np.arctan2(y,x)])

def dist(dot):
    return 6371*np.arccos(np.clip(dot,-1,1))

class Regions:
    def __init__(self,c,names):
        self.c=c
        self.names=names
        self.codes,self.group=np.unique(names,return_inverse=True)
        nearest=np.partition(dist(c@c.T),1,axis=1)[:,1]
        self.radius=np.clip(nearest*1.5,80,500)

    def rank(self,linear,mlp,sim,locations):
        # Keep the closest match per 5-km neighbourhood, in FAISS order.
        u=unit(locations)
        keep=[]
        dot=u@u.T
        for i in range(len(u)):
            if not keep or dot[i,keep].max()<np.cos(5/6371):
                keep.append(i)
        u=u[keep]
        weights=np.exp(25*(sim[keep]-sim[0])) if keep else np.empty(0)
        if keep: weights/=weights.sum()
        votes=[]
        vectors=[]
        for p in (linear,mlp):
            t=np.argsort(-p)[:20]
            vectors.append(self.c[t])
            votes.append(.375*p[t]/p[t].sum())
        v=np.vstack([*vectors,u])
        w=np.r_[*votes,.25*weights]
        w/=w.sum()
        # Every retrieved point can seed a region, even across the world.
        cell=(v@self.c.T).argmax(1)
        r=self.radius[cell]
        d=dist(v@v.T)
        kernel=np.maximum(0,1-(d/r[:,None])**2)
        active=np.ones(len(v),bool)
        rows=[]
        for _ in range(5):
            scores=(kernel*(w*active)).sum(1)
            scores[~active]=-1
            i=int(scores.argmax())
            if scores[i]<=0: break
            local=kernel[i]*w*active
            point=angles((local@v)[None,:])[0]
            rows.append(dict(lat=point[0],lon=point[1],country_hint=str(self.names[cell[i]]),
                             support=float(scores[i]),radius_km=round(r[i]),
                             matches=int((local[-len(u):]>0).sum()) if keep else 0))
            active[d[i]<=r[i]]=False
        country=np.bincount(self.group,weights=(linear+mlp)/2)
        countries={str(self.codes[i]):float(country[i]) for i in np.argsort(-country)[:5]}
        gap=dist(self.c[linear.argmax()]@self.c[mlp.argmax()])
        uncertain=gap>1000 or rows[0]['support']<.25 or (len(rows)>1 and rows[1]['support']>.8*rows[0]['support'])
        return rows,countries,bool(uncertain),float(gap),len(u)
