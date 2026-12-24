import numpy as np
from ranking import angles,unit,dist

def error(a,b):
    return float(dist(unit([a])[0]@unit([b])[0]))

def regions(g,street=None):
    # Use independent geographic proposals. Never average across oceans.
    g=np.asarray(g,float)
    if g.ndim!=2 or g.shape[1]!=3 or not np.isfinite(g).all() or g[:,2].sum()<=0:
        raise ValueError('Invalid GeoCLIP response')
    v=unit(g[:,:2])
    w=g[:,2]/g[:,2].sum()
    count=len(v)
    if street:
        sw=np.array([s['support'] for s in street])
        share=.15 if sw[0]<.25 else .30
        v=np.vstack([v,unit([[s['lat'],s['lon']] for s in street])])
        w=np.r_[w*(1-share),share*sw/sw.sum()]
    d=dist(v@v.T)
    kernel=np.exp(-.5*(d/120)**2)*(d<=300)
    out=[]
    for _ in range(5):
        score=kernel@w
        score[w==0]=0
        i=score.argmax()
        if score[i]<=0: break
        votes=kernel[i]*w
        lat,lon=angles((votes@v)[None])[0]
        out.append(dict(lat=lat,lon=lon,support=score[i],geo_votes=votes[:count].sum(),
                        street_votes=votes[count:].sum()))
        w[d[i]<=300]=0
    return out

def compare(g,old,street):
    fused=regions(g,street)
    return {'GeoCLIP':tuple(g[0][:2]),'V2':tuple(old),
            'V2.1':(street[0]['lat'],street[0]['lon']),
            'Hybrid V3':(fused[0]['lat'],fused[0]['lon'])},fused

def stats(estimates,truth):
    for model,point in estimates.items():
        km=error(point,truth)
        yield dict(model=model,km=km,GeoScore=5000*np.exp(-km/1492.7),within100km=int(km<=100))
