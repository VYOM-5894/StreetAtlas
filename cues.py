import numpy as np
from fusion import error

def exif_point(image):
    try:
        tags=image.getexif().get_ifd(34853)
        def deg(i,pos,neg):
            ref=tags[i]
            if isinstance(ref,bytes): ref=ref.decode()
            if ref not in (pos,neg): raise ValueError()
            d,m,s=map(float,tags[i+1])
            if not (0<=m<60 and 0<=s<60 and d>=0): raise ValueError()
            return (d+m/60+s/3600)*(1 if ref==pos else -1)
        a,b=deg(1,'N','S'),deg(3,'E','W')
        if abs(a)<=90 and abs(b)<=180: return a,b
    except Exception: pass
    return None

def choose(fused,clues,labels):
    ranked=[]
    for r,(country,city,code) in zip(fused,labels):
        street=clues.get('street',{}).get(country,0)
        words=clues.get('text','').casefold()
        text=any(len(s)>=5 and (' '+s.casefold()+' ') in (' '+words+' ') for s in [country,city])
        lang=clues.get('language','')
        linguistic=bool(lang and lang in clues.get('languages',{}).get(code,[]))
        score=r['support']*(1+.35*street+.7*text+.08*linguistic)
        ranked.append(dict(**r,place=city,country=country,score=score))
    ranked.sort(key=lambda r:-r['score'])
    best=ranked[0]
    point=(best['lat'],best['lon'])
    weak=best['support']<.25 or (len(ranked)>1 and ranked[1]['score']>.75*best['score'])
    match=clues.get('match')
    source='Regional votes'
    if match and match['similarity']>=.82 and match['margin']>=.04:
        if error(point,match['gps'])<300 or match['similarity']>=.94:
            point=tuple(match['gps'])
            source='Reference match'
            weak=error([best['lat'],best['lon']],point)>300
        else: weak=True
    return point,weak,source,ranked
