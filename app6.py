import io,sqlite3,json,hashlib,time,sys
from pathlib import Path
import streamlit as st
import pandas as pd
import numpy as np
from PIL import Image

from pipeline import python_geo,Street,batch
from PIL import ImageOps
def read_photo(stream):
    with Image.open(stream) as im:
        rgb=ImageOps.exif_transpose(im).convert('RGB')
        rgb.info.clear()
        return rgb
from bridge import enrich

def unit(x):
    lat,lon=np.radians(np.asarray(x,dtype=float)[:,:2]).T
    return np.column_stack((np.cos(lat)*np.cos(lon),np.cos(lat)*np.sin(lon),np.sin(lat)))
def angles(v):
    a,b,c=v.T
    return np.degrees(np.column_stack((np.arctan2(c,np.hypot(a,b)),np.arctan2(b,a))))
def dist(x):
    return 6371*np.arccos(np.clip(x,-1.,1.))
def error(p,q):
    return float(dist(unit([p])[0]@unit([q])[0]))
import geonamescache

import streamlit.components.v1 as components

st.set_page_config(page_title="Street Atlas V6",layout="wide")
st.title("Street Atlas / V6")
st.caption("GeoCLIP location candidates + CLIP regional classifiers on CPU")
st.write("Compare candidate regions using visual features, signs and reference images. Treat estimates as leads requiring independent verification.")
home=Path(__file__).resolve().parent
@st.cache_resource
def models():
    return Street()
@st.cache_resource
def cities():
    g=geonamescache.GeonamesCache()
    towns=list(g.get_cities().values())
    return towns,unit([[t["latitude"],t["longitude"]] for t in towns]),g.get_countries()
def city(p):
    towns,v,c=cities()
    t=towns[(v@unit([p])[0]).argmax()]
    code=t["countrycode"]
    return c.get(code,{}).get("name",code),t["name"],code
exe=str(python_geo())
retrieval=(home/"locations.faiss").is_file()
st.sidebar.subheader("GeoCLIP + regional models")
st.sidebar.caption("FAISS retrieval enabled" if retrieval else "Dual classifiers without FAISS retrieval")
if not Path(exe).is_file():
    st.warning("Create the separate .geoclip environment using the V6 setup guide before comparing photos.")
from importlib.util import find_spec
ocr_ready=all(find_spec(m) is not None for m in ("easyocr","langdetect"))
gallery=home/"references/places.csv"
refs=gallery.exists() and len(gallery.read_text(encoding="utf-8-sig").strip().splitlines())>1
opts=dict(street=st.sidebar.checkbox("StreetCLIP",False),ocr=st.sidebar.checkbox("Read signs",False,disabled=not ocr_ready,help="Install easyocr and langdetect as described in the V6 guide."),dino=st.sidebar.checkbox("Landmarks",False,disabled=not refs))

save=st.sidebar.checkbox("Remember results in SQLite",False)
st.sidebar.caption("Optional history saves names, estimates and recognized text locally. Map tiles use external services.")
if save:
    db=sqlite3.connect(home/"history6.sqlite")
    db.execute("create table if not exists photos (id text primary key, name text, data text)")

def infer(items):
    results={}
    pending={}
    for name,raw in items:
        key=hashlib.sha256(raw+str((opts,exe,retrieval)).encode()).hexdigest()
        row=db.execute("select data from photos where id=?",(key,)).fetchone() if save else None
        if row:results[name]=json.loads(row[0])
        else:pending[name]=(key,read_photo(io.BytesIO(raw)))
    if pending:
        images=[v[1] for v in pending.values()]
        start=time.perf_counter()
        base=batch(images,Path(exe),models())
        labels=[[city([r["lat"],r["lon"]]) for r in item[3]] for item in base]
        langs={k:[z.split("-")[0] for z in (v.get("languages") or "").split(",")] for k,v in cities()[2].items()}
        data=enrich(images,base,labels,langs,opts)
        elapsed=(time.perf_counter()-start)/len(images)
        for name,(pts,g,rows,fused,warn,gap,weak,source,rank,clues) in zip(pending,data):
            anchor=pts["V4"]
            a=np.array(g)
            v=unit(a[:,:2])
            d=dist(v@unit([anchor])[0])
            mask=d<=150
            share=float(a[mask,2].sum()/a[:,2].sum())
            point=anchor
            if "reference" not in str(source).lower() and share>=.35:
                w=a[mask,2]/(1+(d[mask]/70)**2)
                point=angles((.25*unit([anchor])[0]+.75*np.average(v[mask],axis=0,weights=w))[None])[0]
                source="Weighted GeoCLIP refinement within 150 km"
            pts["V5"]=point
            sep=error(pts["GeoCLIP"],pts["V2.1"])
            margin=1.
            if isinstance(rank,(list,tuple)) and len(rank)>1 and isinstance(rank[0],dict) and "score" in rank[0]:
                margin=1-float(rank[1]["score"])/max(float(rank[0]["score"]),1e-12)
            weak=weak or (source!="Reference match" and (share<.35 or margin<.2 or (sep>1500 and share<.65)))
            record=dict(points=pts,geo=g,weak=bool(weak),source=source,rank=rank,clues=clues,seconds=elapsed,share=share,sep=sep)
            encoded=json.dumps(record,default=lambda x:x.tolist() if hasattr(x,"tolist") else str(x))
            results[name]=json.loads(encoded)
            if save:
                db.execute("insert or replace into photos values(?,?,?)",(pending[name][0],name,encoded))
                db.commit()
    return results
import requests, cv2, torch
import plotly.graph_objects as go
from functools import lru_cache


cache=home/"terrain6"
cache.mkdir(exist_ok=True)
bank=home/"gallery6"
bank.mkdir(exist_ok=True)
terrain=st.sidebar.checkbox("AI skyline + terrain",False)
verify=st.sidebar.checkbox("Check local reference photos",True)
limit=st.sidebar.slider("Regions to compare",2,10,4)
fov=st.sidebar.slider("Horizontal field of view (degrees)",35,100,65)
st.sidebar.caption("Terrain requests send candidate tile coordinates to AWS, not the image. Model weights download from Hugging Face on first use. Globe basemap uses Plotly CDN.")
@st.cache_resource
def segmenter():
    from transformers import SegformerImageProcessor, SegformerForSemanticSegmentation
    name="nvidia/segformer-b0-finetuned-ade-512-512"
    return SegformerImageProcessor.from_pretrained(name),SegformerForSemanticSegmentation.from_pretrained(name).eval()

def observe(im):
    proc,model=segmenter()
    with torch.inference_mode():
        logits=model(**proc(images=im,return_tensors="pt")).logits
        ids=torch.nn.functional.interpolate(logits,(180,256),mode="bilinear",align_corners=False)[0].argmax(0).numpy()
    names=model.config.id2label
    def mask(words):
        return np.isin(ids,[int(i) for i,label in names.items() if label.lower().split(",")[0].strip() in words])
    sky=mask(["sky"])
    water=mask(["sea","water","lake","river"])
    ridge=mask(["mountain","hill","rock","earth","land","sand","field","tree","grass"])
    y=sky.cumprod(0).sum(0).astype(int)
    x=np.linspace(1,254,61).astype(int)
    edge=y[x]
    valid=(edge>3)&(edge<165)&(ridge|water)[np.minimum(edge+3,179),x]
    focal=128/np.tan(np.radians(fov/2))
    az=np.degrees(np.arctan((x-128)/focal))
    elev=np.degrees(np.arctan((90.-edge)*im.height*256/(180*im.width)/np.hypot(focal,x-128)))
    counts=np.bincount(ids.ravel())
    desc={names[int(i)]:round(float(counts[i]/ids.size),3) for i in counts.argsort()[::-1][:7] if counts[i]}
    return az,elev,valid,water[:,x].mean(0)>.09,desc

@lru_cache(maxsize=64)
def tile(i,j):
    i=int(i)%512
    j=int(j)
    p=cache/f"{i}-{j}.png"
    if not p.exists():
        r=requests.get(f"https://s3.amazonaws.com/elevation-tiles-prod/terrarium/9/{i}/{j}.png",timeout=10)
        r.raise_for_status()
        with Image.open(io.BytesIO(r.content)) as img:
            if img.size!=(256,256):raise ValueError("Tile size")
            img.load()
        p.write_bytes(r.content)
    with Image.open(p) as t:
        a=np.asarray(t.convert("RGB"),dtype=float)
    return a[:,:,0]*256+a[:,:,1]+a[:,:,2]/256-32768

def land(p):
    lat,lon=map(float,p)
    if abs(lat)>80:raise ValueError("Outside terrain coverage")
    side=np.linspace(-22,22,145)
    e,n=np.meshgrid(side,side)
    x=np.floor((lon+180+e/(111.195*np.cos(np.radians(lat))))/360*131072).astype(int)
    y=np.floor((1-np.arcsinh(np.tan(np.radians(lat+n/111.195)))/np.pi)*65536).astype(int)
    h=np.zeros_like(x,dtype=float)
    for i in np.unique(x//256):
        for j in np.unique(y//256):
            m=(x//256==i)&(y//256==j)
            if m.any():h[m]=tile(i,j)[y[m]%256,x[m]%256]
    return side,h

def compare(obs,h):
    az,el,valid,water,_=obs
    bearing=np.radians(np.arange(360))[:,None]
    r=np.linspace(.65,21,68)
    z=h[np.rint(72+np.cos(bearing)*r*72/22).astype(int),np.rint(72+np.sin(bearing)*r*72/22).astype(int)]
    angle=np.degrees(np.arctan2(np.maximum(z,0)-max(h[72,72],0)-2-.0785*r*r,r*1000))
    horizon=angle.max(1)
    sea=((abs(z[:,:26])<=1.5)&(angle[:,:26]>=np.maximum.accumulate(angle[:,:26],1)-.08)).sum(1)>=3
    idx=(np.arange(360)[:,None]+np.rint(az).astype(int))%360
    views=horizon[idx]
    score=np.zeros(360)
    if valid.sum()>=25 and np.std(el[valid])>.65:
        delta=views[:,valid]-el[valid]
        residual=np.median(abs(delta-np.median(delta,1)[:,None]),1)
        score+=.38*np.exp(-residual/1.5)*np.minimum(1,views[:,valid].std(1)/.8)
    if water.mean()>.14:
        score+=.16*(sea[idx]&water).sum(1)/np.maximum((sea[idx]|water).sum(1),1)
    k=int(score.argmax())
    return float(score[k]),k,views[k]

def features(im):
    pic=im.convert("L")
    pic.thumbnail((1100,1100))
    kp,d=cv2.ORB_create(2500).detectAndCompute(np.asarray(pic),None)
    return np.float32([k.pt for k in kp]),d
def match(im,items):
    xy,d=features(im)
    best=(0,None)
    if d is None:return best
    for path,lat,lon in items:
        with Image.open(path) as ref:
            uv,t=features(ImageOps.exif_transpose(ref))
        if t is None or len(t)<2:continue
        pairs=cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(d,t,k=2)
        good=[a for a,b in pairs if a.distance<.72*b.distance]
        if len(good)<18:continue
        A=xy[[a.queryIdx for a in good]]
        B=uv[[a.trainIdx for a in good]]
        H,m=cv2.findHomography(A,B,cv2.RANSAC,4.)
        if H is None or m is None or m.mean()<.45:continue
        if min(cv2.contourArea(cv2.convexHull(P[m.ravel()>0])) for P in (A,B))<3000:continue
        if int(m.sum())>best[0]:best=int(m.sum()),[lat,lon]
    return best
def estimate(im,base,items):
    pts=base["points"]
    anchor=pts["V5"]
    candidates=[anchor]
    for p in [pts["GeoCLIP"],pts["V2.1"],pts["V2"]]+[pt[:2] for pt in base["geo"]]:
        if len(candidates)>=limit:break
        if min(error(p,q) for q in candidates)>35:candidates.append(p)
    messages=[]
    obs=None
    if terrain:
        try:obs=observe(im)
        except Exception as e:messages.append("Segmentation unavailable. "+str(e)[:180])
    rows=[]
    profiles=[]
    active=obs is not None and (obs[3].mean()>.14 or (obs[2].sum()>=25 and np.std(obs[1][obs[2]])>.65))
    if terrain and not active:messages.append("No usable skyline or water signal. Terrain voting skipped.")
    for i,p in enumerate(candidates):
        s,k,line=0.,None,None
        if active:
            try:s,k,line=compare(obs,land(p)[1])
            except Exception as e:
                active=False
                messages.append("Incomplete terrain coverage. All terrain votes disabled. "+str(e)[:140])
        profiles.append(line)
        rows.append(dict(lat=p[0],lon=p[1],prior=.34 if i==0 else .23/(1+i*.18),terrain=s,bearing=k if s>0 else None))
    for row in rows:
        if not active:row.update(terrain=0.,bearing=None)
        row["vote"]=row["prior"]+row["terrain"]
    order=sorted(range(len(rows)),key=lambda i:-rows[i]["vote"])
    idx=order[0]
    gap=rows[idx]["vote"]-rows[order[1]]["vote"] if len(rows)>1 else 0
    if gap<.045:idx=0
    pred=candidates[idx]
    why="Terrain rerank" if idx else "V5 retained"
    hits,loc=match(im,items) if verify and items else (0,None)
    if hits>=18:
        pred=loc
        why="Local reference geometry"
    passed=bool(hits>=18 or (not base["weak"] and idx==0) or (active and rows[idx]["terrain"]>.31 and gap>.12))
    chart=None
    if active and rows[idx]["terrain"]>0 and hits<18 and obs[2].sum()>=25:
        az,el,valid=obs[:3]
        line=profiles[idx]
        chart=pd.DataFrame({"observed":np.where(valid,el-np.median(el[valid]),np.nan),"simulated":line-np.median(line[valid])},index=az)
    return dict(pred=pred,why=why,hits=hits,passed=passed,rows=rows,scene=obs[4] if obs is not None else {},messages=messages,chart=chart)

def maps(result):
    p=result["pred"]
    t=pd.DataFrame(result["rows"])
    fig=go.Figure(go.Scattergeo(lat=t.lat,lon=t.lon,mode="markers",marker=dict(size=10,color="#f5ae44"),name="Candidates"))
    fig.add_scattergeo(lat=[p[0]],lon=[p[1]],mode="markers",marker=dict(size=15,color="#1ccba9"),name="V6")
    fig.update_geos(projection_type="orthographic",projection_rotation=dict(lat=p[0],lon=p[1]),showland=True,showocean=True,showcountries=True)
    fig.update_layout(height=420,margin=dict(t=0,b=0,l=0,r=0))
    st.plotly_chart(fig,use_container_width=True)
    st.link_button("Open estimate in Google Maps",f"https://maps.google.com/?q={p[0]},{p[1]}")
    if terrain and st.checkbox("Show 3D terrain around estimate"):
        try:
            side,h=land(p)
            mesh=go.Figure(go.Surface(x=side,y=side,z=h,colorscale="Earth"))
            mesh.add_scatter3d(x=[0],y=[0],z=[h[72,72]+10],mode="markers",marker=dict(color="red",size=5))
            mesh.update_layout(scene=dict(xaxis_title="East km",yaxis_title="North km",zaxis_title="Height m",aspectratio=dict(x=1,y=1,z=.4)),margin=dict(l=0,r=0,t=0,b=0))
            st.plotly_chart(mesh,use_container_width=True)
        except Exception as e:st.warning(str(e))
    st.caption("Elevation from AWS Terrain Tiles / Mapzen. Approximate local grid, vertical scale exaggerated. Sea level is a rough water proxy.")
    st.markdown("[Terrain sources and attribution](https://github.com/tilezen/joerd/blob/master/docs/attribution.md)")

page=st.radio("Workspace",["Locate","Reference library","Benchmark"],horizontal=True)
def library():
    return [(p,float(p.stem.split("_")[0]),float(p.stem.split("_")[1])) for p in bank.glob("*.jpg")]
items=library()
st.sidebar.caption(f"{len(items)} local reference photos. Screening rules are experimental. Votes are not probabilities.")
if page=="Reference library":
    st.subheader("Add a known viewpoint")
    st.write("Use your own geotagged examples. Record the camera position. Never add evaluation photos.")
    pic=st.file_uploader("Reference photo",type=["jpg","jpeg","png"])
    la=st.number_input("Latitude",-90.,90.,format="%.6f")
    lo=st.number_input("Longitude",-180.,180.,format="%.6f")
    if pic and st.button("Save local reference"):
        raw=pic.getvalue()
        read_photo(io.BytesIO(raw)).save(bank/f"{la}_{lo}_{hashlib.sha256(raw).hexdigest()[:16]}.jpg",quality=95)
        st.rerun()
    st.dataframe(pd.DataFrame([(p.name,a,b) for p,a,b in items],columns=["file","latitude","longitude"]))
    st.caption("To remove a reference delete its file in gallery6. ORB matching scans the collection on CPU, so keep it small.")
elif page=="Locate":
    f=st.file_uploader("Street or travel photograph",type=["jpg","jpeg","png","webp"])
    if f:
        raw=f.getvalue()
        im=read_photo(io.BytesIO(raw))
        st.image(im,width=420)
        key=hashlib.sha256(raw).hexdigest()+str((terrain,verify,limit,fov,opts,exe,items))
        if st.button("Compare regions",type="primary",disabled=not Path(exe).is_file()):
            with st.spinner("Checking visual and geographic evidence"):
                b=infer([(f.name,raw)])[f.name]
                st.session_state.v6=(key,b,estimate(im,b,items))
        if st.session_state.get("v6",(None,))[0]==key:
            _,b,r=st.session_state.v6
            p=r["pred"]
            st.subheader(f"{p[0]:.5f}, {p[1]:.5f}")
            st.write(r["why"]," | Geometric inliers",r["hits"])
            if not r["passed"]:st.warning("Insufficient evidence. Treat this as a tentative guess.")
            else:st.info("Passed experimental screening. A location within 50 km is not guaranteed.")
            for msg in r["messages"]:st.warning(msg)
            if st.checkbox("Load external map resources"):
                maps(r)
            st.write("Scene area fractions",r["scene"])
            st.dataframe(pd.DataFrame(r["rows"]).sort_values("vote",ascending=False))
            if r["chart"] is not None:
                st.caption("Relative horizon elevation by horizontal viewing angle, in degrees")
                st.line_chart(r["chart"])
            st.json(b["points"])
            st.download_button("Export evidence",json.dumps({k:v for k,v in r.items() if k!="chart"},default=str),"estimate6.json")
else:
    folder=home/"Street100"
    if not (folder/"answers.csv").exists():
        st.warning("Add Street100/answers.csv and photos as described in the V6 guide.")
        st.stop()
    ans=pd.read_csv(folder/"answers.csv",keep_default_na=False)
    n=st.slider("Test images",1,len(ans),min(5,len(ans)))
    st.caption("Compare V5 and V6 on identical images. Keep test photos out of all reference collections. Cached runs resume after each photo. A full run may involve many tile requests.")
    runid=hashlib.sha256((str((opts,exe,retrieval,terrain,verify,items,limit,fov))+hashlib.sha256(Path(__file__).read_bytes()).hexdigest()).encode()+(folder/"answers.csv").read_bytes()).hexdigest()[:18]
    dest=home/("evaluation6_"+runid)
    dest.mkdir(exist_ok=True)
    paths=[dest/f"{i}.json" for i in range(n)]
    refresh=st.checkbox("Recompute V6 terrain and reference matches")
    if st.button("Run or resume",disabled=not Path(exe).is_file()):
        bar=st.progress(0)
        for i,t in enumerate(ans.head(n).itertuples()):
            if refresh or not paths[i].exists():
                raw=(folder/"photos"/t.filename).read_bytes()
                if hashlib.sha256(raw).hexdigest()!=t.sha256:raise ValueError("Image checksum mismatch")
                b=infer([(t.filename,raw)])[t.filename]
                r=estimate(read_photo(io.BytesIO(raw)),b,items)
                rows=[]
                for name,p,accept in [("V5",b["points"]["V5"],not b["weak"]),("V6",r["pred"],r["passed"])]:
                    e=error(p,[t.lat,t.lon])
                    rows.append(dict(photo=t.filename,model=name,lat=p[0],lon=p[1],true_lat=t.lat,true_lon=t.lon,km=e,within50=e<=50,accepted=accept,score=5000*np.exp(-e/1492.7),reason=r["why"] if name=="V6" else b["source"],notes=" ".join(r["messages"]) if name=="V6" else ""))
                tmp=paths[i].with_suffix(".tmp")
                tmp.write_text(json.dumps(rows,default=lambda z:z.item()),encoding="utf8")
                tmp.replace(paths[i])
            bar.progress((i+1)/n)
    results=[row for p in paths if p.exists() for row in json.loads(p.read_text(encoding="utf8"))]
    if results:
        df=pd.DataFrame(results)
        summary=[]
        for model,g in df.groupby("model"):
            accepted=g[g.accepted]
            summary.append(dict(model=model,images=len(g),median_km=g.km.median(),mean_km=g.km.mean(),GeoScore=g.score.mean(),within50_pct=100*g.within50.mean(),accepted=len(accepted),coverage_pct=100*g.accepted.mean(),accepted_within50_pct=100*accepted.within50.mean()))
        st.dataframe(pd.DataFrame(summary),hide_index=True)
        st.caption("Blank accepted accuracy means no accepted predictions. Check notes for terrain failures before comparing results.")
        st.download_button("Download paired CSV",df.to_csv(index=False),"StreetAtlas6.csv")
        st.dataframe(df,hide_index=True)