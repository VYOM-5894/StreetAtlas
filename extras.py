import sys,json,hashlib
from pathlib import Path
from PIL import Image,ImageOps
import torch,numpy as np
from transformers import CLIPModel,CLIPProcessor,AutoImageProcessor,AutoModel
from functools import lru_cache

@lru_cache(None)
def street():
    name='geolocal/StreetCLIP'
    return CLIPProcessor.from_pretrained(name),CLIPModel.from_pretrained(name).eval()
@lru_cache(None)
def reader():
    import easyocr
    return easyocr.Reader(['en'],gpu=False,verbose=False)
@lru_cache(None)
def dino():
    name='facebook/dinov2-small'
    return AutoImageProcessor.from_pretrained(name),AutoModel.from_pretrained(name).eval()
def vector(im):
    proc,net=dino()
    v=net(**proc(images=im,return_tensors='pt')).last_hidden_state[0,0]
    return torch.nn.functional.normalize(v,dim=0).numpy()
def digest(im):
    return hashlib.sha256(im.tobytes()).hexdigest()
def references():
    import csv
    root=Path('references').resolve()
    with (root/'places.csv').open(encoding='utf-8-sig') as f:
        for r in csv.DictReader(f):
            path=(root/r['filename']).resolve()
            if path.parent!=root: raise ValueError('Place images directly in references')
            im=ImageOps.exif_transpose(Image.open(path)).convert('RGB')
            gps=[float(r['lat']),float(r['lon'])]
            if not(abs(gps[0])<=90 and abs(gps[1])<=180): raise ValueError('Invalid reference GPS')
            yield digest(im),vector(im),r['name'],gps
@torch.inference_mode()
def run(root):
    opts=json.loads((root/'options.json').read_text())
    refs=list(references()) if opts['dino'] else []
    for i,countries in enumerate(opts['countries']):
        im=Image.open(root/f'{i}.png').convert('RGB')
        out={}
        if opts['street'] and len(countries)>1:
            proc,model=street()
            data=proc(text=['A photo taken in '+s for s in countries],images=im,return_tensors='pt',padding=True)
            out['street']=dict(zip(countries,model(**data).logits_per_image[0].softmax(0).tolist()))
        if opts['ocr']:
            words=[s for _,s,p in reader().readtext(np.array(im)) if p>=.6]
            out['text']=' '.join(words)
            if len(out['text'])>=20:
                from langdetect import DetectorFactory,detect,LangDetectException
                DetectorFactory.seed=0
                try: out['language']=detect(out['text']).split('-')[0]
                except LangDetectException: pass
        if refs:
            v=vector(im)
            h=digest(im)
            hits=sorted([(float(v@x),n,p) for key,x,n,p in refs if key!=h],reverse=True)
            if hits:
                s,n,p=hits[0]
                other=next((a for a,b,_ in hits if b!=n),None)
                out['match']=dict(name=n,gps=p,similarity=s,margin=s-other if other is not None else 0.)
        (root/f'{i}.json').write_text(json.dumps(out))
if __name__=='__main__': run(Path(sys.argv[1]))
