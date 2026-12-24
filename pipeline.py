from pathlib import Path
import tempfile,subprocess,json,sys,os
import numpy as np
from PIL import Image, ImageOps
from fusion import compare
HERE=Path(__file__).resolve().parent
def python_geo():
    return Path(os.environ.get("GEOCLIP_PYTHON", HERE / ".geoclip" / ("Scripts/python.exe" if os.name=="nt" else "bin/python")))

def geoclip(images,exe):
    if not Path(exe).is_file():
        raise FileNotFoundError('Select the python.exe in your working .geoclip/Scripts folder.')
    with tempfile.TemporaryDirectory() as temp:
        paths=[]
        for i,image in enumerate(images):
            path=Path(temp)/f'{i}.png'
            image.save(path)
            paths.append(path)
        res=subprocess.run([str(exe),str(HERE/'geo_worker.py'),temp],cwd=HERE,capture_output=True,
                           encoding='utf8',errors='replace',timeout=3600)
        if res.returncode: raise RuntimeError(res.stderr[-1800:] or 'GeoCLIP worker failed')
        return [json.loads(p.with_suffix('.json').read_text()) for p in paths]

class Street:
    def __init__(self):
        from engine21 import Engine
        from features import encoder
        self.net=Engine(HERE)
        self.encode=encoder()
    def run(self,images):
        return self.net.run(self.encode(images))

def batch(images,exe,street):
    geo=geoclip(images,exe)
    street_results=[]
    for j in range(0,len(images),8):
        street_results.extend(street.run(images[j:j+8]))
    output=[]
    for g,(old,rows,warn,gap) in zip(geo,street_results):
        points,fused=compare(g,old,rows)
        output.append((points,g,rows,fused,warn,gap))
    return output
