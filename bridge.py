import sys
import tempfile,subprocess,json
from pathlib import Path
from cues import choose
HERE=Path(__file__).resolve().parent

def enrich(images,results,labels,langs,opts):
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp)
        if any(opts.values()):
            for i,im in enumerate(images): im.save(root/f'{i}.png')
            countries=[list(dict.fromkeys(x[0] for x in row)) for row in labels]
            (root/'options.json').write_text(json.dumps(dict(**opts,countries=countries)))
            p=subprocess.run([sys.executable,str(HERE/'extras.py'),tmp],cwd=HERE,
                             capture_output=True,errors='replace',timeout=7200)
            if p.returncode: raise RuntimeError(p.stderr[-1800:] or 'Optional worker failed. Disable extras or check installation.')
        output=[]
        for i,res in enumerate(results):
            points,g,rows,fused,warn,gap=res
            clues=json.loads((root/f'{i}.json').read_text()) if any(opts.values()) else {}
            point,weak,source,rank=choose(fused,dict(**clues,languages=langs),labels[i])
            from fusion import error
            weak = weak or (error(points["GeoCLIP"],points["V2.1"])>1000 and fused[0]["support"]<.5)
            points['V4']=point
            for name,keys in [("StreetCLIP rerank",["street"]),("OCR rerank",["text","language"]),("DINO rerank",["match"])]:
                if opts[{"street":"street","text":"ocr","match":"dino"}[keys[0]]]:
                    subset={k:clues[k] for k in keys if k in clues}
                    points[name]=choose(fused,dict(**subset,languages=langs),labels[i])[0]
            output.append((*res,weak,source,rank,clues))
        return output
