"""Run only in the separate GeoCLIP environment."""
import sys,json,torch
from pathlib import Path
from geoclip import GeoCLIP

if __name__=='__main__':
    root=Path(sys.argv[1])
    net=GeoCLIP().to('cpu').eval()
    with torch.inference_mode():
        for file in sorted(root.glob('*.png')):
            coords,p=net.predict(str(file),top_k=100)
            data=torch.cat([coords.cpu().reshape(-1,2),p.cpu().reshape(-1,1)],1)
            file.with_suffix('.json').write_text(json.dumps(data.tolist(),allow_nan=False))
